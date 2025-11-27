import numpy as np
import copy
import jittor as jt
from jittor import nn
import cv2
from utils.sh_utils import RGB2SH
import math
from utils.graphics_utils import fov2focal, focal2fov


def world_to_view_screen(pts3D, K, RT_cam2):
    # print("pts3D",pts3D.max(), pts3D.min())

    xyz_cam = RT_cam2 @ pts3D.T 

    xy_proj = K @ xyz_cam 

    zs = xy_proj[2:3, :].copy()            # (1,N)
    zs[zs < 1e-2] = 1e-2

    sampler = np.vstack((xy_proj[0:2, :] / zs, xy_proj[2:3, :]))  # (3,N)

    mask = np.abs(xy_proj[2:3, :]) < 1e-2
    sampler[:, mask[0]] = -10

    return sampler  # (3,N)

def my_view_to_world_coord(projected_coors, K_inv, RTinv_cam1):
    # PERFORM PROJECTION
    # Project the world points into the new view
    # Transform into world coordinates
    projected_coors_t = projected_coors.T  # (4,N)
    
    cam1_X = K_inv @ projected_coors_t    # (4,4) @ (4,N) -> (4,N)
    wrld_X = RTinv_cam1 @ cam1_X

    return wrld_X.T

def MutiPlane_init(monodepth, xyz,view_camera,plane_num = 16, sample_size = 10,muti_mode = "max",itera_num= 16):
    depth_min = monodepth.min()
    depth_max = monodepth.max()
    normal_depth = (depth_max-depth_min)/plane_num
    image = view_camera.original_image.detach()
    image = image.numpy()
    H, W = image.shape[1], image.shape[2]

    plane_mask = np.zeros([H,W])
    for i in range(plane_num):
        plane_mask[monodepth<=((i+1)*normal_depth+depth_min)] += 1
    cv2.imwrite("plane_mask.png",plane_mask*16)
    # exit()
    plane_mask = plane_mask-1

    temp_R = copy.deepcopy(view_camera.R)
    temp_T = copy.deepcopy(view_camera.T)

    temp_R = np.transpose(temp_R)
    R = np.eye(4)
    R[:3, :3] = temp_R
    R[:3, 3] = temp_T
    H, W = view_camera.original_image.shape[1], view_camera.original_image.shape[2]
    
    K = np.eye(4)
    K[0, 2] = W / 2
    K[1, 2] = H / 2
    K[0, 0] = view_camera.focal[1]
    K[1, 1] = view_camera.focal[0]

    K_np = K[np.newaxis, :, :]  # (1, 3, 3)
    R_np = R[np.newaxis, :, :]  # (1, 3, 3)

    # xyz shape: (N, 3)
    src_xyz_t = xyz.T[np.newaxis, :, :]  # (1, 3, N)

    
    tempdata = np.ones((1, 1, src_xyz_t.shape[2]), dtype=xyz.dtype)  # (1,1,N)
    src_xyz = np.concatenate((src_xyz_t, tempdata), axis=1)  # (1,4,N)


    xyz_sampler = world_to_view_screen(src_xyz, RT_cam2=R_np, K=K_np)  # (1,3,N)

    sampler_temp = xyz_sampler[0, 0:2, :].T.astype(np.int32)  # (N,2)
    sampler_depth_temp = xyz_sampler[0, 2, :]  # (N,)

    sampler_mask = np.ones(sampler_temp.shape[0])

    sampler_mask[sampler_temp[:, 1] >= H] = 0
    sampler_mask[sampler_temp[:, 0] >= W] = 0
    sampler_mask[sampler_temp[:, 1] < 0] = 0
    sampler_mask[sampler_temp[:, 0] < 0] = 0
    thord_depth = sorted(list(sampler_depth_temp))[int(sampler_mask.shape[0]*0.85)]

    sampler_mask[sampler_depth_temp>thord_depth] = 0

    sampler = sampler_temp[sampler_mask!=0]
    sampler_depth = sampler_depth_temp[sampler_mask!=0]

    muti_plane_depth_range = np.zeros((plane_num,2))


    sampler_xy = copy.deepcopy(sampler)
    sampler_xy_label = np.zeros(sampler.shape[0])

    for i in range(sampler.shape[0]):
        plane_layer = int(plane_mask[sampler[i,1],sampler[i,0]])
        dep = sampler_depth[i]

        sampler_xy_label[i] = plane_layer

        if muti_plane_depth_range[plane_layer,0] == 0 or dep<muti_plane_depth_range[plane_layer,0]:
            muti_plane_depth_range[plane_layer,0] = dep
        if muti_plane_depth_range[plane_layer,1] == 0 or dep>muti_plane_depth_range[plane_layer,1]:
            muti_plane_depth_range[plane_layer, 1] = dep


    image1 = np.zeros((H,W))
    image2 = np.zeros((H,W))
    x_linspace1 = np.linspace(0+itera_num*int(sample_size/2),H-1,int(H/sample_size)-1-itera_num).astype(int)
    y_linspace1 = np.linspace(0+itera_num*int(sample_size/2),W-1,int(W/sample_size)-1-itera_num).astype(int)

    image1[x_linspace1,:] = 1
    image2[:,y_linspace1] = 1
    sampler_image = image1+image2

    x_linspace = np.linspace(0, W - 1, W).reshape(1, W).repeat(H, axis=0)  # H×W
    y_linspace = np.linspace(0, H - 1, H).reshape(H, 1).repeat(W, axis=1)  # H×W

    image_axis = np.stack([x_linspace, y_linspace], axis=2)  # H×W×2


    sampler_axis = image_axis[sampler_image==2]
    sampler_label = plane_mask[sampler_image==2]


    sampler_axis = sampler_axis.astype(np.int64)
    sampler_depth_t = np.zeros((sampler_label.shape[0],1))
    RGB_feature = np.zeros((sampler_axis.shape[0],3))

    K_num = 5
    # exit()
    for i in range(sampler_axis.shape[0]):
        layer_label = int(sampler_label[i])
        RGB_feature[i, :] = image[:, sampler_axis[i, 1], sampler_axis[i, 0]]
        if muti_mode == "random":
            sampler_depth_t[i] = muti_plane_depth_range[layer_label,0]+(muti_plane_depth_range[layer_label,1]-muti_plane_depth_range[layer_label,0])*np.random.random()
        elif muti_mode == "max":
            sampler_depth_t[i] = muti_plane_depth_range[layer_label,1]
        elif muti_mode == "neighbor":
            layer_sample_xy = sampler_xy[sampler_xy_label==layer_label]
            layer_depth = sampler_depth[sampler_xy_label==layer_label]
            mh_dis = layer_sample_xy - sampler_axis[i]
            if mh_dis.shape[0]<=K_num:
                mindep = muti_plane_depth_range[layer_label,1]
            else:
                os_dis = np.sqrt(mh_dis[:, 0] ** 2 + mh_dis[:, 1] ** 2)
                indices = np.argpartition(os_dis, K_num)[:K_num]
                sorted_indices = indices[np.argsort(os_dis[indices])]
                mindep = layer_depth[sorted_indices].max()
            sampler_depth_t[i] = mindep

    K_invs = np.linalg.inv(K)
    R_invs = np.linalg.inv(R)

    pts3D = np.ones((1, 4, sampler_label.shape[0]))


    # pts3D[:, 2:3, :] = sampler_depth_t.unsqueeze(0).permute(0,2,1)
    # pts3D[:, 0:2, :] = (sampler_axis * sampler_depth_t).unsqueeze(0).permute(0,2,1)

    pts3D[:, 2, :] = sampler_depth_t[:, 0]  # shape (1764,) 自动广播到 (1,1764)
    pts3D[:, 0:2, :] = sampler_axis.T * sampler_depth_t[:, 0].T  # shape (2,1764)

    points = my_view_to_world_coord(pts3D, K_invs, R_invs)
    SHfeature = RGB2SH(RGB_feature)

    Init_points = points[0, :3].transpose(1, 0)
    return Init_points,SHfeature

def get_depth_mask(render_depth,mono_depth):

    normal_render = render_depth / render_depth.max()
    normal_render = normal_render - normal_render.mean()
    normal_mono = mono_depth / mono_depth.max()
    normal_mono = normal_mono - normal_mono.mean()

    depth_mask = normal_render - normal_mono

    depth_mask[depth_mask < 0] = 0
    depth_mask[depth_mask > 0.15] = 0
    depth_mask[depth_mask != 0] = 1
    # print(depth_mask.shape)
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    kernel_erode2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 18))

    mask_erode = cv2.erode(depth_mask, kernel_erode)
    mask_erode1 = cv2.erode(mask_erode, kernel_erode2)

    mask_dilate = cv2.dilate(mask_erode1, kernel_dilate)

    mask_dilate1 = np.array(mask_dilate[:, :, np.newaxis] * 255, dtype=np.uint8)
    contours, _ = cv2.findContours(mask_dilate1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ares = []
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        ares.append(area)


    ares.sort()
    thorld_are = ares[int(len(ares) * 0.4)] + 10

    contour_select = []
    mask_select = np.zeros_like(mask_dilate)
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area > thorld_are:
            cv2.drawContours(mask_select, [contour], 0, 1, -1)
            contour_select.append(contour)

    return mask_select

def error_map(render_image,gt_image,static_factor):
    error_map = (render_image - gt_image).detach().numpy()

    error_map = np.sum(error_map, axis=0)

    top_num = int(error_map.shape[0] * error_map.shape[1] * 0.10)
    error_map1 = error_map.reshape(-1)


    top_indices = np.argpartition(-error_map1, top_num-1)[:top_num]
    top_elements = error_map1[top_indices]
    element_min = top_elements.min()

    error_mask = np.zeros_like(error_map, dtype=np.float32)
    error_mask[error_map > element_min] = 1

    H, W = error_mask.shape

    # block_mask = torch.zeros_like(error_mask)
    win_size = 16
    if H % win_size != 0:
        H_num = win_size - H % win_size
    else:
        H_num = 0
    if W % win_size != 0:
        W_num = win_size - W % win_size
    else:
        W_num = 0

    padding = ((0, W_num), (0, H_num))

    block_mask = np.pad(error_mask, padding, mode='constant', constant_values=0)
    BH, BW = block_mask.shape
    H_split = int(BH / win_size)
    W_split = int(BW / win_size)
    thrd_num = static_factor * (win_size ** 2)
    for i in range(H_split):
        for j in range(W_split):
            block_sum = np.sum(
                np.sum(block_mask[i * win_size:(i + 1) * win_size, j * win_size:(j + 1) * win_size], axis=0), axis=0)
            if block_sum > thrd_num:
                block_mask[i * win_size:(i + 1) * win_size, j * win_size:(j + 1) * win_size] = 1
            else:
                block_mask[i * win_size:(i + 1) * win_size, j * win_size:(j + 1) * win_size] = 0

    return block_mask[:H,:W]

def get_add_point(view_camera, xyz, our_mask):

    xyz = xyz.detach().numpy()
    temp_R = copy.deepcopy(view_camera.R)
    temp_T = copy.deepcopy(view_camera.T)

    R = np.eye(4)
    R[:3, :3] = temp_R
    R[:3, 3] = temp_T

    H, W = view_camera.original_image.shape[1], view_camera.original_image.shape[2]
    K = np.eye(4)
    K[0, 2] = view_camera.focal[2]
    K[1, 2] = view_camera.focal[3]
    K[0, 0] = view_camera.focal[1]
    K[1, 1] = view_camera.focal[0]


    N = xyz.shape[0]
    src_xyz_h = np.concatenate([xyz.T, np.ones((1, N))], axis=0)  # (4,N)

    xyz_cam = R @ src_xyz_h  # (4,N)
    xyz_screen = K @ xyz_cam  # (4,N)
    xyz_screen[:2] /= xyz_screen[2:3]  # 归一化 x,y

    sampler = xyz_screen[:2].T 
    sampler_int = np.round(sampler).astype(int)

    sampler_int[:, 0] = np.clip(sampler_int[:, 0], 0, W - 1)  # x -> 列
    sampler_int[:, 1] = np.clip(sampler_int[:, 1], 0, H - 1)  # y -> 行

    mask = np.zeros((H, W), dtype=int)
    ys = sampler_int[:, 1]  
    xs = sampler_int[:, 0]  
    mask[ys, xs] = np.arange(1, len(xs) + 1) 

    mask_temp = np.zeros((H, W), dtype=int)
    mask_temp[mask != 0] = 1

    mask_temp += our_mask.astype(int)
    mask[mask_temp != 2] = 0

    selected_indices = np.unique(mask)
    selected_indices = selected_indices[selected_indices != 0] 

    Gaussian_mask = np.zeros(N, dtype=int)
    Gaussian_mask[selected_indices - 1] = 1 

    return Gaussian_mask

def compute_conv3d(conv3d):
    # print("conv3d",conv3d.shape)
    # complete_conv3d = conv3d[:,:3,:3]
    complete_conv3d = np.zeros((conv3d.shape[0], 3, 3))
    complete_conv3d[:, 0, 0] = conv3d[:, 0]
    complete_conv3d[:, 1, 0] = conv3d[:, 1]
    complete_conv3d[:, 0, 1] = conv3d[:, 1]
    complete_conv3d[:, 2, 0] = conv3d[:, 2]
    complete_conv3d[:, 0, 2] = conv3d[:, 2]
    complete_conv3d[:, 1, 1] = conv3d[:, 3]
    complete_conv3d[:, 2, 1] = conv3d[:, 4]
    complete_conv3d[:, 1, 2] = conv3d[:, 4]
    complete_conv3d[:, 2, 2] = conv3d[:, 5]

    return complete_conv3d


def build_rotation(r):
    norm = np.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = np.zeros((q.shape[0], 3, 3))

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R


def build_scaling_rotation(s, r):
    L = np.zeros((s.shape[0], 3, 3), dtype=float)
    R = build_rotation(r)

    L[:,0,0] = s[:,0]
    L[:,1,1] = s[:,1]
    L[:,2,2] = s[:,2]

    L = R @ L
    return L

def strip_lowerdiag(L):
    uncertainty = np.zeros((L.shape[0], 6))

    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty

def strip_symmetric(sym):
    return strip_lowerdiag(sym)

def get_covariance(gaussians,scaling_modifier=1):
    scaling = gaussians.get_scaling.detach().numpy()
    rotation = gaussians._rotation.detach().numpy()

    L = build_scaling_rotation(scaling_modifier * scaling, rotation)
    actual_covariance = L @ np.transpose(L, (0, 2, 1))
    symm = strip_symmetric(actual_covariance)
    return symm

def porject_to_2d(viewpoint_camera, points3D):
    full_matrix = viewpoint_camera.full_proj_transform.detach().numpy()  # shape (4,4)
   
    N = points3D.shape[0]
    points_hom = np.hstack([points3D, np.ones((N,1), dtype=points3D.dtype)])  # (N,4)

    p_hom = points_hom @ full_matrix.T  # (N,4)


    p_w = 1.0 / (p_hom[:, 3] + 1e-7)
    p_proj = p_hom[:, :3] * p_w[:, np.newaxis]  # (N,3)

    h, w = viewpoint_camera.image_height, viewpoint_camera.image_width
    point_image = 0.5 * ((p_proj[:, :2] + 1.0) * np.array([w, h]) - 1.0)

    point_image = np.round(point_image).astype(np.int32)  # (N,2)

    return point_image

def compute_conv2d_matrix(gaussians, viewpoint_camera, indices_mask, scaling_modifier=1.0):
    indices_mask = np.array(indices_mask, dtype=np.int32)
    
 
    conv3d = gaussians.get_covariance(scaling_modifier=scaling_modifier)[indices_mask].detach().numpy()  # (N,3,3)
    conv3d_matrix = compute_conv3d(conv3d)

    w2c = np.array(viewpoint_camera.world_view_transform.detach().numpy(), dtype=np.float32)  # (4,4)
    mask_xyz = gaussians.get_xyz[indices_mask].detach().numpy()  # (N,3)
   
    N = mask_xyz.shape[0]
    pad_mask_xyz = np.hstack([mask_xyz, np.ones((N,1), dtype=mask_xyz.dtype)])  # (N,4)
    
    t = pad_mask_xyz @ w2c[:3, :].T  # (N,3)
    
    height, width = viewpoint_camera.image_height, viewpoint_camera.image_width
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    focal_x = width / (2.0 * tanfovx)
    focal_y = height / (2.0 * tanfovy)
    
    lim_xy = np.array([1.3 * tanfovx, 1.3 * tanfovy], dtype=np.float32)
    
    t[:, :2] = np.clip(t[:, :2] / t[:, 2:3], -lim_xy, lim_xy) * t[:, 2:3]
    
    J_matrix = np.zeros((N, 3, 3), dtype=np.float32)
    J_matrix[:, 0, 0] = focal_x / t[:, 2]
    J_matrix[:, 0, 2] = -focal_x * t[:, 0] / (t[:, 2]**2)
    J_matrix[:, 1, 1] = focal_y / t[:, 2]
    J_matrix[:, 1, 2] = -focal_y * t[:, 1] / (t[:, 2]**2)
    

    W_matrix = np.array(w2c[:3, :3], dtype=np.float32)  # (3,3)
    
    T_matrix = np.einsum('ij,njk->nik', W_matrix, J_matrix)  # (N,3,3)
    
    conv2d_matrix = np.einsum('nij,njk,nkl->nil', T_matrix.transpose(0,2,1), conv3d_matrix, T_matrix)
    
    return conv2d_matrix[:, :2, :2]

def update(gaussians, view, selected_index, ratios, dir_vector):
    # print("selected_index",selected_index.shape)
    ratios = ratios[:, np.newaxis]

    # selected points
    selected_xyz = gaussians.get_xyz[selected_index]       # (N,3)
    selected_scaling = gaussians.get_scaling[selected_index]  # (N,3)
    conv3d = get_covariance(gaussians, scaling_modifier=1)[selected_index]  # (N,3,3)
    conv3d_matrix = compute_conv3d(conv3d)  # (N,3,3)

    # eigen decomposition
    eigvals, eigvecs = np.linalg.eigh(conv3d_matrix)  # (N,3), (N,3,3)
    max_idx = np.argmax(eigvals, axis=1)  # (N,)
    max_eigval = eigvals[np.arange(len(max_idx)), max_idx]  # (N,)

    # select max eigenvector
    max_eigvec = eigvecs[np.arange(len(max_idx)), :, max_idx]  # (N,3)
    max_eigvec = max_eigvec / np.linalg.norm(max_eigvec, axis=1, keepdims=True)  # normalize

    long_axis = np.sqrt(max_eigval) * 3
    new_scaling = selected_scaling * ratios * 0.8  # scaled

    # project to 2D
    max_eigvec_2d = porject_to_2d(view, max_eigvec)  # implement porject_to_2d for numpy

    # compute sign direction
    sign_direction = np.sum(max_eigvec_2d * dir_vector, axis=1, keepdims=True)
    sign_direction = np.where(sign_direction > 0, 1, -1)

    # update xyz
    new_xyz = selected_xyz + 0.5 * (1 - ratios) * long_axis[:, np.newaxis] * max_eigvec * sign_direction

    selected_index = jt.array(selected_index,dtype=jt.int)
    new_xyz = jt.array(new_xyz,dtype = jt.float)

    gaussians.reset_xyz(new_xyz,selected_index)
    gaussians.reset_scaling(new_scaling, selected_index)


def compute_ratios(conv_2d, points_xy, indices_mask, sam_mask, h, w):
   
    indices_mask = np.array(indices_mask, dtype=np.int32)
    means = points_xy[indices_mask]  # (N,2)
    
    eigvals, eigvecs = np.linalg.eigh(conv_2d)  # (N,2), (N,2,2)
    
    max_idx = np.argmax(eigvals, axis=1)
    max_eigval = eigvals[np.arange(len(max_idx)), max_idx]
    max_eigvec = eigvecs[np.arange(len(max_idx)), :, max_idx]  # (N,2)
    
    long_axis = np.sqrt(max_eigval) * 3
    max_eigvec /= np.linalg.norm(max_eigvec, axis=1, keepdims=True)  # 归一化
    
    vertex1 = means + 0.5 * long_axis[:, None] * max_eigvec
    vertex2 = means - 0.5 * long_axis[:, None] * max_eigvec
    
    vertex1 = np.clip(vertex1, [0,0], [w-1, h-1])
    vertex2 = np.clip(vertex2, [0,0], [w-1, h-1])
    
    vertex1_xy = np.round(vertex1).astype(int)
    vertex2_xy = np.round(vertex2).astype(int)
    
    vertex1_label = sam_mask[vertex1_xy[:,1], vertex1_xy[:,0]]
    vertex2_label = sam_mask[vertex2_xy[:,1], vertex2_xy[:,0]]

    xor_mask = (vertex1_label.astype(bool)) ^ (vertex2_label.astype(bool))
    index = np.nonzero(xor_mask)[0]
    special_index = np.where((vertex1_label==0) & (vertex2_label==0))[0]
    index = np.concatenate([index, special_index], axis=0)
    
    if len(index) == 0 or len(index) != vertex1_xy.shape[0]:
        return 0,0,0,0
    
    selected_vertex1_xy = vertex1_xy[index]
    selected_vertex2_xy = vertex2_xy[index]
    
    sign_direction = vertex1_label[index] - vertex2_label[index]
    direction_vector = max_eigvec[index] * sign_direction[:, None]  # (len(index),2)
    
    ratios = []
    for k in range(len(index)):
        x1, y1 = selected_vertex1_xy[k]
        x2, y2 = selected_vertex2_xy[k]
        
        if x1 != x2:
            x_point = np.arange(min(x1,x2), max(x1,x2)+1)
            y_point = y1 + (y2-y1)/(x2-x1) * (x_point - x1)
        else:
            y_point = np.arange(min(y1,y2), max(y1,y2)+1)
            x_point = np.full_like(y_point, x1)
        
        x_point = np.clip(np.round(x_point).astype(int), 0, w-1)
        y_point = np.clip(np.round(y_point).astype(int), 0, h-1)
        
        in_mask = sam_mask[y_point, x_point]
        ratios.append(np.sum(in_mask)/len(in_mask))
    
    ratios = np.array(ratios, dtype=np.float32)
    index_in_all = indices_mask[index]
    
    return index_in_all, ratios, direction_vector, 1


def gaussian_decomp(gaussians, viewpoint_camera, input_mask, indices_mask):
    xyz = gaussians.get_xyz.detach().numpy()
    point_image = porject_to_2d(viewpoint_camera, xyz)

    conv2d = compute_conv2d_matrix(gaussians, viewpoint_camera, indices_mask)
    height = viewpoint_camera.image_height
    width = viewpoint_camera.image_width
    index_in_all, ratios, dir_vector,stage = compute_ratios(conv2d, point_image, indices_mask, input_mask, height, width)

    if stage != 0:
        update(gaussians, viewpoint_camera, index_in_all, ratios, dir_vector)




def get_vector(view_cameras,xyz,max_depth,split_num,win_sizes):
    
    xyz = xyz.detach().numpy()
    max_depth = max_depth.detach().numpy()
    view_camera = view_cameras[0]
    R = view_camera.R
    T = view_camera.T
    RT = np.eye(4)
    RT[:3, :3] = R
    RT[:3, 3] = T

    H, W = view_camera.original_image.shape[1], view_camera.original_image.shape[2]
    K = np.eye(4)
    K[0, 2] = W/2
    K[1, 2] = H/2
    K[0, 0] = view_camera.focal[1]
    K[1, 1] = view_camera.focal[0]

 
    N = xyz.shape[0]
    src_xyz = np.ones((N,4))
    src_xyz[:,:3] = xyz

   
    xyz_sampler = world_to_view_screen(src_xyz, RT_cam2=RT, K=K) 
    xyz_sampler = xyz_sampler.T  # (N,3)
    
    pts3D = np.ones_like(src_xyz)
    pts3D[:, :2] = xyz_sampler[:,:2] * max_depth
    pts3D[:, 2] = max_depth
    K_inv = np.linalg.inv(K)
    R_inv = np.linalg.inv(RT)
    points = my_view_to_world_coord(pts3D, K_inv, R_inv) 
    depth_vector = (points - src_xyz) / split_num

    all_muti_score = 0

    for inx in range(1, len(view_cameras)):
        view_camera_ref = view_cameras[inx]
        R_ref = view_camera_ref.R
        T_ref = view_camera_ref.T
        RT_ref = np.eye(4)
        RT_ref[:3, :3] = R_ref
        RT_ref[:3, 3] = T_ref

        K_ref = np.eye(4)
        K_ref[0, 2] = W/2
        K_ref[1, 2] = H/2
        K_ref[0, 0] = view_camera_ref.focal[1]
        K_ref[1, 1] = view_camera_ref.focal[0]

        # 生成多个采样点
        sampler_refs = []
        for i in range(split_num+1):
            xyz_samp = src_xyz + i*depth_vector
            xyz_samp_ref = world_to_view_screen(xyz_samp, RT_cam2=RT_ref, K=K_ref).T
            sampler_refs.append(xyz_samp_ref[:,:2])

        hsv_weight = np.array([0.2,0.3,0.5])
        muti_score = []

        for win_size in win_sizes:
            stable_scale = caculat_muti_scale_SSIM(view_camera, xyz_sampler[:,:2], win_size=win_size)
            scores = []
            for num in range(split_num+1):
                ref_scale = caculat_muti_scale_SSIM(view_camera_ref, sampler_refs[num], win_size=win_size)
                if win_size == 1:
                    score = np.sum((ref_scale - stable_scale) * hsv_weight,axis=1)
                else:
                    score = 1 - ssim_np(ref_scale, stable_scale, window_size=win_size)
                scores.append(score)
            scores = np.array(scores)[:, None]  
            muti_score.append(scores)
        muti_score = np.concatenate(muti_score, axis=1)
        scale_weight = np.array([0.4,0.3,0.3])
        # muti_score = np.sum(muti_score * scale_weight[None,None,:], axis=2)
        muti_score = np.sum(muti_score * scale_weight[None, :, None], axis=1)
        all_muti_score += muti_score

    sample_index = np.argmin(all_muti_score, axis=0) 
    scale_lins = np.linspace(0, split_num, split_num+1)
    sampler_xyz = src_xyz + scale_lins[sample_index][:,None] * depth_vector
    sampler_xyz = sampler_xyz[:,:3]

    return sampler_xyz

def caculat_muti_scale_SSIM(view_camera, sampler_t, win_size):
    image = view_camera.original_image.detach().numpy()  # (C,H,W)
    C, H, W = image.shape

    sampler = copy.deepcopy(sampler_t.astype(int))
    sampler[:, 1] = np.clip(sampler[:, 1], 0, H - 1)
    sampler[:, 0] = np.clip(sampler[:, 0], 0, W - 1)

    if win_size == 1:
        hsv_image = cv2.cvtColor(image.transpose(1, 2, 0), cv2.COLOR_RGB2HSV)  # (H,W,C)
        hsv_image = hsv_image.transpose(2,0,1)  # (C,H,W)
        N = sampler.shape[0]
        blocks = np.zeros((N, C))
        for i in range(N):
            y, x = sampler[i, 1], sampler[i, 0]
            blocks[i, :] = hsv_image[:, y, x]

    else:
        half_win = win_size // 2
        # padding: pad top, bottom, left, right
        padded_image = np.pad(image, ((0,0), (half_win, half_win+1), (half_win, half_win+1)), mode='constant', constant_values=0)
        N = sampler.shape[0]
        blocks = np.zeros((N, C, win_size, win_size), dtype=image.dtype)
        for i in range(N):
            y, x = sampler[i, 1], sampler[i, 0]
            y += half_win
            x += half_win
            blocks[i, :, :, :] = padded_image[:, y - half_win : y - half_win + win_size,
                                             x - half_win : x - half_win + win_size]
    return blocks




def scale_loss(point_scale, therd_r):
    max_val = jt.max(point_scale, dim=1)
    min_val = jt.min(point_scale, dim=1)
    ratio = max_val / (min_val + 1e-6)
    return jt.mean(jt.maximum(ratio, therd_r) - therd_r)

# def cos_loss(output, gt, thrsh=0, weight=1):
#     dot = jt.sum(output * gt, dim=0)
#     norm_A = jt.norm(output, dim=0)
#     norm_B = jt.norm(gt, dim=0)
#     cos_sim = dot / (norm_A * norm_B + 1e-8)
#     return 1 - jt.mean(cos_sim)

import numpy as np
def cos_loss(output, gt, thrsh=0, weight=1):
    # 同样计算余弦相似度分子（已按 dim=0 求和）
    cos = jt.sum(output * gt * weight, dim=0)
    # 阈值过滤
    mask = cos < np.cos(thrsh)
    # 避免空 mask 导致 nan
    selected = cos[mask]
    if selected.numel() == 0:
        return jt.zeros(1)

    return (1 - selected).mean()


def get_smooth_loss(disp, img):
    # disparity 梯度
    grad_disp_x = jt.abs(disp[:, :, :, :-1] - disp[:, :, :, 1:])
    grad_disp_y = jt.abs(disp[:, :, :-1, :] - disp[:, :, 1:, :])

    # 图像梯度 (edge-aware)
    grad_img_x = jt.mean(jt.abs(img[:, :, :, :-1] - img[:, :, :, 1:]), dim=1, keepdims=True)
    grad_img_y = jt.mean(jt.abs(img[:, :, :-1, :] - img[:, :, 1:, :]), dim=1, keepdims=True)

    grad_disp_x *= jt.exp(-grad_img_x)
    grad_disp_y *= jt.exp(-grad_img_y)

    return grad_disp_x.mean() + grad_disp_y.mean()


def gradient_x(img, gri_s):
    return img[:, :, :-gri_s] - img[:, :, gri_s:]

def gradient_y(img, gri_s):
    return img[:, :-gri_s] - img[:, gri_s:]



#

def jt_unfold(x, kernel_size, padding=0, stride=1):
    '''
    x: [N, C, H, W]
    return: [N, C * kH * kW, L]
    '''
    N, C, H, W = x.shape
    if isinstance(kernel_size, int):
        kH, kW = kernel_size, kernel_size
    else:
        kH, kW = kernel_size

    if isinstance(padding, int):
        pH, pW = padding, padding
    else:
        pH, pW = padding

    if isinstance(stride, int):
        sH, sW = stride, stride
    else:
        sH, sW = stride

    # pad input
    x_padded = jt.nn.pad(x, [pH, pH, pW, pW])

    # calculate output spatial dimensions
    out_h = (H + 2*pH - kH) // sH + 1
    out_w = (W + 2*pW - kW) // sW + 1

    # use strided slicing and reshape to simulate unfold
    patches = []
    for i in range(0, kH):
        for j in range(0, kW):
            patch = x_padded[:, :, i:i + out_h * sH:sH, j:j + out_w * sW:sW]
            patches.append(patch)

    # concatenate to [N, C*kH*kW, out_h, out_w] then flatten last dims to [N, C*kH*kW, L]
    patches = jt.concat([p.reshape((N, C, out_h, out_w)) for p in patches], dim=1)
    patches = patches.reshape(N, C*kH*kW, out_h*out_w)

    return patches

def get_normal_smoothness(depth, img, k_size=5):
    _, H, W = img.shape

    img_gradients_x = gradient_x(img, gri_s=int(k_size/2))
    img_gradients_y = gradient_y(img, gri_s=int(k_size/2))

    # padding
    if k_size == 5:
        img_gradients_x = nn.pad(img_gradients_x, (1, 1, 0, 0))
        img_gradients_y = nn.pad(img_gradients_y, (0, 0, 1, 1))
    elif k_size == 3:
        img_gradients_x = nn.pad(img_gradients_x, (0, 1, 0, 0))
        img_gradients_y = nn.pad(img_gradients_y, (0, 0, 0, 1))

    gradient_weight = 0.5 * img_gradients_y + 0.5 * img_gradients_x
    gradient_weight = jt.exp(-jt.mean(jt.abs(gradient_weight), dim=0, keepdims=True))

    # padding for alignment
    gradient_weight = nn.pad(gradient_weight, (0, H % k_size, 0, 0))
    gradient_weight = nn.pad(gradient_weight, (0, 0, 0, W % k_size))

    # unfold
    gradient_chunks = jt_unfold(
        gradient_weight.unsqueeze(0),
        kernel_size=(k_size, k_size),
        stride=k_size,
        padding=0
    )
    gradient_chunks = jt.mean(gradient_chunks, dim=1, keepdims=True)  # (1,1,size)

    # depth pad
    depth = nn.pad(depth, (0, H % k_size, 0, 0))
    depth = nn.pad(depth, (0, 0, 0, W % k_size))

    depth_chunks = jt_unfold(depth.unsqueeze(0),kernel_size=(k_size, k_size),stride=k_size,padding=0)
    depth_var = jt.var(depth_chunks, dim=1, keepdims=True)

    return jt.mean(gradient_chunks * depth_var)

from scipy.signal import correlate
def ssim_np(imgs1, imgs2, window_size=11):

    N, C, H, W = imgs1.shape
    pad = window_size // 2

    kernel = np.ones((window_size, window_size), dtype=np.float32) / (window_size*window_size)

    imgs1_pad = np.pad(imgs1, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='reflect')
    imgs2_pad = np.pad(imgs2, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='reflect')

    def conv2d_batch(x):
        out = np.zeros((N, C, H, W), dtype=np.float32)
        for n in range(N):
            for c in range(C):
                out[n, c] = correlate(x[n, c], kernel, mode='valid')
        return out

    mu1 = conv2d_batch(imgs1_pad)
    mu2 = conv2d_batch(imgs2_pad)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = conv2d_batch(imgs1_pad * imgs1_pad) - mu1_sq
    sigma2_sq = conv2d_batch(imgs2_pad * imgs2_pad) - mu2_sq
    sigma12   = conv2d_batch(imgs1_pad * imgs2_pad) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    ssim_vals = ssim_map.mean(axis=(1,2,3))  # shape (N,)

    return ssim_vals



def depth2normal(depth, mask, camera):

    # depth: (1,H,W)
    camD = depth.permute(1,2,0)          # (H,W,1)
    mask = mask.permute(1,2,0)           # (H,W,1)
    H, W, _ = camD.shape
    # meshgrid
    h = jt.broadcast(jt.arange(H).reshape(H,1,1), (H,W,1))
    w = jt.broadcast(jt.arange(W).reshape(1,W,1), (H,W,1))

    h = h.float()
    w = w.float()

    p = jt.concat([w, h], dim=-1)        # (H,W,2)

    # principal point shift
    p[..., 0:1] -= camera.prcppoint[0] * camera.image_width
    p[..., 1:2] -= camera.prcppoint[1] * camera.image_height

    # multiply depth
    p *= camD

    # intrinsics
    K00 = fov2focal(camera.FoVy, camera.image_height)
    K11 = fov2focal(camera.FoVx, camera.image_width)
    K = jt.array([[K00, 0],[0, K11]], dtype=jt.float32)

    Kinv = jt.linalg.inv(K)

    # apply inverse intrinsic
    p = jt.matmul(p, Kinv.transpose(0,1))    # (H,W,2)

    camPos = jt.concat([p, camD], dim=-1)    # (H,W,3)

    # replicate padding
    p = nn.pad(camPos.unsqueeze(0), (0,0,1,1,1,1), mode='reflect')
    mask = nn.pad(mask.unsqueeze(0).float(), (0,0,1,1,1,1), mode='reflect').bool()

    # center point
    p_c = p[:,1:-1,1:-1,:] * mask[:,1:-1,1:-1,:]

    # 4-neighbors
    p_u = (p[:,:-2,1:-1,:] - p_c) * mask[:,:-2,1:-1,:]
    p_l = (p[:,1:-1,:-2,:] - p_c) * mask[:,1:-1,:-2,:]
    p_b = (p[:,2:,1:-1,:]  - p_c) * mask[:,2:,1:-1,:]
    p_r = (p[:,1:-1,2:,:]  - p_c) * mask[:,1:-1,2:,:]

    # cross normals
    n_ul = jt.cross(p_u, p_l)
    n_ur = jt.cross(p_r, p_u)
    n_br = jt.cross(p_b, p_r)
    n_bl = jt.cross(p_l, p_b)

    n = n_ul + n_ur + n_br + n_bl
    n = n[0]                         # (H,W,3)

    valid_mask = mask[0,1:-1,1:-1,:] # shrink mask

    # normalize
    n = n.normalize(dim=-1)

    # apply mask and arrange into (3,H,W)
    n = (n * valid_mask).permute(2,0,1)
    return n
