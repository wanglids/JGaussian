import copy
import numpy as np
import cv2
import jittor as jt
import numpy as np
from sklearn.neighbors import KDTree
from plyfile import PlyElement,PlyData
import os


def build_rotation(q):
    norm = jt.sqrt(q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2] + q[:, 3] * q[:, 3])
    q = q / norm[:, None]
    rot = jt.zeros((q.size(0), 3, 3))
    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]
    rot[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rot[:, 0, 1] = 2 * (x * y - r * z)
    rot[:, 0, 2] = 2 * (x * z + r * y)
    rot[:, 1, 0] = 2 * (x * y + r * z)
    rot[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rot[:, 1, 2] = 2 * (y * z - r * x)
    rot[:, 2, 0] = 2 * (x * z - r * y)
    rot[:, 2, 1] = 2 * (y * z + r * x)
    rot[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return rot


def world_to_view_screen_jittor(pts3D, K, RT_cam2):
    # print("pts3D",pts3D.max(), pts3D.min())
    wrld_X = jt.matmul(RT_cam2, pts3D)  # (B,4,N)
    xy_proj = jt.matmul(K, wrld_X)      # (B,4,N)

    # Safe division by z
    z = xy_proj[:, 2:3, :]              # (B,1,N)
    mask = z.abs() < 1e-2
    z_safe = jt.where(mask, jt.ones_like(z)*1e-2, z)

    # Projected coordinates
    sampler = jt.concat([xy_proj[:, 0:2, :] / z_safe, xy_proj[:, 2:3, :]], dim=1)

    # Set invalid points to -10 (no in-place)
    invalid_mask = mask.repeat(1,3,1)
    sampler = jt.where(invalid_mask, jt.ones_like(sampler)*-10, sampler)

    return sampler  # (B,4,N)

def get_pixel_grids(height, width):
    with jt.no_grad():
        # texture coordinate
        x_linspace = jt.linspace(0, width - 1, width).view(1, width).expand(height, width)
        y_linspace = jt.linspace(0, height - 1, height).view(height, 1).expand(height, width)
        x_coordinates = x_linspace.contiguous().view(-1)
        y_coordinates = y_linspace.contiguous().view(-1)
        ones = jt.ones(height * width)
        indices_grid = jt.stack([x_coordinates, y_coordinates, ones, jt.ones(height * width)], dim=0)
    return indices_grid

def my_view_to_world_coord(pts3D, K_inv, RTinv_cam1, xyzs):
    # PERFORM PROJECTION
    # Project the world points into the new view
    projected_coors = xyzs * pts3D
    projected_coors[:, -1, :] = 1
    cam1_X = K_inv.bmm(projected_coors)
    wrld_X = RTinv_cam1.bmm(cam1_X)
    return wrld_X

def get_add_point(view_camera, xyz):
    
    temp_R = copy.deepcopy(view_camera.R).T
    temp_T = copy.deepcopy(view_camera.T)
    R = np.eye(4)
    R[:3,:3] = temp_R
    R[:3,3] = temp_T

    H, W = view_camera.original_image.shape[1], view_camera.original_image.shape[2]

    K = np.eye(4)
    K[0,2] = W / 2
    K[1,2] = H / 2
    K[0,0] = view_camera.focal[0]
    K[1,1] = view_camera.focal[1]

    # 投影到屏幕
    N = xyz.shape[0]
    xyz_h = np.concatenate([xyz, np.ones((N,1))], axis=1)
    pix = world_to_view_screen_numpy(xyz_h, K, R)

    # 屏幕坐标裁剪
    sampler = np.zeros_like(pix[:, :2], dtype=int)
    sampler[:,0] = np.clip(pix[:,0], 0, W-1)
    sampler[:,1] = np.clip(pix[:,1], 0, H-1)

    # Motion mask
    flow = copy.deepcopy(view_camera.flow)
    if hasattr(flow, 'detach'):
        flow = flow.detach().numpy()
    flow_p = np.sum(flow, axis=0)             # shape -> (H,W)
    flow_p = (np.abs(flow_p) > 0.5).astype(np.uint8)
    flow_p = cv2.dilate(flow_p, np.ones((5,5), np.uint8), iterations=1)

    # Grid mask
    wind = 3
    image = np.zeros((H,W), dtype=np.uint8)
    image[np.linspace(0,H-1,int(H/wind)-1).astype(int), :] = 1
    image[:, np.linspace(0,W-1,int(W/wind)-1).astype(int)] += 1

    # valid mask
    valid_mask = (flow_p[sampler[:,1], sampler[:,0]] != 0) & (image[sampler[:,1], sampler[:,0]] == 2)
    sampler_w = sampler[valid_mask]

    # 所有 motion & grid ==2 的像素
    sampler_mask = np.column_stack(np.where((flow_p != 0) & (image == 2)))

    if len(sampler_w) == 0 or len(sampler_mask) == 0:
        return np.array([], dtype=int)

    # KDTree 查询最近点
    kdtree = KDTree(sampler_w)
    _, indices = kdtree.query(sampler_mask, k=1)
    near_point_mask = indices[:,0]

    return near_point_mask

def world_to_view_screen_numpy(pts3D, K, RT):

    pts_cam_h = (RT @ pts3D.T).T       # (N,4)
    # 投影到图像平面
    pts_proj_h = (K @ pts_cam_h.T).T     # (N,4)
    # 避免除以0
    z = pts_proj_h[:, 2:3].copy()        # (N,1)
    mask = np.abs(z) < 1e-2
    z_safe = z.copy()
    z_safe[mask[:,0]] = 1e-2

    # 屏幕坐标
    sampler = np.zeros((pts3D.shape[0], 3))
    sampler[:, 0] = pts_proj_h[:, 0] / z_safe[:, 0]
    sampler[:, 1] = pts_proj_h[:, 1] / z_safe[:, 0]
    sampler[:, 2] = pts_proj_h[:, 2]

    # 无效点置-10
    sampler[mask[:,0]] = -10

    return sampler


def get_sample_point(view_camera,xyz):

    temp_R = copy.deepcopy(view_camera.R)
    temp_T = copy.deepcopy(view_camera.T)

    temp_R = np.transpose(temp_R)
    R = np.eye(4)
    R[:3, :3] = temp_R
    R[:3, 3] = temp_T

    H, W = view_camera.original_image.shape[1], view_camera.original_image.shape[2]

    K = np.eye(4)
    K[0, 2] = view_camera.focal[2]
    K[1, 2] = view_camera.focal[3]
    K[0, 0] = view_camera.focal[1]
    K[1, 1] = view_camera.focal[0]

    src_xyz_t = xyz.detach().numpy()
    xyz_h = np.concatenate([src_xyz_t, np.ones((src_xyz_t.shape[0], 1))], axis=1)  # (N,4)

    pix = world_to_view_screen_numpy(xyz_h, K, R)
    sampler = pix[:, :2].astype(np.int32)
    depth = pix[:, 2]


    sampler[:, 0] = np.clip(sampler[:, 0], 0, W - 1)
    sampler[:, 1] = np.clip(sampler[:, 1], 0, H - 1)

    H, W = view_camera.original_image.shape[1], view_camera.original_image.shape[2]
    
    mask = np.zeros((H, W), dtype=np.float32)
    mask[sampler[:, 1], sampler[:, 0]] = 255    

    sampler_mask = np.ones((sampler.shape[0], 1), dtype=np.float32)
    out_mask = (sampler[:,0] >= W) | (sampler[:,0] < 0) | (sampler[:,1] >= H) | (sampler[:,1] < 0)
    sampler_mask[out_mask, 0] = 0

    flow = copy.deepcopy(view_camera.flow).detach().numpy()  # [H,W,2]
    flow = np.transpose(flow, (1, 2, 0))
    x_grid = np.tile(np.arange(W), (H, 1))
    y_grid = np.tile(np.arange(H).reshape(-1, 1), (1, W))
    pixel_grid = np.stack([y_grid, x_grid], axis=2)

    flow_axis = flow + pixel_grid

    flow_sum = flow.sum(axis=2)
    flow_mask_all = ((flow_sum > 0.5) | (flow_sum < -0.5)).astype(np.float32)

    flow_sampler = flow_axis[sampler[:, 1], sampler[:, 0]]
    flow_mask = flow_mask_all[sampler[:, 1], sampler[:, 0]]

    return mask,sampler,sampler_mask,flow_sampler,flow_mask

  

def warp_point(view_camera, xyz):
    temp_R = copy.deepcopy(view_camera.R)
    temp_T = copy.deepcopy(view_camera.T)

    temp_T[0] *= -1


    R_mat = jt.array(np.eye(4, dtype=np.float32))
    R_mat[:3, :3] = jt.array(temp_R, dtype=jt.float32)
    R_mat[:3, 3] = jt.array(temp_T, dtype=jt.float32)
    R_mat = jt.linalg.inv(R_mat)

    H, W = view_camera.original_image.shape[1], view_camera.original_image.shape[2]

    # 构建 4x4 内参矩阵
    K_mat = jt.array(np.eye(4, dtype=np.float32))
    K_mat[0, 0] = view_camera.focal[0]
    K_mat[1, 1] = view_camera.focal[1]
    K_mat[0, 2] = W / 2
    K_mat[1, 2] = H / 2

    N = xyz.shape[0]
    src_xyz_t = xyz.unsqueeze(0).permute(0, 2, 1)              # (1,3,N)
    tempdata = jt.ones((src_xyz_t.shape[0], 1, src_xyz_t.shape[2]))  # (1,1,N)
    src_xyz = jt.concat((src_xyz_t, tempdata), dim=1)          # (1,4,N)

    K_mat = K_mat.unsqueeze(0)  # (1,4,4)
    R_mat = R_mat.unsqueeze(0)  # (1,4,4)

    xyz_sampler = world_to_view_screen_jittor(src_xyz, K=K_mat, RT_cam2=R_mat)

    sampler = xyz_sampler[0, 0:2, :].transpose(1, 0)  # (N,2)

    # swap x,y
    sampler_t = jt.zeros_like(sampler)
    sampler_t[:, 0] = sampler[:, 1]
    sampler_t[:, 1] = sampler[:, 0]

    # clip 防越界
    sampler_t[:, 0] = jt.clamp(sampler_t[:, 0], 0, H - 1)
    sampler_t[:, 1] = jt.clamp(sampler_t[:, 1], 0, W - 1)

    return sampler_t


def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def quat_mult(q1, q2):
    w1, x1, y1, z1 = q1.T
    w2, x2, y2, z2 = q2.T
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return jt.stack([w, x, y, z]).T

# def o3d_knn(pts, num_knn):
#     indices = []
#     sq_dists = []
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(pts, np.float64))
#     pcd_tree = o3d.geometry.KDTreeFlann(pcd)
#     for p in pcd.points:
#         [_, i, d] = pcd_tree.search_knn_vector_3d(p, num_knn + 1)
#         indices.append(i[1:])
#         sq_dists.append(d[1:])
#     return np.array(sq_dists), np.array(indices)

def sklearn_knn(pts, num_knn):
    pts = np.asarray(pts, dtype=np.float32)

    tree = KDTree(pts, leaf_size=40)

    dist, idx = tree.query(pts, k=num_knn+1)

    dist = dist[:, 1:]
    idx  = idx[:, 1:]

    return dist, idx


def calculate_total_size_of_files(folders):
    total_size = 0

    for folder_name in folders:
        deformation_path = os.path.join(folder_name, "./point_cloud/coarse_iteration_3000/deformation.pth")
        point_cloud_path = os.path.join(folder_name, "./point_cloud/coarse_iteration_3000/point_cloud.ply")
        # print(point_cloud_path)
        if os.path.exists(deformation_path):
            deformation_size = os.path.getsize(deformation_path) / (1024 * 1024)
            total_size += deformation_size

        if os.path.exists(point_cloud_path):
            point_cloud_size = os.path.getsize(point_cloud_path) / (1024 * 1024)
            total_size += point_cloud_size

    return total_size



def scale_loss(point_scale, thr):
    max_v = jt.max(jt.abs(point_scale), dim=1)[0]
    min_v = jt.min(jt.abs(point_scale), dim=1)[0]
    ratio = max_v / (min_v + 1e-6)
    thr_v = jt.full_like(ratio, thr)
    return jt.mean(jt.maximum(ratio, thr_v) - thr)


def weighted_l2_loss_v2(x, y, w):
    # x, y, w: jt.Var
    return jt.sqrt(((x - y) ** 2).sum(-1) * w + 1e-8).mean()
    