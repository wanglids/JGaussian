#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import jittor as jt
from random import randint
import random
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer_4dgs import render
import sys
from scene_stgs import SceneSTGS, GaussianModelSTGS
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
import numpy as np
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from scene_stgs.arguments_stgs import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from scene_4dgs.loader_utils import FineSampler, get_stamp_list
from jittor.dataset import DataLoader,Dataset
from scene_stgs.getData import get_model_data
from scene_stgs.external import get_sample_point,warp_point,get_add_point,quat_mult,build_rotation,sklearn_knn,scale_loss, weighted_l2_loss_v2

import time
try:
    from tensorboardX import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

jt.flags.use_cuda = 1


class SimpleListDataset(Dataset):
    def __init__(self, data_list):
        super().__init__()
        self.data = data_list

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)


def scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, gaussians, scene,stage,tb_writer,train_iter):
    first_iter = 0

    gaussians.training_setup(opt)
    if checkpoint:
        if stage == "coarse" and stage not in checkpoint:
            print("start from fine stage, skip coarse stage.")
        if stage in checkpoint:
            (model_params, first_iter) = jt.load(checkpoint)
            gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = jt.array(bg_color, dtype=jt.float32)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    final_iter = train_iter
    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1
    

    # ######  #######  add 
    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    if not viewpoint_stack and not opt.dataloader:
        # dnerf's branch
        viewpoint_stack = [i for i in train_cams]
        temp_list = copy.deepcopy(viewpoint_stack)
    # 
    batch_size = opt.batch_size
    print("data loading done")
   
    viewpoint_stack = scene.getTrainCameras()
    N_cam = len(viewpoint_stack)
    if stage == "coarse" and opt.zerostamp_init:
        load_in_memory = True
        temp_list = get_stamp_list(viewpoint_stack,0)
        viewpoint_stack = temp_list.copy()
    else:
        shuffle_idx = np.random.permutation(N_cam)
        ptr = 0
        load_in_memory = False 


    count = 0
    iter_finetune = 0.5

    for iteration in range(first_iter, final_iter + 1):        
        gaussians.update_learning_rate(iteration)
        if iteration < opt.densify_until_iter:
            gaussians.reset_viewspace_point()

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if load_in_memory:
            idx = 0
            choice = np.random.choice(len(viewpoint_stack), size=batch_size, replace=False)
            viewpoint_cams = [viewpoint_stack[i] for i in choice]
            
        else:
            if ptr + batch_size >= N_cam:
                shuffle_idx = np.random.permutation(N_cam)
                ptr = 0

            batch_idx = shuffle_idx[ptr : ptr + batch_size]
            ptr += batch_size

            viewpoint_cams = [viewpoint_stack[i] for i in batch_idx]

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = jt.rand((3)) if opt.random_background else background


        images = []
        gt_images = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []

        # print(len(viewpoint_cams))
        for viewpoint_cam in viewpoint_cams:
            render_pkg = render(viewpoint_cam, gaussians, pipe, bg,stage=stage,cam_type = scene.dataset_type)
            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
            images.append(image.unsqueeze(0))

            if scene.dataset_type!="PanopticSports":
                gt_image = viewpoint_cam.original_image
            else:
                gt_image  = viewpoint_cam['image']


            gt_images.append(gt_image.unsqueeze(0))
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)



        
        radii = jt.concat(radii_list, 0).max(dim=0)
        visibility_filter = jt.concat(visibility_filter_list, 0).any(dim=0)
        image_tensor = jt.concat(images, 0)
        gt_image_tensor = jt.concat(gt_images, 0)

        # Loss
        psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
        
        losses = {}
        losses['image'] = l1_loss(image_tensor, gt_image_tensor[:,:3,:,:])

        # Ll1 = l1_loss(image_tensor, gt_image_tensor[:,:3,:,:])
        # loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

        # loss = Ll1
        if stage == "fine" and hyper.time_smoothness_weight != 0:
            losses['tv'] =  gaussians.compute_regulation(hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight)
        if opt.lambda_dssim != 0:
            losses['simm'] = opt.lambda_dssim * (1.0- ssim(image_tensor,gt_image_tensor))

        if opt.lambda_ani != 0:
            losses['ani'] = scale_loss(gaussians.get_scaling, thr=10.0)



        if stage == "fine" and iteration > final_iter*iter_finetune and viewpoint_cams[0].time!=0:

            xyz = gaussians.get_xyz.detach().numpy()
            N = xyz.shape[0]

            move_mask = np.zeros((N,), dtype=np.float32)

            flow_samplers = []
            sampler_masks = []

            for viewpoint in viewpoint_cams:
                per_time = jt.array(viewpoint.per_time).repeat(gaussians.get_xyz.shape[0],1)
                per_xyz, per_scales, per_rotations, per_opacity = get_model_data(gaussians, per_time,
                                                                                    stage="get_data")
                with jt.no_grad():
                    mask, sampler, sampler_mask, flow_sampler, flow_mask = get_sample_point(viewpoint,per_xyz)

                sampler_masks.append(sampler_mask)

                flow_samplers.append(flow_sampler)

                move_mask += flow_mask

            move_mask[move_mask!=0] = 1
            for fm in range(len(flow_samplers)):
                flow_samplers[fm][move_mask==0] = 0


            if opt.lambda_tem != 0:
                segs = []
                for viewpoint_cam in viewpoint_cams:
                    seg = warp_point(viewpoint_cam, per_xyz)
                    move_mask_jt = jt.array(move_mask, dtype=jt.float32).unsqueeze(1).expand(seg.shape)

                    seg = jt.where(move_mask_jt == 0, jt.zeros_like(seg), seg)
                    segs.append(seg)

                segs_all = jt.concat(segs, dim=0)
                flow_samplers_jt = [jt.array(f, dtype=jt.float32) for f in flow_samplers]
                flow_samplers_all = jt.concat(flow_samplers_jt, dim=0)
                losses['tem'] = l1_loss(segs_all, flow_samplers_all)


            if opt.lambda_loc != 0:
                    
                move_mask_jt = jt.array(move_mask, dtype=jt.float32)
                mask = move_mask_jt > 0.5  # jt.Var, dtype=bool

                fg_pts = gaussians.get_xyz[mask]
                fg_rot = gaussians.get_rotation[mask]

                # 对 per_rotations 和 per_xyz 做同样处理
                prev_inv_rot_fg = per_rotations[mask].stop_grad()  # 对应 detach()
                per_fg_xyz = per_xyz[mask].stop_grad()

                if per_fg_xyz.shape[0] == 0:
                    losses['loc'] = jt.array(0)
                else:
                    rel_rot = quat_mult(fg_rot, prev_inv_rot_fg)
                    rot = build_rotation(rel_rot)

                    neighbor_sq_dist, neighbor_indice = sklearn_knn(per_fg_xyz.detach().numpy(), 20)
                    neighbor_weight = np.exp(-2000 * neighbor_sq_dist+1e-6)


                    neighbor_indices = jt.array(neighbor_indice, dtype=jt.int32)
                    neighbor_weight = jt.array(neighbor_weight)
                    neighbor_pts = fg_pts[neighbor_indices]

                    curr_offset = neighbor_pts - fg_pts[:, None]
                    curr_offset_in_prev_coord = (rot.transpose(2, 1)[:, None] @ curr_offset[:, :, :, None]).squeeze(-1)

                    prev_offset = per_fg_xyz[neighbor_indices] - per_fg_xyz[:, None]

                    neighbor_weight = neighbor_weight[..., None] 
                    loss_rigid = weighted_l2_loss_v2(curr_offset_in_prev_coord, prev_offset,
                                                        neighbor_weight)

                    loss_rot = weighted_l2_loss_v2(rel_rot[neighbor_indices], rel_rot[:, None],
                                                        neighbor_weight)

                    losses['loc'] = loss_rigid+loss_rot



        loss_weights = {'image': 1-opt.lambda_dssim, 'tv': 1.0, 'simm': opt.lambda_dssim, 'lpips': opt.lambda_lpips, 'ani': opt.lambda_ani,'tem': opt.lambda_tem,'loc': opt.lambda_loc}
        loss = sum([loss_weights[k] * v for k, v in losses.items()])

        gaussians.optimizer.backward(loss)
        
        # viewspace_point_tensor_grad = 0
        # for viewpoint_cam in viewpoint_cams:
        if iteration < opt.densify_until_iter:
            viewspace_point_tensor_grad = gaussians.get_viewspace_point_grad()

        if jt.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)

        # if iteration >= opt.densify_until_iter:
            # viewspace_point_tensor_grad = gaussians.get_viewspace_point_grad()

        update_flag = False

        with jt.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            # ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            total_point= gaussians.get_xyz.shape[0]
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}",
                                        "psnr": f"{psnr_:.{2}f}",
                                        "point":f"{total_point}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, losses['image'], loss, l1_loss, testing_iterations, scene, render, (pipe, background), stage, scene.dataset_type)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration,stage)


            # Densification

            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                def max(a,b):
                    return jt.where(a>b,a,b)
                gaussians.max_radii2D[visibility_filter] = max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)


                if stage == "coarse":
                    opacity_threshold = opt.opacity_threshold_coarse
                    densify_threshold = opt.densify_grad_threshold_coarse
                else:    
                    opacity_threshold = opt.opacity_threshold_fine_init - iteration*(opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after)/(opt.densify_until_iter)  
                    densify_threshold = opt.densify_grad_threshold_fine_init - iteration*(opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after)/(opt.densify_until_iter )  


                if  iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 and gaussians.get_xyz.shape[0]<360000:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold, 5, 5, scene.model_path, iteration, stage)
                    update_flag = True

                if  iteration > opt.pruning_from_iter and iteration % opt.pruning_interval == 0 and gaussians.get_xyz.shape[0]>200000:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.prune(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                    update_flag = True


                if stage == "coarse":
                    if iteration > opt.densify_from_iter and iteration % 500 == 0:
                        gaussians.geometry_prune_point(opt.coarse_neighbors,opt.coarse_std)
                        update_flag = True
                else:
                    if iteration > 1500 and iteration % 1000 == 0 and iteration < opt.densify_until_iter-3000:
                        gaussians.geometry_prune_point(opt.fine_neighbors,opt.fine_std)
                        update_flag = True

                if iteration % opt.opacity_reset_interval == 0:
                    gaussians.reset_opacity()

                if (iteration in saving_iterations):
                    print("\n[ITER {}] Saving Checkpoint".format(iteration))
                    jt.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
            
            if (iteration == 3000 or iteration == 12000) and stage == "fine":

                t_time = jt.array(viewpoint_cams[0].per_time).repeat(gaussians.get_xyz.shape[0],1)
                add_xyz, _, _, _ = get_model_data(gaussians, t_time,stage="get_data")
                near_mask = get_add_point(viewpoint_cams[0],add_xyz)
                gaussians.motion_splitting(near_mask)
                update_flag = True


        # Optimizer step
        if iteration < opt.iterations:
            if not update_flag:
                gaussians.optimizer.step()
            gaussians.optimizer.zero_grad()

    jt.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
    print("\n[ITER {}] Saving Gaussians".format(iteration))
    scene.save(iteration,stage)
            

def prepare_output_and_logger(expname):    
    if not args.model_path:
        # if os.getenv('OAR_JOB_ID'):
        #     unique_str=os.getenv('OAR_JOB_ID')
        # else:
        #     unique_str = str(uuid.uuid4())
        unique_str = expname

        args.model_path = os.path.join("./output/", unique_str)
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, testing_iterations, scene : SceneSTGS, renderFunc, renderArgs, stage, dataset_type):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        # validation_configs = ({f'{stage}_name': 'test', 'cameras' : scene.getTestCameras()}, 
        #                       {f'{stage}_name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        validation_configs = ({'name': 'test', 'cameras' : [scene.getTestCameras()[idx % len(scene.getTestCameras())] for idx in range(10, 5000, 299)]},
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(10, 5000, 299)]})



        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = jt.clamp(renderFunc(viewpoint, scene.gaussians,stage=stage, cam_type=dataset_type, *renderArgs)["render"], 0.0, 1.0)
                    if dataset_type == "PanopticSports":
                        gt_image = jt.clamp(viewpoint["image"], 0.0, 1.0)
                    else:
                        gt_image = jt.clamp(viewpoint.original_image, 0.0, 1.0)

                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None].numpy(), global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None].numpy(), global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double().item()
                    psnr_test += psnr(image, gt_image).mean().double().item()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    # breakpoint()
                    tb_writer.add_scalar(stage + "/"+config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(stage + "/"+config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram(f"{stage}/scene/opacity_histogram", scene.gaussians.get_opacity.numpy(), iteration)
            tb_writer.add_scalar(f'{stage}/deformation_rate', scene.gaussians._deformation_table.sum()/scene.gaussians.get_xyz.shape[0], iteration)
            tb_writer.add_scalar(f'{stage}/total_points', scene.gaussians.get_xyz.shape[0], iteration)


def training(dataset, hyper, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, expname):
    # first_iter = 0
    tb_writer = prepare_output_and_logger(expname)
    gaussians = GaussianModelSTGS(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    scene = SceneSTGS(dataset, gaussians, load_coarse=None)
    # (lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
    print("opt",opt.coarse_iterations)

    scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
                             checkpoint_iterations, checkpoint, debug_from,
                             gaussians, scene, "coarse", tb_writer, opt.coarse_iterations)
    scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
                         checkpoint_iterations, checkpoint, debug_from,
                         gaussians, scene, "fine", tb_writer, opt.iterations)


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--expname", type=str, default = "")
    parser.add_argument("--configs", type=str, default = "")



    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    

    if args.configs:
        import mmengine
        from scene_4dgs.params_utils import merge_hparams
        config = mmengine.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    print("Optimizing " + args.model_path)
    print("model_path",args.model_path)
    

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    start_time = time.time()
    # training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
    training(lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args.expname)

    end_time = time.time()
    duration = end_time-start_time
    minutes = duration / 60

    training_time = f"{minutes:.2f} min"
   
    with open(args.model_path + "/time.txt", "w") as f:
        f.write(training_time)

    # All done
    print("\nTraining complete.")
