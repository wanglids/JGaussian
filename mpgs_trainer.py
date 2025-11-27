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
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer_normal import render
import sys
from scene_mpgs import SceneMpgs, GaussianModelMpgs
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import time
from scene_mpgs.external_mpgs import get_add_point, MutiPlane_init, get_depth_mask, get_vector, error_map, gaussian_decomp, cos_loss,get_normal_smoothness,scale_loss,depth2normal
import numpy as np

try:
    from tensorboardX import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False
jt.flags.use_cuda = 1

import cv2

def save_image(mat,path):
    mat = mat.transpose(1,2,0)
    mat = mat[:,:,[2,1,0]].clamp(0,1) * 255
    cv2.imwrite(path,mat.numpy().astype(np.uint8))

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint,sample_iterations, vial_view, with_normal, debug_from):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModelMpgs(dataset.sh_degree)
    scene = SceneMpgs(dataset, gaussians,vial_view = vial_view)
    # gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = jt.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = jt.array(bg_color, dtype=jt.float32)

    # iter_start = torch.cuda.Event(enable_timing = True)
    # iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1


    # code # 
    if not viewpoint_stack:
        viewpoint_stack = scene.getTrainCameras().copy()

    resample_num = 2
    all_init_xyz = []
    all_init_features = []

    for num in range(resample_num):
        idx = randint(0, len(viewpoint_stack) - 1)
        resample_cam = viewpoint_stack[idx]

        xyz = gaussians.get_xyz.detach().numpy()
        file_name = resample_cam.image_name[:-4]
        monodepth = resample_cam.depth        
        init_xyz, init_features = MutiPlane_init(monodepth, xyz, resample_cam, plane_num=16,
                                            sample_size=args.sample_win_size, muti_mode=args.muti_mode,
                                            itera_num=num)
        
        all_init_xyz.append(init_xyz)
        all_init_features.append(init_features)

    init_xyz_total = np.concatenate(all_init_xyz, axis=0)
    init_features_total = np.concatenate(all_init_features, axis=0)

    gaussians.init_MutiPlane(init_xyzs=init_xyz_total, init_features=init_features_total)
    gaussians.training_setup(opt)
    del all_init_xyz, all_init_features
    jt.gc() 

    # end #

    for iteration in range(first_iter, opt.iterations + 1):        

        gaussians.update_learning_rate(iteration)
        if iteration < opt.densify_until_iter:
            gaussians.reset_viewspace_point()

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = jt.array(bg_color, dtype=jt.float32)
        
        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # if iteration % 500 == 0:
        #     save_image(image,f"test/{iteration}.png")

        # Loss
        gt_image = viewpoint_cam.original_image

        losses = {}

        losses['image'] = l1_loss(image, gt_image)
        
        if opt.lambda_dssim != 0 and iteration > opt.densify_until_iter:
            losses['simm'] = 1.0 - ssim(image, gt_image)

 
        losses['scale'] = scale_loss(gaussians.get_scaling, therd_r=jt.array([10.0]))

        if iteration < 3000:
            lambda_normal = 0.00001
            lambda_normal_local = 0.001
        else:
            lambda_normal = 0.00001*10
            lambda_normal_local = 0.001*10


        normal = render_pkg["normal"]
        losses['local_nomal'] = get_normal_smoothness(normal, gt_image, k_size=3)

        if with_normal:
            opac = render_pkg["alpha"]
            mask_vis = (opac.detach() > 1e-5)
            d2n = depth2normal(render_pkg['depth'], mask_vis, viewpoint_cam)
            losses['normal'] = cos_loss(d2n, normal, thrsh=np.pi * 1 / 10000, weight=1)

        loss_weights = {'image': 1.0, 'simm': opt.lambda_dssim, 'scale': 0.2, "normal": lambda_normal,"local_nomal": lambda_normal_local}

        loss = sum([loss_weights[k] * v for k, v in losses.items()])


        gaussians.optimizer.backward(loss)
        
        if iteration < opt.densify_until_iter:
            viewspace_point_tensor_grad = gaussians.get_viewspace_point_grad()
        update_flag = False

        with jt.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}",
                                          "Point":f"{gaussians.get_xyz.shape}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, losses['image'], loss, l1_loss, testing_iterations, scene, render, (pipe, background))
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification

            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                def max(a,b):
                    return jt.where(a>b,a,b)
                gaussians.max_radii2D[visibility_filter] = max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)

                
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                    update_flag = True
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 100 if iteration > opt.opacity_reset_interval else None
                    gaussians.rescale(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                    update_flag = True

                if iteration >= 1000 and iteration <= 3000 and iteration % 1000 == 0:
                    gaussians.prune_point_mpgs_jt(num=args.prune_num1, std=args.prune_std1, planer_numer=16)
                    update_flag = True
                elif iteration > 3000 and iteration % 2000 == 0 and iteration < opt.densify_until_iter - 2000:
                    gaussians.prune_point_mpgs_jt(num=args.prune_num2, std=args.prune_std2, planer_numer=16)
                    update_flag = True

                if (iteration in checkpoint_iterations):
                    print("\n[ITER {}] Saving Checkpoint".format(iteration))
                    jt.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
        
            ## code ##
            if iteration in sample_iterations:
                print("resample !!  ", iteration)
                Gaussian_mask = np.zeros(gaussians.get_xyz.shape[0])
                masks = []
                val_cams = []
                for num in range(resample_num):
                    idx = randint(0, len(viewpoint_stack) - 1)
                    val_cams.append(viewpoint_stack[idx])

                for index, viewpoint_cam in enumerate(val_cams):
                    render_pkg = render(viewpoint_cam, gaussians, pipe, background)
                    image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg[
                        "viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

                    render_depth = render_pkg["depth"]
                    mono_depth = viewpoint_cam.depth
                    if mono_depth.shape != render_depth.shape:
                        mono_depth = cv2.resize(mono_depth, [render_depth.shape[2], render_depth.shape[1]])

                    mask = get_depth_mask(render_depth.detach().numpy()[0], mono_depth)

                    error_mask = error_map(image, viewpoint_cam.original_image, static_factor=0.2)
                    mask[error_mask != 0] = 1
                    masks.append(mask)
                    Gaussian_mask_t = get_add_point(viewpoint_cam, gaussians.get_xyz, mask)
                    del error_mask,mask

                    Gaussian_mask = Gaussian_mask + Gaussian_mask_t

                Gaussian_mask[Gaussian_mask < 2] = 0

                decomp_mask = Gaussian_mask[Gaussian_mask != 0]
                # decomp_mask = np.array(decomp_mask, dtype=torch.long)
                for i, view in enumerate(val_cams):
                    input_mask = masks[i]
                    gaussian_decomp(gaussians, view, input_mask, decomp_mask)

                # xyzs = gaussians.get_xyz[Gaussian_mask != 0]
                mask = Gaussian_mask != 0         
                indices = jt.nonzero(mask).squeeze(1)
                xyzs = gaussians.get_xyz[indices] 

                max_depth = gaussians.get_xyz.max() * 0.95
                win_sizes = [1, 7, 21]
                xyz_vector = get_vector(val_cams, xyzs, max_depth, split_num=5, win_sizes=win_sizes)

                gaussians.reset_xyz(jt.array(xyz_vector), decomp_mask)

                ill_scale_mask = gaussians.get_scaling.min(dim=1) < 1e-8
                false_count = (ill_scale_mask == True).sum()
                if false_count != 0:
                    print(iteration, false_count)
                    gaussians.removeScale(ill_scale_mask)
                
                update_flag = True
            # ## end ##


        # Optimizer step
        if iteration < opt.iterations:
            # if iteration >= 600:
            #     points_old = gaussians.optimizer.param_groups[0]['params'][0].clone()
            if not update_flag:
                gaussians.optimizer.step()
            # if iteration >= 600:

            #     points_new = gaussians.optimizer.param_groups[0]['params'][0].clone()
            #     print((points_new - points_old).nonzero().shape)
            #     breakpoint()
                
            gaussians.optimizer.zero_grad()
            jt.gc()

                

            

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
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

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, testing_iterations, scene : SceneMpgs, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = jt.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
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
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity.numpy(), iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--sample_iterations", nargs="+", type=int, default=[3000, 9000, 13000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--with_normal", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--expname", type=str, default="./output/test")
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--muti_mode",type=str,default = "neighbor")
    parser.add_argument("--sample_win_size",type=int,default = 20)
    parser.add_argument("--prune_num1",type=int,default = 10)
    parser.add_argument("--prune_std1",type=float,default = 2.0)
    parser.add_argument("--prune_num2",type=int,default = 100)
    parser.add_argument("--prune_std2",type=float,default = 4.0)
    parser.add_argument("--vial_view",nargs="+", type=int,default = [0,14])
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    if args.configs:
        import mmengine
        from utils.params_utils import merge_hparams
        config = mmengine.Config.fromfile(args.configs)
        args = merge_hparams(args, config)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    
    args.densification_interval = 100
    args.iterations = 30000
    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    start_time = time.time()
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint,args.sample_iterations,args.vial_view, args.with_normal, args.debug_from)
    end_time = time.time()
    duration = end_time-start_time
    minutes = duration / 60

    training_time = f"{minutes:.2f} min"

    with open(args.model_path + "/time.txt", "w") as f:
        f.write(training_time)

    # All done
    print("\nTraining complete.")
