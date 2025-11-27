import jittor as jt
from scene_stgs.gaussian_model_stgs import GaussianModelSTGS

def get_model_data( pc : GaussianModelSTGS, time, stage="fine"):
    means3D = pc.get_xyz
    opacity = pc._opacity

    scales = pc._scaling
    rotations = pc._rotation
    shs = pc.get_features

    if stage == "coarse" :
        means3D_final, scales_final, rotations_final, opacity_final = means3D, scales, rotations, opacity
    else:
        means3D_final, scales_final, rotations_final, opacity_final, _ = pc._deformation(means3D, scales, 
                                                                 rotations, opacity, shs,
                                                                 time)

    scales_final = pc.scaling_activation(scales_final)
    rotations_final = pc.rotation_activation(rotations_final)
    opacity = pc.opacity_activation(opacity_final)

    return means3D_final,scales_final,rotations_final,opacity