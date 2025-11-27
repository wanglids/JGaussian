import os
import time
import functools
import numpy as np

import jittor as jt
import jittor.nn as nn

parent_dir = os.path.dirname(os.path.abspath(__file__))


class DenseGrid(nn.Module):
    def __init__(self, channels, world_size, **kwargs):
        super().__init__()
        self.channels = channels
        self.world_size = world_size

        # Jittor 参数
        self.grid = nn.Parameter(jt.ones([1, channels, *world_size]))

    def execute(self, xyz):
        """
        xyz: global coordinates [*, 3]
        """
        shape = xyz.shape[:-1]

        # reshape
        xyz = xyz.reshape([1, 1, 1, -1, 3])

        # 计算归一化坐标
        ind_norm = (xyz - self.xyz_min) / (self.xyz_max - self.xyz_min)
        ind_norm = ind_norm.flip([-1]) * 2 - 1   # [.., 3], flip xyz→z,y,x

        # grid_sample
        out = nn.grid_sample(
            self.grid,
            ind_norm,
            mode="bilinear",
            padding_mode="border",
            align_corners=True
        )

        out = out.reshape(self.channels, -1).transpose(0, 1)
        out = out.reshape(*shape, self.channels)
        return out

    # 体素网格 resize
    def scale_volume_grid(self, new_world_size):
        if self.channels == 0:
            self.grid = nn.Parameter(jt.ones([1, self.channels, *new_world_size]))
        else:
            # Jittor interpolate
            new_grid = nn.interpolate(
                self.grid,
                size=tuple(new_world_size),
                mode="trilinear",
                align_corners=True
            )
            self.grid = nn.Parameter(new_grid)

    # 设置 AABB
    def set_aabb(self, xyz_max, xyz_min):
        self.xyz_min = jt.array(xyz_min).float32()
        self.xyz_max = jt.array(xyz_max).float32()

    def get_dense_grid(self):
        return self.grid

    @jt.no_grad()
    def __isub__(self, val):
        self.grid -= val
        return self

    def extra_repr(self):
        return f'channels={self.channels}, world_size={self.world_size}'
