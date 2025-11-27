import abc
import os
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import jittor as jt
import jittor.nn as nn


# ---------- TV Regularizers ---------- #

def compute_plane_tv(t):
    batch_size, c, h, w = t.shape
    count_h = batch_size * c * (h - 1) * w
    count_w = batch_size * c * h * (w - 1)

    h_tv = jt.sqr(t[..., 1:, :] - t[..., :h-1, :]).sum()
    w_tv = jt.sqr(t[..., :, 1:] - t[..., :, :w-1]).sum()

    return 2 * (h_tv / count_h + w_tv / count_w)


def compute_plane_smoothness(t):
    batch_size, c, h, w = t.shape

    first_diff = t[..., 1:, :] - t[..., :h-1, :]
    second_diff = first_diff[..., 1:, :] - first_diff[..., :h-2, :]

    return jt.sqr(second_diff).mean()


# ---------- Base Regularizer ---------- #
class Regularizer:
    def __init__(self, reg_type, initialization):
        self.reg_type = reg_type
        self.initialization = initialization
        self.weight = float(initialization)
        self.last_reg = None

    def step(self, global_step):
        pass

    def report(self, d):
        if self.last_reg is not None:
            d[self.reg_type].update(float(self.last_reg))

    def regularize(self, *args, **kwargs):
        out = self._regularize(*args, **kwargs) * self.weight
        self.last_reg = out.stop_grad()   # Jittor 替代 detach()
        return out

    @abc.abstractmethod
    def _regularize(self, *args, **kwargs):
        raise NotImplementedError()

    def __str__(self):
        return f"Regularizer({self.reg_type}, weight={self.weight})"


# ---------- TV on Planes ---------- #
class PlaneTV(Regularizer):
    def __init__(self, initial_value, what='field'):
        if what not in {'field', 'proposal_network'}:
            raise ValueError
        name = f'planeTV-{what[:2]}'
        super().__init__(name, initial_value)
        self.what = what

    def _regularize(self, model, **kwargs):
        if self.what == 'field':
            multi_res_grids = model.field.grids
        else:
            multi_res_grids = [p.grids for p in model.proposal_networks]

        total = 0
        for grids in multi_res_grids:
            if len(grids) == 3:
                spatial_grids = [0, 1, 2]
            else:
                spatial_grids = [0, 1, 3]

            for gid in spatial_grids:
                total += compute_plane_tv(grids[gid])

            for g in grids:
                total += compute_plane_tv(g)

        return total


# ---------- Temporal Smoothness ---------- #
class TimeSmoothness(Regularizer):
    def __init__(self, initial_value, what='field'):
        if what not in {'field', 'proposal_network'}:
            raise ValueError
        super().__init__(f'time-smooth-{what[:2]}', initial_value)
        self.what = what

    def _regularize(self, model, **kwargs):
        if self.what == 'field':
            multi_res_grids = model.field.grids
        else:
            multi_res_grids = [p.grids for p in model.proposal_networks]

        total = 0
        for grids in multi_res_grids:
            if len(grids) == 3:
                time_grids = []
            else:
                time_grids = [2, 4, 5]

            for gid in time_grids:
                total += compute_plane_smoothness(grids[gid])

        return jt.array(total)


# ---------- L1 on Proposal Network Grids ---------- #
class L1ProposalNetwork(Regularizer):
    def __init__(self, initial_value):
        super().__init__('l1-proposal-network', initial_value)

    def _regularize(self, model, **kwargs):
        grids = [p.grids for p in model.proposal_networks]
        total = 0.0
        for pn_grids in grids:
            for g in pn_grids:
                total += jt.abs(g).mean()

        return jt.array(total)


# ---------- TV on Depth Map ---------- #
class DepthTV(Regularizer):
    def __init__(self, initial_value):
        super().__init__('tv-depth', initial_value)

    def _regularize(self, model, model_out, **kwargs):
        depth = model_out['depth']
        depth_reshaped = depth.reshape(64, 64)[None, None, :, :]

        return compute_plane_tv(depth_reshaped)


# ---------- L1 on Time Planes ---------- #
class L1TimePlanes(Regularizer):
    def __init__(self, initial_value, what='field'):
        if what not in {'field', 'proposal_network'}:
            raise ValueError
        super().__init__(f'l1-time-{what[:2]}', initial_value)
        self.what = what

    def _regularize(self, model, **kwargs):
        if self.what == 'field':
            multi_res_grids = model.field.grids
        else:
            multi_res_grids = [p.grids for p in model.proposal_networks]

        total = 0.0
        for grids in multi_res_grids:
            if len(grids) == 3:
                continue

            spatiotemporal = [2, 4, 5]
            for gid in spatiotemporal:
                total += jt.abs(1 - grids[gid]).mean()

        return jt.array(total)