"""Morton-rank grid offsets and activated Gaussian attributes."""
import math

import torch
import torch.nn.functional as F

from utils.noise_to_gs_training import prepare_fixed_count_target
from utils.gs_normalization import GaussianStandardizer
from utils.spatial_coordinates import morton_order


def morton_grid(count, device='cpu'):
    side = round(count ** (1 / 3))
    if side < 2 or side ** 3 != count:
        raise ValueError('Gaussian count must be a cube with at least two grid points per axis')
    axis = torch.linspace(0, 1, side, device=device)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1).reshape(-1, 3)
    return grid[morton_order(grid)]


def activate(gaussians):
    q = gaussians['quats']
    if (torch.linalg.vector_norm(q, dim=-1) == 0).any():
        raise ValueError('Training quaternions must be nonzero')
    return {**gaussians, 'scales': gaussians['scales'].exp(), 'opacities': gaussians['opacities'].sigmoid(),
            'quats': F.normalize(q, dim=-1)}


def grid_target(gaussians, count):
    ordered = prepare_fixed_count_target(gaussians, count, 'morton_rank')
    activated = activate(ordered)
    return {**activated, 'means': activated['means'] - morton_grid(count, activated['means'].device)}


def decode_grid(gaussians, eps=1e-6):
    q = gaussians['quats']
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    identity = torch.zeros_like(q)
    identity[..., 0] = 1
    q = torch.where(norm > eps, q / norm.clamp_min(eps), identity)
    return {**gaussians, 'means': gaussians['means'] + morton_grid(len(q), q.device),
            'scales': gaussians['scales'].clamp_min(eps).log(),
            'opacities': torch.logit(gaussians['opacities'].clamp(eps, 1 - eps)), 'quats': q}


class GridStandardizer(GaussianStandardizer):
    def encode(self, gaussians):
        values = activate(gaussians)
        values["means"] = values["means"] - morton_grid(len(values["means"]), values["means"].device)
        return super().encode(values)

    def decode(self, gaussians):
        return decode_grid(super().decode(gaussians))

    def report(self):
        return {**super().report(), "statistics_mode": "global" if self.slot_count is None else "per_slot"}
