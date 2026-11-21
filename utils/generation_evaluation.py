"""Rank-aligned distances and summaries for unconditional Gaussian generation."""

import torch

from utils.gs_normalization import STATISTIC_KEYS


def pairwise_attribute_mse(left, right, weights=None, chunk_size=64, device='cpu'):
    """Return pairwise training-loss distances and per-attribute MSE matrices."""
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    weights = weights or {}
    n, m = len(left['means']), len(right['means'])
    total = torch.zeros((n, m), dtype=torch.float32)
    parts = {}
    for key in STATISTIC_KEYS:
        a, b = left[key], right[key]
        if a.shape[1:] != b.shape[1:]:
            raise ValueError(f'Incompatible attribute shape for {key}')
        width = a[0].numel() if n else b[0].numel()
        values = torch.zeros((n, m), dtype=torch.float32)
        if width:
            # Double precision avoids cancellation for near-identical examples.
            for i in range(0, n, chunk_size):
                x = a[i:i + chunk_size].reshape(-1, width).to(device=device, dtype=torch.float64)
                for j in range(0, m, chunk_size):
                    y = b[j:j + chunk_size].reshape(-1, width).to(device=device, dtype=torch.float64)
                    d = (x.square().sum(1)[:, None] + y.square().sum(1)[None, :] - 2 * x @ y.T).clamp_min_(0) / width
                    values[i:i + len(x), j:j + len(y)] = d.float().cpu()
        parts[key] = values
        total += values * weights.get(key, 1.0)
    return total, parts


def distance_summary(values):
    values = values[torch.isfinite(values)].float()
    if not values.numel():
        return {'count': 0, 'mean': None, 'quantiles': {}}
    levels = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    return {'count': values.numel(), 'mean': values.mean().item(),
            'quantiles': {str(q): v for q, v in zip(levels, torch.quantile(values, torch.tensor(levels)).tolist())}}
