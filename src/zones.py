"""Lung-zone pooling of a CNN feature map (Phase 2, regional designs).

The DenseNet-121 feature map at 224 px is (C=1024, H=7, W=7). It is cut into 3 horizontal bands
(upper / middle / lower) and 2 vertical halves (left / right *of the image*; on a PA film the image
left is the patient's right). Band edges are round(i*H/3): rows [0:2], [2:5], [5:7] at H=7. When W is
odd the middle column is the midline (spine, mediastinum) and belongs to neither half, so both halves
have the same width: columns [0:3] and [4:7] at W=7.

Zone order, index = 2*band + side:
    0 upper_left   1 upper_right
    2 middle_left  3 middle_right
    4 lower_left   5 lower_right
Left half = zones 0, 2, 4; right half = zones 1, 3, 5.
"""
from __future__ import annotations

import numpy as np

ZONE_NAMES = ["upper_left", "upper_right", "middle_left", "middle_right", "lower_left", "lower_right"]
LEFT, RIGHT = [0, 2, 4], [1, 3, 5]


def zone_slices(H: int = 7, W: int = 7):
    """[(row_slice, col_slice)] for the 6 zones, in ZONE_NAMES order."""
    rows = [int(round(i * H / 3)) for i in range(4)]
    cols = [(0, W // 2), ((W + 1) // 2, W)]
    return [(slice(rows[b], rows[b + 1]), slice(*cols[s])) for b in range(3) for s in range(2)]


def zone_cells(H: int = 7, W: int = 7) -> np.ndarray:
    return np.array([(r.stop - r.start) * (c.stop - c.start) for r, c in zone_slices(H, W)])


def zone_pool(fmap):
    """(B, C, H, W) feature map -> (B, 6, C) zone means. Works for numpy arrays and torch tensors."""
    H, W = fmap.shape[-2:]
    parts = [fmap[..., r, c].mean((-2, -1)) for r, c in zone_slices(H, W)]
    if isinstance(fmap, np.ndarray):
        return np.stack(parts, axis=1)
    import torch
    return torch.stack(parts, dim=1)


def halves_from_zones(Fz: np.ndarray, H: int = 7, W: int = 7) -> np.ndarray:
    """(N, 6, C) zone means -> (N, 2, C) left/right half means (cell-weighted, so each equals the mean
    over every cell of that half, midline column excluded)."""
    w = zone_cells(H, W).astype(np.float64)
    out = []
    for side in (LEFT, RIGHT):
        ws = w[side] / w[side].sum()
        out.append(np.tensordot(Fz[:, side, :], ws, axes=([1], [0])))
    return np.stack(out, axis=1)
