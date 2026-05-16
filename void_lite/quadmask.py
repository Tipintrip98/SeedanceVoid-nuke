"""
Binary mask → VOID single-channel mask tensor.

Verified against Netflix/void-model/videox_fun/utils/utils.py::get_video_mask_input
(branch main, late 2025). The pipeline expects a tensor of shape:

    (B=1, C=1, T, H, W)   float32 in [0, 1]

Semantics after VOID's internal inversion + normalisation:
    1.0  → primary object (remove)
    ~0.75 → overlap region
    ~0.5 → affected / interaction region
    0.0  → background (keep)

We synthesise this directly from a binary mask. Without SAM2+SAM3 we cannot
produce the overlap/interaction zones, so the output is two-valued (0.0 / 1.0)
with optional dilation that adds a thin ~0.5 ring around the removed region
to nudge the model toward smoother boundaries.
"""

from __future__ import annotations

import numpy as np


def binary_to_void_mask(binary: np.ndarray, dilate_px: int = 2) -> np.ndarray:
    """
    binary: (T, H, W) or (T, H, W, C) uint8 — white (>127) = object to remove
    returns: (T, H, W) float32 in [0, 1] ready to add batch+channel dims
    """
    if binary.ndim == 4:
        binary = binary.mean(axis=-1).astype(np.uint8)

    remove = binary > 127

    # Start from background (0.0); set remove pixels to 1.0
    mask = np.zeros(binary.shape, dtype=np.float32)
    mask[remove] = 1.0

    if dilate_px > 0:
        ring = _dilate_box(remove, dilate_px) & ~remove
        mask[ring] = 0.5     # naive proxy for "interaction zone"

    return mask


def _dilate_box(mask: np.ndarray, r: int) -> np.ndarray:
    """Cheap morphological dilation by an (2r+1) square. mask is bool, (T,H,W)."""
    out = mask.copy()
    for _ in range(r):
        out[:, :-1, :] |= out[:, 1:, :]
        out[:, 1:,  :] |= out[:, :-1, :]
        out[:, :, :-1] |= out[:, :, 1:]
        out[:, :,  1:] |= out[:, :, :-1]
    return out


def to_pipeline_tensor(mask_float: np.ndarray):
    """
    (T,H,W) float32 in [0,1]  →  torch tensor (1, 1, T, H, W) float32 on CPU.
    """
    import torch
    t = torch.from_numpy(mask_float).float()      # (T, H, W)
    return t.unsqueeze(0).unsqueeze(0)             # (1, 1, T, H, W)
