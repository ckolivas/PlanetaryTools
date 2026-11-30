"""OKLab saturation and vibrance adjustments."""

from __future__ import annotations

import numpy as np

from planetary_tools.core.colour import (
    _OKLAB_BLOCK_PIXELS,
    _oklab_to_rgb_block,
    _rgb_to_oklab_block,
)

# Typical OKLab chroma span used to weight vibrance (1.0 = 100%).
_OKLAB_CHROMA_REF = 0.4


def _as_rgb(data: np.ndarray) -> np.ndarray:
    rgb = np.asarray(data, dtype=np.float32)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    return rgb


def apply_saturation_vibrance(
    data: np.ndarray,
    saturation: float = 1.0,
    vibrance: float = 1.0,
) -> np.ndarray:
    """Adjust chroma in OKLab; 1.0 leaves each control at 100%."""
    do_sat = abs(saturation - 1.0) >= 1e-6
    do_vib = abs(vibrance - 1.0) >= 1e-6
    if not do_sat and not do_vib:
        return np.asarray(data, dtype=np.float32)

    rgb = _as_rgb(data)
    out = np.empty(rgb.shape, dtype=np.float32)
    flat_in = rgb.reshape(-1, 3)
    flat_out = out.reshape(-1, 3)
    n = flat_in.shape[0]
    for i in range(0, n, _OKLAB_BLOCK_PIXELS):
        blk64 = np.asarray(flat_in[i : i + _OKLAB_BLOCK_PIXELS], dtype=np.float64)
        lab = _rgb_to_oklab_block(blk64).astype(np.float32)
        a = lab[:, 1]
        b = lab[:, 2]
        if do_sat:
            a = a * saturation
            b = b * saturation
        if do_vib:
            chroma = np.hypot(a, b)
            weight = 1.0 - np.clip(chroma / _OKLAB_CHROMA_REF, 0.0, 1.0)
            factor = 1.0 + (vibrance - 1.0) * weight
            a = a * factor
            b = b * factor
        out_lab = np.empty_like(lab, dtype=np.float64)
        out_lab[:, 0] = lab[:, 0]
        out_lab[:, 1] = a
        out_lab[:, 2] = b
        flat_out[i : i + _OKLAB_BLOCK_PIXELS] = _oklab_to_rgb_block(out_lab, clamp=False)
    return out