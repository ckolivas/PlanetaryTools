"""Register an image's red and blue channels to its green channel."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from planetary_tools.core.align import align_channel_with_match

if TYPE_CHECKING:
    from planetary_tools.core.field_derotate import RigidMatch

MIN_SEARCH_ANGLE = 0.5
MAX_SEARCH_ANGLE = 180.0
DEFAULT_ALIGN_RGB_PARAMS = {
    "mask": True,
    "mask_percent": 25.0,
    "derotate": True,
    "max_angle": 45.0,
}


def align_rgb(
    data: np.ndarray, is_grayscale: bool, *,
    mask: bool, mask_percent: float, derotate: bool, max_angle: float,
) -> tuple[np.ndarray, tuple[RigidMatch, RigidMatch]]:
    """The aligned image, and the transforms applied to red and blue."""
    if is_grayscale or data.ndim != 3 or data.shape[2] != 3:
        raise ValueError("Align RGB requires an RGB image.")
    green = data[..., 1]
    options = {
        "mask_fraction": mask_percent / 100 if mask else None,
        "rotate": derotate,
        "max_angle": max_angle,
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(align_channel_with_match, green, data[..., c], **options)
            for c in (0, 2)
        ]
        (red, red_match), (blue, blue_match) = (f.result() for f in futures)
    pixels = np.stack([red, green, blue], axis=-1).astype(np.float32, copy=False)
    return pixels, (red_match, blue_match)
