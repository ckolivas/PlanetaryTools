"""Image scaling with linear, cubic or Lanczos-3 resampling."""

from __future__ import annotations

import numpy as np
from PIL import Image


DEFAULT_INTERPOLATION = "lanczos"

# From softest to sharpest. When shrinking, Pillow widens each of these over
# the source pixels that make up an output pixel, so none of them aliases.
_RESAMPLING = {
    "linear": Image.Resampling.BILINEAR,
    "cubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}
INTERPOLATION_LABELS = {
    "linear": "Linear",
    "cubic": "Cubic",
    "lanczos": "Lanczos",
}


def _resize_channel(
    channel: np.ndarray,
    width: int,
    height: int,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> np.ndarray:
    """Resize one float32 channel with Pillow."""
    src = np.asarray(channel, dtype=np.float32)
    if src.shape[1] == width and src.shape[0] == height:
        return src
    image = Image.fromarray(src, mode="F")
    resized = image.resize((width, height), resample)
    return np.asarray(resized, dtype=np.float32)


def scale_image(
    data: np.ndarray,
    width: int,
    height: int,
    interpolation: str = DEFAULT_INTERPOLATION,
) -> np.ndarray:
    """Scale linear image data to ``width``×``height``.

    ``interpolation`` is ``"linear"``, ``"cubic"`` or ``"lanczos"``.
    """
    if width < 1 or height < 1:
        raise ValueError("Width and height must be at least 1 pixel.")
    resample = _RESAMPLING.get(interpolation)
    if resample is None:
        raise ValueError(
            f"Unknown interpolation {interpolation!r}; use {', '.join(_RESAMPLING)}."
        )

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        return _resize_channel(arr, width, height, resample)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        channels = [
            _resize_channel(arr[..., c], width, height, resample) for c in range(3)
        ]
        return np.stack(channels, axis=-1)
    raise ValueError(f"Unsupported image shape for scaling: {arr.shape}")