"""Extract a greyscale colour component or invert the full RGB image."""

from __future__ import annotations

from typing import Literal

import numpy as np

from planetary_tools.core.colour import linear_luminance, rgb_to_oklab_L

ComponentId = Literal[
    "luminance",
    "oklab_l",
    "average",
    "red",
    "green",
    "blue",
    "cyan",
    "magenta",
    "yellow",
    "invert",
]

COMPONENT_LABELS: dict[ComponentId, str] = {
    "luminance": "Luminance (BT.709)",
    "oklab_l": "OKLab luminance",
    "average": "Average (R+G+B)/3",
    "red": "Red",
    "green": "Green",
    "blue": "Blue",
    "cyan": "Cyan",
    "magenta": "Magenta",
    "yellow": "Yellow",
    "invert": "Invert",
}

COMPONENT_ORDER: tuple[ComponentId, ...] = (
    "luminance",
    "oklab_l",
    "average",
    "red",
    "green",
    "blue",
    "cyan",
    "magenta",
    "yellow",
    "invert",
)


def _as_rgb(data: np.ndarray, is_grayscale: bool) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    if is_grayscale or arr.ndim == 2:
        if arr.ndim == 3:
            g = arr[..., 0]
        else:
            g = arr
        return np.stack([g, g, g], axis=-1)
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        return arr[..., :3]
    raise ValueError(f"Unsupported image shape for component extract: {arr.shape}")


def extract_component_plane(
    data: np.ndarray,
    is_grayscale: bool,
    component: str,
) -> np.ndarray:
    """Return a single-channel (H, W) linear greyscale plane for ``component``.

    RGB channels are taken from linear document RGB. CMY are the mean of the
    two primaries that make that secondary colour (Cyan = (G+B)/2,
    Magenta = (R+B)/2, Yellow = (R+G)/2) — approximate luminance through a
    CMY bandpass from an RGB stack.
    The Invert component returns inverted luminance in this single-plane API.
    """
    rgb = _as_rgb(data, is_grayscale)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    key = str(component).lower()

    if key in ("luminance", "bt709", "rec709"):
        plane = linear_luminance(rgb)
    elif key in ("oklab_l", "oklab", "l"):
        plane = rgb_to_oklab_L(rgb)
    elif key in ("average", "mean", "avg"):
        plane = np.add(r, g)
        plane += b
        plane /= 3.0
    elif key in ("red", "r"):
        plane = r
    elif key in ("green", "g"):
        plane = g
    elif key in ("blue", "b"):
        plane = b
    elif key in ("cyan", "c"):
        plane = np.add(g, b)
        plane *= 0.5
    elif key in ("magenta", "m"):
        plane = np.add(r, b)
        plane *= 0.5
    elif key in ("yellow", "y"):
        plane = np.add(r, g)
        plane *= 0.5
    elif key == "invert":
        plane = 1.0 - linear_luminance(rgb)
    else:
        raise ValueError(f"Unknown component: {component!r}")

    return np.asarray(plane, dtype=np.float32)


def extract_component(
    data: np.ndarray,
    is_grayscale: bool,
    component: str,
) -> np.ndarray:
    """Extract a component as linear RGB with R=G=B, or invert RGB.

    Same layout as a loaded greyscale file: three identical channels so
    RGB tools stay available. Use ``extract_component_plane`` for a 2-D
    plane. Invert instead returns 1 minus each original RGB channel, without
    clipping, preserving colour rather than extracting a greyscale plane.
    """
    if str(component).lower() == "invert":
        return 1.0 - _as_rgb(data, is_grayscale)
    plane = extract_component_plane(data, is_grayscale, component)
    return np.stack([plane, plane, plane], axis=-1)
