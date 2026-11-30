"""Per-channel levels: OKLab luminance and GIMP-matched sRGB-encoded RGB."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from planetary_tools.core.colour import (
    clamp01,
    linear_to_srgb,
    max_oklab_L,
    rgb_to_oklab_L,
    scale_rgb_by_oklab_L,
    srgb_to_linear,
)

LEVEL_CHANNELS = ("L", "R", "G", "B")
LEVEL_KEYS = ("in_min", "in_max", "gamma", "out_min", "out_max")

# GIMP "Auto Input Levels": 2nd / 98th histogram percentiles per channel.
_AUTO_INPUT_LOW_PCT = 2.0
_AUTO_INPUT_HIGH_PCT = 98.0


def identity_levels() -> dict[str, float]:
    return {
        "in_min": 0.0,
        "in_max": 1.0,
        "gamma": 1.0,
        "out_min": 0.0,
        "out_max": 1.0,
    }


def default_levels_params() -> dict[str, Any]:
    return {ch: identity_levels() for ch in LEVEL_CHANNELS}


def _is_identity_output(levels: dict[str, float]) -> bool:
    return (
        abs(float(levels["out_min"])) < 1e-6
        and abs(float(levels["out_max"]) - 1.0) < 1e-6
    )


def _is_identity_input(levels: dict[str, float]) -> bool:
    return (
        abs(float(levels["in_min"])) < 1e-6
        and abs(float(levels["in_max"]) - 1.0) < 1e-6
        and abs(float(levels["gamma"]) - 1.0) < 1e-6
    )


def is_identity_levels(levels: dict[str, float]) -> bool:
    return _is_identity_output(levels) and _is_identity_input(levels)


def normalize_levels_params(params: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Merge stored params with identity defaults for each channel."""
    raw = params.get("channels", params)
    out: dict[str, dict[str, float]] = {}
    for ch in LEVEL_CHANNELS:
        src = raw.get(ch, {}) if isinstance(raw, dict) else {}
        merged = identity_levels()
        if isinstance(src, dict):
            for key in LEVEL_KEYS:
                if key in src:
                    merged[key] = float(src[key])
        out[ch] = merged
    return out


_CURVE_BLOCK_SIZE = 65536


def _apply_output_curve(
    values: np.ndarray,
    levels: dict[str, float],
    *, clamp: bool = True,
) -> np.ndarray:
    """Map channel values through the output range first."""
    if _is_identity_output(levels):
        return np.asarray(values, dtype=np.float32)

    out_min = float(levels["out_min"])
    out_max = float(levels["out_max"])
    out_span = out_max - out_min
    src = np.asarray(values)
    if src.size <= _CURVE_BLOCK_SIZE:
        v = np.asarray(src, dtype=np.float64)
        v = np.clip(v, 0.0, 1.0) if clamp else np.maximum(v, 0.0)
        return (out_min + v * out_span).astype(np.float32)
    result = np.empty(src.shape, dtype=np.float32)
    with np.nditer(
        [src, result], flags=["external_loop", "buffered", "refs_ok"],
        op_flags=[["readonly"], ["writeonly"]],
        op_dtypes=[np.float64, np.float32], casting="unsafe",
        buffersize=_CURVE_BLOCK_SIZE,
    ) as blocks:
        for blk, dst in blocks:
            v = np.clip(blk, 0.0, 1.0) if clamp else np.maximum(blk, 0.0)
            dst[...] = out_min + v * out_span
    return result


def _apply_input_curve(
    values: np.ndarray,
    levels: dict[str, float],
    *, clamp: bool = True,
) -> np.ndarray:
    """Remap values through input black/white points and gamma."""
    if _is_identity_input(levels):
        return np.asarray(values, dtype=np.float32)

    in_min = float(levels["in_min"])
    in_max = float(levels["in_max"])
    gamma = max(float(levels["gamma"]), 1e-6)
    out_min = float(levels["out_min"])

    span = in_max - in_min
    if abs(span) < 1e-10:
        return np.full_like(values, out_min, dtype=np.float32)

    inv_gamma = 1.0 / gamma
    do_gamma = abs(gamma - 1.0) >= 1e-6
    src = np.asarray(values)
    if src.size <= _CURVE_BLOCK_SIZE:
        norm = (np.asarray(src, dtype=np.float64) - in_min) / span
        norm = np.clip(norm, 0.0, 1.0) if clamp else np.maximum(norm, 0.0)
        if do_gamma:
            norm = np.power(norm, inv_gamma)
        return norm.astype(np.float32)
    result = np.empty(src.shape, dtype=np.float32)
    with np.nditer(
        [src, result], flags=["external_loop", "buffered", "refs_ok"],
        op_flags=[["readonly"], ["writeonly"]],
        op_dtypes=[np.float64, np.float32], casting="unsafe",
        buffersize=_CURVE_BLOCK_SIZE,
    ) as blocks:
        for blk, dst in blocks:
            norm = (blk - in_min) / span
            if clamp:
                np.clip(norm, 0.0, 1.0, out=norm)
            else:
                np.maximum(norm, 0.0, out=norm)
            if do_gamma:
                np.power(norm, inv_gamma, out=norm)
            dst[...] = norm
    return result


def apply_levels_curve(
    values: np.ndarray,
    levels: dict[str, float],
    *, clamp: bool = True,
) -> np.ndarray:
    """Apply output mapping, then input mapping and gamma."""
    if is_identity_levels(levels):
        return np.asarray(values, dtype=np.float32)
    out = _apply_output_curve(values, levels, clamp=clamp)
    return _apply_input_curve(out, levels, clamp=clamp)


def _apply_oklab_l(
    rgb: np.ndarray, levels: dict[str, float], *, clamp: bool = True,
) -> np.ndarray:
    """Remap OKLab L, then apply it by scaling linear RGB (as stretch does).

    Rewriting L in OKLab and converting back cubes linear light and does not
    match Stretch Contrast OKLab. Input-max on L with the image's L peak
    should therefore match a 100% OKLab stretch.
    """
    if is_identity_levels(levels):
        return rgb
    work = clamp01(rgb) if clamp else np.maximum(rgb, 0.0)
    L = rgb_to_oklab_L(work)
    L_new = apply_levels_curve(L, levels, clamp=clamp)
    L_peak = float(np.max(L_new))
    if clamp:
        L_peak = min(L_peak, 1.0)
    out = scale_rgb_by_oklab_L(work, L, L_new, peak=1.0, clamp=clamp)
    L_out = max_oklab_L(out)
    if L_out < 1e-7:
        return out
    factor = (L_peak / L_out) ** 3
    if clamp:
        factor = min(factor, 1.0)
    out *= np.float32(factor)
    if clamp:
        np.clip(out, 0.0, 1.0, out=out)
    return out


def _apply_srgb_rgb_output(
    rgb: np.ndarray,
    channels: dict[str, dict[str, float]],
    *, clamp: bool = True,
) -> np.ndarray:
    """Output pass on GIMP-matched sRGB-encoded R, G, B."""
    if all(_is_identity_output(channels[ch]) for ch in ("R", "G", "B")):
        return rgb

    srgb = linear_to_srgb(rgb, clamp=clamp)
    for idx, ch in enumerate(("R", "G", "B")):
        if not _is_identity_output(channels[ch]):
            srgb[..., idx] = _apply_output_curve(srgb[..., idx], channels[ch], clamp=clamp)
    return srgb_to_linear(srgb)


def _apply_srgb_rgb_input(
    rgb: np.ndarray,
    channels: dict[str, dict[str, float]],
    *, clamp: bool = True,
) -> np.ndarray:
    """Input pass on GIMP-matched sRGB-encoded R, G, B."""
    if all(_is_identity_input(channels[ch]) for ch in ("R", "G", "B")):
        return rgb

    srgb = linear_to_srgb(rgb, clamp=clamp)
    for idx, ch in enumerate(("R", "G", "B")):
        if not _is_identity_input(channels[ch]):
            srgb[..., idx] = _apply_input_curve(srgb[..., idx], channels[ch], clamp=clamp)
    return srgb_to_linear(srgb)


def apply_levels(data: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Apply OKLab L (RGB-scaled, as stretch) then sRGB-encoded R, G, B."""
    channels = normalize_levels_params(params)
    clamp = bool(params.get("clamp", True))
    if all(is_identity_levels(channels[ch]) for ch in LEVEL_CHANNELS):
        return np.asarray(data, dtype=np.float32)

    # Always work on a copy — preview passes the same buffer each update.
    rgb = np.array(data, dtype=np.float32, copy=True)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)

    rgb = _apply_oklab_l(rgb, channels["L"], clamp=clamp)
    rgb = _apply_srgb_rgb_output(rgb, channels, clamp=clamp)
    rgb = _apply_srgb_rgb_input(rgb, channels, clamp=clamp)
    return rgb.astype(np.float32, copy=False)


def levels_params_for_preset(params: dict[str, Any]) -> dict[str, Any]:
    """Return serialisable channel levels for preset storage."""
    return {"channels": deepcopy(normalize_levels_params(params)),
            "clamp": bool(params.get("clamp", True))}


def _channel_values(data: np.ndarray, channel: str) -> np.ndarray:
    """Flatten per-channel sample values used for auto-balance histograms."""
    rgb = np.asarray(data, dtype=np.float32)
    if channel == "L":
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        return rgb_to_oklab_L(rgb).ravel()
    idx = {"R": 0, "G": 1, "B": 2}[channel]
    # Only this channel contributes to its levels histogram. Select it before
    # the transfer, avoiding conversion of the other channels (or mono copies).
    return linear_to_srgb(rgb if rgb.ndim == 2 else rgb[..., idx]).ravel()


def channel_input_peak(data: np.ndarray, channel: str) -> float:
    """Peak sample for the levels curve on ``channel``, clipped to [0, 1]."""
    values = _channel_values(data, channel)
    if values.size == 0:
        return 1.0
    return float(np.clip(np.max(values), 0.0, 1.0))


def _auto_input_range(values: np.ndarray) -> dict[str, float] | None:
    """GIMP-style auto input levels, or ``None`` for a channel with no range."""
    src = np.asarray(values)
    if src.size == 0:
        return None
    if src.dtype == np.float32 and src.size > 4096:
        flat = src.ravel()
        n = flat.size
        if np.isfinite(float(flat.min())) and np.isfinite(float(flat.max())):
            pos_lo = (_AUTO_INPUT_LOW_PCT / 100.0) * (n - 1)
            pos_hi = (_AUTO_INPUT_HIGH_PCT / 100.0) * (n - 1)
            i0, j0 = int(np.floor(pos_lo)), int(np.ceil(pos_lo))
            i1, j1 = int(np.floor(pos_hi)), int(np.ceil(pos_hi))
            part = np.partition(flat, sorted({i0, j0, i1, j1}))
            lo = float(part[i0]) + (pos_lo - i0) * (float(part[j0]) - float(part[i0]))
            hi = float(part[i1]) + (pos_hi - i1) * (float(part[j1]) - float(part[i1]))
        else:
            lo, hi = map(float, np.percentile(np.asarray(flat, dtype=np.float64),
                                              [_AUTO_INPUT_LOW_PCT, _AUTO_INPUT_HIGH_PCT]))
    else:
        flat = np.asarray(src, dtype=np.float64).ravel()
        lo, hi = map(float, np.percentile(flat, [_AUTO_INPUT_LOW_PCT, _AUTO_INPUT_HIGH_PCT]))
    if hi - lo < 1e-10:
        return None

    return {
        "in_min": lo,
        "in_max": hi,
        "gamma": 1.0,
        "out_min": 0.0,
        "out_max": 1.0,
    }


def auto_input_levels_for_channel(values: np.ndarray) -> dict[str, float]:
    """GIMP-style auto input levels for one channel (output 0–1, gamma 1)."""
    return _auto_input_range(values) or identity_levels()


_RGB_LEVEL_CHANNELS = ("R", "G", "B")


def auto_balance_levels(
    data: np.ndarray,
    *,
    is_grayscale: bool,
) -> dict[str, dict[str, float]]:
    """GIMP auto input levels on RGB; output max set to highest RGB input maximum."""
    del is_grayscale
    channels = {ch: identity_levels() for ch in LEVEL_CHANNELS}
    measured = {}
    for ch in _RGB_LEVEL_CHANNELS:
        levels = _auto_input_range(_channel_values(data, ch))
        if levels is not None:
            measured[ch] = channels[ch] = levels
    if not measured:
        return channels
    # Every measured channel shares the output max: the brightest channel's
    # input max, so the balanced image is as bright as its brightest colour.
    # A channel whose range is already 0-100% (black sky and clipped
    # highlights) is measured too, and shares it like the others.
    out_max = max(float(levels["in_max"]) for levels in measured.values())
    for levels in measured.values():
        levels["out_max"] = out_max
    return channels
