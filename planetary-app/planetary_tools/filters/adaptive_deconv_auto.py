"""Auto parameter search for adaptive deconvolution (noise + contrast targets)."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable

import numpy as np

from planetary_tools.core.brightness import brightness_increase_pct
from planetary_tools.core.search import largest_within
from planetary_tools.core.noise import (
    absolute_noise,
    estimate_texture_scale,
    is_chromatic,
)
from planetary_tools.filters.adaptive_deconv import (
    MAX_AMOUNT as _MAX_AMOUNT,
    _PreparedDeconvolution,
)

_STEP = 0.1
_EPS = 1e-6
# First trial amount, in 0.1 steps; later ones follow the measured slope.
_FIRST_GUESS = 20


@dataclass(frozen=True)
class AutoDeconvResult:
    amount: float
    noise: float
    contrast_pct: float


def _round_step(value: float) -> float:
    """Round to 0.1 so UI spinboxes stay consistent."""
    return round(float(value) + 1e-9, 1)


def _auto_adaptive_deconv_with_raw(
    data: np.ndarray,
    is_grayscale: bool,
    target_noise: float = 3.5,
    target_contrast: float = 15.0,
    *,
    adaptive: bool = True,
    luminance: bool = True,
    max_amount: float = _MAX_AMOUNT,
    progress: Callable[[float, float, float], None] | None = None,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
) -> tuple[AutoDeconvResult, np.ndarray]:
    target_noise = max(0.0, float(target_noise))
    target_contrast = max(0.0, float(target_contrast))
    max_amount = max(0.0, min(float(max_amount), _MAX_AMOUNT))
    max_amount = _round_step(max_amount)

    src = np.asarray(data, dtype=np.float32)
    if texture_scale is None:
        texture_scale = estimate_texture_scale(src, is_grayscale)
    if chromatic is None:
        chromatic = is_chromatic(src, is_grayscale)

    engine = _PreparedDeconvolution(
        src, is_grayscale, bool(adaptive), bool(luminance) and not is_grayscale,
    )
    last_out: list[tuple[float, np.ndarray] | None] = [None]

    def metrics(amount: float) -> tuple[float, float]:
        out = engine.apply(float(amount))
        last_out[0] = (float(amount), out)
        noise = absolute_noise(
            out,
            is_grayscale,
            texture_scale=texture_scale,
            chromatic=chromatic,
        )
        contrast = brightness_increase_pct(src, out, is_grayscale)
        n = 0.0 if noise is None else float(noise)
        c = 0.0 if contrast is None else float(contrast)
        return n, c

    res = _search_amount(metrics, target_noise, target_contrast, max_amount, progress)
    if last_out[0] is not None and last_out[0][0] == res.amount:
        raw = last_out[0][1]
    else:
        raw = engine.apply(res.amount)
    return res, raw


_LAST_RAW = threading.local()


def _stash_raw(data: np.ndarray, key_obj: object, raw: np.ndarray) -> None:
    _LAST_RAW.entry = (data, key_obj, raw)


def _pop_raw(data: np.ndarray, key_obj: object) -> np.ndarray | None:
    entry = getattr(_LAST_RAW, "entry", None)
    _LAST_RAW.entry = None
    if entry is not None and entry[0] is data and entry[1] is key_obj:
        return entry[2]
    return None


def auto_adaptive_deconv_params(
    data: np.ndarray,
    is_grayscale: bool,
    target_noise: float = 3.5,
    target_contrast: float = 15.0,
    *,
    adaptive: bool = True,
    luminance: bool = True,
    max_amount: float = _MAX_AMOUNT,
    progress: Callable[[float, float, float], None] | None = None,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
) -> AutoDeconvResult:
    """Search the amount to approach noise and contrast targets."""
    res, raw = _auto_adaptive_deconv_with_raw(
        data, is_grayscale, target_noise, target_contrast,
        adaptive=adaptive, luminance=luminance, max_amount=max_amount,
        progress=progress, texture_scale=texture_scale, chromatic=chromatic,
    )
    _stash_raw(data, res, raw)
    return res


def _search_amount(metrics, target_noise, target_contrast, max_amount, progress):
    """Largest 0.1-step amount whose noise and contrast stay within the targets.

    Contrast rises almost in proportion to the amount, so its limit is found
    first by interpolating between trials. Noise is checked there, and only
    if it is over is its own limit searched, between the nearest trials
    either side of the noise target. That takes about 60% of the trials of
    halving the range, and finds the same amount.
    """
    seen: dict[int, tuple[float, float]] = {}

    def measure(step: int) -> tuple[float, float]:
        if step not in seen:
            amount = _round_step(step * _STEP)
            seen[step] = metrics(amount)
            if progress is not None:
                progress(amount, *seen[step])
        return seen[step]

    def over_noise(step: int) -> float:
        return measure(step)[0] - target_noise - _EPS

    def over_contrast(step: int) -> float:
        return measure(step)[1] - target_contrast - _EPS

    if over_noise(0) > 0.0 or over_contrast(0) > 0.0:
        # Already over at zero strength — stay at identity.
        return AutoDeconvResult(0.0, *seen[0])
    limit = int(round(max_amount / _STEP))
    step = largest_within(
        over_contrast, 0, limit, lo_value=over_contrast(0), guess=_FIRST_GUESS,
    )
    if over_noise(step) > 0.0:
        # Start from the tightest bracket the contrast trials measured.
        lo = max(k for k in seen if k < step and over_noise(k) <= 0.0)
        hi = min(k for k in seen if k > lo and over_noise(k) > 0.0)
        step = largest_within(
            over_noise, lo, hi, lo_value=over_noise(lo), hi_value=over_noise(hi),
            secant=True,
        )
    return AutoDeconvResult(_round_step(step * _STEP), *measure(step))


def _auto_adaptive_deconv_channels_with_raw(
    data: np.ndarray,
    target_noise: float = 3.5,
    target_contrast: float = 15.0,
    *,
    adaptive: bool = True,
    max_amount: float = _MAX_AMOUNT,
    progress: Callable[[float, float, float], None] | None = None,
    channel_started: Callable[[int], None] | None = None,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
) -> tuple[list[AutoDeconvResult], np.ndarray]:
    target_noise = max(0.0, float(target_noise))
    target_contrast = max(0.0, float(target_contrast))
    max_amount = _round_step(max(0.0, min(float(max_amount), _MAX_AMOUNT)))
    src = np.asarray(data, dtype=np.float32)
    if texture_scale is None:
        texture_scale = estimate_texture_scale(src, False)
    if chromatic is None:
        chromatic = is_chromatic(src, False)
    engine = _PreparedDeconvolution(src, False, bool(adaptive), False)
    results: list[AutoDeconvResult] = []
    planes: list[np.ndarray] = []
    prev_plane = None
    for index in range(3):
        if channel_started is not None:
            channel_started(index)
        plane = engine.channels[index].reshape(engine.height, engine.width)
        if (progress is None and prev_plane is not None
                and np.array_equal(plane.view(np.uint32), prev_plane.view(np.uint32))):
            results.append(results[-1])
            planes.append(planes[-1])
            continue
        prev_plane = plane
        last_out: list[tuple[float, np.ndarray] | None] = [None]

        def metrics(amount: float, index=index, plane=plane, last_out=last_out) -> tuple[float, float]:
            out = engine.apply_channel(index, float(amount))
            last_out[0] = (float(amount), out)
            noise = absolute_noise(out, True, texture_scale=texture_scale, chromatic=chromatic)
            contrast = brightness_increase_pct(plane, out, True)
            return (0.0 if noise is None else float(noise),
                    0.0 if contrast is None else float(contrast))

        res = _search_amount(metrics, target_noise, target_contrast, max_amount, progress)
        results.append(res)
        if last_out[0] is not None and last_out[0][0] == res.amount:
            planes.append(last_out[0][1])
        else:
            planes.append(engine.apply_channel(index, res.amount))
    return results, np.stack(planes, axis=-1)


def auto_adaptive_deconv_channel_params(
    data: np.ndarray,
    target_noise: float = 3.5,
    target_contrast: float = 15.0,
    *,
    adaptive: bool = True,
    max_amount: float = _MAX_AMOUNT,
    progress: Callable[[float, float, float], None] | None = None,
    channel_started: Callable[[int], None] | None = None,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
) -> list[AutoDeconvResult]:
    """Search one amount per RGB channel, each against the same targets."""
    results, raw = _auto_adaptive_deconv_channels_with_raw(
        data, target_noise, target_contrast,
        adaptive=adaptive, max_amount=max_amount,
        progress=progress, channel_started=channel_started,
        texture_scale=texture_scale, chromatic=chromatic,
    )
    _stash_raw(data, results, raw)
    return results
