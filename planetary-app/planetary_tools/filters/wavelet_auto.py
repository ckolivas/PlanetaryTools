"""Auto parameter search for wavelet sharpen (noise + contrast targets)."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable

import numpy as np

from planetary_tools.core.brightness import brightness_increase_pct
from planetary_tools.core.noise import (
    absolute_noise,
    estimate_texture_scale,
    is_chromatic,
)
from planetary_tools.core.colour import linear_luminance
from planetary_tools.core.search import largest_within
from planetary_tools.filters.wavelet import (
    SHARPEN_SCALES,
    _UNSHARP_STD,
    _from_perceptual,
    _merge_wavelet,
    _to_perceptual,
    _prepare_unsharp_mask,
    _apply_prepared_unsharp_mask,
    _wavelet_decompose,
    wavelet_sharpen,
)

_STEP = 0.1
# Single 0.1 steps tried after the search, for contrast the steps fell short of.
_TOP_UP_ROUNDS = 4
_MAX_AMOUNT = 300.0
_EPS = 1e-6


@dataclass(frozen=True)
class AutoSharpenResult:
    fine: float
    medium: float
    coarse: float
    chunky: float
    noise: float
    contrast_pct: float


def _round_step(value: float) -> float:
    """Round to 0.1 so UI spinboxes and amount keys stay consistent."""
    return round(float(value) + 1e-9, 1)


class _SharpenTrialEngine:
    """Decompose/blur once; retain only the latest result per channel/scale."""

    def __init__(
        self,
        data: np.ndarray,
        is_grayscale: bool,
        *,
        texture_scale: float | None = None,
        chromatic: bool | None = None,
        luminance: bool = False,
    ) -> None:
        self.is_grayscale = is_grayscale
        self.luminance = bool(luminance) and not is_grayscale
        self.src = np.asarray(data, dtype=np.float32)
        self._luma: np.ndarray | None = None
        # Fix noise residual probe scales to the unsharpened source PSF/texture
        # (or a session-pinned scale from the document).
        self.texture_scale = (
            float(texture_scale)
            if texture_scale is not None
            else estimate_texture_scale(self.src, is_grayscale)
        )
        self.chromatic = (
            bool(chromatic)
            if chromatic is not None
            else is_chromatic(self.src, is_grayscale)
        )
        self._prepared: list[tuple[list[np.ndarray], np.ndarray]] = []
        if is_grayscale or self.luminance:
            if self.luminance:
                self._luma = linear_luminance(self.src)
                ch = self._luma
            else:
                ch = self.src if self.src.ndim == 2 else self.src[..., 0]
            work = _to_perceptual(ch)
            scales, residual = _wavelet_decompose(work, SHARPEN_SCALES)
            self._prepared.append((scales, residual))
        else:
            for c in range(3):
                work = _to_perceptual(self.src[..., c])
                scales, residual = _wavelet_decompose(work, SHARPEN_SCALES)
                self._prepared.append((scales, residual))
        self._unsharp_prepared: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._usm_cache: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
        self._suffix_cache: dict[int, tuple[tuple[int, int, int], np.ndarray]] = {}
        self._last_applied: tuple[tuple[int, ...], np.ndarray] | None = None

    def _amount_key(self, amount: float) -> int:
        return int(round(float(amount) * 10.0 + 1e-9))

    def _sharpened_scale(
        self,
        channel_index: int,
        scale_index: int,
        amount: float,
    ) -> np.ndarray:
        key = (channel_index, scale_index)
        amount_key = self._amount_key(amount)
        cached = self._usm_cache.get(key)
        if cached is not None and cached[0] == amount_key:
            return cached[1]
        scale = self._prepared[channel_index][0][scale_index]
        if amount <= 0.0:
            out = np.asarray(scale, dtype=np.float32)
        else:
            prepared = self._unsharp_prepared.get(key)
            if prepared is None:
                prepared = _prepare_unsharp_mask(scale, _UNSHARP_STD)
                self._unsharp_prepared[key] = prepared
            out = _apply_prepared_unsharp_mask(*prepared, amount)
        self._usm_cache[key] = (amount_key, out)
        return out

    def apply(
        self, fine: float, medium: float, coarse: float, chunky: float = 0.0
    ) -> np.ndarray:
        amounts = (fine, medium, coarse, chunky)
        keys = tuple(self._amount_key(a) for a in amounts)
        if self._last_applied is not None and self._last_applied[0] == keys:
            return self._last_applied[1]
        suffix_key = (keys[1], keys[2], keys[3])
        channels: list[np.ndarray] = []
        for ch_i, (_scales, residual) in enumerate(self._prepared):
            cached_suf = self._suffix_cache.get(ch_i)
            if cached_suf is not None and cached_suf[0] == suffix_key:
                coarse_base = cached_suf[1]
            else:
                coarse_scales = [
                    self._sharpened_scale(ch_i, s_i, amounts[s_i])
                    for s_i in range(1, SHARPEN_SCALES)
                ]
                coarse_base = _merge_wavelet(coarse_scales, residual)
                self._suffix_cache[ch_i] = (suffix_key, coarse_base)
            fine_layer = self._sharpened_scale(ch_i, 0, amounts[0])
            channels.append(_from_perceptual(_merge_wavelet([fine_layer], coarse_base)))
        if self.is_grayscale:
            out = channels[0]
        elif self.luminance:
            sharpened = channels[0]
            luma = self._luma
            assert luma is not None
            out = (self.src + (sharpened - luma)[..., None]).astype(np.float32, copy=False)
        else:
            out = np.stack(channels, axis=-1)
        self._last_applied = (keys, out)
        return out

    def metrics(
        self, fine: float, medium: float, coarse: float, chunky: float = 0.0
    ) -> tuple[float, float]:
        out = self.apply(fine, medium, coarse, chunky)
        noise = absolute_noise(
            out,
            self.is_grayscale,
            texture_scale=self.texture_scale,
            chromatic=self.chromatic,
        )
        contrast = brightness_increase_pct(self.src, out, self.is_grayscale)
        n = 0.0 if noise is None else float(noise)
        c = 0.0 if contrast is None else float(contrast)
        return n, c


def _auto_wavelet_sharpen_with_raw(
    data: np.ndarray,
    is_grayscale: bool,
    target_noise: float = 3.0,
    target_contrast: float = 15.0,
    *,
    max_amount: float = _MAX_AMOUNT,
    progress: Callable[[float, float, float, float, float, float], None] | None = None,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
    luminance: bool = False,
) -> tuple[AutoSharpenResult, np.ndarray]:
    target_noise = max(0.0, float(target_noise))
    target_contrast = max(0.0, float(target_contrast))
    limit = max(0, int(np.floor(float(max_amount) / _STEP + 1e-6)))

    engine = _SharpenTrialEngine(
        data,
        is_grayscale,
        texture_scale=texture_scale,
        chromatic=chromatic,
        luminance=luminance,
    )
    seen: dict[tuple[int, ...], tuple[float, float]] = {}

    def measure(steps: tuple[int, ...]) -> tuple[float, float]:
        res = seen.get(steps)
        if res is None:
            amounts = [_round_step(s * _STEP) for s in steps]
            res = engine.metrics(*amounts)
            seen[steps] = res
            if progress is not None:
                progress(*amounts, *res)
        return res

    def level_steps(level: int, value: int) -> tuple[int, ...]:
        return tuple(value if i == level else 0 for i in range(SHARPEN_SCALES))

    def pair_steps(finer: int, a: int, b: int) -> tuple[int, ...]:
        steps = [0] * SHARPEN_SCALES
        steps[finer], steps[finer + 1] = a, b
        return tuple(steps)

    def shortfall(n: float, c: float) -> float:
        return (
            ((target_noise - n) / target_noise if target_noise > 0.0 else 0.0)
            + ((target_contrast - c) / target_contrast if target_contrast > 0.0 else 0.0)
        )

    def within(n: float, c: float) -> bool:
        return over_noise(n) <= 0.0 and over_contrast(c) <= 0.0

    def result(steps: tuple[int, ...]) -> tuple[AutoSharpenResult, np.ndarray]:
        n, c = measure(steps)
        amounts = tuple(_round_step(s * _STEP) for s in steps)
        return AutoSharpenResult(*amounts, n, c), engine.apply(*amounts)

    def finish() -> tuple[AutoSharpenResult, np.ndarray]:
        steps = min(
            (k for k, (n, c) in seen.items() if within(n, c)),
            key=lambda k: shortfall(*seen[k]),
        )
        score = shortfall(*seen[steps])
        for _ in range(_TOP_UP_ROUNDS):
            for level in range(SHARPEN_SCALES):
                if steps[level] >= limit:
                    continue
                trial = tuple(s + (i == level) for i, s in enumerate(steps))
                n, c = measure(trial)
                if within(n, c) and shortfall(n, c) < score:
                    steps, score = trial, shortfall(n, c)
                    break
            else:
                break
        return result(steps)

    def over_noise(n: float) -> float:
        return n - target_noise - _EPS

    def over_contrast(c: float) -> float:
        return c - target_contrast - _EPS

    zero = (0,) * SHARPEN_SCALES
    base_noise, base_contrast = measure(zero)
    if over_noise(base_noise) > 0.0 or over_contrast(base_contrast) > 0.0:
        return result(zero)

    alone: list[int] = []
    for level in range(SHARPEN_SCALES):
        guess = 10.0 if not alone or alone[-1] == 0 else 0.5 * alone[-1]
        amount = largest_within(
            lambda s, k=level: over_contrast(measure(level_steps(k, s))[1]),
            0, limit, lo_value=over_contrast(base_contrast), guess=guess,
        )
        alone.append(amount)
        n, c = measure(level_steps(level, amount))
        reaches = amount < limit or over_contrast(c) > -0.02 * target_contrast
        if over_noise(n) <= 0.0 and reaches:
            break
    else:
        chunky = SHARPEN_SCALES - 1
        largest_within(
            lambda s: over_noise(measure(level_steps(chunky, s))[0]),
            0, alone[chunky], lo_value=over_noise(base_noise),
            hi_value=over_noise(measure(level_steps(chunky, alone[chunky]))[0]),
        )
        return finish()

    coarser = len(alone) - 1
    if coarser == 0 or alone[coarser - 1] == 0:
        return finish()

    finer = coarser - 1
    mixes: dict[int, int] = {0: alone[coarser], alone[finer]: 0}

    def mix(a: int) -> int:
        if a not in mixes:
            below = max(k for k in mixes if k < a)
            above = min(k for k in mixes if k > a)
            t = (a - below) / (above - below)
            guess = mixes[below] + t * (mixes[above] - mixes[below])
            mixes[a] = largest_within(
                lambda s: over_contrast(measure(pair_steps(finer, a, s))[1]),
                0, limit, slope=target_contrast / max(alone[coarser], 1), guess=guess,
            )
        return mixes[a]

    largest_within(
        lambda s: over_noise(measure(pair_steps(finer, s, mix(s)))[0]),
        0, alone[finer],
        lo_value=over_noise(measure(level_steps(coarser, alone[coarser]))[0]),
        hi_value=over_noise(measure(level_steps(finer, alone[finer]))[0]),
    )
    return finish()


_LAST_RAW = threading.local()


def _stash_raw(data: np.ndarray, key_obj: object, raw: np.ndarray) -> None:
    _LAST_RAW.entry = (data, key_obj, raw)


def _pop_raw(data: np.ndarray, key_obj: object) -> np.ndarray | None:
    entry = getattr(_LAST_RAW, "entry", None)
    _LAST_RAW.entry = None
    if entry is not None and entry[0] is data and entry[1] is key_obj:
        return entry[2]
    return None


def auto_wavelet_sharpen_params(
    data: np.ndarray,
    is_grayscale: bool,
    target_noise: float = 3.0,
    target_contrast: float = 15.0,
    *,
    max_amount: float = _MAX_AMOUNT,
    progress: Callable[[float, float, float, float, float, float], None] | None = None,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
    luminance: bool = False,
) -> AutoSharpenResult:
    """Find fine/medium/coarse/chunky amounts that reach both targets."""
    res, raw = _auto_wavelet_sharpen_with_raw(
        data, is_grayscale, target_noise, target_contrast,
        max_amount=max_amount, progress=progress,
        texture_scale=texture_scale, chromatic=chromatic, luminance=luminance,
    )
    _stash_raw(data, res, raw)
    return res


def _auto_wavelet_sharpen_channels_with_raw(
    data: np.ndarray,
    target_noise: float = 3.0,
    target_contrast: float = 15.0,
    *,
    max_amount: float = _MAX_AMOUNT,
    progress: Callable[[float, float, float, float, float, float], None] | None = None,
    channel_started: Callable[[int], None] | None = None,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
) -> tuple[list[AutoSharpenResult], np.ndarray]:
    src = np.asarray(data, dtype=np.float32)
    if texture_scale is None:
        texture_scale = estimate_texture_scale(src, False)
    if chromatic is None:
        chromatic = is_chromatic(src, False)
    results: list[AutoSharpenResult] = []
    planes: list[np.ndarray] = []
    prev_plane = None
    for index in range(3):
        if channel_started is not None:
            channel_started(index)
        plane = np.ascontiguousarray(src[..., index])
        if (progress is None and prev_plane is not None
                and np.array_equal(plane.view(np.uint32), prev_plane.view(np.uint32))):
            results.append(results[-1])
            planes.append(planes[-1])
            continue
        prev_plane = plane
        res, raw = _auto_wavelet_sharpen_with_raw(
            plane, True, target_noise, target_contrast,
            max_amount=max_amount, progress=progress,
            texture_scale=texture_scale, chromatic=chromatic,
        )
        results.append(res)
        planes.append(raw)
    return results, np.stack(planes, axis=-1)


def auto_wavelet_sharpen_channel_params(
    data: np.ndarray,
    target_noise: float = 3.0,
    target_contrast: float = 15.0,
    *,
    max_amount: float = _MAX_AMOUNT,
    progress: Callable[[float, float, float, float, float, float], None] | None = None,
    channel_started: Callable[[int], None] | None = None,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
) -> list[AutoSharpenResult]:
    """Run the Auto search on each RGB channel separately."""
    results, raw = _auto_wavelet_sharpen_channels_with_raw(
        data, target_noise, target_contrast,
        max_amount=max_amount, progress=progress, channel_started=channel_started,
        texture_scale=texture_scale, chromatic=chromatic,
    )
    _stash_raw(data, results, raw)
    return results


def verify_auto_params(
    data: np.ndarray,
    is_grayscale: bool,
    fine: float,
    medium: float,
    coarse: float,
    chunky: float = 0.0,
    *,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
    luminance: bool = False,
) -> tuple[float, float]:
    """Return (noise, contrast%) for the given amounts on full data."""
    out = wavelet_sharpen(
        data, is_grayscale, fine, medium, coarse, chunky, luminance=luminance
    )
    if texture_scale is None:
        texture_scale = estimate_texture_scale(data, is_grayscale)
    if chromatic is None:
        chromatic = is_chromatic(data, is_grayscale)
    noise = absolute_noise(
        out,
        is_grayscale,
        texture_scale=texture_scale,
        chromatic=chromatic,
    )
    contrast = brightness_increase_pct(data, out, is_grayscale)
    return (
        0.0 if noise is None else float(noise),
        0.0 if contrast is None else float(contrast),
    )
