"""Auto parameter search for wavelet sharpen (noise + contrast targets)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from planetary_tools.core.brightness import brightness_increase_pct
from planetary_tools.core.noise import (
    absolute_noise,
    estimate_texture_scale,
    is_chromatic,
)
from planetary_tools.core.colour import linear_luminance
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
        # Bound the cache: a long search must not retain a full image for
        # every tested amount. Unchanged scales still reuse their last result.
        self._usm_cache: dict[tuple[int, int], tuple[int, np.ndarray]] = {}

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
        channels: list[np.ndarray] = []
        for ch_i, (_scales, residual) in enumerate(self._prepared):
            sharpened = [
                self._sharpened_scale(ch_i, s_i, amounts[s_i])
                for s_i in range(SHARPEN_SCALES)
            ]
            channels.append(_from_perceptual(_merge_wavelet(sharpened, residual)))
        if self.is_grayscale:
            return channels[0]
        if self.luminance:
            sharpened = channels[0]
            luma = self._luma
            assert luma is not None
            return (self.src + (sharpened - luma)[..., None]).astype(np.float32)
        return np.stack(channels, axis=-1)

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


def _largest_within(
    f: Callable[[int], float],
    lo: int,
    hi: int,
    *,
    lo_value: float | None = None,
    hi_value: float | None = None,
    slope: float | None = None,
    guess: float | None = None,
) -> int:
    """Largest whole step ``x`` in ``[lo, hi]`` with ``f(x) <= 0``.

    ``f`` rises with ``x``; ``lo`` is taken as feasible. ``hi_value`` given
    means ``hi`` is known to be infeasible; without it ``hi`` is only the
    upper limit, and is returned if it proves feasible. Each trial is placed
    by interpolating between the bracket ends, or, with one end known, by
    following ``slope`` from it, so a near-linear ``f`` takes two or three
    trials. Illinois weighting keeps a curved ``f`` from holding one end.
    """
    top = hi if hi_value is not None else hi + 1
    last = None if lo_value is None else (lo, lo_value)
    kept = 0  # +n: lo kept n times running, -n: the top end kept
    while top - lo > 1:
        if guess is not None:
            x = guess
            guess = None
        elif lo_value is not None and hi_value is not None:
            w_lo = lo_value * (0.5 if kept >= 2 else 1.0)
            w_hi = hi_value * (0.5 if kept <= -2 else 1.0)
            x = lo + (top - lo) * (-w_lo) / max(w_hi - w_lo, _EPS)
        elif lo_value is not None and slope is not None:
            # Aim slightly past the root, so the next trial brackets it.
            x = lo + 1.1 * (-lo_value) / slope + 1.0
        elif hi_value is not None and slope is not None:
            x = top - hi_value / slope
        else:
            x = 2 * lo + 1
        x = int(min(top - 1, max(lo + 1, np.floor(x + 0.5))))
        value = float(f(x))
        if last is not None and x != last[0]:
            step_slope = (value - last[1]) / (x - last[0])
            if step_slope > _EPS:
                slope = step_slope
        last = (x, value)
        if value <= 0.0:
            lo, lo_value = x, value
            kept = min(kept, 0) - 1
        else:
            top, hi_value = x, value
            kept = max(kept, 0) + 1
    return lo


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
    """Find fine/medium/coarse/chunky amounts that reach both targets.

    Never exceeds ``target_noise`` or ``target_contrast``; an image already
    noisier than ``target_noise`` is left unsharpened. Finer levels add
    more noise for each percent of contrast, so the finest sharpening that
    can reach both targets is used:

    1. Fine alone, raised to the contrast target. If its noise is within the
       target, the contrast target is reached first, and that is the result.
    2. Otherwise each coarser level alone is raised to the contrast target,
       until one stays within the noise target.
    3. That level and the next finer one are then mixed along the contrast
       target, as much of the finer level as the noise target allows, so the
       result meets both targets together.
    4. If even chunky alone exceeds the noise target at the contrast target,
       chunky is raised to the noise target instead.

    Amounts are whole 0.1 steps. Each search interpolates between trials,
    as noise and contrast change smoothly with each amount. The result is
    the trial nearest both targets, with single 0.1 steps of any level
    added while they bring it nearer.

    Pass session-pinned ``texture_scale`` / ``chromatic`` (from the document at
    load) so the search uses the same residual probes as the UI readout.
    """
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
        result = seen.get(steps)
        if result is None:
            amounts = [_round_step(s * _STEP) for s in steps]
            result = engine.metrics(*amounts)
            seen[steps] = result
            if progress is not None:
                progress(*amounts, *result)
        return result

    def level_steps(level: int, value: int) -> tuple[int, ...]:
        """Steps of one level alone."""
        return tuple(value if i == level else 0 for i in range(SHARPEN_SCALES))

    def pair_steps(finer: int, a: int, b: int) -> tuple[int, ...]:
        """``a`` steps of level ``finer`` and ``b`` of the next coarser one."""
        steps = [0] * SHARPEN_SCALES
        steps[finer], steps[finer + 1] = a, b
        return tuple(steps)

    def shortfall(n: float, c: float) -> float:
        """How far short of the targets a trial falls, as summed fractions.

        Summed, so more contrast still counts when the noise target cannot
        be reached, as when fine alone reaches the contrast target first.
        """
        return (
            ((target_noise - n) / target_noise if target_noise > 0.0 else 0.0)
            + ((target_contrast - c) / target_contrast if target_contrast > 0.0 else 0.0)
        )

    def within(n: float, c: float) -> bool:
        return over_noise(n) <= 0.0 and over_contrast(c) <= 0.0

    def result(steps: tuple[int, ...]) -> AutoSharpenResult:
        n, c = measure(steps)
        return AutoSharpenResult(*(_round_step(s * _STEP) for s in steps), n, c)

    def finish() -> AutoSharpenResult:
        """The trial nearest both targets, topped up by single 0.1 steps.

        The coarser level's 0.1 steps can leave contrast short, and a trial
        on the other side of a step may come nearer both targets.
        """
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
        # Already past a target: leave the image unsharpened. Coarse levels
        # can lower the peak-normalised noise score, but not the grain.
        return result(zero)

    # 1-2: each level alone, up to the contrast target.
    alone: list[int] = []
    for level in range(SHARPEN_SCALES):
        guess = 10.0 if not alone or alone[-1] == 0 else 0.5 * alone[-1]
        amount = _largest_within(
            lambda s, k=level: over_contrast(measure(level_steps(k, s))[1]),
            0, limit, lo_value=over_contrast(base_contrast), guess=guess,
        )
        alone.append(amount)
        n, c = measure(level_steps(level, amount))
        reaches = amount < limit or over_contrast(c) > -0.02 * target_contrast
        if over_noise(n) <= 0.0 and reaches:
            break
    else:
        # 4: no level reaches the contrast target within the noise target.
        chunky = SHARPEN_SCALES - 1
        _largest_within(
            lambda s: over_noise(measure(level_steps(chunky, s))[0]),
            0, alone[chunky], lo_value=over_noise(base_noise),
            hi_value=over_noise(measure(level_steps(chunky, alone[chunky]))[0]),
        )
        return finish()

    coarser = len(alone) - 1
    if coarser == 0 or alone[coarser - 1] == 0:
        # Fine reaches the contrast target first, or the finer level's
        # smallest step already passes it.
        return finish()

    # 3: mix the coarser level with the next finer one along the contrast
    # target; the finer level's share sets the noise.
    finer = coarser - 1
    mixes: dict[int, int] = {0: alone[coarser], alone[finer]: 0}

    def mix(a: int) -> int:
        """Most of the coarser level that keeps ``a`` within the contrast target."""
        if a not in mixes:
            below = max(k for k in mixes if k < a)
            above = min(k for k in mixes if k > a)
            t = (a - below) / (above - below)
            guess = mixes[below] + t * (mixes[above] - mixes[below])
            mixes[a] = _largest_within(
                lambda s: over_contrast(measure(pair_steps(finer, a, s))[1]),
                0, limit, slope=target_contrast / max(alone[coarser], 1), guess=guess,
            )
        return mixes[a]

    _largest_within(
        lambda s: over_noise(measure(pair_steps(finer, s, mix(s)))[0]),
        0, alone[finer],
        lo_value=over_noise(measure(level_steps(coarser, alone[coarser]))[0]),
        hi_value=over_noise(measure(level_steps(finer, alone[finer]))[0]),
    )
    return finish()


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
    """Run the Auto search on each RGB channel separately.

    Each channel is scored on its own, as a greyscale plane, using the
    image's texture scale and colour flag so its noise score is on the same
    scale as the RGB readout. ``channel_started`` is called with 0, 1, 2.
    """
    src = np.asarray(data, dtype=np.float32)
    if texture_scale is None:
        texture_scale = estimate_texture_scale(src, False)
    if chromatic is None:
        chromatic = is_chromatic(src, False)
    results = []
    for index in range(3):
        if channel_started is not None:
            channel_started(index)
        results.append(auto_wavelet_sharpen_params(
            src[..., index], True, target_noise, target_contrast,
            max_amount=max_amount, progress=progress,
            texture_scale=texture_scale, chromatic=chromatic,
        ))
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
