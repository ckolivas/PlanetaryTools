"""Noise estimation for enhance-filter readouts.

Pipeline
--------
1. Crop to subject bounding box (wide FOV ≈ tight crop of the same disk).
2. Lanczos-downsample for speed (not pixel stride — that aliases residual).
3. Estimate a **texture / blur scale** (PSF proxy) from multi-scale DoG energy
   on the subject — softer stacks peak at coarser scales.
4. Score residual energy at scales derived from that PSF proxy:
   * fine high-pass MAD (bulk noise)
   * a bounded-weight p99 contribution (sparse speckles)
   * mid-scale band-pass MAD (coarser salt), lightly weighted
   Remove the smooth component of each residual first so subject curvature
   is not scored as grain. Combine MAD and tail amplitudes without dividing
   by MAD: an inverse-MAD boost can decrease as actual noise increases.

Peak-normalized so global stretch does not inflate the score.

Calibration sources for PSF↔scale mapping: good.png, poor.png, blue.png
(unsharpened stacks). Already-sharpened samples (e.g. smooth/noisy) were not
used to set the mapping.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from planetary_tools.core.colour import linear_luminance
from planetary_tools.core.scale import scale_image

# Fraction of lowest local-contrast *signal* pixels treated as flat.
_FLAT_QUANTILE = 0.35
# Tighter flats for colour images (chrominance edges inflate residual tails).
_FLAT_QUANTILE_COLOR = 0.20
_LOCAL_WIN = 7
_MIN_SAMPLES = 64
_MAX_SIDE = 512
_BBOX_PAD_FRAC = 0.05
_BBOX_PAD_MIN = 2
# Median (max−min)/max on bright pixels above this ⇒ treat as colour.
_CHROMA_SAT_THRESHOLD = 0.02

_SIGNAL_PEAK_FRACTION = 0.05
_SIGNAL_ABS_FLOOR = 1e-4

# Multi-scale DoG probes for texture / blur scale estimation (pixels).
_TEXTURE_SIGMAS = (0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0)
_TEXTURE_DOG_RATIO = 1.6
_TEXTURE_SCALE_MIN = 0.8
_TEXTURE_SCALE_MAX = 6.5

# Map texture scale s → residual filter sigmas (calibrated on good/poor/blue).
# Softer / coarser source content → larger s → residual probes coarser speckles.
_HP_FROM_S = 0.35
_HP_MIN, _HP_MAX = 0.6, 2.5
_BP_LO_FROM_S = 0.55
_BP_HI_FROM_S = 1.5
_BP_LO_MIN, _BP_HI_MAX = 0.9, 10.0
_BP_MIN_WIDTH = 1.0

# For unit MAD of a Gaussian, |x| p99 ≈ 3.8 · MAD.
_GAUSS_P99_OVER_MAD = 3.8
# Mix bulk MAD with the p99 amplitude expressed on the same MAD scale.
# Positive weights keep either statistic from reducing the score when it
# increases. Do not multiply by p99/MAD or subtract MAD from the tail term.
_TAIL_WEIGHT = 0.25
# Texture scale above this is treated as a soft / large-PSF source (blue≈4.3;
# good/poor≈3.9). Soft sources get mid-scale salt weighted much more heavily.
_TEXTURE_SOFT_REF = 4.15
_TEXTURE_SOFT_BOOST = 0.50  # multiplies fine-score for soft mono sources
_BANDPASS_MAD_WEIGHT = 0.18  # light band MAD for normal (sharp) mono sources
_BANDPASS_MAD_WEIGHT_COLOR = 0.10  # colour: avoid scoring chroma structure
# Soft mono band-pass: catch coarse wavelet salt that fine residual misses.
_SOFT_BAND_MAD_WEIGHT = 0.20
_SOFT_BAND_MAD_FROM_S = 0.90  # extra × max(0, s − soft_ref)
# Colour: channel-wise sharpen injects L residual; keep MAD-focused scoring.
_COLOR_TAIL_WEIGHT = 0.10

NOISE_DISPLAY_SCALE = 1000.0
_LUMINANCE_BLOCK_PIXELS = 65536


def _luminance(data: np.ndarray, is_grayscale: bool) -> np.ndarray:
    arr = np.asarray(data)
    if is_grayscale or arr.ndim == 2:
        return np.asarray(arr if arr.ndim == 2 else arr[..., 0], dtype=np.float64)
    if arr.size <= _LUMINANCE_BLOCK_PIXELS * 3 or arr.shape[-1] < 3:
        return linear_luminance(np.asarray(arr, dtype=np.float64)).astype(np.float64)
    rgb = arr[..., :3]
    result = np.empty(rgb.shape[:-1], dtype=np.float64)
    flat_result = result.reshape(-1)
    offset = 0
    # Preserve the original float64 arithmetic and intermediate float32
    # luminance rounding without a full RGB float64 copy. C-order blocks
    # contain whole RGB triplets, including for strided source images.
    with np.nditer(
        rgb, flags=['external_loop', 'buffered', 'refs_ok'], order='C',
        op_dtypes=[np.float64], casting='unsafe',
        buffersize=_LUMINANCE_BLOCK_PIXELS * 3,
    ) as blocks:
        for values in blocks:
            lum = linear_luminance(values.reshape(-1, 3))
            flat_result[offset:offset + lum.size] = lum
            offset += lum.size
    return result


def _crop_to_subject(lum: np.ndarray) -> np.ndarray:
    """Crop to the bright-subject bounding box so empty FOV does not bias the noise score."""
    if lum.size == 0:
        return lum
    peak = float(np.percentile(lum, 99.0))
    floor = max(_SIGNAL_PEAK_FRACTION * peak, _SIGNAL_ABS_FLOOR)
    mask = lum >= floor
    if np.count_nonzero(mask) < _MIN_SAMPLES:
        return lum
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    y0, y1 = int(ys[0]), int(ys[-1])
    x0, x1 = int(xs[0]), int(xs[-1])
    h = y1 - y0 + 1
    w = x1 - x0 + 1
    pad_y = max(_BBOX_PAD_MIN, int(round(h * _BBOX_PAD_FRAC)))
    pad_x = max(_BBOX_PAD_MIN, int(round(w * _BBOX_PAD_FRAC)))
    y0 = max(0, y0 - pad_y)
    x0 = max(0, x0 - pad_x)
    y1 = min(lum.shape[0] - 1, y1 + pad_y)
    x1 = min(lum.shape[1] - 1, x1 + pad_x)
    return lum[y0 : y1 + 1, x0 : x1 + 1]


def _downsample_for_speed(lum: np.ndarray) -> np.ndarray:
    """Lanczos-downsample so the longest side is at most ``_MAX_SIDE``."""
    h, w = lum.shape[:2]
    longest = max(h, w)
    if longest <= _MAX_SIDE:
        return np.asarray(lum, dtype=np.float64)
    scale = _MAX_SIDE / float(longest)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = scale_image(np.asarray(lum, dtype=np.float32), new_w, new_h)
    return np.asarray(resized, dtype=np.float64)


def _prepare_luminance(data: np.ndarray, is_grayscale: bool) -> np.ndarray:
    """Subject crop then optional downsample for a framing-robust sample."""
    lum = _luminance(data, is_grayscale)
    lum = _crop_to_subject(lum)
    return _downsample_for_speed(lum)


def _local_std(lum: np.ndarray, size: int = _LOCAL_WIN) -> np.ndarray:
    mean = uniform_filter(lum, size=size, mode="reflect")
    mean_sq = uniform_filter(lum * lum, size=size, mode="reflect")
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return np.sqrt(var)


def _mad(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def _p99_abs(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.percentile(np.abs(values), 99.0))


def _residual_noise_level(values: np.ndarray, tail_weight: float) -> float:
    """MAD-scale amplitude with a finite contribution from sparse speckles.

    For Gaussian residuals both terms estimate the same amplitude. A sparse
    tail still contributes when MAD is zero, but cannot be amplified by a
    small denominator or decline merely because the bulk MAD rises.
    """
    return (
        (1.0 - tail_weight) * _mad(values)
        + tail_weight * _p99_abs(values) / _GAUSS_P99_OVER_MAD
    )


def _signal_mask(lum: np.ndarray) -> np.ndarray:
    peak = float(np.percentile(lum, 99.0))
    floor = max(_SIGNAL_PEAK_FRACTION * peak, _SIGNAL_ABS_FLOOR)
    return lum >= floor


def _noise_sample_mask(
    lum: np.ndarray,
    *,
    flat_quantile: float = _FLAT_QUANTILE,
) -> np.ndarray:
    signal = _signal_mask(lum)
    n_signal = int(signal.sum())
    if n_signal < _MIN_SAMPLES:
        return np.ones(lum.shape, dtype=bool)
    local = _local_std(lum)
    thr = float(np.quantile(local[signal], flat_quantile))
    mask = signal & (local <= thr)
    if int(mask.sum()) < _MIN_SAMPLES:
        return signal
    return mask


def is_chromatic(data: np.ndarray, is_grayscale: bool) -> bool:
    """True when the image has meaningful colour (not grey RGB or mono)."""
    if is_grayscale:
        return False
    arr = np.asarray(data)
    if arr.ndim < 3 or arr.shape[-1] < 3:
        return False
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        arr = np.asarray(arr, dtype=np.float64)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Extrema retain the native floating values; comparisons and saturation
    # still use float64 so pixels at the signal/colour thresholds cannot move.
    mx = np.maximum(np.maximum(r, g), b).astype(np.float64, copy=False)
    peak = float(mx.max())
    mask = mx > 0.05 * max(peak, 1e-12)
    n_sig = int(np.count_nonzero(mask))
    if n_sig < _MIN_SAMPLES:
        return False
    selected_max = mx[mask]
    if n_sig * 2 < mask.size:
        selected_min = np.asarray(np.minimum(np.minimum(r[mask], g[mask]), b[mask]), dtype=np.float64)
    else:
        mn = np.minimum(np.minimum(r, g), b)
        selected_min = np.asarray(mn[mask], dtype=np.float64)
    sat = (selected_max - selected_min) / (selected_max + 1e-8)
    return float(np.median(sat)) > _CHROMA_SAT_THRESHOLD


def estimate_texture_scale(
    data: np.ndarray,
    is_grayscale: bool,
) -> float:
    """Estimate characteristic subject texture / blur scale in prepared pixels.

    Energy-weighted mean of multi-scale DoG responses on the signal mask.
    Larger values indicate softer stacks / coarser residual structure (PSF proxy).
    """
    lum = _prepare_luminance(data, is_grayscale)
    return _estimate_texture_scale_from_lum(lum)


def _estimate_texture_scale_from_lum(lum: np.ndarray) -> float:
    mask = _signal_mask(lum)
    if int(mask.sum()) < _MIN_SAMPLES:
        mask = np.ones(lum.shape, dtype=bool)

    sigmas = np.asarray(_TEXTURE_SIGMAS, dtype=np.float64)
    energies = np.empty(sigmas.shape, dtype=np.float64)
    for i, s in enumerate(sigmas):
        a = gaussian_filter(lum, float(s), mode="reflect")
        b = gaussian_filter(lum, float(s * _TEXTURE_DOG_RATIO), mode="reflect")
        dog = (a - b) / max(float(s), 1e-6)
        v = dog[mask]
        med = float(np.median(v))
        energies[i] = float(np.median(np.abs(v - med)))

    total = float(energies.sum())
    if total < 1e-18:
        return 2.5  # neutral default
    weights = energies / total
    scale = float(np.sum(sigmas * weights))
    return float(np.clip(scale, _TEXTURE_SCALE_MIN, _TEXTURE_SCALE_MAX))


def _scales_from_texture(texture_scale: float) -> tuple[float, float, float]:
    """Return (hp_sigma, bandpass_lo, bandpass_hi) from texture scale s."""
    s = float(texture_scale)
    hp = float(np.clip(_HP_FROM_S * s, _HP_MIN, _HP_MAX))
    bp_lo = float(np.clip(_BP_LO_FROM_S * s, _BP_LO_MIN, _BP_HI_MAX))
    bp_hi = float(np.clip(_BP_HI_FROM_S * s, bp_lo + _BP_MIN_WIDTH, _BP_HI_MAX))
    return hp, bp_lo, bp_hi


def _hybrid_noise_level(
    lum: np.ndarray,
    peak: float,
    texture_scale: float,
    *,
    chromatic: bool = False,
) -> float | None:
    hp, bp_lo, bp_hi = _scales_from_texture(texture_scale)
    flat_q = _FLAT_QUANTILE_COLOR if chromatic else _FLAT_QUANTILE
    mask = _noise_sample_mask(lum, flat_quantile=flat_q)
    fine = lum - gaussian_filter(lum, hp, mode="reflect")
    # A single high-pass also responds to smooth curvature in the disk,
    # rings and halo. High-pass the residual again before sampling; this
    # rejects that broad component without discarding isolated speckles.
    fine = (fine - gaussian_filter(fine, hp, mode="reflect"))[mask]
    if fine.size < _MIN_SAMPLES:
        return None

    fine_score = _residual_noise_level(
        fine, _COLOR_TAIL_WEIGHT if chromatic else _TAIL_WEIGHT
    ) / peak
    soft = 0.0 if chromatic else max(0.0, float(texture_scale) - _TEXTURE_SOFT_REF)
    fine_score *= 1.0 + _TEXTURE_SOFT_BOOST * soft

    band = (
        gaussian_filter(lum, bp_lo, mode="reflect")
        - gaussian_filter(lum, bp_hi, mode="reflect")
    )
    band = (band - gaussian_filter(band, bp_lo, mode="reflect"))[mask]
    if chromatic:
        band_score = _BANDPASS_MAD_WEIGHT_COLOR * _mad(band) / peak
    elif soft > 0.0:
        # Soft mono: mid-scale salt after medium/coarse wavelet.
        band_score = (
            (_SOFT_BAND_MAD_WEIGHT + _SOFT_BAND_MAD_FROM_S * soft)
            * _residual_noise_level(band, _TAIL_WEIGHT)
        ) / peak
    else:
        band_score = _BANDPASS_MAD_WEIGHT * _mad(band) / peak

    return max(fine_score, band_score)


def flat_region_noise_level(
    data: np.ndarray,
    is_grayscale: bool,
    *,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
) -> float | None:
    """Peak-normalized hybrid noise level in subject flat regions.

    If ``texture_scale`` is omitted it is estimated from ``data``. Pass a
    scale estimated from the *unsharpened source* when scoring sharpened
    trials (e.g. auto search) so residual probes stay matched to the PSF.

    Colour images use a calmer score (MAD-focused) so good RGB stacks are not
    treated as noisier than good monochrome of similar quality.
    """
    lum = _prepare_luminance(data, is_grayscale)
    if lum.size == 0:
        return None
    peak = float(np.max(lum))
    if peak < 1e-12:
        return None
    if texture_scale is None:
        texture_scale = _estimate_texture_scale_from_lum(lum)
    if chromatic is None:
        chromatic = is_chromatic(data, is_grayscale)
    return _hybrid_noise_level(
        lum, peak, texture_scale, chromatic=chromatic
    )


def absolute_noise(
    data: np.ndarray,
    is_grayscale: bool,
    *,
    texture_scale: float | None = None,
    chromatic: bool | None = None,
) -> float | None:
    """Noise score for UI display (hybrid level × NOISE_DISPLAY_SCALE)."""
    level = flat_region_noise_level(
        data,
        is_grayscale,
        texture_scale=texture_scale,
        chromatic=chromatic,
    )
    if level is None:
        return None
    return level * NOISE_DISPLAY_SCALE
