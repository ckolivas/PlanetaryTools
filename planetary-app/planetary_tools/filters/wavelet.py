"""Wavelet sharpening and denoising with GEGL-compatible decomposition."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter

from planetary_tools.core.colour import (
    _TRANSFER_BLOCK_SIZE,
    _transfer_block,
    linear_luminance,
    linear_to_srgb,
    srgb_to_linear,
)

NUM_SCALES = 3
# Sharpen decomposes one level further (fine/medium/coarse/chunky).
SHARPEN_SCALES = 4
# Merge detail can take up to 4 finest scales from the secondary image.
MERGE_SCALES = 4
# GIMP wavelet-decompose: wavelet-blur radius 2**scale_index → 1, 2, 4, 8.
_WAVELET_RADII = (1.0, 2.0, 4.0, 8.0)
# GIMP unsharp-mask on scale layers uses std-dev 16.
_UNSHARP_STD = 16.0
# Detail extract / merge midpoint in R'G'B' float (GEGL non-legacy
# grain-extract / grain-merge formula).
_DETAIL_MIDPOINT = 0.5


_BLUR_STRIP_ROWS = 64


def _wavelet_blur_1d_horizontal(channel: np.ndarray, radius: float) -> np.ndarray:
    """One horizontal pass of gegl:wavelet-blur-1d (HAT, weights 0.25/0.5/0.25)."""
    r = int(np.ceil(radius))
    if r <= 0:
        return np.asarray(channel, dtype=np.float64)

    arr = np.asarray(channel, dtype=np.float64)
    height, width = arr.shape
    out = np.empty((height, width), dtype=np.float64)
    if width <= 2 * r:
        padded = np.pad(arr, ((0, 0), (r, r)), mode="edge")
        return (
            0.25 * padded[:, :width]
            + 0.5 * padded[:, r : r + width]
            + 0.25 * padded[:, 2 * r : 2 * r + width]
        )
    buf = np.empty((_BLUR_STRIP_ROWS, width), dtype=np.float64)
    for y0 in range(0, height, _BLUR_STRIP_ROWS):
        y1 = min(y0 + _BLUR_STRIP_ROWS, height)
        s = arr[y0:y1]
        o = out[y0:y1]
        t = buf[: y1 - y0]
        # Left term (0.25 * L)
        np.multiply(s[:, :1], 0.25, out=o[:, :r])
        np.multiply(s[:, : width - r], 0.25, out=o[:, r:])
        # Center term (+ 0.5 * C)
        np.multiply(s, 0.5, out=t)
        o += t
        # Right term (+ 0.25 * R)
        np.multiply(s[:, r:], 0.25, out=t[:, : width - r])
        np.multiply(s[:, -1:], 0.25, out=t[:, width - r :])
        o += t
    return out


def _wavelet_blur_1d_vertical(channel: np.ndarray, radius: float) -> np.ndarray:
    """One vertical pass of gegl:wavelet-blur-1d."""
    r = int(np.ceil(radius))
    if r <= 0:
        return np.asarray(channel, dtype=np.float64)

    arr = np.asarray(channel, dtype=np.float64)
    height, width = arr.shape
    if height <= 2 * r:
        padded = np.pad(arr, ((r, r), (0, 0)), mode="edge")
        return (
            0.25 * padded[:height, :]
            + 0.5 * padded[r : r + height, :]
            + 0.25 * padded[2 * r : 2 * r + height, :]
        )
    out = np.empty((height, width), dtype=np.float64)
    buf = np.empty((_BLUR_STRIP_ROWS, width), dtype=np.float64)
    for y0 in range(0, height, _BLUR_STRIP_ROWS):
        y1 = min(y0 + _BLUR_STRIP_ROWS, height)
        o = out[y0:y1]
        t = buf[: y1 - y0]
        # Left (top) term: rows max(0, y - r)
        if y0 >= r:
            np.multiply(arr[y0 - r : y1 - r], 0.25, out=o)
        else:
            top_n = min(r - y0, y1 - y0)
            np.multiply(arr[0:1], 0.25, out=o[:top_n])
            if top_n < y1 - y0:
                np.multiply(arr[0 : y1 - y0 - top_n], 0.25, out=o[top_n:])
        # Center term: + 0.5 * arr[y0:y1]
        np.multiply(arr[y0:y1], 0.5, out=t)
        o += t
        # Right (bottom) term: rows min(height - 1, y + r)
        if y1 + r <= height:
            np.multiply(arr[y0 + r : y1 + r], 0.25, out=t)
        else:
            valid_n = max(0, height - r - y0)
            if valid_n > 0:
                np.multiply(arr[y0 + r : height], 0.25, out=t[:valid_n])
            np.multiply(arr[height - 1 : height], 0.25, out=t[valid_n:])
        o += t
    return out


def wavelet_blur(channel: np.ndarray, radius: float) -> np.ndarray:
    """Full gegl:wavelet-blur (horizontal then vertical)."""
    if radius <= 0.0:
        return np.asarray(channel, dtype=np.float32)
    tmp = _wavelet_blur_1d_horizontal(channel, radius)
    tmp = _wavelet_blur_1d_vertical(tmp, radius)
    return tmp.astype(np.float32)


def _to_perceptual(channel: np.ndarray) -> np.ndarray:
    """Document linear light → R'G'B' float (gegl:wavelet-blur working format)."""
    # Do not clamp: preserve values already above 100% linear.
    return linear_to_srgb(channel, clamp=False).astype(np.float64)


def _from_perceptual(channel: np.ndarray) -> np.ndarray:
    """R'G'B' float result → document linear light (unclamped).

    Highlight overshoot is left intact so optional post-process clamp and the
    brightness-increase readout can see values above 100%.
    """
    return srgb_to_linear(channel, clamp=False)


def _detail_extract(channel: np.ndarray, blurred: np.ndarray) -> np.ndarray:
    """Detail extract (GIMP grain-extract formula) without clamping scale layers."""
    comp = (
        np.asarray(channel, dtype=np.float64)
        - np.asarray(blurred, dtype=np.float64)
        + _DETAIL_MIDPOINT
    )
    return comp.astype(np.float32)


def _detail_merge(base: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """Detail merge (GIMP grain-merge formula) without clamping the result.

    Left open so the recomposed image can exceed 100% (highlight overshoot)
    for the optional clamp post-process and brightness-increase readout.
    """
    comp = (
        np.asarray(base, dtype=np.float64)
        + np.asarray(layer, dtype=np.float64)
        - _DETAIL_MIDPOINT
    )
    return comp.astype(np.float32)


def _wavelet_decompose(
    channel: np.ndarray,
    n_scales: int = NUM_SCALES,
    *,
    skip_extract: int = 0,
) -> tuple[list[np.ndarray], np.ndarray]:
    """plug-in-wavelet-decompose in R'G'B' float (detail-extract scales)."""
    scales: list[np.ndarray] = []
    current = np.asarray(channel, dtype=np.float64)
    for i in range(n_scales):
        radius = _WAVELET_RADII[i] if i < len(_WAVELET_RADII) else 2.0 ** i
        blurred = wavelet_blur(current, radius).astype(np.float64)
        if i < skip_extract:
            scales.append(np.empty(0, dtype=np.float32))
        else:
            scales.append(_detail_extract(current, blurred))
        current = blurred
    return scales, current.astype(np.float32)


def _merge_wavelet(scales: list[np.ndarray], residual: np.ndarray) -> np.ndarray:
    """Recompose with detail merge coarse → fine (GIMP layer-stack order)."""
    res = np.asarray(residual, dtype=np.float32)
    if not scales:
        return res
    if res.size <= _TRANSFER_BLOCK_SIZE:
        out = res
        for scale in reversed(scales):
            out = _detail_merge(out, scale)
        return out
    out = np.empty(res.shape, dtype=np.float32)
    flat_out = out.reshape(-1)
    flat_res = res.reshape(-1)
    flat_scales = [np.asarray(s, dtype=np.float32).reshape(-1) for s in reversed(scales)]
    n = flat_res.size
    for i in range(0, n, _TRANSFER_BLOCK_SIZE):
        j = min(i + _TRANSFER_BLOCK_SIZE, n)
        acc = flat_res[i:j]
        for fs in flat_scales:
            acc = (acc.astype(np.float64) + fs[i:j].astype(np.float64) - _DETAIL_MIDPOINT).astype(np.float32)
        flat_out[i:j] = acc
    return out


def _unsharp_mask(layer: np.ndarray, std_dev: float, amount: float) -> np.ndarray:
    """gegl:unsharp-mask with threshold 0: input + scale × (input − blur).

    GEGL's gegl:gaussian-blur prepares with "RGB float" (linear), so for
    R'G'B' scale layers the gaussian is computed in linear light.  The USM
    arithmetic also runs in linear; results are not clipped so scale-layer
    and recomposed overshoot are visible to the brightness readout.
    """
    if amount == 0.0:
        return np.asarray(layer, dtype=np.float32)
    layer_lin, detail = _prepare_unsharp_mask(layer, std_dev)
    return _apply_prepared_unsharp_mask(layer_lin, detail, amount)


def _prepare_unsharp_mask(layer: np.ndarray, std_dev: float) -> tuple[np.ndarray, np.ndarray]:
    """Amount-independent linear-light input and high-pass detail."""
    layer_f32 = np.asarray(layer, dtype=np.float32)
    layer_lin_f32 = srgb_to_linear(layer_f32, clamp=False)
    layer_lin64 = layer_lin_f32.astype(np.float64)
    blurred = gaussian_filter(layer_lin64, std_dev)
    np.subtract(layer_lin64, blurred, out=blurred)
    return layer_lin_f32, blurred


def _apply_prepared_unsharp_mask(layer_lin: np.ndarray, detail: np.ndarray, amount: float) -> np.ndarray:
    if layer_lin.size <= _TRANSFER_BLOCK_SIZE:
        usm_lin = np.asarray(layer_lin, dtype=np.float64) + amount * detail
        return linear_to_srgb(usm_lin, clamp=False)
    result = np.empty(layer_lin.shape, dtype=np.float32)
    flat_lin = layer_lin.reshape(-1)
    flat_det = detail.reshape(-1)
    flat_out = result.reshape(-1)
    n = flat_lin.size
    for i in range(0, n, _TRANSFER_BLOCK_SIZE):
        j = min(i + _TRANSFER_BLOCK_SIZE, n)
        usm_blk = np.asarray(flat_lin[i:j], dtype=np.float64) + amount * flat_det[i:j]
        flat_out[i:j] = _transfer_block(usm_blk, encode=True, clamp=False)
    return result


def _process_channels(
    data: np.ndarray,
    is_grayscale: bool,
    per_channel,
) -> np.ndarray:
    if is_grayscale:
        ch = data if data.ndim == 2 else data[..., 0]
        return per_channel(ch)

    src = np.asarray(data, dtype=np.float32)
    unique: list[tuple[int, np.ndarray]] = []
    copy_from: dict[int, int] = {}
    prev = None
    for c in range(3):
        ch = src[..., c]
        if prev is not None and np.array_equal(ch.view(np.uint32), prev.view(np.uint32)):
            copy_from[c] = c - 1
            continue
        prev = ch
        unique.append((c, ch))

    channels: list[np.ndarray | None] = [None, None, None]
    if len(unique) > 1 and src.shape[0] * src.shape[1] >= 250_000:
        with ThreadPoolExecutor(max_workers=len(unique)) as pool:
            futs = [(c, pool.submit(per_channel, ch)) for c, ch in unique]
            for c, fut in futs:
                channels[c] = fut.result()
    else:
        for c, ch in unique:
            channels[c] = per_channel(ch)
    for c, src_c in copy_from.items():
        channels[c] = channels[src_c]
    return np.stack(channels, axis=-1)


def wavelet_sharpen(
    data: np.ndarray,
    is_grayscale: bool,
    fine: float = 16.0,
    medium: float = 8.0,
    coarse: float = 1.0,
    chunky: float = 0.0,
    luminance: bool = False,
) -> np.ndarray:
    """Sharpen four spatial scales with independent wavelet detail amounts.

    Decompose and merge operate in R'G'B' perceptual float (matching
    gegl:wavelet-blur-1d).  The unsharp-mask step converts each scale
    layer to linear light (matching gegl:gaussian-blur which uses "RGB
    float"), applies USM there, and converts back before merge.

    When ``luminance`` is true on RGB data, only BT.709 luma is sharpened
    and the luma delta is added back to linear RGB (chroma is unchanged).
    """
    amounts = (fine, medium, coarse, chunky)

    def sharpen_channel(ch: np.ndarray) -> np.ndarray:
        work = _to_perceptual(ch)
        scales, residual = _wavelet_decompose(work, SHARPEN_SCALES)
        sharpened = [
            _unsharp_mask(scale, _UNSHARP_STD, amounts[i])
            for i, scale in enumerate(scales)
        ]
        return _from_perceptual(_merge_wavelet(sharpened, residual))

    if luminance and not is_grayscale:
        src = np.asarray(data, dtype=np.float32)
        luma = linear_luminance(src)
        sharpened = sharpen_channel(luma)
        delta = sharpened - luma
        return (src + delta[..., None]).astype(np.float32, copy=False)

    return _process_channels(data, is_grayscale, sharpen_channel)


def wavelet_sharpen_channels(data: np.ndarray, amounts) -> np.ndarray:
    """Sharpen each RGB channel with its own (fine, medium, coarse, chunky).

    Identical to ``wavelet_sharpen`` on RGB without luminance when the three
    amount sets are equal, since that also sharpens each channel separately.
    """
    src = np.asarray(data, dtype=np.float32)
    return np.stack([
        wavelet_sharpen(src[..., c], True, *amounts[c]) for c in range(3)
    ], axis=-1).astype(np.float32, copy=False)


def merge_wavelet_detail(
    main_data: np.ndarray,
    secondary_data: np.ndarray,
    main_is_grayscale: bool,
    n_secondary_scales: int = 3,
) -> np.ndarray:
    """Replace the finest N wavelet scales from a secondary (NIR) image.

    The main image's residual (low-frequency colour) is preserved; the
    finest ``n_secondary_scales`` detail layers come from the secondary
    image, with the remaining coarser layers kept from the main image.
    ``n_secondary_scales`` may be 0 (main image unchanged) through
    ``MERGE_SCALES`` (4). Default is 3. The secondary is reduced to
    luminance so it can drive all colour channels of the main image.
    """
    n = min(max(int(n_secondary_scales), 0), MERGE_SCALES)
    if n <= 0:
        return np.asarray(main_data, dtype=np.float32)

    # Reduce secondary to a single luminance channel (NIR is typically grey)
    if secondary_data.ndim == 3 and secondary_data.shape[2] >= 3:
        sec_lin: np.ndarray = (
            0.2126 * secondary_data[..., 0]
            + 0.7152 * secondary_data[..., 1]
            + 0.0722 * secondary_data[..., 2]
        ).astype(np.float32)
    elif secondary_data.ndim == 3:
        sec_lin = secondary_data[..., 0].astype(np.float32)
    else:
        sec_lin = np.asarray(secondary_data, dtype=np.float32)

    # Resize secondary if dimensions differ from main
    main_h, main_w = main_data.shape[:2]
    if sec_lin.shape != (main_h, main_w):
        from planetary_tools.core.scale import scale_image  # avoid circular
        sec_lin = scale_image(sec_lin, main_w, main_h)

    # Decompose secondary once; reuse its scales for every main channel
    sec_perc = linear_to_srgb(sec_lin, clamp=False).astype(np.float64)
    sec_scales, _ = _wavelet_decompose(sec_perc, n)

    def merge_channel(main_ch: np.ndarray) -> np.ndarray:
        work = _to_perceptual(main_ch)
        main_scales, main_residual = _wavelet_decompose(work, MERGE_SCALES, skip_extract=n)
        merged = [
            sec_scales[i] if i < n else main_scales[i]
            for i in range(MERGE_SCALES)
        ]
        return _from_perceptual(_merge_wavelet(merged, main_residual))

    return _process_channels(main_data, main_is_grayscale, merge_channel)


def wavelet_denoise(
    data: np.ndarray,
    is_grayscale: bool,
    fine: float = 3.0,
    medium: float = 1.0,
    coarse: float = 0.0,
) -> np.ndarray:
    """Wavelet denoise in the same R'G'B' float space as GIMP decompose."""
    radii = (fine, medium, coarse)

    def denoise_channel(ch: np.ndarray) -> np.ndarray:
        work = _to_perceptual(ch)
        scales, residual = _wavelet_decompose(work)
        denoised = []
        for i, scale in enumerate(scales):
            r = radii[i]
            if r > 0.0:
                denoised.append(gaussian_filter(scale, r).astype(np.float32))
            else:
                denoised.append(scale)
        return _from_perceptual(_merge_wavelet(denoised, residual))

    return _process_channels(data, is_grayscale, denoise_channel)
