"""Linear RGB and OKLab colour conversions."""

from __future__ import annotations

import numpy as np

# sRGB transfer functions
_SRGB_BREAK = 0.0031308


# Keep floating transfer intermediates bounded, including for large RGB frames.
_TRANSFER_BLOCK_SIZE = 65536


def _transfer_block(v: np.ndarray, *, encode: bool, clamp: bool) -> np.ndarray:
    if clamp:
        v = np.clip(v, 0.0, 1.0)
    else:
        sign = np.sign(v)
        v = np.abs(v)
    thresh = _SRGB_BREAK if encode else 0.04045
    bright = ~(v <= thresh)
    n_bright = int(np.count_nonzero(bright))
    if encode:
        if n_bright == 0:
            converted = v * 12.92
        elif n_bright * 3 < v.size * 2:
            converted = v * 12.92
            vb = v[bright]
            converted[bright] = 1.055 * np.power(vb, 1.0 / 2.4) - 0.055
        else:
            converted = np.where(
                v <= _SRGB_BREAK,
                v * 12.92,
                1.055 * np.power(v, 1.0 / 2.4) - 0.055,
            )
    else:
        if n_bright == 0:
            converted = v / 12.92
        elif n_bright * 3 < v.size * 2:
            converted = v / 12.92
            vb = v[bright]
            converted[bright] = np.power((vb + 0.055) / 1.055, 2.4)
        else:
            converted = np.where(
                v <= 0.04045,
                v / 12.92,
                np.power((v + 0.055) / 1.055, 2.4),
            )
    return converted if clamp else sign * converted


def _transfer(value: np.ndarray, *, encode: bool, clamp: bool) -> np.ndarray:
    source = np.asarray(value)
    if source.size <= _TRANSFER_BLOCK_SIZE:
        return _transfer_block(
            np.asarray(source, dtype=np.float64), encode=encode, clamp=clamp,
        ).astype(np.float32)
    result = np.empty(source.shape, dtype=np.float32)
    # Casting and traversal are buffered, so strided inputs need no full-frame
    # float64 copy. Every arithmetic operation still runs in float64 before
    # the original final float32 rounding.
    with np.nditer(
        [source, result], flags=['external_loop', 'buffered', 'refs_ok'],
        op_flags=[['readonly'], ['writeonly']],
        op_dtypes=[np.float64, np.float32], casting='unsafe',
        buffersize=_TRANSFER_BLOCK_SIZE,
    ) as blocks:
        for values, output in blocks:
            output[...] = _transfer_block(values, encode=encode, clamp=clamp)
    return result


def srgb_to_linear(value: np.ndarray, *, clamp: bool = False) -> np.ndarray:
    """Convert sRGB-encoded values to linear light.

    By default values outside [0, 1] are allowed (odd/even extension of the
    transfer) so intermediate filter results can report highlight overshoot.
    Pass ``clamp=True`` to force the classic display range first.
    """
    return _transfer(value, encode=False, clamp=clamp)


def linear_to_srgb(value: np.ndarray, *, clamp: bool = True) -> np.ndarray:
    """Convert linear light to sRGB-encoded values.

    Default ``clamp=True`` matches display/export (values forced into [0, 1]).
    Pass ``clamp=False`` to preserve overshoot/undershoot for processing.
    """
    return _transfer(value, encode=True, clamp=clamp)


# OKLab matrices (Björn Ottosson, https://bottosson.github.io/posts/oklab/)
_RGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)

_LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)

_OKLAB_TO_LMS = np.array(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ],
    dtype=np.float64,
)

_LMS_TO_RGB = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ],
    dtype=np.float64,
)


_SRGB_U8_TABLES: tuple[np.ndarray, np.ndarray] | None = None


def _srgb_u8_tables() -> tuple[np.ndarray, np.ndarray]:
    global _SRGB_U8_TABLES
    if _SRGB_U8_TABLES is None:
        idx = np.arange(0x3F81, dtype=np.uint32)
        u_lo = (idx << 16).view(np.float32)
        u_hi = ((idx << 16) | np.uint32(0xFFFF)).view(np.float32)
        b_lo = (linear_to_srgb(u_lo, clamp=True) * 255.0 + 0.5).astype(np.uint8)
        b_hi = (linear_to_srgb(u_hi, clamp=True) * 255.0 + 0.5).astype(np.uint8)
        lut = np.zeros(65536, dtype=np.uint8)
        lut[:0x3F81] = b_lo
        lut[0x3F80:0x8000] = 255
        straddle = np.zeros(65536, dtype=bool)
        straddle[:0x3F81] = b_lo != b_hi
        straddle[0x7F80:0x8000] = True
        straddle[0xFF80:0x10000] = True
        _SRGB_U8_TABLES = (lut, straddle)
    return _SRGB_U8_TABLES


def linear_to_srgb_uint8(value: np.ndarray) -> np.ndarray:
    source = np.asarray(value)
    if source.dtype != np.float32 or source.size < 4096:
        return (linear_to_srgb(source, clamp=True) * 255.0 + 0.5).astype(np.uint8)
    lut, straddle = _srgb_u8_tables()
    out = np.empty(source.shape, dtype=np.uint8)
    if source.flags.c_contiguous:
        flat_in = source.reshape(-1)
        flat_out = out.reshape(-1)
        for i in range(0, flat_in.size, _TRANSFER_BLOCK_SIZE):
            blk = flat_in[i : i + _TRANSFER_BLOCK_SIZE]
            u16 = blk.view(np.uint32) >> 16
            ob = lut[u16]
            fix = np.flatnonzero(straddle[u16])
            if fix.size:
                ob[fix] = (linear_to_srgb(blk[fix], clamp=True) * 255.0 + 0.5).astype(np.uint8)
            flat_out[i : i + _TRANSFER_BLOCK_SIZE] = ob
        return out
    with np.nditer(
        [source, out], flags=['external_loop', 'buffered', 'refs_ok'],
        op_flags=[['readonly'], ['writeonly']],
        op_dtypes=[np.float32, np.uint8], casting='unsafe',
        buffersize=_TRANSFER_BLOCK_SIZE,
    ) as blocks:
        for blk, dst in blocks:
            u16 = blk.view(np.uint32) >> 16
            ob = lut[u16]
            fix = np.flatnonzero(straddle[u16])
            if fix.size:
                ob[fix] = (linear_to_srgb(blk[fix], clamp=True) * 255.0 + 0.5).astype(np.uint8)
            dst[...] = ob
    return out


_OKLAB_BLOCK_PIXELS = 65536


def _rgb_to_oklab_block(blk64: np.ndarray) -> np.ndarray:
    lms = blk64 @ _RGB_TO_LMS.T
    np.maximum(lms, 0.0, out=lms)
    np.cbrt(lms, out=lms)
    return lms @ _LMS_TO_OKLAB.T


def _oklab_to_rgb_block(blk64: np.ndarray, *, clamp: bool) -> np.ndarray:
    lms = blk64 @ _OKLAB_TO_LMS.T
    np.maximum(lms, 0.0, out=lms)
    np.power(lms, 3.0, out=lms)
    rgb = lms @ _LMS_TO_RGB.T
    if clamp:
        np.clip(rgb, 0.0, 1.0, out=rgb)
    return rgb


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Linear RGB (H, W, 3) -> OKLab (H, W, 3)."""
    arr = np.asarray(rgb)
    n = arr.size // 3
    if n <= _OKLAB_BLOCK_PIXELS:
        return _rgb_to_oklab_block(np.asarray(arr, dtype=np.float64).reshape(-1, 3)).reshape(arr.shape).astype(np.float32)
    out = np.empty(arr.shape, dtype=np.float32)
    flat_in = arr.reshape(-1, 3)
    flat_out = out.reshape(-1, 3)
    for i in range(0, n, _OKLAB_BLOCK_PIXELS):
        blk = np.asarray(flat_in[i : i + _OKLAB_BLOCK_PIXELS], dtype=np.float64)
        flat_out[i : i + _OKLAB_BLOCK_PIXELS] = _rgb_to_oklab_block(blk)
    return out


def oklab_to_rgb(lab: np.ndarray, *, clamp: bool = True) -> np.ndarray:
    """OKLab (H, W, 3) -> linear RGB (H, W, 3); optionally clamped to [0, 1]."""
    arr = np.asarray(lab)
    n = arr.size // 3
    if n <= _OKLAB_BLOCK_PIXELS:
        return _oklab_to_rgb_block(np.asarray(arr, dtype=np.float64).reshape(-1, 3), clamp=clamp).reshape(arr.shape).astype(np.float32)
    out = np.empty(arr.shape, dtype=np.float32)
    flat_in = arr.reshape(-1, 3)
    flat_out = out.reshape(-1, 3)
    for i in range(0, n, _OKLAB_BLOCK_PIXELS):
        blk = np.asarray(flat_in[i : i + _OKLAB_BLOCK_PIXELS], dtype=np.float64)
        flat_out[i : i + _OKLAB_BLOCK_PIXELS] = _oklab_to_rgb_block(blk, clamp=clamp)
    return out


_LMS_TO_OKLAB_L = np.ascontiguousarray(_LMS_TO_OKLAB[:1].T)


def rgb_to_oklab_L(rgb: np.ndarray) -> np.ndarray:
    """Return OKLab L channel only."""
    arr = np.asarray(rgb)
    h, w = arr.shape[:2]
    n = h * w
    out = np.empty(n, dtype=np.float32)
    flat = arr[..., :3].reshape(-1, 3)
    m1 = _RGB_TO_LMS.T
    for i in range(0, n, _OKLAB_BLOCK_PIXELS):
        blk = np.asarray(flat[i : i + _OKLAB_BLOCK_PIXELS], dtype=np.float64)
        lms = blk @ m1
        np.maximum(lms, 0.0, out=lms)
        np.cbrt(lms, out=lms)
        out[i : i + _OKLAB_BLOCK_PIXELS] = (lms @ _LMS_TO_OKLAB_L)[:, 0]
    return out.reshape(h, w)


def max_oklab_L(rgb: np.ndarray) -> float:
    arr = np.asarray(rgb)
    n = arr.shape[0] * arr.shape[1]
    if n == 0:
        return 0.0
    flat = arr[..., :3].reshape(-1, 3)
    m1 = _RGB_TO_LMS.T
    best = -np.inf
    for i in range(0, n, _OKLAB_BLOCK_PIXELS):
        blk = np.asarray(flat[i : i + _OKLAB_BLOCK_PIXELS], dtype=np.float64)
        lms = blk @ m1
        np.maximum(lms, 0.0, out=lms)
        np.cbrt(lms, out=lms)
        v = float(np.max((lms @ _LMS_TO_OKLAB_L)[:, 0].astype(np.float32)))
        if v > best:
            best = v
    return best


def scale_rgb_by_oklab_L(
    rgb: np.ndarray,
    L: np.ndarray,
    L_new: np.ndarray,
    *,
    peak: float,
    clamp: bool = True,
) -> np.ndarray:
    """Scale linear RGB so OKLab L moves toward ``L_new`` without clipping.

    Same method as Stretch Contrast OKLab: per-pixel scale ``L_new / L``,
    limited so no channel exceeds 1, then a global factor so the peak
    channel value equals ``peak``. Rewriting L in OKLab and converting
    back is not equivalent — L is cube-root-like, so that path cubes
    linear RGB and blows the result.

    With ``clamp=False``, omit the highlight limit and retain peaks above 1.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    peak = float(peak)
    if peak <= 0.0:
        return np.zeros_like(rgb)
    h, w = rgb.shape[:2]
    n = h * w
    flat_rgb = rgb.reshape(n, -1)
    flat_L = np.asarray(L).reshape(n)
    flat_Ln = np.asarray(L_new).reshape(n)
    f_all = np.empty(n, dtype=np.float64)
    out_max = -np.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(0, n, _OKLAB_BLOCK_PIXELS):
            j = min(i + _OKLAB_BLOCK_PIXELS, n)
            v = np.max(flat_rgb[i:j], axis=-1)
            l_blk = np.asarray(flat_L[i:j], dtype=np.float64)
            ln_blk = np.asarray(flat_Ln[i:j], dtype=np.float64)
            f_des = np.where(l_blk > 1e-7, ln_blk / l_blk, 0.0)
            if clamp:
                f_max = np.where(v > 1e-7, 1.0 / v, f_des)
                f_blk = np.minimum(f_des, f_max)
            else:
                f_blk = f_des
            f_all[i:j] = f_blk
            bm = float(np.max(v * f_blk))
            if bm > out_max or np.isnan(bm):
                out_max = bm
    if out_max < 1e-7:
        return np.array(rgb, copy=True)
    scale = peak / out_max
    result = np.empty_like(rgb)
    flat_res = result.reshape(n, -1)
    for i in range(0, n, _OKLAB_BLOCK_PIXELS):
        j = min(i + _OKLAB_BLOCK_PIXELS, n)
        f_blk = (f_all[i:j] * scale).astype(np.float32)[:, None]
        np.multiply(flat_rgb[i:j], f_blk, out=flat_res[i:j])
        if clamp:
            np.clip(flat_res[i:j], 0.0, 1.0, out=flat_res[i:j])
    return result


def linear_luminance(rgb: np.ndarray) -> np.ndarray:
    """BT.709 luminance from linear RGB."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    out = np.multiply(r, 0.212671)
    tmp = np.multiply(g, 0.715160)
    out += tmp
    np.multiply(b, 0.072169, out=tmp)
    out += tmp
    return out.astype(np.float32, copy=False)


def clamp01(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)
