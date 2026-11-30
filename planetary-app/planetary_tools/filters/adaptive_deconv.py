"""Adaptive Moffat deconvolution using NumPy and SciPy."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import convolve, uniform_filter

from planetary_tools.core.colour import linear_luminance

MAX_AMOUNT = 100.0

# Moffat PSF (gamma=1, beta=2, 5x5)
_GAMMA = 1.0
_BETA = 2.0
_PSF_SIZE = 5


def _generate_moffat_kernel(gamma: float = 1.0, beta: float = 2.0, size: int = 5) -> np.ndarray:
    half = size // 2
    psf = np.zeros((size, size), dtype=np.float64)
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            r = math.sqrt(dx * dx + dy * dy)
            psf[dy + half, dx + half] = (1.0 + (r / gamma) ** 2) ** (-beta)
    psf /= psf.sum()
    return psf.astype(np.float32)


_PSF = _generate_moffat_kernel(_GAMMA, _BETA, _PSF_SIZE)
_PSF_MIRROR = _PSF[::-1, ::-1]


def _std_windowed(lum: np.ndarray, win_size: tuple[int, int] = (7, 7)) -> np.ndarray:
    """Local standard deviation via box-filtered mean and mean-of-squares."""
    size = win_size[0]
    lum64 = np.asarray(lum, dtype=np.float64)
    mean = uniform_filter(lum64, size=size, mode="reflect")
    mean_sq = uniform_filter(lum64 * lum64, size=size, mode="reflect")
    np.multiply(mean, mean, out=mean)
    np.subtract(mean_sq, mean, out=mean_sq)
    np.maximum(mean_sq, 0.0, out=mean_sq)
    np.sqrt(mean_sq, out=mean_sq)
    return mean_sq.astype(np.float32)


def _convolve2d(flat: np.ndarray, kernel: np.ndarray, width: int, height: int) -> np.ndarray:
    img = flat.reshape(height, width)
    out = convolve(img, kernel, mode="reflect")
    return out.ravel().astype(np.float32, copy=False)


def _luma_sharpen_rgb(
    rgb: np.ndarray,
    damped: np.ndarray,
    *, y: np.ndarray | None = None,
) -> np.ndarray:
    """Apply grayscale-style luma gain as an additive Rec.709 delta.

    ``damped`` is the same per-pixel factor used on grayscale, where the
    linear result is ``Y * damped**3``. Adding ``Y_new − Y`` leaves
    ``R−Y, G−Y, B−Y`` unchanged. RGB is not clamped so highlight overshoot
    remains for the optional clamp post-process and brightness readout.
    """
    if y is None:
        y = linear_luminance(rgb)
    gain = np.asarray(damped, dtype=np.float32).reshape(y.shape)
    y_new = y * gain * gain * gain
    return (rgb + (y_new - y)[..., None]).astype(np.float32, copy=False)


def adaptive_deconvolution(
    data: np.ndarray,
    is_grayscale: bool,
    amount=10.0,
    adaptive: bool = True,
    luminance: bool = True,
) -> np.ndarray:
    """Adaptive Moffat deconvolution without hard-capping highlights at 100%.

    Results retain highlight overshoot for the preview and brightness readout.
    The optional dialog clamp handles limiting to 100%.

    On RGB, ``luminance=True`` sharpens BT.709 luma and adds the delta back
    to linear RGB. ``luminance=False`` deconvolves each channel independently,
    and then ``amount`` may be a sequence of one amount per RGB channel.
    """
    return _PreparedDeconvolution(data, is_grayscale, adaptive, luminance).apply(amount)


class _PreparedDeconvolution:
    """Amount-independent fields retained only for one filter/search session."""

    def __init__(
        self, data: np.ndarray, is_grayscale: bool,
        adaptive: bool = True, luminance: bool = True,
    ) -> None:
        self.src = np.asarray(data, dtype=np.float32)
        self.is_gray = is_grayscale
        self.per_channel = not luminance and not is_grayscale
        self.height, self.width = self.src.shape[:2]
        if is_grayscale:
            ch = self.src if self.src.ndim == 2 else self.src[..., 0]
            self.lum = ch.flatten()
        else:
            self.lum = linear_luminance(self.src).ravel()

        self.sqrt_contrast = None
        if adaptive:
            contrast = _std_windowed(self.lum.reshape(self.height, self.width)).ravel()
            c_min = float(contrast.min())
            c_max = float(contrast.max())
            contrast -= c_min
            contrast /= (c_max - c_min + 1e-10)
            np.sqrt(contrast, out=contrast)
            self.sqrt_contrast = contrast

        if self.per_channel:
            self.channels = [np.ascontiguousarray(self.src[..., c]).ravel() for c in range(3)]
        else:
            self.channels = [self.lum]
        self.corrections = []
        prev_ch = None
        for channel in self.channels:
            if prev_ch is not None and np.array_equal(channel.view(np.uint32), prev_ch.view(np.uint32)):
                self.corrections.append(self.corrections[-1])
                continue
            prev_ch = channel
            conv = _convolve2d(channel, _PSF, self.width, self.height)
            conv += 1e-12
            np.divide(channel, conv, out=conv)
            correction = _convolve2d(conv, _PSF_MIRROR, self.width, self.height)
            correction -= 1.0
            self.corrections.append(correction)

    def _damped(self, correction: np.ndarray, amount: float) -> np.ndarray:
        strength = amount / math.pi
        weighted_strength = (
            strength * self.sqrt_contrast if self.sqrt_contrast is not None else strength
        )
        return 1.0 + weighted_strength * correction

    def apply_channel(self, index: int, amount: float) -> np.ndarray:
        """One channel of a per-channel (or greyscale) result, as a plane."""
        correction = self.corrections[index]
        channel = self.channels[index]
        n = channel.size
        if n <= 65536:
            damped = self._damped(correction, amount)
            return (channel * damped * damped * damped).reshape(self.height, self.width)
        strength = amount / math.pi
        sc = self.sqrt_contrast
        out = np.empty(n, dtype=np.float32)
        for i in range(0, n, 65536):
            j = min(i + 65536, n)
            ws = strength * sc[i:j] if sc is not None else strength
            d = 1.0 + ws * correction[i:j]
            out[i:j] = channel[i:j] * d * d * d
        return out.reshape(self.height, self.width)

    def apply(self, amount) -> np.ndarray:
        """Deconvolve with one amount, or with one amount per RGB channel.

        A sequence of three amounts needs per-channel RGB (no luminance). The
        contrast weighting still follows the image luminance for every channel.
        """
        if not np.isscalar(amount):
            if not self.per_channel:
                raise ValueError("Per-channel amounts need RGB without luminance.")
            return np.stack([self.apply_channel(c, float(a)) for c, a in enumerate(amount)],
                            axis=-1)
        if not self.is_gray and not self.per_channel:
            n = self.lum.size
            if n <= 65536:
                damped = self._damped(self.corrections[0], amount)
                return _luma_sharpen_rgb(
                    self.src, damped, y=self.lum.reshape(self.height, self.width),
                )
            strength = amount / math.pi
            sc = self.sqrt_contrast
            corr = self.corrections[0]
            y_flat = self.lum
            flat_src = self.src.reshape(n, -1)
            out = np.empty_like(self.src)
            flat_out = out.reshape(n, -1)
            for i in range(0, n, 65536):
                j = min(i + 65536, n)
                ws = strength * sc[i:j] if sc is not None else strength
                d = (1.0 + ws * corr[i:j]).astype(np.float32, copy=False)
                yb = y_flat[i:j]
                delta = (yb * d * d * d - yb)[:, None]
                np.add(flat_src[i:j], delta, out=flat_out[i:j])
            return out
        sharpened = [self.apply_channel(c, amount) for c in range(len(self.channels))]
        if self.is_gray:
            return sharpened[0]
        return np.stack(sharpened, axis=-1)
