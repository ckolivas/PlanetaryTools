"""Estimate and subtract diffuse sky glow while protecting the bright subject.

Work in native linear light, estimating each colour channel separately. Bright
regions are excluded from the background estimate; a median smooths the sampled
background. A feathered protection mask leaves the disk/rings unchanged during
glow removal. Optional blackpoint compensation then applies a perceptual curve
to the whole image; without it, the dark-sky pedestal is retained.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage

from planetary_tools.core.colour import linear_luminance
from planetary_tools.filters.curves import apply_curves

DEFAULT_DEGLOW_PARAMS = {
    'amount': 100.0,
    'radius': 7.0,
    'threshold': 7.0,
    'margin': 7.0,
    'feather': 15.0,
    'blackpoint_compensation': True,
    'blackpoint_min': 5.0,
    'blackpoint_max': 10.0,
}

# Shared by the interactive panel and batch parameter editor.
DEGLOW_CONTROLS = (
    ('amount', 'Amount', 0.0, 100.0, 1, ' %',
     'Fraction of the estimated glow to remove. Zero disables glow removal; blackpoint compensation is independent.'),
    ('radius', 'Glow scale', 2.0, 300.0, 1, ' px',
     'Scale of the diffuse glow to estimate from the image background.'),
    ('threshold', 'Protect above', 0.1, 80.0, 1, ' %',
     'Protect pixels above this percentage of the subject peak above sky. Lower protects more of the disk and rings.'),
    ('margin', 'Protection margin', 0.0, 200.0, 1, ' px',
     'Extra unchanged pixels around the protected subject.'),
    ('feather', 'Feather', 1.0, 200.0, 1, ' px',
     'Transition from the protected subject to full glow removal.'),
    ('blackpoint_min', 'Blackpoint min', 0.0, 99.9, 1, ' %',
     'Corner point: input Min, output 0. Uses the same perceptual 0–100% scale as Curves.'),
    ('blackpoint_max', 'Blackpoint max', 0.1, 100.0, 1, ' %',
     'Smooth point: input Max, output Max. Must be greater than Min; uses the perceptual 0–100% Curves scale.'),
)


def _resize(plane: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if plane.shape == shape:
        return np.asarray(plane, dtype=np.float32)
    return np.asarray(Image.fromarray(np.asarray(plane, dtype=np.float32)).resize(
        (shape[1], shape[0]), Image.Resampling.BILINEAR), dtype=np.float32)


def deglow(
    data: np.ndarray, is_grayscale: bool = False, *,
    amount: float = 100.0, radius: float = 7.0, threshold: float = 7.0,
    margin: float = 7.0, feather: float = 15.0,
    blackpoint_compensation: bool = True,
    blackpoint_min: float = 5.0, blackpoint_max: float = 10.0,
) -> np.ndarray:
    """Remove glow, then optionally apply a Value curve in perceptual light.

    Blackpoint coordinates use the Curves panel's 0–100% scale. Compensation
    is independent of Amount and also runs when no removable glow is found.
    """
    if not (np.isfinite(blackpoint_min) and np.isfinite(blackpoint_max)
            and 0 <= blackpoint_min < blackpoint_max <= 100):
        raise ValueError('Blackpoint compensation requires 0 <= min < max <= 100.')
    result = _remove_glow(data, is_grayscale, amount=amount, radius=radius,
                          threshold=threshold, margin=margin, feather=feather)
    if not blackpoint_compensation:
        return result
    points = [[blackpoint_min / 100, 0.0, 'corner'],
              [blackpoint_max / 100, blackpoint_max / 100, 'smooth']]
    if blackpoint_max < 100:
        points.append([1.0, 1.0, 'smooth'])
    return apply_curves(result, {
        'trc': 'perceptual',
        'channels': {'Value': {'mode': 'smooth', 'points': points}},
    })


def _max_median3(lum: np.ndarray) -> float:
    if lum.size <= 65536:
        return float(ndimage.median_filter(lum, size=3, mode='nearest').max())
    thresh = float(np.percentile(lum, 99.9))
    cand = lum >= thresh
    if cand.any():
        dilated = ndimage.binary_dilation(cand, structure=np.ones((3, 3), dtype=bool))
        ys, xs = np.nonzero(dilated)
        if ys.size * 4 < lum.size:
            padded = np.pad(lum, 1, mode='edge')
            nb = np.empty((9, ys.size), dtype=lum.dtype)
            k = 0
            for dy in range(3):
                for dx in range(3):
                    nb[k] = padded[ys + dy, xs + dx]
                    k += 1
            best = float(np.partition(nb, 4, axis=0)[4].max())
            # Exactness invariant: outside dilated(lum>=thresh), no pixel has any 3x3
            # neighbor >= thresh, so its 3x3 median is strictly < thresh <= best.
            if best >= thresh:
                return best
    return float(ndimage.median_filter(lum, size=3, mode='nearest').max())


def _remove_glow(
    data: np.ndarray, is_grayscale: bool = False, *,
    amount: float, radius: float, threshold: float, margin: float, feather: float,
) -> np.ndarray:
    """Return a float32 image, preserving shape, alpha and protected pixels."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (1, 3, 4)):
        raise ValueError('Deglow requires a grayscale, RGB or RGBA image.')
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError('Deglow requires nonempty, finite image data.')
    values = (amount, radius, threshold, margin, feather)
    if not all(np.isfinite(v) for v in values):
        raise ValueError('Deglow parameters must be finite.')
    if not (0 <= amount <= 100 and radius >= 2 and 0 < threshold <= 100
            and margin >= 0 and feather > 0):
        raise ValueError('Invalid deglow amount, scale or protection settings.')
    if amount == 0:
        return arr.copy()
    planes = arr[..., None] if arr.ndim == 2 else arr
    colour = planes[..., :3] if planes.shape[2] >= 3 else planes
    lum = (colour[..., 0] if is_grayscale or colour.shape[2] == 1
           else linear_luminance(colour))
    sky = float(np.percentile(lum, 10))
    peak = _max_median3(lum)
    if peak <= sky:
        return arr.copy()
    bright = lum >= sky + (peak - sky)*threshold/100
    labels, _ = ndimage.label(bright)
    sizes = np.bincount(labels.ravel())
    extended = sizes >= 9
    extended[0] = False
    # An isolated star must not create a protected island of uncorrected sky.
    # Connected thin ring structures are retained by area, not by thickness.
    protected = ndimage.binary_fill_holes(extended[labels])
    if not protected.any():
        return arr.copy()
    distance = ndimage.distance_transform_edt(~protected)
    blend = np.clip((distance - margin) / feather, 0, 1).astype(np.float32)
    blend = blend*blend*(3 - 2*blend)
    if not np.any(blend):
        return arr.copy()

    # Bound preview cost and median footprint independently of image size.
    h, w = lum.shape
    factor = max(1.0, radius/5.0, max(h, w)/768.0)
    shape = (max(1, round(h/factor)), max(1, round(w/factor)))
    excluded = _resize((distance <= margin).astype(np.float32), shape) > 0.01
    excluded = ndimage.binary_dilation(excluded, iterations=1)
    if excluded.all():
        return arr.copy()
    nearest = ndimage.distance_transform_edt(excluded, return_distances=False,
                                            return_indices=True)
    kernel = max(3, 2*int(round(radius/factor)) + 1)
    sigma = max(0.5, radius/(3*factor))
    out = planes.copy()
    amount_scale = amount / 100.0
    zero_blend = blend == 0

    def _correct_channel(source: np.ndarray) -> np.ndarray:
        small = _resize(source, shape).copy()
        small[excluded] = small[tuple(nearest[:, excluded])]
        background = ndimage.median_filter(small, size=kernel, mode='nearest')
        background = ndimage.gaussian_filter(background, sigma=sigma, mode='nearest')
        pedestal = float(np.percentile(background[~excluded], 10))
        glow = np.maximum(_resize(background, (h, w)) - pedestal, 0)
        corrected = np.maximum(source - glow * blend * amount_scale, np.minimum(source, 0))
        return np.where(zero_blend, source, corrected)

    unique_channels: list[tuple[int, np.ndarray]] = []
    copy_from: dict[int, int] = {}
    previous_source = None
    for channel in range(colour.shape[2]):
        source = colour[..., channel]
        if previous_source is not None and np.array_equal(
            source.view(np.uint32), previous_source.view(np.uint32),
        ):
            copy_from[channel] = channel - 1
            continue
        previous_source = source
        unique_channels.append((channel, source))

    if len(unique_channels) > 1 and h * w >= 250_000:
        with ThreadPoolExecutor(max_workers=len(unique_channels)) as pool:
            futures = [(ch, pool.submit(_correct_channel, src)) for ch, src in unique_channels]
            for ch, fut in futures:
                out[..., ch] = fut.result()
    else:
        for ch, src in unique_channels:
            out[..., ch] = _correct_channel(src)
    for ch, src_ch in copy_from.items():
        out[..., ch] = out[..., src_ch]
    return out[..., 0] if arr.ndim == 2 else out
