"""Boundary search over whole steps, for the Auto searches."""

from __future__ import annotations

from typing import Callable

import numpy as np

_EPS = 1e-6


def largest_within(
    f: Callable[[int], float],
    lo: int,
    hi: int,
    *,
    lo_value: float | None = None,
    hi_value: float | None = None,
    slope: float | None = None,
    guess: float | None = None,
    secant: bool = False,
) -> int:
    """Largest whole step ``x`` in ``[lo, hi]`` with ``f(x) <= 0``.

    ``f`` rises with ``x``; ``lo`` is taken as feasible. ``hi_value`` given
    means ``hi`` is known to be infeasible; without it ``hi`` is only the
    upper limit, and is returned if it proves feasible. Each trial is placed
    by interpolating between the bracket ends, or, with one end known, by
    following ``slope`` from it, so a near-linear ``f`` takes two or three
    trials. Illinois weighting, halving an end's value each further time it
    is kept, stops a curved or flat ``f`` from holding one end. ``secant``
    instead follows the line through the last two trials while it stays
    inside the bracket, which suits an ``f`` that levels off, such as noise.
    """
    top = hi if hi_value is not None else hi + 1
    last = None if lo_value is None else (lo, lo_value)
    kept = 0  # +n: lo kept n times running, -n: the top end kept
    while top - lo > 1:
        if guess is not None:
            x = guess
            guess = None
        elif (secant and slope is not None and last is not None
              and lo < last[0] - last[1] / slope < top):
            x = last[0] - last[1] / slope
        elif lo_value is not None and hi_value is not None:
            w_lo = lo_value * 0.5 ** max(0, kept - 1)
            w_hi = hi_value * 0.5 ** max(0, -kept - 1)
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
