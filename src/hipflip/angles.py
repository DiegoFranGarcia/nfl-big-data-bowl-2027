"""Wrap-safe angle helpers for tracking orientation (o) and direction (dir).

All angles are in degrees. NGS convention (verify in the audit): 0 deg points
along +y, angles grow clockwise, and values live in [0, 360).
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

ArrayLike = npt.ArrayLike


def wrap360(a: ArrayLike) -> np.ndarray:
    """Map any angle into [0, 360).  -10 -> 350, 370 -> 10."""
    return np.mod(np.asarray(a, dtype=float), 360.0)


def wrap180(a: ArrayLike) -> np.ndarray:
    """Map any angle into (-180, 180].  270 -> -90, -180 -> 180."""
    out = 180.0 - np.mod(180.0 - np.asarray(a, dtype=float), 360.0)
    return out


def angle_diff(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Signed shortest turn from a to b, in (-180, 180].

    angle_diff(350, 10) == +20  (clockwise through 0)
    angle_diff(10, 350) == -20
    """
    return wrap180(np.asarray(b, dtype=float) - np.asarray(a, dtype=float))


def unwrap_deg(a: ArrayLike) -> np.ndarray:
    """Remove 360-deg jumps so a series is continuous (350, 10 -> 350, 370).

    Use this before smoothing or summing turns; NaNs are kept in place.
    """
    a = np.asarray(a, dtype=float)
    out = np.full_like(a, np.nan)
    ok = ~np.isnan(a)
    if ok.any():
        out[ok] = np.rad2deg(np.unwrap(np.deg2rad(a[ok])))
    return out


def circular_mean(a: ArrayLike) -> float:
    """Mean direction in [0, 360), ignoring NaNs.  mean(350, 10) == 0."""
    r = np.deg2rad(np.asarray(a, dtype=float))
    r = r[~np.isnan(r)]
    if r.size == 0:
        return float("nan")
    return float(wrap360(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))))


def smooth_angle(a: ArrayLike, window: int = 3) -> np.ndarray:
    """Centered rolling mean that is safe across the 0/360 seam."""
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    u = unwrap_deg(a)
    k = window // 2
    out = np.full_like(u, np.nan)
    for i in range(len(u)):
        seg = u[max(0, i - k): i + k + 1]
        if not np.isnan(seg).all():
            out[i] = np.nanmean(seg)
    return wrap360(out)


def flip_180(a: ArrayLike) -> np.ndarray:
    """Rotate an angle by 180 deg (used when standardizing play direction).

    Applying it twice returns the original angle.
    """
    return wrap360(np.asarray(a, dtype=float) + 180.0)


def turn_rate(a: ArrayLike, dt: float = 0.1) -> np.ndarray:
    """Signed angular velocity in deg/s between consecutive frames.

    First element is NaN.  dt is the frame interval in seconds (0.1 at 10 Hz).
    """
    a = np.asarray(a, dtype=float)
    out = np.full_like(a, np.nan)
    out[1:] = angle_diff(a[:-1], a[1:]) / dt
    return out
