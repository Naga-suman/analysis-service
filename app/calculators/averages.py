"""Moving averages and crossings (Murphy ch. 9), shared by calculators.

All functions take and return numpy arrays aligned with the input; values
before an average has enough bars are NaN.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

MAKind = Literal["simple", "weighted", "exponential"]
PriceKind = Literal["close", "midpoint", "typical"]


def price(frame: pd.DataFrame, kind: PriceKind = "close") -> np.ndarray:
    """The price averaged (p. 198): close, midpoint (H+L)/2 or typical (H+L+C)/3."""
    high, low, close = (frame[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    if kind == "midpoint":
        return (high + low) / 2
    if kind == "typical":
        return (high + low + close) / 3
    return close


def moving_average(x: np.ndarray, length: int, kind: MAKind = "simple") -> np.ndarray:
    """Simple, linearly weighted (latest bar weight ``length``) or exponential.

    The exponential average uses alpha 2/(length+1): a 20 bar one gives the
    latest bar about 10% (p. 200). It starts from the simple average of the
    first ``length`` bars, so its early values match the simple one.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    out = np.full(n, np.nan)
    if length < 1 or n < length:
        return out
    if kind == "simple":
        c = np.cumsum(np.r_[0.0, x])
        out[length - 1 :] = (c[length:] - c[:-length]) / length
    elif kind == "weighted":
        w = np.arange(1, length + 1, dtype=float)
        out[length - 1 :] = np.convolve(x, w[::-1], mode="valid") / w.sum()
    elif kind == "exponential":
        a = 2 / (length + 1)
        out[length - 1] = x[:length].mean()
        for i in range(length, n):
            out[i] = out[i - 1] + a * (x[i] - out[i - 1])
    else:
        raise ValueError(f"unknown average {kind}")
    return out


def adaptive_average(x: np.ndarray, er_bars: int = 10, fast: int = 2, slow: int = 30):
    """Kaufman's adaptive moving average (p. 222) and its efficiency ratio.

    Efficiency = net change over ``er_bars`` / sum of absolute bar changes:
    1 for a straight run, near 0 in a chop. The smoothing constant moves
    between the ``fast`` and ``slow`` exponential ones, squared.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    out = np.full(n, np.nan)
    er = np.full(n, np.nan)
    if n <= er_bars:
        return out, er
    change = np.abs(x[er_bars:] - x[:-er_bars])
    step = np.abs(np.diff(x))
    c = np.cumsum(np.r_[0.0, step])
    noise = c[er_bars:] - c[:-er_bars]
    with np.errstate(divide="ignore", invalid="ignore"):
        er[er_bars:] = np.where(noise > 0, change / noise, 0.0)
    fsc, ssc = 2 / (fast + 1), 2 / (slow + 1)
    sc = (er * (fsc - ssc) + ssc) ** 2
    out[er_bars] = x[er_bars]
    for i in range(er_bars + 1, n):
        out[i] = out[i - 1] + sc[i] * (x[i] - out[i - 1])
    return out, er


def crossings(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int]]:
    """Bars where ``a`` crosses ``b``: (index, +1 up or -1 down).

    A touch (equal values) is not a crossing; the side is carried until it
    actually changes. Bars where either is NaN are skipped.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    out = []
    side = 0
    for i, v in enumerate(d):
        if not np.isfinite(v) or v == 0:
            continue
        s = 1 if v > 0 else -1
        if side and s != side:
            out.append((i, s))
        side = s
    return out


def wilder(x: np.ndarray, length: int) -> np.ndarray:
    """Wilder's smoothing (alpha 1/length), seeded with the simple average."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) < length:
        return out
    out[length - 1] = x[:length].mean()
    for i in range(length, len(x)):
        out[i] = out[i - 1] + (x[i] - out[i - 1]) / length
    return out
