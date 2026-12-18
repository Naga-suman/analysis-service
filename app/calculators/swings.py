"""Swing peaks and troughs from highs and lows, shared by the chart-reading calculators.

Murphy defines a trend by the direction of its peaks and troughs (ch. 4, p. 49)
and draws lines through the whole bar, highs and lows, not only closes (p. 69).

A swing turns once price has come back from its extreme by the distance a
random walk of the same volatility covers in about ``swing_bars`` bars. That
makes one setting work for quiet and volatile stocks and on every interval,
the same rule ``dow_theory`` applies to closes.

Every pivot records the bar on which it was confirmed. Nothing here uses a bar
later than the one being processed, so the pivots of a shorter history are
exactly the pivots of a longer one that were confirmed by then.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Returns needed before volatility, and so the first swing, means anything.
SETTLE = 20
UP, DOWN = 1, -1


@dataclass(frozen=True)
class Pivot:
    i: int  # bar of the peak or trough
    price: float  # its high (peak) or low (trough)
    side: int  # UP for a peak, DOWN for a trough
    confirmed: int  # bar on which the turn away from it was confirmed


@dataclass(frozen=True)
class Swings:
    pivots: list[Pivot]
    leg: int  # direction of the swing in progress; 0 before the first turn
    extreme: Pivot | None  # furthest point of the swing in progress, not yet a pivot
    threshold: np.ndarray  # log distance that turns a swing, per bar

    def peaks(self) -> list[Pivot]:
        return [p for p in self.pivots if p.side == UP]

    def troughs(self) -> list[Pivot]:
        return [p for p in self.pivots if p.side == DOWN]


def swing_threshold(close: np.ndarray, swing_bars: int, span: int = 60) -> np.ndarray:
    """Per bar, the log move a random walk makes in ``swing_bars`` bars at recent volatility."""
    returns = np.diff(np.log(close))
    variance = pd.Series(returns**2).ewm(span=span).mean().to_numpy()
    return np.concatenate(([np.inf], np.sqrt(variance * swing_bars)))


def find_swings(high: np.ndarray, low: np.ndarray, close: np.ndarray, swing_bars: int) -> Swings:
    """Alternating confirmed peaks and troughs.

    The first turn is not reported as a pivot: with no swing before it, there is
    no telling whether it was a real peak or trough or just where the data began.
    """
    threshold = swing_threshold(close, swing_bars)
    if len(close) <= SETTLE:
        return Swings([], 0, None, threshold)
    log_high, log_low = np.log(high), np.log(low)
    hi = Pivot(SETTLE, float(high[SETTLE]), UP, SETTLE)
    lo = Pivot(SETTLE, float(low[SETTLE]), DOWN, SETTLE)
    hi_log, lo_log = log_high[SETTLE], log_low[SETTLE]
    leg = 0
    pivots: list[Pivot] = []
    for i in range(SETTLE, len(close)):
        turn = threshold[i]
        if leg >= 0 and log_high[i] > hi_log:
            hi, hi_log = Pivot(i, float(high[i]), UP, i), log_high[i]
        if leg <= 0 and log_low[i] < lo_log:
            lo, lo_log = Pivot(i, float(low[i]), DOWN, i), log_low[i]
        falls = hi_log - log_low[i] >= turn
        rises = log_high[i] - lo_log >= turn
        if leg == 0 and falls and rises:  # one huge bar: follow the older extreme
            rises = lo.i < hi.i
            falls = not rises
        if leg >= 0 and falls:
            if leg:
                pivots.append(Pivot(hi.i, hi.price, UP, i))
            leg, lo, lo_log = DOWN, Pivot(i, float(low[i]), DOWN, i), log_low[i]
        elif leg <= 0 and rises:
            if leg:
                pivots.append(Pivot(lo.i, lo.price, DOWN, i))
            leg, hi, hi_log = UP, Pivot(i, float(high[i]), UP, i), log_high[i]
    extreme = hi if leg == UP else lo if leg == DOWN else None
    return Swings(pivots, leg, extreme, threshold)


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder's average true range."""
    prev = np.concatenate(([close[0]], close[:-1]))
    true_range = np.maximum.reduce([high - low, np.abs(high - prev), np.abs(low - prev)])
    return pd.Series(true_range).ewm(alpha=1 / period, adjust=False).mean().to_numpy()
