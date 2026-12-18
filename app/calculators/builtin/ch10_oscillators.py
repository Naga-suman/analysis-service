"""Murphy, ch. 10: Oscillators and Contrary Opinion (pp. 225-263): ``oscillator``.

One calculator for the chapter's oscillators, read the way the chapter reads
all of them (p. 227):

1. extremes: overbought near the upper bound, oversold near the lower; the
   signal is the move back out of the zone (p. 245);
2. divergence between price and the oscillator while it is in an extreme
   (pp. 244-247), confirmed when the oscillator breaks its own intervening
   low (or high);
3. crossings of the zero (or mid) line, taken in the direction of the trend.

Plus each oscillator's own signals: RSI failure swings (p. 243), %K crossing
%D with %D in a zone (p. 247), MACD crossing its signal line and histogram
turns (pp. 253-255).

Oscillators come second to the trend (p. 251): every signal says whether it
agrees with the major trend (an average of ``trend_length`` bars) and,
optionally, with the weekly oscillator (p. 256). Early in a new trend
oscillators go to extremes and stay there (p. 252): an overbought reading in a
fresh breakout is no reason to sell.

Unbounded oscillators (momentum, rate of change, average difference, MACD)
have no fixed zones; the chapter draws them by eye on past swings (p. 232).
Here they are the ``bound_percentile`` percentiles of the oscillator's own
recent history, known at each bar.

Contrary opinion (pp. 257-263) needs sentiment polls, not prices; not built.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.calculators.averages import crossings, moving_average, wilder
from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register
from app.calculators.swings import UP, find_swings
from app.data.resample import resample

Kind = Literal["momentum", "roc", "ma_difference", "cci", "rsi", "stochastic", "williams_r", "macd"]

# Default lengths, fixed zones (None: from history) and the mid line.
SPEC: dict[str, dict[str, Any]] = {
    "momentum": {"length": 10, "zones": None, "mid": 0.0},
    "roc": {"length": 10, "zones": None, "mid": 100.0},
    "ma_difference": {"length": 10, "zones": None, "mid": 0.0},
    "cci": {"length": 20, "zones": (-100.0, 100.0), "mid": 0.0},
    "rsi": {"length": 14, "zones": (30.0, 70.0), "mid": 50.0},
    "stochastic": {"length": 14, "zones": (20.0, 80.0), "mid": 50.0},
    "williams_r": {"length": 20, "zones": (-80.0, -20.0), "mid": -50.0},
    "macd": {"length": 12, "zones": None, "mid": 0.0},
}


class OscillatorParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Kind = "rsi"
    length: int | None = Field(
        default=None, ge=2, le=500,
        description="Momentum/ROC 10, CCI 20, RSI 14, stochastic 14, %R 20, MACD 12, MA diff 10.",
    )  # fmt: skip
    slow_length: int = Field(
        default=26, ge=3, le=1000, description="MACD slow (26); average difference long (50 if 26)."
    )
    signal_length: int = Field(
        default=9, ge=1, le=200, description="MACD signal line (9); stochastic %D (3 if 9)."
    )
    slow_stochastic: bool = Field(
        default=True, description="Slow stochastics (%K smoothed once more), as most traders use."
    )
    upper: float | None = Field(
        default=None,
        description="Overbought line; defaults 70 RSI, 80 stochastic, -20 %R, 100 CCI.",
    )
    lower: float | None = Field(
        default=None, description="Oversold line; defaults 30, 20, -80, -100."
    )
    bound_percentile: float = Field(
        default=90, gt=50, lt=100, description="Zones for unbounded oscillators."
    )
    bound_history: int = Field(default=250, ge=30, le=5000)
    swing_bars: int = Field(
        default=10, ge=2, le=200, description="Price swing size for divergences."
    )
    pivot_window: int = Field(
        default=3,
        ge=0,
        le=20,
        description="Oscillator extreme within this many bars of a price pivot.",
    )
    osc_swing_std: float = Field(
        default=0.5, gt=0, le=5, description="Oscillator swing size, in its standard deviations."
    )
    trend_length: int = Field(
        default=50, ge=0, le=1000, description="Average that sets the major trend; 0 to skip."
    )
    weekly_filter: bool = Field(
        default=False, description="Also run on week bars and say if daily signals agree."
    )
    lookback: int = Field(default=250, ge=10, le=5000)
    max_signals: int = Field(default=15, ge=1, le=500)

    @model_validator(mode="after")
    def _check(self):
        if (self.upper is None) != (self.lower is None):
            raise ValueError("give both upper and lower, or neither")
        if self.upper is not None and self.upper <= self.lower:
            raise ValueError("upper must be above lower")
        return self


def _lines(f: pd.DataFrame, p: OscillatorParams) -> tuple[np.ndarray, np.ndarray | None]:
    """The oscillator and its signal line (stochastic %D, MACD signal), if it has one."""
    high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    n = len(close)
    k = p.length or SPEC[p.type]["length"]
    nan = np.full(n, np.nan)
    if p.type in ("momentum", "roc"):
        prev = np.r_[nan[:k], close[:-k]] if n > k else nan
        return (close - prev if p.type == "momentum" else 100 * close / prev), None
    if p.type == "ma_difference":
        slow = 50 if p.slow_length == 26 else p.slow_length
        return (moving_average(close, k) / moving_average(close, slow) - 1) * 100, None
    if p.type == "cci":
        tp = (high + low + close) / 3
        out = nan.copy()
        if n >= k:
            w = sliding_window_view(tp, k)
            mean = w.mean(axis=1)
            dev = np.abs(w - mean[:, None]).mean(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[k - 1 :] = np.where(dev > 0, (tp[k - 1 :] - mean) / (0.015 * dev), 0.0)
        return out, None
    if p.type == "rsi":
        d = np.diff(close)
        up = wilder(np.maximum(d, 0), k)
        dn = wilder(np.maximum(-d, 0), k)
        with np.errstate(divide="ignore", invalid="ignore"):
            rsi = np.where(dn > 0, 100 - 100 / (1 + up / dn), np.where(up > 0, 100.0, 50.0))
        return np.r_[np.nan, rsi], None
    hh = pd.Series(high).rolling(k).max().to_numpy()
    ll = pd.Series(low).rolling(k).min().to_numpy()
    rng = hh - ll
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = np.where(rng > 0, (close - ll) / rng, 0.5) * 100
    pos[~np.isfinite(rng)] = np.nan
    if p.type == "williams_r":
        return pos - 100, None  # -100 at the low of the range, 0 at the high
    if p.type == "stochastic":
        d_len = 3 if p.signal_length == 9 else p.signal_length
        k_line = _ma_nan(pos, d_len) if p.slow_stochastic else pos
        return k_line, _ma_nan(k_line, d_len)
    fast, slow = (
        moving_average(close, k, "exponential"),
        moving_average(close, p.slow_length, "exponential"),
    )
    macd = fast - slow
    return macd, _ma_nan(macd, p.signal_length, "exponential")


def _ma_nan(x: np.ndarray, length: int, kind: str = "simple") -> np.ndarray:
    """An average of a line that starts with NaNs."""
    out = np.full(len(x), np.nan)
    ok = np.flatnonzero(np.isfinite(x))
    if len(ok):
        out[ok[0] :] = moving_average(x[ok[0] :], length, kind)  # type: ignore[arg-type]
    return out


def _zones(osc: np.ndarray, p: OscillatorParams) -> tuple[np.ndarray, np.ndarray]:
    n = len(osc)
    if p.upper is not None:
        return np.full(n, p.upper), np.full(n, p.lower)
    fixed = SPEC[p.type]["zones"]
    if fixed is not None:
        return np.full(n, fixed[1]), np.full(n, fixed[0])
    s = pd.Series(osc)
    roll = s.rolling(p.bound_history, min_periods=min(50, p.bound_history))
    return (roll.quantile(p.bound_percentile / 100).to_numpy(),
            roll.quantile(1 - p.bound_percentile / 100).to_numpy())  # fmt: skip


def _osc_swings(osc: np.ndarray, size: float) -> list[tuple[int, float, int]]:
    """The oscillator's own turns: (bar, value, +1 peak / -1 trough) once it reverses ``size``."""
    out: list[tuple[int, float, int]] = []
    leg, ext_i, ext = 0, -1, np.nan
    lo = hi = np.nan
    for i, v in enumerate(osc):
        if not np.isfinite(v):
            continue
        if leg == 0:
            if not np.isfinite(lo) or v < lo:
                lo = v
            if not np.isfinite(hi) or v > hi:
                hi = v
            if v - lo >= size:
                leg, ext_i, ext = 1, i, v
            elif hi - v >= size:
                leg, ext_i, ext = -1, i, v
        elif leg == 1:
            if v > ext:
                ext_i, ext = i, v
            elif v <= ext - size:
                out.append((ext_i, ext, 1))
                leg, ext_i, ext = -1, i, v
        else:
            if v < ext:
                ext_i, ext = i, v
            elif v >= ext + size:
                out.append((ext_i, ext, -1))
                leg, ext_i, ext = 1, i, v
    return out


@register
class Oscillator(Calculator[OscillatorParams]):
    id = "oscillator"
    title = "Oscillators: momentum, ROC, CCI, RSI, stochastics, %R, MACD (Murphy ch. 10)"
    description = (
        "Any of the chapter's oscillators read the chapter's way: overbought and oversold, "
        "exits from the zones, mid-line and signal-line crossings, divergences at extremes, "
        "failure swings, MACD histogram turns, each checked against the major trend and "
        "optionally the weekly oscillator."
    )
    kind = "signal"
    Params = OscillatorParams

    def _need(self, p: OscillatorParams) -> int:
        k = p.length or SPEC[p.type]["length"]
        return max(k, p.slow_length if p.type in ("macd", "ma_difference") else 0, 50) * 3

    def warmup(self, p: OscillatorParams) -> int:
        days = 5 * self._need(p) if p.weekly_filter else 0
        return max(self._need(p) + p.bound_history, p.trend_length, days) + p.lookback

    def min_bars(self, p: OscillatorParams) -> int:
        return (p.length or SPEC[p.type]["length"]) + 3

    def compute(self, frame: pd.DataFrame, p: OscillatorParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        n = len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        osc, sig = _lines(f, p)
        upper, lower = _zones(osc, p)
        mid = SPEC[p.type]["mid"]
        start = n - p.lookback

        trend = np.zeros(n, dtype=int)
        if p.trend_length:
            ma = moving_average(close, p.trend_length)
            rising = np.r_[0, np.sign(np.diff(ma))]
            trend = np.where(
                (close > ma) & (rising > 0), 1, np.where((close < ma) & (rising < 0), -1, 0)
            )
        weekly = self._weekly(f, p) if p.weekly_filter else None

        events: list[dict[str, Any]] = []

        def add(i: int, kind: str, d: int, **extra: Any) -> None:
            if i < start:
                return
            agrees = None if not p.trend_length else bool(trend[i] == d)
            e = {"bar": i, "ts": _stamp(f, i), "type": kind, "direction": d,
                 "value": _num(osc[i]), "close": float(close[i]),
                 "with_trend": agrees, **extra}  # fmt: skip
            if weekly is not None:
                e["agrees_with_weekly"] = bool(weekly[1][i] == d)
            events.append(e)

        # 1. Extremes: entering is a warning, leaving is the signal (p. 245).
        zone = np.where(osc >= upper, 1, np.where(osc <= lower, -1, 0))
        for i in range(1, n):
            if not (np.isfinite(upper[i]) and np.isfinite(osc[i])):
                continue
            if zone[i] != zone[i - 1]:
                if zone[i - 1] == 1:
                    add(i, "left_overbought", -1)
                elif zone[i - 1] == -1:
                    add(i, "left_oversold", 1)
                if zone[i] == 1:
                    add(i, "entered_overbought", -1)
                elif zone[i] == -1:
                    add(i, "entered_oversold", 1)

        # 3. Mid line.
        for i, d in crossings(osc, np.full(n, mid)):
            add(i, "midline_cross", d)

        # Signal line: %K over %D with %D in a zone; MACD over its signal line.
        if sig is not None:
            for i, d in crossings(osc, sig):
                in_zone = bool(sig[i] <= lower[i]) if d > 0 else bool(sig[i] >= upper[i])
                add(i, "signal_cross", d, in_zone=in_zone)
        if p.type == "macd":
            hist = osc - sig
            for i in range(2, n):
                a, b = hist[i - 1] - hist[i - 2], hist[i] - hist[i - 1]
                if np.isfinite(a) and np.isfinite(b) and a and b and np.sign(a) != np.sign(b):
                    # A turn toward zero warns the trend is losing momentum (p. 255).
                    d = int(np.sign(b))
                    if np.sign(hist[i]) == -d:
                        add(i, "histogram_turn", d, histogram=_num(hist[i]))

        # 2. Divergences at price swings, and failure swings in the oscillator itself.
        divergences = self._divergences(f, osc, upper, lower, p)
        for dv in divergences:
            add(dv.pop("bar"), dv.pop("type"), dv.pop("direction"), **dv)
        recent = osc[-p.bound_history :]
        recent = recent[np.isfinite(recent)]
        std = float(recent.std()) if len(recent) > 1 else 0.0
        if std > 0:
            self._failure_swings(osc, upper, lower, std * p.osc_swing_std, add)

        events.sort(key=lambda e: (e["bar"], e["type"]))
        for e in events:
            e["bars_ago"] = n - 1 - e.pop("bar")
        last = -1
        out: dict[str, Any] = {
            "type": p.type,
            "value": _num(osc[last]),
            "signal_line": _num(sig[last]) if sig is not None else None,
            "upper": _num(upper[last]),
            "lower": _num(lower[last]),
            "mid": mid,
            "zone": "overbought" if zone[last] == 1 else ("oversold" if zone[last] == -1 else None),
            "above_mid": bool(osc[last] > mid) if np.isfinite(osc[last]) else None,
            "slope": int(np.sign(osc[last] - osc[last - 1]))
            if n > 1 and np.isfinite(osc[last - 1])
            else 0,
            "trend": int(trend[last]),
            "signals": events[-p.max_signals :],
        }
        if p.type == "macd":
            out["histogram"] = _num(osc[last] - sig[last])
        if weekly is not None:
            out["weekly"] = weekly[0]
        return out

    def _divergences(self, f, osc, upper, lower, p) -> list[dict[str, Any]]:
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        n = len(close)
        swings = find_swings(high, low, close, p.swing_bars)
        w = p.pivot_window

        def at(q) -> float:
            seg = osc[max(0, q.i - w) : min(n, q.i + w + 1)]
            seg = seg[np.isfinite(seg)]
            if not len(seg):
                return np.nan
            return float(seg.max() if q.side == UP else seg.min())

        out = []
        for side in (swings.peaks(), swings.troughs()):
            for a, b in zip(side, side[1:], strict=False):
                va, vb = at(a), at(b)
                if not (np.isfinite(va) and np.isfinite(vb)):
                    continue
                top = a.side == UP
                if top and not (b.price > a.price and vb < va):
                    continue
                if not top and not (b.price < a.price and vb > va):
                    continue
                zone_a = va >= upper[a.i] if top else va <= lower[a.i]
                between = osc[a.i : b.i + 1]
                level = np.nanmin(between) if top else np.nanmax(between)
                after = osc[b.confirmed :]
                hit = np.flatnonzero(after < level if top else after > level)
                out.append({
                    "bar": b.confirmed,
                    "type": "bearish_divergence" if top else "bullish_divergence",
                    "direction": -1 if top else 1,
                    "price_pivots": [_stamp(f, a.i), _stamp(f, b.i)],
                    "oscillator_pivots": [va, vb], "in_zone": bool(zone_a),
                    "confirm_level": _num(level),
                    "confirmed_ts": _stamp(f, b.confirmed + int(hit[0])) if len(hit) else None,
                })  # fmt: skip
        return out

    @staticmethod
    def _failure_swings(osc, upper, lower, size, add) -> None:
        """Top: a peak above the upper line, a lower peak, then a break of the trough between."""
        turns = _osc_swings(osc, size)
        n = len(osc)
        for (i1, v1, s1), (_, v2, _s2), (i3, v3, s3) in zip(
            turns, turns[1:], turns[2:], strict=False
        ):
            if s1 == 1 and s3 == 1 and v1 >= upper[i1] and v3 < v1:
                level, d = v2, -1
            elif s1 == -1 and s3 == -1 and v1 <= lower[i1] and v3 > v1:
                level, d = v2, 1
            else:
                continue
            for j in range(i3 + 1, n):
                if (osc[j] < level) if d < 0 else (osc[j] > level):
                    add(j, "failure_swing", d, level=_num(level))
                    break
                if (osc[j] > v3) if d < 0 else (osc[j] < v3):
                    break  # a new swing high (low) first: no failure

    def _weekly(self, f: pd.DataFrame, p: OscillatorParams):
        """The weekly oscillator's direction now, and per day as of the previous full week."""
        wk = resample(f, "week")
        if len(wk) < (p.length or SPEC[p.type]["length"]) + 3:
            return {"direction": 0, "value": None, "enough_history": False}, np.zeros(
                len(f), dtype=int
            )
        osc, sig = _lines(wk, p)
        ref = sig if sig is not None else np.r_[np.nan, osc[:-1]]
        with np.errstate(invalid="ignore"):
            dirs = np.nan_to_num(np.sign(osc - ref)).astype(int)
        # A day sees the direction of the last week that ended before its own week began.
        week_of_day = np.searchsorted(wk.index.to_numpy(), f.index.to_numpy(), side="right") - 1
        prev = week_of_day - 1
        per_day = np.where(prev >= 0, dirs[np.clip(prev, 0, None)], 0)
        now = {"direction": int(dirs[-1]), "value": _num(osc[-1]), "enough_history": True,
               "note": "the latest week may still be forming"}  # fmt: skip
        return now, per_day
