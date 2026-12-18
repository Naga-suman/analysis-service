"""Murphy, ch. 15: Computers and Trading Systems (pp. 377-391), Wilder's two systems.

* ``adx_dmi``: directional movement (p. 384). +DI and -DI: a buy when +DI
  crosses above -DI, a sell when it crosses below. ADX, the smoothed spread of
  the two, rates how much the market is trending (0-100): rising ADX favours
  trend-following tools, falling ADX a trading range and oscillators. A turn
  down from above 40 warns the trend is weakening; a rise from below 20 often
  starts a new trend (p. 386).
* ``parabolic_sar``: the stop-and-reverse system (p. 381). Always in the
  market; the stop starts slowly and accelerates by ``step`` each new extreme
  up to ``max_af``. Optionally filtered by directional movement (p. 386):
  only take reversals in the direction the DI lines point.

Both are trend-following: they work in trends and whipsaw in ranges, which
Wilder put at 70% of the time (p. 384). The trades are listed so that can be
seen; they ignore costs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.calculators.averages import crossings, wilder
from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register


def dmi(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14):
    """+DI, -DI and ADX (Wilder)."""
    n = len(close)
    up = np.r_[np.nan, high[1:] - high[:-1]]
    down = np.r_[np.nan, low[:-1] - low[1:]]
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    prev = np.r_[np.nan, close[:-1]]
    tr = np.nanmax(np.vstack([high - low, np.abs(high - prev), np.abs(low - prev)]), axis=0)
    tr_s, p_s, m_s = (np.r_[np.nan, wilder(x[1:], period)] for x in (tr, plus_dm, minus_dm))
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = np.where(tr_s > 0, 100 * p_s / tr_s, np.nan)
        mdi = np.where(tr_s > 0, 100 * m_s / tr_s, np.nan)
        dx = np.where(pdi + mdi > 0, 100 * np.abs(pdi - mdi) / (pdi + mdi), 0.0)
    dx[~np.isfinite(pdi)] = np.nan
    adx = np.full(n, np.nan)
    ok = np.flatnonzero(np.isfinite(dx))
    if len(ok):
        adx[ok[0] :] = wilder(dx[ok[0] :], period)
    return pdi, mdi, adx


def parabolic(high: np.ndarray, low: np.ndarray, start: float = 0.02, step: float = 0.02,
              max_af: float = 0.2) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The stop in force on each bar and the position (+1/-1) after the bar."""
    n = len(high)
    sar = np.full(n, np.nan)
    pos = np.zeros(n, dtype=int)
    if n < 2:
        return sar, pos
    long = high[1] + low[1] >= high[0] + low[0]
    ep = max(high[0], high[1]) if long else min(low[0], low[1])
    stop = min(low[0], low[1]) if long else max(high[0], high[1])
    af = start
    pos[:2] = 1 if long else -1
    for i in range(2, n):
        stop = stop + af * (ep - stop)
        if long:
            stop = min(stop, low[i - 1], low[i - 2])
            sar[i] = stop
            if low[i] < stop:
                long, stop, ep, af = False, ep, low[i], start
            elif high[i] > ep:
                ep, af = high[i], min(af + step, max_af)
        else:
            stop = max(stop, high[i - 1], high[i - 2])
            sar[i] = stop
            if high[i] > stop:
                long, stop, ep, af = True, ep, high[i], start
            elif low[i] < ep:
                ep, af = low[i], min(af + step, max_af)
        pos[i] = 1 if long else -1
    return sar, pos


class ADXParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    period: int = Field(default=14, ge=2, le=200)
    low_level: float = Field(
        default=20, ge=0, le=100, description="A rise from below this starts a trend."
    )
    high_level: float = Field(
        default=40, ge=0, le=100, description="A turn down from above this warns."
    )
    slope_bars: int = Field(
        default=5, ge=1, le=50, description="Bars to judge ADX rising or falling."
    )
    lookback: int = Field(default=250, ge=10, le=5000)
    max_signals: int = Field(default=15, ge=1, le=500)


@register
class ADXDMI(Calculator[ADXParams]):
    id = "adx_dmi"
    title = "Directional movement: +DI, -DI, ADX (Murphy ch. 15)"
    description = (
        "Wilder's +DI/-DI crossovers and ADX: whether the market is trending (favouring moving "
        "averages) or in a range (favouring oscillators), with ADX turns from above 40 and "
        "rises from below 20."
    )
    kind = "signal"
    Params = ADXParams

    def warmup(self, p: ADXParams) -> int:
        return p.period * 6 + p.lookback

    def min_bars(self, p: ADXParams) -> int:
        return p.period * 2 + 2

    def compute(self, frame: pd.DataFrame, p: ADXParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        n = len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        pdi, mdi, adx = dmi(high, low, close, p.period)
        start = n - p.lookback
        events = [
            {"bar": i, "ts": _stamp(f, i), "type": "di_cross", "direction": d, "adx": _num(adx[i])}
            for i, d in crossings(pdi, mdi) if i >= start
        ]  # fmt: skip
        k = p.slope_bars
        slope = np.full(n, np.nan)
        slope[k:] = adx[k:] - adx[:-k]
        peak_level = pd.Series(adx).rolling(k + 1).max().to_numpy()
        trough_level = pd.Series(adx).rolling(k + 1).min().to_numpy()
        for i in range(max(start, k + 1), n):
            if not (np.isfinite(slope[i]) and np.isfinite(slope[i - 1])):
                continue
            if slope[i - 1] >= 0 > slope[i] and peak_level[i] >= p.high_level:
                events.append({"bar": i, "ts": _stamp(f, i), "type": "adx_turned_down_from_high",
                               "direction": 0, "adx": _num(adx[i])})  # fmt: skip
            if slope[i - 1] <= 0 < slope[i] and trough_level[i] <= p.low_level:
                events.append({"bar": i, "ts": _stamp(f, i), "type": "adx_turned_up_from_low",
                               "direction": 0, "adx": _num(adx[i])})  # fmt: skip
        events.sort(key=lambda e: e["bar"])
        for e in events:
            e["bars_ago"] = n - 1 - e.pop("bar")
        rising = bool(slope[-1] > 0) if np.isfinite(slope[-1]) else None
        # Rising, or pinned flat at a high level, above the low line: a trend.
        trending = bool(np.isfinite(slope[-1]) and slope[-1] >= 0 and adx[-1] >= p.low_level)
        return {
            "plus_di": _num(pdi[-1]),
            "minus_di": _num(mdi[-1]),
            "adx": _num(adx[-1]),
            "adx_rising": rising,
            "direction": int(np.sign(pdi[-1] - mdi[-1])) if np.isfinite(pdi[-1]) else 0,
            "regime": "trending" if trending else "trading_range",
            "favours": "trend_following" if trending else "oscillators",
            "signals": events[-p.max_signals :],
        }


class SARParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float = Field(default=0.02, gt=0, le=0.5)
    step: float = Field(default=0.02, gt=0, le=0.5)
    max_af: float = Field(default=0.2, gt=0, le=1)
    dmi_filter: bool = Field(
        default=False, description="Take only reversals the DI lines agree with (p. 386)."
    )
    dmi_period: int = Field(default=14, ge=2, le=200)
    lookback: int = Field(default=500, ge=10, le=10_000)
    max_signals: int = Field(default=15, ge=1, le=500)

    @model_validator(mode="after")
    def _check(self):
        if self.start > self.max_af:
            raise ValueError("start must not exceed max_af")
        return self


@register
class ParabolicSAR(Calculator[SARParams]):
    id = "parabolic_sar"
    title = "Parabolic stop and reverse (Murphy ch. 15)"
    description = (
        "Wilder's parabolic: the trailing stop, the position, reversals and the trades the "
        "system would have made; optionally only reversals the DI lines agree with."
    )
    kind = "signal"
    Params = SARParams

    def warmup(self, p: SARParams) -> int:
        return p.lookback + p.dmi_period * 6

    def min_bars(self, p: SARParams) -> int:
        return 5

    def compute(self, frame: pd.DataFrame, p: SARParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        n = len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        sar, pos = parabolic(high, low, p.start, p.step, p.max_af)
        pdi, mdi, _ = dmi(high, low, close, p.dmi_period)
        di = np.where(np.isfinite(pdi) & np.isfinite(mdi), np.sign(pdi - mdi), 0).astype(int)
        start = n - p.lookback
        signals, trades = [], []
        held, entry_i, entry_px = 0, 0, 0.0
        opens = f["open"].to_numpy(dtype=float)
        for i in range(max(start, 1), n):
            if pos[i] == pos[i - 1]:
                continue
            d = int(pos[i])
            agree = di[i - 1] == d  # the DI known before this bar: the fill is intrabar
            # Filled at the stop, or at the open if the bar gapped through it.
            px = float(max(sar[i], opens[i]) if d > 0 else min(sar[i], opens[i]))
            signals.append({"ts": _stamp(f, i), "direction": d, "fill": px,
                            "di_agrees": bool(agree), "bars_ago": n - 1 - i})  # fmt: skip
            take = agree or not p.dmi_filter
            if held and (take or held != d):
                trades.append({"direction": held, "entry_ts": _stamp(f, entry_i),
                               "exit_ts": _stamp(f, i),
                               "return_pct": float((px / entry_px - 1) * 100 * held)})  # fmt: skip
                held = 0
            if take:
                held, entry_i, entry_px = d, i, px
        rets = [t["return_pct"] for t in trades]
        stop = next_stop(high, low, p)
        return {
            "position": int(pos[-1]),
            "stop": _num(stop),
            "stop_distance_pct": _num((stop / close[-1] - 1) * 100),
            "system_position": held,
            "trades": len(trades),
            "win_share": _num(np.mean([r > 0 for r in rets])) if rets else None,
            "total_return_pct": float(np.sum(rets)) if rets else 0.0,
            "signals": signals[-p.max_signals :],
            "recent_trades": trades[-p.max_signals :],
        }


def next_stop(high, low, p: SARParams) -> float:
    """The stop for the next bar, as the system would place it after the last bar."""
    s2, _ = parabolic(np.r_[high, high[-1]], np.r_[low, low[-1]], p.start, p.step, p.max_af)
    return float(s2[-1])
