"""Murphy, appendix A: Advanced Technical Indicators (pp. 463-473, by T. Aspray).

* ``demand_index``: Sibbett's buying against selling pressure from price and
  volume, with the formula of p. 473. Above zero buying dominates. Zero-line
  crosses and divergences from price are the signals (pp. 463-466).
* ``herrick_payoff``: money flowing in or out of a futures market from price,
  volume and open interest; above zero is positive (p. 466). The book gives no
  formula: this is the usual one (Herrick's, as charting packages carry it).
* ``starc_bands``: a 6-bar average ± 2 x 15-bar ATR (Stoller, p. 469). Not a
  breakout tool: near the upper band is a high-risk time to buy and a
  low-risk time to sell, and the reverse at the lower band.
* ``keltner_channels``: a 20-bar EMA ± 2 x 10-bar ATR (Raschke's version,
  p. 470). A close above the plus band is positive and stays so until a close
  below the minus band: a channel breakout system (compare ch. 9's weekly
  rule). In a rising market the EMA should then act as support.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.averages import crossings, moving_average
from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register
from app.calculators.swings import atr, find_swings


def _zero_line_and_divergence(f, line, swing_bars, lookback, max_signals):
    """Zero-line crosses and divergences between price swings and the line."""
    n = len(f)
    start = n - lookback
    events = [
        {"ts": _stamp(f, i), "type": "zero_cross", "direction": d, "bars_ago": n - 1 - i}
        for i, d in crossings(line, np.zeros(n)) if i >= start
    ]  # fmt: skip
    h, lo, c = (f[x].to_numpy(dtype=float) for x in ("high", "low", "close"))
    sw = find_swings(h, lo, c, swing_bars)
    for side, kind, d in (
        (sw.peaks(), "bearish_divergence", -1),
        (sw.troughs(), "bullish_divergence", 1),
    ):
        for a, b in zip(side, side[1:], strict=False):
            if b.confirmed < start or not (np.isfinite(line[a.i]) and np.isfinite(line[b.i])):
                continue
            price_new = b.price > a.price if d < 0 else b.price < a.price
            line_fails = line[b.i] < line[a.i] if d < 0 else line[b.i] > line[a.i]
            if price_new and line_fails:
                # Known only once the second pivot is confirmed: dated then.
                events.append({"ts": _stamp(f, b.confirmed), "type": kind, "direction": d,
                               "pivots": [_stamp(f, a.i), _stamp(f, b.i)],
                               "bars_ago": n - 1 - b.confirmed})  # fmt: skip
    events.sort(key=lambda e: -e["bars_ago"])
    return events[-max_signals:]


class DemandParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    range_bars: int = Field(
        default=10, ge=2, le=200, description="Bars in VA, the average 2-bar range."
    )
    smooth: int = Field(
        default=10, ge=1, le=200, description="Bars of pressure summed before the ratio."
    )
    swing_bars: int = Field(default=10, ge=2, le=200)
    lookback: int = Field(default=250, ge=10, le=5000)
    max_signals: int = Field(default=15, ge=1, le=500)


def demand_index(f: pd.DataFrame, p: DemandParams) -> np.ndarray:
    h, lo, c, v = (f[x].to_numpy(dtype=float) for x in ("high", "low", "close", "volume"))
    prev = np.r_[np.nan, c[:-1]]
    two_hi = np.fmax(h, np.r_[np.nan, h[:-1]])
    two_lo = np.fmin(lo, np.r_[np.nan, lo[:-1]])
    va = moving_average(two_hi - two_lo, p.range_bars, "simple")
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = (c - prev) / prev
        k = 3 * c / va
        pk = np.abs(pct * k)
        weak = np.where(pk > 0, v / pk, np.nan)
    up, down = pct > 0, pct < 0
    bp = np.where(up, v, np.where(down, weak, v))
    sp = np.where(up, weak, np.where(down, v, v))
    bp_s = pd.Series(bp).rolling(p.smooth).sum().to_numpy()
    sp_s = pd.Series(sp).rolling(p.smooth).sum().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bp_s > sp_s, 1 - sp_s / bp_s, bp_s / sp_s - 1)  # -1..1, 0 balanced


@register
class DemandIndex(Calculator[DemandParams]):
    id = "demand_index"
    title = "Demand index (Murphy appendix A)"
    description = (
        "Sibbett's demand index: buying against selling pressure from price change and volume, "
        "scaled -1 to 1 (above zero, buying dominates); zero-line crosses and divergences."
    )
    kind = "indicator"
    Params = DemandParams

    def warmup(self, p: DemandParams) -> int:
        return p.lookback + p.range_bars + p.smooth + 4 * p.swing_bars

    def min_bars(self, p: DemandParams) -> int:
        return p.range_bars + p.smooth + 2

    def compute(self, frame: pd.DataFrame, p: DemandParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        if not np.nansum(f["volume"].to_numpy(dtype=float)):
            raise ValueError("no volume")
        di = demand_index(f, p)
        return {
            "value": _num(di[-1]),
            "previous": _num(di[-2]),
            "signals": _zero_line_and_divergence(f, di, p.swing_bars, p.lookback, p.max_signals),
        }


class HerrickParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    multiplier: float = Field(default=0.1, gt=0, le=1, description="Smoothing factor of the index.")
    point_value: float = Field(
        default=1.0, gt=0, description="Money per point (lot size), for scale."
    )
    swing_bars: int = Field(default=10, ge=2, le=200)
    lookback: int = Field(default=250, ge=10, le=5000)
    max_signals: int = Field(default=15, ge=1, le=500)


@register
class HerrickPayoff(Calculator[HerrickParams]):
    id = "herrick_payoff"
    title = "Herrick payoff index (Murphy appendix A)"
    description = (
        "Money flow into or out of a futures market from the mean price, volume and open "
        "interest; above zero positive. Zero-line crosses and divergences. Needs open interest."
    )
    kind = "indicator"
    Params = HerrickParams

    def warmup(self, p: HerrickParams) -> int:
        return p.lookback + int(5 / p.multiplier) + 4 * p.swing_bars

    def min_bars(self, p: HerrickParams) -> int:
        return 3

    def compute(self, frame: pd.DataFrame, p: HerrickParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        oi = f["oi"].to_numpy(dtype=float)
        if not np.isfinite(oi).any() or np.nanmax(oi) <= 0:
            raise ValueError("needs open interest (futures)")
        h, lo, v = (f[x].to_numpy(dtype=float) for x in ("high", "low", "volume"))
        m = (h + lo) / 2
        oi = pd.Series(oi).ffill().to_numpy()
        dm = np.r_[np.nan, np.diff(m)]
        di = np.abs(np.r_[np.nan, np.diff(oi)])
        g = np.fmax(oi, np.r_[np.nan, oi[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            k = p.point_value * v * dm * (1 + np.sign(dm) * 2 * di / g)
        hpi = np.full(len(f), np.nan)
        acc = 0.0
        for i in range(1, len(f)):
            if np.isfinite(k[i]):
                acc += (k[i] - acc) * p.multiplier
            hpi[i] = acc
        return {
            "value": _num(hpi[-1]),
            "previous": _num(hpi[-2]),
            "signals": _zero_line_and_divergence(f, hpi, p.swing_bars, p.lookback, p.max_signals),
        }


class BandParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    average: int = Field(default=6, ge=2, le=500)
    atr_length: int = Field(default=15, ge=2, le=500)
    width: float = Field(
        default=2.0, gt=0, le=10, description="ATRs from the average to each band."
    )
    near: float = Field(
        default=0.15, ge=0, le=0.5, description="Share of the band span counted as near a band."
    )


@register
class StarcBands(Calculator[BandParams]):
    id = "starc_bands"
    title = "STARC bands (Murphy appendix A)"
    description = (
        "A 6-bar average ± 2 x 15-bar ATR (Stoller). Near the upper band: a high-risk time to buy "
        "and a low-risk time to sell; near the lower band, the reverse. Outside a band is extreme."
    )
    kind = "indicator"
    Params = BandParams

    def warmup(self, p: BandParams) -> int:
        return max(p.average, p.atr_length) * 6

    def min_bars(self, p: BandParams) -> int:
        return max(p.average, p.atr_length) + 1

    def compute(self, frame: pd.DataFrame, p: BandParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        h, lo, c = (f[x].to_numpy(dtype=float) for x in ("high", "low", "close"))
        mid = moving_average(c, p.average, "simple")
        a = atr(h, lo, c, p.atr_length)
        upper, lower = mid + p.width * a, mid - p.width * a
        pos = (c[-1] - lower[-1]) / (upper[-1] - lower[-1])
        zone = (
            "above_upper" if pos > 1 else "near_upper" if pos >= 1 - p.near
            else "below_lower" if pos < 0 else "near_lower" if pos <= p.near else "middle"
        )  # fmt: skip
        return {
            "upper": float(upper[-1]), "middle": float(mid[-1]), "lower": float(lower[-1]),
            "position": float(pos), "zone": zone,
            "buy_risk": "high" if pos >= 1 - p.near else "low" if pos <= p.near else "moderate",
            "sell_risk": "low" if pos >= 1 - p.near else "high" if pos <= p.near else "moderate",
        }  # fmt: skip


class KeltnerParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    average: int = Field(default=20, ge=2, le=500, description="EMA length.")
    atr_length: int = Field(default=10, ge=2, le=500)
    width: float = Field(default=2.0, gt=0, le=10)
    lookback: int = Field(default=500, ge=10, le=10_000)
    max_signals: int = Field(default=15, ge=1, le=500)


@register
class KeltnerChannels(Calculator[KeltnerParams]):
    id = "keltner_channels"
    title = "Keltner channels (Murphy appendix A)"
    description = (
        "A 20-bar EMA ± 2 x 10-bar ATR (Raschke). A close above the plus band turns positive "
        "and stays so until a close below the minus band; signals, state and trades."
    )
    kind = "signal"
    Params = KeltnerParams

    def warmup(self, p: KeltnerParams) -> int:
        return p.lookback + 5 * max(p.average, p.atr_length)

    def min_bars(self, p: KeltnerParams) -> int:
        return max(p.average, p.atr_length) + 2

    def compute(self, frame: pd.DataFrame, p: KeltnerParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        n = len(f)
        h, lo, c = (f[x].to_numpy(dtype=float) for x in ("high", "low", "close"))
        mid = moving_average(c, p.average, "exponential")
        a = atr(h, lo, c, p.atr_length)
        upper, lower = mid + p.width * a, mid - p.width * a
        state, entry, entry_i = 0, 0.0, 0
        signals, trades = [], []
        start = max(n - p.lookback, p.average)
        for i in range(start, n):
            new = 1 if c[i] > upper[i] else -1 if c[i] < lower[i] else state
            if new == state:
                continue
            if state:
                trades.append({"direction": state, "entry_ts": _stamp(f, entry_i),
                               "exit_ts": _stamp(f, i),
                               "return_pct": float((c[i] / entry - 1) * 100 * state)})  # fmt: skip
            signals.append({"ts": _stamp(f, i), "direction": new, "close": float(c[i]),
                            "bars_ago": n - 1 - i})  # fmt: skip
            state, entry, entry_i = new, float(c[i]), i
        rets = [t["return_pct"] for t in trades]
        return {
            "upper": float(upper[-1]), "middle": float(mid[-1]), "lower": float(lower[-1]),
            "state": state,
            "middle_support_test": bool(state > 0 and lo[-1] <= mid[-1] <= c[-1]),
            "trades": len(trades),
            "win_share": _num(np.mean([r > 0 for r in rets])) if rets else None,
            "total_return_pct": float(np.sum(rets)) if rets else 0.0,
            "signals": signals[-p.max_signals :],
            "recent_trades": trades[-p.max_signals :],
        }  # fmt: skip
