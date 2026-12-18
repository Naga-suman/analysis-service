"""Murphy, ch. 9: Moving Averages (pp. 195-223).

* ``ma_crossover``: one, two or three averages (pp. 201-207): price crossing
  one average (stronger once the average itself turns), the double crossover
  (5/20, 10/50) and the triple 4-9-18 method with its alert and confirmation.
* ``ma_envelope``: percentage envelopes, overextension (p. 207).
* ``bollinger_signals``: bands two deviations around 20 bars (p. 209), bands
  as targets (p. 210), band width as volatility (p. 211).
* ``weekly_rule``: Donchian's 4 week rule, a price channel breakout, with a
  shorter liquidation channel (pp. 215-220).
* ``adaptive_ma``: Kaufman's adaptive average and efficiency ratio (p. 222).

Moving averages follow; they never anticipate. They do well in trends and
badly in the sideways periods that fill a third to a half of the time (p. 214):
the whipsaw counts here are there to show which kind of market it is.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.calculators.averages import (
    MAKind,
    PriceKind,
    adaptive_average,
    crossings,
    moving_average,
    price,
)
from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register

DEFAULT_LENGTHS = {"single": [50], "double": [10, 50], "triple": [4, 9, 18]}


def _slope(ma: np.ndarray, i: int) -> int:
    if i < 1 or not (np.isfinite(ma[i]) and np.isfinite(ma[i - 1])):
        return 0
    return int(np.sign(ma[i] - ma[i - 1]))


def _whipsaws(events: list[dict[str, Any]], bars: int) -> int:
    """Signals reversed by the next one within ``bars`` bars."""
    return sum(1 for a, b in zip(events, events[1:], strict=False) if b["bar"] - a["bar"] <= bars)


def _finish(events: list[dict[str, Any]], n: int, lookback: int, keep: int) -> list[dict[str, Any]]:
    recent = [e for e in events if e["bar"] >= n - lookback]
    for e in recent:
        e["bars_ago"] = n - 1 - e.pop("bar")
    return recent[-keep:]


def _public(e: dict[str, Any] | None, n: int) -> dict[str, Any] | None:
    if e is None:
        return None
    out = {k: v for k, v in e.items() if k != "bar"}
    out["bars_ago"] = n - 1 - e["bar"]
    return out


# ----------------------------------------------------------------- crossover


class CrossoverParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["single", "double", "triple"] = "double"
    lengths: list[int] | None = Field(
        default=None,
        description="Shortest first. Defaults: single [50], double [10, 50], triple [4, 9, 18].",
    )
    average: MAKind = "simple"
    price: PriceKind = "close"
    whipsaw_bars: int = Field(
        default=10,
        ge=1,
        le=200,
        description="A signal reversed within this many bars is a whipsaw.",
    )
    lookback: int = Field(default=250, ge=10, le=5000)
    max_signals: int = Field(default=10, ge=1, le=200)

    @model_validator(mode="after")
    def _check(self):
        want = len(DEFAULT_LENGTHS[self.method])
        if self.lengths is None:
            self.lengths = list(DEFAULT_LENGTHS[self.method])
        if len(self.lengths) != want or any(x < 1 or x > 1000 for x in self.lengths):
            raise ValueError(f"{self.method} needs {want} lengths between 1 and 1000")
        if sorted(self.lengths) != self.lengths or len(set(self.lengths)) != want:
            raise ValueError("lengths must be distinct, shortest first")
        return self


@register
class MACrossover(Calculator[CrossoverParams]):
    id = "ma_crossover"
    title = "Moving average crossovers: one, two, three averages (Murphy ch. 9)"
    description = (
        "Price against one average (confirmed when the average turns), the double crossover, "
        "or the triple 4-9-18 method with alerts and confirmations; alignment, slopes, "
        "distance, and how many recent signals were whipsaws."
    )
    kind = "signal"
    Params = CrossoverParams

    def warmup(self, p: CrossoverParams) -> int:
        return max(p.lengths) + p.lookback

    def min_bars(self, p: CrossoverParams) -> int:
        return max(p.lengths) + 2

    def compute(self, frame: pd.DataFrame, p: CrossoverParams) -> dict[str, Any]:
        f = frame.tail(max(p.lengths) * 3 + p.lookback)
        n = len(f)
        x = price(f, p.price)
        close = f["close"].to_numpy(dtype=float)
        mas = [moving_average(x, k, p.average) for k in p.lengths]
        events: list[dict[str, Any]] = []

        def add(i: int, d: int, kind: str, **extra: Any) -> None:
            events.append({"bar": i, "ts": _stamp(f, i), "direction": d, "type": kind,
                           "price": float(close[i]), **extra})  # fmt: skip

        if p.method == "single":
            ma = mas[0]
            for i, d in crossings(close, ma):
                # Stronger once the average itself turns the same way (p. 201, Fig. 9.3).
                turned = next(
                    (j for j in range(i, n) if _slope(ma, j) == d),
                    None,
                )
                left = next((j for j in range(i + 1, n) if np.sign(close[j] - ma[j]) == -d), n)
                confirmed = turned is not None and turned < left
                add(i, d, "price_cross", average_turned=_slope(ma, i) == d,
                    confirmed_ts=_stamp(f, turned) if confirmed else None)  # fmt: skip
        elif p.method == "double":
            for i, d in crossings(mas[0], mas[1]):
                add(i, d, "crossover")
        else:
            short, mid, long_ = mas
            # Alert: the shortest crosses both others (p. 205);
            # confirmed: the middle crosses the longest.
            above = np.where(np.isfinite(long_), (short > mid) & (short > long_), False)
            below = np.where(np.isfinite(long_), (short < mid) & (short < long_), False)
            state = np.where(above, 1, np.where(below, -1, 0))
            prev = 0
            for i in range(n):
                if state[i] and state[i] != prev:
                    add(i, int(state[i]), "alert")
                if state[i]:
                    prev = int(state[i])
            for i, d in crossings(mid, long_):
                add(i, d, "confirmed")
            events.sort(key=lambda e: e["bar"])

        main = [e for e in events if e["type"] != "alert"]
        whips = _whipsaws([e for e in main if e["bar"] >= n - p.lookback], p.whipsaw_bars)
        last = main[-1] if main else None
        averages = [
            {
                "length": k,
                "value": _num(m[-1]),
                "slope": _slope(m, n - 1),
                "price_above": bool(close[-1] > m[-1]) if np.isfinite(m[-1]) else None,
                "distance_pct": _num((close[-1] / m[-1] - 1) * 100),
            }
            for k, m in zip(p.lengths, mas, strict=True)
        ]
        vals = [m[-1] for m in mas]
        if len(vals) > 1 and all(np.isfinite(vals)):
            alignment = 1 if all(a > b for a, b in zip(vals, vals[1:], strict=False)) else (
                -1 if all(a < b for a, b in zip(vals, vals[1:], strict=False)) else 0)  # fmt: skip
        else:
            alignment = None
        if p.method == "single":
            position = int(np.sign(close[-1] - vals[0])) if np.isfinite(vals[0]) else 0
        else:
            position = int(np.sign(vals[-2] - vals[-1])) if all(np.isfinite(vals[-2:])) else 0
        lookback_signals = sum(1 for e in main if e["bar"] >= n - p.lookback)
        return {
            "method": p.method,
            "average": p.average,
            "position": position,  # side of the latest signal still in force
            "alignment": alignment,  # 1 shortest highest ... longest lowest; 0 intermingled
            "averages": averages,
            "last_signal": _public(last, n),
            "signals_in_lookback": lookback_signals,
            "whipsaws_in_lookback": whips,
            "whipsaw_share": _num(whips / max(lookback_signals - 1, 1))
            if lookback_signals > 1
            else None,
            "signals": _finish(events, n, p.lookback, p.max_signals),
        }


# ------------------------------------------------------------------ envelope


class EnvelopeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    length: int = Field(
        default=21, ge=2, le=1000, description="21 days at 3%; 10 weeks at 5%; 40 weeks at 10%."
    )
    percent: float = Field(default=3.0, gt=0, le=50)
    average: MAKind = "simple"
    lookback: int = Field(default=250, ge=10, le=5000)
    max_signals: int = Field(default=10, ge=1, le=200)


@register
class MAEnvelope(Calculator[EnvelopeParams]):
    id = "ma_envelope"
    title = "Moving average envelopes (Murphy ch. 9)"
    description = "Fixed percentage bands around an average: when price has gone too far from it."
    kind = "indicator"
    Params = EnvelopeParams

    def warmup(self, p: EnvelopeParams) -> int:
        return p.length + p.lookback

    def min_bars(self, p: EnvelopeParams) -> int:
        return p.length + 1

    def compute(self, frame: pd.DataFrame, p: EnvelopeParams) -> dict[str, Any]:
        f = frame.tail(p.length * 3 + p.lookback)
        n = len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        ma = moving_average(close, p.length, p.average)
        upper, lower = ma * (1 + p.percent / 100), ma * (1 - p.percent / 100)
        events = []
        prev = 0
        for i in range(n):
            side = 1 if high[i] >= upper[i] else (-1 if low[i] <= lower[i] else 0)
            if side and side != prev:
                kind = "above_upper" if side > 0 else "below_lower"
                events.append({"bar": i, "ts": _stamp(f, i), "type": kind,
                               "direction": side, "close": float(close[i])})  # fmt: skip
            prev = side
        dist = (close[-1] / ma[-1] - 1) * 100
        return {
            "average": _num(ma[-1]),
            "upper": _num(upper[-1]),
            "lower": _num(lower[-1]),
            "distance_pct": _num(dist),
            # -1 at the lower envelope, +1 at the upper
            "position": _num(dist / p.percent),
            "overextended": 1 if high[-1] >= upper[-1] else (-1 if low[-1] <= lower[-1] else 0),
            "signals": _finish(events, n, p.lookback, p.max_signals),
        }


# ----------------------------------------------------------------- bollinger


class BollingerParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    length: int = Field(
        default=20, ge=2, le=1000, description="20 bars on day, week or month charts."
    )
    deviations: float = Field(default=2.0, gt=0, le=5)
    touch_bars: int = Field(
        default=10,
        ge=1,
        le=100,
        description="A band touch counts this long before the middle cross.",
    )
    ride_bars: int = Field(
        default=10,
        ge=2,
        le=100,
        description="Closes between middle and outer band: riding the band.",
    )
    width_history: int = Field(
        default=250, ge=20, le=5000, description="Bars to rank band width against."
    )
    squeeze_percentile: float = Field(default=10, gt=0, lt=50)
    lookback: int = Field(default=250, ge=10, le=5000)
    max_signals: int = Field(default=10, ge=1, le=200)


@register
class BollingerSignals(Calculator[BollingerParams]):
    id = "bollinger_signals"
    title = "Bollinger Bands: targets and band width (Murphy ch. 9)"
    description = (
        "Bands two standard deviations around a 20 bar average: %b, band width and its rank "
        "(squeeze or expansion), band-to-band targets after a bounce and a middle cross, and "
        "riding the band in a strong trend."
    )
    kind = "signal"
    Params = BollingerParams

    def warmup(self, p: BollingerParams) -> int:
        return p.length + max(p.width_history, p.lookback)

    def min_bars(self, p: BollingerParams) -> int:
        return p.length + 2

    def compute(self, frame: pd.DataFrame, p: BollingerParams) -> dict[str, Any]:
        f = frame.tail(p.length + max(p.width_history, p.lookback))
        n = len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        mid = moving_average(close, p.length)
        sd = pd.Series(close).rolling(p.length).std(ddof=0).to_numpy()
        upper, lower = mid + p.deviations * sd, mid - p.deviations * sd
        with np.errstate(divide="ignore", invalid="ignore"):
            width = (upper - lower) / mid
            pct_b = (close - lower) / (upper - lower)
        hist = width[-p.width_history :]
        hist = hist[np.isfinite(hist)]
        rank = (
            float((hist < width[-1]).mean() * 100)
            if len(hist) > 1 and np.isfinite(width[-1])
            else None
        )

        # Targets (p. 210): a bounce off one band and a close across the middle aims at the other.
        events = []
        for i, d in crossings(close, mid):
            k = max(0, i - p.touch_bars)
            touched = bool(np.any(low[k : i + 1] <= lower[k : i + 1])) if d > 0 else bool(
                np.any(high[k : i + 1] >= upper[k : i + 1]))  # fmt: skip
            e = {"bar": i, "ts": _stamp(f, i), "type": "middle_cross", "direction": d,
                 "after_band_touch": touched, "close": float(close[i])}  # fmt: skip
            if touched:
                band = upper if d > 0 else lower
                reach = high >= band if d > 0 else low <= band
                hit = next((j for j in range(i + 1, n) if reach[j]), None)
                back = next((j for j in range(i + 1, n) if np.sign(close[j] - mid[j]) == -d), None)
                if hit is not None and (back is None or hit <= back):
                    e["target_status"], e["target_ts"] = "reached", _stamp(f, hit)
                elif back is not None:
                    e["target_status"], e["target_ts"] = "failed", _stamp(f, back)
                else:
                    e["target_status"], e["target_ts"] = "active", None
                    e["target"] = _num(band[-1])
            events.append(e)
        active = next((e for e in reversed(events) if e.get("target_status") == "active"), None)

        tail = slice(n - p.ride_bars, n)
        riding = 0
        if np.all(np.isfinite(mid[tail])):
            if np.all((close[tail] >= mid[tail])):
                riding = 1
            elif np.all(close[tail] <= mid[tail]):
                riding = -1
        return {
            "middle": _num(mid[-1]),
            "upper": _num(upper[-1]),
            "lower": _num(lower[-1]),
            "percent_b": _num(pct_b[-1]),  # 0 at the lower band, 1 at the upper
            "band_width": _num(width[-1]),
            "band_width_rank": rank,  # percentile of today's width in its history
            "squeeze": rank is not None and rank <= p.squeeze_percentile,
            "expansion": rank is not None and rank >= 100 - p.squeeze_percentile,
            "touching": 1 if high[-1] >= upper[-1] else (-1 if low[-1] <= lower[-1] else 0),
            # Strong trend: price holds between the middle and one band (p. 210);
            # a close back across the middle then warns of a reversal.
            "riding_band": riding,
            "active_target": active and {k: active[k] for k in ("ts", "direction", "target")},
            "signals": _finish(events, n, p.lookback, p.max_signals),
        }


# --------------------------------------------------------------- weekly rule


class WeeklyRuleParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry: int = Field(default=4, ge=1, le=100, description="Channel for a new position.")
    exit: int | None = Field(
        default=None, ge=1, le=100,
        description="Shorter channel for liquidation (1 or 2); None: always in (stop and reverse).",
    )  # fmt: skip
    unit: Literal["weeks", "bars"] = Field(
        default="weeks",
        description="weeks: preceding full calendar weeks (on day bars); bars: preceding bars.",
    )
    trigger: Literal["close", "extreme"] = Field(
        default="close", description="A close beyond the channel, or any trade."
    )
    lookback: int = Field(default=500, ge=20, le=10_000)
    max_signals: int = Field(default=10, ge=1, le=200)

    @model_validator(mode="after")
    def _check(self):
        if self.exit is not None and self.exit > self.entry:
            raise ValueError("exit must not be longer than entry")
        return self


def _channels(f: pd.DataFrame, k: int, unit: str) -> tuple[np.ndarray, np.ndarray]:
    """Highest high and lowest low of the ``k`` preceding weeks (or bars)."""
    high, low = f["high"], f["low"]
    if unit == "bars":
        return (high.rolling(k).max().shift(1).to_numpy(), low.rolling(k).min().shift(1).to_numpy())
    week = (
        f.index.tz_localize(None).to_period("W-SUN")
        if f.index.tz is not None
        else f.index.to_period("W-SUN")
    )
    wh = high.groupby(week).max()
    wl = low.groupby(week).min()
    # Only full preceding weeks: shift by one week before the rolling window.
    up = wh.rolling(k).max().shift(1)
    dn = wl.rolling(k).min().shift(1)
    return up.reindex(week).to_numpy(), dn.reindex(week).to_numpy()


@register
class WeeklyRule(Calculator[WeeklyRuleParams]):
    id = "weekly_rule"
    title = "Weekly rule: price channel breakout (Murphy ch. 9)"
    description = (
        "Donchian's 4 week rule: go long above the highs of the preceding four calendar weeks, "
        "short below their lows; optionally liquidate on a shorter 1 or 2 week channel. "
        "Position, channels, signals and the trades it would have made."
    )
    kind = "signal"
    Params = WeeklyRuleParams

    def warmup(self, p: WeeklyRuleParams) -> int:
        return p.entry * (5 if p.unit == "weeks" else 1) + p.lookback

    def min_bars(self, p: WeeklyRuleParams) -> int:
        return p.entry * (5 if p.unit == "weeks" else 1) + 2

    def compute(self, frame: pd.DataFrame, p: WeeklyRuleParams) -> dict[str, Any]:
        f = frame.tail(p.entry * (6 if p.unit == "weeks" else 1) + p.lookback)
        n = len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        up, dn = _channels(f, p.entry, p.unit)
        xup, xdn = _channels(f, p.exit, p.unit) if p.exit else (up, dn)
        hi, lo = (close, close) if p.trigger == "close" else (high, low)
        pos, entry_i, entry_px = 0, None, None
        events, trades = [], []

        def close_trade(i: int) -> None:
            trades.append({"direction": pos, "entry_ts": _stamp(f, entry_i),
                           "exit_ts": _stamp(f, i), "entry": entry_px, "exit": float(close[i]),
                           "return_pct": float((close[i] / entry_px - 1) * 100 * pos)})  # fmt: skip

        for i in range(n):
            go = 1 if hi[i] > up[i] else (-1 if lo[i] < dn[i] else 0)
            if go and go != pos:
                if pos:
                    close_trade(i)
                events.append({"bar": i, "ts": _stamp(f, i), "type": "entry", "direction": go,
                               "price": float(close[i])})  # fmt: skip
                pos, entry_i, entry_px = go, i, float(close[i])
                continue
            if pos and p.exit and ((pos > 0 and lo[i] < xdn[i]) or (pos < 0 and hi[i] > xup[i])):
                close_trade(i)
                events.append({"bar": i, "ts": _stamp(f, i), "type": "exit", "direction": -pos,
                               "price": float(close[i])})  # fmt: skip
                pos, entry_i, entry_px = 0, None, None
        returns = [t["return_pct"] for t in trades]
        return {
            "position": pos,
            "entry_since": _stamp(f, entry_i) if entry_i is not None else None,
            "open_return_pct": _num((close[-1] / entry_px - 1) * 100 * pos) if pos else None,
            "upper_channel": _num(up[-1]),
            "lower_channel": _num(dn[-1]),
            "exit_channel": _num((xdn if pos > 0 else xup)[-1]) if pos and p.exit else None,
            "trades": len(trades),
            "win_share": _num(np.mean([r > 0 for r in returns])) if returns else None,
            "total_return_pct": float(np.sum(returns)) if returns else 0.0,
            "recent_trades": trades[-p.max_signals :],
            "signals": _finish(events, n, p.lookback, p.max_signals),
        }


# ------------------------------------------------------------------ adaptive


class AdaptiveParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    efficiency_bars: int = Field(default=10, ge=2, le=500)
    fast: int = Field(default=2, ge=1, le=100)
    slow: int = Field(default=30, ge=2, le=1000)
    trending: float = Field(
        default=0.6, gt=0, lt=1,
        description="Trending at or above this; random prices pass 0.6 about 10% of the time.",
    )  # fmt: skip
    lookback: int = Field(default=250, ge=10, le=5000)
    max_signals: int = Field(default=10, ge=1, le=200)

    @model_validator(mode="after")
    def _check(self):
        if self.fast >= self.slow:
            raise ValueError("fast must be shorter than slow")
        return self


@register
class AdaptiveMA(Calculator[AdaptiveParams]):
    id = "adaptive_ma"
    title = "Kaufman adaptive moving average (Murphy ch. 9)"
    description = (
        "An average that speeds up when price moves in a straight line and slows down in a "
        "chop, using the efficiency ratio; also says whether the market is trending."
    )
    kind = "indicator"
    Params = AdaptiveParams

    def warmup(self, p: AdaptiveParams) -> int:
        return p.efficiency_bars + p.slow * 3 + p.lookback

    def min_bars(self, p: AdaptiveParams) -> int:
        return p.efficiency_bars + 2

    def compute(self, frame: pd.DataFrame, p: AdaptiveParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        n = len(f)
        close = f["close"].to_numpy(dtype=float)
        ama, er = adaptive_average(close, p.efficiency_bars, p.fast, p.slow)
        events = [
            {
                "bar": i,
                "ts": _stamp(f, i),
                "type": "price_cross",
                "direction": d,
                "price": float(close[i]),
            }
            for i, d in crossings(close, ama)
        ]
        recent = er[-p.lookback :]
        recent = recent[np.isfinite(recent)]
        return {
            "value": _num(ama[-1]),
            "slope": _slope(ama, n - 1),
            "price_above": bool(close[-1] > ama[-1]) if np.isfinite(ama[-1]) else None,
            "efficiency": _num(er[-1]),
            "efficiency_mean": _num(recent.mean()) if len(recent) else None,
            "trending": bool(np.isfinite(er[-1]) and er[-1] >= p.trending),
            "signals": _finish(events, n, p.lookback, p.max_signals),
        }
