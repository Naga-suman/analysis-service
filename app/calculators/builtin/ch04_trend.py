"""Murphy, *Technical Analysis of the Financial Markets*, ch. 4: Basic Concepts of Trend.

Pages 49-98. Batch 1 of the chapter:

* ``trend_structure``: the trend is the direction of peaks and troughs (pp.
  49-50), in three directions, up, down and sideways (p. 51), and three
  degrees, major, intermediate and near term (pp. 52-54). An uptrend whose dip
  breaks the previous low is warning of a reversal (p. 56). Short-term setbacks
  in an intermediate uptrend are where to buy (p. 54).
* ``support_resistance``: previous lows and peaks as floors and ceilings (pp.
  55-57), scored by touches, time spent, volume and recency (p. 60); levels
  broken by a significant amount reverse roles (pp. 57-64, with the 3% price
  filter and the two-close time filter of pp. 71-72); round numbers, and stops
  placed beyond them (pp. 64-65).

Both read peaks and troughs from :mod:`app.calculators.swings`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.calculators.base import Calculator
from app.calculators.registry import register
from app.calculators.swings import DOWN, SETTLE, UP, Pivot, Swings, atr, find_swings

DEGREES = ("major", "intermediate", "near")


def _stamp(frame: pd.DataFrame, i: int) -> str:
    return frame.index[i].isoformat()


def _pivot(frame: pd.DataFrame, p: Pivot | None) -> dict[str, Any] | None:
    if p is None:
        return None
    return {
        "ts": _stamp(frame, p.i),
        "price": p.price,
        "type": "peak" if p.side == UP else "trough",
        "confirmed_ts": _stamp(frame, p.confirmed),
    }


# -- trend_structure -----------------------------------------------------------


class TrendStructureParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    major_bars: int = Field(
        default=60, ge=3, le=1000,
        description="Typical length of a major swing. 60 daily bars is about a quarter: the "
        "swings of a trend lasting a year or more.",
    )  # fmt: skip
    intermediate_bars: int = Field(
        default=20, ge=2, le=500,
        description="Typical length of an intermediate swing (daily: 3 weeks to months).",
    )  # fmt: skip
    near_bars: int = Field(
        default=5, ge=2, le=250, description="Typical length of a near-term swing (under 3 weeks)."
    )
    equal_tolerance: float = Field(
        default=0.25, ge=0, le=1,
        description="Two peaks (or troughs) closer than this share of the swing size count as "
        "level: neither higher nor lower.",
    )  # fmt: skip
    history: int = Field(default=750, ge=100, le=5000, description="Bars to read swings from.")

    @model_validator(mode="after")
    def _degrees_in_order(self) -> TrendStructureParams:
        if not self.near_bars < self.intermediate_bars < self.major_bars:
            raise ValueError("need near_bars < intermediate_bars < major_bars")
        return self


def _compare(new: Pivot, old: Pivot, swings: Swings, tolerance: float) -> int:
    """1 if ``new`` is higher than ``old``, -1 if lower, 0 if level."""
    margin = tolerance * swings.threshold[new.confirmed]
    move = np.log(new.price) - np.log(old.price)
    return 0 if abs(move) <= margin else int(np.sign(move))


def degree(frame: pd.DataFrame, swings: Swings, tolerance: float) -> dict[str, Any]:
    """Trend of one degree from its last two peaks and two troughs, and where price is now."""
    close = float(frame["close"].iloc[-1])
    peaks, troughs = swings.peaks(), swings.troughs()
    out: dict[str, Any] = {
        "direction": 0,
        "status": "forming",
        "higher_highs": None,
        "higher_lows": None,
        "last_peak": _pivot(frame, peaks[-1] if peaks else None),
        "last_trough": _pivot(frame, troughs[-1] if troughs else None),
        "leg": swings.leg,
        "swing_size_pct": float(np.expm1(swings.threshold[-1]) * 100),
    }
    if len(peaks) < 2 or len(troughs) < 2:
        return out
    highs = _compare(peaks[-1], peaks[-2], swings, tolerance)
    lows = _compare(troughs[-1], troughs[-2], swings, tolerance)
    peak, trough = peaks[-1].price, troughs[-1].price
    if highs == lows == UP:
        direction, status = UP, "broken" if close < trough else "intact"
    elif highs == lows == DOWN:
        direction, status = DOWN, "broken" if close > peak else "intact"
    else:
        direction = 0
        status = "breakout_up" if close > peak else "breakout_down" if close < trough else "range"
    out |= {
        "direction": direction,
        "status": status,
        "higher_highs": highs == UP if highs else None,
        "higher_lows": lows == UP if lows else None,
    }
    return out


@register
class TrendStructure(Calculator[TrendStructureParams]):
    id = "trend_structure"
    title = "Trend structure (Murphy ch. 4)"
    description = (
        "Up, down or sideways from peaks and troughs, at major, intermediate and near-term degree."
    )
    kind = "signal"
    Params = TrendStructureParams

    def warmup(self, p: TrendStructureParams) -> int:
        return p.history

    def min_bars(self, p: TrendStructureParams) -> int:
        return SETTLE + p.near_bars

    def compute(self, frame: pd.DataFrame, p: TrendStructureParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        sizes = dict(zip(DEGREES, (p.major_bars, p.intermediate_bars, p.near_bars), strict=True))
        out = {
            name: degree(f, find_swings(high, low, close, bars), p.equal_tolerance)
            for name, bars in sizes.items()
        }
        directions = [out[d]["direction"] for d in DEGREES]
        trend, near_leg = out["intermediate"]["direction"], out["near"]["leg"]
        pullback = None
        if trend and near_leg == -trend:
            pullback = "dip_in_uptrend" if trend == UP else "bounce_in_downtrend"
        return out | {
            "aligned": directions[0] != 0 and len(set(directions)) == 1,
            "pullback": pullback,
            "bars_used": len(f),
        }


# -- support_resistance --------------------------------------------------------

Role = Literal["support", "resistance", "testing"]


class SupportResistanceParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(
        default=10,
        ge=2,
        le=500,
        description="Size of the swings whose peaks and troughs mark levels.",
    )
    zone_atr: float = Field(
        default=1.0, gt=0, le=5,
        description="Peaks and troughs within this many ATRs of each other form one zone.",
    )  # fmt: skip
    penetration_pct: float = Field(
        default=3.0, ge=0, le=20,
        description="A close this far beyond a zone confirms the break (p. 71: 3% for major "
        "levels, about 1% for short-term ones).",
    )  # fmt: skip
    confirm_closes: int = Field(
        default=2, ge=1, le=10,
        description="Or this many closes in a row beyond the zone (the two-day rule).",
    )  # fmt: skip
    recency_half_life: int = Field(
        default=250, ge=1, le=5000, description="Bars after which a zone's score halves."
    )
    max_levels: int = Field(default=3, ge=1, le=20, description="Zones listed on each side.")
    stop_buffer_atr: float = Field(default=0.25, ge=0, le=5, description="Stops this far beyond.")
    atr_period: int = Field(default=14, ge=2, le=200)
    history: int = Field(default=500, ge=50, le=5000, description="Bars to read levels from.")


@dataclass
class Zone:
    low: float
    high: float
    pivots: list[Pivot]


def zones(pivots: list[Pivot], width: float) -> list[Zone]:
    """Pivots sorted by price, grouped while within ``width`` of the group's lowest price."""
    out: list[Zone] = []
    for p in sorted(pivots, key=lambda q: q.price):
        if out and p.price - out[-1].low <= width:
            out[-1].high = p.price
            out[-1].pivots.append(p)
        else:
            out.append(Zone(p.price, p.price, [p]))
    return out


def round_numbers(price: float) -> dict[str, float]:
    """Nearest round numbers. Steps scale with price: for a Rs 2,000 stock, 100 and 500."""
    magnitude = 10 ** np.floor(np.log10(price))
    minor, major = magnitude / 10, magnitude / 2
    return {
        "minor_step": float(minor),
        "major_step": float(major),
        "below": float(np.floor(price / minor) * minor),
        "above": float(np.ceil(price / minor) * minor),
        "major_below": float(np.floor(price / major) * major),
        "major_above": float(np.ceil(price / major) * major),
    }


@register
class SupportResistance(Calculator[SupportResistanceParams]):
    id = "support_resistance"
    title = "Support and resistance (Murphy ch. 4)"
    description = (
        "Nearest support and resistance zones from past peaks and troughs, their strength, "
        "role reversals, round numbers and stop levels."
    )
    kind = "signal"
    Params = SupportResistanceParams

    def warmup(self, p: SupportResistanceParams) -> int:
        return p.history

    def min_bars(self, p: SupportResistanceParams) -> int:
        return SETTLE + p.swing_bars

    def compute(self, frame: pd.DataFrame, p: SupportResistanceParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close, volume = (
            f[c].to_numpy(dtype=float) for c in ("high", "low", "close", "volume")
        )
        last = len(f) - 1
        price = float(close[-1])
        range_ = float(atr(high, low, close, p.atr_period)[-1])
        swings = find_swings(high, low, close, p.swing_bars)
        volume = np.nan_to_num(volume)
        mean_volume = float(volume.mean())

        def role(z: Zone) -> Role:
            for side, edge in ((UP, z.high), (DOWN, z.low)):
                beyond = (close - edge) * side > 0
                run = beyond[-p.confirm_closes :].all()
                far = (price - edge) * side / edge * 100 >= p.penetration_pct
                if beyond[-1] and (run or far):
                    return "support" if side == UP else "resistance"
            return "testing"

        def describe(z: Zone) -> dict[str, Any]:
            touched = np.flatnonzero((low <= z.high) & (high >= z.low))
            peaks = sum(q.side == UP for q in z.pivots)
            origin = (
                "resistance" if peaks * 2 > len(z.pivots)
                else "support" if peaks * 2 < len(z.pivots) else "both"
            )  # fmt: skip
            now = role(z)
            since = int(last - touched[-1]) if len(touched) else last
            in_zone = volume[touched]
            volume_ratio = (
                float(in_zone.mean() / mean_volume) if mean_volume > 0 and len(touched) else None
            )
            score = len(z.pivots) + len(touched) / 20
            score *= float(np.clip(volume_ratio, 0.5, 2.0)) if volume_ratio else 1.0
            score *= 0.5 ** (since / p.recency_half_life)
            edge = z.high if z.high < price else z.low if z.low > price else price
            return {
                "low": z.low,
                "high": z.high,
                "role": now,
                "origin": origin,
                "flipped": origin != "both" and now != "testing" and origin != now,
                "touches": len(z.pivots),
                "bars_in_zone": len(touched),
                "volume_ratio": volume_ratio,
                "bars_since_touch": since,
                "last_touch_ts": _stamp(f, int(touched[-1])) if len(touched) else None,
                "score": float(score),
                "distance_pct": float((edge - price) / price * 100),
                "distance_atr": float((edge - price) / range_) if range_ > 0 else None,
            }

        found = [describe(z) for z in zones(swings.pivots, p.zone_atr * range_)]
        supports = sorted((z for z in found if z["high"] < price), key=lambda z: -z["high"])
        resistances = sorted((z for z in found if z["low"] > price), key=lambda z: z["low"])
        inside = [z for z in found if z["low"] <= price <= z["high"]]
        rounds = round_numbers(price)

        def stop(zone: dict[str, Any] | None, side: int) -> float | None:
            """Beyond the zone, and beyond a round number at its edge (pp. 64-65)."""
            if zone is None:
                return None
            step = rounds["minor_step"]
            if side == UP:  # long: below support
                base = zone["low"]
                number = np.floor(zone["high"] / step) * step
                if number >= zone["low"] - range_:
                    base = min(base, number)
                return float(base - p.stop_buffer_atr * range_)
            base = zone["high"]
            number = np.ceil(zone["low"] / step) * step
            if number <= zone["high"] + range_:
                base = max(base, number)
            return float(base + p.stop_buffer_atr * range_)

        return {
            "close": price,
            "atr": range_,
            "support": supports[: p.max_levels],
            "resistance": resistances[: p.max_levels],
            "inside": inside,
            "round_numbers": rounds,
            "long_stop": stop(supports[0] if supports else None, UP),
            "short_stop": stop(resistances[0] if resistances else None, DOWN),
            "pivots": len(swings.pivots),
            "bars_used": len(f),
        }
