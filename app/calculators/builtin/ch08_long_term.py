"""Murphy, ch. 8: Long Term Charts (pp. 181-194): ``long_term_view``.

Analysis goes from the long term to the short (p. 185): monthly, then weekly,
then daily. Long range charts set the major trend and the levels that matter;
their signals are filters for shorter term decisions, not timing tools
(p. 188). Charts have memory: tops and bottoms recur at the same levels years
apart (Figs. 8.4-8.7).

From one long daily history this builds weekly and monthly bars (the service's
own resampling, weeks starting Monday) and reports:

* each timeframe's trend from its swings, and whether they agree; the weekly
  trend is the filter for which way to trade;
* where price stands in its multi-year range;
* long term support and resistance zones from weekly and monthly peaks and
  troughs, with how many times and over how many years each was tested;
* the latest weekly and monthly reversals (p. 185): a new high for the move and
  a close below the previous bar's close, or the mirror, and whether it came
  near a major level. A reversal on the latest week or month may come from a bar
  still forming and is marked provisional.

Lines and swings use log prices throughout, as long range charts should
(p. 188). Unadjusted splits and bonuses wreck long histories: run
``data_quality`` alongside.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp, degree, zones
from app.calculators.registry import register
from app.calculators.swings import SETTLE, UP, atr, find_swings
from app.data.resample import resample

YEAR_NS = 365.25 * 86_400 * 10**9
FRAMES = ("month", "week", "day")


class LongTermParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    month_swing_bars: int = Field(default=6, ge=2, le=60, description="Swing size on month bars.")
    week_swing_bars: int = Field(default=10, ge=2, le=200, description="Swing size on week bars.")
    day_swing_bars: int = Field(default=20, ge=2, le=500, description="Swing size on day bars.")
    equal_tolerance: float = Field(default=0.25, ge=0, le=2)
    zone_atr: float = Field(
        default=1.0,
        gt=0,
        le=10,
        description="Zone width, in weekly ATRs (log), for grouping levels.",
    )
    major_touches: int = Field(
        default=2, ge=2, le=20, description="Touches that make a level major."
    )
    major_years: float = Field(
        default=1.0,
        ge=0,
        le=50,
        description="Least years between a major level's first and last test.",
    )
    max_levels: int = Field(default=3, ge=1, le=20, description="Levels listed on each side.")
    week_move_bars: int = Field(
        default=13,
        ge=2,
        le=200,
        description="A weekly reversal sets a new high of this many weeks.",
    )
    month_move_bars: int = Field(
        default=12,
        ge=2,
        le=120,
        description="A monthly reversal sets a new high of this many months.",
    )
    range_years: float = Field(
        default=5.0, gt=0, le=50, description="Years for the multi-year range."
    )
    history: int = Field(
        default=2500, ge=100, le=20_000, description="Daily bars used (2500 is about ten years)."
    )


def _trend(frame: pd.DataFrame, swing_bars: int, tolerance: float) -> dict[str, Any]:
    if len(frame) <= SETTLE + swing_bars:
        return {"direction": 0, "status": "forming", "bars": len(frame), "enough_history": False}
    high, low, close = (frame[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    swings = find_swings(high, low, close, swing_bars)
    d = degree(frame, swings, tolerance)
    return {
        "direction": d["direction"],
        "status": d["status"],
        "last_peak": d["last_peak"],
        "last_trough": d["last_trough"],
        "bars": len(frame),
        "enough_history": d["higher_highs"] is not None or d["higher_lows"] is not None,
        "_pivots": swings.pivots,
    }


def _reversals(frame: pd.DataFrame, move_bars: int) -> list[dict[str, Any]]:
    """New high (low) of ``move_bars`` bars and a close below (above) the previous close."""
    high, low, close = (frame[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    prior_high = pd.Series(high).rolling(move_bars).max().shift(1).to_numpy()
    prior_low = pd.Series(low).rolling(move_bars).min().shift(1).to_numpy()
    prev = np.r_[np.nan, close[:-1]]
    out = []
    for i in range(len(frame)):
        if high[i] > prior_high[i] and close[i] < prev[i]:
            out.append((i, -1, float(high[i])))
        elif low[i] < prior_low[i] and close[i] > prev[i]:
            out.append((i, 1, float(low[i])))
    return [
        {
            "ts": _stamp(frame, i),
            "type": "top" if d == -1 else "bottom",
            "direction": d,
            "extreme": x,
            "provisional": i == len(frame) - 1,  # the latest bar may still be forming
        }
        for i, d, x in out
    ]


@register
class LongTermView(Calculator[LongTermParams]):
    id = "long_term_view"
    title = "Long term view: month, week, day (Murphy ch. 8)"
    description = (
        "Monthly, weekly and daily trends and their agreement, the weekly trend as the trade "
        "filter, multi-year range, long term support and resistance with years between tests, "
        "and the latest weekly and monthly reversals. Run on day bars with long history."
    )
    kind = "signal"
    Params = LongTermParams

    def warmup(self, p: LongTermParams) -> int:
        return p.history

    def min_bars(self, p: LongTermParams) -> int:
        return SETTLE + p.day_swing_bars + 1

    def compute(self, frame: pd.DataFrame, p: LongTermParams) -> dict[str, Any]:
        day = frame.tail(p.history)
        bars = {"day": day, "week": resample(day, "week"), "month": resample(day, "month")}
        swing = {"month": p.month_swing_bars, "week": p.week_swing_bars, "day": p.day_swing_bars}
        trends = {k: _trend(bars[k], swing[k], p.equal_tolerance) for k in FRAMES}
        close = float(day["close"].iloc[-1])
        directions = {k: trends[k]["direction"] for k in FRAMES}
        enough = all(trends[k]["enough_history"] for k in FRAMES)
        aligned = enough and directions["month"] == directions["week"] == directions["day"] != 0
        weekly = directions["week"] if trends["week"]["enough_history"] else 0
        against = [
            k for k in ("month", "day") if directions[k] and weekly and directions[k] != weekly
        ]

        # Multi-year range.
        span = int(p.range_years * 250)
        recent = day.tail(span)
        hi, lo = float(recent["high"].max()), float(recent["low"].min())
        all_hi, all_lo = float(day["high"].max()), float(day["low"].min())

        levels, width = self._levels(bars, trends, close, p)
        reversals = {}
        for k, move in (("week", p.week_move_bars), ("month", p.month_move_bars)):
            found = _reversals(bars[k], move)
            last = found[-1] if found else None
            if last is not None:
                last["near_major_level"] = any(
                    z["major"] and z["low"] - width <= last["extreme"] <= z["high"] + width
                    for z in levels["all"]
                )
            reversals[k] = last
        for t in trends.values():
            t.pop("_pivots", None)
        return {
            "close": close,
            "trends": trends,
            "aligned": bool(aligned),
            "allowed_direction": int(weekly),  # 0: the weekly trend allows either side
            "against_the_weekly": against,
            "range": {
                "years": p.range_years,
                "high": hi,
                "low": lo,
                "position": _num((close - lo) / (hi - lo)) if hi > lo else None,
                "from_high_pct": float((close / hi - 1) * 100),
                "from_low_pct": float((close / lo - 1) * 100),
                "history_high": all_hi,
                "history_low": all_lo,
                "history_years": float((day.index[-1] - day.index[0]).value / YEAR_NS),
            },
            "support": levels["support"],
            "resistance": levels["resistance"],
            "inside": levels["inside"],
            "major_support": levels["major_support"],  # however far: charts have memory
            "major_resistance": levels["major_resistance"],
            "weekly_reversal": reversals["week"],
            "monthly_reversal": reversals["month"],
            "bars": {k: len(v) for k, v in bars.items()},
        }

    @staticmethod
    def _levels(bars, trends, close: float, p: LongTermParams) -> tuple[dict[str, list], float]:
        """Zones from weekly and monthly pivots: touches, years between first and last."""
        week = bars["week"]
        w_atr = atr(*(week[c].to_numpy(dtype=float) for c in ("high", "low", "close")))
        width_log = p.zone_atr * float(w_atr[-1] / week["close"].iloc[-1]) if len(week) else 0.05
        pivots, stamps = [], {}
        for k in ("week", "month"):
            for q in trends[k].get("_pivots", []):
                pivots.append(q)
                stamps[id(q)] = bars[k].index[q.i]
        width = close * width_log
        out = []
        for z in zones(pivots, width):
            ts = sorted(stamps[id(q)] for q in z.pivots)
            # A weekly and a monthly pivot at the same turn are one test, not two.
            tests = [t for n, t in enumerate(ts) if n == 0 or (t - ts[n - 1]).days > 31]
            years = (tests[-1] - tests[0]).value / YEAR_NS
            mid = (z.low + z.high) / 2
            out.append(
                {
                    "low": z.low,
                    "high": z.high,
                    "touches": len(tests),
                    "first_ts": tests[0].isoformat(),
                    "last_ts": tests[-1].isoformat(),
                    "years_between": float(years),
                    "major": len(tests) >= p.major_touches and years >= p.major_years,
                    "distance_pct": float((mid / close - 1) * 100),
                    "peaks": sum(q.side == UP for q in z.pivots),
                    "troughs": sum(q.side != UP for q in z.pivots),
                }
            )
        below = sorted((z for z in out if z["high"] < close), key=lambda z: -z["high"])
        above = sorted((z for z in out if z["low"] > close), key=lambda z: z["low"])
        inside = [z for z in out if z["low"] <= close <= z["high"]]
        return {
            "inside": inside,
            "major_support": [z for z in below if z["major"]][: p.max_levels],
            "major_resistance": [z for z in above if z["major"]][: p.max_levels],
            "support": below[: p.max_levels],
            "resistance": above[: p.max_levels],
            "all": out,
        }, width
