"""Murphy, *Technical Analysis of the Financial Markets*, chapter 3: Chart Construction (pp. 35-47).

The chapter is about drawing the chart, not reading it, so it has no signals.
Two calculators come out of it:

* ``bar_anatomy`` puts numbers on what a bar or candlestick shows: the range
  from high to low, the body from open to close and the shadows beyond it
  (pp. 36-38), with the bar's volume (p. 41). "The key to candlestick charts is
  the relationship between the open and the close" (p. 38): ``close_position``
  and ``direction`` carry it. Later chapters (reversal days, candle patterns,
  volume rules) can build on these numbers.
* ``data_quality`` is not in the book. The chapter assumes the chart is right;
  this checks that the candles are before anything is read from them. A bonus
  or split left unadjusted looks like a crash and would mislead every other
  calculator.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.registry import register


def _num(value: float) -> float | None:
    """A JSON-safe float: ``None`` instead of NaN or infinity."""
    return float(value) if np.isfinite(value) else None


class BarAnatomyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    average_bars: int = Field(
        default=20, ge=2, le=500,
        description="Earlier bars that relative_range and relative_volume compare against.",
    )  # fmt: skip
    tail: int = Field(default=1, ge=1, le=5000, description="How many latest bars to return.")


@register
class BarAnatomy(Calculator[BarAnatomyParams]):
    id = "bar_anatomy"
    title = "Bar anatomy (Murphy ch. 3)"
    description = (
        "Body, shadows, close position, gap, and range and volume against their recent average."
    )
    kind = "indicator"
    Params = BarAnatomyParams

    def warmup(self, p: BarAnatomyParams) -> int:
        return p.average_bars

    def compute(self, frame: pd.DataFrame, p: BarAnatomyParams) -> dict[str, Any]:
        f = frame.tail(p.tail + p.average_bars)
        o, h, lo, c, v = (
            f[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume")
        )
        prev_close = np.concatenate(([np.nan], c[:-1]))
        rng = h - lo
        with np.errstate(divide="ignore", invalid="ignore"):
            # A bar with no range (one trade, or a frozen price) has no shape to measure.
            shape = np.where(rng > 0, rng, np.nan)
            body = np.abs(c - o) / shape
            upper = (h - np.maximum(o, c)) / shape
            lower = (np.minimum(o, c) - lo) / shape
            position = (c - lo) / shape
            # Compare each bar with the bars before it, so a spike is not part of its own baseline.
            avg_range = pd.Series(rng).rolling(p.average_bars).mean().shift(1).to_numpy()
            avg_volume = pd.Series(v).rolling(p.average_bars).mean().shift(1).to_numpy()
            rel_range = rng / np.where(avg_range > 0, avg_range, np.nan)
            rel_volume = v / np.where(avg_volume > 0, avg_volume, np.nan)
            gap = (o / prev_close - 1) * 100
            change = (c / prev_close - 1) * 100
            range_pct = rng / prev_close * 100

        stamps = [ts.isoformat() for ts in f.index]
        bars = [
            {
                "ts": stamps[i],
                "direction": int(np.sign(c[i] - o[i])),
                "range": float(rng[i]),
                "range_pct": _num(range_pct[i]),
                "body_pct": _num(body[i]),
                "upper_shadow_pct": _num(upper[i]),
                "lower_shadow_pct": _num(lower[i]),
                "close_position": _num(position[i]),
                "gap_pct": _num(gap[i]),
                "change_pct": _num(change[i]),
                "relative_range": _num(rel_range[i]),
                "relative_volume": _num(rel_volume[i]),
            }
            for i in range(max(0, len(f) - p.tail), len(f))
        ]
        return {"latest": bars[-1], "series": bars}


#: Price ratios that NSE splits and bonuses produce: 1:1 bonus = 2, 2:1 bonus = 3,
#: face value 10 -> 2 = 5, 10 -> 1 = 10, 1:2 bonus = 1.5. Consolidations are the inverse.
CORPORATE_ACTION_RATIOS = (1.5, 2.0, 3.0, 4.0, 5.0, 10.0)
DAY_NS = 86_400 * 10**9


class DataQualityParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    history: int = Field(default=250, ge=2, le=5000, description="Bars to check.")
    ratio_tolerance: float = Field(
        default=0.03, gt=0, lt=0.2,
        description="How close a jump must be to a split or bonus ratio, as a fraction of it.",
    )  # fmt: skip
    min_jump_sigma: float = Field(
        default=8.0, gt=0,
        description="A suspected split must also be this many typical moves in size.",
    )  # fmt: skip
    max_gap_days: int = Field(
        default=5,
        ge=1,
        le=60,
        description="Calendar days between daily or intraday bars beyond which a session "
        "may be missing. NSE closures rarely exceed 4 days. Not checked on week or month bars.",
    )
    max_issues: int = Field(default=50, ge=1, le=1000, description="Most recent issues listed.")


def _bad_ohlc(o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray) -> np.ndarray:
    prices = np.stack([o, h, lo, c])
    return (
        ~np.isfinite(prices).all(axis=0)
        | (prices <= 0).any(axis=0)
        | (h < np.maximum(o, c))
        | (lo > np.minimum(o, c))
    )


def _split_ratio(ratio: float, tolerance: float) -> float | None:
    """The split or bonus ratio ``ratio`` matches (above 1: price fell), if any."""
    for k in CORPORATE_ACTION_RATIOS:
        for target in (k, 1 / k):
            if abs(ratio / target - 1) <= tolerance:
                return target
    return None


@register
class DataQuality(Calculator[DataQualityParams]):
    id = "data_quality"
    title = "Data quality"
    description = (
        "Impossible prices, suspected unadjusted splits or bonuses, missing sessions "
        "and zero-volume bars."
    )
    kind = "other"
    Params = DataQualityParams

    def warmup(self, p: DataQualityParams) -> int:
        return p.history

    def compute(self, frame: pd.DataFrame, p: DataQualityParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        o, h, lo, c, v = (
            f[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume")
        )
        stamps = [ts.isoformat() for ts in f.index]
        issues: list[dict[str, Any]] = []

        def add(i: int, kind: str, severity: str, **detail: Any) -> None:
            issues.append({"ts": stamps[i], "type": kind, "severity": severity, **detail})

        bad = _bad_ohlc(o, h, lo, c)
        for i in np.flatnonzero(bad):
            add(int(i), "invalid_ohlc", "error", open=_num(o[i]), high=_num(h[i]),
                low=_num(lo[i]), close=_num(c[i]))  # fmt: skip

        order = np.diff(f.index.asi8)
        for i in np.flatnonzero(order <= 0):
            add(int(i) + 1, "out_of_order", "error", previous_ts=stamps[i])

        # From one bar's close to the next bar's open: where a split shows on any interval.
        ok = ~bad
        pair = ok[:-1] & ok[1:]
        jumps = np.full(len(f) - 1, np.nan)
        jumps[pair] = c[:-1][pair] / o[1:][pair]
        moves = np.abs(np.log(c[1:][pair] / c[:-1][pair]))
        # Median absolute move, scaled to a standard deviation: the jumps barely shift it.
        typical = float(np.median(moves)) * 1.4826 if len(moves) else 0.0
        for i in np.flatnonzero(pair):
            ratio = float(jumps[i])
            target = _split_ratio(ratio, p.ratio_tolerance)
            if target is None or abs(np.log(ratio)) < p.min_jump_sigma * typical:
                continue
            add(int(i) + 1, "suspected_split", "error", previous_close=float(c[i]),
                open=float(o[i + 1]), price_ratio=ratio,
                looks_like=f"1:{1 / target:g}" if target < 1 else f"{target:g}:1")  # fmt: skip

        spacing = int(np.median(order)) if len(order) else 0
        gaps_checked = len(order) > 0 and spacing <= DAY_NS
        if gaps_checked:
            dates = f.index.normalize().asi8
            days = np.diff(dates) // DAY_NS
            for i in np.flatnonzero(days > p.max_gap_days):
                add(int(i) + 1, "missing_sessions", "warning", previous_ts=stamps[i],
                    calendar_days=int(days[i]))  # fmt: skip

        traded = np.nan_to_num(v) > 0
        no_volume = not traded.any()  # indices carry no volume at all: not a fault
        if not no_volume:
            for i in np.flatnonzero(~traded):
                add(int(i), "zero_volume", "warning")

        issues.sort(key=lambda x: x["ts"])
        counts: dict[str, int] = {}
        for x in issues:
            counts[x["type"]] = counts.get(x["type"], 0) + 1
        return {
            "ok": not any(x["severity"] == "error" for x in issues),
            "bars_checked": len(f),
            "first_bar": stamps[0],
            "last_bar": stamps[-1],
            "counts": counts,
            "issues": issues[-p.max_issues :],
            "no_volume": no_volume,
            "gaps_checked": bool(gaps_checked),
        }
