"""Murphy, ch. 4: Basic Concepts of Trend, batch 3 (pp. 90-97).

* ``reversal_days``: a top reversal day sets a new high for the move and then
  closes below the previous close; a bottom reversal day is the mirror. A
  wider range and heavier volume make it more significant; an outside day
  (higher high and lower low than the bar before) adds weight. A bottom
  reversal on very heavy volume is a selling climax (pp. 90-93). On week or
  month bars the same rule gives the weekly and monthly reversals, which matter
  more (p. 93).
* ``price_gaps``: a gap is a range where no trading took place (p. 94).
  Breakaway gaps leave a base, runaway (measuring) gaps come in the middle of a
  move and project its target by doubling the distance so far, exhaustion gaps
  come at the end and are closed through within days (pp. 94-97). Gaps are not
  always filled (p. 94). An exhaustion gap one way and a gap the other way
  leave an island reversal (p. 97).

An exhaustion gap can only be told from a runaway gap afterwards: a gap is
called runaway when it appears in an extended move, and becomes exhaustion if
prices close back through it within ``exhaustion_bars``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.registry import register

DAY_NS = 86_400 * 10**9


def _relative(values: np.ndarray, bars: int) -> np.ndarray:
    """Each value against the mean of the ``bars`` before it (NaN without history)."""
    mean = pd.Series(values).rolling(bars).mean().shift(1).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return values / np.where(mean > 0, mean, np.nan)


def _num(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _arrays(frame: pd.DataFrame) -> tuple[np.ndarray, ...]:
    return tuple(frame[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close", "volume"))


# -- reversal_days -------------------------------------------------------------


class ReversalDayParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    move_bars: int = Field(
        default=20, ge=2, le=500,
        description="A new high (low) for the move: the highest high (lowest low) of this "
        "many bars.",
    )  # fmt: skip
    average_bars: int = Field(
        default=20,
        ge=2,
        le=500,
        description="Earlier bars that range and volume are compared with.",
    )
    climax_volume: float = Field(
        default=2.0, gt=1, le=20,
        description="Volume this many times its average makes the reversal a climax.",
    )  # fmt: skip
    lookback: int = Field(default=60, ge=1, le=5000, description="Bars to list reversals from.")


@register
class ReversalDays(Calculator[ReversalDayParams]):
    id = "reversal_days"
    title = "Reversal days (Murphy ch. 4)"
    description = (
        "Top and bottom reversal days with outside days, range, volume and climaxes. "
        "On week bars: weekly reversals."
    )
    kind = "pattern"
    Params = ReversalDayParams

    def warmup(self, p: ReversalDayParams) -> int:
        return max(p.move_bars, p.average_bars) + p.lookback

    def min_bars(self, p: ReversalDayParams) -> int:
        return p.move_bars + 1

    def compute(self, frame: pd.DataFrame, p: ReversalDayParams) -> dict[str, Any]:
        f = frame.tail(max(p.move_bars, p.average_bars) + p.lookback)
        _, high, low, close, volume = _arrays(f)
        n = len(f)
        prior_high = pd.Series(high).rolling(p.move_bars).max().shift(1).to_numpy()
        prior_low = pd.Series(low).rolling(p.move_bars).min().shift(1).to_numpy()
        prev_close = np.concatenate(([np.nan], close[:-1]))
        prev_high = np.concatenate(([np.nan], high[:-1]))
        prev_low = np.concatenate(([np.nan], low[:-1]))
        top = (high > prior_high) & (close < prev_close)
        bottom = (low < prior_low) & (close > prev_close)
        outside = (high > prev_high) & (low < prev_low)
        rel_range = _relative(high - low, p.average_bars)
        rel_volume = _relative(np.nan_to_num(volume), p.average_bars)
        rng = high - low
        with np.errstate(divide="ignore", invalid="ignore"):
            position = np.where(rng > 0, (close - low) / np.where(rng > 0, rng, 1), np.nan)

        climax_name = {"top": "buying_climax", "bottom": "selling_climax"}
        signals = []
        for i in np.flatnonzero(top | bottom):
            if i < n - p.lookback:
                continue
            kind = "top" if top[i] else "bottom"
            climax = bool(np.isfinite(rel_volume[i]) and rel_volume[i] >= p.climax_volume)
            signals.append({
                "ts": f.index[i].isoformat(),
                "type": kind,
                "direction": -1 if kind == "top" else 1,
                "outside": bool(outside[i]),
                "climax": climax_name[kind] if climax else None,
                "close_change_pct": float((close[i] / prev_close[i] - 1) * 100),
                "close_position": _num(position[i]),
                "relative_range": _num(rel_range[i]),
                "relative_volume": _num(rel_volume[i]),
                "extreme": float(high[i] if kind == "top" else low[i]),
            })  # fmt: skip
        last = signals[-1] if signals and signals[-1]["ts"] == f.index[-1].isoformat() else None
        return {"last_bar": last, "signals": signals, "bars_used": n}


# -- price_gaps ----------------------------------------------------------------


class PriceGapParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trend_bars: int = Field(
        default=20, ge=3, le=500,
        description="Bars before a gap that tell a base (breakaway) from a move under way "
        "(runaway).",
    )  # fmt: skip
    trend_strength: float = Field(
        default=1.0, gt=0, le=10,
        description="A move over trend_bars of this many random-walk lengths counts as under way.",
    )  # fmt: skip
    exhaustion_bars: int = Field(
        default=5, ge=1, le=50,
        description="A gap closed through within this many bars was exhaustion (p. 96: within "
        "a couple of days or a week).",
    )  # fmt: skip
    island_bars: int = Field(
        default=15, ge=1, le=100,
        description="Most bars between the two gaps of an island (a couple of days to weeks).",
    )  # fmt: skip
    min_gap_pct: float = Field(default=0.0, ge=0, le=20, description="Ignore smaller gaps.")
    average_bars: int = Field(default=20, ge=2, le=500)
    lookback: int = Field(default=120, ge=1, le=5000, description="Bars to list gaps from.")


@register
class PriceGaps(Calculator[PriceGapParams]):
    id = "price_gaps"
    title = "Price gaps (Murphy ch. 4)"
    description = (
        "Breakaway, runaway and exhaustion gaps, how far each is filled, open gaps as "
        "support and resistance, measuring targets and island reversals."
    )
    kind = "pattern"
    Params = PriceGapParams

    def warmup(self, p: PriceGapParams) -> int:
        return max(p.trend_bars, p.average_bars) + p.lookback

    def min_bars(self, p: PriceGapParams) -> int:
        return p.trend_bars + 2

    def compute(self, frame: pd.DataFrame, p: PriceGapParams) -> dict[str, Any]:
        f = frame.tail(max(p.trend_bars, p.average_bars) + 1 + p.lookback)
        _, high, low, close, volume = _arrays(f)
        n, stamps = len(f), [ts.isoformat() for ts in f.index]
        rel_volume = _relative(np.nan_to_num(volume), p.average_bars)
        returns = np.diff(np.log(close), prepend=np.log(close[0]))
        sigma = pd.Series(returns).rolling(p.trend_bars).std().shift(1).to_numpy()

        # Intraday bars gap only across sessions: compare each day's first bar with the last.
        index = f.index.asi8
        intraday = n > 1 and int(np.median(np.diff(index))) < DAY_NS
        new_session = np.concatenate(
            ([False], f.index.normalize().asi8[1:] != f.index.normalize().asi8[:-1])
        )

        gaps: list[dict[str, Any]] = []
        breakouts: dict[int, float] = {}  # where the latest breakaway gap in each direction began
        for i in range(1, n):
            if intraday and not new_session[i]:
                continue
            if low[i] > high[i - 1]:
                side, bottom, top = 1, high[i - 1], low[i]
            elif high[i] < low[i - 1]:
                side, bottom, top = -1, high[i], low[i - 1]
            else:
                continue
            if (top / bottom - 1) * 100 < p.min_gap_pct:
                continue
            gap = self._gap(i, side, bottom, top, high, low, close, rel_volume, sigma, p, breakouts)
            if gap["type"] == "breakaway":
                breakouts[side] = gap["bottom"] if side == 1 else gap["top"]
            gaps.append(gap)

        islands = []
        for a in gaps:
            for b in gaps:
                if b["i"] <= a["i"] or b["i"] - a["i"] > p.island_bars or b["side"] != -a["side"]:
                    continue
                if a["type"] not in ("runaway", "exhaustion"):
                    continue  # an island starts with an exhaustion gap: late in a move (p. 97)
                body = slice(a["i"], b["i"])
                # The bars between the gaps sit apart from everything on both sides.
                if a["side"] == 1:
                    apart = low[body].min() > max(a["bottom"], high[b["i"]])
                else:
                    apart = high[body].max() < min(a["top"], low[b["i"]])
                if apart:
                    islands.append({
                        "type": "island_top" if a["side"] == 1 else "island_bottom",
                        "direction": -a["side"],
                        "first_gap_ts": stamps[a["i"]],
                        "second_gap_ts": stamps[b["i"]],
                        "bars": b["i"] - a["i"],
                    })  # fmt: skip
                    a["type"] = "exhaustion"  # the first gap of an island ends the move
                    b["type"] = "breakaway"  # and the second starts the new one (p. 97)
                    break

        listed = [g for g in gaps if g["i"] >= n - p.lookback]
        price = float(close[-1])
        open_gaps = [g for g in gaps if not g["filled"]]
        last = stamps[-1]
        events = [
            {"type": "gap", "gap_type": g["type"], "direction": g["side"]}
            for g in listed if g["i"] == n - 1
        ] + [
            {"type": "exhaustion_confirmed", "gap_ts": stamps[g["i"]], "direction": -g["side"]}
            for g in listed if g["closed_through"] == n - 1 and g["type"] == "exhaustion"
        ] + [
            {"type": x["type"], "direction": x["direction"]}
            for x in islands if x["second_gap_ts"] == last
        ]  # fmt: skip
        return {
            "gaps": [self._public(g, stamps) for g in listed],
            "open_below": [self._public(g, stamps) for g in open_gaps if g["top"] < price][-3:],
            "open_above": [self._public(g, stamps) for g in open_gaps if g["bottom"] > price][-3:],
            "islands": [x for x in islands if x["second_gap_ts"] >= stamps[max(0, n - p.lookback)]],
            "events_on_last_bar": events,
            "intraday_sessions_only": bool(intraday),
            "bars_used": n,
        }

    @staticmethod
    def _gap(
        i, side, bottom, top, high, low, close, rel_volume, sigma, p, breakouts
    ) -> dict[str, Any]:
        n = len(close)
        before = slice(max(0, i - p.trend_bars), i)
        start = i - 1 - p.trend_bars
        move = np.log(close[i - 1] / close[start]) if start >= 0 else np.nan
        strength = move * side / (sigma[i] * np.sqrt(p.trend_bars)) if sigma[i] > 0 else np.nan
        # Leaves the range of the bars before it: a breakout.
        breakout = low[i] > high[before].max() if side == 1 else high[i] < low[before].min()
        under_way = bool(np.isfinite(strength) and strength >= p.trend_strength)
        kind = "runaway" if under_way else "breakaway" if breakout else "unclassified"

        # How far later bars came back into the gap, and when a close went through it.
        later = slice(i + 1, n)
        size = top - bottom
        if side == 1:
            reach = top - (low[later].min() if i + 1 < n else top)
            through = np.flatnonzero(close[later] < bottom)
        else:
            reach = (high[later].max() if i + 1 < n else bottom) - bottom
            through = np.flatnonzero(close[later] > top)
        filled_pct = float(np.clip(reach / size, 0, 1) * 100) if size > 0 else 100.0
        closed_through = int(through[0]) + i + 1 if len(through) else None
        if (
            closed_through is not None
            and closed_through - i <= p.exhaustion_bars
            and kind == "runaway"  # exhaustion ends a move under way (p. 96)
        ):
            kind = "exhaustion"
        target = None
        if kind == "runaway" and start >= 0:
            # Measured from the breakout that started the move, else from the low of the window.
            window = low[start:i].min() if side == 1 else high[start:i].max()
            origin = breakouts.get(side, window)
            if (origin - window) * side > 0:  # that breakout is older than this move
                origin = window
            middle = (bottom + top) / 2
            target = float(middle + (middle - origin))  # the gap as the halfway point (p. 96)
        return {
            "i": i,
            "side": side,
            "bottom": float(bottom),
            "top": float(top),
            "type": kind,
            "size_pct": float((top / bottom - 1) * 100),
            "relative_volume": _num(rel_volume[i]),
            "trend_strength": _num(strength),
            "filled_pct": filled_pct,
            "filled": filled_pct >= 100,
            "closed_through": closed_through,
            "target": target,
        }

    @staticmethod
    def _public(g: dict[str, Any], stamps: list[str]) -> dict[str, Any]:
        return {
            "ts": stamps[g["i"]],
            "direction": g["side"],
            "type": g["type"],
            "gap_low": g["bottom"],
            "gap_high": g["top"],
            "size_pct": g["size_pct"],
            "relative_volume": g["relative_volume"],
            "trend_strength": g["trend_strength"],
            "filled_pct": g["filled_pct"],
            "filled": g["filled"],
            "closed_through_ts": stamps[g["closed_through"]]
            if g["closed_through"] is not None
            else None,
            "target": g["target"],
        }
