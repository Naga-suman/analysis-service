"""Murphy, ch. 4: Basic Concepts of Trend, batch 2 (pp. 65-90).

* ``trendlines``: an up line along rising lows, a down line along falling
  peaks (p. 65). Two points draw a tentative line, a third touch makes it valid
  (p. 67). It counts more the longer it lasts and the more it is tested (p. 69).
  It breaks on a close beyond it by a price filter (3%) or for two closes in a
  row (pp. 71-72). After a break prices tend to travel the distance they had
  reached on the other side of the line (pp. 73-74). Fan principle: after a
  break a second, then a third line is drawn from the same origin; breaking the
  third is the reversal signal (pp. 74-76). Channel line: parallel to the
  trendline through the peaks; failing to reach it warns, clearing it shows
  acceleration, and a break of the trendline projects the channel's width
  (pp. 80-85).
* ``retracements``: how much of the last swing has been given back, against
  the 33%, 38%, 50%, 62% and 66% levels (pp. 85-87), with Edson Gould's 1/3 and
  2/3 speed resistance lines (pp. 87-89).

Lines are straight in log prices, so a 10% move has the same height at any
price (ch. 3, p. 39). Steepness is reported against the stock's volatility,
because the book's 45 degrees depends on how the chart is drawn (p. 76).

Left out: Gann and Fibonacci fan angles (p. 90), which also depend on chart
scale, and internal trendlines (p. 90), which the book calls subjective.
Accelerating trends that need ever steeper lines (pp. 77-79) are left to the
moving averages of chapter 9, as the book advises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_trend import _pivot, _stamp
from app.calculators.registry import register
from app.calculators.swings import DOWN, SETTLE, UP, Pivot, atr, find_swings

BreakRule = Literal["either", "price", "time", "both"]


class TrendlineParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(
        default=20, ge=2, le=500,
        description="Size of the swings whose lows and peaks anchor the lines (20 daily bars: "
        "intermediate trend).",
    )  # fmt: skip
    break_pct: float = Field(
        default=3.0, ge=0, le=20,
        description="Price filter: a close this far beyond the line breaks it (p. 71: 3% for "
        "long-term lines, about 1% for short-term ones).",
    )  # fmt: skip
    break_closes: int = Field(
        default=2,
        ge=1,
        le=10,
        description="Time filter: this many closes in a row beyond the line.",
    )
    break_rule: BreakRule = Field(
        default="either",
        description="Which filter must pass for a break: either, price, time, both.",
    )
    touch_atr: float = Field(
        default=1.0, gt=0, le=5, description="A low within this many ATRs of the line tests it."
    )
    reach_share: float = Field(
        default=0.8, gt=0, le=1,
        description="A rally ending below this share of the channel's width failed to reach it.",
    )  # fmt: skip
    atr_period: int = Field(default=14, ge=2, le=200)
    history: int = Field(default=500, ge=50, le=5000, description="Bars to read lines from.")


@dataclass(frozen=True)
class Point:
    """A pivot in the space lines are drawn in: log price, negated for down lines."""

    i: int
    v: float
    confirmed: int
    pivot: Pivot


@dataclass
class Line:
    number: int  # 1, 2, 3 in the fan
    origin: Point
    anchor: Point
    slope: float  # per bar
    touches: list[Point]
    excursion: float = 0.0  # furthest the price got from the line before a break
    channel: float | None = None  # distance to the parallel line through the peaks
    peak_positions: list[float] = field(default_factory=list)
    broken: dict[str, Any] | None = None

    def at(self, i: int) -> float:
        return self.origin.v + self.slope * (i - self.origin.i)


class LineTracker:
    """Replays the bars for one direction. Nothing it reports uses a later bar.

    Up lines run along the lows. Down lines are the same rules in mirrored
    prices (``-log``), so lower peaks become higher "lows".
    """

    def __init__(self, side: int, lows, highs, closes, troughs, peaks, tol, p: TrendlineParams):
        self.side, self.p = side, p
        self.lows, self.highs, self.closes, self.tol = lows, highs, closes, tol
        self.origin: Point | None = None
        self.line: Line | None = None
        self.events: list[dict[str, Any]] = []
        by_bar: dict[int, list[tuple[str, Point]]] = {}
        for kind, points in (("trough", troughs), ("peak", peaks)):
            for pt in points:
                by_bar.setdefault(pt.confirmed, []).append((kind, pt))
        for i in range(len(closes)):
            for kind, pt in sorted(by_bar.get(i, []), key=lambda e: e[1].i):
                self._trough(pt) if kind == "trough" else self._peak(pt)
            self._bar(i)

    def _new_line(self, number: int, anchor: Point) -> None:
        o = self.origin
        assert o is not None
        self.line = Line(number, o, anchor, (anchor.v - o.v) / (anchor.i - o.i), [o, anchor])
        for i in range(o.i, anchor.confirmed + 1):
            self.line.excursion = max(self.line.excursion, self.highs[i] - self.line.at(i))

    def _trough(self, t: Point) -> None:
        line = self.line
        if self.origin is None or t.v <= self.origin.v or t.i <= self.origin.i:
            self.origin, self.line = t, None  # a lower low: any line from the old origin is void
        elif line is None:
            self._new_line(1, t)
        elif line.broken:
            self._new_line(line.number + 1, t)  # the next, flatter line of the fan
        elif abs(t.v - line.at(t.i)) <= self.tol[t.i]:
            line.touches.append(t)

    def _peak(self, q: Point) -> None:
        line = self.line
        if line is None or line.broken or q.i <= line.origin.i:
            return
        distance = q.v - line.at(q.i)
        if line.channel is not None and line.channel > 0:
            line.peak_positions.append(distance / line.channel)
        line.channel = max(line.channel or 0.0, distance)

    def _bar(self, i: int) -> None:
        line = self.line
        if line is None or line.broken:
            return
        line.excursion = max(line.excursion, self.highs[i] - line.at(i))
        if i <= line.anchor.confirmed:
            return
        p = self.p
        level = line.at(i)
        price = self.closes[i] - level <= np.log1p(-p.break_pct / 100)
        start = max(line.anchor.confirmed + 1, i - p.break_closes + 1)
        run = i - start + 1 == p.break_closes and all(
            self.closes[j] < line.at(j) for j in range(start, i + 1)
        )
        broke = {"either": price or run, "price": price, "time": run, "both": price and run}
        if not (self.closes[i] < level and broke[p.break_rule]):
            return
        line.broken = {
            "i": i,
            "level": level,
            "target": level - line.excursion,
            "channel_target": level - line.channel if line.channel else None,
        }
        self.events.append({"kind": "break", "line": line} | line.broken)
        if line.number == 3:
            self.events.append({"kind": "fan_reversal", "line": line} | line.broken)
            self.origin, self.line = None, None


def _points(pivots: list[Pivot], sign: int) -> list[Point]:
    return [Point(p.i, sign * float(np.log(p.price)), p.confirmed, p) for p in pivots]


@register
class Trendlines(Calculator[TrendlineParams]):
    id = "trendlines"
    title = "Trendlines, fan and channel (Murphy ch. 4)"
    description = (
        "Active up and down trendlines: tentative or valid, touches, breaks with targets, "
        "fan-principle reversals and channel lines."
    )
    kind = "signal"
    Params = TrendlineParams

    def warmup(self, p: TrendlineParams) -> int:
        return p.history

    def min_bars(self, p: TrendlineParams) -> int:
        return SETTLE + p.swing_bars

    def compute(self, frame: pd.DataFrame, p: TrendlineParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        swings = find_swings(high, low, close, p.swing_bars)
        range_ = atr(high, low, close, p.atr_period)
        tol = p.touch_atr * range_ / close
        sigma = float(swings.threshold[-1] / np.sqrt(p.swing_bars))
        last = len(f) - 1
        price = float(close[-1])
        out: dict[str, Any] = {}
        for name, side in (("up", UP), ("down", DOWN)):
            s = 1 if side == UP else -1  # mirror for down lines
            lows, highs = (
                (np.log(low), np.log(high)) if side == UP else (-np.log(high), -np.log(low))
            )
            tracker = LineTracker(
                side, lows, highs, s * np.log(close),
                _points(swings.troughs() if side == UP else swings.peaks(), s),
                _points(swings.peaks() if side == UP else swings.troughs(), s),
                tol, p,
            )  # fmt: skip
            out[name] = self._describe(f, tracker, s, last, price, sigma, range_[-1])
        out["events_on_last_bar"] = [
            e for name in ("up", "down") for e in out[name]["events"] if e["ts"] == _stamp(f, last)
        ]
        return out | {"bars_used": len(f)}

    def _describe(self, f, tracker: LineTracker, s: int, last: int, price: float,
                  sigma: float, range_: float) -> dict[str, Any]:  # fmt: skip
        line = tracker.line

        def to_price(v: float) -> float:
            return float(np.exp(s * v))

        def event(e: dict[str, Any]) -> dict[str, Any]:
            ln: Line = e["line"]
            return {
                "ts": _stamp(f, e["i"]),
                "type": e["kind"],
                "line_number": ln.number,
                "close": float(f["close"].iloc[e["i"]]),
                "line_value": to_price(e["level"]),
                "target": to_price(e["target"]),
                "channel_target": to_price(e["channel_target"]) if e["channel_target"] else None,
                "touches": len(ln.touches),
            }

        events = [event(e) for e in tracker.events][-5:]
        base = {"status": "none", "line_number": 0, "events": events}
        if line is None:
            return base
        level = line.at(last)
        status = "broken" if line.broken else "valid" if len(line.touches) >= 3 else "tentative"
        channel = None
        if line.channel and line.channel > 0:
            position = (s * np.log(price) - level) / line.channel
            channel = {
                "value": to_price(level + line.channel),
                "width_pct": float(np.expm1(line.channel) * 100),
                "position": float(position),
                "failed_to_reach": bool(
                    line.peak_positions and line.peak_positions[-1] < tracker.p.reach_share
                ),
                "cleared": bool(position > 1),
            }
        return base | {
            "status": status,
            "line_number": line.number,
            "origin": _pivot(f, line.origin.pivot),
            "anchor": _pivot(f, line.anchor.pivot),
            "touches": len(line.touches),
            "age_bars": last - line.origin.i,
            "value": to_price(level),
            "distance_pct": float((price / to_price(level) - 1) * 100),
            "distance_atr": float((price - to_price(level)) / range_) if range_ > 0 else None,
            "slope_pct_per_bar": float(np.expm1(s * line.slope) * 100),
            "slope_vs_volatility": float(line.slope / sigma) if sigma > 0 else None,
            "channel": channel,
        }


# -- retracements --------------------------------------------------------------

LEVELS = {"33%": 1 / 3, "38%": 0.382, "50%": 0.5, "62%": 0.618, "66%": 2 / 3}


class RetracementParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(
        default=20,
        ge=2,
        le=500,
        description="Size of the swing measured (20 daily bars: intermediate).",
    )
    history: int = Field(default=500, ge=50, le=5000)


@register
class Retracements(Calculator[RetracementParams]):
    id = "retracements"
    title = "Percentage retracements and speed lines (Murphy ch. 4)"
    description = (
        "How much of the last swing has been given back, the 33/38/50/62/66% levels, "
        "and the 1/3 and 2/3 speed resistance lines."
    )
    kind = "signal"
    Params = RetracementParams

    def warmup(self, p: RetracementParams) -> int:
        return p.history

    def min_bars(self, p: RetracementParams) -> int:
        return SETTLE + p.swing_bars

    def compute(self, frame: pd.DataFrame, p: RetracementParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        swings = find_swings(high, low, close, p.swing_bars)
        if len(swings.pivots) < 2:
            return {"move": None, "bars_used": len(f)}
        start, end = swings.pivots[-2], swings.pivots[-1]
        direction = UP if end.side == UP else DOWN
        size = end.price - start.price  # signed, arithmetic as in the book's 100 -> 200 example
        price = float(close[-1])
        last = len(f) - 1

        def share(level: float) -> float:
            return float((end.price - level) / size)

        retraced = share(price)
        deepest = swings.extreme.price if swings.extreme and swings.leg == -direction else price
        if retraced < 1 / 3:
            zone = "shallow"
        elif retraced <= 0.382:
            zone = "minimum_zone"  # 33-38%: the usual first stop (p. 86)
        elif retraced < 0.618:
            zone = "middle"  # around 50%
        elif retraced <= 2 / 3:
            zone = "maximum_zone"  # 62-66%: the last place a correction should hold
        elif retraced < 1:
            zone = "deep"  # beyond 2/3: a reversal is more likely than a correction (p. 86)
        else:
            zone = "reversed"

        # Speed lines run from the start of the move through 1/3 and 2/3 of its height,
        # measured at the extreme's bar (pp. 87-88).
        def speed(fraction: float) -> dict[str, Any]:
            value = start.price + fraction * size * (last - start.i) / (end.i - start.i)
            return {"value": float(value), "broken": bool((price - value) * direction < 0)}

        return {
            "move": {
                "direction": direction,
                "start": _pivot(f, start),
                "end": _pivot(f, end),
                "size_pct": float(size / start.price * 100),
            },
            "retraced": retraced,
            "deepest_retraced": share(deepest),
            "zone": zone,
            "levels": {k: float(end.price - r * size) for k, r in LEVELS.items()},
            "speed_lines": {"two_thirds": speed(2 / 3), "one_third": speed(1 / 3)},
            "bars_used": len(f),
        }
