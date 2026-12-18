"""Murphy, ch. 6: Continuation Patterns (pp. 129-156), batch 1.

``continuation_patterns`` finds the two-line consolidations: triangles
(symmetrical, ascending, descending; pp. 130-140), the broadening formation
(pp. 140-141), wedges (pp. 146-148) and rectangles (pp. 147-151).

A pattern needs four or more turning points (p. 132): two or more confirmed
peaks for the upper line and two or more troughs for the lower one, fitted in
log prices. The two slopes, judged against the pattern's height rather than
fixed angles, give its type:

* converging, upper falling and lower rising: symmetrical triangle
* converging, upper flat and lower rising: ascending triangle (bullish wherever it is)
* converging, upper falling and lower flat: descending triangle (bearish)
* converging, both rising: rising wedge (bearish); both falling: falling wedge (bullish)
* parallel and flat: rectangle
* diverging: broadening formation (usually bearish, at tops)

The symmetrical triangle and the rectangle have no bias of their own: they
follow the prior trend, taken as the move into the pattern's first point.

A pattern is formed once its points are confirmed and grows while new swings
stay inside it. It completes on a close through either line passing the price
or the time filter (p. 133), after which the broken line is watched for a
return move and for failure (a close back inside), and the base height
projected from the breakout gives the minimum target (pp. 135, 138, 151). For
triangles the position of the breakout along the base-to-apex width is
reported: it should come between two-thirds and three-quarters (p. 133).

Batch 3: ``measured_move`` (pp. 151-153). A move A to B, a correction B to C
giving back a third to a half of it, and the next leg C to D tends to repeat
A to B: D = C + (B - A), with A to B's duration as the time estimate. The
continuation head and shoulders (p. 153) is the ``context`` field of
``reversal_patterns``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num, _relative
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register
from app.calculators.swings import DOWN, SETTLE, UP, Pivot, atr, find_swings

BIAS = {
    "symmetrical_triangle": 0,
    "ascending_triangle": UP,
    "descending_triangle": DOWN,
    "rising_wedge": DOWN,
    "falling_wedge": UP,
    "rectangle": 0,
    "broadening": DOWN,
}
FLAT_UPPER = {"ascending_triangle", "rectangle"}
FLAT_LOWER = {"descending_triangle", "rectangle"}
EVENTS = (
    ("formed", "formed_ts"),
    ("breakout", "signal_ts"),
    ("return_move", "return_move_ts"),
    ("failed", "failed_ts"),
    ("target_reached", "target_reached_ts"),
    ("expired", "expired_ts"),
)
TRIANGLES = {"symmetrical_triangle", "ascending_triangle", "descending_triangle"}


class ContinuationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(
        default=7, ge=2, le=200,
        description="Size of the swings inside the pattern (7 daily bars suits the book's "
        "one-to-three-month triangles).",
    )  # fmt: skip
    max_points: int = Field(
        default=6,
        ge=4,
        le=12,
        description="Most turning points a pattern starts from (p. 132: often six).",
    )
    flat_share: float = Field(
        default=0.25, ge=0, le=1,
        description="A line is flat when it moves less than this share of the pattern's "
        "height over the pattern's width.",
    )  # fmt: skip
    converge_share: float = Field(
        default=0.25, ge=0, le=0.9,
        description="Lines converge (or diverge) when the height changes by more than this share.",
    )  # fmt: skip
    touch_atr: float = Field(
        default=1.0, gt=0, le=5,
        description="Closes may stray this many ATRs beyond a line inside the pattern, and a "
        "point this far from its fitted line still counts as a touch.",
    )  # fmt: skip
    break_pct: float = Field(
        default=1.0, ge=0, le=20, description="Price filter for a breakout close."
    )
    break_closes: int = Field(
        default=2, ge=1, le=10, description="Time filter: closes in a row outside."
    )
    break_atr: float = Field(
        default=0.25, ge=0, le=5,
        description="For the time filter, each close must be this many ATRs outside: a close "
        "just through a line is a touch, not a breakout.",
    )  # fmt: skip
    max_width: int = Field(
        default=120,
        ge=10,
        le=2000,
        description="A pattern older than this many bars without a breakout expires.",
    )
    prior_bars: int = Field(
        default=60, ge=5, le=2000, description="Bars searched for the move into the pattern."
    )
    breakout_volume: float = Field(
        default=1.5,
        gt=0,
        le=20,
        description="An upside breakout should have this much relative volume.",
    )
    average_bars: int = Field(default=20, ge=2, le=500)
    lookback: int = Field(default=250, ge=1, le=5000, description="Bars to list patterns from.")
    history: int = Field(default=750, ge=60, le=5000)


@dataclass
class Fit:
    kind: str
    start: int  # bar of the first point
    points: list[Pivot]
    upper: tuple[float, float]  # (value at start, slope per bar), log prices
    lower: tuple[float, float]
    events: dict[str, int] = field(default_factory=dict)
    breakout: int = 0  # direction once broken

    def up(self, i: float) -> float:
        return self.upper[0] + self.upper[1] * (i - self.start)

    def low(self, i: float) -> float:
        return self.lower[0] + self.lower[1] * (i - self.start)


def _line(points: list[Pivot], start: int) -> tuple[float, float]:
    x = np.array([p.i - start for p in points], dtype=float)
    y = np.log([p.price for p in points])
    slope, value = np.polyfit(x, y, 1)
    return float(value), float(slope)


def _classify(upper, lower, width: int, p: ContinuationParams) -> str | None:
    h0 = upper[0] - lower[0]
    h1 = h0 + (upper[1] - lower[1]) * width
    if h0 <= 0 or h1 <= 0:
        return None
    du, dl = upper[1] * width, lower[1] * width
    flat = p.flat_share * h0

    def way(d: float) -> int:
        return 0 if abs(d) <= flat else int(np.sign(d))

    u, lo = way(du), way(dl)
    if h1 < h0 * (1 - p.converge_share):
        if u == DOWN and lo == UP:
            return "symmetrical_triangle"
        if u == 0 and lo == UP:
            return "ascending_triangle"
        if u == DOWN and lo == 0:
            return "descending_triangle"
        if u == UP and lo == UP:
            return "rising_wedge"
        if u == DOWN and lo == DOWN:
            return "falling_wedge"
        return None
    if h1 > h0 * (1 + p.converge_share):
        return "broadening" if u >= 0 and lo <= 0 else None
    return "rectangle" if u == 0 and lo == 0 else None


@register
class ContinuationPatterns(Calculator[ContinuationParams]):
    id = "continuation_patterns"
    title = "Triangles, wedges, rectangles, broadening (Murphy ch. 6)"
    description = (
        "Two-line consolidations from confirmed swings: type and bias, breakout with filters, "
        "triangle apex timing, volume, return move, failure and measured target."
    )
    kind = "pattern"
    Params = ContinuationParams

    def warmup(self, p: ContinuationParams) -> int:
        return p.history

    def min_bars(self, p: ContinuationParams) -> int:
        return SETTLE + 4 * p.swing_bars

    def compute(self, frame: pd.DataFrame, p: ContinuationParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        volume = np.nan_to_num(f["volume"].to_numpy(dtype=float))
        n = len(f)
        lc = np.log(close)
        swings = find_swings(high, low, close, p.swing_bars)
        range_ = atr(high, low, close) / close
        tol = p.touch_atr * range_
        by_confirm: dict[int, list[Pivot]] = {}
        for q in swings.pivots:
            by_confirm.setdefault(q.confirmed, []).append(q)

        cut = np.log1p(p.break_pct / 100)
        known: list[Pivot] = []
        found: list[Fit] = []
        free_from = 0
        active: Fit | None = None

        def outside(fit: Fit, j: int, margin: float = 0.0) -> int:
            """+1 / -1 when the close at ``j`` is above / below the pattern by ``margin``."""
            if lc[j] > fit.up(j) + margin:
                return UP
            if lc[j] < fit.low(j) - margin:
                return DOWN
            return 0

        def broke(fit: Fit, j: int) -> int:
            side = outside(fit, j)
            if not side:
                return 0
            edge = fit.up(j) if side == UP else fit.low(j)
            if side * (lc[j] - edge) >= cut:
                return side
            first = j - p.break_closes + 1
            run = range(first, j + 1)
            margin = p.break_atr * range_
            if first > fit.points[-1].i and all(outside(fit, k, margin[k]) == side for k in run):
                return side
            return 0

        def fit_from(points: list[Pivot], t: int) -> Fit | None:
            peaks = [q for q in points if q.side == UP]
            troughs = [q for q in points if q.side == DOWN]
            if len(peaks) < 2 or len(troughs) < 2:
                return None
            start = points[0].i
            if start < free_from:
                return None  # it would reuse the points of a pattern that already broke out
            # A consolidation starts at the extreme of the move before it (p. 132): a peak
            # after a rise, a trough after a fall.
            if np.sign(lc[start] - lc[max(0, start - p.prior_bars)]) != points[0].side:
                return None
            upper, lower = _line(peaks, start), _line(troughs, start)
            width = points[-1].i - start
            kind = _classify(upper, lower, width, p)
            if kind is None:
                return None
            if kind == "broadening" and len(points) < 5:
                return None  # p. 141: three widening peaks and two troughs, or the mirror
            # A flat line is horizontal (pp. 136, 138, 147): a small tilt from noise would
            # otherwise carry it away from the level the market keeps testing.
            if kind in FLAT_UPPER:
                upper = (float(np.mean(np.log([q.price for q in peaks]))), 0.0)
            if kind in FLAT_LOWER:
                lower = (float(np.mean(np.log([q.price for q in troughs]))), 0.0)
            fit = Fit(kind, start, list(points), upper, lower)
            for q in points:  # every point must touch its line
                line = fit.up(q.i) if q.side == UP else fit.low(q.i)
                if abs(np.log(q.price) - line) > tol[q.i]:
                    return None
            span = range(start, points[-1].i + 1)  # later bars are checked for a breakout
            if any(lc[j] > fit.up(j) + tol[j] or lc[j] < fit.low(j) - tol[j] for j in span):
                return None
            return fit

        for t in range(n):
            if active is not None:
                side = broke(active, t)
                if side:
                    active.events["breakout"] = active.events["signal"] = t
                    active.breakout = side
                    free_from = t
                    active = None
                elif t - active.start > p.max_width:
                    active.events["expired"] = t
                    active = None
            for q in by_confirm.get(t, []):
                known.append(q)
                if active is not None:
                    grown = fit_from(known[known.index(active.points[0]) :], t)
                    if grown is not None and grown.kind == active.kind:
                        grown.events = active.events
                        found[found.index(active)] = grown
                        active = grown
                        continue
                    if grown is not None:  # it changed shape: a new pattern
                        active.events["reshaped"] = t
                    else:
                        continue  # the new swing does not fit; keep the pattern as it is
                for size in range(min(p.max_points, len(known)), 3, -1):
                    fit = fit_from(known[-size:], t)
                    if fit is not None:
                        fit.events["formed"] = t
                        found.append(fit)
                        active = fit
                        # The last point is confirmed only once prices have moved away from it:
                        # they may already have broken out by then.
                        for j in range(fit.points[-1].i + 1, t + 1):
                            side = broke(fit, j)
                            if side:
                                fit.events["breakout"], fit.events["signal"] = j, t
                                fit.breakout, free_from, active = side, j, None
                                break
                        break
        rel_volume = _relative(volume, p.average_bars) if volume.sum() > 0 else np.full(n, np.nan)
        out = [
            self._describe(f, fit, lc, high, low, volume, rel_volume, tol, swings.pivots, p)
            for fit in found
            if fit.events["formed"] >= n - p.lookback
        ]
        last = _stamp(f, n - 1)
        events = [
            {"type": kind, "pattern": x["type"], "direction": x["breakout"] or x["bias"]}
            for x in out
            for kind, key in EVENTS
            if x[key] == last
        ]
        return {
            "patterns": out,
            "active": next((x for x in reversed(out) if x["status"] == "forming"), None),
            "events_on_last_bar": events,
            "bars_used": n,
        }

    @staticmethod
    def _describe(f, fit: Fit, lc, high, low, volume, rel_volume, tol, pivots, p) -> dict[str, Any]:
        n = len(f)
        ev = fit.events
        start, first = fit.start, fit.points[0]
        prior = first.side  # a peak after a rise, or a trough after a fall
        before = slice(max(0, start - p.prior_bars), start + 1)
        origin = float(low[before].min() if prior == UP else high[before].max())
        bias = BIAS[fit.kind] or prior
        height = float(np.exp(fit.up(start)) - np.exp(fit.low(start)))  # the base
        status = "forming"
        target = parallel = None
        position = apex_ts = None
        if fit.upper[1] != fit.lower[1]:
            apex = start + (fit.lower[0] - fit.upper[0]) / (fit.upper[1] - fit.lower[1])
            if apex > start and fit.kind in TRIANGLES | {"rising_wedge", "falling_wedge"}:
                at = ev.get("breakout", n - 1)
                position = (at - start) / (apex - start)
                apex_ts = _stamp(f, int(round(apex))) if round(apex) < n else None
        if "breakout" in ev:
            b, side = ev["breakout"], fit.breakout
            status = "breakout_up" if side == UP else "breakout_down"
            edge = fit.up if side == UP else fit.low
            if fit.kind == "broadening":
                height = float(np.exp(fit.up(b)) - np.exp(fit.low(b)))
            level = float(np.exp(edge(b)))
            target = level + side * height
            # Follow the broken line: return move, failure, target.
            for j in range(b + 1, n):
                line = edge(j)
                if (
                    "return_move" not in ev
                    and side * (np.log(low[j] if side == UP else high[j]) - line) <= tol[j]
                ):
                    ev["return_move"] = j
                if (
                    "target_reached" not in ev
                    and side * ((high[j] if side == UP else low[j]) - target) >= 0
                ):
                    ev["target_reached"] = j
                if side * (lc[j] - line) < -np.log1p(p.break_pct / 100):
                    ev["failed"] = j
                    status = "failed"
                    break
            if (
                fit.kind == "symmetrical_triangle"
            ):  # p. 135: from the base, parallel to the other line
                other = fit.lower if side == UP else fit.upper
                base = fit.up(start) if side == UP else fit.low(start)
                parallel = float(np.exp(base + other[1] * (n - 1 - start)))
        elif "expired" in ev:
            status = "expired"
        elif "reshaped" in ev:
            status = "reshaped"  # a new swing turned it into another pattern
        end = ev.get("breakout", ev.get("expired", ev.get("reshaped", n)))
        inside = slice(start, end)
        before_vol = volume[max(0, start - (end - start)) : start]
        seg = volume[inside]
        up_bars = np.diff(lc, prepend=lc[0])[inside] > 0
        up_vol = float(seg[up_bars].mean()) if up_bars.any() else None
        down_vol = float(seg[~up_bars].mean()) if (~up_bars).any() else None
        contraction = None
        if len(seg) and before_vol.size and before_vol.mean() > 0:
            contraction = float(seg.mean() / before_vol.mean())
        rel_break = _num(float(rel_volume[ev["breakout"]])) if "breakout" in ev else None
        confirms = None
        if rel_break is not None:
            need = p.breakout_volume if fit.breakout == UP else 1.0
            confirms = bool(rel_break >= need)

        def ts(name: str) -> str | None:
            return _stamp(f, ev[name]) if name in ev else None

        now = min(n - 1, ev.get("breakout", n - 1))
        return {
            "type": fit.kind,
            "bias": int(bias),
            "status": status,
            "breakout": int(fit.breakout),
            "with_bias": bool(fit.breakout == bias) if fit.breakout else None,
            "points": [
                {
                    "type": "peak" if q.side == UP else "trough",
                    "ts": _stamp(f, q.i),
                    "price": q.price,
                }
                for q in fit.points
            ],
            "upper": float(np.exp(fit.up(n - 1))),
            "lower": float(np.exp(fit.low(n - 1))),
            "upper_slope_pct_per_bar": float(np.expm1(fit.upper[1]) * 100),
            "lower_slope_pct_per_bar": float(np.expm1(fit.lower[1]) * 100),
            "height": height,
            "height_pct": float(height / np.exp(fit.low(start)) * 100),
            "width_bars": int(now - start),
            "apex_position": _num(position) if position is not None else None,
            "apex_ts": apex_ts,
            "in_breakout_zone": None if position is None else bool(2 / 3 <= position <= 0.75),
            "late": None if position is None else bool(position > 0.75),
            "prior_direction": int(prior),
            "prior_move_pct": float(abs(first.price / origin - 1) * 100),
            "volume_contraction": _num(contraction) if contraction is not None else None,
            "volume_leans": None
            if up_vol is None or down_vol is None
            else ("up" if up_vol > down_vol else "down"),
            "breakout_relative_volume": rel_break,
            "volume_confirms": confirms,
            "target": float(target) if target is not None and target > 0 else None,
            "parallel_target": parallel,
            "formed_ts": ts("formed"),
            "breakout_ts": ts("breakout"),
            "signal_ts": ts(
                "signal"
            ),  # when the breakout was known: later if the pattern formed late
            "return_move_ts": ts("return_move"),
            "target_reached_ts": ts("target_reached"),
            "failed_ts": ts("failed"),
            "expired_ts": ts("expired"),
        }


class MeasuredMoveParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(default=20, ge=2, le=500, description="Size of the swings A-B, B-C.")
    min_retrace: float = Field(
        default=1 / 3, ge=0, lt=1, description="Least share of A-B that B-C gives back."
    )
    max_retrace: float = Field(
        default=0.5, gt=0, le=1, description="Most share of A-B that B-C gives back."
    )
    tolerance: float = Field(
        default=0.05,
        ge=0,
        le=0.3,
        description="Slack around the retracement zone, as a share of A-B.",
    )
    lookback: int = Field(
        default=250, ge=1, le=5000, description="Bars to list setups from (by point C)."
    )
    history: int = Field(default=750, ge=60, le=5000)


@register
class MeasuredMove(Calculator[MeasuredMoveParams]):
    id = "measured_move"
    title = "Measured move / swing measurement (Murphy ch. 6)"
    description = (
        "A-B, a one-third to one-half correction B-C, then the target D = C + (A to B), with "
        "a time estimate; followed to resumption, target, stall or invalidation."
    )
    kind = "signal"
    Params = MeasuredMoveParams

    def warmup(self, p: MeasuredMoveParams) -> int:
        return p.history

    def min_bars(self, p: MeasuredMoveParams) -> int:
        return SETTLE + 3 * p.swing_bars

    def compute(self, frame: pd.DataFrame, p: MeasuredMoveParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        n = len(f)
        pivots = find_swings(high, low, close, p.swing_bars).pivots
        setups = []
        for k in range(len(pivots) - 2):
            a, b, c = pivots[k : k + 3]
            if c.confirmed < n - p.lookback:
                continue
            leg = b.price - a.price
            retrace = (b.price - c.price) / leg
            if not p.min_retrace - p.tolerance <= retrace <= p.max_retrace + p.tolerance:
                continue
            ends = [q.confirmed for q in pivots[k + 3 : k + 5]] + [n, n]
            setups.append(self._follow(f, a, b, c, ends[:2], retrace, high, low, close, p))
        last = _stamp(f, n - 1)
        events = [
            {"type": kind, "direction": x["direction"]}
            for x in setups
            for kind in ("formed", "resumed", "target_reached", "stalled", "invalidated")
            if x[f"{kind}_ts"] == last
        ]
        return {
            "setups": setups,
            "active": next(
                (x for x in reversed(setups) if x["status"] in ("waiting", "resumed")), None
            ),
            "events_on_last_bar": events,
            "bars_used": n,
        }

    @staticmethod
    def _follow(
        f, a: Pivot, b: Pivot, c: Pivot, ends, retrace, high, low, close, p
    ) -> dict[str, Any]:
        n = len(f)
        s = a.side * -1  # A is a trough for an up move
        target = c.price + (b.price - a.price)
        ev: dict[str, int] = {"formed": c.confirmed}
        stall_at, watch_until = ends  # the next two swings: D's turn, and the one after
        for j in range(c.confirmed, min(n, watch_until)):
            if s * (close[j] - c.price) < 0:
                ev["invalidated"] = j  # also after a stall, until the next swing
                break
            if j >= stall_at:
                ev.setdefault("stalled", j)  # the C-D leg turned before the target
                continue
            if "resumed" not in ev and s * (close[j] - b.price) > 0:
                ev["resumed"] = j
            if s * ((high[j] if s == UP else low[j]) - target) >= 0:
                ev["target_reached"] = j
                break
        status = (
            "target_reached" if "target_reached" in ev
            else "invalidated" if "invalidated" in ev
            else "stalled" if "stalled" in ev
            else "resumed" if "resumed" in ev else "waiting"
        )  # fmt: skip
        end = min(ev.get(k, n - 1) for k in ("target_reached", "stalled", "invalidated"))
        reach = (
            (high[c.i : end + 1].max() if s == UP else low[c.i : end + 1].min())
            if end >= c.i
            else c.price
        )
        ab_bars = b.i - a.i
        cd_bars = end - c.i

        def ts(name: str) -> str | None:
            return _stamp(f, ev[name]) if name in ev else None

        def point(q: Pivot) -> dict[str, Any]:
            return {"ts": _stamp(f, q.i), "price": q.price}

        return {
            "direction": int(s),
            "status": status,
            "a": point(a),
            "b": point(b),
            "c": point(c),
            "retrace": float(retrace),
            "in_zone": bool(p.min_retrace <= retrace <= p.max_retrace),
            "target": float(target) if target > 0 else None,
            "target_pct_based": float(c.price * b.price / a.price),  # the same move in percent
            "time_target_ts": _stamp(f, c.i + ab_bars) if c.i + ab_bars < n else None,
            "time_target_bars": int(ab_bars),
            "progress": _num(float((reach - c.price) / (target - c.price))),
            "ab_slope_pct_per_bar": float((b.price / a.price - 1) * 100 / max(ab_bars, 1)),
            "cd_slope_pct_per_bar": _num(float((reach / c.price - 1) * 100 / cd_bars))
            if cd_bars > 0
            else None,
            "formed_ts": ts("formed"),
            "resumed_ts": ts("resumed"),
            "target_reached_ts": ts("target_reached"),
            "stalled_ts": ts("stalled"),
            "invalidated_ts": ts("invalidated"),
        }
