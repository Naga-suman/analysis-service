"""Murphy, ch. 13: Elliott Wave Theory (pp. 319-342).

* ``elliott_waves``: wave counts on confirmed swings, checked against the hard
  rules (wave 2 never beyond the start of wave 1, wave 3 never the shortest,
  wave 4 never into wave 1's range, p. 341) and scored on the guidelines
  (one extended wave and the other two about equal, wave 3 at least 1.618
  wave 1, alternation of waves 2 and 4, Fibonacci retracements, the 2-4
  channel). Several counts are kept and ranked, because counts are subjective
  and a count is only a working hypothesis (p. 342). Each says which wave is
  in progress, the price that would invalidate it, and the book's targets
  (pp. 335-336). After a completed five, the correction is named zig-zag,
  flat or irregular flat, with wave C targets, and the previous fourth wave
  as support (p. 334).
* ``fibonacci_targets``: price projections of the last swing (0.618, 1,
  1.618, 2.618) and Fibonacci time targets, 13, 21, 34, 55, 89... bars from
  recent tops and bottoms, with clusters where several fall together
  (p. 338). Percentage retracements are ``retracements`` (ch. 4).

Not checked: that impulse waves subdivide into fives and corrections into
threes on a smaller degree; run again with a smaller ``swing_bars`` to look.
Wave theory was meant for stock averages and fits single stocks less well
(p. 340).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register
from app.calculators.swings import UP, Pivot, find_swings

PHI = 1.618
WAVE_NAMES = ["1", "2", "3", "4", "5", "A", "B", "C"]


class ElliottParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(default=10, ge=2, le=200, description="Swing size: the wave degree.")
    allow_overlap: bool = Field(
        default=False, description="Let wave 4 enter wave 1's range (futures, p. 340)."
    )
    equal_band: float = Field(
        default=0.25, gt=0, le=1, description="'About equal': within this share."
    )
    max_counts: int = Field(default=3, ge=1, le=20)
    history: int = Field(default=1000, ge=100, le=20_000)


def _len(a: Pivot, b: Pivot) -> float:
    return abs(b.price - a.price)


def _near(x: float, y: float, band: float) -> bool:
    return y > 0 and abs(x / y - 1) <= band


def _impulse_checks(
    pts: list[Pivot], d: int, p: ElliottParams
) -> tuple[list[str], dict[str, bool]]:
    """Broken rules and guideline results for the waves present in ``pts`` (p0 onwards)."""
    broken: list[str] = []
    guide: dict[str, bool] = {}
    w = [_len(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]  # w[0] is wave 1
    if len(pts) >= 3 and d * (pts[2].price - pts[0].price) <= 0:
        broken.append("wave 2 went beyond the start of wave 1")
    if len(pts) >= 4 and d * (pts[3].price - pts[1].price) <= 0:
        broken.append("wave 3 did not go beyond wave 1")
    if len(pts) >= 5 and not p.allow_overlap and d * (pts[4].price - pts[1].price) <= 0:
        broken.append("wave 4 entered wave 1's range")
    if len(pts) >= 6 and w[2] < w[0] and w[2] < w[4]:
        broken.append("wave 3 is the shortest")
    if len(pts) >= 3:
        r2 = w[1] / w[0] if w[0] else np.nan
        guide["wave 2 retraced 38-79% of wave 1"] = bool(0.382 <= r2 <= 0.786)
    if len(pts) >= 4:
        guide["wave 3 at least 1.618 x wave 1"] = w[2] >= PHI * w[0] * (1 - p.equal_band / 2)
    if len(pts) >= 5:
        r2, r4 = w[1] / w[0], w[3] / w[2] if w[2] else np.nan
        t2, t4 = pts[2].i - pts[1].i, pts[4].i - pts[3].i
        guide["alternation of waves 2 and 4"] = bool(
            abs(r2 - r4) >= 0.2 or max(t2, t4) >= 1.5 * max(1, min(t2, t4))
        )
        guide["wave 4 retraced 24-50% of wave 3"] = bool(0.236 <= r4 <= 0.5)
    if len(pts) >= 6:
        imp = sorted([w[0], w[2], w[4]], reverse=True)
        guide["one wave extended (1.618 x the next)"] = imp[0] >= PHI * imp[1] * (
            1 - p.equal_band / 2
        )
        ext = int(np.argmax([w[0], w[2], w[4]]))
        others = [x for k, x in enumerate([w[0], w[2], w[4]]) if k != ext]
        guide["the other two about equal"] = _near(others[0], others[1], p.equal_band)
        # Channel through 2 and 4, parallel through 3 (p. 332): wave 5 ends near it.
        a, b, c = pts[2], pts[4], pts[3]
        slope = (b.price - a.price) / max(1, b.i - a.i)
        line5 = c.price + slope * (pts[5].i - c.i)
        guide["wave 5 ends near the channel line"] = abs(pts[5].price - line5) <= 0.25 * w[4]
    return broken, guide


@register
class ElliottWaves(Calculator[ElliottParams]):
    id = "elliott_waves"
    title = "Elliott wave counts, rule-checked and ranked (Murphy ch. 13)"
    description = (
        "Possible wave counts on confirmed swings: which wave is in progress, which hard "
        "rules hold, how well the guidelines fit, the invalidation price and the Fibonacci "
        "targets; corrections named zig-zag, flat or irregular."
    )
    kind = "pattern"
    Params = ElliottParams

    def warmup(self, p: ElliottParams) -> int:
        return p.history

    def min_bars(self, p: ElliottParams) -> int:
        return 40

    def compute(self, frame: pd.DataFrame, p: ElliottParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        sw = find_swings(high, low, close, p.swing_bars)
        P = sw.pivots
        counts = []
        for s in range(len(P)):
            done = len(P) - 1 - s  # waves completed from P[s]
            if done < 2 or done > 7:
                continue
            d = UP if P[s].side != UP else -1  # a trough starts an up impulse
            pts = P[s : s + 6]
            seg = P[s:]
            # The start must be the extreme of the count so far (for an up count, its low).
            span = seg[: min(len(seg), 6)]
            if any(d * (q.price - P[s].price) < 0 for q in span):
                continue
            broken, guide = _impulse_checks(pts, d, p)
            if broken:
                continue
            count = self._describe(f, seg, d, done, guide, close[-1], p)
            if count is not None:
                counts.append(count)
        counts.sort(key=lambda c: (-c["score"], c["start_ts"]))
        return {
            "swing_bars": p.swing_bars,
            "pivots": len(P),
            "counts": counts[: p.max_counts],
            "best": counts[0]["in_progress"] if counts else None,
        }

    def _describe(self, f, seg, d, done, guide, last, p) -> dict[str, Any] | None:
        waves = [
            {"wave": WAVE_NAMES[k], "from_ts": _stamp(f, seg[k].i),
             "to_ts": _stamp(f, seg[k + 1].i),
             "from": seg[k].price, "to": seg[k + 1].price}
            for k in range(done)
        ]  # fmt: skip
        in_progress = WAVE_NAMES[done]
        p0 = seg[0].price
        w1 = _len(seg[0], seg[1])
        targets: dict[str, float] = {}
        invalid_if = None  # price that would break the count
        notes: list[str] = []
        if in_progress == "3":
            targets["wave 3 minimum (2 + 1.618 x wave 1)"] = seg[2].price + d * PHI * w1
            targets["wave 3 (2 + 2.618 x wave 1)"] = seg[2].price + d * 2.618 * w1
            invalid_if = p0
        elif in_progress == "4":
            w3 = _len(seg[2], seg[3])
            for r in (0.236, 0.382, 0.5):
                targets[f"wave 4 at {r:.1%} of wave 3"] = seg[3].price - d * r * w3
            invalid_if = seg[1].price if not p.allow_overlap else None
        elif in_progress == "5":
            w3 = _len(seg[2], seg[3])
            targets["wave 5 = wave 1"] = seg[4].price + d * w1
            targets["wave 5 = 0.618 x (wave 1 to 3)"] = seg[4].price + d * 0.618 * abs(
                seg[3].price - p0
            )
            targets["wave 5 minimum (1 x 3.236 from wave 1 start)"] = p0 + d * 3.236 * w1
            targets["wave 5 maximum (1 x 3.236 from wave 1 end)"] = seg[1].price + d * 3.236 * w1
            if _near(w1, w3, p.equal_band):
                targets["extended 5 (1.618 x wave 1 to 3, from 4)"] = seg[4].price + d * PHI * abs(
                    seg[3].price - p0
                )
            if w3 < w1:
                notes.append("wave 3 shorter than wave 1: wave 5 cannot be longer than wave 3")
                targets["wave 5 cap (wave 3 length)"] = seg[4].price + d * w3
            invalid_if = seg[1].price if not p.allow_overlap else seg[4].price
        else:
            top = seg[5].price
            move = abs(top - p0)
            for r in (0.382, 0.5, 0.618):
                targets[f"correction to {r:.1%} of the five waves"] = top - d * r * move
            targets["previous fourth wave (support)"] = seg[4].price
            if done >= 7:
                a = _len(seg[5], seg[6])
                b_ret = _len(seg[6], seg[7]) / a if a else 0
                if b_ret > 1.0:
                    kind, mult = "irregular_flat", PHI
                elif b_ret >= 0.9:
                    kind, mult = "flat", 1.0
                else:
                    kind, mult = "zigzag", 1.0
                notes.append(f"correction looks like a {kind} (B retraced {b_ret:.0%} of A)")
                targets[f"wave C = {mult:g} x wave A"] = seg[7].price - d * mult * a
                targets["wave C = 0.618 x wave A"] = seg[7].price - d * 0.618 * a
            if done == 5:
                invalid_if = top  # during wave A only: beyond it, the fifth was not over
            # Wave B may exceed the top in an irregular flat (p. 326): no limit then.
        # Out of all eight guidelines: a young count has fewer checked, so it ranks lower.
        score = sum(guide.values()) / 8
        # Prices since the last pivot may already have broken the count.
        if invalid_if is not None:
            since_hi = float(f["high"].iloc[seg[-1].i :].max())
            since_lo = (
                float(f["low"].iloc[seg[-1].i + 1 :].min()) if seg[-1].i + 1 < len(f) else None
            )
            if in_progress in ("A", "B", "C"):
                broken = (
                    (since_hi > invalid_if)
                    if d > 0
                    else (since_lo is not None and since_lo < invalid_if)
                )
            else:
                lo_or_hi = (
                    since_lo
                    if d > 0
                    else float(np.max(f["high"].to_numpy()[seg[-1].i + 1 :], initial=-np.inf))
                )
                broken = lo_or_hi is not None and d * (lo_or_hi - invalid_if) < 0
            if broken:
                return None
        return {
            "direction": int(d),
            "start_ts": _stamp(f, seg[0].i),
            "in_progress": in_progress,
            "waves": waves,
            "score": round(score, 3),
            "guidelines_checked": len(guide),
            "guidelines": guide,
            "invalid_if_beyond": invalid_if,
            "targets": {k: float(v) for k, v in targets.items()},
            "notes": notes,
            "last_close": float(last),
        }


class FibParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(default=20, ge=2, le=200)
    time_pivots: int = Field(
        default=6, ge=1, le=50, description="Recent tops and bottoms to count from."
    )
    numbers: list[int] = Field(default=[13, 21, 34, 55, 89, 144, 233])
    horizon: int = Field(default=89, ge=1, le=1000, description="Bars ahead to list time targets.")
    cluster_bars: int = Field(default=2, ge=0, le=20)
    history: int = Field(default=1000, ge=100, le=20_000)


@register
class FibonacciTargets(Calculator[FibParams]):
    id = "fibonacci_targets"
    title = "Fibonacci price projections and time targets (Murphy ch. 13)"
    description = (
        "Projections of the last swing (0.618, 1, 1.618, 2.618) and Fibonacci time targets "
        "(13, 21, 34, 55, 89... bars) from recent tops and bottoms, with clusters."
    )
    kind = "indicator"
    Params = FibParams

    def warmup(self, p: FibParams) -> int:
        return p.history

    def min_bars(self, p: FibParams) -> int:
        return 40

    def compute(self, frame: pd.DataFrame, p: FibParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        n = len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        sw = find_swings(high, low, close, p.swing_bars)
        P = sw.pivots
        price: dict[str, Any] = {}
        if len(P) >= 2:
            a, b = P[-2], P[-1]
            size = b.price - a.price
            price["last_swing"] = {
                "from_ts": _stamp(f, a.i),
                "from": a.price,
                "to_ts": _stamp(f, b.i),
                "to": b.price,
            }
            price["extensions"] = {f"{r:g}": float(a.price + r * size) for r in (1.618, 2.618)}
            if len(P) >= 3:
                # The move in progress from the last pivot, as a share of the swing two back:
                # wave C against wave A, or the next impulse against the last (p. 336).
                a2, b2, c2 = P[-3], P[-2], P[-1]
                price["projection"] = {
                    "from_ts": _stamp(f, c2.i),
                    "levels": {f"{r:g}": float(c2.price + r * (b2.price - a2.price))
                               for r in (0.618, 1.0, 1.618)},
                }  # fmt: skip
        last_ts = f.index[-1]
        future = pd.bdate_range(last_ts, periods=p.horizon + 1, tz=last_ts.tz)[1:]
        upcoming, recent_hits = [], []
        pivot_bars = {q.i for q in P}
        for q in P[-p.time_pivots :]:
            for k in p.numbers:
                t = q.i + k
                ahead = t - (n - 1)
                kind = "top" if q.side == UP else "bottom"
                if 0 < ahead <= p.horizon:
                    upcoming.append({"from": kind, "from_ts": _stamp(f, q.i), "bars": k,
                                     "bars_ahead": ahead,
                                     "approx_date": future[ahead - 1].isoformat()})  # fmt: skip
                elif ahead <= 0 and any(abs(t - j) <= p.cluster_bars for j in pivot_bars):
                    recent_hits.append(
                        {"from_ts": _stamp(f, q.i), "bars": k, "turn_near_ts": _stamp(f, t)}
                    )
        upcoming.sort(key=lambda u: u["bars_ahead"])
        clusters = []
        used = set()
        for i, u in enumerate(upcoming):
            if i in used:
                continue
            width = 2 * p.cluster_bars
            group = [j for j in range(i, len(upcoming))
                     if upcoming[j]["bars_ahead"] - u["bars_ahead"] <= width]  # fmt: skip
            if len({upcoming[j]["from_ts"] for j in group}) >= 2:
                used.update(group)
                clusters.append({"bars_ahead": u["bars_ahead"], "approx_date": u["approx_date"],
                                 "targets": len(group)})  # fmt: skip
        return {
            "price": price,
            "time_targets": upcoming,
            "time_clusters": clusters,
            "past_targets_that_met_a_turn": recent_hits[-10:],
            "note": "approx_date counts weekdays only; exchange holidays will shift it",
        }
