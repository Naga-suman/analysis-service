"""Murphy, ch. 5: Major Reversal Patterns (pp. 99-128), batch 1.

``reversal_patterns`` finds the head and shoulders (pp. 103-113), triple tops
and bottoms (pp. 115-117) and double tops and bottoms (pp. 117-124) in the
confirmed swings of :mod:`app.calculators.swings`, and follows each one:

* forming: the shape is there, the neckline is not broken. The book calls this
  a potential pattern: the odds still favour the old trend (p. 124).
* completed: a close through the neckline passing the price filter (3%) or the
  time filter (two closes), as for trendlines (p. 107).
* return move: prices come back to the broken neckline (p. 106).
* failed: a close back across the neckline after completion (p. 113).
* invalidated: before completion, a close beyond the head or highest peak: the
  old trend resumed.

Each pattern carries the book's measures: the height projected from the break
as the minimum target (p. 108), a 100% retracement of the prior move as the
maximum (p. 109), earlier reaction levels between the break and the target,
which may stop the move short (pp. 109-110), whether there was a prior trend to
reverse (p. 101) and the volume pattern (pp. 107, 111, 115, 120).

Tops and bottoms are found with one set of rules, run on mirrored prices
(``-log``) for bottoms.

Batch 2 (pp. 125-127):

* ``saucer``: a rounding bottom (or top) is a very slow, gradual turn from down
  to sideways to up. A parabola is fitted to log closes over ``window`` bars; it
  is a saucer when the curve bends clearly, its turn lies in the middle of the
  window, it fits the prices well and it is deep for the stock's volatility. It
  completes on a close beyond the left rim. The book gives no measure for it.
* ``spike_reversal``: the V turn comes with little or no transition, in a
  market that got overextended. A reversal day on very heavy volume is often the
  only warning. Overextension is measured in ATRs from the moving average and
  over the run; a spike is confirmed when prices give back half the run and
  negated by a new extreme.

Left out: complex head and shoulders with two heads (p. 113), which the book
calls uncommon.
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

NAMES = {
    ("head_and_shoulders", UP): "head_and_shoulders_top",
    ("head_and_shoulders", DOWN): "inverse_head_and_shoulders",
    ("triple", UP): "triple_top",
    ("triple", DOWN): "triple_bottom",
    ("double", UP): "double_top",
    ("double", DOWN): "double_bottom",
}


class ReversalPatternParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(
        default=20, ge=2, le=500,
        description="Size of the swings that form the peaks and troughs (20 daily bars: "
        "intermediate patterns; use week bars for major ones).",
    )  # fmt: skip
    level_tolerance: float = Field(
        default=0.5, ge=0, le=3,
        description="Peaks closer than this share of the swing size are at the same level "
        "(double and triple tops; the head must clear the shoulders by more).",
    )  # fmt: skip
    shoulder_tolerance: float = Field(
        default=1.0, ge=0, le=5,
        description="Most the two shoulders may differ, as a share of the swing size.",
    )  # fmt: skip
    min_separation: int = Field(
        default=20, ge=1, le=1000,
        description="Fewest bars between the two peaks of a double top (p. 125: about a month).",
    )  # fmt: skip
    break_pct: float = Field(
        default=3.0, ge=0, le=20, description="Price filter for a neckline break (1-3%, p. 107)."
    )
    break_closes: int = Field(
        default=2, ge=1, le=10, description="Time filter: closes in a row through the neckline."
    )
    prior_bars: int = Field(
        default=120,
        ge=5,
        le=2000,
        description="Bars before the pattern searched for its prior trend.",
    )
    breakout_volume: float = Field(
        default=1.5, gt=0, le=20,
        description="A bottom's breakout needs volume this many times its average (p. 111).",
    )  # fmt: skip
    adjust_share: float = Field(
        default=0.25, ge=0, le=1,
        description="A reaction level within this share of the height short of the target "
        "becomes the adjusted target (p. 110).",
    )  # fmt: skip
    touch_atr: float = Field(
        default=0.5,
        gt=0,
        le=5,
        description="A return move comes within this many ATRs of the neckline.",
    )
    lookback: int = Field(default=250, ge=10, le=5000, description="Bars to list patterns from.")
    include_invalidated: bool = Field(
        default=False,
        description="List shapes the old trend ran through before completion. They are normal "
        "pullbacks from an old peak or bounces off an old low, not patterns (p. 124).",
    )
    history: int = Field(default=750, ge=100, le=5000)


@dataclass
class Shape:
    kind: str  # head_and_shoulders | triple | double
    side: int  # UP: a top, DOWN: a bottom
    extremes: list[Pivot]
    reactions: list[Pivot]
    events: dict[str, int] = field(default_factory=dict)


class Mirror:
    """Prices seen so that every pattern is a top: ``log`` for tops, ``-log`` for bottoms."""

    def __init__(self, side: int, high, low, close) -> None:
        self.s = side
        self.hi = np.log(high) if side == UP else -np.log(low)
        self.lo = np.log(low) if side == UP else -np.log(high)
        self.close = side * np.log(close)

    def v(self, p: Pivot) -> float:
        return self.s * float(np.log(p.price))


def _shapes(pivots: list[Pivot], side: int, m: Mirror, size: np.ndarray, p) -> list[Shape]:
    """Head and shoulders and triples first; doubles only from peaks no triple used."""
    out: list[Shape] = []
    used: set[int] = set()
    for k in range(len(pivots) - 4):
        seq = pivots[k : k + 5]
        if seq[0].side != side:
            continue
        e1, r1, e2, r2, e3 = seq
        tol = size[e3.confirmed]
        a, b, c = m.v(e1), m.v(e2), m.v(e3)
        if max(a, b, c) - min(a, b, c) <= p.level_tolerance * tol:
            kind = "triple"
        elif b - max(a, c) > p.level_tolerance * tol and abs(a - c) <= p.shoulder_tolerance * tol:
            kind = "head_and_shoulders"
        else:
            continue
        out.append(Shape(kind, side, [e1, e2, e3], [r1, r2]))
        used |= {e1.i, e2.i, e3.i}
    for k in range(len(pivots) - 2):
        e1, r1, e2 = pivots[k : k + 3]
        if e1.side != side or {e1.i, e2.i} <= used:
            continue
        tol = size[e2.confirmed]
        if abs(m.v(e1) - m.v(e2)) <= p.level_tolerance * tol and e2.i - e1.i >= p.min_separation:
            out.append(Shape("double", side, [e1, e2], [r1]))
    return out


@register
class ReversalPatterns(Calculator[ReversalPatternParams]):
    id = "reversal_patterns"
    version = "2"  # 2: context (reversal or continuation, ch. 6 p. 153)
    title = "Major reversal patterns (Murphy ch. 5)"
    description = (
        "Head and shoulders, triple and double tops and bottoms: neckline, completion, "
        "return move, failure, measured targets, prior trend and volume."
    )
    kind = "pattern"
    Params = ReversalPatternParams

    def warmup(self, p: ReversalPatternParams) -> int:
        return p.history

    def min_bars(self, p: ReversalPatternParams) -> int:
        return SETTLE + p.swing_bars

    def compute(self, frame: pd.DataFrame, p: ReversalPatternParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close, volume = (
            f[c].to_numpy(dtype=float) for c in ("high", "low", "close", "volume")
        )
        n = len(f)
        swings = find_swings(high, low, close, p.swing_bars)
        range_ = atr(high, low, close)
        volume = np.nan_to_num(volume)
        avg_volume = pd.Series(volume).rolling(20, min_periods=5).mean().shift(1).to_numpy()
        found = []
        for side in (UP, DOWN):
            m = Mirror(side, high, low, close)
            for shape in _shapes(swings.pivots, side, m, swings.threshold, p):
                found.append(
                    self._follow(f, shape, m, swings.pivots, range_, volume, avg_volume, p)
                )
        found = [
            x for x in found
            if x["confirmed_i"] >= n - p.lookback
            and (p.include_invalidated or x["status"] != "invalidated")
        ]  # fmt: skip
        found.sort(key=lambda x: x["confirmed_i"])
        last = _stamp(f, n - 1)
        events = [
            {"type": kind, "pattern": x["type"], "direction": x["direction"]}
            for x in found
            for kind in (
                "formed",
                "completed",
                "return_move",
                "failed",
                "invalidated",
                "target_reached",
            )
            if x.get(f"{kind}_ts") == last
        ]
        for x in found:
            del x["confirmed_i"]
        return {
            "patterns": found,
            "active": [x for x in found if x["status"] in ("forming", "completed")],
            "events_on_last_bar": events,
            "bars_used": n,
        }

    @staticmethod
    def _follow(
        f, shape: Shape, m: Mirror, pivots, range_, volume, avg_volume, p
    ) -> dict[str, Any]:
        s, n = shape.side, len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        ext, rea = shape.extremes, shape.reactions
        head = max(ext, key=m.v)
        # The neckline: through both reactions, or flat at the deepest one (p. 115: a triple
        # completes when both troughs are broken; a double at its middle trough).
        if shape.kind == "head_and_shoulders":
            r1, r2 = rea
            slope = (m.v(r2) - m.v(r1)) / (r2.i - r1.i)
            base, at0 = m.v(r1), r1.i
        else:
            slope, base, at0 = 0.0, min(m.v(r) for r in rea), rea[0].i

        def neck(i: int) -> float:
            return base + slope * (i - at0)

        def price(v: float) -> float:
            return float(np.exp(s * v))

        start = ext[-1].confirmed
        height = abs(head.price - price(neck(head.i)))  # head to neckline, in price (p. 108)
        cut = np.log1p(-p.break_pct / 100)
        tol = p.touch_atr * range_ / close
        events: dict[str, int] = {}

        def through(j: int, below: bool) -> bool:
            """A close through the neckline (down if ``below``) passing the price or time filter."""
            sign = 1 if below else -1

            def beyond(k: int) -> bool:
                return (neck(k) - m.close[k]) * sign > 0

            if not beyond(j):
                return False
            first = max(start, j - p.break_closes + 1)
            run = j - first + 1 == p.break_closes and all(beyond(k) for k in range(first, j + 1))
            return (neck(j) - m.close[j]) * sign >= -cut or run

        events["formed"] = start
        for j in range(start, n):
            if "completed" not in events:
                if m.close[j] > m.v(head):
                    events["invalidated"] = j
                    break
                if through(j, below=True):
                    events["completed"] = j
                continue
            c = events["completed"]
            if j > c and "return_move" not in events and m.hi[j] >= neck(j) - tol[j]:
                events["return_move"] = j
            if "target_reached" not in events and low_hit(m, j, neck(c), height, s):
                events["target_reached"] = j
            if through(j, below=False):
                events["failed"] = j
                break

        status = (
            "invalidated" if "invalidated" in events
            else "failed" if "failed" in events
            else "completed" if "completed" in events else "forming"
        )  # fmt: skip
        break_at = events.get("completed", n - 1)
        break_price = price(neck(break_at))
        target = break_price - s * height
        # Prior trend: the move into the pattern, and where it began (the maximum objective).
        before = slice(max(0, ext[0].i - p.prior_bars), ext[0].i + 1)
        origin = float(low[before].min() if s == UP else high[before].max())
        prior_move = abs(ext[0].price - origin)
        # Ch. 6 p. 153: a pattern pointing the way prices already went into it is a
        # continuation (an inverse head and shoulders inside an uptrend), not a reversal.
        net = np.log(ext[0].price) - np.log(close[max(0, ext[0].i - p.prior_bars)])
        context = "continuation" if np.sign(net) == -s else "reversal"
        obstacles = sorted(
            (q.price for q in pivots if q.side == -s and q.i < ext[0].i
             and (q.price - target) * s > 0 and (break_price - q.price) * s > 0),
            key=lambda v: -s * v,
        )  # fmt: skip
        adjusted = target
        near = [v for v in obstacles if abs(v - target) <= p.adjust_share * height]
        if near:
            adjusted = near[0]  # the first reaction level the move meets, short of the target

        def leg_volume(a: int, b: int) -> float | None:
            seg = volume[a : b + 1]
            return float(seg.mean()) if seg.size and seg.sum() > 0 else None

        prev = {q.i: q for q in pivots}
        order = sorted(prev)
        legs = []
        for e in ext:
            k = order.index(e.i)
            legs.append(leg_volume(order[k - 1] if k else max(0, e.i - p.swing_bars), e.i))
        rel_break = None
        if "completed" in events and avg_volume[events["completed"]] > 0:
            rel_break = float(volume[events["completed"]] / avg_volume[events["completed"]])
        if s == UP:  # tops: each rally lighter than the one before (pp. 107, 115, 120)
            confirms = (
                None if None in legs else all(b < a for a, b in zip(legs, legs[1:], strict=False))
            )
        else:  # bottoms: the breakout must come on heavy volume (p. 111)
            confirms = None if rel_break is None else rel_break >= p.breakout_volume

        def ts(name: str) -> str | None:
            return _stamp(f, events[name]) if name in events else None

        roles = {
            "head_and_shoulders": ["left_shoulder", "head", "right_shoulder"],
            "triple": ["first", "second", "third"],
            "double": ["first", "second"],
        }[shape.kind]
        points = [
            {"role": r, "ts": _stamp(f, e.i), "price": e.price}
            for r, e in zip(roles, ext, strict=True)
        ] + [{"role": "reaction", "ts": _stamp(f, r.i), "price": r.price} for r in rea]
        now = n - 1
        return {
            "type": NAMES[(shape.kind, s)],
            "direction": -s,
            "status": status,
            "points": points,
            "neckline": price(neck(now)),
            "neckline_slope_pct_per_bar": float(np.expm1(s * slope) * 100),
            "distance_to_neckline_pct": float((close[-1] / price(neck(now)) - 1) * 100),
            "height_pct": float(height / price(neck(head.i)) * 100),
            "width_bars": ext[-1].i - ext[0].i,
            "prior_move_pct": float(prior_move / origin * 100),
            "has_prior_trend": bool(prior_move >= height),
            "context": context,
            "leg_volumes": legs,
            "breakout_relative_volume": rel_break,
            "volume_confirms": confirms,
            "target": float(target) if target > 0 else None,
            "adjusted_target": float(adjusted) if adjusted > 0 else None,
            "max_objective": origin,
            "obstacles": [float(v) for v in obstacles[:3]],
            "stop": float(ext[-1].price + s * 0.25 * range_[now]),
            "formed_ts": ts("formed"),
            "completed_ts": ts("completed"),
            "return_move_ts": ts("return_move"),
            "target_reached_ts": ts("target_reached"),
            "failed_ts": ts("failed"),
            "invalidated_ts": ts("invalidated"),
            "confirmed_i": start,
        }


def low_hit(m: Mirror, j: int, neck_at_break: float, height: float, s: int) -> bool:
    """Has bar ``j`` reached the measured target (in mirrored log space)?"""
    break_price = float(np.exp(s * neck_at_break))
    target = break_price - s * height
    if target <= 0:
        return False
    return bool(m.lo[j] <= s * np.log(target))


class SaucerParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window: int = Field(
        default=120, ge=20, le=2000,
        description="Bars the bowl spans (on week or month bars saucers matter most, p. 125).",
    )  # fmt: skip
    min_fit: float = Field(
        default=0.8,
        ge=0,
        le=1,
        description="Least share of the price variance the curve explains (R squared).",
    )
    middle: float = Field(
        default=0.25, ge=0, lt=0.5,
        description="The turn must lie at least this share of the window from either end.",
    )  # fmt: skip
    min_depth: float = Field(
        default=1.5, gt=0, le=20,
        description="Least depth from the left rim to the turn, in units of the window's "
        "expected random move (daily volatility times the square root of the window).",
    )  # fmt: skip
    rim_share: float = Field(
        default=0.2,
        gt=0,
        le=0.5,
        description="The left rim is the extreme close of this first share.",
    )
    lookback: int = Field(default=250, ge=1, le=5000, description="Bars to list completions from.")
    history: int = Field(default=1000, ge=50, le=10000)


def _fit_bowls(y: np.ndarray, window: int) -> tuple[np.ndarray, ...]:
    """Least-squares parabola over every window: curvature, turn position (0-1), fit, turn value."""
    w = np.lib.stride_tricks.sliding_window_view(y, window)
    x = np.linspace(-1.0, 1.0, window)
    design = np.column_stack([np.ones(window), x, x * x])
    coef = w @ np.linalg.pinv(design).T
    fitted = coef @ design.T
    total = ((w - w.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fit = 1 - ((w - fitted) ** 2).sum(axis=1) / total
        turn = -coef[:, 1] / (2 * coef[:, 2])
    at = np.clip(np.nan_to_num(turn), -1.0, 1.0)  # the curve's extreme inside the window
    turn_value = coef[:, 0] + coef[:, 1] * at + coef[:, 2] * at * at
    return coef[:, 2], (turn + 1) / 2, np.nan_to_num(fit), turn_value


@register
class Saucer(Calculator[SaucerParams]):
    id = "saucer"
    title = "Saucer (rounding) bottoms and tops (Murphy ch. 5)"
    description = (
        "Slow, gradual rounding turns found by fitting a curve to closes; complete on a close "
        "beyond the left rim. No measured target."
    )
    kind = "pattern"
    Params = SaucerParams

    def warmup(self, p: SaucerParams) -> int:
        return p.history

    def min_bars(self, p: SaucerParams) -> int:
        return p.window + 1

    def compute(self, frame: pd.DataFrame, p: SaucerParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        close = f["close"].to_numpy(dtype=float)
        n, w = len(close), p.window
        y = np.log(close)
        returns = np.diff(y, prepend=y[0])
        sigma = pd.Series(returns).rolling(w).std().to_numpy()[w - 1 :]
        curve, turn, fit, bottom = _fit_bowls(y, w)
        left = int(np.ceil(w * p.rim_share))
        starts = np.lib.stride_tricks.sliding_window_view(y, w)[:, :left]
        found: dict[int, list] = {}
        completions: list[dict[str, Any]] = []
        for side, name in ((DOWN, "saucer_bottom"), (UP, "rounding_top")):
            # Mirror so that both shapes are bowls: a rounding top is a bottom in -log prices.
            bend = -side * curve
            rim = -side * (-side * starts).max(axis=1)
            depth = side * (bottom - rim)
            ok = (
                (bend > 0)
                & (turn >= p.middle)
                & (turn <= 1 - p.middle)
                & (fit >= p.min_fit)
                & (depth >= p.min_depth * sigma * np.sqrt(w))
            )
            # A saucer completes on the first close beyond the rim of a bowl that qualified
            # within the last quarter window: the move out of the bowl soon spoils the fit.
            last_ok, last_done = -w, -w
            for k in range(len(ok)):
                t = k + w - 1
                if ok[k] and not -side * (y[t] - rim[k]) > 0:
                    last_ok = k
                if t - (last_ok + w - 1) > w // 4 or t - last_done < w // 2:
                    continue
                if -side * (y[t] - rim[last_ok]) > 0 and not -side * (y[t - 1] - rim[last_ok]) > 0:
                    last_done = t
                    if t >= n - p.lookback:
                        shape = self._shape(
                            f,
                            name,
                            -side,
                            last_ok + w - 1,
                            last_ok,
                            w,
                            curve,
                            turn,
                            fit,
                            depth,
                            rim,
                            sigma,
                        )
                        shape["ts"] = _stamp(f, t)
                        shape["distance_to_rim_pct"] = float((close[t] / shape["rim"] - 1) * 100)
                        completions.append(shape)
            found[side] = [
                ok[-1],
                self._shape(
                    f, name, -side, n - 1, len(ok) - 1, w, curve, turn, fit, depth, rim, sigma
                ),
            ]
        current = None
        for side in (DOWN, UP):
            ok_now, shape = found[side]
            if ok_now and (current is None or shape["fit"] > current["fit"]):
                current = shape
        if current is not None:
            current["status"] = (
                "completed"
                if current["distance_to_rim_pct"] * current["direction"] > 0
                else "forming"
            )
        completions.sort(key=lambda x: x["ts"])
        last = _stamp(f, n - 1)
        return {
            "current": current,
            "completions": completions,
            "events_on_last_bar": [
                {"type": "completed", "pattern": c["type"], "direction": c["direction"]}
                for c in completions
                if c["ts"] == last
            ],
            "bars_used": n,
        }

    @staticmethod
    def _shape(f, name, direction, t, k, w, curve, turn, fit, depth, rim, sigma) -> dict[str, Any]:
        close = float(f["close"].iloc[t])
        rim_price = float(np.exp(rim[k]))
        scale = float(sigma[k] * np.sqrt(w))
        return {
            "type": name,
            "direction": direction,
            "ts": _stamp(f, t),
            "start_ts": _stamp(f, t - w + 1),
            "turn_ts": _stamp(f, t - w + 1 + int(round(np.clip(turn[k], 0, 1) * (w - 1)))),
            "length_bars": w,
            "fit": float(fit[k]),
            "turn_position": _num(float(turn[k])),
            "depth_pct": float(np.expm1(abs(depth[k])) * 100),
            "depth_vs_volatility": _num(float(depth[k] / scale)) if scale > 0 else None,
            "rim": rim_price,
            "distance_to_rim_pct": float((close / rim_price - 1) * 100),
        }


class SpikeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    average_bars: int = Field(
        default=20, ge=2, le=500, description="Moving average the extension is measured from."
    )
    run_bars: int = Field(
        default=10, ge=2, le=500, description="Bars over which the run into the spike is measured."
    )
    extension_atr: float = Field(
        default=3.0,
        gt=0,
        le=50,
        description="Overextended: the extreme this many ATRs beyond the average.",
    )
    run_atr: float = Field(
        default=6.0,
        gt=0,
        le=100,
        description="Steep run: the move into the extreme in ATRs, over run_bars.",
    )
    climax_volume: float = Field(
        default=2.0,
        gt=0,
        le=50,
        description="Very heavy volume: this many times the average of the bars before.",
    )
    move_bars: int = Field(
        default=20,
        ge=2,
        le=500,
        description="The reversal bar's extreme must clear this many bars before it.",
    )
    confirm_share: float = Field(
        default=0.5, gt=0, le=1, description="Share of the run given back that confirms the V."
    )
    confirm_bars: int = Field(
        default=10, ge=1, le=500, description="Bars allowed for the confirmation."
    )
    atr_period: int = Field(default=14, ge=2, le=200)
    lookback: int = Field(default=120, ge=1, le=5000, description="Bars to list spikes from.")
    history: int = Field(default=500, ge=50, le=5000)


@register
class SpikeReversal(Calculator[SpikeParams]):
    id = "spike_reversal"
    title = "Spike (V) reversals (Murphy ch. 5)"
    description = (
        "Abrupt turns of an overextended market: a reversal day on very heavy volume after a "
        "steep run, then confirmed or negated; also the current overextension in ATRs."
    )
    kind = "signal"
    Params = SpikeParams

    def warmup(self, p: SpikeParams) -> int:
        return p.history

    def min_bars(self, p: SpikeParams) -> int:
        return max(p.average_bars, p.run_bars, p.move_bars, p.atr_period) + 2

    def compute(self, frame: pd.DataFrame, p: SpikeParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        volume = np.nan_to_num(f["volume"].to_numpy(dtype=float))
        n = len(f)
        range_ = np.r_[np.nan, atr(high, low, close, p.atr_period)[:-1]]  # known before the bar
        average = pd.Series(close).rolling(p.average_bars).mean().shift(1).to_numpy()
        rel_volume = _relative(volume, p.average_bars) if volume.sum() > 0 else np.full(n, np.nan)
        prior_high = pd.Series(high).rolling(p.move_bars).max().shift(1).to_numpy()
        prior_low = pd.Series(low).rolling(p.move_bars).min().shift(1).to_numpy()
        run_low = pd.Series(low).rolling(p.run_bars).min().shift(1).to_numpy()
        run_high = pd.Series(high).rolling(p.run_bars).max().shift(1).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            ext_up = (high - average) / range_
            ext_down = (average - low) / range_
            run_up = (high - run_low) / range_
            run_down = (run_high - low) / range_
        prev_close = np.r_[np.nan, close[:-1]]
        spikes = []
        for side in (UP, DOWN):
            ext, run = (ext_up, run_up) if side == UP else (ext_down, run_down)
            new_extreme = high > prior_high if side == UP else low < prior_low
            turned = close < prev_close if side == UP else close > prev_close
            hit = (
                new_extreme
                & turned
                & (ext >= p.extension_atr)
                & (run >= p.run_atr)
                & (rel_volume >= p.climax_volume)
            )
            for t in np.flatnonzero(hit):
                if t >= n - p.lookback:
                    spikes.append(
                        self._follow(f, int(t), side, ext, run, rel_volume, run_low, run_high, p)
                    )
        spikes.sort(key=lambda x: x["ts"])
        last = _stamp(f, n - 1)
        events = [
            {"type": kind, "direction": s["direction"]}
            for s in spikes
            for kind, key in (
                ("spike", "ts"),
                ("confirmed", "confirmed_ts"),
                ("negated", "negated_ts"),
            )
            if s[key] == last
        ]
        return {
            "extension": {
                "above_average_atr": _num(float((close[-1] - average[-1]) / range_[-1])),
                "high_vs_average_atr": _num(float(ext_up[-1])),
                "low_vs_average_atr": _num(float(ext_down[-1])),
                "run_up_atr": _num(float(run_up[-1])),
                "run_down_atr": _num(float(run_down[-1])),
                "overextended_up": bool(ext_up[-1] >= p.extension_atr and run_up[-1] >= p.run_atr),
                "overextended_down": bool(
                    ext_down[-1] >= p.extension_atr and run_down[-1] >= p.run_atr
                ),
            },
            "spikes": spikes,
            "events_on_last_bar": events,
            "bars_used": n,
        }

    @staticmethod
    def _follow(f, t, side, ext, run, rel_volume, run_low, run_high, p) -> dict[str, Any]:
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        extreme = high[t] if side == UP else low[t]
        origin = run_low[t] if side == UP else run_high[t]
        size = abs(extreme - origin)
        level = extreme - side * p.confirm_share * size
        status, confirmed, negated = "warning", None, None
        end = min(len(f), t + 1 + p.confirm_bars)
        for j in range(t + 1, end):
            if (high[j] > extreme) if side == UP else (low[j] < extreme):
                status, negated = "negated", j
                break
            if (close[j] <= level) if side == UP else (close[j] >= level):
                status, confirmed = "confirmed", j
                break
        else:
            if end - t - 1 == p.confirm_bars:
                status = "expired"
        after = slice(t + 1, (confirmed or negated or end - 1) + 1)
        given_back = 0.0
        if after.start < after.stop and size > 0:
            far = low[after].min() if side == UP else high[after].max()
            given_back = side * (extreme - far) / size
        bar_range = high[t] - low[t]
        return {
            "ts": _stamp(f, t),
            "type": "spike_top" if side == UP else "spike_bottom",
            "direction": -side,
            "status": status,
            "extreme": float(extreme),
            "run_from": float(origin),
            "run_pct": float(abs(extreme / origin - 1) * 100),
            "extension_atr": float(ext[t]),
            "run_atr": float(run[t]),
            "relative_volume": _num(float(rel_volume[t])),
            "close_position": _num(float((close[t] - low[t]) / bar_range))
            if bar_range > 0
            else None,
            "outside": bool(t > 0 and high[t] > high[t - 1] and low[t] < low[t - 1]),
            "confirm_level": float(level),
            "given_back": _num(float(given_back)),
            "confirmed_ts": _stamp(f, confirmed) if confirmed is not None else None,
            "negated_ts": _stamp(f, negated) if negated is not None else None,
            "stop": float(extreme),
        }
