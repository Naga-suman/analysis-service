"""Murphy, ch. 6: Continuation Patterns, batch 2: flags and pennants (pp. 141-145).

Both are brief pauses in a dynamic move:

1. A flagpole comes first: a steep, almost straight move on heavy volume.
2. Prices pause for one to three weeks on light volume, within a fraction of the pole.
   A flag is a small parallelogram sloping against the trend; a pennant is a
   small, more horizontal symmetrical triangle.
3. The trend resumes on a burst of volume: a close through the pause's upper
   line in an uptrend (its lower line in a downtrend) completes the pattern.
4. They tend to fly at half-mast: the move after the breakout tends to repeat
   the flagpole, which gives the target (p. 144).

The pause lines are fitted to the pause's highs and lows in log prices. Down
poles are handled by mirroring prices (``-log``), so one set of rules covers
both; flags in downtrends tend to be shorter (p. 145), which ``max_pause``
leaves to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register
from app.calculators.swings import DOWN, UP, atr

EVENTS = (
    ("formed", "formed_ts"),
    ("breakout", "breakout_ts"),
    ("failed", "failed_ts"),
    ("target_reached", "target_reached_ts"),
)


class FlagParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pole_bars: int = Field(default=10, ge=2, le=200, description="Most bars the flagpole may take.")
    pole_atr: float = Field(
        default=5.0,
        gt=0,
        le=100,
        description="Least flagpole length, in ATRs from before the pole.",
    )
    straightness: float = Field(
        default=0.7, ge=0, le=1,
        description="Net close-to-close move of the pole over the sum of its bar moves: 1 is a "
        "straight line.",
    )  # fmt: skip
    min_pause: int = Field(default=3, ge=2, le=100, description="Fewest bars of pause.")
    max_pause: int = Field(
        default=15, ge=3, le=500, description="Most bars of pause (p. 145: one to three weeks)."
    )
    max_retrace: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="The pause may give back at most this share of the pole.",
    )
    parallel_share: float = Field(
        default=0.35, ge=0, le=2,
        description="Lines are parallel (a flag) when the pause's height changes by less than "
        "this share; converging by more makes a pennant.",
    )  # fmt: skip
    flat_share: float = Field(
        default=0.5, ge=0, le=5,
        description="A flag may drift with the trend by at most this share of its height "
        "(it should slope against the trend).",
    )  # fmt: skip
    break_atr: float = Field(
        default=0.25,
        ge=0,
        le=5,
        description="A breakout close is this many ATRs beyond the pause line.",
    )
    average_bars: int = Field(default=20, ge=2, le=500)
    atr_period: int = Field(default=14, ge=2, le=200)
    lookback: int = Field(default=250, ge=1, le=5000, description="Bars to list patterns from.")
    history: int = Field(default=750, ge=50, le=5000)


@dataclass
class Flag:
    side: int
    start: int  # pole start
    top: int  # pole end, the pause starts after it
    events: dict[str, int] = field(default_factory=dict)
    kind: str | None = None
    lines: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # upper a, b; lower a, b
    status: str = "pending"


def _fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    slope, value = np.polyfit(x, y, 1)
    return float(value), float(slope)


@register
class FlagsPennants(Calculator[FlagParams]):
    id = "flags_pennants"
    title = "Flags and pennants (Murphy ch. 6)"
    description = (
        "A steep flagpole, a short pause sloping against it (flag) or converging (pennant), and "
        "the breakout; the pole projected from the breakout is the target (half-mast)."
    )
    kind = "pattern"
    Params = FlagParams

    def warmup(self, p: FlagParams) -> int:
        return p.history

    def min_bars(self, p: FlagParams) -> int:
        return p.atr_period + p.pole_bars + p.min_pause + 2

    def compute(self, frame: pd.DataFrame, p: FlagParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        volume = np.nan_to_num(f["volume"].to_numpy(dtype=float))
        n = len(f)
        vol_log = atr(high, low, close, p.atr_period) / close
        found: list[Flag] = []
        for side in (UP, DOWN):
            hi = np.log(high) if side == UP else -np.log(low)
            lo = np.log(low) if side == UP else -np.log(high)
            cl = side * np.log(close)
            found += self._scan(side, hi, lo, cl, vol_log, n, p)
        out = [
            self._describe(f, x, volume, p)
            for x in sorted(found, key=lambda x: x.top)
            if x.events["formed"] >= n - p.lookback
        ]
        last = _stamp(f, n - 1)
        return {
            "patterns": out,
            "active": [x for x in out if x["status"] == "forming"],
            "events_on_last_bar": [
                {"type": kind, "pattern": x["type"], "direction": x["direction"]}
                for x in out
                for kind, key in EVENTS
                if x[key] == last
            ],
            "bars_used": n,
        }

    @staticmethod
    def _pole(e: int, hi, lo, cl, vol_log, p: FlagParams) -> int | None:
        """Start of a flagpole ending at ``e``, if the run into ``e`` is one."""
        first = max(1, e - p.pole_bars)
        if e - first < 1:
            return None
        s = first + int(np.argmin(lo[first:e]))
        if hi[e] < hi[s : e + 1].max() or hi[e] - lo[s] < p.pole_atr * vol_log[s - 1]:
            return None
        path = np.abs(np.diff(cl[s : e + 1])).sum()
        if path <= 0 or (cl[e] - cl[s]) / path < p.straightness:
            return None
        return s

    def _scan(self, side, hi, lo, cl, vol_log, n, p: FlagParams) -> list[Flag]:
        flags: list[Flag] = []
        cur: Flag | None = None
        for t in range(1, n):
            if cur is not None:
                e = cur.top
                pause = t - e - 1  # pause bars before t
                pole = hi[e] - lo[cur.start]
                if hi[t] > hi[e] and pause < p.min_pause:
                    start = self._pole(t, hi, lo, cl, vol_log, p)
                    cur = Flag(side, start, t) if start is not None else None
                    continue
                if pause >= p.min_pause:
                    self._shape(cur, hi, lo, e, t, p)
                    if not cur.kind and "formed" in cur.events:
                        cur.events["dissolved"] = t  # the pause no longer looks like either
                        cur.status = "dissolved"
                        cur = None
                        continue
                    if cur.kind and "formed" not in cur.events:
                        cur.events["formed"] = t - 1
                        flags.append(cur)
                    if cur.kind:
                        ua, ub, la, lb = cur.lines
                        margin = p.break_atr * vol_log[t]
                        if cl[t] > ua + ub * (t - e) + margin:
                            cur.events["breakout"] = t
                            cur.status = "completed"
                            self._after(cur, hi, lo, cl, t, pole, n, p)
                            cur = None
                            continue
                        if cl[t] < la + lb * (t - e) - margin:
                            cur.events["failed"] = t
                            cur.status = "failed"
                            cur = None
                            continue
                if lo[t] < hi[e] - p.max_retrace * pole:
                    if cur.kind:  # gave back too much of the pole
                        cur.events["failed"] = t
                        cur.status = "failed"
                    cur = None
                elif pause >= p.max_pause:
                    if cur.kind:
                        cur.events["expired"] = t
                        cur.status = "expired"
                    cur = None
            if cur is None:
                start = self._pole(t, hi, lo, cl, vol_log, p)
                if start is not None:
                    cur = Flag(side, start, t)
        if cur is not None and cur.kind:
            cur.status = "forming"
        return flags

    @staticmethod
    def _shape(flag: Flag, hi, lo, e: int, t: int, p: FlagParams) -> None:
        """Fit the pause (bars after the pole, before ``t``) and name it, or None."""
        x = np.arange(1, t - e, dtype=float)
        ua, ub = _fit(x, hi[e + 1 : t])
        la, lb = _fit(x, lo[e + 1 : t])
        width = t - e - 1
        h0 = ua - la + (ub - lb)
        h1 = ua - la + (ub - lb) * width
        kind = None
        if h0 > 0 and h1 > 0:
            mid = (ub + lb) / 2 * width
            height = (h0 + h1) / 2
            if abs(h1 - h0) <= p.parallel_share * h0 and mid <= p.flat_share * height:
                kind = "flag"
            elif h1 < h0 * (1 - p.parallel_share):
                kind = "pennant"
        flag.kind = kind
        # Lines in pause-bar coordinates: bar e + k has value a + b * k.
        flag.lines = (ua, ub, la, lb)

    @staticmethod
    def _after(flag: Flag, hi, lo, cl, b: int, pole: float, n: int, p: FlagParams) -> None:
        level = flag.lines[0] + flag.lines[1] * (b - flag.top)
        target = level + pole
        for j in range(b + 1, n):
            if hi[j] >= target:
                flag.events["target_reached"] = j
                break

    @staticmethod
    def _describe(f, flag: Flag, volume, p: FlagParams) -> dict[str, Any]:
        s, ev, e = flag.side, flag.events, flag.top
        n = len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))

        def price(v: float) -> float:
            return float(np.exp(s * v))

        pole_from = low[flag.start] if s == UP else high[flag.start]
        pole_to = high[e] if s == UP else low[e]
        ua, ub, la, lb = flag.lines
        end = min(ev.get(k, n) for k in ("breakout", "failed", "expired", "dissolved"))
        now = min(end, n - 1)
        upper, lower = ua + ub * (now - e), la + lb * (now - e)
        edge, other = upper, lower  # in mirrored prices the upper line is the breakout line
        target = None
        if "breakout" in ev:
            level = price(ua + ub * (ev["breakout"] - e))
            target = level + s * abs(pole_to - pole_from)
        pause = slice(e + 1, end)
        pole_bars = slice(flag.start, e + 1)
        before = volume[max(0, flag.start - p.average_bars) : flag.start]
        base = before.mean() if before.size and before.sum() > 0 else None
        pole_vol = volume[pole_bars].mean()
        pause_vol = volume[pause].mean() if end > e + 1 else None
        rel = lambda v: _num(float(v / base)) if base and v is not None else None  # noqa: E731
        breakout_vol = volume[ev["breakout"]] if "breakout" in ev else None
        pause_low = (low if s == UP else high)[e + 1 : end] if end > e + 1 else np.array([])
        given_back = None
        if pause_low.size:
            deepest = pause_low.min() if s == UP else pause_low.max()
            given_back = _num(float(abs(pole_to - deepest) / abs(pole_to - pole_from)))

        def ts(name: str) -> str | None:
            return _stamp(f, ev[name]) if name in ev else None

        return {
            "type": f"{'bull' if s == UP else 'bear'}_{flag.kind}",
            "shape": flag.kind,
            "direction": s,
            "status": flag.status,
            "pole_start_ts": _stamp(f, flag.start),
            "pole_end_ts": _stamp(f, e),
            "pole_from": float(pole_from),
            "pole_to": float(pole_to),
            "pole_pct": float(abs(pole_to / pole_from - 1) * 100),
            "pole_bars": int(e - flag.start),
            "pause_bars": int(end - e - 1),
            "given_back": given_back,
            "breakout_line": price(edge),
            "other_line": price(other),
            "slope_pct_per_bar": float(np.expm1(s * (ub + lb) / 2) * 100),
            "pole_relative_volume": rel(pole_vol),
            "pause_relative_volume": rel(pause_vol),
            "breakout_relative_volume": rel(breakout_vol),
            "volume_confirms": None
            if pause_vol is None or breakout_vol is None or pole_vol <= 0
            else bool(pause_vol < pole_vol and breakout_vol > pause_vol),
            "target": float(target) if target is not None and target > 0 else None,
            "stop": price(other),
            "formed_ts": ts("formed"),
            "breakout_ts": ts("breakout"),
            "failed_ts": ts("failed"),
            "expired_ts": ts("expired"),
            "dissolved_ts": ts("dissolved"),
            "target_reached_ts": ts("target_reached"),
        }
