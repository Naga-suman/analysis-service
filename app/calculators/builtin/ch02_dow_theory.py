"""Murphy, *Technical Analysis of the Financial Markets*, chapter 2: Dow Theory (pp. 23-33).

``dow_theory`` turns the tenets that can be measured into rules, on closing
prices only, as Dow did (p. 30):

* An uptrend is rising peaks and troughs; a downtrend the opposite (p. 25).
* Three trends: primary, secondary (3 weeks to 3 months) and minor (under
  3 weeks), with secondary corrections retracing 1/3 to 2/3 (pp. 25-26).
* Volume should expand in the direction of the trend, as a secondary check that
  never makes or blocks a signal (p. 27).
* A trend holds until a definite reversal: the failure and nonfailure swings of
  figures 2.3 and 2.4 (pp. 28-31).
* Minor dips against an intermediate trend are for timing (p. 32).

:func:`confirm` is "the averages must confirm each other" (p. 27). It needs
several instruments, so it is served by ``POST /api/v1/dow/confirm``.

Left out: the three phases of a trend (p. 26), which the book describes through
news and public mood, and sideways "lines" (p. 31), which return as rectangles
in chapter 6.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.calculators.base import Calculator
from app.calculators.registry import register

#: Returns needed before volatility, and so the first swing, means anything.
SETTLE = 20
UP, DOWN = 1, -1

ReversalRule = Literal["confirmed", "early"]


class DowTheoryParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    secondary_bars: int = Field(
        default=30, ge=5, le=250,
        description="Typical length of a secondary swing. 30 daily bars is inside the book's "
        "3 weeks to 3 months.",
    )  # fmt: skip
    minor_bars: int = Field(
        default=7, ge=2, le=100,
        description="Typical length of a minor swing (daily: under 3 weeks).",
    )  # fmt: skip
    reversal_rule: ReversalRule = Field(
        default="confirmed",
        description="confirmed = a reversal needs a lower high and a lower low (S in figure "
        "2.3a, S2 in 2.3b); early = the first break of the last low is enough (S1). "
        "Mirrored at bottoms.",
    )
    volume_bars: int = Field(default=50, ge=10, le=500)
    history: int = Field(default=750, ge=100, le=5000, description="Bars to replay.")

    @model_validator(mode="after")
    def _minor_is_smaller(self) -> DowTheoryParams:
        if self.minor_bars >= self.secondary_bars:
            raise ValueError("minor_bars must be below secondary_bars")
        return self


@dataclass(frozen=True)
class Pivot:
    i: int
    price: float
    side: int  # UP for a peak, DOWN for a trough


@dataclass(frozen=True)
class Signal:
    i: int
    direction: int
    kind: str  # start | failure_swing | nonfailure_swing | continuation
    level: Pivot  # the peak or trough that was broken


class DowTrend:
    """Replays closes one at a time; nothing it reports uses a later bar.

    A swing turns once price has come back from its extreme by the distance a
    random walk of the same volatility covers in about ``swing_bars`` bars, so
    one setting suits quiet and volatile stocks and every interval.
    """

    def __init__(self, close: np.ndarray, swing_bars: int, rule: ReversalRule) -> None:
        self.close = close
        self.rule = rule
        self.trend = 0
        self.pivots: list[Pivot] = []
        self.signals: list[Signal] = []
        self.warning: Signal | None = None  # S1/B1 seen, reversal not confirmed yet
        self._warning_void = 0.0  # a close beyond this cancels the warning
        self.leg = 0  # direction of the swing in progress
        self._high = self._low = Pivot(SETTLE, float(close[SETTLE]), 0)

        returns = np.diff(np.log(close), prepend=np.log(close[0]))
        variance = pd.Series(returns[1:] ** 2).ewm(span=60).mean().to_numpy()
        turn = np.concatenate(([0.0], np.sqrt(variance * swing_bars)))
        for i in range(SETTLE, len(close)):
            self._swing(i, float(close[i]), float(np.exp(turn[i])))
            self._signal(i, float(close[i]))

    def _swing(self, i: int, price: float, turn: float) -> None:
        if price > self._high.price:
            self._high = Pivot(i, price, UP)
        if price < self._low.price:
            self._low = Pivot(i, price, DOWN)
        if self.leg >= 0 and price < self._high.price and price * turn <= self._high.price:
            if self.leg:
                self.pivots.append(self._high)
            self.leg, self._low = DOWN, Pivot(i, price, DOWN)
        elif self.leg <= 0 and price > self._low.price and price >= self._low.price * turn:
            if self.leg:
                self.pivots.append(self._low)
            self.leg, self._high = UP, Pivot(i, price, UP)

    def _signal(self, i: int, price: float) -> None:
        if self.warning and (price - self._warning_void) * self.trend > 0:
            self.warning = None
        if len(self.pivots) < 3:
            return
        a, b, c = self.pivots[-3:]
        # c is the latest turn, so a break can only be of b, in the direction away from c.
        way = -c.side
        if (price - b.price) * way <= 0:
            return
        if self.trend == way:
            if self.signals[-1].level != b:
                self.signals.append(Signal(i, way, "continuation", b))
            return
        # For a sell: c is a lower high than a. For a buy: a higher low.
        both_turned = (c.price - a.price) * way > 0
        if both_turned or (self.rule == "early" and self.trend):
            if not self.trend:
                kind = "start"
            else:
                kind = "failure_swing" if both_turned and not self.warning else "nonfailure_swing"
            self.signals.append(Signal(i, way, kind, b))
            self.trend, self.warning = way, None
        elif self.trend and not self.warning:
            self.warning = Signal(i, way, "nonfailure_swing", b)
            self._warning_void = c.price

    def last_move(self) -> tuple[float, float] | None:
        """Start and furthest close of the latest swing in the trend's direction."""
        starts = [p for p in self.pivots if p.side == -self.trend]
        if not self.trend or not starts:
            return None
        since = self.close[starts[-1].i :]
        return starts[-1].price, float(since.max() if self.trend == UP else since.min())


def volume_check(frame: pd.DataFrame, bars: int, trend: int) -> dict[str, Any]:
    """Average volume on rising closes against falling closes."""
    change = frame["close"].diff().tail(bars)
    volume = frame["volume"].tail(bars).fillna(0)
    up, down = volume[change > 0], volume[change < 0]
    if not trend or up.sum() <= 0 or down.sum() <= 0:  # indices have no volume
        return {"confirms": None, "up_down_ratio": None}
    ratio = float(up.mean() / down.mean())
    return {"confirms": ratio > 1 if trend == UP else ratio < 1, "up_down_ratio": ratio}


@register
class DowTheory(Calculator[DowTheoryParams]):
    id = "dow_theory"
    title = "Dow Theory (Murphy ch. 2)"
    description = (
        "Primary, secondary and minor trend from closing peaks and troughs, with reversal signals."
    )
    kind = "signal"
    Params = DowTheoryParams

    def warmup(self, p: DowTheoryParams) -> int:
        return p.history

    def min_bars(self, p: DowTheoryParams) -> int:
        return SETTLE + p.secondary_bars

    def compute(self, frame: pd.DataFrame, p: DowTheoryParams) -> dict[str, Any]:
        f = frame.tail(p.history + 1)
        close = f["close"].to_numpy(dtype=float)
        stamps = [ts.isoformat() for ts in f.index]
        primary = DowTrend(close, p.secondary_bars, p.reversal_rule)
        secondary = DowTrend(close, p.minor_bars, p.reversal_rule)

        def signal(s: Signal | None) -> dict[str, Any] | None:
            return s and {
                "ts": stamps[s.i],
                "direction": s.direction,
                "kind": s.kind,
                "close": float(close[s.i]),
                "level": s.level.price,
                "level_ts": stamps[s.level.i],
            }

        def describe(d: DowTrend) -> dict[str, Any]:
            turns = [s for s in d.signals if s.kind != "continuation"]
            return {
                "trend": d.trend,
                "signal": signal(turns[-1] if turns else None),
                "warning": signal(d.warning),
            }

        timing = None
        if secondary.trend and secondary.leg == -secondary.trend:
            timing = "dip_in_uptrend" if secondary.trend == UP else "bounce_in_downtrend"

        return {
            "primary": describe(primary) | {"correction": self._correction(primary)},
            "secondary": describe(secondary),
            "minor": {"direction": secondary.leg},
            "timing": timing,
            "volume": volume_check(f, p.volume_bars, primary.trend),
            "signals": [signal(s) for s in primary.signals],
            "swings": [
                {"ts": stamps[v.i], "price": v.price, "type": "peak" if v.side == UP else "trough"}
                for v in primary.pivots[-6:]
            ],
            "bars_used": len(f),
        }

    @staticmethod
    def _correction(d: DowTrend) -> dict[str, Any] | None:
        """How much of the last move with the primary trend has been given back."""
        move = d.last_move()
        if move is None or move[0] == move[1]:
            return None
        start, extreme = move
        share = float((extreme - d.close[-1]) / (extreme - start))
        size = "shallow" if share < 1 / 3 else "normal" if share <= 2 / 3 else "deep"
        return {"retracement": share, "size": size, "half_level": (start + extreme) / 2}


def confirm(outputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Dow's fourth tenet over several ``dow_theory`` outputs, keyed by name.

    The market's trend changes only when every average has turned the same way.
    While they disagree the previous confirmed trend stands.
    """
    events = sorted(
        (datetime.fromisoformat(s["ts"]), name, s["direction"])
        for name, out in outputs.items()
        for s in out["signals"]
        if s["kind"] != "continuation"
    )
    now = dict.fromkeys(outputs, 0)
    turned: dict[str, datetime] = {}
    trend, since, gap = 0, None, None
    for k, (ts, name, direction) in enumerate(events):
        now[name], turned[name] = direction, ts
        if k + 1 < len(events) and events[k + 1][0] == ts:
            continue  # the same bar may turn another average too
        if len(set(now.values())) == 1 and direction != trend:
            trend, since = direction, ts
            gap = (ts - min(turned.values())).days

    agree = len(set(now.values())) == 1 and trend != 0
    return {
        "trend": trend,
        "status": "confirmed" if agree else "diverging" if trend else "no_signal",
        "since": since.isoformat() if since else None,
        "days_between_signals": gap,
        "trends": now,
        "unconfirmed_by": _laggards(outputs, trend) if agree else [],
    }


def _laggards(outputs: dict[str, dict[str, Any]], trend: int) -> list[str]:
    """Who has not backed up the newest breakout with one of their own.

    The leader broke a peak made at ``level_ts``; the others must have broken
    out since that peak too (figure 2.2).
    """
    last = {
        name: [s for s in out["signals"] if s["direction"] == trend][-1]
        for name, out in outputs.items()
    }
    when = {name: datetime.fromisoformat(s["ts"]) for name, s in last.items()}
    leader = max(when, key=lambda name: when[name])
    start = datetime.fromisoformat(last[leader]["level_ts"])
    return [name for name in outputs if when[name] < start]
