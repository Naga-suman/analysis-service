"""Murphy, ch. 16: Money Management and Trading Tactics (pp. 393-411).

* ``trade_plan``: the tactics of pp. 400-404 for one side of the market:
  - protective stop just beyond a *valid* support (long) or resistance
    (short), not an arbitrary distance (p. 403), with the swing-low, gap and
    volatility alternatives so the stop can be tighter or looser (p. 397);
  - first target at the next resistance (support), and the reward-to-risk
    ratio against the 3 to 1 the book asks for (p. 398);
  - the 40-60% retracement zone of the last swing to buy dips or sell
    rallies in (p. 402), and the nearest open gap (p. 402);
  - whether the side agrees with the intermediate trend (rule 1, p. 408);
  - sizing, only when ``equity`` is given: risk per trade at most
    ``max_risk_pct`` of equity (5% in the book, p. 396) and the position at
    most ``max_commit_pct`` (10-15%). Sizing a real order needs the account
    and open positions, which this service does not have: the decision
    service should own it, so this is a cap, not an order.
* ``intraday_pivots``: the seven pivot points of p. 407 (previous day's high,
  low and close; today's open, high and low) and the signals of p. 408, on
  intraday bars. Also the floor-trader pivots (not from the book; common on
  Indian desks).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from datetime import time as dtime
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp, degree, zones
from app.calculators.registry import register
from app.calculators.swings import DOWN, UP, atr, find_swings


class PlanParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    side: Literal["auto", "long", "short"] = Field(
        default="auto", description="auto: the intermediate trend's side."
    )
    entry: float | None = Field(
        default=None, gt=0, description="Planned entry; None: the last close."
    )
    swing_bars: int = Field(
        default=10, ge=2, le=200, description="Swings for support, resistance and trend."
    )
    zone_atr: float = Field(
        default=0.5, ge=0, le=5, description="Pivots this close (in ATRs) make one level."
    )
    stop_buffer_atr: float = Field(
        default=0.25, ge=0, le=5, description="Stop this far beyond the level."
    )
    volatility_stop_atr: float = Field(default=2.0, gt=0, le=10)
    min_reward_risk: float = Field(default=3.0, gt=0, le=20)
    equity: float | None = Field(default=None, gt=0, description="Account size; None: no sizing.")
    max_risk_pct: float = Field(
        default=5.0, gt=0, le=100, description="Loss at the stop, % of equity."
    )
    max_commit_pct: float = Field(
        default=15.0, gt=0, le=100, description="Position value, % of equity."
    )
    lot_size: int = Field(default=1, ge=1, le=1_000_000)
    history: int = Field(default=500, ge=50, le=10_000)


def open_gaps(high: np.ndarray, low: np.ndarray) -> list[tuple[int, float, float]]:
    """Gaps not yet filled: (bar, lower edge, upper edge)."""
    out = []
    n = len(high)
    later_low = np.minimum.accumulate(low[::-1])[::-1]
    later_high = np.maximum.accumulate(high[::-1])[::-1]
    for i in range(1, n):
        after_low = later_low[i + 1] if i + 1 < n else np.inf
        after_high = later_high[i + 1] if i + 1 < n else -np.inf
        if low[i] > high[i - 1] and min(after_low, low[i]) > high[i - 1]:
            out.append((i, float(high[i - 1]), float(min(low[i], after_low))))
        elif high[i] < low[i - 1] and max(after_high, high[i]) < low[i - 1]:
            out.append((i, float(max(high[i], after_high)), float(low[i - 1])))
    return out


@register
class TradePlan(Calculator[PlanParams]):
    id = "trade_plan"
    title = "Trade plan: stop at valid support, target, reward to risk, size cap (Murphy ch. 16)"
    description = (
        "For a long or short: a protective stop beyond the nearest valid support or resistance "
        "(with swing, gap and volatility alternatives), the first target at the next level, the "
        "reward-to-risk ratio against 3 to 1, the 40-60% retracement zone, agreement with the "
        "intermediate trend, and, given equity, a position-size cap."
    )
    kind = "signal"
    Params = PlanParams

    def warmup(self, p: PlanParams) -> int:
        return p.history

    def min_bars(self, p: PlanParams) -> int:
        return 4 * p.swing_bars

    def compute(self, frame: pd.DataFrame, p: PlanParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        sw = find_swings(high, low, close, p.swing_bars)
        trend = degree(f, sw, 0.0)
        side = p.side
        if side == "auto":
            side = (
                "long"
                if trend["direction"] == UP
                else "short"
                if trend["direction"] == DOWN
                else None
            )
        a = float(atr(high, low, close)[-1])
        entry = p.entry or float(close[-1])
        out: dict[str, Any] = {
            "side": side, "entry": entry, "atr": a,
            "intermediate_trend": trend["direction"], "trend_status": trend["status"],
        }  # fmt: skip
        if side is None:
            return out | {"note": "no intermediate trend: give side to plan anyway"}
        d = 1 if side == "long" else -1
        out["with_trend"] = trend["direction"] == d

        levels = zones([q for q in sw.pivots if q.confirmed], p.zone_atr * a)
        below = [z for z in levels if z.high < entry]
        above = [z for z in levels if z.low > entry]
        if d > 0:
            level = max(below, key=lambda z: z.high) if below else None
            stop = level.low - p.stop_buffer_atr * a if level else None
            target = min(above, key=lambda z: z.low).low if above else None
        else:
            level = min(above, key=lambda z: z.low) if above else None
            stop = level.high + p.stop_buffer_atr * a if level else None
            target = max(below, key=lambda z: z.high).high if below else None

        def describe(z):
            if z is None:
                return None
            last = max(q.i for q in z.pivots)
            return {
                "low": z.low,
                "high": z.high,
                "touches": len(z.pivots),
                "last_ts": _stamp(f, last),
            }

        last_swing = [q for q in sw.pivots if q.side == (DOWN if d > 0 else UP)]
        swing_stop = (last_swing[-1].price - d * p.stop_buffer_atr * a) if last_swing else None
        if swing_stop is not None and (swing_stop - entry) * d >= 0:
            swing_stop = None
        gaps = [g for g in open_gaps(high, low) if (g[2] < entry if d > 0 else g[1] > entry)]
        gap = max(gaps, key=lambda g: g[2] * d) if gaps else None
        alternatives = {
            "swing": swing_stop,
            "gap": None
            if gap is None
            else float((gap[1] if d > 0 else gap[2]) - d * p.stop_buffer_atr * a),
            "volatility": entry - d * p.volatility_stop_atr * a,
        }
        risk = abs(entry - stop) if stop is not None else None
        reward = abs(target - entry) if target is not None else None
        rr = reward / risk if risk and reward is not None else None
        out |= {
            "stop": _num(stop) if stop is not None else None,
            "stop_level": describe(level),
            "risk_pct": _num(risk / entry * 100) if risk else None,
            "stop_alternatives": alternatives,
            "target": target,
            "target_note": None
            if target is not None
            else "no level beyond: price is in new ground",
            "reward_risk": _num(rr) if rr is not None else None,
            "meets_reward_risk": None if rr is None else rr >= p.min_reward_risk,
            "open_gap": None
            if gap is None
            else {"ts": _stamp(f, gap[0]), "low": gap[1], "high": gap[2]},
            "retracement_zone": self._retrace(f, sw, d, entry),
        }
        if p.equity and risk:
            units_risk = p.equity * p.max_risk_pct / 100 / risk
            units_commit = p.equity * p.max_commit_pct / 100 / entry
            units = int(min(units_risk, units_commit) // p.lot_size) * p.lot_size
            out["size_cap"] = {
                "units": units, "lots": units // p.lot_size,
                "bound_by": "risk" if units_risk < units_commit else "commitment",
                "loss_at_stop": units * risk, "value": units * entry,
            }  # fmt: skip
        return out

    @staticmethod
    def _retrace(f, sw, d, entry) -> dict[str, Any] | None:
        piv = sw.pivots
        # the last completed swing in the trade's direction: trough -> peak for a long
        for k in range(len(piv) - 1, 0, -1):
            a, b = piv[k - 1], piv[k]
            if (b.side == UP) == (d > 0) and a.side != b.side:
                lo, hi = (a.price, b.price) if d > 0 else (b.price, a.price)
                span = hi - lo
                z = (
                    (hi - 0.6 * span, hi - 0.4 * span)
                    if d > 0
                    else (lo + 0.4 * span, lo + 0.6 * span)
                )
                return {
                    "swing_from_ts": _stamp(f, a.i), "swing_to_ts": _stamp(f, b.i),
                    "low": float(z[0]), "high": float(z[1]),
                    "entry_inside": bool(z[0] <= entry <= z[1]),
                }  # fmt: skip
        return None


class PivotParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quiet_minutes: int = Field(
        default=30, ge=0, le=180, description="No action this long after the open."
    )
    late_minutes: int = Field(
        default=35, ge=1, le=180, description="The late window before the close."
    )
    session_close: str = Field(default="15:30", pattern=r"^\d{2}:\d{2}$")
    days: int = Field(default=60, ge=2, le=2000)
    max_signals: int = Field(default=20, ge=1, le=500)


@register
class IntradayPivots(Calculator[PivotParams]):
    id = "intraday_pivots"
    title = "Intraday pivot points (Murphy ch. 16)"
    description = (
        "The seven pivots (previous day's high, low, close; today's open, high, low) and the "
        "buy and sell stops of p. 408: above yesterday's high after an open above yesterday's "
        "close, or above today's high in the last 35 minutes; confirmed by a close above both "
        "yesterday's close and today's open. Also the floor-trader pivots. Needs intraday bars."
    )
    kind = "signal"
    Params = PivotParams

    def warmup(self, p: PivotParams) -> int:
        # 375 one-minute bars a day, capped below MAX_BARS (40 days of minutes).
        return min((p.days + 1) * 375, 15_000)

    def min_bars(self, p: PivotParams) -> int:
        return 2

    def compute(self, frame: pd.DataFrame, p: PivotParams) -> dict[str, Any]:
        day = frame.index.normalize()
        if pd.Series(day).value_counts().max() < 2:
            raise ValueError("intraday_pivots needs intraday bars (several per day)")
        dates = day.unique()[-(p.days + 1) :]
        f = frame[day >= dates[0]]
        day = f.index.normalize()
        hh, mm = (int(x) for x in p.session_close.split(":"))
        close_t = dtime(hh, mm)
        late_from = (datetime(2000, 1, 1, hh, mm) - timedelta(minutes=p.late_minutes)).time()
        gaps = np.diff(f.index.asi8)[day[1:] == day[:-1]]
        step = np.timedelta64(int(np.median(gaps)), "ns")
        daily = f.groupby(day).agg(open=("open", "first"), high=("high", "max"),
                                   low=("low", "min"), close=("close", "last"))  # fmt: skip
        signals = []
        for k in range(1, len(dates)):
            prev = daily.loc[dates[k - 1]]
            bars = f[day == dates[k]]
            sig = self._day(bars, prev, p, late_from, step, close_t)
            if sig:
                signals.append(sig)
        prev, today = daily.iloc[-2], daily.iloc[-1]
        pp = (prev.high + prev.low + prev.close) / 3
        done = [s for s in signals if s["complete"]]
        latest_day = dates[-1]
        return {
            "pivots": {
                "previous_high": float(prev.high), "previous_low": float(prev.low),
                "previous_close": float(prev.close), "open": float(today.open),
                "high": float(today.high), "low": float(today.low),
            },
            "floor": {
                "pivot": float(pp), "r1": float(2 * pp - prev.low), "s1": float(2 * pp - prev.high),
                "r2": float(pp + prev.high - prev.low), "s2": float(pp - (prev.high - prev.low)),
            },
            "opened": "above_previous_close" if today.open > prev.close else "below_previous_close",
            "today": next((s for s in signals if s["date"] == str(latest_day.date())), None),
            "signals": signals[-p.max_signals :],
            "stats": {
                "days": len(dates) - 1, "signals": len(signals),
                "confirmed_share": _num(np.mean([s["confirmed"] for s in done])) if done else None,
                "mean_return_pct": _num(np.mean([s["return_pct"] for s in done])) if done else None,
            },
        }  # fmt: skip

    @staticmethod
    def _day(
        bars, prev, p: PivotParams, late_from: dtime, step, close_t: dtime
    ) -> dict[str, Any] | None:
        o = bars["open"].to_numpy(dtype=float)
        h = bars["high"].to_numpy(dtype=float)
        lo = bars["low"].to_numpy(dtype=float)
        c = bars["close"].to_numpy(dtype=float)
        t0 = bars.index[0]
        day_open = o[0]
        quiet_until = t0 + np.timedelta64(p.quiet_minutes, "m")
        up_setup = prev.close < day_open < prev.high
        down_setup = prev.low < day_open < prev.close
        for i in range(1, len(bars)):
            ts = bars.index[i]
            if ts < quiet_until:
                continue
            day_high, day_low = h[:i].max(), lo[:i].min()
            late = ts.time() >= late_from
            d = 0
            if up_setup and h[i] > prev.high:
                d, trigger, stop, why = 1, prev.high, day_low, "above_previous_high"
            elif down_setup and lo[i] < prev.low:
                d, trigger, stop, why = -1, prev.low, day_high, "below_previous_low"
            elif late and h[i] > day_high:
                d, trigger, stop, why = 1, day_high, day_open, "late_above_day_high"
            elif late and lo[i] < day_low:
                d, trigger, stop, why = -1, day_low, day_open, "late_below_day_low"
            if not d:
                continue
            fill = max(trigger, o[i]) if d > 0 else min(trigger, o[i])
            # The order inside a bar is unknown: if the entry bar also reached the stop, assume
            # the stop came after the fill (the worse case). A gap through it fills at the open.
            hit = np.flatnonzero(lo[i:] < stop) if d > 0 else np.flatnonzero(h[i:] > stop)
            stopped = len(hit) > 0
            if stopped:
                j = i + hit[0]
                stop_fill = stop if j == i else (min(stop, o[j]) if d > 0 else max(stop, o[j]))
            final = c[-1]
            complete = (bars.index[-1] + step).time() >= close_t
            if d > 0:
                confirmed = bool(final > prev.close and final > day_open)
            else:
                confirmed = bool(final < prev.close and final < day_open)
            exit_px = stop_fill if stopped else final
            return {
                "date": str(ts.date()), "time": ts.strftime("%H:%M"), "direction": d, "rule": why,
                "fill": float(fill), "stop": float(stop),
                "minutes_after_open": int((ts - t0).total_seconds() // 60),
                "complete": complete, "stopped": stopped,
                "confirmed": confirmed if complete else None,
                "return_pct": float((exit_px / fill - 1) * 100 * d)
                if complete or stopped else None,
            }  # fmt: skip
        return None
