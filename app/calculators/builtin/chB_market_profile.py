"""Murphy, appendix B: Market Profile (pp. 475-491, by D. Hynes).

``market_profile`` builds the profile graphic from intraday bars: each
30-minute period of a session is a letter, and every price level the period
traded at gets one TPO (time price opportunity). From the TPOs:

* the modal or fairest price, the point of control (POC), and the value
  area: the 70% of TPOs around it, built outward from the POC (p. 488);
* the initial balance: the range of the first hour (periods A and B), set by
  short-term traders, and range extension beyond it by longer-term traders,
  up (buying) or down (selling) (pp. 484, 488);
* the day type (p. 484): normal (range about the initial balance), normal
  variation (extended, up to about double), trend (extended well beyond and
  closing near the extreme), neutral (extended both ways);
* extremes (p. 486): two or more single prints at the top or bottom of the
  range, competition between short- and longer-term traders;
* TPO buying and selling (p. 488): TPOs below the POC count as buying, above
  as selling, within the value area; the larger side shows where the
  imbalance is and which way prices need to move. Not used on trend days;
* value migration (p. 489): today's value area higher than yesterday's is
  an uptrend continuing, lower a downtrend, overlapping a balance;
* a composite of the last few sessions (fig. B.5), where balance across days
  shows up.

The profile is a decision support tool, not a trading system (p. 478).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.registry import register

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class ProfileParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    period_minutes: int = Field(default=30, ge=5, le=120, description="Minutes per letter.")
    tick: float | None = Field(
        default=None, gt=0, description="Price per row; None: about 1/30 of a typical day."
    )
    value_share: float = Field(default=0.7, gt=0.2, lt=1)
    ib_periods: int = Field(default=2, ge=1, le=6, description="Periods in the initial balance.")
    composite_days: int = Field(default=5, ge=2, le=60)
    days: int = Field(default=10, ge=2, le=250, description="Sessions summarised.")


def _rows(lo: float, hi: float, tick: float) -> np.ndarray:
    eps = 1e-9  # 100.1 / 0.05 is 2001.999...
    return np.arange(np.floor(lo / tick + eps), np.floor(hi / tick + eps) + 1).astype(np.int64)


def build(bars: pd.DataFrame, tick: float, minutes: int) -> tuple[dict[int, str], list[tuple]]:
    """TPO letters per price row, and per period (letter, high, low)."""
    start = bars.index[0]
    k = ((bars.index - start).total_seconds() // (minutes * 60)).astype(int)
    tpo: dict[int, str] = {}
    periods = []
    for j, g in bars.groupby(k):
        letter = LETTERS[j % 26] if j < 26 else LETTERS[j % 26].lower()
        hi, lo = float(g["high"].max()), float(g["low"].min())
        periods.append((letter, hi, lo))
        for r in _rows(lo, hi, tick):
            tpo[r] = tpo.get(r, "") + letter
    return tpo, periods


def value_area(counts: dict[int, int], share: float) -> tuple[int, int, int]:
    """POC and the value area's lowest and highest rows."""
    rows = sorted(counts)
    total = sum(counts.values())
    mid = (rows[0] + rows[-1]) / 2
    poc = max(rows, key=lambda r: (counts[r], -abs(r - mid)))
    lo = hi = poc
    have = counts[poc]
    while have < share * total and (lo > rows[0] or hi < rows[-1]):
        up = counts.get(hi + 1, 0) + counts.get(hi + 2, 0) if hi < rows[-1] else -1
        down = counts.get(lo - 1, 0) + counts.get(lo - 2, 0) if lo > rows[0] else -1
        if up >= down:
            step = [r for r in (hi + 1, hi + 2) if r <= rows[-1]]
            hi = step[-1]
        else:
            step = [r for r in (lo - 1, lo - 2) if r >= rows[0]]
            lo = step[-1]
        have += sum(counts.get(r, 0) for r in step)
    return poc, lo, hi


def _session(bars: pd.DataFrame, p: ProfileParams, tick: float) -> dict[str, Any]:
    tpo, periods = build(bars, tick, p.period_minutes)
    counts = {r: len(s) for r, s in tpo.items()}
    poc, va_lo, va_hi = value_area(counts, p.value_share)
    rows = sorted(counts)
    ib = periods[: p.ib_periods]
    ib_hi, ib_lo = max(x[1] for x in ib), min(x[2] for x in ib)
    hi, lo = float(bars["high"].max()), float(bars["low"].min())
    close = float(bars["close"].iloc[-1])
    ext_up = [x[0] for x in periods[p.ib_periods :] if x[1] > ib_hi]
    ext_down = [x[0] for x in periods[p.ib_periods :] if x[2] < ib_lo]
    ib_range = max(ib_hi - ib_lo, tick)
    rng = hi - lo
    near_top, near_bottom = close >= hi - 0.2 * rng, close <= lo + 0.2 * rng
    if ext_up and ext_down:
        kind = "neutral"
    elif not ext_up and not ext_down or rng <= 1.15 * ib_range:
        kind = "normal"
    elif rng > 2 * ib_range and ((ext_up and near_top) or (ext_down and near_bottom)):
        kind = "trend"
    else:
        kind = "normal_variation"

    def tail(seq):
        k = 0
        for r in seq:
            if counts[r] != 1:
                break
            k += 1
        return k

    top_singles, bottom_singles = tail(rows[::-1]), tail(rows)
    selling = sum(counts[r] for r in rows if poc < r <= va_hi)
    buying = sum(counts[r] for r in rows if va_lo <= r < poc)
    return {
        "date": str(bars.index[0].date()),
        "open": float(bars["open"].iloc[0]), "high": hi, "low": lo, "close": close,
        "poc": float(poc * tick),
        "value_area_high": float(va_hi * tick), "value_area_low": float(va_lo * tick),
        "initial_balance": {"high": ib_hi, "low": ib_lo},
        "range_extension": {"up": ext_up, "down": ext_down},
        "range_to_initial_balance": _num(rng / ib_range),
        "day_type": kind,
        "extremes": {
            "selling_tail_rows": top_singles, "buying_tail_rows": bottom_singles,
            "selling_extreme": top_singles >= 2, "buying_extreme": bottom_singles >= 2,
        },
        "tpo": {
            "total": sum(counts.values()), "buying": buying, "selling": selling,
            "imbalance": None if kind == "trend" or buying == selling
            else ("buy_side" if buying > selling else "sell_side"),
        },
        "periods": len(periods),
        "_counts": counts,
    }  # fmt: skip


def _migration(today: dict, before: dict) -> str:
    if today["value_area_low"] > before["value_area_high"]:
        return "higher"
    if today["value_area_high"] < before["value_area_low"]:
        return "lower"
    if (
        today["value_area_low"] > before["value_area_low"]
        and today["value_area_high"] > before["value_area_high"]
    ):
        return "overlapping_higher"
    if (
        today["value_area_low"] < before["value_area_low"]
        and today["value_area_high"] < before["value_area_high"]
    ):
        return "overlapping_lower"
    return "overlapping"


@register
class MarketProfile(Calculator[ProfileParams]):
    id = "market_profile"
    title = "Market profile (Murphy appendix B)"
    description = (
        "From intraday bars: TPO profile per session, point of control, 70% value area, initial "
        "balance and range extension, day type (normal, normal variation, trend, neutral), "
        "single-print extremes, TPO buying and selling, value migration against the previous "
        "session, and a composite of recent sessions."
    )
    kind = "indicator"
    Params = ProfileParams

    def warmup(self, p: ProfileParams) -> int:
        return (max(p.days, p.composite_days) + 1) * 400

    def min_bars(self, p: ProfileParams) -> int:
        return 2

    def compute(self, frame: pd.DataFrame, p: ProfileParams) -> dict[str, Any]:
        day = frame.index.normalize()
        if pd.Series(day).value_counts().max() < 2:
            raise ValueError("market_profile needs intraday bars (several per session)")
        step = np.median(np.diff(frame.index.asi8)[day[1:] == day[:-1]]) / 60e9
        if step > p.period_minutes:
            raise ValueError(
                f"bars of {step:g} minutes are longer than a {p.period_minutes}-minute period"
            )
        dates = day.unique()[-max(p.days, p.composite_days) :]
        f = frame[day >= dates[0]]
        day = f.index.normalize()
        tick = p.tick
        if tick is None:
            daily = f.groupby(day).agg(h=("high", "max"), lo=("low", "min"))
            raw = float(np.median(daily.h - daily.lo)) / 30
            mag = 10 ** np.floor(np.log10(raw)) if raw > 0 else 0.05
            tick = float(min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda t: abs(t - raw)))
        sessions = [_session(f[day == d], p, tick) for d in dates]
        for a, b in zip(sessions, sessions[1:], strict=False):
            b["value_migration"] = _migration(b, a)
            prev_hi, prev_lo = a["value_area_high"], a["value_area_low"]
            ext = b["range_extension"]
            b["activity"] = (
                "initiating_buying" if ext["up"] and b["high"] > prev_hi
                else "initiating_selling" if ext["down"] and b["low"] < prev_lo
                else "responsive_buying" if ext["up"] and b["high"] <= prev_lo
                else "responsive_selling" if ext["down"] and b["low"] >= prev_hi
                else None
            )  # fmt: skip
        composite: dict[int, int] = {}
        for s in sessions[-p.composite_days :]:
            for r, n in s["_counts"].items():
                composite[r] = composite.get(r, 0) + n
        poc, lo, hi = value_area(composite, p.value_share)
        latest = sessions[-1]
        close = latest["close"]
        for s in sessions:
            s.pop("_counts")
        return {
            "tick": tick,
            "latest": latest,
            "close_vs_value": "above" if close > latest["value_area_high"]
            else "below" if close < latest["value_area_low"] else "inside",
            "composite": {
                "sessions": min(p.composite_days, len(sessions)),
                "poc": float(poc * tick),
                "value_area_high": float(hi * tick), "value_area_low": float(lo * tick),
            },
            "sessions": sessions[-p.days : -1],
        }  # fmt: skip
