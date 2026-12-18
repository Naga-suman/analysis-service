"""Murphy, ch. 12: Japanese Candlesticks (Greg Morris, pp. 297-317): ``candle_patterns``.

Candle lines (p. 299): long and short days against the average body, spinning
tops, doji (long-legged, gravestone, dragonfly). Patterns of one to five lines
from the chapter's catalogue (pp. 309-317), each tied to the trend before it:
a bullish reversal pattern only exists in a downtrend, a bearish one only in an
uptrend, and a continuation pattern only in the trend it continues (pp. 301,
304). The trend is the close against a short average (10 bars, p. 302).

Filtered patterns (Morris, p. 306): a reversal pattern is kept only when an
oscillator is in its presignal area at the pattern's last bar: stochastic %D
below 20 for bullish, above 80 for bearish (RSI, CCI or %R work too). That
removes many premature patterns.

Exact equality (doji, equal closes) does not exist in real prices, so every
"equal" here is within a share of the average body (p. 306).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.averages import moving_average
from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.builtin.ch10_oscillators import SPEC, OscillatorParams, _lines
from app.calculators.registry import register


class CandleParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    average_bars: int = Field(default=10, ge=3, le=100, description="Bars for the average body.")
    long_body: float = Field(
        default=1.3, gt=1, le=5, description="Long day: body this many average bodies."
    )
    short_body: float = Field(
        default=0.5, gt=0, lt=1, description="Short day: body below this share of the average."
    )
    doji: float = Field(
        default=0.1, gt=0, le=0.3, description="Doji: body at most this share of the range."
    )
    shadow: float = Field(
        default=2.0, ge=1, le=5, description="Hammer-type shadow: this many bodies."
    )
    equal: float = Field(
        default=0.1,
        gt=0,
        le=1,
        description="'Equal' prices: within this share of the average body.",
    )
    trend_length: int = Field(default=10, ge=2, le=200)
    filter: Literal["stochastic", "rsi", "cci", "williams_r", "none"] = Field(
        default="stochastic", description="Oscillator for filtered patterns (Morris)."
    )
    lookback: int = Field(default=250, ge=1, le=5000)
    only_filtered: bool = Field(
        default=False, description="Return only reversal patterns that pass the filter."
    )
    max_patterns: int = Field(default=30, ge=1, le=1000)


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return x
    out = np.full(len(x), np.nan)
    out[k:] = x[:-k]
    return out


class Bars:
    """Candle measurements for every bar, shiftable: ``self[k]`` is the bar k before."""

    def __init__(self, f: pd.DataFrame, p: CandleParams) -> None:
        o, h, l, c = (f[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))  # noqa: E741
        body = np.abs(c - o)
        rng = h - l
        avg = _shift(pd.Series(body).rolling(p.average_bars).mean().to_numpy(), 1)
        self.base = dict(
            o=o, h=h, l=l, c=c, body=body, rng=rng, avg=avg,
            top=np.maximum(o, c), bot=np.minimum(o, c),
            up=h - np.maximum(o, c), lo=np.minimum(o, c) - l,
        )  # fmt: skip
        self.p = p

    def __getitem__(self, k: int) -> SimpleNamespace:
        b = {key: _shift(v, k) for key, v in self.base.items()}
        p = self.p
        with np.errstate(invalid="ignore"):
            b["white"] = b["c"] > b["o"]
            b["black"] = b["c"] < b["o"]
            b["long"] = b["body"] >= p.long_body * b["avg"]
            b["short"] = b["body"] <= p.short_body * b["avg"]
            b["doji"] = b["body"] <= p.doji * b["rng"]
            b["mid"] = (b["o"] + b["c"]) / 2
            b["tol"] = p.equal * b["avg"]
            b["marubozu"] = (b["up"] <= b["tol"]) & (b["lo"] <= b["tol"]) & b["long"]
        return SimpleNamespace(**b)


def _near(x: np.ndarray, y: np.ndarray, tol: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.abs(x - y) <= tol


def _patterns(bars: Bars) -> dict[str, tuple[int, str, int, np.ndarray]]:
    """name -> (direction, kind, number of bars, condition at the last bar)."""
    p = bars.p
    a0 = bars[0]
    a1, b1 = bars[1], bars[0]
    a2, b2, c2 = bars[2], bars[1], bars[0]
    out: dict[str, tuple[int, str, int, np.ndarray]] = {}

    def add(name: str, d: int, kind: str, n: int, cond: np.ndarray) -> None:
        out[name] = (d, kind, n, np.nan_to_num(cond).astype(bool))

    with np.errstate(invalid="ignore"):
        x = a0
        small_top = (x.body > 0) & (x.lo >= p.shadow * x.body) & (x.up <= 0.1 * x.rng) & ~x.doji
        small_bot = (x.body > 0) & (x.up >= p.shadow * x.body) & (x.lo <= 0.1 * x.rng) & ~x.doji
        add("hammer", 1, "reversal", 1, small_top)
        add("hanging_man", -1, "reversal", 1, small_top)
        add("inverted_hammer", 1, "reversal", 1, small_bot & (x.top < bars[1].bot))
        add("shooting_star", -1, "reversal", 1, small_bot & (x.bot > bars[1].top))
        add(
            "belt_hold_bullish",
            1,
            "reversal",
            1,
            x.white & x.long & (x.lo <= x.tol) & (x.o < bars[1].l),
        )
        add(
            "belt_hold_bearish",
            -1,
            "reversal",
            1,
            x.black & x.long & (x.up <= x.tol) & (x.o > bars[1].h),
        )
        add(
            "dragonfly_doji",
            1,
            "reversal",
            1,
            x.doji & (x.up <= 0.1 * x.rng) & (x.lo >= 0.6 * x.rng),
        )
        add(
            "gravestone_doji",
            -1,
            "reversal",
            1,
            x.doji & (x.lo <= 0.1 * x.rng) & (x.up >= 0.6 * x.rng),
        )

        # Two lines.
        a, b = a1, b1
        add(
            "engulfing_bullish",
            1,
            "reversal",
            2,
            a.black & b.white & (b.top > a.top) & (b.bot < a.bot),
        )
        add(
            "engulfing_bearish",
            -1,
            "reversal",
            2,
            a.white & b.black & (b.top > a.top) & (b.bot < a.bot),
        )
        inside = (b.top < a.top) & (b.bot > a.bot) & a.long
        add("harami_bullish", 1, "reversal", 2, inside & a.black & b.short & ~b.doji)
        add("harami_bearish", -1, "reversal", 2, inside & a.white & b.short & ~b.doji)
        add("harami_cross_bullish", 1, "reversal", 2, inside & a.black & b.doji)
        add("harami_cross_bearish", -1, "reversal", 2, inside & a.white & b.doji)
        add("piercing_line", 1, "reversal", 2,
            a.black & a.long & b.white & (b.o < a.l) & (b.c > a.mid) & (b.c < a.o))  # fmt: skip
        add("dark_cloud_cover", -1, "reversal", 2,
            a.white & a.long & b.black & (b.o > a.h) & (b.c < a.mid) & (b.c > a.o))  # fmt: skip
        add("doji_star_bullish", 1, "reversal", 2, a.black & a.long & b.doji & (b.top < a.bot))
        add("doji_star_bearish", -1, "reversal", 2, a.white & a.long & b.doji & (b.bot > a.top))
        add("meeting_lines_bullish", 1, "reversal", 2,
            a.black & a.long & b.white & b.long & _near(a.c, b.c, a.tol))  # fmt: skip
        add("meeting_lines_bearish", -1, "reversal", 2,
            a.white & a.long & b.black & b.long & _near(a.c, b.c, a.tol))  # fmt: skip
        add(
            "kicking_bullish",
            1,
            "reversal",
            2,
            a.black & a.marubozu & b.white & b.marubozu & (b.l > a.h),
        )
        add(
            "kicking_bearish",
            -1,
            "reversal",
            2,
            a.white & a.marubozu & b.black & b.marubozu & (b.h < a.l),
        )
        add("homing_pigeon", 1, "reversal", 2, a.black & a.long & b.black & b.short & inside)
        add("matching_low", 1, "reversal", 2, a.black & b.black & _near(a.c, b.c, a.tol))
        add("matching_high", -1, "reversal", 2, a.white & b.white & _near(a.c, b.c, a.tol))
        add("separating_lines_bullish", 1, "continuation", 2,
            a.black & b.white & b.long & _near(a.o, b.o, a.tol))  # fmt: skip
        add("separating_lines_bearish", -1, "continuation", 2,
            a.white & b.black & b.long & _near(a.o, b.o, a.tol))  # fmt: skip
        add(
            "on_neck",
            -1,
            "continuation",
            2,
            a.black & a.long & b.white & (b.o < a.l) & _near(b.c, a.l, a.tol),
        )
        add("in_neck", -1, "continuation", 2,
            a.black & a.long & b.white & (b.o < a.l) & (b.c > a.c)
            & (b.c <= a.c + 0.2 * a.body))  # fmt: skip

        # Three lines.
        a, b, c = a2, b2, c2
        star_dn = b.short & (b.top < a.bot)
        star_up = b.short & (b.bot > a.top)
        add("morning_star", 1, "reversal", 3,
            a.black & a.long & star_dn & ~b.doji & c.white & (c.c > a.mid))  # fmt: skip
        add("evening_star", -1, "reversal", 3,
            a.white & a.long & star_up & ~b.doji & c.black & (c.c < a.mid))  # fmt: skip
        add("morning_doji_star", 1, "reversal", 3,
            a.black & a.long & b.doji & (b.top < a.bot) & c.white & (c.c > a.mid))  # fmt: skip
        add("evening_doji_star", -1, "reversal", 3,
            a.white & a.long & b.doji & (b.bot > a.top) & c.black & (c.c < a.mid))  # fmt: skip
        add("abandoned_baby_bullish", 1, "reversal", 3,
            a.black & b.doji & (b.h < a.l) & c.white & (c.l > b.h))  # fmt: skip
        add("abandoned_baby_bearish", -1, "reversal", 3,
            a.white & b.doji & (b.l > a.h) & c.black & (c.h < b.l))  # fmt: skip
        soldiers = (a.white & b.white & c.white & a.long & b.long & c.long
                    & (b.c > a.c) & (c.c > b.c) & (b.o > a.o) & (b.o < a.c)
                    & (c.o > b.o) & (c.o < b.c))  # fmt: skip
        crows = (a.black & b.black & c.black & a.long & b.long & c.long
                 & (b.c < a.c) & (c.c < b.c) & (b.o < a.o) & (b.o > a.c)
                 & (c.o < b.o) & (c.o > b.c))  # fmt: skip
        add("three_white_soldiers", 1, "reversal", 3, soldiers)
        add("three_black_crows", -1, "reversal", 3, crows)
        add("identical_three_crows", -1, "reversal", 3,
            crows & _near(b.o, a.c, a.tol) & _near(c.o, b.c, b.tol))  # fmt: skip
        inside2 = (b.top < a.top) & (b.bot > a.bot) & a.long
        add("three_inside_up", 1, "reversal", 3, inside2 & a.black & b.white & (c.c > a.o))
        add("three_inside_down", -1, "reversal", 3, inside2 & a.white & b.black & (c.c < a.o))
        engulf_up = a.black & b.white & (b.top > a.top) & (b.bot < a.bot)
        engulf_dn = a.white & b.black & (b.top > a.top) & (b.bot < a.bot)
        add("three_outside_up", 1, "reversal", 3, engulf_up & (c.c > b.c))
        add("three_outside_down", -1, "reversal", 3, engulf_dn & (c.c < b.c))
        add(
            "tri_star_bullish",
            1,
            "reversal",
            3,
            a.doji & b.doji & c.doji & (b.top < a.bot) & (b.top < c.bot),
        )
        add(
            "tri_star_bearish",
            -1,
            "reversal",
            3,
            a.doji & b.doji & c.doji & (b.bot > a.top) & (b.bot > c.top),
        )
        add("upside_gap_two_crows", -1, "reversal", 3,
            a.white & a.long & b.black & (b.bot > a.top) & c.black & (c.o > b.o) & (c.c < b.c)
            & (c.c > a.c))  # fmt: skip
        add("two_crows", -1, "reversal", 3,
            a.white & a.long & b.black & (b.bot > a.top) & c.black & (c.o < b.o) & (c.o > b.c)
            & (c.c < a.c) & (c.c > a.o))  # fmt: skip
        add("deliberation", -1, "reversal", 3,
            a.white & a.long & b.white & b.long & (b.c > a.c) & c.white & c.short
            & (c.o >= b.c - b.tol))  # fmt: skip
        add("stick_sandwich", 1, "reversal", 3,
            a.black & b.white & (b.bot > a.c) & c.black & _near(c.c, a.c, a.tol))  # fmt: skip
        add("upside_tasuki_gap", 1, "continuation", 3,
            a.white & b.white & (b.bot > a.top) & c.black & (c.o < b.c) & (c.o > b.o)
            & (c.c < b.bot) & (c.c > a.top))  # fmt: skip
        add("downside_tasuki_gap", -1, "continuation", 3,
            a.black & b.black & (b.top < a.bot) & c.white & (c.o > b.c) & (c.o < b.o)
            & (c.c > b.top) & (c.c < a.bot))  # fmt: skip

        # Four lines.
        a, b, c, d = bars[3], bars[2], bars[1], bars[0]
        up3 = a.white & b.white & c.white & (b.c > a.c) & (c.c > b.c)
        dn3 = a.black & b.black & c.black & (b.c < a.c) & (c.c < b.c)
        add(
            "three_line_strike_bullish",
            1,
            "continuation",
            4,
            up3 & d.black & (d.o > c.c) & (d.c < a.o),
        )
        add(
            "three_line_strike_bearish",
            -1,
            "continuation",
            4,
            dn3 & d.white & (d.o < c.c) & (d.c > a.o),
        )

        # Five lines.
        a, b, c, d, e = bars[4], bars[3], bars[2], bars[1], bars[0]
        rest_in = ((b.top < a.h) & (b.bot > a.l) & (c.top < a.h) & (c.bot > a.l)
                   & (d.top < a.h) & (d.bot > a.l) & b.short & c.short & d.short)  # fmt: skip
        add("rising_three_methods", 1, "continuation", 5,
            a.white & a.long & rest_in & (d.c < b.c) & e.white & e.long & (e.c > a.c))  # fmt: skip
        add("falling_three_methods", -1, "continuation", 5,
            a.black & a.long & rest_in & (d.c > b.c) & e.black & e.long & (e.c < a.c))  # fmt: skip
        add("breakaway_bullish", 1, "reversal", 5,
            a.black & a.long & b.black & (b.top < a.bot) & (c.c < b.c) & (d.c < c.c) & e.white
            & (e.c > b.top) & (e.c < a.bot))  # fmt: skip
        add("breakaway_bearish", -1, "reversal", 5,
            a.white & a.long & b.white & (b.bot > a.top) & (c.c > b.c) & (d.c > c.c) & e.black
            & (e.c < b.bot) & (e.c > a.top))  # fmt: skip
    return out


def _filter_line(f: pd.DataFrame, kind: str) -> tuple[np.ndarray, float, float] | None:
    if kind == "none":
        return None
    p = OscillatorParams(type=kind)
    osc, sig = _lines(f, p)
    lower, upper = SPEC[kind]["zones"]
    # Stochastics: %D (the signal line) decides the presignal area (p. 307).
    return (sig if sig is not None else osc), lower, upper


@register
class CandlePatterns(Calculator[CandleParams]):
    id = "candle_patterns"
    title = "Japanese candle patterns, trend-qualified and filtered (Murphy ch. 12)"
    description = (
        "Over 50 one to five line candle patterns from the chapter's catalogue, each only where "
        "the prior trend allows it, with Morris's filter (oscillator in its presignal area) "
        "and next-bar confirmation; plus the latest candle's anatomy."
    )
    kind = "pattern"
    Params = CandleParams

    def warmup(self, p: CandleParams) -> int:
        return max(p.average_bars, p.trend_length, 30) + 5 + p.lookback

    def min_bars(self, p: CandleParams) -> int:
        return p.average_bars + 2

    def compute(self, frame: pd.DataFrame, p: CandleParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        n = len(f)
        close = f["close"].to_numpy(dtype=float)
        bars = Bars(f, p)
        pats = _patterns(bars)
        ma = moving_average(close, p.trend_length)
        with np.errstate(invalid="ignore"):
            trend = np.nan_to_num(np.sign(close - ma)).astype(int)
        filt = _filter_line(f, p.filter)
        found = []
        for name, (d, kind, k, cond) in pats.items():
            for i in np.flatnonzero(cond):
                if i < max(n - p.lookback, k):
                    continue
                before = trend[i - k]  # the trend into the pattern's first line
                need = -d if kind == "reversal" else d
                if before != need:
                    continue
                e: dict[str, Any] = {
                    "bar": int(i), "ts": _stamp(f, i), "pattern": name, "direction": d,
                    "kind": kind,
                    "bars": k, "start_ts": _stamp(f, i - k + 1), "close": float(close[i]),
                }  # fmt: skip
                if filt is not None and kind == "reversal":
                    line, lo, hi = filt
                    v = line[i]
                    e["filter_value"] = _num(v)
                    e["filtered"] = bool(np.isfinite(v) and (v <= lo if d > 0 else v >= hi))
                else:
                    e["filtered"] = None
                if i + 1 < n:
                    e["confirmed"] = bool(np.sign(close[i + 1] - close[i]) == d)
                else:
                    e["confirmed"] = None  # the next bar will tell
                found.append(e)
        found.sort(key=lambda e: (e["bar"], e["pattern"]))
        if p.only_filtered:
            found = [e for e in found if e["filtered"]]
        for e in found:
            e["bars_ago"] = n - 1 - e.pop("bar")
        last_bar = [e for e in found if e["bars_ago"] == 0]
        return {
            "latest_candle": _anatomy(bars, n - 1),
            "trend": int(trend[-1]),
            "on_last_bar": last_bar,
            "patterns": found[-p.max_patterns :],
            "count": len(found),
        }


def _anatomy(bars: Bars, i: int) -> dict[str, Any]:
    x = bars[0]
    if not np.isfinite(x.avg[i]):
        size = None
    elif x.long[i]:
        size = "long"
    elif x.short[i]:
        size = "short"
    else:
        size = "normal"
    kind = None
    if x.doji[i]:
        if x.up[i] <= 0.1 * x.rng[i]:
            kind = "dragonfly_doji"
        elif x.lo[i] <= 0.1 * x.rng[i]:
            kind = "gravestone_doji"
        elif x.up[i] >= 0.3 * x.rng[i] and x.lo[i] >= 0.3 * x.rng[i]:
            kind = "long_legged_doji"
        else:
            kind = "doji"
    elif x.short[i] and x.up[i] > x.body[i] and x.lo[i] > x.body[i]:
        kind = "spinning_top"
    elif x.marubozu[i]:
        kind = "marubozu"
    return {
        "color": "white" if x.white[i] else ("black" if x.black[i] else "doji"),
        "size": size,
        "kind": kind,
        "body_vs_average": _num(x.body[i] / x.avg[i]) if x.avg[i] else None,
        "upper_shadow_share": _num(x.up[i] / x.rng[i]) if x.rng[i] else None,
        "lower_shadow_share": _num(x.lo[i] / x.rng[i]) if x.rng[i] else None,
    }
