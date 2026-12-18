"""Murphy, ch. 7: Volume and Open Interest (pp. 157-179), batch 1: ``volume_analysis``.

Volume measures the pressure behind a move and is used to confirm price
(p. 162). The rules built here:

* Volume should expand in the direction of the trend: heavier on rallies in
  an uptrend, on declines in a downtrend. A shift in that balance can show
  before price turns ("volume precedes price", p. 164).
* Divergence: a new swing high reached on lighter volume than the previous
  rally, or a new low on lighter volume than the previous decline (p. 163).
* On balance volume (p. 165): a running total adding the day's volume on up
  closes and subtracting it on down closes. Only its direction matters. When it
  fails to confirm a new price high or low, that divergence warns of a
  reversal. The weighted variant multiplies each day's volume by its percent
  change, so a tiny up close no longer counts all the day's volume as buying
  (p. 167).
* Breakouts and pattern completions should come on a burst of volume (p. 163).

Index spot data from the broker has no volume: the output then says so
rather than inventing a reading.

Batch 2: ``open_interest`` (futures, pp. 159-161, 169-175). The four rules of
price and open interest, the warnings (open interest levelling off late in a
trend, very high open interest at a top, open interest building in a range,
open interest rising on a breakout), and blowoffs (heavy volume, open
interest falling in the final rally) and selling climaxes. A single NSE
contract's open interest collapses into expiry as positions roll to the next
month; that drop is flagged as a possible rollover, not read as liquidation.
Murphy uses the total over all expiries (p. 159): see ``futures_summary``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num, _relative
from app.calculators.builtin.ch04_trend import _stamp, degree
from app.calculators.registry import register
from app.calculators.swings import DOWN, SETTLE, UP, Pivot, Swings, atr, find_swings


class VolumeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(
        default=20, ge=2, le=500, description="Swings that set the trend and its peaks."
    )
    window: int = Field(
        default=60,
        ge=10,
        le=2000,
        description="Bars weighed for volume with and against the trend.",
    )
    recent: int = Field(
        default=20,
        ge=5,
        le=500,
        description="Latest bars compared with the rest of the window (volume precedes price).",
    )
    equal_tolerance: float = Field(
        default=0.25,
        ge=0,
        le=2,
        description="Peaks within this share of the swing size are level (as trend_structure).",
    )
    average_bars: int = Field(
        default=20, ge=2, le=500, description="Bars the relative volume compares with."
    )
    burst: float = Field(
        default=2.0, gt=0, le=50, description="Relative volume that counts as a burst."
    )
    history: int = Field(default=750, ge=50, le=5000)


def _balance(volume: np.ndarray, change: np.ndarray) -> dict[str, Any]:
    """Average volume on up bars and down bars, and their ratio."""
    up, down = volume[change > 0], volume[change < 0]
    up_avg = float(up.mean()) if up.size else None
    down_avg = float(down.mean()) if down.size else None
    ratio = up_avg / down_avg if up_avg is not None and down_avg else None
    return {"up_volume": up_avg, "down_volume": down_avg, "ratio": _num(ratio) if ratio else None}


def _legs(pivots: list[Pivot], side: int, volume: np.ndarray) -> list[tuple[Pivot, float]]:
    """Each peak (or trough) with the average volume of the leg that made it."""
    out = []
    for k in range(1, len(pivots)):
        q = pivots[k]
        if q.side == side:
            seg = volume[pivots[k - 1].i + 1 : q.i + 1]
            if seg.size:
                out.append((q, float(seg.mean())))
    return out


def _divergence(series: np.ndarray, swings: Swings) -> dict[str, Any]:
    """Does ``series`` confirm the last new swing high and low? (p. 166)."""
    out: dict[str, Any] = {"bearish": False, "bullish": False, "bearish_i": None, "bullish_i": None}
    peaks, troughs = swings.peaks(), swings.troughs()
    if len(peaks) >= 2:
        p1, p2 = peaks[-2], peaks[-1]
        if p2.price > p1.price and series[p2.i] < series[p1.i]:
            out["bearish"], out["bearish_i"] = True, p2.confirmed
    if len(troughs) >= 2:
        t1, t2 = troughs[-2], troughs[-1]
        if t2.price < t1.price and series[t2.i] > series[t1.i]:
            out["bullish"], out["bullish_i"] = True, t2.confirmed
    return out


@register
class VolumeAnalysis(Calculator[VolumeParams]):
    id = "volume_analysis"
    title = "Volume confirmation, divergence and OBV (Murphy ch. 7)"
    description = (
        "Whether volume expands with the trend, divergence at new highs and lows, on balance "
        "volume (plain and weighted) with its divergence, and the current bar's volume burst."
    )
    kind = "indicator"
    Params = VolumeParams

    def warmup(self, p: VolumeParams) -> int:
        return p.history

    def min_bars(self, p: VolumeParams) -> int:
        return max(SETTLE + p.swing_bars, p.average_bars + 1)

    def compute(self, frame: pd.DataFrame, p: VolumeParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        volume = np.nan_to_num(f["volume"].to_numpy(dtype=float))
        n = len(f)
        if volume.sum() <= 0:
            return {"no_volume": True, "bars_used": n}
        swings = find_swings(high, low, close, p.swing_bars)
        trend = degree(f, swings, p.equal_tolerance)
        direction = trend["direction"]
        change = np.r_[0.0, np.diff(close)]
        pct = np.r_[0.0, close[1:] / close[:-1] - 1]

        # Volume with and against the trend, now and before (volume precedes price).
        win = slice(max(0, n - p.window), n)
        cut = max(n - p.recent, win.start)
        whole = _balance(volume[win], change[win])
        recent = _balance(volume[cut:], change[cut:])
        earlier = _balance(volume[win.start : cut], change[win.start : cut])
        confirms = fading = None
        if direction and whole["ratio"] is not None:
            confirms = bool(np.sign(np.log(whole["ratio"])) == direction)
            if recent["ratio"] is not None and earlier["ratio"] is not None:
                # The trend's side losing its share of volume.
                fading = bool(direction * (np.log(recent["ratio"]) - np.log(earlier["ratio"])) < 0)

        # Volume of the legs into the last two peaks and troughs (p. 163).
        legs = {}
        for name, side in (("peaks", UP), ("troughs", DOWN)):
            made = _legs(swings.pivots, side, volume)
            item: dict[str, Any] = {
                "last_leg_volume": None,
                "previous_leg_volume": None,
                "divergence": False,
            }
            if len(made) >= 2:
                (q1, v1), (q2, v2) = made[-2], made[-1]
                new_extreme = side * (q2.price - q1.price) > 0
                item |= {
                    "last": {"ts": _stamp(f, q2.i), "price": q2.price},
                    "previous": {"ts": _stamp(f, q1.i), "price": q1.price},
                    "last_leg_volume": v2,
                    "previous_leg_volume": v1,
                    # A new high (or low) made on lighter volume than the leg before it.
                    "divergence": bool(new_extreme and v2 < v1),
                }
            legs[name] = item

        obv = np.cumsum(np.sign(change) * volume)
        weighted = np.cumsum(pct * volume)
        average = float(volume[max(0, n - p.average_bars) :].mean()) or 1.0
        lines = {}
        events = []
        for name, series in (("obv", obv), ("weighted_obv", weighted)):
            span = series[win]
            x = np.arange(span.size, dtype=float)
            slope = float(np.polyfit(x, span, 1)[0]) if span.size > 1 else 0.0
            scale = average if name == "obv" else average * float(np.abs(pct[win]).mean() or 1.0)
            div = _divergence(series, swings)
            lines[name] = {
                "value": float(series[-1]),
                "slope_vs_volume": _num(slope / scale),  # per bar, in units of average daily volume
                "direction": int(np.sign(slope)) if abs(slope) > 0.05 * scale else 0,
                "confirms_trend": None if not direction else bool(np.sign(slope) == direction),
                "bearish_divergence": div["bearish"],
                "bullish_divergence": div["bullish"],
            }
            for kind in ("bearish", "bullish"):
                if div[f"{kind}_i"] == n - 1:
                    events.append({"type": f"{name}_{kind}_divergence"})
        for name in ("peaks", "troughs"):
            made = _legs(swings.pivots, UP if name == "peaks" else DOWN, volume)
            if legs[name]["divergence"] and made[-1][0].confirmed == n - 1:
                events.append({"type": f"volume_divergence_at_{name}"})

        rel = _relative(volume, p.average_bars)
        rel_now = _num(float(rel[-1]))
        if rel_now is not None and rel_now >= p.burst:
            events.append({"type": "volume_burst", "direction": int(np.sign(change[-1]))})
        return {
            "no_volume": False,
            "trend": {"direction": direction, "status": trend["status"]},
            "with_trend": whole | {"confirms": confirms},
            "recent": recent,
            "earlier": earlier,
            "fading": fading,
            "peaks": legs["peaks"],
            "troughs": legs["troughs"],
            **lines,
            "relative_volume": rel_now,
            "burst": bool(rel_now is not None and rel_now >= p.burst),
            "events_on_last_bar": events,
            "bars_used": n,
        }


READINGS = {
    (UP, UP): ("new_longs", "strong", UP),  # new money buying: bullish
    (UP, DOWN): ("short_covering", "weak", DOWN),  # money leaving: the rally runs out of fuel
    (DOWN, UP): ("new_shorts", "strong", DOWN),  # aggressive new selling: bearish
    (DOWN, DOWN): ("long_liquidation", "weak", UP),  # selling exhausting itself: bullish
}


class OpenInterestParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    swing_bars: int = Field(default=20, ge=2, le=500, description="Swings that set the trend.")
    window: int = Field(
        default=20, ge=2, le=500, description="Bars over which price and open interest change."
    )
    short_window: int = Field(
        default=5, ge=1, le=100, description="A shorter reading of the four rules."
    )
    flat_pct: float = Field(
        default=2.0,
        ge=0,
        le=50,
        description="An open interest change smaller than this, in percent, is flat.",
    )
    flat_atr: float = Field(
        default=0.5, ge=0, le=20, description="A price change smaller than this many ATRs is flat."
    )
    buildup_pct: float = Field(
        default=10.0,
        ge=0,
        le=500,
        description="Open interest growth in a range that counts as a buildup.",
    )
    level_bars: int = Field(
        default=250, ge=20, le=5000, description="History for how high open interest is."
    )
    high_percentile: float = Field(
        default=90.0, ge=50, le=100, description="Open interest this high is 'very high'."
    )
    breakout_bars: int = Field(
        default=20, ge=2, le=500, description="A close beyond this many bars' range is a breakout."
    )
    climax_volume: float = Field(
        default=2.0, gt=0, le=50, description="Relative volume of a blowoff or climax."
    )
    run_bars: int = Field(
        default=5, ge=1, le=100, description="Bars of the sharp run into a blowoff or climax."
    )
    run_atr: float = Field(default=3.0, gt=0, le=50, description="Least size of that run, in ATRs.")
    rollover_drop: float = Field(
        default=0.3,
        gt=0,
        lt=1,
        description="An open interest fall of this share within rollover_bars may be a rollover.",
    )
    rollover_bars: int = Field(default=10, ge=2, le=100)
    equal_tolerance: float = Field(default=0.25, ge=0, le=2)
    average_bars: int = Field(default=20, ge=2, le=500)
    lookback: int = Field(
        default=120, ge=1, le=5000, description="Bars to list blowoffs and climaxes from."
    )
    history: int = Field(default=500, ge=50, le=5000)


@register
class OpenInterest(Calculator[OpenInterestParams]):
    id = "open_interest"
    title = "Open interest rules (Murphy ch. 7)"
    description = (
        "The four rules of price and open interest, open interest warnings, blowoffs and "
        "selling climaxes, and a rollover caution for single contracts."
    )
    kind = "indicator"
    Params = OpenInterestParams

    def warmup(self, p: OpenInterestParams) -> int:
        return p.history

    def min_bars(self, p: OpenInterestParams) -> int:
        return max(SETTLE + p.swing_bars, p.window + 1, p.average_bars + 1)

    def compute(self, frame: pd.DataFrame, p: OpenInterestParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        n = len(f)
        oi = f["oi"].to_numpy(dtype=float)
        known = ~np.isnan(oi)
        if known.sum() < p.window + 1 or np.nanmax(oi) <= 0:
            return {"no_open_interest": True, "bars_used": n}
        oi = pd.Series(oi).ffill().bfill().to_numpy()
        volume = np.nan_to_num(f["volume"].to_numpy(dtype=float))
        range_ = atr(high, low, close)
        swings = find_swings(high, low, close, p.swing_bars)
        trend = degree(f, swings, p.equal_tolerance)

        def reading(bars: int) -> dict[str, Any]:
            a = n - 1 - bars
            price_move = close[-1] - close[a]
            oi_pct = (oi[-1] / oi[a] - 1) * 100 if oi[a] > 0 else None
            pdir = 0 if abs(price_move) < p.flat_atr * range_[-1] else int(np.sign(price_move))
            odir = 0 if oi_pct is None or abs(oi_pct) < p.flat_pct else int(np.sign(oi_pct))
            name, strength, bias = READINGS.get((pdir, odir), ("neutral", None, 0))
            return {
                "bars": bars,
                "price_change_pct": float((close[-1] / close[a] - 1) * 100),
                "oi_change_pct": _num(oi_pct) if oi_pct is not None else None,
                "reading": name,
                "trend": strength,
                "bias": bias,
            }

        main, short = reading(p.window), reading(min(p.short_window, n - 2))
        warnings = []
        direction = trend["direction"]
        level = oi[max(0, n - p.level_bars) :]
        percentile = float((level < oi[-1]).mean() * 100)
        prev_a = n - 1 - 2 * p.window
        if direction and prev_a >= 0 and oi[prev_a] > 0:
            before = (oi[n - 1 - p.window] / oi[prev_a] - 1) * 100
            if before >= p.flat_pct and (main["oi_change_pct"] or 0) < p.flat_pct:
                warnings.append(
                    "oi_levelling_off"
                )  # rose through the trend, now flat or falling (p. 172)
        top = high[-p.breakout_bars :].max() >= high[max(0, n - p.level_bars) :].max()
        if direction == UP and top and percentile >= p.high_percentile:
            warnings.append("high_oi_at_top")  # trapped new longs if prices drop fast (p. 172)
        if trend["status"] == "range" and (main["oi_change_pct"] or 0) >= p.buildup_pct:
            warnings.append("oi_buildup_in_range")  # the breakout should be stronger (p. 173)
        breakout = 0
        if n > p.breakout_bars + 1:
            prior = slice(n - 1 - p.breakout_bars, n - 1)
            if close[-1] > high[prior].max():
                breakout = UP
            elif close[-1] < low[prior].min():
                breakout = DOWN
        oi_rising = (short["oi_change_pct"] or 0) > 0
        if breakout:
            warnings.append("breakout_with_rising_oi" if oi_rising else "breakout_without_oi")

        # Rollover: a single contract's open interest drains into expiry.
        recent = oi[max(0, n - p.rollover_bars) :]
        peak = recent.max()
        drop = float(1 - oi[-1] / peak) if peak > 0 else 0.0
        rollover = drop >= p.rollover_drop
        if rollover:
            warnings.append("possible_rollover")

        climaxes = self._climaxes(f, high, low, close, volume, oi, range_, p)
        last = _stamp(f, n - 1)
        events = [{"type": c["type"]} for c in climaxes if c["ts"] == last]
        return {
            "no_open_interest": False,
            "oi": float(oi[-1]),
            "oi_percentile": percentile,
            "trend": {"direction": direction, "status": trend["status"]},
            "reading": main,
            "short_reading": short,
            "breakout": breakout,
            "warnings": warnings,
            "rollover_suspected": rollover,
            "oi_drop_from_recent_peak": _num(drop),
            "climaxes": climaxes,
            "events_on_last_bar": events,
            "bars_used": n,
        }

    @staticmethod
    def _climaxes(f, high, low, close, volume, oi, range_, p) -> list[dict[str, Any]]:
        """Blowoffs and selling climaxes: sharp heavy-volume runs to a new extreme (p. 175)."""
        n = len(f)
        rel = _relative(volume, p.average_bars) if volume.sum() > 0 else np.full(n, np.nan)
        out = []
        for t in range(max(p.average_bars, p.run_bars + 1, n - p.lookback), n):
            a = t - p.run_bars
            start = max(0, t - p.average_bars)
            move = close[t] - close[a]
            if abs(move) < p.run_atr * range_[a] or not rel[t] >= p.climax_volume:
                continue
            oi_change = oi[t] / oi[a] - 1 if oi[a] > 0 else 0.0
            if move > 0 and high[t] >= high[start:t].max() and oi_change < 0:
                kind = "blowoff"  # short covering, not new buying, drove the last rally
            elif move < 0 and low[t] <= low[start:t].min():
                kind = "selling_climax"  # the book asks only heavy volume here; oi_change is shown
            else:
                continue
            out.append(
                {
                    "ts": _stamp(f, t),
                    "type": kind,
                    "run_pct": float((close[t] / close[a] - 1) * 100),
                    "relative_volume": _num(float(rel[t])),
                    "oi_change_pct": float(oi_change * 100),
                }
            )
        return out
