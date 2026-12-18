"""Murphy, ch. 18: Stock Market Indicators (pp. 433-452).

Breadth needs a universe, so :func:`breadth` takes many frames and is served
by ``POST /api/v1/breadth``. Each bar it counts, over the stocks given:

* advances, declines and unchanged: the advance-decline line (p. 436) and,
  because the count of stocks changes, the ratio form (p. 438);
* AD divergence (p. 437): the index at a new high the AD line does not
  match, or a new low it does not confirm; daily and weekly (p. 437);
* the McClellan oscillator, EMA(19) - EMA(39) of net advances (p. 438), and
  its summation index (p. 439). The ±100 zones are for ~3,000 NYSE issues:
  by default net advances are scaled to 3,000 stocks so the zones carry over
  to a 50- or 500-stock universe;
* new 52-week highs and lows, their 10-bar averages and the high-low line
  (pp. 440-442);
* upside and downside volume (p. 443) and the Arms index (TRIN, p. 444):
  below 1 more volume in rising stocks; 10-bar average above 1.2 oversold,
  below 0.7 overbought (p. 445); the "open" form averages each input first.

``equivolume`` (p. 447) is per instrument and is a registered calculator.

Breadth from today's index members over past years has survivorship bias:
the stocks that fell out are missing. The response says so.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.averages import crossings, moving_average
from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register


class BreadthParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scale_to: int = Field(
        default=3000, ge=0, le=100_000,
        description="Scale net advances to this many stocks so McClellan's ±100 zones (set on "
        "~3,000 NYSE issues) carry over; 0 keeps the raw count.",
    )  # fmt: skip
    fast: int = Field(default=19, ge=2, le=200)
    slow: int = Field(default=39, ge=3, le=400)
    smooth: int = Field(
        default=10, ge=1, le=100, description="Averages of highs/lows, volume and Arms."
    )
    high_low_bars: int = Field(
        default=250, ge=20, le=1000, description="New highs and lows over this many bars."
    )
    divergence_bars: int = Field(default=60, ge=10, le=500)
    arms_oversold: float = Field(default=1.2, gt=0)
    arms_overbought: float = Field(default=0.7, gt=0)
    history: int = Field(
        default=500, ge=50, le=5000, description="Bars of series returned for the tail."
    )
    tail: int = Field(default=5, ge=1, le=250, description="Latest bars listed in full.")


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def _divergence(index: pd.Series, line: pd.Series, bars: int) -> dict[str, Any]:
    """In the last few bars the index made a new high (low) for ``bars`` that the line
    did not match."""
    i, a = index.to_numpy(dtype=float), line.to_numpy(dtype=float)
    k = max(3, bars // 6)
    if len(i) <= bars or not (
        np.isfinite(i[-bars - 1 :]).all() and np.isfinite(a[-bars - 1 :]).all()
    ):
        return {"bearish": None, "bullish": None}
    old_i, new_i = i[-bars - 1 : -k], i[-k:]
    old_a, new_a = a[-bars - 1 : -k], a[-k:]
    return {
        "bearish": bool(new_i.max() > old_i.max() and new_a.max() < old_a.max()),
        "bullish": bool(new_i.min() < old_i.min() and new_a.min() > old_a.min()),
    }


def breadth(
    frames: dict[str, pd.DataFrame], index: pd.DataFrame | None, p: BreadthParams
) -> dict[str, Any]:
    close = pd.DataFrame({s: f["close"].astype(float) for s, f in frames.items()}).sort_index()
    high = pd.DataFrame({s: f["high"].astype(float) for s, f in frames.items()}).reindex(
        close.index
    )
    low = pd.DataFrame({s: f["low"].astype(float) for s, f in frames.items()}).reindex(close.index)
    vol = pd.DataFrame({s: f["volume"].astype(float) for s, f in frames.items()}).reindex(
        close.index
    )
    change = close - close.shift(1)  # NaN where a stock did not trade on either bar
    adv, dec = (change > 0).sum(1), (change < 0).sum(1)
    unch = (change == 0).sum(1)
    traded = adv + dec + unch
    keep = traded > 0
    adv, dec, unch, traded = adv[keep], dec[keep], unch[keep], traded[keep]
    idx = adv.index
    net = (adv - dec).astype(float)
    scaled = net / traded * p.scale_to if p.scale_to else net
    ad_line = net.cumsum()
    ad_ratio = (adv / dec.replace(0, np.nan)).astype(float)
    fast, slow = _ema(scaled.to_numpy(), p.fast), _ema(scaled.to_numpy(), p.slow)
    mcc = pd.Series(fast - slow, index=idx)
    summation = mcc.cumsum()

    prior_hi = (
        high.rolling(p.high_low_bars, min_periods=p.high_low_bars).max().shift(1).reindex(idx)
    )
    prior_lo = low.rolling(p.high_low_bars, min_periods=p.high_low_bars).min().shift(1).reindex(idx)
    new_hi = (high.reindex(idx) > prior_hi).sum(1)
    new_lo = (low.reindex(idx) < prior_lo).sum(1)
    eligible = prior_hi.notna().sum(1)
    up = change.reindex(idx) > 0
    upvol = vol.reindex(idx).where(up).sum(1)
    downvol = vol.reindex(idx).where(change.reindex(idx) < 0).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        arms = (adv / dec) / (upvol / downvol)
    arms = arms.replace([np.inf, -np.inf], np.nan)
    k = p.smooth
    arms_ma = arms.rolling(k, min_periods=1).mean()
    open_arms = (adv.rolling(k).mean() / dec.rolling(k).mean()) / (
        upvol.rolling(k).mean() / downvol.rolling(k).mean()
    )
    hl = (new_hi - new_lo).astype(float)

    latest = idx[-1]
    zone = 100.0
    m = float(mcc.iloc[-1])
    cross = crossings(mcc.to_numpy(), np.zeros(len(mcc)))
    out: dict[str, Any] = {
        "bars": len(idx),
        "stocks": len(frames),
        "traded_latest": int(traded.iloc[-1]),
        "latest": {
            "ts": latest.isoformat(), "advances": int(adv.iloc[-1]), "declines": int(dec.iloc[-1]),
            "unchanged": int(unch.iloc[-1]), "ad_ratio": _num(ad_ratio.iloc[-1]),
            "new_highs": int(new_hi.iloc[-1]), "new_lows": int(new_lo.iloc[-1]),
            "eligible_for_highs_lows": int(eligible.iloc[-1]),
            "up_volume": float(upvol.iloc[-1]), "down_volume": float(downvol.iloc[-1]),
        },
        "ad_line": {
            "value": float(ad_line.iloc[-1]),
            "change": {str(n): (float(ad_line.iloc[-1] - ad_line.iloc[-1 - n])
                                if len(idx) > n else None)
                       for n in (5, 20, 60)},
        },
        "mcclellan": {
            "oscillator": m, "summation": float(summation.iloc[-1]),
            "zone": "overbought" if m > zone else "oversold" if m < -zone else None,
            "last_zero_cross": None if not cross else {
                "direction": cross[-1][1], "ts": idx[cross[-1][0]].isoformat(),
                "bars_ago": len(idx) - 1 - cross[-1][0]},
            "summation_rising": bool(summation.iloc[-1] > summation.iloc[-2])
            if len(idx) > 1 else None,
            "scaled_to": p.scale_to or None,
        },
        "highs_lows": {
            "new_highs_avg": _num(new_hi.rolling(k).mean().iloc[-1]),
            "new_lows_avg": _num(new_lo.rolling(k).mean().iloc[-1]),
            "high_low_line": float(hl.cumsum().iloc[-1]),
            "difference_avg": _num(hl.rolling(k).mean().iloc[-1]),
            "lows_avg_above_highs_avg": bool(
                new_lo.rolling(k).mean().iloc[-1] > new_hi.rolling(k).mean().iloc[-1]),
        },
        "volume": {
            "up_avg": _num(upvol.rolling(k).mean().iloc[-1]),
            "down_avg": _num(downvol.rolling(k).mean().iloc[-1]),
        },
        "arms": {
            "latest": _num(arms.iloc[-1]), "average": _num(arms_ma.iloc[-1]),
            "open": _num(open_arms.iloc[-1]),
            "zone": None if not np.isfinite(arms_ma.iloc[-1]) else (
                "oversold" if arms_ma.iloc[-1] > p.arms_oversold
                else "overbought" if arms_ma.iloc[-1] < p.arms_overbought else None),
        },
        "warnings": [
            "survivorship: the universe is today's list; stocks that left it are missing "
            "from the past",
        ],
    }  # fmt: skip
    if index is not None:
        ic = index["close"].astype(float).reindex(idx).ffill()
        weekly_i = ic.resample("W-FRI").last().dropna()
        weekly_a = ad_line.resample("W-FRI").last().reindex(weekly_i.index)
        out["divergence"] = {
            "daily": _divergence(ic, ad_line, p.divergence_bars),
            "weekly": _divergence(weekly_i, weekly_a, max(4, p.divergence_bars // 5)),
            "high_low_line": _divergence(ic, hl.cumsum(), p.divergence_bars),
        }
    tail = slice(-p.tail, None)
    out["recent"] = [
        {"ts": t.isoformat(), "net": int(n), "mcclellan": _num(mc), "arms": _num(ar)}
        for t, n, mc, ar in zip(
            idx[tail], net.iloc[tail], mcc.iloc[tail], arms.iloc[tail], strict=True
        )
    ]
    return out


class EquivolumeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    average: int = Field(default=20, ge=2, le=500, description="Bars for the average box.")
    wide: float = Field(
        default=1.5, gt=1, le=10, description="Width (volume / average) that counts as wide."
    )
    breakout_bars: int = Field(default=20, ge=2, le=500)
    lookback: int = Field(default=60, ge=5, le=2000)
    max_signals: int = Field(default=15, ge=1, le=500)


@register
class Equivolume(Calculator[EquivolumeParams]):
    id = "equivolume"
    title = "Equivolume boxes (Murphy ch. 18)"
    description = (
        "Arms' equivolume: each bar as a box, height the range and width the volume. Wide boxes "
        "on breakouts confirm them; wide, short boxes (heavy volume, little progress) warn of a "
        "turn; up and down box widths compared over recent bars."
    )
    kind = "pattern"
    Params = EquivolumeParams

    def warmup(self, p: EquivolumeParams) -> int:
        return p.average + p.breakout_bars + p.lookback

    def min_bars(self, p: EquivolumeParams) -> int:
        return p.average + 2

    def compute(self, frame: pd.DataFrame, p: EquivolumeParams) -> dict[str, Any]:
        f = frame.tail(self.warmup(p))
        o, h, lo, c, v = (
            f[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close", "volume")
        )
        n = len(f)
        if not np.nansum(v):
            raise ValueError("no volume")
        avg_v = moving_average(v, p.average, "simple")
        rng = h - lo
        avg_r = moving_average(rng, p.average, "simple")
        prev_c = np.r_[np.nan, c[:-1]]
        width = v / avg_v
        height = rng / avg_r
        upbox = c > prev_c
        prior_hi = pd.Series(h).rolling(p.breakout_bars).max().shift(1).to_numpy()
        prior_lo = pd.Series(lo).rolling(p.breakout_bars).min().shift(1).to_numpy()
        start = max(n - p.lookback, 1)
        events = []
        for i in range(start, n):
            if not np.isfinite(width[i]):
                continue
            ev = None
            if c[i] > prior_hi[i] and not c[i - 1] > prior_hi[i - 1]:
                ev = ("breakout_up", 1, bool(width[i] >= p.wide))
            elif c[i] < prior_lo[i] and not c[i - 1] < prior_lo[i - 1]:
                ev = ("breakout_down", -1, bool(width[i] >= p.wide))
            elif width[i] >= p.wide and height[i] < 0.75:
                ev = ("heavy_volume_no_progress", 0, None)
            if ev:
                events.append({"ts": _stamp(f, i), "type": ev[0], "direction": ev[1],
                               "wide_box_confirms": ev[2], "width": _num(width[i]),
                               "height": _num(height[i]), "bars_ago": n - 1 - i})  # fmt: skip
        w = slice(start, n)
        ups, downs = width[w][upbox[w]], width[w][~upbox[w]]
        return {
            "width": _num(width[-1]),
            "height": _num(height[-1]),
            "ease_of_movement": _num(height[-1] / width[-1]) if width[-1] else None,
            "up_box_width_avg": _num(np.nanmean(ups)) if len(ups) else None,
            "down_box_width_avg": _num(np.nanmean(downs)) if len(downs) else None,
            "signals": events[-p.max_signals :],
        }
