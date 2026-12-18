"""Murphy, ch. 14: Time Cycles (pp. 343-375).

* ``dominant_cycle``: the strongest cycle in a band of lengths, found two ways:
  a periodogram of returns, with its chance of arising from random prices
  (returns of a random walk are white noise, so every period is equally
  likely to peak), and Burg's maximum entropy method (MESA, p. 374), which
  resolves short cycles from little data. Then, for that length:

  - phase: where price is in the cycle and how many bars to the next trough
    and crest, from a sine fitted to the recent detrended prices;
  - trough spacing (p. 363): the bars between actual swing lows, as an
    Ehrlich cycle finder would line them up, and when the next low is due;
  - translation (p. 362): where the crest falls between two troughs. Right of
    the midpoint is bullish (the longer trend is up), left is bearish;
  - harmonics (p. 352): is there power at half and double the length;
  - oscillator length: half the cycle (p. 374).

* ``seasonality`` (pp. 369-373): average return by calendar month, with how
  often it was positive and a t statistic; the January barometer ("as January
  goes, so goes the year") and its first-five-days variant, measured on this
  instrument's own history; and an election cycle. The US presidential cycle
  does not carry over: the default years are India's general elections.

Cycles are tendencies, not laws (principle of variation, p. 353): lengths
drift and the measured phase is only as good as the last few cycles.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register
from app.calculators.swings import UP, find_swings


class CycleParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_period: int = Field(default=10, ge=4, le=500, description="Shortest cycle searched, bars.")
    max_period: int = Field(default=120, ge=6, le=2000, description="Longest cycle searched, bars.")
    mesa_order: int = Field(default=30, ge=2, le=200, description="Burg model order.")
    fit_cycles: float = Field(
        default=3.0, ge=1, le=20, description="Cycles of history used for the phase fit."
    )
    swing_bars: int | None = Field(
        default=None, ge=2, le=500, description="Trough finder; None: a quarter cycle."
    )
    history: int = Field(default=1000, ge=100, le=20_000)

    @model_validator(mode="after")
    def _check(self):
        if self.max_period <= self.min_period:
            raise ValueError("max_period must exceed min_period")
        return self


def periodogram(x: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Power at each period (bars) of a demeaned series."""
    x = x - x.mean()
    t = np.arange(len(x))
    w = 2 * np.pi / periods
    c = np.cos(np.outer(w, t)) @ x
    s = np.sin(np.outer(w, t)) @ x
    return (c**2 + s**2) / len(x)


def burg(x: np.ndarray, order: int) -> np.ndarray:
    """AR coefficients a (a[0] = 1) by Burg's method."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    a = np.array([1.0])
    ef, eb = x[1:].copy(), x[:-1].copy()
    for _ in range(min(order, len(x) - 2)):
        den = ef @ ef + eb @ eb
        if den <= 0:
            break
        mu = -2 * (eb @ ef) / den
        ext = np.r_[a, 0.0]
        a = ext + mu * ext[::-1]
        ef, eb = (ef + mu * eb)[1:], (eb + mu * ef)[:-1]
    return a


def mesa_spectrum(x: np.ndarray, periods: np.ndarray, order: int) -> np.ndarray:
    a = burg(x, order)
    w = 2 * np.pi / periods
    z = np.exp(-1j * np.outer(w, np.arange(len(a)))) @ a
    return 1 / np.abs(z) ** 2


@register
class DominantCycle(Calculator[CycleParams]):
    id = "dominant_cycle"
    title = "Dominant cycle: length, phase, translation, next trough (Murphy ch. 14)"
    description = (
        "The strongest cycle between min and max length by periodogram (with its chance of "
        "arising at random) and by maximum entropy (MESA); its phase and the bars to the next "
        "trough and crest; spacing of actual swing lows; left or right translation; harmonics; "
        "and the oscillator length it suggests."
    )
    kind = "indicator"
    Params = CycleParams

    def warmup(self, p: CycleParams) -> int:
        return p.history

    def min_bars(self, p: CycleParams) -> int:
        return 3 * p.max_period

    def compute(self, frame: pd.DataFrame, p: CycleParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        n = len(f)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        logc = np.log(close)
        r = np.diff(logc)
        periods = np.unique(
            np.round(np.geomspace(p.min_period, p.max_period, 200)).astype(int)
        ).astype(float)
        pw = periodogram(r, periods)
        k = int(np.argmax(pw))
        period = float(periods[k])
        # White noise: each ordinate / mean ~ exponential; independent frequencies ~ n/2 in band.
        ratio = pw[k] / pw.mean()
        m = max(1, int(len(r) / p.min_period - len(r) / p.max_period))
        chance = float(1 - (1 - np.exp(-ratio)) ** m)
        mesa = mesa_spectrum(r, periods, p.mesa_order)
        mesa_period = float(periods[int(np.argmax(mesa))])

        phase = self._phase(logc, period, p)
        spacing, translation = self._troughs(f, high, low, close, period, p)

        def power_at(t: float) -> float | None:
            if t < periods[0] or t > periods[-1]:
                return None
            return _num(np.interp(t, periods, pw) / pw.mean())

        return {
            "period": period,
            "mesa_period": mesa_period,
            "strength": _num(ratio),  # peak power over the band average (1 = noise)
            "chance_from_random_prices": chance,
            "significant": chance < 0.05,
            "phase": phase,
            "trough_spacing": spacing,
            "translation": translation,
            "harmonics": {"half": power_at(period / 2), "double": power_at(period * 2)},
            "oscillator_length": max(2, round(period / 2)),
            "moving_averages": {
                "half": max(2, round(period / 2)),
                "quarter": max(2, round(period / 4)),
            },
            "bars_used": n,
        }

    @staticmethod
    def _phase(logc: np.ndarray, period: float, p: CycleParams) -> dict[str, Any]:
        span = min(len(logc), int(round(p.fit_cycles * period)))
        y = logc[-span:]
        t = np.arange(span, dtype=float)
        w = 2 * np.pi / period
        X = np.column_stack([np.ones(span), t, np.cos(w * t), np.sin(w * t)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        a, b = coef[2], coef[3]
        amp = float(np.hypot(a, b))
        phi = float(np.arctan2(b, a))  # cycle value = amp * cos(w t - phi)
        now = span - 1
        angle = (w * now - phi) % (2 * np.pi)  # 0 at a crest, pi at a trough
        to_trough = ((np.pi - angle) % (2 * np.pi)) / w
        to_crest = ((2 * np.pi - angle) % (2 * np.pi)) / w
        resid = y - X @ coef
        fit = 1 - resid.var() / max(1e-12, (y - X[:, :2] @ coef[:2]).var())
        return {
            "position": float(angle / (2 * np.pi)),  # 0 crest, 0.5 trough
            "bars_to_trough": float(to_trough),
            "bars_to_crest": float(to_crest),
            "amplitude_pct": float((np.exp(2 * amp) - 1) * 100),  # trough to crest
            "fit_share": _num(fit),  # share of detrended variance the sine explains
        }

    @staticmethod
    def _troughs(f, high, low, close, period, p) -> tuple[dict[str, Any], dict[str, Any]]:
        sb = p.swing_bars or max(2, int(round(period / 4)))
        sw = find_swings(high, low, close, sb)
        troughs = sw.troughs()
        gaps = np.diff([q.i for q in troughs])
        spacing: dict[str, Any] = {"swing_bars": sb, "troughs": len(troughs)}
        if len(gaps):
            med = float(np.median(gaps))
            last = troughs[-1]
            spacing.update({
                "median_bars": med, "spread_bars": float(np.std(gaps)) if len(gaps) > 1 else None,
                "last_trough_ts": _stamp(f, last.i),
                "bars_since_last_trough": len(f) - 1 - last.i,
                "next_trough_in_bars": float(med - (len(f) - 1 - last.i)),
            })  # fmt: skip
        shares = []
        for a, b in zip(troughs, troughs[1:], strict=False):
            crest = [q for q in sw.pivots if q.side == UP and a.i < q.i < b.i]
            if crest:
                top = max(crest, key=lambda q: q.price)
                shares.append((top.i - a.i) / (b.i - a.i))
        recent = shares[-4:]
        mean = float(np.mean(recent)) if recent else None
        translation = {
            "crest_positions": [round(s, 3) for s in recent],  # 0.5 = the ideal midpoint
            "mean": mean,
            "bias": None
            if mean is None
            else ("right_bullish" if mean > 0.55 else "left_bearish" if mean < 0.45 else "centred"),
        }
        return spacing, translation


class SeasonalParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    election_years: list[int] = Field(
        default=[1996, 1998, 1999, 2004, 2009, 2014, 2019, 2024],
        description="Election years for the election cycle (India's Lok Sabha by default).",
    )
    min_years: int = Field(default=3, ge=1, le=50)
    history: int = Field(default=20_000, ge=250, le=20_000)


@register
class Seasonality(Calculator[SeasonalParams]):
    id = "seasonality"
    title = "Seasonality: months, January barometer, election cycle (Murphy ch. 14)"
    description = (
        "Average return by calendar month with hit rate and t statistic, the January barometer "
        "and first five days measured on this instrument, and returns by year of the election "
        "cycle. Needs years of day bars."
    )
    kind = "indicator"
    Params = SeasonalParams

    def warmup(self, p: SeasonalParams) -> int:
        # 30 years of days; asking for more than MAX_BARS would refuse every request.
        return min(p.history, 7_500)

    def min_bars(self, p: SeasonalParams) -> int:
        return 250

    def compute(self, frame: pd.DataFrame, p: SeasonalParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        close = f["close"]
        idx = close.index.tz_localize(None) if close.index.tz is not None else close.index
        c = pd.Series(close.to_numpy(dtype=float), index=idx)
        month_close = c.groupby(idx.to_period("M")).last()
        month_ret = month_close.pct_change().dropna() * 100
        months: dict[str, Any] = {}
        for m in range(1, 13):
            v = month_ret[month_ret.index.month == m].to_numpy()
            if len(v) < p.min_years:
                months[str(m)] = {"years": len(v)}
                continue
            sd = v.std(ddof=1) if len(v) > 1 else np.nan
            months[str(m)] = {
                "years": len(v), "mean_pct": float(v.mean()), "median_pct": float(np.median(v)),
                "positive_share": float((v > 0).mean()),
                "t_stat": _num(v.mean() / (sd / np.sqrt(len(v))))
                if sd and np.isfinite(sd) else None,
            }  # fmt: skip
        year_close = c.groupby(idx.year).last()
        jan = c[idx.month == 1].groupby(idx[idx.month == 1].year)
        prev_year_close = year_close.shift(1)
        rows = []
        for y in year_close.index:
            if y not in jan.groups or not np.isfinite(prev_year_close.get(y, np.nan)):
                continue
            jv = jan.get_group(y)
            jan_ret = jv.iloc[-1] / prev_year_close[y] - 1
            five = jv.iloc[min(4, len(jv) - 1)] / prev_year_close[y] - 1
            rest = year_close[y] / jv.iloc[-1] - 1  # February to December
            full_year = idx[idx.year == y].max().month == 12
            rows.append((y, jan_ret, five, rest, full_year))
        done = [r for r in rows if r[4]]
        barometer = None
        if done:
            jan_hit = [np.sign(r[1]) == np.sign(r[3]) for r in done]
            five_hit = [np.sign(r[2]) == np.sign(r[3]) for r in done]
            barometer = {
                "years": len(done),
                "january_agrees_share": float(np.mean(jan_hit)),
                "first_five_days_agrees_share": float(np.mean(five_hit)),
                "this_year_january_pct": float(rows[-1][1] * 100)
                if rows and not rows[-1][4]
                else None,
                "note": "about 0.5 is what a coin would do; few years make any share unreliable",
            }
        cycle = self._election(year_close, p)
        latest = f.index[-1]
        return {
            "years_of_data": float(len(c) / 252),
            "months": months,
            "current_month": months.get(str(latest.month)),
            "january_barometer": barometer,
            "election_cycle": cycle,
            "caution": "12 monthly averages from a few years: some will look strong by chance",
        }

    @staticmethod
    def _election(year_close, p) -> dict[str, Any] | None:
        years = sorted(p.election_years)
        ret = year_close.pct_change() * 100
        out: dict[str, list[float]] = {}
        for y, v in ret.dropna().items():
            past = [e for e in years if e <= y]
            if not past:
                continue
            k = y - past[-1]
            key = "election_year" if k == 0 else f"year_{k}_after"
            out.setdefault(key, []).append(float(v))
        if not out:
            return None
        return {k: {"years": len(v), "mean_pct": float(np.mean(v))} for k, v in sorted(out.items())}
