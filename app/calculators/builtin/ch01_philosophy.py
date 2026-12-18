"""Murphy, *Technical Analysis of the Financial Markets*, chapter 1 (pp. 1-22).

The chapter is mostly argument. These are the parts that can be measured:

* ``trend_regime``: "prices move in trends" and "a trend in motion is more
  likely to continue than to reverse" (pp. 3-4), concentrating on the markets
  that are trending (pp. 7-8), and the Random Walk objection (pp. 19-21).
  The book gives no formulas here, so the measures are standard ones: Kaufman's
  efficiency ratio and the Lo-MacKinlay variance ratio.
* ``leverage_risk``: low margins mean a small adverse move can wipe out a trader
  who is right about the trend (pp. 7, 13-14).

Both look only at the last ``history`` bars, so the result for a given last bar
does not depend on how many bars the caller asked for.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.calculators.base import Calculator
from app.calculators.registry import register

#: Fewest returns for the random-walk test; below this it says nothing useful.
MIN_RETURNS = 60
#: Two-sided 5% critical value of the normal distribution.
Z_95 = 1.96


class TrendRegimeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    period: int = Field(default=20, ge=5, le=500, description="Bars the current trend spans.")
    min_strength: float = Field(
        default=2.0,
        gt=0,
        description="Strength from which a market is trending. Random data reaches 2.0 about "
        "one time in nine; 2.5 about one in twenty (needs period >= 7).",
    )
    horizon: int = Field(
        default=5, ge=1, le=250, description="Bars ahead used to test whether trends continued."
    )
    variance_lag: int = Field(default=5, ge=2, le=50, description="Lag of the variance ratio.")
    history: int = Field(default=500, ge=100, le=5000, description="Bars of evidence to use.")

    @model_validator(mode="after")
    def _history_holds_the_windows(self) -> TrendRegimeParams:
        if self.history < self.period + self.horizon:
            raise ValueError("history must be at least period + horizon")
        return self


def efficiency_ratio(log_close: np.ndarray) -> float:
    """Net move over distance travelled: 1 is a straight line, near 0 is chop."""
    travelled = float(np.abs(np.diff(log_close)).sum())
    return abs(float(log_close[-1] - log_close[0])) / travelled if travelled > 0 else 0.0


def variance_ratio(log_close: np.ndarray, lag: int) -> tuple[float, float] | None:
    """Lo-MacKinlay variance ratio and its heteroskedasticity-robust z-score.

    The ratio is 1 for a random walk, above 1 when moves persist and below 1
    when they reverse. ``None`` when there is too little data or no movement.
    """
    dev = np.diff(log_close)
    n = len(dev)
    if n < max(MIN_RETURNS, 2 * lag):
        return None
    mean = dev.mean()
    dev = dev - mean
    sq = dev**2
    total = float(sq.sum())
    if total <= 1e-18:
        return None
    long_moves = log_close[lag:] - log_close[:-lag] - lag * mean
    long_var = float((long_moves**2).sum()) / (lag * (n - lag + 1) * (1 - lag / n))
    ratio = long_var / (total / (n - 1))
    theta = sum(
        (2 * (lag - j) / lag) ** 2 * float((sq[j:] * sq[:-j]).sum()) / total**2
        for j in range(1, lag)
    )
    return (ratio, (ratio - 1) / theta**0.5) if theta > 0 else None


def continuation(log_close: np.ndarray, period: int, horizon: int) -> dict[str, Any]:
    """How often a ``period``-bar move was followed by a ``horizon``-bar move the same way.

    ``expected_rate`` is what independent moves with the same share of rises
    would give, so a market that merely drifts up does not look persistent.
    Forward windows do not overlap, so each sample is a separate outcome.
    """
    at = np.arange(len(log_close) - 1 - horizon, period - 1, -horizon)
    before = np.sign(log_close[at] - log_close[at - period])
    after = np.sign(log_close[at + horizon] - log_close[at])
    moved = (before != 0) & (after != 0)
    before, after = before[moved], after[moved]
    if not len(before):
        return {"samples": 0, "rate": None, "expected_rate": None, "edge": None}
    rate = float((before == after).mean())
    up_before, up_after = float((before > 0).mean()), float((after > 0).mean())
    expected = up_before * up_after + (1 - up_before) * (1 - up_after)
    return {
        "samples": len(before),
        "rate": rate,
        "expected_rate": expected,
        "edge": rate - expected,
    }


@register
class TrendRegime(Calculator[TrendRegimeParams]):
    id = "trend_regime"
    title = "Trend regime (Murphy ch. 1)"
    description = (
        "Is the market trending now, and has its history behaved differently from a random walk?"
    )
    kind = "signal"
    Params = TrendRegimeParams

    def warmup(self, p: TrendRegimeParams) -> int:
        return p.history

    def min_bars(self, p: TrendRegimeParams) -> int:
        return p.period + 1

    def compute(self, frame: pd.DataFrame, p: TrendRegimeParams) -> dict[str, Any]:
        # Log prices: a 1% move counts the same on a Rs 100 and a Rs 5,000 stock.
        x = np.log(frame["close"].to_numpy(dtype=float)[-(p.history + 1) :])
        window = x[-(p.period + 1) :]
        efficiency = efficiency_ratio(window)
        move = float(window[-1] - window[0])
        # A random walk's efficiency shrinks with 1/sqrt(bars); undoing that gives a number
        # that means the same for every period and can rank one market against another.
        strength = efficiency * p.period**0.5
        trending = strength >= p.min_strength

        vr = variance_ratio(x, p.variance_lag)
        if vr is None:
            behaviour = "unknown"
        elif abs(vr[1]) < Z_95:
            behaviour = "random_walk_not_rejected"
        else:
            behaviour = "trending" if vr[1] > 0 else "mean_reverting"

        return {
            "trending": trending,
            "direction": (1 if move > 0 else -1) if trending else 0,
            "strength": strength,
            "efficiency": efficiency,
            "move_pct": float(np.expm1(move) * 100),
            "random_walk": {
                "behaviour": behaviour,
                "variance_ratio": vr[0] if vr else None,
                "z_score": vr[1] if vr else None,
            },
            "continuation": continuation(x, p.period, p.horizon),
            "bars_used": len(x),
        }


class LeverageRiskParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    margin_pct: float = Field(
        default=10.0,
        gt=0,
        le=100,
        description="Margin as % of contract value. 10 is the book's example, not an NSE "
        "figure: pass the broker's current margin.",
    )
    horizon: int = Field(default=5, ge=1, le=250, description="Bars a position is held.")
    history: int = Field(default=500, ge=20, le=5000, description="Past entries to replay.")

    @model_validator(mode="after")
    def _history_holds_the_horizon(self) -> LeverageRiskParams:
        if self.history < self.horizon:
            raise ValueError("history must be at least horizon")
        return self


@register
class LeverageRisk(Calculator[LeverageRiskParams]):
    id = "leverage_risk"
    title = "Leverage risk (Murphy ch. 1)"
    description = (
        "How often a position without a stop would have lost its whole margin within the horizon."
    )
    kind = "other"
    Params = LeverageRiskParams

    def warmup(self, p: LeverageRiskParams) -> int:
        return p.history

    def min_bars(self, p: LeverageRiskParams) -> int:
        return p.horizon + 1

    def compute(self, frame: pd.DataFrame, p: LeverageRiskParams) -> dict[str, Any]:
        f = frame.tail(p.history + 1)
        high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        # Enter at each close; the worst price is over the next ``horizon`` bars.
        entry = close[: -p.horizon]
        windows = np.lib.stride_tricks.sliding_window_view
        lowest = windows(low[1:], p.horizon).min(axis=1)
        highest = windows(high[1:], p.horizon).max(axis=1)

        def side(adverse_pct: np.ndarray) -> dict[str, Any]:
            adverse = np.maximum(adverse_pct, 0.0)
            wiped = adverse >= p.margin_pct
            return {
                "wipeouts": int(wiped.sum()),
                "wipeout_rate": float(wiped.mean()),
                "worst_move_pct": float(adverse.max()),
                "worst_loss_pct_of_margin": float(adverse.max() / p.margin_pct * 100),
                "typical_loss_pct_of_margin": float(np.median(adverse) / p.margin_pct * 100),
            }

        return {
            "leverage": 100 / p.margin_pct,
            "entries": len(entry),
            "long": side((entry - lowest) / entry * 100),
            "short": side((highest - entry) / entry * 100),
        }
