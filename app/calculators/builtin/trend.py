"""Example of a new-style calculator: full series output, not just the latest value.

SuperTrend is written directly against the contract (no legacy analyzer) and
returns the last ``tail`` values, which is what charts and live clients want.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.registry import register


class SuperTrendParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    period: int = Field(default=10, ge=1, le=500)
    multiplier: float = Field(default=3.0, gt=0, le=20)
    tail: int = Field(default=1, ge=1, le=5000, description="How many latest values to return.")


@register
class SuperTrend(Calculator[SuperTrendParams]):
    id = "supertrend"
    title = "SuperTrend"
    description = "ATR-based trailing trend line; direction +1 (up) or -1 (down)."
    kind = "indicator"
    Params = SuperTrendParams

    def warmup(self, p: SuperTrendParams) -> int:
        return p.period * 3  # Wilder ATR needs a few periods to settle

    def min_bars(self, p: SuperTrendParams) -> int:
        return p.period + 1

    def compute(self, frame: pd.DataFrame, p: SuperTrendParams) -> dict[str, Any]:
        high, low, close = (frame[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        prev_close = np.concatenate(([close[0]], close[:-1]))
        tr = np.maximum.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])
        atr = pd.Series(tr).ewm(alpha=1 / p.period, adjust=False).mean().to_numpy()
        mid = (high + low) / 2
        upper, lower = mid + p.multiplier * atr, mid - p.multiplier * atr

        n = len(close)
        line, direction = np.empty(n), np.empty(n, dtype=int)
        fu, fl = upper[0], lower[0]
        trend = 1
        for i in range(n):
            if i:
                fu = upper[i] if upper[i] < fu or close[i - 1] > fu else fu
                fl = lower[i] if lower[i] > fl or close[i - 1] < fl else fl
                if trend == 1 and close[i] < fl:
                    trend = -1
                elif trend == -1 and close[i] > fu:
                    trend = 1
            direction[i] = trend
            line[i] = fl if trend == 1 else fu

        k = min(p.tail, n)
        stamps = [ts.isoformat() for ts in frame.index[-k:]]
        return {
            "value": float(line[-1]),
            "direction": int(direction[-1]),
            "flipped": bool(n > 1 and direction[-1] != direction[-2]),
            "series": [
                {"ts": t, "value": float(v), "direction": int(d)}
                for t, v, d in zip(stamps, line[-k:], direction[-k:], strict=True)
            ],
        }
