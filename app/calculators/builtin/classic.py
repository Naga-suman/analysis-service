"""The four analyzers carried over from the gateway, as calculators.

They keep their original logic (``_indicators.py``, ``_candlestick.py``,
``_chart.py``, ``_harmonic.py``) so results match what the gateway returned.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.builtin._candlestick import CandlestickPatternAnalyzer
from app.calculators.builtin._chart import ChartPatternAnalyzer
from app.calculators.builtin._harmonic import HarmonicPatternAnalyzer
from app.calculators.builtin._indicators import TechnicalIndicatorsAnalyzer
from app.calculators.registry import register


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IndicatorParams(_Params):
    ema_periods: tuple[int, ...] = (9, 21, 50)
    sma_periods: tuple[int, ...] = (20, 50, 200)
    rsi_period: int = Field(default=14, ge=2)
    macd_fast: int = Field(default=12, ge=1)
    macd_slow: int = Field(default=26, ge=2)
    macd_signal: int = Field(default=9, ge=1)
    stoch_k: int = Field(default=14, ge=1)
    stoch_d: int = Field(default=3, ge=1)
    atr_period: int = Field(default=14, ge=1)
    bb_period: int = Field(default=20, ge=2)
    bb_std: float = Field(default=2.0, gt=0)


@register
class Indicators(Calculator[IndicatorParams]):
    id = "indicators"
    title = "Technical indicators"
    description = "Latest SMA, EMA, RSI, MACD, stochastic, ATR, Bollinger Bands, VWAP and OBV."
    kind = "indicator"
    Params = IndicatorParams

    def warmup(self, p: IndicatorParams) -> int:
        return max(
            *p.sma_periods, *p.ema_periods, p.rsi_period + 1, p.macd_slow + p.macd_signal,
            p.stoch_k + p.stoch_d, p.atr_period + 1, p.bb_period,
        )  # fmt: skip

    def min_bars(self, p: IndicatorParams) -> int:
        return TechnicalIndicatorsAnalyzer.min_candles

    def compute(self, frame: pd.DataFrame, p: IndicatorParams) -> dict[str, Any]:
        return TechnicalIndicatorsAnalyzer(**p.model_dump()).analyze(frame)


class CandlestickParams(_Params):
    doji_body_ratio: float = Field(default=0.1, gt=0, lt=1)
    shadow_ratio: float = Field(default=2.0, gt=0)
    lookback: int = Field(default=100, ge=3)


@register
class CandlestickPatterns(Calculator[CandlestickParams]):
    id = "candlestick"
    title = "Candlestick patterns"
    description = "Doji, hammer, shooting star, engulfing, morning/evening star and more."
    kind = "pattern"
    Params = CandlestickParams

    def min_bars(self, p: CandlestickParams) -> int:
        return CandlestickPatternAnalyzer.min_candles

    def compute(self, frame: pd.DataFrame, p: CandlestickParams) -> list[dict[str, Any]]:
        signals = CandlestickPatternAnalyzer(**p.model_dump()).analyze(frame)
        return [s.model_dump() for s in signals]


class ChartParams(_Params):
    prominence_atr_mult: float = Field(default=0.5, gt=0)
    distance: int = Field(default=3, ge=1)
    tolerance: float = Field(default=0.02, gt=0, lt=1)


@register
class ChartPatterns(Calculator[ChartParams]):
    id = "chart"
    title = "Chart patterns"
    description = "Double top/bottom, triangles and bull flags from swing highs and lows."
    kind = "pattern"
    Params = ChartParams

    def min_bars(self, p: ChartParams) -> int:
        return ChartPatternAnalyzer.min_candles

    def compute(self, frame: pd.DataFrame, p: ChartParams) -> list[dict[str, Any]]:
        return [s.model_dump() for s in ChartPatternAnalyzer(**p.model_dump()).analyze(frame)]


class HarmonicParams(_Params):
    tolerance: float = Field(default=0.05, gt=0, lt=1)
    distance: int = Field(default=3, ge=1)


@register
class HarmonicPatterns(Calculator[HarmonicParams]):
    id = "harmonic"
    title = "Harmonic patterns"
    description = "AB=CD, Gartley and Bat from the latest swing pivots."
    kind = "pattern"
    Params = HarmonicParams

    def min_bars(self, p: HarmonicParams) -> int:
        return HarmonicPatternAnalyzer.min_candles

    def compute(self, frame: pd.DataFrame, p: HarmonicParams) -> list[dict[str, Any]]:
        return [s.model_dump() for s in HarmonicPatternAnalyzer(**p.model_dump()).analyze(frame)]
