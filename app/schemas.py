"""Public request/response models."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.timeframes import INTERVALS

Interval = Literal[
    "minute", "3minute", "5minute", "10minute", "15minute", "30minute", "60minute",
    "day", "week", "month",
]  # fmt: skip
assert set(Interval.__args__) == set(INTERVALS)


class Candle(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


class PatternSignal(BaseModel):
    """A detected pattern (same shape as the gateway's, for compatibility)."""

    name: str
    category: str
    direction: str = "neutral"
    index: int | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    details: dict[str, Any] = Field(default_factory=dict)


class ScanResponse(BaseModel):
    """Same shape as the gateway's ``/analysis/scan-by-symbol`` response."""

    instrument_token: int
    tradingsymbol: str | None = None
    exchange: str | None = None
    interval: str
    candle_count: int
    indicators: dict[str, Any]
    candlestick_patterns: list[PatternSignal]
    chart_patterns: list[PatternSignal]
    harmonic_patterns: list[PatternSignal]
    candles: list[Candle]


class CalculatorCall(BaseModel):
    id: str = Field(..., examples=["indicators"])
    params: dict[str, Any] = Field(default_factory=dict)


class InstrumentRef(BaseModel):
    """Give ``instrument_token`` or ``symbol`` (``EXCHANGE:SYMBOL`` or ``SYMBOL``)."""

    instrument_token: int | None = None
    symbol: str | None = Field(default=None, examples=["NSE:INFY"])

    @model_validator(mode="after")
    def _one(self):
        if self.instrument_token is None and not self.symbol:
            raise ValueError("give instrument_token or symbol")
        return self


class AnalyzeRequest(InstrumentRef):
    interval: Interval = "day"
    calculators: list[CalculatorCall] = Field(..., min_length=1)
    bars: int | None = Field(
        default=None,
        ge=1,
        description="Analyse the latest N bars (plus each calculator's warm-up).",
    )
    from_date: date | None = None
    to_date: date | None = None
    include_candles: bool = False

    @model_validator(mode="after")
    def _window(self):
        if self.bars is None and self.from_date is None:
            self.bars = 250
        if self.from_date and self.to_date and self.to_date < self.from_date:
            raise ValueError("to_date is before from_date")
        return self


class CalculatorResult(BaseModel):
    id: str
    version: str
    params: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    error: str | None = None
    elapsed_ms: float = 0.0


class AnalyzeResponse(BaseModel):
    instrument_token: int
    tradingsymbol: str | None = None
    exchange: str | None = None
    interval: str
    candle_count: int
    first_bar: datetime | None = None
    last_bar: datetime | None = None
    last_bar_complete: bool = True
    results: dict[str, CalculatorResult]
    warnings: list[str] = Field(default_factory=list)
    candles: list[Candle] = Field(default_factory=list)


class CalculatorInfo(BaseModel):
    id: str
    version: str
    title: str
    description: str
    kind: str
    params_schema: dict[str, Any]


class LiveSubscribe(InstrumentRef):
    """WebSocket message ``{"action": "subscribe", ...}``."""

    action: Literal["subscribe"] = "subscribe"
    id: str = Field(..., min_length=1, max_length=64, description="Your name for it.")
    interval: Interval = "5minute"
    calculators: list[CalculatorCall] = Field(..., min_length=1)
    on: Literal["close", "minute"] = Field(
        default="close",
        description="close = when a bar of this interval completes; minute = every new minute.",
    )
    bars: int = Field(default=250, ge=1, le=5000)
