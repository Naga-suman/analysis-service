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


class AnalyzeCandle(Candle):
    """A candle with open interest (futures and options; ``None`` for cash and indices)."""

    oi: float | None = None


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
    candles: list[AnalyzeCandle] = Field(default_factory=list)


class DowConfirmRequest(BaseModel):
    """Do these averages confirm each other? See ``dow_theory`` for ``params``."""

    symbols: list[str] = Field(
        ..., min_length=2, max_length=5, examples=[["NSE:NIFTY 50", "NSE:NIFTY BANK"]]
    )
    interval: Interval = "day"
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _distinct(self):
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be different")
        return self


class DowConfirmResponse(BaseModel):
    trend: int = Field(description="Confirmed market trend: 1 up, -1 down, 0 none yet.")
    status: Literal["confirmed", "diverging", "no_signal"]
    since: datetime | None
    days_between_signals: int | None = Field(
        description="Calendar days between the first and last average to turn; fewer is stronger."
    )
    trends: dict[str, int]
    unconfirmed_by: list[str] = Field(
        description="Averages that have not backed up the newest breakout with their own."
    )
    results: dict[str, CalculatorResult]
    warnings: list[str] = Field(default_factory=list)


class FuturesSummaryRequest(BaseModel):
    """One underlying's futures contracts combined: volume and open interest summed over
    the contracts, price from the one with the most open interest (Murphy ch. 7)."""

    symbols: list[str] = Field(
        ..., min_length=1, max_length=6,
        examples=[["NFO:NIFTY24DECFUT", "NFO:NIFTY25JANFUT", "NFO:NIFTY25FEBFUT"]],
        description="The contracts of one underlying, any order.",
    )  # fmt: skip
    interval: Interval = "day"
    calculators: list[CalculatorCall] = Field(..., min_length=1)
    bars: int | None = Field(default=None, ge=1, description="Latest N bars, as for /analyze.")
    from_date: date | None = None
    to_date: date | None = None
    adjust: bool = Field(
        default=True,
        description="Back-adjust earlier prices at each handover by the ratio of the two "
        "contracts' closes, so rollovers leave no price jump.",
    )
    roll: Literal["open_interest", "nearest", "constant_forward"] = Field(
        default="open_interest",
        description="Which contract gives the price (Murphy appendix D): the one with most open "
        "interest; the nearest, rolled roll_bars_before_expiry early (contract 1 or 2 for the "
        "next ones); or a constant forward price forward_days ahead (needs expiries).",
    )
    roll_bars_before_expiry: int = Field(default=0, ge=0, le=30)
    contract: int = Field(default=0, ge=0, le=2, description="With nearest: 0 nearest, 1 next.")
    expiries: dict[str, date] | None = Field(default=None, description="Expiry per symbol.")
    forward_days: int = Field(default=90, ge=1, le=730)
    include_candles: bool = False

    @model_validator(mode="after")
    def _check(self):
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be different")
        if self.roll == "constant_forward" and not self.expiries:
            raise ValueError("constant_forward needs expiries")
        if self.bars is None and self.from_date is None:
            self.bars = 250
        if self.from_date and self.to_date and self.to_date < self.from_date:
            raise ValueError("to_date is before from_date")
        return self


class ContractInfo(BaseModel):
    symbol: str
    instrument_token: int
    candle_count: int
    first_bar: datetime | None = None
    last_bar: datetime | None = None


class Handover(BaseModel):
    timestamp: datetime
    symbol: str = Field(description="The contract leading from this bar on.")
    spread_pct: float | None = Field(
        default=None, description="Its close against the previous leader's on that bar."
    )


class FuturesSummaryResponse(BaseModel):
    interval: str
    contracts: list[ContractInfo]
    leaders: list[Handover]
    adjusted: bool
    candle_count: int
    first_bar: datetime | None = None
    last_bar: datetime | None = None
    last_bar_complete: bool = True
    results: dict[str, CalculatorResult]
    warnings: list[str] = Field(default_factory=list)
    candles: list[AnalyzeCandle] = Field(default_factory=list)


class IntermarketRequest(BaseModel):
    """Relative strength against a benchmark and correlations between symbols
    (Murphy ch. 17). See ``IntermarketParams`` in ``ch17_intermarket`` for ``params``."""

    symbols: list[str] = Field(
        ..., min_length=2, max_length=30,
        examples=[["NSE:NIFTY 50", "NSE:NIFTY BANK", "NSE:NIFTY IT", "NSE:NIFTY FMCG"]],
    )  # fmt: skip
    benchmark: str | None = Field(
        default=None, description="One of the symbols to divide the others by; None: no ratios."
    )
    interval: Interval = "day"
    bars: int = Field(default=500, ge=30, le=5000)
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self):
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be different")
        if self.benchmark is not None and self.benchmark not in self.symbols:
            raise ValueError("benchmark must be one of the symbols")
        return self


class BreadthRequest(BaseModel):
    """Advance-decline, McClellan, new highs and lows, Arms index over a universe
    (Murphy ch. 18). See ``BreadthParams`` in ``ch18_breadth`` for ``params``."""

    symbols: list[str] = Field(..., min_length=10, max_length=600, description="The universe.")
    index: str | None = Field(
        default=None, examples=["NSE:NIFTY 50"], description="Index to check divergence against."
    )
    interval: Interval = "day"
    bars: int = Field(default=250, ge=30, le=5000)
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _distinct(self):
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be different")
        return self


class MultiSymbolResponse(BaseModel):
    interval: str
    symbols_used: list[str]
    symbols_missing: list[str] = Field(default_factory=list)
    output: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)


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
