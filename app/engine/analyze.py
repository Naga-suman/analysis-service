"""On-demand analysis: resolve the instrument, load history, run calculators."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from app.calculators.registry import get_registry
from app.data.candles import CandleReader
from app.data.history import History, HistoryLoader
from app.engine.executor import CalculatorExecutor
from app.errors import BadRequestError
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CalculatorCall,
    CalculatorResult,
    Candle,
    ScanResponse,
)

#: The gateway's scan ran these four with default settings.
SCAN_CALCULATORS = ("indicators", "candlestick", "chart", "harmonic")


def frame_to_candles(frame: pd.DataFrame) -> list[Candle]:
    return [
        Candle(timestamp=ts.to_pydatetime(), open=r.open, high=r.high, low=r.low,
               close=r.close, volume=r.volume)
        for ts, r in frame.iterrows()
    ]  # fmt: skip


def warmup_for(calls: list[CalculatorCall]) -> int:
    """The largest warm-up among the calls (validates calculator ids and params)."""
    registry = get_registry()
    need = 0
    for call in calls:
        calc = registry.get(call.id)
        try:
            params = calc.parse_params(call.params)
        except Exception as exc:  # pydantic ValidationError
            raise BadRequestError(f"Bad params for '{call.id}': {exc}") from exc
        need = max(need, calc.warmup(params))
    return need


class AnalysisService:
    def __init__(
        self, reader: CandleReader, history: HistoryLoader, executor: CalculatorExecutor,
        max_bars: int,
    ) -> None:  # fmt: skip
        self.reader = reader
        self.history = history
        self.executor = executor
        self.max_bars = max_bars

    async def run_calls(self, calls: list[CalculatorCall], frame: pd.DataFrame):
        raw = await self.executor.run([(c.id, c.params) for c in calls], frame)
        return {r["id"]: CalculatorResult(**r) for r in raw}

    async def analyze(self, req: AnalyzeRequest) -> AnalyzeResponse:
        token, symbol, exchange = await self.reader.resolve(
            token=req.instrument_token, symbol=req.symbol
        )
        warmup = warmup_for(req.calculators)
        if (req.bars or 0) + warmup > self.max_bars:
            raise BadRequestError(f"bars + warm-up exceeds MAX_BARS ({self.max_bars}).")
        hist: History = await self.history.load(
            token, req.interval, bars=req.bars if req.from_date is None else None,
            from_date=req.from_date, to_date=req.to_date, warmup=warmup,
        )  # fmt: skip
        frame = hist.frame.tail(self.max_bars)
        results = await self.run_calls(req.calculators, frame) if not frame.empty else {}
        return AnalyzeResponse(
            instrument_token=token,
            tradingsymbol=symbol,
            exchange=exchange,
            interval=req.interval,
            candle_count=len(frame),
            first_bar=frame.index[0].to_pydatetime() if len(frame) else None,
            last_bar=frame.index[-1].to_pydatetime() if len(frame) else None,
            last_bar_complete=hist.last_bar_complete,
            results=results,
            warnings=hist.warnings,
            candles=frame_to_candles(frame) if req.include_candles else [],
        )

    async def scan(
        self,
        *,
        token: int | None,
        symbol: str | None,
        interval: str,
        from_date: date,
        to_date: date,
        include_candles: bool,
    ) -> ScanResponse:
        """The gateway's ``/analysis/scan-by-symbol``: same inputs, same output."""
        token, tradingsymbol, exchange = await self.reader.resolve(token=token, symbol=symbol)
        hist = await self.history.load(token, interval, from_date=from_date, to_date=to_date)
        frame = hist.frame
        if frame.empty:
            raise BadRequestError("No candles for this range.", status_code=422)
        calls = [CalculatorCall(id=c) for c in SCAN_CALCULATORS]
        res = await self.run_calls(calls, frame)

        def out(calc_id: str, empty: Any) -> Any:
            r = res[calc_id]
            return empty if r.error else r.output

        return ScanResponse(
            instrument_token=token,
            tradingsymbol=tradingsymbol,
            exchange=exchange,
            interval=interval,
            candle_count=len(frame),
            indicators=out("indicators", {}),
            candlestick_patterns=out("candlestick", []),
            chart_patterns=out("chart", []),
            harmonic_patterns=out("harmonic", []),
            candles=frame_to_candles(frame) if include_candles else [],
        )
