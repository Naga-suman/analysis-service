"""On-demand analysis: resolve the instrument, load history, run calculators."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

import pandas as pd

from app.calculators.builtin.ch02_dow_theory import confirm
from app.calculators.builtin.ch17_intermarket import IntermarketParams, intermarket
from app.calculators.builtin.ch18_breadth import BreadthParams, breadth
from app.calculators.registry import get_registry
from app.data.candles import CandleReader
from app.data.history import History, HistoryLoader
from app.engine.executor import CalculatorExecutor
from app.engine.futures import combine_contracts, constant_forward
from app.errors import BadRequestError, NotFoundError
from app.schemas import (
    AnalyzeCandle,
    AnalyzeRequest,
    AnalyzeResponse,
    BreadthRequest,
    CalculatorCall,
    CalculatorResult,
    Candle,
    ContractInfo,
    DowConfirmRequest,
    DowConfirmResponse,
    FuturesSummaryRequest,
    FuturesSummaryResponse,
    Handover,
    IntermarketRequest,
    MultiSymbolResponse,
    ScanResponse,
)

#: The gateway's scan ran these four with default settings.
SCAN_CALCULATORS = ("indicators", "candlestick", "chart", "harmonic")


def frame_to_candles(frame: pd.DataFrame) -> list[Candle]:
    """Candles without open interest: the gateway-compatible scan's shape."""
    return [
        Candle(timestamp=ts.to_pydatetime(), open=r.open, high=r.high, low=r.low,
               close=r.close, volume=r.volume)
        for ts, r in frame.iterrows()
    ]  # fmt: skip


def frame_to_oi_candles(frame: pd.DataFrame) -> list[AnalyzeCandle]:
    """Candles with open interest (``None`` where the instrument has none)."""
    return [
        AnalyzeCandle(timestamp=ts.to_pydatetime(), open=r.open, high=r.high, low=r.low,
                      close=r.close, volume=r.volume, oi=None if pd.isna(r.oi) else r.oi)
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
            from_date=req.from_date, to_date=req.to_date, warmup=warmup, fresh=True,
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
            candles=frame_to_oi_candles(frame) if req.include_candles else [],
        )

    async def futures_summary(self, req: FuturesSummaryRequest) -> FuturesSummaryResponse:
        warmup = warmup_for(req.calculators)
        if (req.bars or 0) + warmup > self.max_bars:
            raise BadRequestError(f"bars + warm-up exceeds MAX_BARS ({self.max_bars}).")
        refs = await asyncio.gather(
            *(self.reader.resolve(token=None, symbol=s) for s in req.symbols)
        )

        async def load(token: int) -> History:
            return await self.history.load(
                token, req.interval, bars=req.bars if req.from_date is None else None,
                from_date=req.from_date, to_date=req.to_date, warmup=warmup,
            )  # fmt: skip

        loaded = await asyncio.gather(*(load(token) for token, _, _ in refs))
        frames, contracts, warnings = {}, [], []
        for symbol, (token, _, _), hist in zip(req.symbols, refs, loaded, strict=True):
            f = hist.frame
            frames[symbol] = f
            contracts.append(
                ContractInfo(
                    symbol=symbol, instrument_token=token, candle_count=len(f),
                    first_bar=f.index[0].to_pydatetime() if len(f) else None,
                    last_bar=f.index[-1].to_pydatetime() if len(f) else None,
                )
            )  # fmt: skip
            warnings += [f"{symbol}: {w}" for w in hist.warnings]
        if req.roll == "constant_forward":
            try:
                combined = constant_forward(frames, req.expiries or {}, req.forward_days)
            except ValueError as exc:
                raise BadRequestError(str(exc)) from exc
        else:
            combined = combine_contracts(
                frames, adjust=req.adjust, roll=req.roll,
                roll_bars=req.roll_bars_before_expiry, offset=req.contract,
            )  # fmt: skip
        warnings += combined.warnings
        frame = combined.frame.tail(self.max_bars)
        results = await self.run_calls(req.calculators, frame) if not frame.empty else {}
        # The latest bar is complete only if every contract's latest bar is.
        complete = all(h.last_bar_complete for h in loaded)
        return FuturesSummaryResponse(
            interval=req.interval,
            contracts=contracts,
            leaders=[
                Handover(
                    timestamp=x["ts"].to_pydatetime(),
                    symbol=x["symbol"],
                    spread_pct=x["spread_pct"],
                )
                for x in combined.leaders
            ],
            adjusted=req.adjust and req.roll != "constant_forward",
            candle_count=len(frame),
            first_bar=frame.index[0].to_pydatetime() if len(frame) else None,
            last_bar=frame.index[-1].to_pydatetime() if len(frame) else None,
            last_bar_complete=complete,
            results=results,
            warnings=warnings,
            candles=frame_to_oi_candles(frame) if req.include_candles else [],
        )

    async def dow_confirm(self, req: DowConfirmRequest) -> DowConfirmResponse:
        call = CalculatorCall(id="dow_theory", params=req.params)
        replies = await asyncio.gather(
            *(
                self.analyze(
                    AnalyzeRequest(symbol=s, interval=req.interval, calculators=[call], bars=1)
                )
                for s in req.symbols
            )
        )
        results, warnings = {}, []
        for symbol, reply in zip(req.symbols, replies, strict=True):
            result = reply.results.get(call.id)
            if result is None or result.error:
                why = result.error if result else "no candles stored"
                raise BadRequestError(f"{symbol}: {why}", status_code=422)
            results[symbol] = result
            warnings += [f"{symbol}: {w}" for w in reply.warnings]
            if not reply.last_bar_complete:
                warnings.append(
                    f"{symbol}: the latest bar is still forming; Dow Theory needs its close."
                )
        if len({r.last_bar for r in replies}) > 1:
            warnings.append("The symbols' latest bars are from different times.")
        return DowConfirmResponse(
            **confirm({s: r.output for s, r in results.items()}),
            results=results,
            warnings=warnings,
        )

    async def _load_many(
        self, symbols: list[str], interval: str, bars: int, warmup: int, *, required: bool
    ) -> tuple[dict[str, pd.DataFrame], list[str], list[str]]:
        """Frames for many symbols, a few at a time. Missing ones fail the request when
        ``required``, else are left out and named."""
        if bars + warmup > self.max_bars:
            raise BadRequestError(f"bars + warm-up exceeds MAX_BARS ({self.max_bars}).")
        gate = asyncio.Semaphore(16)

        async def one(symbol: str):
            async with gate:
                try:
                    token, _, _ = await self.reader.resolve(token=None, symbol=symbol)
                    return await self.history.load(token, interval, bars=bars, warmup=warmup)
                except (BadRequestError, NotFoundError):
                    if required:
                        raise
                    return None

        loaded = await asyncio.gather(*(one(s) for s in symbols))
        frames, missing, warnings = {}, [], []
        for symbol, hist in zip(symbols, loaded, strict=True):
            if hist is None or hist.frame.empty:
                if required:
                    raise BadRequestError(f"{symbol}: no candles stored", status_code=422)
                missing.append(symbol)
                continue
            frames[symbol] = hist.frame
            warnings += [f"{symbol}: {w}" for w in hist.warnings]
        return frames, missing, warnings

    @staticmethod
    def _params(model, raw):
        try:
            return model(**raw)
        except Exception as exc:  # pydantic ValidationError
            raise BadRequestError(f"Bad params: {exc}") from exc

    async def intermarket(self, req: IntermarketRequest) -> MultiSymbolResponse:
        p = self._params(IntermarketParams, req.params)
        warmup = max([*p.lookbacks, p.ratio_ma, p.high_bars]) if req.benchmark else 0
        frames, _, warnings = await self._load_many(
            req.symbols, req.interval, req.bars, warmup, required=True
        )
        loop = asyncio.get_running_loop()
        try:
            out = await loop.run_in_executor(None, intermarket, frames, req.benchmark, p)
        except ValueError as exc:
            raise BadRequestError(str(exc), status_code=422) from exc
        warnings += out.pop("warnings")
        return MultiSymbolResponse(
            interval=req.interval, symbols_used=list(frames), output=out, warnings=warnings
        )

    async def breadth(self, req: BreadthRequest) -> MultiSymbolResponse:
        p = self._params(BreadthParams, req.params)
        warmup = p.high_low_bars + p.slow * 3
        frames, missing, warnings = await self._load_many(
            req.symbols, req.interval, req.bars, warmup, required=False
        )
        if len(frames) < 10:
            raise BadRequestError("fewer than 10 symbols have candles", status_code=422)
        index = None
        if req.index:
            got, _, w = await self._load_many(
                [req.index], req.interval, req.bars, warmup, required=True
            )
            index, warnings = got[req.index], warnings + w
        loop = asyncio.get_running_loop()
        out = await loop.run_in_executor(None, breadth, frames, index, p)
        warnings += out.pop("warnings")
        if missing:
            warnings.append(f"{len(missing)} symbols had no candles and were left out")
        return MultiSymbolResponse(
            interval=req.interval, symbols_used=list(frames), symbols_missing=missing,
            output=out, warnings=warnings,
        )  # fmt: skip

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
        hist = await self.history.load(
            token, interval, from_date=from_date, to_date=to_date, fresh=True
        )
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
