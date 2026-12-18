"""HTTP routes. All need ``X-API-Key``."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi import APIRouter, Depends, Query

from app.api.deps import require_api_key, services
from app.calculators.registry import get_registry
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    BreadthRequest,
    CalculatorInfo,
    DowConfirmRequest,
    DowConfirmResponse,
    FuturesSummaryRequest,
    FuturesSummaryResponse,
    IntermarketRequest,
    Interval,
    MultiSymbolResponse,
    ScanResponse,
)

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/calculators", response_model=list[CalculatorInfo], tags=["calculators"])
async def list_calculators() -> list[CalculatorInfo]:
    """Every available calculator with the JSON schema of its params."""
    return [
        CalculatorInfo(
            id=c.id, version=c.version, title=c.title or c.id, description=c.description,
            kind=c.kind, params_schema=c.Params.model_json_schema(),
        )
        for c in get_registry().all()
    ]  # fmt: skip


@router.post("/analyze", response_model=AnalyzeResponse, tags=["analysis"])
async def analyze(body: AnalyzeRequest, svc=Depends(services)) -> AnalyzeResponse:
    """Run any calculators over any interval.

    Give ``bars`` (latest N) or ``from_date``/``to_date``. Each calculator's
    warm-up is loaded on top, and missing history is fetched via the gateway.
    """
    return await svc.analysis.analyze(body)


@router.post("/futures/summary", response_model=FuturesSummaryResponse, tags=["analysis"])
async def futures_summary(
    body: FuturesSummaryRequest, svc=Depends(services)
) -> FuturesSummaryResponse:
    """Run calculators on one underlying's futures contracts combined.

    Volume and open interest are summed over the contracts, so a contract's open
    interest draining into expiry is not read as liquidation; the price is the
    contract with the most open interest, back-adjusted at each handover unless
    ``adjust`` is false. Only stored candles are used: history of contracts the
    gateway does not hold cannot be summed.
    """
    return await svc.analysis.futures_summary(body)


@router.post("/dow/confirm", response_model=DowConfirmResponse, tags=["analysis"])
async def dow_confirm(body: DowConfirmRequest, svc=Depends(services)) -> DowConfirmResponse:
    """Dow Theory's "the averages must confirm each other", e.g. Nifty 50 with Bank Nifty."""
    return await svc.analysis.dow_confirm(body)


@router.post("/intermarket", response_model=MultiSymbolResponse, tags=["analysis"])
async def intermarket(body: IntermarketRequest, svc=Depends(services)) -> MultiSymbolResponse:
    """Relative strength (ratio lines, ranking, fresh turns) against a benchmark, and
    return correlations with lead and lag between the symbols (Murphy ch. 17)."""
    return await svc.analysis.intermarket(body)


@router.post("/breadth", response_model=MultiSymbolResponse, tags=["analysis"])
async def breadth(body: BreadthRequest, svc=Depends(services)) -> MultiSymbolResponse:
    """Market breadth over a universe: advance-decline line and divergence, McClellan
    oscillator and summation, new highs and lows, up and down volume, Arms index
    (Murphy ch. 18). Symbols without candles are left out and listed."""
    return await svc.analysis.breadth(body)


@router.get(
    "/analysis/scan-by-symbol",
    response_model=ScanResponse,
    tags=["analysis (gateway-compatible)"],
    summary="Same as the gateway's /analysis/scan-by-symbol",
)
async def scan_by_symbol(
    symbol: str = Query(..., description="'INFY' or 'NSE:INFY'."),
    interval: Interval = Query(default="day"),
    from_date: date = Query(...),
    to_date: date = Query(...),
    exchange: str = Query(default="NSE", description="Used when the symbol has no prefix."),
    include_candles: bool = Query(default=False),
    svc=Depends(services),
) -> ScanResponse:
    full = symbol if ":" in symbol else f"{exchange}:{symbol}"
    return await svc.analysis.scan(
        token=None, symbol=full, interval=interval, from_date=from_date,
        to_date=to_date, include_candles=include_candles,
    )  # fmt: skip


@router.get(
    "/analysis/scan/{instrument_token}",
    response_model=ScanResponse,
    tags=["analysis (gateway-compatible)"],
    summary="Same as the gateway's /analysis/scan/{instrument_token}",
)
async def scan_token(
    instrument_token: int,
    interval: Interval = Query(default="day"),
    lookback_days: int = Query(default=180, ge=1, le=2000),
    svc=Depends(services),
) -> ScanResponse:
    today = date.today()
    return await svc.analysis.scan(
        token=instrument_token, symbol=None, interval=interval,
        from_date=today - timedelta(days=lookback_days), to_date=today, include_candles=True,
    )  # fmt: skip


@router.get("/live/status", tags=["live"])
async def live_status(svc=Depends(services)) -> dict:
    return svc.live.status()
