"""FastAPI entry point. Run with ``uvicorn app.main:app``."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import asyncpg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.api import routes, ws
from app.calculators.registry import get_registry
from app.config import Settings, get_settings
from app.data.candles import CandleReader
from app.data.gateway import GatewayClient
from app.data.history import HistoryLoader
from app.db import asyncpg_dsn, dispose_engine, get_engine
from app.engine.analyze import AnalysisService
from app.engine.executor import CalculatorExecutor
from app.engine.live import LiveEngine
from app.errors import AnalysisServiceError
from app.logging_setup import configure_logging, get_logger

logger = get_logger(__name__)


@dataclass
class Services:
    analysis: AnalysisService
    live: LiveEngine
    executor: CalculatorExecutor
    gateway: GatewayClient


def build_services(settings: Settings) -> Services:
    engine = get_engine()
    reader = CandleReader(engine)
    gateway = GatewayClient(settings)
    history = HistoryLoader(reader, gateway, settings)
    executor = CalculatorExecutor(settings.analysis_workers, settings.analysis_plugins)
    analysis = AnalysisService(reader, history, executor, settings.max_bars)

    connect = None
    if settings.live_enabled and engine.dialect.name == "postgresql":
        dsn, ssl = asyncpg_dsn(settings)

        async def connect():
            return await asyncpg.connect(
                dsn, ssl=ssl, timeout=settings.db_connect_timeout_seconds,
                server_settings={"application_name": f"{settings.app_name}-listen"},
            )  # fmt: skip

    live = LiveEngine(settings, reader, history, analysis, connect=connect)
    return Services(analysis=analysis, live=live, executor=executor, gateway=gateway)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    registry = get_registry(settings.analysis_plugins)
    logger.info("Calculators: %s", ", ".join(c.id for c in registry.all()))
    svc = build_services(settings)
    app.state.services = svc
    svc.live.start()
    try:
        yield
    finally:
        await svc.live.stop()
        svc.executor.shutdown()
        await svc.gateway.aclose()
        await dispose_engine()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Technical analysis over the shared candle store, on demand and live.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.include_router(routes.router, prefix=settings.api_v1_prefix)
    app.include_router(ws.router, prefix=settings.api_v1_prefix)

    @app.exception_handler(AnalysisServiceError)
    async def _domain(_r: Request, exc: AnalysisServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.__class__.__name__, "detail": exc.message},
        )

    async def _database(_r: Request, exc: Exception) -> JSONResponse:
        logger.error("Database error: %s: %s", exc.__class__.__name__, exc)
        return JSONResponse(
            status_code=503,
            content={"error": "DatabaseError", "detail": "The candle store is unavailable."},
        )

    for err in (SQLAlchemyError, asyncpg.PostgresError, asyncpg.InterfaceError, OSError):
        app.add_exception_handler(err, _database)

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "app": settings.app_name}

    return app


app = create_app()
