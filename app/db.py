"""Database engine (read-only use) and the gateway tables this service reads.

The tables are created by the gateway's Flyway migrations; they are declared
here only to build queries (and to create them in tests). This service never
writes to them.
"""

from __future__ import annotations

import ssl
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Date,
    DateTime,
    Double,
    MetaData,
    String,
    Table,
)
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from app.config import Settings, get_settings
from app.errors import ConfigurationError
from app.logging_setup import get_logger

logger = get_logger(__name__)

metadata = MetaData()

candles_1m = Table(
    "candles_1m",
    metadata,
    Column("instrument_token", BigInteger, primary_key=True),
    Column("ts", DateTime(timezone=True), primary_key=True),
    Column("open", Double, nullable=False),
    Column("high", Double, nullable=False),
    Column("low", Double, nullable=False),
    Column("close", Double, nullable=False),
    Column("volume", BigInteger, nullable=False),
    Column("oi", BigInteger),
    Column("source", String(8), nullable=False),
)

candles_1d = Table(
    "candles_1d",
    metadata,
    Column("instrument_token", BigInteger, primary_key=True),
    Column("trade_date", Date, primary_key=True),
    Column("open", Double, nullable=False),
    Column("high", Double, nullable=False),
    Column("low", Double, nullable=False),
    Column("close", Double, nullable=False),
    Column("volume", BigInteger, nullable=False),
    Column("oi", BigInteger),
)

candle_coverage = Table(
    "candle_coverage",
    metadata,
    Column("instrument_token", BigInteger, primary_key=True),
    Column("interval", String(8), primary_key=True),
    Column("from_date", Date, nullable=False),
    Column("to_date", Date, nullable=False),
)

instruments = Table(
    "instruments",
    metadata,
    Column("instrument_token", BigInteger, primary_key=True),
    Column("tradingsymbol", String(64), nullable=False),
    Column("name", String(255)),
    Column("exchange", String(16), nullable=False),
    Column("is_active", Boolean, nullable=False, default=True),
)

_engine: AsyncEngine | None = None


def database_url(settings: Settings) -> tuple[URL, str]:
    """The asyncpg URL and TLS mode (``DATABASE_URL`` wins over ``DB_*``)."""
    ssl_mode: str = settings.db_ssl_mode
    if settings.database_url:
        url = make_url(settings.database_url)
        if url.get_backend_name() in ("postgres", "postgresql"):
            url = url.set(drivername="postgresql+asyncpg")
            query = dict(url.query)
            mode = query.pop("sslmode", None) or query.pop("ssl", None)
            if isinstance(mode, str):
                ssl_mode = mode
            url = url.set(query=query)
        return url, ssl_mode
    if not settings.db_host or not settings.db_user:
        raise ConfigurationError(
            "Database not configured: set DB_HOST and DB_USER (or DATABASE_URL)."
        )
    url = URL.create(
        "postgresql+asyncpg",
        username=settings.db_user,
        password=settings.db_password or None,
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
    )
    return url, ssl_mode


def ssl_argument(mode: str, root_cert: str | None) -> Any:
    if mode == "disable":
        return False
    if mode in ("prefer", "require"):
        return mode
    context = ssl.create_default_context(cafile=root_cert)
    context.check_hostname = mode == "verify-full"
    return context


def asyncpg_dsn(settings: Settings) -> tuple[str, Any]:
    """A plain asyncpg DSN and ``ssl`` argument (for the LISTEN connection)."""
    url, mode = database_url(settings)
    dsn = url.set(drivername="postgresql").render_as_string(hide_password=False)
    return dsn, ssl_argument(mode, settings.db_ssl_root_cert)


def build_engine(settings: Settings | None = None) -> AsyncEngine:
    settings = settings or get_settings()
    url, mode = database_url(settings)
    if url.get_backend_name() == "sqlite":
        return create_async_engine(url, poolclass=NullPool)
    connect_args: dict[str, Any] = {
        "ssl": ssl_argument(mode, settings.db_ssl_root_cert),
        "timeout": settings.db_connect_timeout_seconds,
        "server_settings": {"application_name": settings.app_name},
    }
    if settings.db_use_pgbouncer:
        connect_args["statement_cache_size"] = 0
    logger.info("Database: %s", url.render_as_string(hide_password=True))
    return create_async_engine(
        url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_recycle=settings.db_pool_recycle_seconds,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


async def dispose_engine() -> None:
    global _engine
    if _engine is not None:
        await _engine.dispose()
        _engine = None


def reset_engine() -> None:
    """Forget the engine (tests)."""
    global _engine
    _engine = None
