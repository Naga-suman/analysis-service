"""Every test gets a throw-away SQLite file with the gateway's tables."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, time, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine, insert

from app.config import Settings, get_settings
from app.db import candle_coverage, candles_1d, candles_1m, instruments, metadata, reset_engine
from app.timeframes import IST

API_TOKEN = "test-token"
TOKEN = 408065


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # never read the real .env
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "store.db"
    engine = create_engine(f"sqlite:///{path}")
    metadata.create_all(engine)
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{path}")
    monkeypatch.setenv("SERVICE_API_KEY", API_TOKEN)
    monkeypatch.setenv("KITE_API_URL", "http://gateway.invalid")
    monkeypatch.setenv("BACKFILL_WAIT_SECONDS", "0")
    get_settings.cache_clear()
    reset_engine()
    yield engine
    engine.dispose()
    reset_engine()
    get_settings.cache_clear()


def minute_rows(token: int, day: date, *, start=time(9, 15), count=375, base=100.0, step=0.1):
    """``count`` 1-minute candles from ``start`` on ``day``; close rises by ``step``."""
    rows, t0 = [], datetime.combine(day, start, tzinfo=IST)
    for i in range(count):
        c = base + i * step
        rows.append(
            {"instrument_token": token, "ts": t0 + timedelta(minutes=i), "open": c - step / 2,
             "high": c + 0.3, "low": c - 0.3, "close": c, "volume": 100 + i, "oi": None,
             "source": "kite"}
        )  # fmt: skip
    return rows


def seed(engine, *, token=TOKEN, days=3, today: date | None = None, daily=60, cover=True):
    """Store ``days`` sessions of minutes and ``daily`` daily candles ending yesterday."""
    today = today or datetime.now(IST).date()
    first = today - timedelta(days=days)
    with engine.begin() as conn:
        conn.execute(
            insert(instruments),
            [
                {
                    "instrument_token": token,
                    "tradingsymbol": "INFY",
                    "exchange": "NSE",
                    "is_active": True,
                }
            ],
        )
        rows = []
        for n in range(days):
            rows += minute_rows(token, first + timedelta(days=n), base=100 + n * 40)
        conn.execute(insert(candles_1m), rows)
        rng = np.random.default_rng(1)
        closes = 1000 + np.cumsum(rng.normal(0, 10, daily))
        conn.execute(
            insert(candles_1d),
            [
                {"instrument_token": token, "trade_date": today - timedelta(days=daily - i),
                 "open": c - 2, "high": c + 8, "low": c - 8, "close": float(c), "volume": 1000,
                 "oi": None}
                for i, c in enumerate(closes)
            ],
        )  # fmt: skip
        if cover:
            conn.execute(
                insert(candle_coverage),
                [
                    {"instrument_token": token, "interval": "minute",
                     "from_date": today - timedelta(days=400), "to_date": today},
                    {"instrument_token": token, "interval": "day",
                     "from_date": today - timedelta(days=4000), "to_date": today},
                ],
            )  # fmt: skip


def run(coro):
    return asyncio.run(coro)
