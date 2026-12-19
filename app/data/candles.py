"""Reading the candle store into pandas."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db import candle_coverage, candles_1d, candles_1m, instruments
from app.errors import NotFoundError
from app.timeframes import IST

COLUMNS = ["open", "high", "low", "close", "volume", "oi"]


def empty_frame() -> pd.DataFrame:
    frame = pd.DataFrame(columns=COLUMNS, dtype=float)
    frame.index = pd.DatetimeIndex([], tz=IST, name="ts")
    return frame


def _frame(rows, index_col: str) -> pd.DataFrame:
    if not rows:
        return empty_frame()
    frame = pd.DataFrame(rows, columns=[index_col, *COLUMNS])
    index = pd.to_datetime(frame.pop(index_col))
    index = index.dt.tz_localize(IST) if index.dt.tz is None else index.dt.tz_convert(IST)
    frame.index = pd.DatetimeIndex(index, name="ts")
    return frame.astype(float)


class CandleReader:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def minutes(
        self, token: int, start: datetime, end: datetime | None = None
    ) -> pd.DataFrame:
        """1-minute candles with ``start <= ts`` (``< end``), oldest first."""
        t = candles_1m.c
        cond = [t.instrument_token == token, t.ts >= start]
        if end is not None:
            cond.append(t.ts < end)
        stmt = select(t.ts, *(t[c] for c in COLUMNS)).where(and_(*cond)).order_by(t.ts)
        async with self.engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()
        return _frame(rows, "ts")

    async def latest_minute(self, token: int, since: datetime) -> datetime | None:
        """Start of the newest stored 1-minute candle at or after ``since``."""
        t = candles_1m.c
        stmt = (
            select(t.ts)
            .where(t.instrument_token == token, t.ts >= since)
            .order_by(t.ts.desc())
            .limit(1)
        )
        async with self.engine.connect() as conn:
            ts = await conn.scalar(stmt)
        if ts is None:
            return None
        return ts.replace(tzinfo=IST) if ts.tzinfo is None else ts.astimezone(IST)

    async def minutes_at(self, tokens: list[int], minute: datetime) -> dict[int, pd.DataFrame]:
        """The 1-minute candle at ``minute`` for each token (for live updates)."""
        t = candles_1m.c
        stmt = select(t.instrument_token, t.ts, *(t[c] for c in COLUMNS)).where(
            t.instrument_token.in_(tokens), t.ts == minute
        )
        async with self.engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()
        out: dict[int, pd.DataFrame] = {}
        for row in rows:
            out[row[0]] = _frame([row[1:]], "ts")
        return out

    async def days(self, token: int, start: date, end: date | None = None) -> pd.DataFrame:
        """Daily candles from ``start`` (to ``end`` inclusive); index = midnight IST."""
        t = candles_1d.c
        cond = [t.instrument_token == token, t.trade_date >= start]
        if end is not None:
            cond.append(t.trade_date <= end)
        stmt = (
            select(t.trade_date, *(t[c] for c in COLUMNS)).where(and_(*cond)).order_by(t.trade_date)
        )
        async with self.engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()
        return _frame(rows, "trade_date")

    async def coverage(self, token: int, interval: str) -> tuple[date, date] | None:
        t = candle_coverage.c
        stmt = select(t.from_date, t.to_date).where(
            t.instrument_token == token, t.interval == interval
        )
        async with self.engine.connect() as conn:
            row = (await conn.execute(stmt)).first()
        return (row[0], row[1]) if row else None

    async def resolve(
        self, *, token: int | None = None, symbol: str | None = None
    ) -> tuple[int, str | None, str | None]:
        """``(instrument_token, tradingsymbol, exchange)`` from the instrument master."""
        t = instruments.c
        if token is not None:
            stmt = select(t.instrument_token, t.tradingsymbol, t.exchange).where(
                t.instrument_token == token
            )
        else:
            exchange, _, name = (symbol or "").upper().rpartition(":")
            stmt = (
                select(t.instrument_token, t.tradingsymbol, t.exchange)
                .where(t.exchange == (exchange or "NSE"), t.tradingsymbol == name)
                .order_by(t.is_active.desc())
                .limit(1)
            )
        async with self.engine.connect() as conn:
            row = (await conn.execute(stmt)).first()
        if row is None:
            if token is not None:
                return token, None, None  # unknown to the master; candles may still exist
            raise NotFoundError(
                f"'{symbol}' is not in the instrument master. Sync it in the gateway: "
                "POST /api/v1/instruments/sync?exchange=NSE."
            )
        return int(row[0]), row[1], row[2]
