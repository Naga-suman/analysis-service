"""Live analysis.

The gateway writes each closed 1-minute candle and then sends
``NOTIFY candles_1m '{"ts": ..., "tokens": [...]}'``. This engine LISTENs on
one dedicated connection, reads the new candles for the instruments someone
subscribed to, and re-runs each subscription's calculators:

* ``on="close"``: when the new minute completes a bar of the subscription's
  interval (09:15 + n x interval, or the 15:30 close);
* ``on="minute"``: on every new minute, over the still-forming bar.

Per instrument it keeps a rolling buffer of 1-minute candles (as many as the
largest subscription needs) and, for day/week/month subscriptions, the daily
candles, so each update is a resample of memory, not a database query.
After a dropped connection it reconnects and catches up from the database.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

import pandas as pd

from app.config import Settings
from app.data.candles import CandleReader, empty_frame
from app.data.history import HistoryLoader
from app.data.resample import forming_day, resample
from app.engine.analyze import AnalysisService, warmup_for
from app.errors import BadRequestError
from app.logging_setup import get_logger
from app.schemas import CalculatorCall, LiveSubscribe
from app.timeframes import (
    INTRADAY,
    IST,
    bar_closes_at,
    calendar_days_for,
    is_intraday,
    now_ist,
)

logger = get_logger(__name__)

CHANNEL = "candles_1m"
SESSION_MINUTES_SLACK = 400

Send = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass(eq=False)
class Subscription:
    client: object
    id: str
    token: int
    symbol: str | None
    interval: str
    calls: list[CalculatorCall]
    on: str
    bars: int
    warmup: int
    send: Send

    @property
    def minutes_needed(self) -> int:
        if is_intraday(self.interval):
            return (self.bars + self.warmup) * INTRADAY[self.interval] + SESSION_MINUTES_SLACK
        return SESSION_MINUTES_SLACK  # today's minutes, for the forming daily bar

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "instrument_token": self.token,
            "symbol": self.symbol,
            "interval": self.interval,
            "on": self.on,
            "bars": self.bars,
            "calculators": [c.model_dump() for c in self.calls],
        }


@dataclass
class TokenBuffer:
    minutes: pd.DataFrame = field(default_factory=empty_frame)
    days: pd.DataFrame | None = None
    days_for: date | None = None


class LiveEngine:
    def __init__(
        self,
        settings: Settings,
        reader: CandleReader,
        history: HistoryLoader,
        analysis: AnalysisService,
        *,
        connect: Callable[[], Awaitable[Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.reader = reader
        self.history = history
        self.analysis = analysis
        self._connect = connect
        self.subs: dict[tuple[int, str], Subscription] = {}
        self.buffers: dict[int, TokenBuffer] = defaultdict(TokenBuffer)
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=10_000)
        self._tasks: list[asyncio.Task] = []
        self._lock = asyncio.Lock()
        self.listening = False
        self.last_notification_at: datetime | None = None
        self.last_minute: datetime | None = None
        self.last_error: str | None = None
        self.updates_sent = 0

    # -- lifecycle -------------------------------------------------------

    def start(self) -> None:
        if self._connect is not None and not self._tasks:
            self._tasks = [
                asyncio.create_task(self._listen_loop(), name="live-listen"),
                asyncio.create_task(self._process_loop(), name="live-process"),
            ]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []

    def status(self) -> dict[str, Any]:
        return {
            "listening": self.listening,
            "subscriptions": len(self.subs),
            "instruments": len({s.token for s in self.subs.values()}),
            "last_notification_at": self.last_notification_at,
            "last_minute": self.last_minute,
            "updates_sent": self.updates_sent,
            "last_error": self.last_error,
        }

    # -- subscriptions ---------------------------------------------------

    async def subscribe(self, client: object, msg: LiveSubscribe, send: Send) -> Subscription:
        if len(self.subs) >= self.settings.live_max_subscriptions:
            raise BadRequestError("Too many live subscriptions on this server.")
        token, symbol, exchange = await self.reader.resolve(
            token=msg.instrument_token, symbol=msg.symbol
        )
        sub = Subscription(
            client=client,
            id=msg.id,
            token=token,
            symbol=f"{exchange}:{symbol}" if symbol else None,
            interval=msg.interval,
            calls=msg.calculators,
            on=msg.on,
            bars=msg.bars,
            warmup=warmup_for(msg.calculators),
            send=send,
        )
        if (sub.bars + sub.warmup) > self.settings.max_bars:
            raise BadRequestError(f"bars + warm-up exceeds MAX_BARS ({self.settings.max_bars}).")
        async with self._lock:
            await self._prime(sub)
            self.subs[(id(client), sub.id)] = sub
        await self._compute(sub, trigger="snapshot", minute=self.last_minute)
        return sub

    def unsubscribe(self, client: object, sub_id: str) -> bool:
        removed = self.subs.pop((id(client), sub_id), None) is not None
        self._forget_unused()
        return removed

    def drop_client(self, client: object) -> None:
        for key in [k for k in self.subs if k[0] == id(client)]:
            del self.subs[key]
        self._forget_unused()

    def subscriptions_of(self, client: object) -> list[Subscription]:
        return [s for k, s in self.subs.items() if k[0] == id(client)]

    def _forget_unused(self) -> None:
        used = {s.token for s in self.subs.values()}
        for token in [t for t in self.buffers if t not in used]:
            del self.buffers[token]

    async def _prime(self, sub: Subscription) -> None:
        """Load enough stored history for ``sub`` into its instrument's buffer."""
        now = now_ist()
        buf = self.buffers[sub.token]
        warnings: list[str] = []
        if is_intraday(sub.interval):
            days_back = calendar_days_for(sub.interval, sub.bars + sub.warmup)
            start = now.date() - timedelta(days=days_back)
        else:
            start = now.date()
            days_back = calendar_days_for(sub.interval, sub.bars + sub.warmup)
            day_start = now.date() - timedelta(days=days_back)
            await self.history.ensure_coverage(
                sub.token, "day", day_start, now.date(), now, warnings
            )
            days = await self.reader.days(sub.token, day_start)
            if buf.days is None or len(days) > len(buf.days):
                buf.days, buf.days_for = days, now.date()
        if is_intraday(sub.interval):
            await self.history.ensure_coverage(
                sub.token, "minute", start, now.date(), now, warnings
            )
        have_from = buf.minutes.index[0].date() if len(buf.minutes) else None
        if have_from is None or have_from > start:
            buf.minutes = await self.reader.minutes(
                sub.token, datetime.combine(start, time.min, tzinfo=IST)
            )
        for w in warnings:
            await sub.send({"type": "warning", "id": sub.id, "message": w})

    # -- new candles -----------------------------------------------------

    async def on_candles(self, minute: datetime, tokens: list[int]) -> None:
        """Handle ``NOTIFY candles_1m`` for ``minute``: update buffers, recompute."""
        self.last_minute = minute
        wanted = [t for t in tokens if t in {s.token for s in self.subs.values()}]
        if not wanted:
            return
        new = await self.reader.minutes_at(wanted, minute)
        async with self._lock:
            for token, rows in new.items():
                self._append(token, rows)
            await self._refresh_days(minute.date(), wanted)
        due = [
            s for s in list(self.subs.values())
            if s.token in new and (s.on == "minute" or bar_closes_at(s.interval, minute))
        ]  # fmt: skip
        await asyncio.gather(*(self._compute(s, trigger=s.on, minute=minute) for s in due))

    def _append(self, token: int, rows: pd.DataFrame) -> None:
        buf = self.buffers[token]
        frame = pd.concat([buf.minutes, rows]) if len(buf.minutes) else rows
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        keep = max((s.minutes_needed for s in self.subs.values() if s.token == token), default=0)
        buf.minutes = frame.tail(keep) if keep else frame

    async def _refresh_days(self, today: date, tokens: list[int]) -> None:
        """On a new day, reload daily candles (yesterday's is final by now)."""
        for token in tokens:
            buf = self.buffers[token]
            if buf.days is not None and buf.days_for != today:
                start = buf.days.index[0].date() if len(buf.days) else today - timedelta(days=400)
                buf.days, buf.days_for = await self.reader.days(token, start), today

    def frame_for(self, sub: Subscription) -> pd.DataFrame:
        buf = self.buffers[sub.token]
        if is_intraday(sub.interval):
            frame = resample(buf.minutes, sub.interval)
        else:
            days = buf.days if buf.days is not None else empty_frame()
            if len(buf.minutes):
                today = buf.minutes.index[-1].normalize()
                if not len(days) or days.index[-1] < today:
                    days = pd.concat([days, forming_day(buf.minutes)])
            frame = resample(days, sub.interval)
        return frame.tail(sub.bars + sub.warmup)

    async def _compute(self, sub: Subscription, *, trigger: str, minute: datetime | None) -> None:
        frame = self.frame_for(sub)
        message: dict[str, Any] = {
            "type": "result",
            "id": sub.id,
            "trigger": trigger,
            "instrument_token": sub.token,
            "symbol": sub.symbol,
            "interval": sub.interval,
            "minute": minute.isoformat() if minute else None,
            "bar_closed": bool(minute and bar_closes_at(sub.interval, minute)),
            "bar_time": frame.index[-1].isoformat() if len(frame) else None,
            "candle_count": len(frame),
        }
        if len(frame):
            results = await self.analysis.run_calls(sub.calls, frame)
            message["results"] = {k: v.model_dump(mode="json") for k, v in results.items()}
        else:
            message["results"] = {}
            message["warning"] = "No candles stored yet for this instrument."
        try:
            await sub.send(message)
            self.updates_sent += 1
        except Exception as exc:  # noqa: BLE001 - client gone; cleaned up by its handler
            logger.debug("Live send failed for %s: %s", sub.id, exc)

    # -- LISTEN ----------------------------------------------------------

    def _on_notify(self, _conn: Any, _pid: int, _channel: str, payload: str) -> None:
        self.last_notification_at = now_ist()
        try:
            self._queue.put_nowait(payload)
        except asyncio.QueueFull:
            logger.warning("Live queue full; dropping a notification.")

    async def _listen_loop(self) -> None:
        backoff = 1.0
        while True:
            conn = None
            try:
                conn = await self._connect()
                await conn.add_listener(CHANNEL, self._on_notify)
                self.listening, self.last_error, backoff = True, None, 1.0
                logger.info("Listening on '%s' for new candles.", CHANNEL)
                await self._catch_up()
                while not conn.is_closed():
                    await asyncio.sleep(15)
                    await conn.execute("SELECT 1")  # detect a dead connection
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reconnect
                self.last_error = f"{exc.__class__.__name__}: {exc}"
                logger.warning("Live listener: %s; reconnecting in %.0fs", self.last_error, backoff)
            finally:
                self.listening = False
                if conn is not None and not conn.is_closed():
                    try:
                        await conn.close()
                    except Exception:  # noqa: BLE001
                        pass
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)

    async def _process_loop(self) -> None:
        while True:
            payload = await self._queue.get()
            try:
                data = json.loads(payload)
                minute = datetime.fromisoformat(data["ts"]).astimezone(IST)
                await self.on_candles(minute, [int(t) for t in data.get("tokens", [])])
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - keep processing
                logger.exception("Live update failed for payload %s", payload[:200])

    async def _catch_up(self) -> None:
        """After (re)connecting, load candles missed while disconnected."""
        async with self._lock:
            for token, buf in list(self.buffers.items()):
                if not len(buf.minutes):
                    continue
                since = buf.minutes.index[-1].to_pydatetime() + timedelta(minutes=1)
                missed = await self.reader.minutes(token, since)
                if len(missed):
                    self._append(token, missed)
        for sub in list(self.subs.values()):
            await self._compute(sub, trigger="catch_up", minute=self.last_minute)
