"""Loading the candles an analysis needs, filling gaps through the gateway.

1. Work out the date range: the requested window plus the calculators'
   warm-up, converted to calendar days.
2. Check ``candle_coverage`` for the stored interval behind it (``minute`` or
   ``day``). If any finished session in the range is missing, ask the gateway
   to backfill it and wait (``BACKFILL_WAIT_SECONDS``).
3. Read the stored candles (today's live 1-minute candles included), add
   today's forming daily bar for day/week/month, and resample.

If the gateway is unreachable or slow the analysis still runs on what is
stored, and says so in ``warnings``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

import pandas as pd

from app.config import Settings
from app.data.candles import CandleReader
from app.data.gateway import GatewayClient
from app.data.resample import forming_day, resample
from app.errors import GatewayError
from app.logging_setup import get_logger
from app.timeframes import (
    INTRADAY,
    IST,
    calendar_days_for,
    is_intraday,
    last_complete_session,
    now_ist,
    source_interval,
)

logger = get_logger(__name__)


@dataclass
class History:
    frame: pd.DataFrame
    last_bar_complete: bool = True
    warnings: list[str] = field(default_factory=list)


class HistoryLoader:
    def __init__(
        self, reader: CandleReader, gateway: GatewayClient | None, settings: Settings
    ) -> None:
        self.reader = reader
        self.gateway = gateway
        self.settings = settings

    async def load(
        self,
        token: int,
        interval: str,
        *,
        bars: int | None = None,
        from_date: date | None = None,
        to_date: date | None = None,
        warmup: int = 0,
        now: datetime | None = None,
    ) -> History:
        """Candles of ``interval``: the latest ``bars`` (or ``from_date``..``to_date``)
        preceded by ``warmup`` extra bars where history allows."""
        now = now or now_ist()
        end = min(to_date or now.date(), now.date())
        if from_date is not None:
            start = from_date - timedelta(days=calendar_days_for(interval, warmup) if warmup else 0)
        else:
            start = end - timedelta(days=calendar_days_for(interval, (bars or 1) + warmup))

        warnings: list[str] = []
        await self.ensure_coverage(token, source_interval(interval), start, end, now, warnings)

        frame = await self._read(token, interval, start, end, now)
        frame = resample(frame, interval)
        if from_date is not None:
            first_wanted = pd.Timestamp(datetime.combine(from_date, time.min), tz=IST)
            before = frame[frame.index < first_wanted].tail(warmup)
            frame = pd.concat([before, frame[frame.index >= first_wanted]])
        else:
            frame = frame.tail((bars or 1) + warmup)

        complete = self._last_bar_complete(frame, interval, now)
        if frame.empty:
            warnings.append("No candles stored for this range.")
        return History(frame=frame, last_bar_complete=complete, warnings=warnings)

    async def ensure_coverage(
        self, token: int, stored: str, start: date, end: date, now: datetime, warnings: list[str]
    ) -> None:
        """Ask the gateway for any finished session in ``start..end`` not yet stored."""
        settled_end = min(end, last_complete_session(now))
        if settled_end < start:
            return  # only today's (live) candles are needed
        have = await self.reader.coverage(token, stored)
        if have and have[0] <= start and have[1] >= settled_end:
            return
        if self.gateway is None:
            warnings.append("History is incomplete and no gateway is configured to fetch it.")
            return
        try:
            job = await self.gateway.backfill(
                token, stored, start, settled_end, wait=self.settings.backfill_wait_seconds
            )
        except GatewayError as exc:
            logger.warning("Backfill request failed: %s", exc.message)
            warnings.append(f"History may be incomplete: {exc.message}")
            return
        status = job.get("status")
        if status == "FAILED":
            warnings.append(f"Backfill job {job.get('id')} failed: {job.get('error')}")
        elif status != "DONE":
            warnings.append(
                f"Backfill job {job.get('id')} is still {status}; using the candles stored so far."
            )

    async def _read(
        self, token: int, interval: str, start: date, end: date, now: datetime
    ) -> pd.DataFrame:
        if is_intraday(interval):
            return await self.reader.minutes(
                token,
                datetime.combine(start, time.min, tzinfo=IST),
                datetime.combine(end + timedelta(days=1), time.min, tzinfo=IST),
            )
        days = await self.reader.days(token, start, end)
        if end == now.date() and (days.empty or days.index[-1].date() < end):
            today = await self.reader.minutes(token, datetime.combine(end, time.min, tzinfo=IST))
            if not today.empty:
                days = pd.concat([days, forming_day(today)])
        return days

    @staticmethod
    def _last_bar_complete(frame: pd.DataFrame, interval: str, now: datetime) -> bool:
        if frame.empty:
            return True
        last = frame.index[-1].to_pydatetime()
        if is_intraday(interval):
            bar_end = last + timedelta(minutes=INTRADAY[interval])
            session_end = datetime.combine(last.date(), time(15, 30), tzinfo=IST)
            return now >= min(bar_end, session_end)
        settled = last_complete_session(now)
        if interval == "day":
            return last.date() <= settled
        if interval == "week":  # bars start on Monday; complete once Friday has settled
            return last.date() + timedelta(days=4) <= settled
        next_month = (last.date().replace(day=28) + timedelta(days=4)).replace(day=1)
        return next_month - timedelta(days=1) <= settled
