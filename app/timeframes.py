"""Timeframes, the session calendar and how much history each needs.

Only 1-minute and daily candles are stored. Intraday intervals are built from
1-minute candles, aligned to the 09:15 open like Kite's own; week and month
from daily candles.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30), "IST")
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)
SESSION_SETTLED = time(15, 35)
SESSION_MINUTES = 375

#: Minutes per bar for intervals built from 1-minute candles.
INTRADAY: dict[str, int] = {
    "minute": 1,
    "3minute": 3,
    "5minute": 5,
    "10minute": 10,
    "15minute": 15,
    "30minute": 30,
    "60minute": 60,
}
#: Trading days per bar for intervals built from daily candles (approximate).
DAILY: dict[str, int] = {"day": 1, "week": 5, "month": 21}
INTERVALS = (*INTRADAY, *DAILY)


def is_intraday(interval: str) -> bool:
    return interval in INTRADAY


def source_interval(interval: str) -> str:
    """The stored interval a timeframe is built from: ``minute`` or ``day``."""
    return "minute" if is_intraday(interval) else "day"


def now_ist() -> datetime:
    return datetime.now(IST)


def last_complete_session(now: datetime | None = None) -> date:
    """Latest date whose candles are final in the store (today only after 15:35)."""
    now = now or now_ist()
    return now.date() if now.time() >= SESSION_SETTLED else now.date() - timedelta(days=1)


def calendar_days_for(interval: str, bars: int) -> int:
    """Calendar days of history that hold at least ``bars`` bars of ``interval``.

    Trading days are turned into calendar days with weekends plus a margin for
    holidays (NSE has ~15 a year), then a few spare days.
    """
    if is_intraday(interval):
        per_day = math.ceil(SESSION_MINUTES / INTRADAY[interval])
        trading_days = math.ceil(bars / per_day)
    else:
        trading_days = bars * DAILY[interval]
    return math.ceil(trading_days * 7 / 5 * 1.08) + 4


def bar_closes_at(interval: str, minute: datetime) -> bool:
    """Whether the 1-minute candle starting at ``minute`` completes a bar of ``interval``."""
    end = minute + timedelta(minutes=1)
    if is_intraday(interval):
        elapsed = (end.hour * 60 + end.minute) - (MARKET_OPEN.hour * 60 + MARKET_OPEN.minute)
        return elapsed % INTRADAY[interval] == 0 or end.time() >= MARKET_CLOSE
    return end.time() >= MARKET_CLOSE  # the day's bar completes at the close
