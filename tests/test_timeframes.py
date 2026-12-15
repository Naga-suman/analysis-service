from datetime import date, datetime, time

import pandas as pd

from app.data.candles import CandleReader
from app.data.resample import forming_day, resample
from app.db import get_engine
from app.timeframes import IST, bar_closes_at, calendar_days_for
from tests.conftest import TOKEN, minute_rows, run, seed

D = date(2026, 12, 14)


def frame(rows):
    df = pd.DataFrame(rows).set_index("ts")[["open", "high", "low", "close", "volume", "oi"]]
    df.index = pd.DatetimeIndex(df.index, name="ts")
    return df.astype(float)


def test_intraday_bars_are_aligned_to_the_open():
    df = frame(minute_rows(1, D))  # 09:15 .. 15:29
    m15 = resample(df, "15minute")
    assert len(m15) == 25
    first = m15.iloc[0]
    assert m15.index[0] == pd.Timestamp("2026-12-14 09:15", tz=IST)
    assert first.open == df.iloc[0].open and first.close == df.iloc[14].close
    assert first.volume == df.iloc[:15].volume.sum()

    h1 = resample(df, "60minute")
    assert [t.strftime("%H:%M") for t in h1.index] == [
        "09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15",
    ]  # fmt: skip
    assert h1.iloc[-1].volume == df.iloc[-15:].volume.sum()  # last bar: 15:15-15:29
    assert [t.strftime("%H:%M") for t in resample(df, "10minute").index[:2]] == ["09:15", "09:25"]


def test_quiet_minutes_do_not_make_empty_bars():
    rows = minute_rows(1, D, count=5) + minute_rows(1, D, start=time(10, 0), count=5)
    assert [t.strftime("%H:%M") for t in resample(frame(rows), "15minute").index] == [
        "09:15", "10:00",
    ]  # fmt: skip


def test_bar_close_detection():
    at = lambda h, m: datetime(2026, 12, 14, h, m, tzinfo=IST)  # noqa: E731
    assert bar_closes_at("15minute", at(9, 29)) and not bar_closes_at("15minute", at(9, 28))
    assert bar_closes_at("60minute", at(10, 14)) and bar_closes_at("60minute", at(15, 29))
    assert bar_closes_at("day", at(15, 29)) and not bar_closes_at("day", at(15, 28))
    assert bar_closes_at("minute", at(11, 7))


def test_calendar_days_cover_the_bars():
    assert calendar_days_for("15minute", 25) >= 1 + 4
    assert calendar_days_for("day", 200) >= 280


def test_forming_day_and_week_from_daily(db):
    seed(db, today=D)

    async def go():
        reader = CandleReader(get_engine())
        today = await reader.minutes(TOKEN, datetime(2026, 12, 13, tzinfo=IST))
        day = forming_day(today)
        assert len(day) == 1 and day.iloc[0].open == today.iloc[0].open
        days = await reader.days(TOKEN, date(2026, 10, 1))
        weeks = resample(days, "week")
        assert all(t.weekday() == 0 for t in weeks.index)
        assert weeks.volume.sum() == days.volume.sum()

    run(go())
