"""Building any interval from stored 1-minute or daily candles."""

from __future__ import annotations

import pandas as pd

from app.timeframes import INTRADAY, IST

# Any 09:15: bins of 1, 3, 5, 10, 15, 30 and 60 minutes divide a day (1440 min),
# so one origin aligns every day's bins to the open, as Kite's candles are.
_ORIGIN = pd.Timestamp("2000-01-03 09:15", tz=IST)

_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "oi": "last",
}


def resample(frame: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Aggregate 1-minute (intraday intervals) or daily (week, month) candles.

    Bars are labelled with their open time. Bins with no trades are dropped,
    as in Kite's data. ``minute`` and ``day`` are returned unchanged.
    """
    if interval in ("minute", "day") or frame.empty:
        return frame
    if interval in INTRADAY:
        rule = f"{INTRADAY[interval]}min"
        out = frame.resample(rule, origin=_ORIGIN, label="left", closed="left").agg(_AGG)
    elif interval == "week":
        out = frame.resample("W-MON", label="left", closed="left").agg(_AGG)
    elif interval == "month":
        out = frame.resample("MS").agg(_AGG)
    else:
        raise ValueError(f"unknown interval {interval}")
    return out.dropna(subset=["open"])


def forming_day(minutes: pd.DataFrame) -> pd.DataFrame:
    """Today's daily bar so far, from today's 1-minute candles (one row or empty)."""
    if minutes.empty:
        return minutes
    day = minutes.index[-1].normalize()
    today = minutes[minutes.index >= day]
    row = {
        "open": today["open"].iloc[0],
        "high": today["high"].max(),
        "low": today["low"].min(),
        "close": today["close"].iloc[-1],
        "volume": today["volume"].sum(),
        "oi": today["oi"].iloc[-1],
    }
    return pd.DataFrame([row], index=pd.DatetimeIndex([day], name="ts"), dtype=float)
