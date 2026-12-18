"""Murphy appendix B: market profile."""

import numpy as np
import pandas as pd
import pytest

from app.calculators.builtin.chB_market_profile import build, value_area
from app.engine.executor import run_calculator
from tests.test_ch04_trend import output
from tests.test_ch09_moving_averages import frame


def session_frame(days):
    """days: per day, a list of (low, high) per 30-minute period from 09:15."""
    idx, rows = [], []
    for d, periods in zip(pd.bdate_range("2024-01-01", periods=len(days)), days, strict=True):
        idx.extend(pd.date_range(d + pd.offsets.Minute(555), periods=len(periods), freq="30min"))
        rows.extend(periods)
    a = np.array(rows, dtype=float)
    mid = a.mean(1)
    return pd.DataFrame(
        {"open": mid, "high": a[:, 1], "low": a[:, 0], "close": mid, "volume": 1.0, "oi": np.nan},
        index=pd.DatetimeIndex(idx).tz_localize("Asia/Kolkata"),
    )


BOOK = [(161, 165), (163, 166), (162, 166), (163, 167)]  # figure B.3


def test_book_example_letters_and_value_area():
    bars = session_frame([BOOK])
    tpo, periods = build(bars, 1.0, 30)
    assert tpo[161] == "A" and tpo[166] == "BCD" and tpo[167] == "D" and tpo[164] == "ABCD"
    counts = {r: len(s) for r, s in tpo.items()}
    assert value_area(counts, 0.7) == (164, 162, 166)


def test_profile_output_and_day_type():
    out = output("market_profile", {"tick": 1.0}, session_frame([BOOK, BOOK]))
    s = out["latest"]
    assert s["poc"] == 164 and (s["value_area_low"], s["value_area_high"]) == (162, 166)
    assert s["initial_balance"] == {"high": 166.0, "low": 161.0}
    assert s["range_extension"] == {"up": ["D"], "down": []}
    assert s["day_type"] == "normal_variation"
    assert s["value_migration"] == "overlapping"


def test_trend_day_with_selling_tail_and_higher_value():
    normal = [(100, 102), (100, 102), (100.5, 101.5), (100, 101.5)]
    trend = [(101.5, 102.5), (102.5, 103.5), (103, 105), (104.5, 106), (105.5, 107), (106, 108)]
    out = output("market_profile", {"tick": 0.5}, session_frame([normal, trend]))
    s = out["latest"]
    assert s["day_type"] == "trend" and s["tpo"]["imbalance"] is None
    assert s["value_migration"] == "higher" and s["activity"] == "initiating_buying"
    assert s["extremes"]["buying_extreme"] is True  # single prints at 101.5, 102


def test_neutral_day_and_composite():
    neutral = [(100, 102), (100.5, 102), (102, 103), (99, 101), (100, 101)]
    out = output(
        "market_profile",
        {"tick": 0.5, "composite_days": 3},
        session_frame([BOOK, neutral, neutral]),
    )
    assert out["latest"]["day_type"] == "neutral"
    assert out["composite"]["sessions"] == 3


def test_needs_intraday_bars():
    assert (
        "intraday"
        in run_calculator("market_profile", {}, frame(np.linspace(100, 110, 30)))["error"]
    )


def test_auto_tick():
    out = output("market_profile", {}, session_frame([BOOK, BOOK]))
    assert out["tick"] == pytest.approx(0.2)
