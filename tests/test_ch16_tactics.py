"""Murphy chapter 16: trade plan and intraday pivots."""

import numpy as np
import pandas as pd
import pytest

from app.calculators.builtin.ch16_tactics import open_gaps
from app.engine.executor import run_calculator
from tests.test_ch04_trend import output, zigzag


def test_open_gaps():
    high = np.array([10, 11, 15, 16, 17.0])
    low = np.array([9, 10, 13, 14, 15.0])
    assert open_gaps(high, low) == [(2, 11.0, 13.0)]
    low[-1] = 10.5  # a later bar fills it
    assert open_gaps(high, low) == []


def uptrend():
    return zigzag([100, 120, 110, 135, 124, 150, 140], legs=12, seed=1, noise=0.0)


def test_long_plan_stops_under_support_and_sizes():
    data = uptrend()
    out = output(
        "trade_plan", {"side": "long", "equity": 1_000_000, "max_risk_pct": 1, "lot_size": 10}, data
    )
    entry = out["entry"]
    assert out["stop"] < entry and out["stop_level"]["high"] < entry
    assert out["stop"] < out["stop_level"]["low"]
    cap = out["size_cap"]
    assert cap["units"] % 10 == 0 and cap["loss_at_stop"] <= 10_000 + 1e-6
    assert cap["value"] <= 150_000 + 1e-6


def test_auto_side_follows_the_trend_and_retracement_zone():
    out = output("trade_plan", {}, uptrend())
    assert out["side"] == "long" and out["with_trend"] is True
    z = out["retracement_zone"]
    assert z is not None and z["low"] < z["high"]


def test_target_at_next_resistance_and_reward_risk():
    # Rally to 150, fall to 120: support near 110-124, resistance at 135 and 150.
    data = zigzag([100, 135, 110, 150, 124, 140, 120], legs=12, seed=1, noise=0.0)
    out = output("trade_plan", {"side": "long", "swing_bars": 5}, data)
    assert out["target"] is not None and out["target"] > out["entry"]
    rr = (out["target"] - out["entry"]) / (out["entry"] - out["stop"])
    assert out["reward_risk"] == pytest.approx(rr)
    assert out["meets_reward_risk"] == (rr >= 3)


def intraday(days):
    """days: list of per-day lists of (open, high, low, close) 15-minute bars from 09:15."""
    dates = pd.bdate_range("2024-01-01", periods=len(days))
    idx, rows = [], []
    for d, bars in zip(dates, days, strict=True):
        idx.extend(pd.date_range(d + pd.offsets.Minute(555), periods=len(bars), freq="15min"))
        rows.extend(bars)
    a = np.array(rows, dtype=float)
    return pd.DataFrame(
        {
            "open": a[:, 0],
            "high": a[:, 1],
            "low": a[:, 2],
            "close": a[:, 3],
            "volume": 1.0,
            "oi": np.nan,
        },
        index=pd.DatetimeIndex(idx).tz_localize("Asia/Kolkata"),
    )


def flat(n, px=100.0):
    return [(px, px + 0.5, px - 0.5, px)] * n


def test_buy_stop_above_previous_high_after_quiet_period():
    day1 = flat(25)  # high 100.5, close 100
    day2 = [(100.2, 100.4, 99.8, 100.2)] * 2  # opens above yesterday's close, below its high
    day2 += [(100.2, 101.0, 100.0, 100.9)]  # 09:45: breaks 100.5
    day2 += [(100.9, 101.5, 100.8, 101.4)] * 22
    out = output("intraday_pivots", {}, intraday([day1, day2]))
    s = out["today"]
    assert s["rule"] == "above_previous_high" and s["direction"] == 1
    assert s["fill"] == pytest.approx(100.5) and s["stop"] == pytest.approx(99.8)
    assert s["confirmed"] is True and s["time"] == "09:45"
    assert out["pivots"]["previous_high"] == pytest.approx(100.5)


def test_no_action_in_the_first_30_minutes():
    day1 = flat(25)
    day2 = [(100.2, 101.0, 100.0, 100.9)] + [(100.9, 100.95, 100.8, 100.9)] * 24
    out = output("intraday_pivots", {}, intraday([day1, day2]))
    assert out["today"] is None or out["today"]["time"] != "09:15"


def test_late_rule_and_incomplete_day():
    day1 = flat(25)
    day2 = [(99.0, 99.3, 98.8, 99.0)] * 23 + [(99.0, 99.6, 98.9, 99.5)]  # 15:00 breaks the day high
    out = output("intraday_pivots", {}, intraday([day1, day2]))
    s = out["today"]
    assert s["rule"] == "late_above_day_high" and s["stop"] == pytest.approx(99.0)
    assert s["complete"] is False and s["confirmed"] is None


def test_needs_intraday_bars():
    data = uptrend()
    assert "intraday" in run_calculator("intraday_pivots", {}, data)["error"]
