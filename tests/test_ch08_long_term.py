"""Murphy chapter 8: long_term_view."""

import numpy as np
import pandas as pd
import pytest

from tests.test_ch04_trend import output, zigzag

LEG = 160  # daily bars per leg: legs of about seven months
# A floor near 150 tested three times over about three years, then a long uptrend.
MEMORY = [100, 200, 150, 240, 152, 230, 149, 260, 200, 320, 260, 400, 330, 480, 420, 560]
RISE = [100, 150, 125, 190, 160, 240, 200, 300, 250, 380, 320, 480, 420, 560]


def view(data, **params):
    return output("long_term_view", params, data)


def test_resamples_to_week_and_month():
    data = zigzag(MEMORY, legs=LEG)
    out = view(data)
    assert out["bars"]["day"] == len(data)
    assert out["bars"]["week"] == pytest.approx(len(data) / 5, abs=2)
    assert out["bars"]["month"] == pytest.approx(len(data) / 21.7, abs=3)
    assert out["range"]["history_years"] > 9


def test_a_level_tested_years_apart_is_major():
    out = view(zigzag(MEMORY, legs=LEG), max_levels=10)
    floor = [z for z in out["major_support"] if z["low"] <= 155 and z["high"] >= 145]
    assert floor, out["major_support"]
    assert floor[0]["touches"] >= 3 and floor[0]["years_between"] >= 2
    assert floor[0]["troughs"] >= 3


def noisy_rise(seed):
    return zigzag(RISE, legs=LEG, noise=0.01, seed=seed)  # about 1% daily noise, like a stock


def test_all_timeframes_up_is_aligned_in_most_noisy_runs():
    outs = [view(noisy_rise(seed)) for seed in range(6)]
    aligned = [o for o in outs if o["aligned"]]
    assert len(aligned) >= 4
    for o in aligned:
        assert {k: t["direction"] for k, t in o["trends"].items()} == {
            "month": 1,
            "week": 1,
            "day": 1,
        }
        assert o["allowed_direction"] == 1 and o["against_the_weekly"] == []
        assert o["range"]["position"] > 0.8


def test_a_daily_pullback_inside_a_weekly_uptrend_goes_against_the_filter():
    hits = 0
    for seed in range(6):
        data = noisy_rise(seed)
        top = data["close"].iloc[-1]
        steps = [1, 0.97, 0.985, 0.955, 0.97, 0.94, 0.955]  # about 6%: below the weekly swing size
        dip = zigzag([top * k for k in steps], legs=8, noise=0.004, seed=seed)
        dip.index = dip.index - dip.index[0] + data.index[-1]
        out = view(pd.concat([data, dip.iloc[1:]]), day_swing_bars=3)
        if out["against_the_weekly"] == ["day"]:
            hits += 1
            assert out["trends"]["week"]["direction"] == 1 == out["allowed_direction"]
            assert out["trends"]["day"]["direction"] == -1 and out["aligned"] is False
    assert hits >= 4


def test_monthly_reversal_on_the_latest_month_is_provisional():
    data = zigzag(RISE, legs=LEG)
    months = data.index.tz_localize(None).to_period("M")
    k = np.flatnonzero(months == months[-1])
    # This month: a new high above anything in a year, then a close under last month's close.
    prev_close = data["close"][months == months[-1] - 1].iloc[-1]
    data.iloc[k[0], data.columns.get_loc("high")] = data["high"].max() * 1.05
    data.iloc[k[-1], data.columns.get_loc("close")] = prev_close * 0.97
    data.iloc[k[-1], data.columns.get_loc("low")] = prev_close * 0.96
    rev = view(data)["monthly_reversal"]
    assert rev["type"] == "top" and rev["direction"] == -1 and rev["provisional"] is True


def test_short_history_leaves_the_monthly_trend_forming():
    out = view(zigzag(RISE[:5], legs=60))
    assert out["trends"]["month"]["enough_history"] is False
    assert out["trends"]["month"]["status"] == "forming"
    assert out["aligned"] is False
