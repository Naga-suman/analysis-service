"""Murphy chapter 9: moving averages."""

import numpy as np
import pandas as pd
import pytest

from app.calculators.averages import adaptive_average, crossings, moving_average
from app.engine.executor import run_calculator
from tests.test_ch04_trend import output, zigzag


def frame(close, start="2024-01-01"):
    close = np.asarray(close, dtype=float)
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {"open": op, "high": np.maximum(op, close) * 1.002, "low": np.minimum(op, close) * 0.998,
         "close": close, "volume": 1000.0, "oi": np.nan},
        index=pd.date_range(start, periods=len(close), freq="B", tz="Asia/Kolkata"),
    )  # fmt: skip


def v_shape(n=120, low=80.0):
    """Down from 100 to ``low``, then back up to 100."""
    half = n // 2
    return np.r_[np.linspace(100, low, half), np.linspace(low, 100, n - half)[1:]]


# ---------------------------------------------------------------- averages


def test_simple_weighted_exponential_values():
    x = np.arange(1.0, 11.0)
    assert moving_average(x, 3)[-1] == pytest.approx(9.0)
    assert moving_average(x, 3, "weighted")[-1] == pytest.approx((8 + 9 * 2 + 10 * 3) / 6)
    e = moving_average(x, 3, "exponential")
    assert e[2] == pytest.approx(2.0) and e[3] == pytest.approx(2 + 0.5 * (4 - 2))
    assert np.isnan(moving_average(x, 3)[1])


def test_exponential_reacts_faster_than_simple():
    x = np.r_[np.full(50, 100.0), np.full(10, 110.0)]
    assert moving_average(x, 20, "exponential")[-1] > moving_average(x, 20)[-1]


def test_crossings_carry_the_side_through_touches():
    a = np.array([1, 2, 3, 3, 4, 2, 1.0])
    b = np.full(7, 3.0)
    assert crossings(a, b) == [(4, 1), (5, -1)]


def test_efficiency_is_one_in_a_straight_line_and_low_in_a_chop():
    _, er = adaptive_average(np.linspace(100, 150, 60))
    assert er[-1] == pytest.approx(1.0)
    _, er = adaptive_average(np.tile([100.0, 101.0], 30))
    assert er[-1] < 0.1


# ---------------------------------------------------------------- crossover


def test_double_crossover_sells_then_buys_in_a_v():
    out = output("ma_crossover", {"lengths": [5, 20]}, frame(v_shape()))
    kinds = [(s["type"], s["direction"]) for s in out["signals"]]
    assert kinds[-1] == ("crossover", 1)
    assert out["position"] == 1 and out["alignment"] == 1


def test_single_average_cross_waits_for_the_average_to_turn():
    out = output("ma_crossover", {"method": "single", "lengths": [20]}, frame(v_shape()))
    up = [s for s in out["signals"] if s["direction"] == 1][-1]
    assert up["average_turned"] is False  # price leads the average at a bottom
    assert up["confirmed_ts"] is not None and up["confirmed_ts"] > up["ts"]


def test_triple_alert_comes_before_confirmation():
    out = output("ma_crossover", {"method": "triple"}, frame(v_shape()))
    ups = [s for s in out["signals"] if s["direction"] == 1]
    assert [s["type"] for s in ups][:2] == ["alert", "confirmed"]
    assert ups[0]["ts"] < ups[1]["ts"]


def test_triple_needs_three_ordered_lengths():
    r = run_calculator(
        "ma_crossover", {"method": "triple", "lengths": [9, 4, 18]}, frame(v_shape())
    )
    assert r["error"]
    r = run_calculator(
        "ma_crossover", {"method": "double", "lengths": [4, 9, 18]}, frame(v_shape())
    )
    assert r["error"]


def test_whipsaws_counted_in_a_chop():
    chop = 100 + 2 * np.sin(np.arange(300) / 3)
    out = output("ma_crossover", {"method": "single", "lengths": [10]}, frame(chop))
    assert out["signals_in_lookback"] > 20 and out["whipsaw_share"] > 0.8


# ------------------------------------------------------- envelope, bollinger


def test_envelope_flags_an_overextended_rise():
    close = np.r_[np.full(40, 100.0), np.linspace(100, 112, 8)]
    out = output("ma_envelope", {}, frame(close))
    assert out["overextended"] == 1 and out["position"] > 1
    assert out["signals"][-1]["type"] == "above_upper"


def test_bollinger_squeeze_after_quiet_bars():
    r = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(r.normal(0, 0.015, 300)))
    close[-30:] = close[-31] * (1 + r.normal(0, 0.001, 30))
    out = output("bollinger_signals", {}, frame(close))
    assert out["squeeze"] is True and out["band_width_rank"] <= 10


def test_bollinger_target_after_bounce_off_the_lower_band():
    close = np.r_[
        100 + np.sin(np.arange(60) / 2), np.linspace(100, 94, 6), np.linspace(94, 103, 12)
    ]
    out = output("bollinger_signals", {}, frame(close))
    up = [s for s in out["signals"] if s["direction"] == 1 and s["after_band_touch"]][-1]
    assert up["target_status"] in ("reached", "active")


def test_bollinger_rides_the_upper_band_in_a_steady_rise():
    out = output("bollinger_signals", {}, frame(np.linspace(100, 150, 80)))
    assert out["riding_band"] == 1 and out["percent_b"] > 0.5


# ---------------------------------------------------------------- weekly rule


def test_weekly_rule_goes_long_above_four_full_weeks():
    close = np.r_[np.full(40, 100.0), np.linspace(100, 120, 20)]
    out = output("weekly_rule", {}, frame(close))
    assert out["position"] == 1
    entry = out["signals"][-1]
    assert entry["type"] == "entry" and entry["direction"] == 1
    # the channel is from whole weeks before the breakout, so it is the flat 100.2 top
    assert out["upper_channel"] > 100.2


def test_weekly_rule_continuous_reverses_and_with_exit_goes_flat():
    close = np.r_[np.full(30, 100.0), np.linspace(100, 120, 20), np.linspace(120, 112, 8)]
    data = frame(close)
    assert output("weekly_rule", {}, data)["position"] == 1  # 4 week low not broken
    out = output("weekly_rule", {"exit": 1}, data)
    assert out["position"] == 0 and out["signals"][-1]["type"] == "exit"


def test_weekly_rule_in_bars():
    close = np.r_[np.full(30, 100.0), np.linspace(100, 90, 10)]
    out = output("weekly_rule", {"unit": "bars", "entry": 20}, frame(close))
    assert out["position"] == -1


def test_weekly_rule_exit_longer_than_entry_rejected():
    r = run_calculator("weekly_rule", {"entry": 2, "exit": 4}, frame(np.full(50, 100.0)))
    assert r["error"]


# ---------------------------------------------------------------- adaptive


def test_adaptive_average_trending_in_a_straight_run():
    out = output("adaptive_ma", {}, frame(np.linspace(100, 130, 80)))
    assert out["trending"] is True and out["slope"] == 1 and out["price_above"] is True


def test_adaptive_average_is_flat_in_a_chop():
    chop = np.tile([100.0, 102.0, 101.0, 99.0], 40)
    out = output("adaptive_ma", {}, frame(chop))
    assert out["trending"] is False
    assert abs(out["value"] / 100.5 - 1) < 0.02


def test_runs_on_zigzag_history():
    data = zigzag([100, 130, 110, 150, 120], legs=40)
    for cid in ("ma_crossover", "ma_envelope", "bollinger_signals", "weekly_rule", "adaptive_ma"):
        output(cid, {}, data)
