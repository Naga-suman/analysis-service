"""Murphy chapter 15: Wilder's parabolic and directional movement."""

import numpy as np
import pytest

from app.calculators.builtin.ch15_wilder import dmi, parabolic
from app.engine.executor import run_calculator
from tests.test_ch04_trend import output
from tests.test_ch09_moving_averages import frame


def test_parabolic_follows_a_rise_and_accelerates():
    close = np.linspace(100, 150, 60)
    data = frame(close)
    sar, pos = parabolic(data["high"].to_numpy(), data["low"].to_numpy())
    assert pos[-1] == 1 and np.all(sar[5:] < data["low"].to_numpy()[5:])
    gaps = data["low"].to_numpy()[10:] - sar[10:]
    assert gaps[-1] < gaps[0]  # the stop closes in as the factor grows


def test_parabolic_reverses_when_the_stop_is_hit():
    close = np.r_[np.linspace(100, 130, 40), np.linspace(130, 110, 20)]
    out = output("parabolic_sar", {}, frame(close))
    assert out["position"] == -1 and out["signals"][-1]["direction"] == -1
    assert out["stop"] > close[-1]


def test_gap_through_the_stop_fills_at_the_open():
    close = np.r_[np.linspace(100, 130, 40), [120.0, 119.0]]
    data = frame(close)
    data.iloc[-2, data.columns.get_loc("open")] = 121.0
    data.iloc[-2, data.columns.get_loc("high")] = 121.5
    out = output("parabolic_sar", {}, data)
    rev = [s for s in out["signals"] if s["direction"] == -1][-1]
    assert rev["fill"] == pytest.approx(121.0)


def test_dmi_in_a_steady_rise():
    data = frame(np.linspace(100, 160, 80))
    pdi, mdi, adx = dmi(data["high"].to_numpy(), data["low"].to_numpy(), data["close"].to_numpy())
    assert pdi[-1] > 40 and mdi[-1] < 5 and adx[-1] > 50


def test_adx_regime_trending_then_range():
    out = output("adx_dmi", {}, frame(np.linspace(100, 160, 80)))
    assert (
        out["regime"] == "trending"
        and out["direction"] == 1
        and out["favours"] == "trend_following"
    )
    chop = np.r_[np.linspace(100, 160, 80), 160 + 3 * np.sin(np.arange(60) / 2)]
    out = output("adx_dmi", {}, frame(chop))
    assert out["regime"] == "trading_range" and out["adx_rising"] is False
    kinds = {s["type"] for s in out["signals"]}
    assert "adx_turned_down_from_high" in kinds


def test_dmi_filter_skips_reversals_against_the_di_lines():
    r = np.random.default_rng(4)
    close = 100 * np.exp(np.cumsum(r.normal(0, 0.015, 600)))
    plain = output("parabolic_sar", {}, frame(close))
    filt = output("parabolic_sar", {"dmi_filter": True}, frame(close))
    assert filt["trades"] < plain["trades"]


def test_bad_acceleration():
    assert run_calculator(
        "parabolic_sar", {"start": 0.5, "max_af": 0.2}, frame(np.full(20, 100.0))
    )["error"]
