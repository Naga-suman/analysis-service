"""Murphy chapter 10: oscillators."""

import numpy as np
import pandas as pd
import pytest

from app.calculators.builtin.ch10_oscillators import OscillatorParams, _lines, _osc_swings
from app.engine.executor import run_calculator
from tests.test_ch04_trend import output, zigzag
from tests.test_ch09_moving_averages import frame

TYPES = ["momentum", "roc", "ma_difference", "cci", "rsi", "stochastic", "williams_r", "macd"]


def osc(kind, data, **params):
    return output("oscillator", {"type": kind, "max_signals": 500, **params}, data)


def line(kind, data, **params):
    return _lines(data, OscillatorParams(type=kind, **params))


def test_momentum_and_rate_of_change_formulas():
    data = frame(np.arange(100.0, 130.0))
    m, _ = line("momentum", data)
    r, _ = line("roc", data)
    assert m[-1] == pytest.approx(10.0)
    assert r[-1] == pytest.approx(100 * 129 / 119)


def test_rsi_bounds_and_wilder_value():
    up = frame(np.linspace(100, 150, 60))
    r, _ = line("rsi", up)
    assert r[-1] == pytest.approx(100.0)
    alt = frame(np.tile([100.0, 101.0], 40))
    r, _ = line("rsi", alt)
    assert 40 < r[-1] < 60


def test_stochastic_and_williams_at_top_of_range():
    data = frame(np.linspace(100, 130, 40))
    k, d = line("stochastic", data)
    w, _ = line("williams_r", data)
    assert k[-1] > 80 and d[-1] > 80
    assert w[-1] > -20


def test_cci_scale_is_near_100_for_a_steady_rise():
    c, _ = line("cci", frame(np.linspace(100, 130, 60)))
    assert 60 < c[-1] < 200


def test_macd_lines():
    data = frame(np.r_[np.full(60, 100.0), np.linspace(100, 120, 20)])
    m, s = line("macd", data)
    assert m[-1] > s[-1] > 0


@pytest.mark.parametrize("kind", TYPES)
def test_every_type_runs_with_weekly_filter(kind):
    data = zigzag([100, 140, 115, 160, 130, 170], legs=80, noise=0.01)
    out = osc(kind, data, weekly_filter=True)
    assert out["value"] is not None and out["upper"] > out["lower"]
    assert out["weekly"]["enough_history"] is True
    for e in out["signals"]:
        assert "agrees_with_weekly" in e and e["bars_ago"] >= 0


def test_leaving_oversold_is_a_buy_signal():
    close = np.r_[np.full(30, 100.0), np.linspace(100, 80, 15), np.linspace(80, 88, 8)]
    out = osc("rsi", frame(close), trend_length=0)
    kinds = [(e["type"], e["direction"]) for e in out["signals"]]
    assert ("entered_oversold", 1) in kinds and ("left_oversold", 1) in kinds
    assert out["signals"][-1]["with_trend"] is None


def test_bearish_divergence_higher_price_peak_lower_rsi():
    # A sharp rise, a dip, then a slow creep to a higher high: RSI peaks lower.
    close = np.r_[np.full(30, 100.0), np.linspace(100, 130, 12), np.linspace(130, 120, 10),
                  np.linspace(120, 133, 40), np.linspace(133, 118, 20)]  # fmt: skip
    out = osc("rsi", frame(close), swing_bars=5)
    div = [e for e in out["signals"] if e["type"] == "bearish_divergence"]
    assert div, out["signals"]
    d = div[-1]
    assert d["oscillator_pivots"][1] < d["oscillator_pivots"][0] and d["in_zone"] is True


def test_top_failure_swing():
    # RSI above 70, a dip, a lower RSI peak, then a break of the dip.
    close = np.r_[np.full(30, 100.0), np.linspace(100, 125, 10), np.linspace(125, 119, 4),
                  np.linspace(119, 126, 10), np.linspace(126, 110, 12)]  # fmt: skip
    out = osc("rsi", frame(close))
    fs = [e for e in out["signals"] if e["type"] == "failure_swing"]
    assert fs and fs[-1]["direction"] == -1


def test_oscillator_swings():
    x = np.array([0, 5, 10, 6, 2, 7, 12, 3.0])
    assert _osc_swings(x, 4) == [(2, 10.0, 1), (4, 2.0, -1), (6, 12.0, 1)]


def test_stochastic_signal_cross_in_zone():
    close = np.r_[np.full(30, 100.0), np.linspace(100, 80, 15), np.linspace(80, 86, 5)]
    out = osc("stochastic", frame(close))
    up = [e for e in out["signals"] if e["type"] == "signal_cross" and e["direction"] == 1]
    assert up and up[-1]["in_zone"] is True


def test_macd_histogram_turns_before_the_crossover():
    close = np.r_[np.full(60, 100.0), np.linspace(100, 130, 30), np.linspace(130, 135, 10),
                  np.linspace(135, 120, 20)]  # fmt: skip
    out = osc("macd", frame(close))
    turn = [e for e in out["signals"] if e["type"] == "histogram_turn" and e["direction"] == -1]
    cross = [e for e in out["signals"] if e["type"] == "signal_cross" and e["direction"] == -1]
    assert turn and cross and turn[-1]["bars_ago"] > cross[-1]["bars_ago"]


def test_unbounded_zones_come_from_history():
    data = zigzag([100, 140, 115, 160, 130], legs=60, noise=0.01)
    out = osc("momentum", data)
    m, _ = line("momentum", data)
    recent = m[-250:]
    assert out["upper"] == pytest.approx(np.nanpercentile(recent, 90), rel=0.02)


def test_custom_zones_need_both_lines():
    data = frame(np.linspace(100, 120, 60))
    assert run_calculator("oscillator", {"type": "rsi", "upper": 80}, data)["error"]
    out = osc("rsi", data, upper=80, lower=20)
    assert out["upper"] == 80 and out["lower"] == 20


def test_weekly_agreement_is_the_same_when_later_bars_are_cut_off():
    data = zigzag([100, 160, 120, 170], legs=120, noise=0.01)
    full = osc("macd", data, weekly_filter=True, lookback=300)
    by_key = {(e["ts"], e["type"]): e["agrees_with_weekly"] for e in full["signals"]}
    checked = 0
    for e in full["signals"][:-1:5]:
        cut = data[data.index <= pd.Timestamp(e["ts"])]
        part = osc("macd", cut, weekly_filter=True, lookback=300)
        same = [x for x in part["signals"] if (x["ts"], x["type"]) == (e["ts"], e["type"])]
        if same:
            checked += 1
            assert same[0]["agrees_with_weekly"] == by_key[(e["ts"], e["type"])]
    assert checked >= 3
