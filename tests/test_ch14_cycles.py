"""Murphy chapter 14: cycles and seasonality."""

import numpy as np
import pandas as pd
import pytest

from app.calculators.builtin.ch14_cycles import burg, mesa_spectrum, periodogram
from app.engine.executor import run_calculator
from tests.test_ch04_trend import output
from tests.test_ch09_moving_averages import frame


def cycle_prices(period=40, n=1000, amp=0.06, trend=0.0003, noise=0.006, seed=0):
    t = np.arange(n)
    r = np.random.default_rng(seed)
    return 100 * np.exp(
        trend * t + amp * np.sin(2 * np.pi * t / period) + np.cumsum(r.normal(0, noise, n))
    )


def test_periodogram_and_mesa_find_a_sine():
    t = np.arange(400)
    x = np.sin(2 * np.pi * t / 25) + np.random.default_rng(1).normal(0, 0.5, 400)
    periods = np.arange(10.0, 80.0)
    assert periods[np.argmax(periodogram(x, periods))] == 25
    assert abs(periods[np.argmax(mesa_spectrum(x, periods, 20))] - 25) <= 1
    assert burg(x, 5)[0] == 1.0


def test_dominant_cycle_length_and_phase():
    out = output("dominant_cycle", {}, frame(cycle_prices()))
    assert out["period"] == pytest.approx(40, abs=2) and out["significant"] is True
    # t = 999: sin(2 pi t / 40) peaks at t = 1010 and bottoms at t = 1030
    assert out["phase"]["bars_to_crest"] == pytest.approx(11, abs=2)
    assert out["phase"]["bars_to_trough"] == pytest.approx(31, abs=2)
    assert out["trough_spacing"]["median_bars"] == pytest.approx(40, abs=5)
    assert out["oscillator_length"] == 20


def test_random_walk_is_rarely_significant():
    hits = 0
    for seed in range(20):
        r = np.random.default_rng(seed)
        out = output("dominant_cycle", {}, frame(100 * np.exp(np.cumsum(r.normal(0, 0.015, 800)))))
        hits += out["significant"]
    assert hits <= 4


def test_translation_right_in_an_uptrend():
    # A cycle with a slow rise underneath: crests shift right of the midpoint.
    out = output("dominant_cycle", {}, frame(cycle_prices(trend=0.004, amp=0.05, noise=0.002)))
    assert out["translation"]["mean"] > 0.5


def test_bad_band():
    assert run_calculator(
        "dominant_cycle", {"min_period": 50, "max_period": 40}, frame(np.full(500, 100.0))
    )["error"]


def seasonal_frame(years=12):
    idx = pd.bdate_range("2012-01-02", f"{2012 + years - 1}-12-31", tz="Asia/Kolkata")
    r = np.random.default_rng(3)
    drift = np.where(idx.month == 11, 0.004, np.where(idx.month == 9, -0.004, 0.0))
    close = 100 * np.exp(np.cumsum(drift + r.normal(0, 0.005, len(idx))))
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {"open": op, "high": np.maximum(op, close), "low": np.minimum(op, close), "close": close,
         "volume": 1000.0, "oi": np.nan}, index=idx,
    )  # fmt: skip


def test_month_statistics_find_planted_effects():
    out = output("seasonality", {}, seasonal_frame())
    nov, sep = out["months"]["11"], out["months"]["9"]
    assert nov["mean_pct"] > 5 and nov["positive_share"] > 0.9 and nov["t_stat"] > 3
    assert sep["mean_pct"] < -5
    assert out["years_of_data"] > 11


def test_january_barometer_and_election_cycle():
    out = output("seasonality", {}, seasonal_frame())
    jb = out["january_barometer"]
    assert jb["years"] >= 10 and 0 <= jb["january_agrees_share"] <= 1
    cyc = out["election_cycle"]
    assert "election_year" in cyc and cyc["election_year"]["years"] >= 2
