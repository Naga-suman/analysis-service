"""Murphy chapter 4, batch 1: swings, trend_structure, support_resistance."""

import json

import numpy as np
import pandas as pd
import pytest

from app.calculators.builtin.ch04_trend import round_numbers
from app.calculators.swings import DOWN, UP, find_swings
from app.engine.executor import run_calculator
from app.timeframes import IST

SMALL = {"near_bars": 3, "intermediate_bars": 8, "major_bars": 40}


def zigzag(points, legs=10, seed=0, noise=0.002, volume=1000.0):
    """Daily bars moving geometrically between ``points``, ``legs`` bars per move."""
    close = [points[0]]
    for a, b in zip(points, points[1:], strict=False):
        close += list(np.geomspace(a, b, legs + 1)[1:])
    close = np.array(close) * np.exp(np.random.default_rng(seed).normal(0, noise, len(close)))
    idx = pd.date_range("2022-01-03", periods=len(close), freq="B", tz=IST)
    return pd.DataFrame(
        {"open": close, "high": close * 1.004, "low": close * 0.996, "close": close,
         "volume": volume, "oi": np.nan},
        index=idx,
    )  # fmt: skip


UPTREND = [100, 90, 120, 105, 140, 122, 165, 145, 190, 170]
SIDEWAYS = [110, 100, 120, 100, 120, 101, 119, 100, 120, 100, 120, 110]


def output(calc_id, params, frame):
    res = run_calculator(calc_id, params, frame)
    assert "error" not in res, res
    json.dumps(res["output"], allow_nan=False)
    return res["output"]


def swings_of(frame, bars=5):
    return find_swings(*(frame[c].to_numpy() for c in ("high", "low", "close")), bars)


# -- swings --------------------------------------------------------------------


def test_swings_alternate_at_the_turning_points():
    data = zigzag(UPTREND)
    sw = swings_of(data)
    sides = [p.side for p in sw.pivots]
    assert all(a != b for a, b in zip(sides, sides[1:], strict=False))
    # Turns are every 10 bars from bar 0; the first ones fall inside the settling period.
    assert [p.i for p in sw.pivots] == [30, 40, 50, 60, 70, 80]
    for p in sw.pivots:
        assert p.confirmed > p.i
        col = "high" if p.side == UP else "low"
        assert p.price == data[col].iloc[p.i]


def test_swings_never_use_later_bars():
    data = zigzag(UPTREND + [150, 175, 140], seed=4, noise=0.006)
    full = swings_of(data).pivots
    for k in range(25, len(data), 3):
        known = [p for p in full if p.confirmed < k]
        assert swings_of(data.iloc[:k]).pivots == known


def test_swings_do_not_depend_on_the_price_level():
    data = zigzag(UPTREND, noise=0.006, seed=2)
    scaled = data.copy()
    scaled[["open", "high", "low", "close"]] *= 37
    assert [p.i for p in swings_of(data).pivots] == [p.i for p in swings_of(scaled).pivots]


# -- trend_structure -----------------------------------------------------------


def test_rising_peaks_and_troughs_are_an_uptrend():
    out = output("trend_structure", SMALL, zigzag(UPTREND))
    for name in ("intermediate", "near"):
        d = out[name]
        assert d["direction"] == UP and d["status"] == "intact"
        assert d["higher_highs"] is True and d["higher_lows"] is True
        assert d["last_peak"]["type"] == "peak" and d["last_trough"]["type"] == "trough"
    # The last leg runs down from 190 to 170: a dip in an intermediate uptrend.
    assert out["pullback"] == "dip_in_uptrend"


def test_falling_peaks_and_troughs_are_a_downtrend():
    down = [10_000 / x for x in UPTREND]
    out = output("trend_structure", SMALL, zigzag(down))
    assert out["intermediate"]["direction"] == DOWN
    assert out["intermediate"]["higher_highs"] is False
    assert out["pullback"] == "bounce_in_downtrend"


def test_level_peaks_and_troughs_are_sideways():
    out = output("trend_structure", SMALL, zigzag(SIDEWAYS))
    d = out["intermediate"]
    assert d["direction"] == 0 and d["status"] == "range"
    assert d["higher_highs"] is None and d["higher_lows"] is None  # level, within tolerance
    assert out["aligned"] is False and out["pullback"] is None


def test_falling_below_the_last_trough_breaks_the_uptrend():
    out = output("trend_structure", SMALL, zigzag(UPTREND[:-1] + [140]))
    d = out["intermediate"]
    assert d["direction"] == UP and d["status"] == "broken"  # 140 is below the trough at 145


def test_range_breakout_and_too_little_history():
    out = output("trend_structure", SMALL, zigzag(SIDEWAYS[:-1] + [130]))
    assert out["intermediate"]["status"] == "breakout_up"
    short = output("trend_structure", SMALL, zigzag([100, 110, 105], legs=15))
    assert short["major"]["status"] == "forming" and short["major"]["direction"] == 0


def test_degrees_must_be_in_order():
    res = run_calculator(
        "trend_structure", {"near_bars": 20, "intermediate_bars": 10}, zigzag(UPTREND)
    )
    assert "near_bars < intermediate_bars" in res["error"]


# -- support_resistance --------------------------------------------------------


def test_broken_resistance_becomes_support():
    out = output("support_resistance", {"swing_bars": 5}, zigzag(SIDEWAYS[:-1] + [140, 135, 138]))
    old_top = next(z for z in out["support"] if z["low"] < 121 < z["high"] + 1)
    assert old_top["origin"] == "resistance" and old_top["role"] == "support"
    assert old_top["flipped"] is True and old_top["touches"] >= 2
    floor = next(z for z in out["support"] if z["low"] < 100.5)
    assert floor["origin"] == "support" and floor["flipped"] is False
    assert floor["touches"] >= 3 and floor["score"] > old_top["score"] * 0.5
    assert all(z["distance_pct"] < 0 for z in out["support"])
    assert [z["high"] for z in out["support"]] == sorted(
        (z["high"] for z in out["support"]), reverse=True
    )


def test_a_small_one_close_break_is_only_testing():
    data = zigzag(SIDEWAYS[:-1] + [119])
    data.iloc[-1, :4] = [
        121.0,
        121.4,
        120.6,
        121.0,
    ]  # first close above the zone (top 120.5), by 0.4%
    out = output("support_resistance", {"swing_bars": 5}, data)
    zone = out["support"][0]
    assert zone["origin"] == "resistance" and zone["role"] == "testing" and zone["flipped"] is False
    confirmed = output("support_resistance", {"swing_bars": 5, "penetration_pct": 0.3}, data)
    assert confirmed["support"][0]["role"] == "support"


def test_long_stop_goes_below_a_round_number_at_support():
    data = zigzag([1100, 1006, 1080, 1007, 1070, 1008, 1060])
    out = output("support_resistance", {"swing_bars": 5}, data)
    support = out["support"][0]
    assert 1000 < support["low"] < 1010
    assert out["long_stop"] == pytest.approx(1000 - 0.25 * out["atr"])
    assert out["short_stop"] > out["resistance"][0]["high"]


def test_round_number_steps_scale_with_price():
    assert round_numbers(2040) == {
        "minor_step": 100, "major_step": 500, "below": 2000, "above": 2100,
        "major_below": 2000, "major_above": 2500,
    }  # fmt: skip
    nifty = round_numbers(24_350)
    assert nifty["minor_step"] == 1000 and (nifty["below"], nifty["above"]) == (24_000, 25_000)


def test_no_volume_means_no_volume_ratio():
    out = output("support_resistance", {"swing_bars": 5}, zigzag(SIDEWAYS, volume=0.0))
    assert out["support"] and all(z["volume_ratio"] is None for z in out["support"])
