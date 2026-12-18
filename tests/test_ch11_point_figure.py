"""Murphy chapter 11: point and figure."""

import numpy as np
import pytest

from app.calculators.builtin.ch11_point_figure import Grid, build_columns
from app.engine.executor import run_calculator
from tests.test_ch04_trend import output, zigzag
from tests.test_ch09_moving_averages import frame

FIXED = {"scale": "fixed", "box": 1.0, "method": "close", "max_signals": 100, "max_columns": 100}


def pnf(close, **params):
    return output("point_and_figure", {**FIXED, **params}, frame(close))


def test_columns_and_three_box_reversal():
    close = [100, 101, 102, 103, 104, 105, 102, 101, 100, 103, 106]
    cols = build_columns(frame(close), Grid("fixed", 1.0), 3, "close")
    shape = [(c.kind, c.bottom, c.top) for c in cols]
    assert shape == [(1, 100, 105), (-1, 100, 104), (1, 101, 106)]


def test_two_box_pullback_does_not_start_a_column():
    close = [100, 103, 105, 103, 104, 106]
    cols = build_columns(frame(close), Grid("fixed", 1.0), 3, "close")
    assert len(cols) == 1 and cols[0].top == 106


def test_high_first_in_an_x_column():
    data = frame([100.0, 104.0, 104.0])
    data.iloc[2, data.columns.get_loc("high")] = 105.5  # new X box ...
    data.iloc[2, data.columns.get_loc("low")] = 99.0  # ... so the low is not looked at
    cols = build_columns(data, Grid("fixed", 1.0), 3, "high_low")
    assert len(cols) == 1 and cols[0].top == 105


def test_double_top_buy_signal():
    out = pnf([100, 101, 102, 103, 104, 105, 102, 101, 100, 103, 106])
    s = out["last_signal"]
    assert s["type"] == "buy" and s["formation"] == "double_top"
    assert s["breakout_price"] == 106
    assert out["position"] == 1 and out["current_column"] == "X"


def test_triple_top():
    out = pnf([100, 105, 102, 105, 102, 106])
    s = out["last_signal"]
    assert s["formation"] == "triple_top" and s["rising_bottoms"] is False


def test_ascending_triple_top_needs_rising_bottoms():
    out = pnf([100, 104, 101, 105, 102, 106, 103, 107])
    s = out["last_signal"]
    assert s["formation"] == "ascending_triple_top" and s["rising_bottoms"] is True


def test_sell_signal_and_trailing_stop():
    close = [110, 105, 108, 104, 107, 103]
    out = pnf(close)
    assert out["last_signal"]["type"] == "sell"
    # stop one box above the latest X column (105..107)
    assert out["trailing_stop"] == pytest.approx(108.0)


def test_horizontal_count_across_a_base():
    base = [100, 103, 100, 103, 100, 103, 100, 103, 100, 104, 110]
    out = pnf([110, 100] + base)
    s = [x for x in out["signals"] if x["type"] == "buy"][-1]
    # columns across the base x 1 x 3 added to the base low (100)
    assert s["horizontal_target"] == pytest.approx(100 + s["base_columns"] * 3)
    assert s["base_columns"] >= 8


def test_vertical_count_from_first_column_off_the_low():
    close = [110, 100, 106, 102, 108]
    out = pnf(close)
    s = out["last_signal"]
    assert s["type"] == "buy"
    # first X column 101..106 is 6 boxes: 6 x 3 added to its bottom
    assert s["vertical_target"] == pytest.approx(101 + 18)


def test_percent_boxes_are_log_spaced():
    g = Grid("percent", 1.0)
    assert g.price(g.up(100.0)) <= 100.0 < g.price(g.up(100.0) + 1)
    assert g.price(10) / g.price(9) == pytest.approx(1.01)


def test_auto_box_and_pole():
    out = output("point_and_figure", {}, frame(np.linspace(100, 160, 60)))
    assert out["box"] > 0 and out["pole"] is True and out["current_column"] == "X"


def test_bearish_resistance_line_and_break():
    down = [130, 120, 124, 116, 120, 112, 116, 108]
    up = [112, 118, 114, 124, 119, 130]
    out = pnf(down + up)
    breaks = [s for s in out["signals"] if s["breaks_trend_line"]]
    assert out["trend_line"] == 1 and breaks


def test_runs_on_zigzag_with_defaults():
    out = output("point_and_figure", {}, zigzag([100, 140, 115, 160, 120], legs=60, noise=0.01))
    assert out["columns_count"] > 5 and out["column_average_10"] is not None


def test_bad_percent_box():
    assert run_calculator("point_and_figure", {"box": 60}, frame(np.full(30, 100.0)))["error"]
