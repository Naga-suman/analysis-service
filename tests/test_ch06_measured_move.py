"""Murphy chapter 6, batch 3: measured_move and the continuation head and shoulders."""

import pytest

from tests.test_ch04_trend import output, zigzag

PARAMS = {"swing_bars": 5}
UP_MOVE = [50, 60, 55, 70, 65, 80, 72, 100, 90, 120, 85]  # A 72, B 100, C 90: 36% back
DOWN_MOVE = [150, 140, 145, 130, 135, 120, 128, 100, 110, 75, 115]  # A 128, B 100, C 110


def moves(points, data=None, **params):
    return output("measured_move", PARAMS | params, data if data is not None else zigzag(points))


def setup_with(out, b_price):
    (found,) = [x for x in out["setups"] if x["b"]["price"] == pytest.approx(b_price, rel=0.02)]
    return found


def test_up_move_projects_the_first_leg_from_the_correction_low():
    x = setup_with(moves(UP_MOVE), 100)
    assert x["direction"] == 1 and x["in_zone"] is True
    assert 1 / 3 <= x["retrace"] <= 0.5
    a, b, c = x["a"]["price"], x["b"]["price"], x["c"]["price"]
    assert x["target"] == pytest.approx(c + (b - a))  # p. 153: D = C + (B - A)
    assert x["target_pct_based"] == pytest.approx(c * b / a)
    assert x["status"] == "target_reached" and x["resumed_ts"] < x["target_reached_ts"]
    assert x["time_target_bars"] == 10


def test_down_move_is_the_mirror():
    x = setup_with(moves(DOWN_MOVE), 100)
    assert x["direction"] == -1 and x["status"] == "target_reached"
    assert x["target"] < x["c"]["price"] < x["a"]["price"]


def test_a_leg_that_turns_short_of_the_target_stalls():
    x = setup_with(moves([50, 60, 55, 70, 65, 80, 72, 100, 90, 108, 95, 100]), 100)
    assert x["status"] == "stalled" and 0 < x["progress"] < 1


def test_falling_below_the_correction_low_invalidates():
    x = setup_with(moves([50, 60, 55, 70, 65, 80, 72, 100, 90, 95, 80]), 100)
    assert x["status"] == "invalidated"


def test_corrections_outside_a_third_to_a_half_are_not_setups():
    deep = [50, 60, 55, 70, 65, 80, 72, 100, 80, 120, 85]  # 71% back
    shallow = [50, 60, 55, 70, 65, 80, 72, 100, 96, 120, 85]  # 14% back
    for points in (deep, shallow):
        assert all(x["b"]["price"] != pytest.approx(100, rel=0.02) for x in moves(points)["setups"])


def test_waiting_then_resumed_on_the_way():
    data = zigzag(UP_MOVE)
    x = setup_with(moves(None, data), 100)
    stamps = [t.isoformat() for t in data.index]
    formed = stamps.index(x["formed_ts"])
    early = setup_with(moves(None, data.iloc[: formed + 1]), 100)
    assert early["status"] == "waiting"
    assert {"type": "formed", "direction": 1} in moves(None, data.iloc[: formed + 1])[
        "events_on_last_bar"
    ]
    resumed = stamps.index(x["resumed_ts"])
    assert setup_with(moves(None, data.iloc[: resumed + 1]), 100)["status"] == "resumed"


def test_head_and_shoulders_context():
    from tests.test_ch05_reversal_patterns import HS_TOP
    from tests.test_ch05_reversal_patterns import PARAMS as HS_PARAMS

    top = output("reversal_patterns", HS_PARAMS, zigzag(HS_TOP))["patterns"][0]
    assert top["type"] == "head_and_shoulders_top" and top["context"] == "reversal"
    # Fig. 6.11a: an inverse head and shoulders inside an uptrend is a continuation.
    climb = [50, 60, 55, 70, 65, 90, 80, 88, 70, 87, 79, 100, 95, 115]
    found = output("reversal_patterns", HS_PARAMS, zigzag(climb))["patterns"]
    inverse = [x for x in found if x["type"] == "inverse_head_and_shoulders"]
    assert inverse and inverse[0]["context"] == "continuation"
