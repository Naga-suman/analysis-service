"""Murphy chapter 6, batch 1: continuation_patterns."""

import pytest

from tests.test_ch04_trend import output, zigzag

PARAMS = {"swing_bars": 3}
RISE = [50, 60, 55, 70, 65, 80]
SHAPES = {
    "symmetrical_triangle": RISE + [95, 85, 92, 88, 90.5, 89, 99, 96, 115],
    "ascending_triangle": RISE + [90, 80, 90, 84, 90, 87, 97, 93, 110],
    "descending_triangle": [
        150,
        130,
        140,
        120,
        130,
        110,
        100,
        112,
        100,
        108,
        100,
        104,
        97,
        99.6,
        85,
    ],
    "rectangle": RISE + [90, 80, 90, 80, 90, 80, 96, 92, 105],
    "rising_wedge": [150, 130, 140, 120, 100, 108, 104, 112, 108, 115, 111.5, 114, 104, 107, 90],
    "falling_wedge": RISE + [90, 84, 88, 80, 84, 77, 80, 75, 85, 82, 95],
    "broadening": RISE + [90, 85, 93, 82, 96, 79, 99, 76, 84, 70],
}
EXPECT = {  # bias, breakout
    "symmetrical_triangle": (1, 1),
    "ascending_triangle": (1, 1),
    "descending_triangle": (-1, -1),
    "rectangle": (1, 1),
    "rising_wedge": (-1, -1),
    "falling_wedge": (1, 1),
    "broadening": (-1, -1),
}


def patterns(points, data=None, **params):
    frame = data if data is not None else zigzag(points, legs=6)
    return output("continuation_patterns", PARAMS | params, frame)


@pytest.mark.parametrize("kind", list(SHAPES))
def test_each_pattern_is_recognised_with_its_bias_and_breakout(kind):
    (found,) = patterns(SHAPES[kind])["patterns"]
    assert found["type"] == kind
    bias, breakout = EXPECT[kind]
    assert found["bias"] == bias and found["breakout"] == breakout
    assert found["status"] == ("breakout_up" if breakout == 1 else "breakout_down")
    assert found["with_bias"] is True
    assert len(found["points"]) >= 4
    # The minimum target: the base height projected from the breakout (pp. 135, 138, 151).
    assert (found["target"] - found["lower" if breakout == -1 else "upper"]) * breakout > 0


def test_symmetrical_triangle_follows_the_prior_trend():
    mirrored = [
        200 * 50 / v for v in SHAPES["symmetrical_triangle"]
    ]  # the same coil in a downtrend
    (found,) = patterns(mirrored)["patterns"]
    assert found["type"] == "symmetrical_triangle"
    assert found["prior_direction"] == -1 and found["bias"] == -1 and found["breakout"] == -1
    assert found["points"][0]["type"] == "trough"  # it starts at the low of the fall
    # Here the last point was confirmed only after prices had already broken out: the
    # breakout keeps its own bar, and the signal comes when the pattern became known.
    assert found["signal_ts"] > found["breakout_ts"]
    data = zigzag(mirrored, legs=6)
    at = [t.isoformat() for t in data.index].index(found["signal_ts"])
    on = patterns(None, data.iloc[: at + 1])["events_on_last_bar"]
    assert {"type": "breakout", "pattern": "symmetrical_triangle", "direction": -1} in on


def test_flat_lines_are_horizontal():
    (asc,) = patterns(SHAPES["ascending_triangle"])["patterns"]
    assert asc["upper_slope_pct_per_bar"] == 0 and asc["lower_slope_pct_per_bar"] > 0
    (rect,) = patterns(SHAPES["rectangle"])["patterns"]
    assert rect["upper_slope_pct_per_bar"] == 0 == rect["lower_slope_pct_per_bar"]
    assert rect["height"] == pytest.approx(rect["upper"] - rect["lower"])
    assert rect["target"] == pytest.approx(rect["upper"] + rect["height"])


def test_triangle_timing_is_measured_from_the_apex():
    (tri,) = patterns(SHAPES["symmetrical_triangle"])["patterns"]
    assert 0 < tri["apex_position"] < 1.2
    assert tri["late"] == (tri["apex_position"] > 0.75)
    assert tri["parallel_target"] is not None  # p. 135: the second measure
    (rect,) = patterns(SHAPES["rectangle"])["patterns"]
    assert rect["apex_position"] is None and rect["late"] is None


def test_pattern_is_forming_until_the_breakout():
    data = zigzag(SHAPES["ascending_triangle"], legs=6)
    (full,) = patterns(None, data)["patterns"]
    stamps = [t.isoformat() for t in data.index]
    at = stamps.index(full["breakout_ts"])
    before = patterns(None, data.iloc[:at])
    assert before["active"]["type"] == "ascending_triangle"
    assert before["active"]["status"] == "forming" and before["active"]["target"] is None
    on = patterns(None, data.iloc[: at + 1])
    expected = {"type": "breakout", "pattern": "ascending_triangle", "direction": 1}
    assert expected in on["events_on_last_bar"]
    assert on["active"] is None


def test_closing_back_inside_fails_the_breakout():
    shape = RISE + [90, 80, 90, 84, 90, 87, 94, 82, 75]  # pokes above, then falls back through
    failed = [x for x in patterns(shape)["patterns"] if x["type"] == "ascending_triangle"]
    assert failed and failed[0]["status"] == "failed"
    assert failed[0]["failed_ts"] > failed[0]["breakout_ts"]


def test_volume_on_the_breakout():
    data = zigzag(SHAPES["rectangle"], legs=6)
    (quiet,) = patterns(None, data)["patterns"]
    assert quiet["volume_confirms"] is False  # flat volume: no burst on an upside breakout
    k = [t.isoformat() for t in data.index].index(quiet["breakout_ts"])
    data.iloc[k, data.columns.get_loc("volume")] = 3000.0
    (loud,) = patterns(None, data)["patterns"]
    assert loud["volume_confirms"] is True and loud["breakout_relative_volume"] == pytest.approx(
        3.0
    )


def test_volume_leans_toward_the_rallies():
    data = zigzag(SHAPES["rectangle"], legs=6)
    rising = data["close"].diff() > 0
    data.loc[rising, "volume"] = 2000.0
    (rect,) = patterns(None, data)["patterns"]
    assert rect["volume_leans"] == "up"


def test_broadening_needs_five_points():
    (found,) = patterns(SHAPES["broadening"])["patterns"]
    assert len(found["points"]) >= 5


def test_points_once_seen_do_not_change():
    data = zigzag(SHAPES["descending_triangle"], legs=6)
    seen = {}
    for end in range(40, len(data) + 1):
        for x in patterns(None, data.iloc[:end])["patterns"]:
            key = (x["type"], x["points"][0]["ts"])
            first = seen.setdefault(key, x["points"])
            assert x["points"][: len(first)] == first
    assert seen
