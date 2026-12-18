"""Murphy chapter 4, batch 2: trendlines (fan, channel) and retracements."""

import pytest

from app.engine.executor import run_calculator
from tests.test_ch04_trend import output, zigzag

STEP = 1.12  # each low 12% above the last: a straight line in log prices
LOWS = [100 * STEP**k for k in range(6)]
STRAIGHT = [120, 110] + [v for low in LOWS for v in (low, low * 1.25)]
FAN_TOP = [140, 120, 130, 100, 130, 115, 140, 125, 138, 120, 132, 110, 125, 90]
SMALL = {"swing_bars": 5}


def lines(points, params=SMALL, **kw):
    return output("trendlines", params, zigzag(points, **kw))


def test_rising_lows_on_one_line_make_a_valid_up_trendline():
    out = lines(STRAIGHT)
    up = out["up"]
    assert up["status"] == "valid" and up["line_number"] == 1 and up["touches"] >= 3
    assert up["origin"]["type"] == "trough" and up["anchor"]["type"] == "trough"
    assert up["distance_pct"] > 0 and up["slope_pct_per_bar"] > 0
    assert 0 <= up["channel"]["position"] <= 1.2 and up["channel"]["width_pct"] > 0
    assert up["events"] == [] and out["down"]["status"] == "none"


def test_falling_peaks_make_a_down_trendline():
    down = lines([10_000 / v for v in STRAIGHT])["down"]
    assert down["status"] == "valid" and down["touches"] >= 3
    assert down["origin"]["type"] == "peak" and down["slope_pct_per_bar"] < 0
    assert down["distance_pct"] < 0  # price is under a down trendline


def test_a_close_through_the_line_breaks_it_with_a_target():
    data = zigzag(STRAIGHT[:-1] + [LOWS[-1] * 0.85])
    out = output("trendlines", SMALL, data)
    breaks = [e for e in out["up"]["events"] if e["type"] == "break"]
    assert len(breaks) == 1 and breaks[0]["line_number"] == 1
    hit = breaks[0]
    assert hit["close"] < hit["line_value"]
    # The target is as far below the line as prices had been above it (p. 73).
    assert hit["target"] < hit["channel_target"] < hit["line_value"]
    assert out["up"]["status"] == "broken"

    # Cut the history at the break: the event is on the last bar, and nothing before changed.
    k = list(data.index.map(lambda t: t.isoformat())).index(hit["ts"])
    cut = output("trendlines", SMALL, data.iloc[: k + 1])
    assert cut["events_on_last_bar"] == [hit]
    before = output("trendlines", SMALL, data.iloc[:k])
    assert before["up"]["events"] == [] and before["up"]["status"] == "valid"


def test_break_filters():
    falling = STRAIGHT[:-1] + [LOWS[-1] * 0.85]
    first = lines(falling)["up"]["events"][0]
    price = lines(falling, SMALL | {"break_rule": "price", "break_pct": 5})["up"]["events"][0]
    assert price["close"] <= price["line_value"] * 0.95
    time = lines(falling, SMALL | {"break_rule": "time", "break_closes": 4})["up"]["events"][0]
    both = lines(falling, SMALL | {"break_rule": "both", "break_pct": 5})["up"]["events"][0]
    assert time["ts"] >= first["ts"] and both["ts"] >= max(price["ts"], first["ts"])


def test_fan_principle_third_break_is_the_reversal():
    up = lines(FAN_TOP)["up"]
    kinds = [(e["type"], e["line_number"]) for e in up["events"]]
    assert kinds == [("break", 1), ("break", 2), ("break", 3), ("fan_reversal", 3)]
    # Each new line of the fan is flatter, so it is broken at a lower price.
    first, _, third = (e["line_value"] for e in up["events"][:3])
    assert up["status"] == "none"  # the fan is spent; a new up line needs new lows
    assert third < first


def test_failing_to_reach_the_channel_line_is_a_warning():
    last = LOWS[-1]
    weak = STRAIGHT[:-1] + [last * 1.15, last * STEP, last * 1.21]  # a rally stops short
    channel = lines(weak)["up"]["channel"]
    assert channel["failed_to_reach"] is True
    assert lines(STRAIGHT)["up"]["channel"]["failed_to_reach"] is False


def test_bad_params_are_rejected():
    res = run_calculator("trendlines", {"break_rule": "maybe"}, zigzag(STRAIGHT))
    assert "error" in res


# -- retracements --------------------------------------------------------------


def retrace(points, **params):
    return output("retracements", {"swing_bars": 5} | params, zigzag(points, legs=10))


def test_retracement_of_the_last_swing():
    out = retrace([130, 120, 100, 90, 150, 125])
    move = out["move"]
    assert move["direction"] == 1 and move["start"]["type"] == "trough"
    low, high = move["start"]["price"], move["end"]["price"]
    assert out["levels"]["50%"] == pytest.approx((low + high) / 2)
    assert out["levels"]["33%"] == pytest.approx(high - (high - low) / 3)
    assert out["retraced"] == pytest.approx(0.41, abs=0.03) and out["zone"] == "middle"
    assert out["deepest_retraced"] >= out["retraced"]


@pytest.mark.parametrize(
    ("last", "zone"),
    [
        (136, "shallow"),
        (128, "minimum_zone"),
        (111, "maximum_zone"),
        (100, "deep"),
        (85, "reversed"),
    ],
)
def test_retracement_zones(last, zone):
    assert retrace([130, 120, 100, 90, 150, last])["zone"] == zone


def test_retracement_of_a_fall_and_speed_lines():
    out = retrace([70, 80, 100, 110, 50, 70])
    assert out["move"]["direction"] == -1
    assert out["levels"]["50%"] > out["move"]["end"]["price"]
    speed = out["speed_lines"]
    # Falling speed lines start at the top and drop through 1/3 and 2/3 of the fall.
    assert speed["two_thirds"]["value"] < speed["one_third"]["value"]
    assert speed["two_thirds"]["broken"] is True  # the bounce to 70 is above the steeper line


def test_retracement_needs_two_swings():
    rising = output("retracements", {"swing_bars": 5}, zigzag([100, 110, 120, 130], noise=0))
    assert rising["move"] is None
