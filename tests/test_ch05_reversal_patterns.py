"""Murphy chapter 5, batch 1: reversal_patterns."""

import numpy as np
import pytest

from tests.test_ch04_trend import output, zigzag

PARAMS = {"swing_bars": 5, "min_separation": 10}
RISE = [50, 60, 55, 70, 65]  # the prior uptrend a top needs
HS_TOP = RISE + [80, 72, 100, 85, 110, 86, 100, 74, 84, 60]
TRIPLE_TOP = RISE + [80, 72, 100, 85, 100.5, 86, 99.5, 84, 70, 60]
DOUBLE_TOP = RISE + [90, 75, 90.5, 70, 74.5, 60]
INVERSE_HS = [150, 130, 140, 110, 125, 95, 124, 110, 126, 150, 140, 160]


def patterns(points, data=None, **params):
    return output(
        "reversal_patterns", PARAMS | params, data if data is not None else zigzag(points)
    )


def only(out, kind):
    (found,) = [x for x in out["patterns"] if x["type"] == kind]
    return found


def test_head_and_shoulders_top_completes_and_reaches_its_target():
    out = patterns(HS_TOP)
    assert [x["type"] for x in out["patterns"]] == ["head_and_shoulders_top"]
    hs = out["patterns"][0]
    assert hs["direction"] == -1 and hs["status"] == "completed"
    roles = [pt["role"] for pt in hs["points"]]
    assert roles == ["left_shoulder", "head", "right_shoulder", "reaction", "reaction"]
    head = hs["points"][1]["price"]
    assert head > hs["points"][0]["price"] and head > hs["points"][2]["price"]
    assert hs["has_prior_trend"] is True and hs["width_bars"] == 40
    # Minimum target: the head's height over the neckline, projected down from the break.
    assert hs["target"] < hs["neckline"] and hs["target_reached_ts"] is not None
    # An earlier reaction low just short of the target becomes the adjusted target (p. 110).
    assert hs["target"] < hs["adjusted_target"] <= hs["target"] * 1.1
    assert hs["adjusted_target"] in hs["obstacles"]
    assert hs["stop"] > hs["points"][2]["price"]  # above the right shoulder
    assert hs["max_objective"] < 51  # a 100% retracement of the rise from 50


def test_while_the_neckline_holds_the_pattern_is_only_forming():
    data = zigzag(HS_TOP)
    full = only(patterns(HS_TOP), "head_and_shoulders_top")
    done = list(data.index.map(lambda t: t.isoformat())).index(full["completed_ts"])
    before = patterns(None, data.iloc[:done])
    forming = only(before, "head_and_shoulders_top")
    assert forming["status"] == "forming" and forming["completed_ts"] is None
    assert forming in before["active"]
    # The two reaction lows with the head between them also look like a forming double
    # bottom until prices fall through: it is shown, but without a prior downtrend.
    others = [x for x in before["patterns"] if x != forming]
    assert all(not x["has_prior_trend"] for x in others if x["type"] == "double_bottom")
    at = patterns(None, data.iloc[: done + 1])
    assert {"type": "completed", "pattern": "head_and_shoulders_top", "direction": -1} in at[
        "events_on_last_bar"
    ]


def test_triple_top_has_three_peaks_at_one_level():
    out = patterns(TRIPLE_TOP)
    assert [x["type"] for x in out["patterns"]] == ["triple_top"]  # not also two double tops
    triple = out["patterns"][0]
    assert triple["status"] == "completed"
    # It completes only below the lower of the two troughs (p. 115).
    assert triple["neckline"] == pytest.approx(min(pt["price"] for pt in triple["points"][3:]))


def test_double_top_with_a_return_move():
    top = only(patterns(DOUBLE_TOP), "double_top")
    assert top["status"] == "completed" and top["neckline_slope_pct_per_bar"] == 0
    assert top["completed_ts"] < top["return_move_ts"]
    assert top["failed_ts"] is None


def test_closing_back_above_the_neckline_fails_the_pattern():
    failed = only(patterns(RISE + [90, 75, 90.5, 70, 82, 55]), "double_top")
    assert failed["status"] == "failed" and failed["failed_ts"] > failed["completed_ts"]
    assert failed not in patterns(RISE + [90, 75, 90.5, 70, 82, 55])["active"]


def test_a_rally_through_the_peaks_is_not_a_pattern():
    points = RISE + [90, 75, 90.5, 80, 100]
    assert patterns(points)["patterns"] == []
    shown = patterns(points, include_invalidated=True)["patterns"]
    assert [(x["type"], x["status"]) for x in shown] == [("double_top", "invalidated")]


def test_double_top_peaks_need_time_between_them():
    assert patterns(DOUBLE_TOP, min_separation=30)["patterns"] == []


def test_inverse_head_and_shoulders_needs_breakout_volume():
    data = zigzag(INVERSE_HS)
    bottom = only(patterns(None, data), "inverse_head_and_shoulders")
    assert bottom["direction"] == 1 and bottom["status"] == "completed"
    assert bottom["target"] > bottom["neckline"]
    assert bottom["volume_confirms"] is False  # flat volume: no burst on the breakout
    k = list(data.index.map(lambda t: t.isoformat())).index(bottom["completed_ts"])
    loud = data.copy()
    loud.iloc[k, loud.columns.get_loc("volume")] = 3000.0
    confirmed = only(patterns(None, loud), "inverse_head_and_shoulders")
    assert confirmed["volume_confirms"] is True
    assert confirmed["breakout_relative_volume"] == pytest.approx(3.0)


def test_top_volume_should_fall_with_each_rally():
    data = zigzag(HS_TOP)
    data["volume"] = np.linspace(3000, 1000, len(data))
    assert only(patterns(None, data), "head_and_shoulders_top")["volume_confirms"] is True
    data["volume"] = np.linspace(1000, 3000, len(data))
    assert only(patterns(None, data), "head_and_shoulders_top")["volume_confirms"] is False


def test_a_top_without_a_prior_rally_is_flagged():
    flat_start = [100, 95, 100, 90, 100, 85, 110, 86, 100, 74, 84, 60]
    hs = only(patterns(flat_start), "head_and_shoulders_top")
    assert hs["has_prior_trend"] is False


def test_a_pattern_once_seen_keeps_its_points():
    rng = np.random.default_rng(7)
    data = zigzag(HS_TOP)
    drift = np.exp(np.cumsum(rng.normal(0, 0.004, len(data))))[:, None]
    data[["open", "high", "low", "close"]] *= drift
    seen: dict[tuple, list] = {}
    for end in range(60, len(data) + 1, 5):
        for x in patterns(None, data.iloc[:end], include_invalidated=True)["patterns"]:
            key = (x["type"], x["points"][0]["ts"])
            assert seen.setdefault(key, x["points"]) == x["points"]
    assert seen


def bowl(n_bowl=120, after=20, depth=0.3, noise=0.004, seed=0, top=False):
    """A slow rounding bottom (or top): a parabola in log prices, then a move beyond the rim."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, n_bowl)
    lead = np.linspace(depth * 0.4, 0, 41)[:-1]  # the decline into the left rim
    path = np.r_[lead, depth * (x * x - 1), np.linspace(0, depth * 0.3, after + 1)[1:]]
    path += rng.normal(0, noise, len(path))
    close = 100 * np.exp(-path if top else path)
    return bars_from_close(close)


def bars_from_close(close, volume=None):
    import pandas as pd

    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.003,
            "low": np.minimum(open_, close) * 0.997,
            "close": close,
            "volume": volume if volume is not None else np.full(len(close), 1000.0),
            "oi": np.nan,
        },
        index=pd.date_range("2022-01-03", periods=len(close), freq="B", tz="Asia/Kolkata"),
    )


def test_saucer_bottom_completes_on_a_close_above_its_rim():
    data = bowl()
    out = output("saucer", {}, data)
    (done,) = out["completions"]
    assert done["type"] == "saucer_bottom" and done["direction"] == 1
    assert done["fit"] >= 0.8 and 0.25 <= done["turn_position"] <= 0.75
    assert done["ts"] > done["turn_ts"] > done["start_ts"]
    assert data["close"].loc[pd_ts(done["ts"])] > done["rim"]
    assert "target" not in done  # the book gives saucers no measure


def test_saucer_is_forming_until_the_rim_is_cleared():
    data = bowl().iloc[:150]  # the right side is still rising
    out = output("saucer", {}, data)
    assert out["completions"] == []
    assert out["current"]["type"] == "saucer_bottom" and out["current"]["status"] == "forming"
    assert out["current"]["distance_to_rim_pct"] < 0


def test_rounding_top_is_the_mirror():
    (done,) = output("saucer", {}, bowl(top=True))["completions"]
    assert done["type"] == "rounding_top" and done["direction"] == -1


def test_a_straight_decline_or_a_shallow_bowl_is_not_a_saucer():
    falling = bars_from_close(100 * np.exp(-np.linspace(0, 0.4, 160)))
    assert output("saucer", {}, falling)["completions"] == []
    # Too shallow for its noise: a random-looking wiggle, not a turn.
    assert output("saucer", {}, bowl(depth=0.02, noise=0.01))["completions"] == []


def pd_ts(stamp):
    import pandas as pd

    return pd.Timestamp(stamp)


def spike(top=True, volume_at_turn=4000.0, after=None):
    """A quiet market, a steep run into a climax reversal day, then what follows."""
    quiet = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.004, 60)))
    run = quiet[-1] * np.exp(np.linspace(0.02, 0.25, 10))
    turn = [run[-1] * 0.99]
    tail = after if after is not None else list(run[-1] * np.exp(-np.linspace(0.03, 0.2, 10)))
    close = np.r_[quiet, run, turn, tail]
    if not top:
        close = 100 * 100 / close
    volume = np.full(len(close), 1000.0)
    volume[len(quiet) + len(run)] = volume_at_turn
    data = bars_from_close(close, volume)
    k = len(quiet) + len(run)
    # The reversal bar sets the new extreme intraday, then closes the other way.
    col = "high" if top else "low"
    data.iloc[k, data.columns.get_loc(col)] = close[k - 1] * (1.02 if top else 0.98)
    return data, k


def test_spike_top_on_heavy_volume_is_confirmed_by_a_fast_giveback():
    data, k = spike()
    out = output("spike_reversal", {}, data)
    (s,) = out["spikes"]
    assert s["type"] == "spike_top" and s["direction"] == -1 and s["status"] == "confirmed"
    assert s["ts"] == data.index[k].isoformat()
    assert s["extension_atr"] >= 3 and s["run_atr"] >= 6 and s["relative_volume"] >= 2
    assert s["stop"] == pytest.approx(data["high"].iloc[k])
    assert s["given_back"] >= 0.5


def test_spike_bottom_is_the_mirror():
    (s,) = output("spike_reversal", {}, spike(top=False)[0])["spikes"]
    assert s["type"] == "spike_bottom" and s["direction"] == 1 and s["status"] == "confirmed"


def test_no_spike_without_heavy_volume():
    assert output("spike_reversal", {}, spike(volume_at_turn=1200.0)[0])["spikes"] == []


def test_a_new_extreme_negates_the_spike():
    data, k = spike(after=[1])  # placeholder to learn the levels
    peak = data["close"].iloc[k - 1]
    data, k = spike(after=list(peak * np.exp(np.linspace(0.01, 0.1, 10))))
    (s,) = output("spike_reversal", {}, data)["spikes"]
    assert s["status"] == "negated" and s["negated_ts"] > s["ts"]


def test_spike_warning_on_the_last_bar_and_current_extension():
    data, k = spike()
    out = output("spike_reversal", {}, data.iloc[: k + 1])
    assert {"type": "spike", "direction": -1} in out["events_on_last_bar"]
    assert out["spikes"][0]["status"] == "warning"
    before = output("spike_reversal", {}, data.iloc[:k])["extension"]
    assert before["overextended_up"] is True and before["overextended_down"] is False


def test_saucer_and_spike_findings_do_not_change_later():
    data = bowl()
    full = output("saucer", {}, data)["completions"]
    for end in range(150, len(data) + 1):
        for c in output("saucer", {}, data.iloc[:end])["completions"]:
            assert c in full
    data, k = spike()
    final = output("spike_reversal", {}, data)["spikes"][0]
    for end in range(k + 1, len(data) + 1):
        (s,) = output("spike_reversal", {}, data.iloc[:end])["spikes"]
        assert s["ts"] == final["ts"] and s["extension_atr"] == final["extension_atr"]
