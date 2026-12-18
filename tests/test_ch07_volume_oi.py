"""Murphy chapter 7: volume_analysis (batch 1)."""

import numpy as np
import pytest

from tests.test_ch04_trend import output, zigzag

PARAMS = {"swing_bars": 5}
UPTREND = [50, 60, 55, 70, 65, 80, 72, 90, 82, 100, 92, 108, 98]
LEGS = 10  # zigzag bars per leg


def with_volume(points, up=2000.0, down=1000.0):
    data = zigzag(points, legs=LEGS)
    rising = (data["close"].diff() > 0).to_numpy()
    data["volume"] = np.where(rising, up, down)
    return data


def leg(data, k):
    """Rows of leg ``k`` (from points[k] to points[k + 1])."""
    return data.index[k * LEGS + 1 : (k + 1) * LEGS + 1]


def volume(data, **params):
    return output("volume_analysis", PARAMS | params, data)


def test_volume_heavier_on_rallies_confirms_an_uptrend():
    out = volume(with_volume(UPTREND))
    assert out["trend"]["direction"] == 1
    assert (
        out["with_trend"]["ratio"] == pytest.approx(2.0) and out["with_trend"]["confirms"] is True
    )
    assert out["obv"]["direction"] == 1 and out["obv"]["confirms_trend"] is True
    assert out["weighted_obv"]["confirms_trend"] is True
    assert out["peaks"]["divergence"] is False
    assert out["obv"]["bearish_divergence"] is False


def test_heavier_volume_on_dips_does_not_confirm():
    out = volume(with_volume(UPTREND, up=1000.0, down=2000.0))
    assert out["with_trend"]["confirms"] is False and out["with_trend"]["ratio"] == pytest.approx(
        0.5
    )


def test_new_high_on_lighter_volume_is_a_divergence():
    data = with_volume(UPTREND)
    data.loc[leg(data, 10), "volume"] = 600.0  # the rally to 108 on thin volume
    out = volume(data)
    peaks = out["peaks"]
    assert peaks["last"]["price"] > peaks["previous"]["price"]
    assert peaks["last_leg_volume"] < peaks["previous_leg_volume"]
    assert peaks["divergence"] is True


def test_obv_failing_to_confirm_a_new_high():
    data = with_volume(UPTREND)
    data.loc[leg(data, 10), "volume"] = 300.0  # weak rally
    data.loc[leg(data, 9), "volume"] = 3000.0  # heavy selling before it
    out = volume(data)
    assert out["obv"]["bearish_divergence"] is True
    assert out["obv"]["bullish_divergence"] is False


def test_bullish_obv_divergence_at_a_lower_low():
    points = [150, 140, 145, 130, 135, 120, 128, 110, 118, 100, 112, 95, 105]
    data = with_volume(points, up=1000.0, down=2000.0)
    data.loc[leg(data, 10), "volume"] = 300.0  # the slide to the new low on thin volume
    data.loc[leg(data, 9), "volume"] = 3000.0  # heavy buying before it
    out = volume(data)
    assert out["trend"]["direction"] == -1
    assert out["obv"]["bullish_divergence"] is True
    assert out["troughs"]["divergence"] is True


def test_rally_side_losing_volume_is_fading():
    data = with_volume(UPTREND)
    late = data.index[-20:]
    rising = data.loc[late, "close"].diff() > 0
    data.loc[late, "volume"] = np.where(rising, 1100.0, 1000.0)  # rallies barely heavier now
    out = volume(data, window=60, recent=20)
    assert out["with_trend"]["confirms"] is True and out["fading"] is True


def test_burst_on_the_last_bar():
    data = with_volume(UPTREND)
    data.iloc[-1, data.columns.get_loc("volume")] = 10_000.0
    out = volume(data)
    assert out["burst"] is True and out["relative_volume"] > 2
    assert any(e["type"] == "volume_burst" for e in out["events_on_last_bar"])


def test_no_volume_says_so():
    data = with_volume(UPTREND)
    data["volume"] = 0.0
    assert volume(data) == {"no_volume": True, "bars_used": len(data)}


# --- open_interest (batch 2) -------------------------------------------------

DOWNTREND = [150, 140, 145, 130, 135, 120, 128, 110, 118, 100, 108, 92, 98, 85]


def futures(points, oi_from, oi_to, legs=LEGS):
    data = zigzag(points, legs=legs)
    data["oi"] = np.linspace(oi_from, oi_to, len(data))
    return data


def oi_of(data, **params):
    return output("open_interest", PARAMS | params, data)


@pytest.mark.parametrize(
    ("points", "oi_to", "reading", "strength", "bias"),
    [
        (UPTREND, 150_000, "new_longs", "strong", 1),
        (UPTREND, 60_000, "short_covering", "weak", -1),
        (DOWNTREND, 150_000, "new_shorts", "strong", -1),
        (DOWNTREND, 60_000, "long_liquidation", "weak", 1),
        (UPTREND, 100_000, "neutral", None, 0),
    ],
)
def test_the_four_rules(points, oi_to, reading, strength, bias):
    out = oi_of(futures(points, 100_000, oi_to))
    assert out["reading"]["reading"] == reading
    assert out["reading"]["trend"] == strength and out["reading"]["bias"] == bias
    assert out["rollover_suspected"] is False


def test_oi_levelling_off_late_in_a_trend():
    data = futures(UPTREND, 50_000, 150_000)
    data.iloc[-20:, data.columns.get_loc("oi")] = data["oi"].iloc[-21]  # stops growing
    assert "oi_levelling_off" in oi_of(data)["warnings"]


def test_very_high_oi_at_a_top():
    data = futures(UPTREND[:-1], 50_000, 200_000)  # ends on the new high, oi at its peak
    out = oi_of(data)
    assert out["oi_percentile"] >= 90 and "high_oi_at_top" in out["warnings"]


def test_oi_building_in_a_range():
    flat = [50, 60, 55, 70, 65, 80, 72, 80, 72, 80, 72, 80, 72, 79]
    data = futures(flat, 100_000, 100_000)
    data.iloc[-21:, data.columns.get_loc("oi")] = np.linspace(100_000, 125_000, 21)
    out = oi_of(data)
    assert out["trend"]["status"] == "range" and "oi_buildup_in_range" in out["warnings"]


def test_breakout_with_rising_oi():
    data = futures(UPTREND[:-1], 100_000, 150_000)
    out = oi_of(data)
    assert out["breakout"] == 1 and "breakout_with_rising_oi" in out["warnings"]


def test_a_collapse_into_expiry_is_flagged_as_rollover():
    data = futures(UPTREND, 100_000, 150_000)
    data.iloc[-5:, data.columns.get_loc("oi")] = np.linspace(140_000, 40_000, 5)
    out = oi_of(data)
    assert out["rollover_suspected"] is True and "possible_rollover" in out["warnings"]


def test_blowoff_on_heavy_volume_with_oi_falling():
    data = futures(UPTREND[:-1], 100_000, 150_000)
    k = len(data) - 1
    data.iloc[k - 4 :, data.columns.get_loc("oi")] = np.linspace(150_000, 140_000, 5)
    data.iloc[k, data.columns.get_loc("volume")] = 10_000.0
    out = oi_of(data)
    (climax,) = out["climaxes"]
    assert climax["type"] == "blowoff" and climax["oi_change_pct"] < 0
    assert {"type": "blowoff"} in out["events_on_last_bar"]
    data.iloc[k - 4 :, data.columns.get_loc("oi")] = np.linspace(140_000, 150_000, 5)
    assert oi_of(data)["climaxes"] == []  # new money still coming in: not a blowoff


def test_no_open_interest_says_so():
    data = with_volume(UPTREND)
    assert oi_of(data) == {"no_open_interest": True, "bars_used": len(data)}
