"""Murphy chapter 13: Elliott waves and Fibonacci targets."""

import pytest

from tests.test_ch04_trend import output, zigzag

LEAD = [110, 125]  # the swing finder never reports the first turn
FIVE = [100, 130, 115, 175, 155, 190]


def counts(points, **params):
    out = output(
        "elliott_waves", {"swing_bars": 5, **params}, zigzag(LEAD + points, legs=25, noise=0.003)
    )
    return out, {c["start_ts"]: c for c in out["counts"]}


def best(points, **params):
    out, _ = counts(points, **params)
    return out["counts"][0]


def test_five_waves_then_wave_a_in_progress():
    c = best(FIVE + [165, 180])
    assert c["in_progress"] == "B" and c["direction"] == 1
    assert [w["wave"] for w in c["waves"]] == ["1", "2", "3", "4", "5", "A"]
    assert c["targets"]["previous fourth wave (support)"] == pytest.approx(155, rel=0.02)
    assert c["invalid_if_beyond"] is None  # B may exceed the top (irregular flat)


def test_wave_a_in_progress_is_invalidated_by_a_new_high():
    c = best(FIVE + [165])
    assert c["in_progress"] == "A"
    assert c["invalid_if_beyond"] == pytest.approx(190, rel=0.02)


def test_zigzag_correction_and_c_targets():
    c = best(FIVE + [165, 185, 150])
    assert c["in_progress"] == "C"
    assert any("zigzag" in n for n in c["notes"])
    assert "wave C = 1 x wave A" in c["targets"]


def test_irregular_flat_when_b_exceeds_the_top():
    out, _ = counts(FIVE + [165, 192, 160], max_counts=10)
    named = [n for c in out["counts"] for n in c["notes"] if "correction" in n]
    assert any("irregular_flat" in n for n in named)


def test_wave_four_in_progress_and_overlap_invalidation():
    c = best([100, 130, 115, 175, 155])
    assert c["in_progress"] == "4" or c["in_progress"] == "5"
    four = [x for x in counts([100, 130, 115, 175, 155])[0]["counts"] if x["in_progress"] == "4"]
    assert four and four[0]["invalid_if_beyond"] == pytest.approx(130, rel=0.02)


def test_wave_four_into_wave_one_breaks_the_count():
    out, _ = counts([100, 130, 115, 175, 125, 150])
    assert all(
        c["start_ts"] != out["counts"][0]["start_ts"] or c["in_progress"] != "5"
        for c in out["counts"]
    )
    full = [c for c in out["counts"] if c["in_progress"] == "5" and len(c["waves"]) == 4]
    assert not any(w["waves"][3]["to"] < 131 for w in full)
    # In futures the overlap is allowed (p. 340).
    out, _ = counts([100, 130, 115, 175, 125, 150], allow_overlap=True)
    assert any(c["in_progress"] == "5" for c in out["counts"])


def test_wave_three_shortest_is_rejected():
    out, _ = counts([100, 140, 125, 150, 140, 175, 160])
    assert not any(c["in_progress"] == "A" and c["waves"][0]["from"] < 105 for c in out["counts"])


def test_wave_five_targets():
    c = [x for x in counts([100, 130, 115, 175, 155, 165])[0]["counts"] if x["in_progress"] == "5"][
        0
    ]
    assert c["targets"]["wave 5 = wave 1"] == pytest.approx(155 + 30, rel=0.03)


def test_down_impulse():
    c = best([200, 170, 185, 125, 145, 110, 130, 118])
    assert c["direction"] == -1 and c["in_progress"] == "B"


def test_fibonacci_projection_and_time_targets():
    data = zigzag(LEAD + FIVE + [165, 180], legs=25, noise=0.003)
    out = output("fibonacci_targets", {"swing_bars": 5}, data)
    proj = out["price"]["projection"]["levels"]
    # from the last pivot (165) up 1 x the previous swing (190 - 155)
    assert proj["1"] == pytest.approx(165 + 35, rel=0.03)
    assert out["time_targets"] and all(t["bars_ahead"] > 0 for t in out["time_targets"])
    assert out["time_targets"] == sorted(out["time_targets"], key=lambda t: t["bars_ahead"])
