"""Murphy chapter 4, batch 3: reversal_days and price_gaps."""

import numpy as np
import pandas as pd
import pytest

from app.timeframes import IST
from tests.test_ch04_trend import output


def bars(rows, volume=None, freq="B", start="2024-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz=IST)
    f = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)
    f["volume"] = 1000.0 if volume is None else volume
    f["oi"] = np.nan
    return f


def gap_story():
    """A base, a breakaway gap, a runaway gap mid-move, then an island top."""
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(30):
        c = 100 + rng.normal(0, 0.5)
        rows.append((c, c + 1, c - 1, c))
    rows.append((105, 106.5, 104.5, 106))  # bar 30: breakaway out of the base
    rows += [(106 + k, 106.8 + k, 105.2 + k, 106.5 + k) for k in range(10)]
    rows.append((118, 119, 117.5, 118.8))  # bar 41: runaway, halfway up
    rows += [(119 + k, 119.8 + k, 118.2 + k, 119.5 + k) for k in range(8)]
    rows.append((130, 131, 129.5, 130.5))  # bar 50: exhaustion
    rows += [(130.5, 131.5, 129.8, 130.2), (130.2, 131, 129.9, 130.4)]
    rows.append((125, 125.5, 123, 123.5))  # bar 53: gap down, leaving an island
    rows += [(123.5, 124, 121, 121.5), (121.5, 122, 119, 119.5)]
    volume = np.full(len(rows), 1000.0)
    volume[30] = 3000
    return bars(rows, volume)


def gaps(frame, **params):
    return output("price_gaps", {"trend_bars": 10} | params, frame)


# -- price_gaps ----------------------------------------------------------------


def test_the_three_gaps_and_an_island():
    out = gaps(gap_story())
    assert [g["type"] for g in out["gaps"]] == ["breakaway", "runaway", "exhaustion", "breakaway"]
    breakaway, runaway, exhaustion, down = out["gaps"]
    assert breakaway["relative_volume"] == pytest.approx(3.0) and breakaway["filled"] is False
    assert runaway["trend_strength"] > 1
    # Measuring gap: the move so far, from the breakaway, doubled (p. 96).
    middle = (runaway["gap_low"] + runaway["gap_high"]) / 2
    assert runaway["target"] == pytest.approx(middle + (middle - breakaway["gap_low"]))
    assert exhaustion["filled"] is True and exhaustion["closed_through_ts"] == down["ts"]
    assert down["direction"] == -1
    (island,) = out["islands"]
    assert island["type"] == "island_top" and island["direction"] == -1 and island["bars"] == 3
    assert [g["ts"] for g in out["open_below"]] == [breakaway["ts"], runaway["ts"]]
    assert out["open_above"][0]["ts"] == down["ts"]  # the island's down gap is resistance now


def test_signals_on_the_bar_they_happen():
    story = gap_story()
    at_runaway = gaps(story.iloc[:42])
    assert at_runaway["events_on_last_bar"] == [
        {"type": "gap", "gap_type": "runaway", "direction": 1}
    ]
    # The gap that will become exhaustion is a runaway gap when it appears.
    assert gaps(story.iloc[:51])["gaps"][-1]["type"] == "runaway"
    events = gaps(story.iloc[:54])["events_on_last_bar"]
    assert {
        "type": "exhaustion_confirmed",
        "gap_ts": story.index[50].isoformat(),
        "direction": -1,
    } in events
    assert {"type": "island_top", "direction": -1} in events


def test_partly_filled_gap_and_minimum_size():
    rows = [(100, 101, 99, 100)] * 25 + [(104, 105, 103, 104.5), (103, 103.5, 102, 102.5)]
    gap = gaps(bars(rows))["gaps"][-1]
    assert gap["gap_low"] == 101 and gap["gap_high"] == 103
    assert gap["filled_pct"] == pytest.approx(50.0) and gap["filled"] is False
    assert gaps(bars(rows), min_gap_pct=5)["gaps"] == []


def test_intraday_gaps_only_count_between_sessions():
    day1 = pd.date_range("2024-01-01 09:15", periods=75, freq="5min", tz=IST)
    day2 = pd.date_range("2024-01-02 09:15", periods=75, freq="5min", tz=IST)
    rows = [(100, 100.2, 99.8, 100)] * 75 + [(103, 103.2, 102.8, 103)] * 75
    rows[40] = (101, 101.2, 100.9, 101)  # a jump inside day 1: not a gap between sessions
    rows[41] = (100, 100.2, 99.8, 100)
    f = bars(rows).set_axis(day1.append(day2))
    out = gaps(f)
    assert out["intraday_sessions_only"] is True
    assert [g["ts"] for g in out["gaps"]] == [day2[0].isoformat()]


# -- reversal_days -------------------------------------------------------------


def rally(n=25, step=1.0):
    return [(100 + k * step, 100.8 + k * step, 99.5 + k * step, 100.5 + k * step) for k in range(n)]


def test_top_reversal_day_outside_and_climax():
    rows = rally()
    prev = rows[-1]
    rows.append((prev[3] + 0.5, prev[1] + 2, prev[2] - 1, prev[3] - 1.5))  # new high, lower close
    volume = np.full(len(rows), 1000.0)
    volume[-1] = 2500
    out = output("reversal_days", {"move_bars": 10}, bars(rows, volume))
    last = out["last_bar"]
    assert last["type"] == "top" and last["direction"] == -1
    assert last["outside"] is True and last["climax"] == "buying_climax"
    assert last["relative_volume"] == pytest.approx(2.5) and last["relative_range"] > 1
    assert last["extreme"] == prev[1] + 2


def test_bottom_reversal_is_a_selling_climax_on_heavy_volume():
    rows = [(200 - o, 200 - lo, 200 - h, 200 - c) for o, h, lo, c in rally()]
    prev = rows[-1]
    rows.append((prev[3] - 0.5, prev[1] - 0.2, prev[2] - 2, prev[3] + 1))  # new low, higher close
    volume = np.full(len(rows), 1000.0)
    volume[-1] = 4000
    last = output("reversal_days", {"move_bars": 10}, bars(rows, volume))["last_bar"]
    assert last["type"] == "bottom" and last["climax"] == "selling_climax"
    assert last["outside"] is False


def test_a_new_high_with_a_higher_close_is_not_a_reversal():
    out = output("reversal_days", {"move_bars": 10}, bars(rally(30)))
    assert out["signals"] == [] and out["last_bar"] is None


def test_weekly_bars_give_weekly_reversals():
    rows = rally(30)
    prev = rows[-1]
    rows.append((prev[3], prev[1] + 1, prev[2], prev[3] - 1))
    weekly = bars(rows, freq="W-MON")
    assert output("reversal_days", {"move_bars": 10}, weekly)["last_bar"]["type"] == "top"


def test_a_quickly_closed_gap_inside_a_range_is_not_exhaustion():
    rng = np.random.default_rng(3)
    rows = [(c, c + 1, c - 1, c) for c in 100 + rng.normal(0, 0.3, 30)]
    rows += [(101.5, 101.55, 101.4, 101.5), (101, 101.35, 99.5, 99.8), (100, 100.6, 99.4, 100)]
    up = next(g for g in gaps(bars(rows))["gaps"] if g["direction"] == 1)
    assert up["closed_through_ts"] is not None and up["type"] == "unclassified"
