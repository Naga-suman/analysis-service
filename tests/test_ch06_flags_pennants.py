"""Murphy chapter 6, batch 2: flags_pennants."""

import numpy as np
import pandas as pd
import pytest

from tests.test_ch04_trend import output

QUIET = list(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.004, 40))))
POLE = list(QUIET[-1] * np.exp(np.linspace(0.025, 0.2, 7)))
TOP = POLE[-1]
FLAG = [TOP * k for k in (0.985, 0.975, 0.98, 0.965, 0.97, 0.955, 0.96)]  # down, parallel
PENNANT = [TOP * k for k in (0.97, 0.995, 0.975, 0.99, 0.98, 0.986, 0.982)]  # converging
AFTER = list(TOP * 0.96 * np.exp(np.linspace(0.03, 0.25, 8)))
PAUSE_AT = len(QUIET) + len(POLE)


def frame(close, volume=None):
    close = np.asarray(close, dtype=float)
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.004,
            "low": np.minimum(open_, close) * 0.996,
            "close": close,
            "volume": volume if volume is not None else np.full(len(close), 1000.0),
            "oi": np.nan,
        },
        index=pd.date_range("2022-01-03", periods=len(close), freq="B", tz="Asia/Kolkata"),
    )


def flags(close, volume=None, **params):
    return output("flags_pennants", params, frame(close, volume))


def test_bull_flag_breaks_out_and_flies_at_half_mast():
    (flag,) = flags(QUIET + POLE + FLAG + AFTER)["patterns"]
    assert flag["type"] == "bull_flag" and flag["direction"] == 1 and flag["status"] == "completed"
    assert flag["slope_pct_per_bar"] < 0  # sloping against the trend
    assert flag["pause_bars"] == len(FLAG)
    assert 0 < flag["given_back"] < 0.5
    pole = flag["pole_to"] - flag["pole_from"]
    # Target: the flagpole added to the breakout level (p. 144).
    assert flag["target"] == pytest.approx(flag["breakout_line"] + pole, rel=0.02)
    assert flag["target_reached_ts"] is not None
    assert flag["stop"] < flag["breakout_line"]


def test_pennant_converges():
    (pennant,) = flags(QUIET + POLE + PENNANT + AFTER)["patterns"]
    assert pennant["type"] == "bull_pennant" and pennant["status"] == "completed"


def test_bear_flag_is_the_mirror():
    mirrored = [1e4 / v for v in QUIET + POLE + FLAG + AFTER]
    (flag,) = flags(mirrored)["patterns"]
    assert flag["type"] == "bear_flag" and flag["direction"] == -1 and flag["status"] == "completed"
    assert flag["slope_pct_per_bar"] > 0  # a bear flag slopes up
    assert flag["target"] < flag["breakout_line"] < flag["pole_from"]


def test_forming_until_the_breakout():
    out = flags(QUIET + POLE + FLAG)
    (flag,) = out["active"]
    assert flag["status"] == "forming" and flag["breakout_ts"] is None and flag["target"] is None
    on = flags(QUIET + POLE + FLAG + AFTER[:1])
    assert {"type": "breakout", "pattern": "bull_flag", "direction": 1} in on["events_on_last_bar"]


def test_breaking_down_fails_the_flag():
    down = list(TOP * 0.955 * np.exp(-np.linspace(0.03, 0.15, 6)))
    (flag,) = flags(QUIET + POLE + FLAG + down)["patterns"]
    assert flag["status"] == "failed" and flag["target"] is None


def test_a_slow_rise_is_no_flagpole():
    slow = list(QUIET[-1] * np.exp(np.linspace(0.01, 0.2, 40)))  # same gain, five times slower
    assert (
        flags(QUIET + slow + [slow[-1] * k for k in (0.985, 0.975, 0.98, 0.965, 0.97)])["patterns"]
        == []
    )


def test_a_pause_that_lasts_too_long_expires():
    long_pause = [TOP * (0.985 - 0.004 * i - 0.008 * (i % 2)) for i in range(20)]  # a drifting flag
    (flag,) = flags(QUIET + POLE + long_pause, max_pause=10)["patterns"]
    assert flag["status"] == "expired"


def test_volume_pattern():
    close = QUIET + POLE + FLAG + AFTER
    volume = np.full(len(close), 1000.0)
    volume[len(QUIET) : PAUSE_AT] = 2500.0  # heavy pole
    volume[PAUSE_AT : PAUSE_AT + len(FLAG)] = 500.0  # quiet pause
    volume[PAUSE_AT + len(FLAG) :] = 2000.0  # burst on the breakout
    (flag,) = flags(close, volume)["patterns"]
    assert flag["volume_confirms"] is True
    assert flag["pole_relative_volume"] > 2 and flag["pause_relative_volume"] < 1
    (flat,) = flags(close)["patterns"]
    assert flat["volume_confirms"] is False


def test_a_reported_flag_keeps_its_pole():
    close = QUIET + POLE + FLAG + AFTER
    final = {(x["direction"], x["pole_end_ts"]) for x in flags(close)["patterns"]}
    for end in range(PAUSE_AT, len(close) + 1):
        for x in flags(close[:end])["patterns"]:
            assert (x["direction"], x["pole_end_ts"]) in final
