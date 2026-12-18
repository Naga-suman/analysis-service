"""Murphy chapter 19: the technical checklist."""

import numpy as np

from app.engine.executor import run_calculator
from tests.test_ch04_trend import output
from tests.test_ch09_moving_averages import frame


def rising(n=900, seed=0):
    r = np.random.default_rng(seed)
    return frame(100 * np.exp(np.cumsum(0.003 + r.normal(0, 0.01, n))))


def test_checklist_answers_and_leans_with_a_rising_market():
    out = output("technical_checklist", {}, rising())
    for key in ("4_trends", "5_support_resistance", "13_moving_averages", "20_cycles", "votes"):
        assert key in out, key
    assert out["13_moving_averages"]["position"] == 1
    assert out["votes"]["lean"] == 1 and "moving_averages" in out["votes"]["up"]
    assert isinstance(out["errors"], dict)


def test_falling_market_leans_down():
    r = np.random.default_rng(1)
    out = output(
        "technical_checklist", {}, frame(100 * np.exp(np.cumsum(-0.003 + r.normal(0, 0.01, 900))))
    )
    assert out["votes"]["lean"] == -1


def test_skip_and_params():
    out = output(
        "technical_checklist",
        {
            "skip": ["elliott_waves", "dominant_cycle"],
            "params": {"oscillator": {"type": "stochastic"}},
        },
        rising(),
    )
    assert "17_18_elliott" not in out and "20_cycles" not in out
    assert out["14_overbought_oversold"]["type"] == "stochastic"


def test_unknown_calculator_in_params():
    res = run_calculator("technical_checklist", {"params": {"nope": {}}}, rising())
    assert "nope" in res["error"]


def test_short_history_is_reported_not_fatal():
    out = output("technical_checklist", {}, rising(300))
    assert "long_term_view" in out["errors"] or "3_weekly_monthly" in out
