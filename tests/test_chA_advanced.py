"""Murphy appendix A: demand index, Herrick payoff, STARC bands, Keltner channels."""

import numpy as np
import pytest

from app.engine.executor import run_calculator
from tests.test_ch04_trend import output
from tests.test_ch09_moving_averages import frame


def with_volume(close, volume, oi=None):
    data = frame(np.asarray(close, float))
    data["volume"] = np.asarray(volume, float)
    if oi is not None:
        data["oi"] = np.asarray(oi, float)
    return data


def test_demand_index_positive_on_heavy_up_days():
    r = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(r.normal(0.004, 0.01, 120)))
    up = np.r_[True, np.diff(close) > 0]
    out = output("demand_index", {}, with_volume(close, np.where(up, 3000, 1000)))
    assert out["value"] > 0
    close2 = close[::-1].copy()
    down = np.r_[True, np.diff(close2) < 0]
    assert output("demand_index", {}, with_volume(close2, np.where(down, 3000, 1000)))["value"] < 0


def test_demand_index_needs_volume():
    assert (
        "volume"
        in run_calculator("demand_index", {}, with_volume(np.linspace(100, 120, 60), 0))["error"]
    )


def test_herrick_payoff_sign_follows_money_flow():
    n = 120
    close = np.linspace(100, 140, n)
    out = output("herrick_payoff", {}, with_volume(close, 1000, np.linspace(1e5, 2e5, n)))
    assert out["value"] > 0
    out = output("herrick_payoff", {}, with_volume(close[::-1], 1000, np.linspace(1e5, 2e5, n)))
    assert out["value"] < 0
    assert (
        "open interest" in run_calculator("herrick_payoff", {}, with_volume(close, 1000))["error"]
    )


def test_starc_bands_by_hand_and_risk():
    close = np.r_[np.full(100, 100.0), 110.0]
    out = output("starc_bands", {}, frame(close))
    mid = np.mean(close[-6:])
    assert out["middle"] == pytest.approx(mid)
    assert out["upper"] - out["middle"] == pytest.approx(out["middle"] - out["lower"])
    assert out["zone"] in ("near_upper", "above_upper") and out["buy_risk"] == "high"


def test_keltner_state_holds_until_the_opposite_band():
    close = np.r_[
        np.full(60, 100.0), np.linspace(100, 130, 15), np.full(10, 129.0), np.linspace(129, 90, 20)
    ]
    out = output("keltner_channels", {}, frame(close))
    dirs = [s["direction"] for s in out["signals"]]
    assert dirs[:2] == [1, -1] and out["state"] == -1
    assert out["trades"] == 1 and out["recent_trades"][0]["direction"] == 1
