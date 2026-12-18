"""Murphy chapter 1: trend_regime and leverage_risk."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.calculators import get_registry
from app.calculators.builtin.ch01_philosophy import continuation, variance_ratio
from app.engine.executor import run_calculator
from app.main import create_app
from app.timeframes import IST
from tests.conftest import API_TOKEN, seed


def bars(close, spread=0.0):
    c = np.asarray(close, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(c), freq="D", tz=IST)
    return pd.DataFrame(
        {"open": c, "high": c + spread, "low": c - spread, "close": c, "volume": 1.0, "oi": np.nan},
        index=idx,
    )


def from_returns(returns):
    return 100 * np.exp(np.concatenate(([0.0], np.cumsum(returns))))


def ar1(phi, n=2000, seed=7):
    """Returns where each one carries over ``phi`` of the previous one."""
    noise = np.random.default_rng(seed).normal(0, 0.01, n)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + noise[i]
    return out


def output(calc_id, params, frame):
    res = run_calculator(calc_id, params, frame)
    assert "error" not in res, res
    json.dumps(res["output"], allow_nan=False)
    return res["output"]


@pytest.mark.parametrize(("end", "direction"), [(150, 1), (60, -1)])
def test_steady_move_is_a_trend(end, direction):
    out = output("trend_regime", {}, bars(np.linspace(100, end, 80)))
    assert out["trending"] is True and out["direction"] == direction
    assert out["efficiency"] == pytest.approx(1.0)
    assert np.sign(out["move_pct"]) == direction


def test_chop_and_flat_prices_are_not_trends():
    chop = output("trend_regime", {}, bars([100, 101] * 60))
    assert chop["trending"] is False and chop["direction"] == 0
    flat = output("trend_regime", {}, bars([100] * 120))
    assert flat["trending"] is False and flat["efficiency"] == 0
    assert flat["random_walk"]["behaviour"] == "unknown"
    assert flat["continuation"]["samples"] == 0


@pytest.mark.parametrize(("phi", "behaviour"), [(0.3, "trending"), (-0.3, "mean_reverting")])
def test_random_walk_is_rejected_when_moves_depend_on_the_past(phi, behaviour):
    out = output("trend_regime", {"history": 2000}, bars(from_returns(ar1(phi))))
    assert out["random_walk"]["behaviour"] == behaviour


def test_random_walk_test_has_the_advertised_error_rate():
    rng = np.random.default_rng(3)
    runs = [variance_ratio(np.cumsum(rng.normal(0.001, 0.01, 501)), 5) for _ in range(600)]
    assert np.mean([r[0] for r in runs]) == pytest.approx(1.0, abs=0.03)
    assert np.mean([abs(r[1]) > 1.96 for r in runs]) == pytest.approx(0.05, abs=0.03)


@pytest.mark.parametrize("period", [10, 20, 50])
def test_random_data_is_rarely_called_a_trend_at_any_period(period):
    rng = np.random.default_rng(11)
    frames = [bars(from_returns(rng.normal(0, 0.01, period))) for _ in range(1000)]
    calls = [output("trend_regime", {"period": period}, f)["trending"] for f in frames]
    assert np.mean(calls) == pytest.approx(0.11, abs=0.04)


def test_drift_alone_is_not_continuation():
    x = np.cumsum(np.random.default_rng(5).normal(0.004, 0.01, 20_000))
    out = continuation(x, 20, 5)
    assert out["rate"] > 0.7  # looks like persistence...
    assert out["edge"] == pytest.approx(0, abs=0.02)  # ...but it is only the drift


def test_continuation_counts_by_hand():
    # Up 2 bars then down 2 bars, seen with period=2, horizon=2: every move reverses.
    out = continuation(np.array([0, 1, 2, 1, 0, 1, 2, 1, 0], dtype=float), 2, 2)
    assert out["samples"] == 3 and out["rate"] == 0


def test_result_does_not_depend_on_bars_before_history():
    close = from_returns(ar1(0.1, 900))
    for calc_id in ("trend_regime", "leverage_risk"):
        params = {"history": 300}
        assert output(calc_id, params, bars(close)) == output(calc_id, params, bars(close[-301:]))


def test_leverage_wipeout_by_hand():
    # Held 1 bar at 10% margin: only the fall from 100 to 88 (low 87) wipes out a long.
    out = output(
        "leverage_risk", {"margin_pct": 10, "horizon": 1}, bars([100, 100, 88, 89], spread=1)
    )
    assert out["leverage"] == 10 and out["entries"] == 3
    assert out["long"]["wipeouts"] == 1 and out["short"]["wipeouts"] == 0
    assert out["long"]["worst_move_pct"] == pytest.approx(13)
    assert out["long"]["worst_loss_pct_of_margin"] == pytest.approx(130)


def test_right_about_the_trend_and_still_wiped_out():
    # Ends 30% higher, but dips 12% on the way.
    close = [100, 94, 88, 100, 115, 130]
    out = output("leverage_risk", {"margin_pct": 10, "horizon": 5}, bars(close))
    assert close[-1] > close[0] and out["long"]["wipeouts"] == 1


def test_params_and_short_history_are_checked():
    reg = get_registry()
    trend = reg.get("trend_regime")
    assert trend.warmup(trend.parse_params({"history": 400})) == 400
    assert "error" in run_calculator("trend_regime", {"history": 100, "period": 200}, bars([1] * 9))
    assert "needs at least 21 bars" in run_calculator("trend_regime", {}, bars([1] * 9))["error"]


@pytest.mark.parametrize("interval", ["15minute", "day"])
def test_both_run_through_the_api(db, interval):
    seed(db, days=5, daily=200)
    calls = [
        {"id": "trend_regime", "params": {"history": 100}},
        {"id": "leverage_risk", "params": {"history": 100, "margin_pct": 20}},
    ]
    body = {"symbol": "NSE:INFY", "interval": interval, "bars": 10, "calculators": calls}
    with TestClient(create_app(), headers={"X-API-Key": API_TOKEN}) as client:
        results = client.post("/api/v1/analyze", json=body).json()["results"]
    assert results["trend_regime"]["output"]["bars_used"] == 101
    assert results["leverage_risk"]["output"]["entries"] == 96
