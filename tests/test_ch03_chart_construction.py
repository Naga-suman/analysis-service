"""Murphy chapter 3: bar_anatomy, data_quality, and open interest in returned candles."""

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from app.db import candles_1d
from app.engine.executor import run_calculator
from app.main import create_app
from app.timeframes import IST
from tests.conftest import API_TOKEN, TOKEN, seed


def frame(rows, start="2024-01-01", freq="B"):
    """Bars from ``(open, high, low, close, volume)`` tuples, one per business day."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz=IST)
    out = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=idx)
    out["oi"] = np.nan
    return out.astype(float)


def walk(n=120, seed=3, start=500.0):
    """A plausible stock: 1.5% daily moves, valid bars, volume every day."""
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    open_ = np.concatenate(([start], close[:-1])) * np.exp(rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    return frame(list(zip(open_, high, low, close, rng.integers(1e5, 2e5, n), strict=True)))


def output(calc_id, params, data):
    res = run_calculator(calc_id, params, data)
    assert "error" not in res, res
    json.dumps(res["output"], allow_nan=False)
    return res["output"]


# -- bar_anatomy ---------------------------------------------------------------


def test_anatomy_of_a_strong_up_bar():
    # Twenty quiet bars, then open 100, high 110, low 98, close 108 on triple volume.
    rows = [(100, 101, 99, 100, 1000)] * 20 + [(100, 110, 98, 108, 3000)]
    bar = output("bar_anatomy", {}, frame(rows))["latest"]
    assert bar["direction"] == 1
    assert bar["range"] == 12
    assert bar["body_pct"] == pytest.approx(8 / 12)
    assert bar["upper_shadow_pct"] == pytest.approx(2 / 12)
    assert bar["lower_shadow_pct"] == pytest.approx(2 / 12)
    assert bar["close_position"] == pytest.approx(10 / 12)
    assert bar["relative_range"] == pytest.approx(6.0)  # 12 against an average of 2
    assert bar["relative_volume"] == pytest.approx(3.0)
    assert bar["gap_pct"] == 0 and bar["change_pct"] == pytest.approx(8.0)


def test_anatomy_parts_add_up_and_down_bars_are_negative():
    out = output("bar_anatomy", {"tail": 50}, walk())
    assert len(out["series"]) == 50 and out["latest"] == out["series"][-1]
    for bar in out["series"]:
        parts = bar["body_pct"] + bar["upper_shadow_pct"] + bar["lower_shadow_pct"]
        assert parts == pytest.approx(1.0)
        assert 0 <= bar["close_position"] <= 1
    down = output("bar_anatomy", {}, frame([(100, 101, 89, 90, 10)]))["latest"]
    assert down["direction"] == -1 and down["close_position"] == pytest.approx(1 / 12)


def test_anatomy_without_history_or_range_gives_nulls_not_nan():
    flat = output("bar_anatomy", {}, frame([(100, 100, 100, 100, 0)]))["latest"]
    assert flat["range"] == 0 and flat["body_pct"] is None and flat["close_position"] is None
    assert flat["relative_volume"] is None and flat["gap_pct"] is None  # no earlier bars


def test_anatomy_baseline_excludes_the_bar_itself():
    rows = [(100, 101, 99, 100, 1000)] * 5 + [(100, 120, 99, 119, 50_000)]
    bar = output("bar_anatomy", {"average_bars": 5}, frame(rows))["latest"]
    assert bar["relative_volume"] == pytest.approx(50.0)


# -- data_quality --------------------------------------------------------------


def test_clean_data_passes():
    out = output("data_quality", {}, walk())
    assert out["ok"] is True and out["issues"] == [] and out["bars_checked"] == 120
    assert out["gaps_checked"] is True and out["no_volume"] is False


@pytest.mark.parametrize(("ratio", "label"), [(2.0, "2:1"), (5.0, "5:1"), (1.5, "1.5:1")])
def test_unadjusted_split_or_bonus_is_caught(ratio, label):
    data = walk()
    data.iloc[80:, :4] /= ratio  # prices before the ex-date were never adjusted
    out = output("data_quality", {}, data)
    assert out["ok"] is False and out["counts"] == {"suspected_split": 1}
    issue = out["issues"][0]
    assert issue["ts"] == data.index[80].isoformat() and issue["looks_like"] == label
    assert issue["price_ratio"] == pytest.approx(ratio, rel=0.03)


def test_consolidation_is_caught_and_an_ordinary_drop_is_not():
    data = walk()
    data.iloc[80:, :4] *= 10  # 10 shares merged into 1
    assert output("data_quality", {}, data)["issues"][0]["looks_like"] == "1:10"
    crash = walk()
    crash.iloc[80:, :4] *= 0.85  # a 15% fall matches no split ratio
    assert output("data_quality", {}, crash)["ok"] is True


def test_a_jump_near_a_ratio_on_a_wild_stock_is_not_called_a_split():
    data = walk(seed=5)
    rng = np.random.default_rng(1)
    swings = np.exp(np.cumsum(rng.normal(0, 0.25, len(data))))  # 25% a day: a penny stock
    data[["open", "high", "low", "close"]] = data[["open", "high", "low", "close"]].mul(
        swings, axis=0
    )
    data.iloc[60:, :4] /= 1.5
    assert output("data_quality", {}, data)["counts"].get("suspected_split") is None


def test_impossible_bars_and_zero_volume():
    rows = [(100, 101, 99, 100, 10)] * 10
    rows[3] = (100, 99, 98, 100, 10)  # high below the open and close
    rows[5] = (100, 101, 99, 0, 10)  # zero price
    rows[7] = (100, 101, 99, 100, 0)
    out = output("data_quality", {}, frame(rows))
    assert out["ok"] is False
    assert out["counts"] == {"invalid_ohlc": 2, "zero_volume": 1}
    zero = [x for x in out["issues"] if x["type"] == "zero_volume"][0]
    assert zero["severity"] == "warning"


def test_an_index_without_volume_is_not_a_fault():
    rows = [(100, 101, 99, 100, 0)] * 10
    out = output("data_quality", {}, frame(rows))
    assert out["ok"] is True and out["no_volume"] is True and out["issues"] == []


def test_missing_sessions_but_not_weekends_or_week_bars():
    daily = walk(30)
    holes = daily.drop(daily.index[10:16])  # six sessions gone: 11 days from Fri to Tue
    out = output("data_quality", {}, holes)
    assert out["counts"] == {"missing_sessions": 1} and out["ok"] is True
    assert out["issues"][0]["calendar_days"] == (daily.index[16] - daily.index[9]).days == 11

    weekly = walk(30).set_axis(pd.date_range("2024-01-01", periods=30, freq="W-MON", tz=IST))
    out = output("data_quality", {}, weekly.drop(weekly.index[10:14]))
    assert out["gaps_checked"] is False and out["issues"] == []


def test_issues_are_capped_and_only_the_history_window_is_checked():
    rows = [(100, 101, 99, 100, 0)] * 5 + [(100, 101, 99, 100, 10)] * 2
    out = output("data_quality", {"max_issues": 2}, frame(rows))
    assert out["counts"] == {"zero_volume": 5} and len(out["issues"]) == 2
    assert output("data_quality", {"history": 2}, frame(rows))["issues"] == []


# -- open interest in /analyze candles -----------------------------------------


def test_analyze_candles_carry_open_interest_and_the_scan_shape_does_not(db):
    seed(db)
    last = (datetime.now(IST) - timedelta(days=1)).date()
    with db.begin() as conn:
        conn.execute(
            update(candles_1d)
            .where(candles_1d.c.instrument_token == TOKEN, candles_1d.c.trade_date == last)
            .values(oi=125_000)
        )
    with TestClient(create_app()) as client:
        client.headers["X-API-Key"] = API_TOKEN
        body = {"symbol": "NSE:INFY", "interval": "day", "bars": 5, "include_candles": True,
                "to_date": last.isoformat(), "calculators": [{"id": "bar_anatomy"}]}  # fmt: skip
        data = client.post("/api/v1/analyze", json=body).json()
        candles = data["candles"]
        assert candles[-1]["oi"] == 125_000 and candles[0]["oi"] is None
        assert data["results"]["bar_anatomy"]["output"]["latest"]["ts"].startswith(str(last))

        scan = client.get(
            "/api/v1/analysis/scan-by-symbol",
            params={"symbol": "NSE:INFY", "interval": "day", "include_candles": "true",
                    "from_date": (last - timedelta(days=10)).isoformat(),
                    "to_date": last.isoformat()},
        ).json()  # fmt: skip
        assert "oi" not in scan["candles"][-1]
