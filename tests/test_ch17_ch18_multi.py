"""Murphy chapters 17 and 18: intermarket, relative strength, breadth, equivolume."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from app.calculators.builtin.ch17_intermarket import IntermarketParams, intermarket
from app.calculators.builtin.ch18_breadth import BreadthParams, breadth
from app.db import candle_coverage, candles_1d, instruments
from app.main import create_app
from tests.conftest import API_TOKEN
from tests.test_ch04_trend import output

N = 400
IDX = pd.bdate_range(end=date.today() - timedelta(days=1), periods=N, tz="Asia/Kolkata")


def bars(close, volume=None, seed=0):
    r = np.random.default_rng(seed)
    op = np.r_[close[0], close[:-1]]
    vol = volume if volume is not None else r.uniform(1e5, 2e5, len(close))
    return pd.DataFrame(
        {"open": op, "high": np.maximum(op, close) * 1.004, "low": np.minimum(op, close) * 0.996,
         "close": close, "volume": vol, "oi": np.nan}, index=IDX[-len(close):],
    )  # fmt: skip


def market(seed=0):
    r = np.random.default_rng(seed)
    m = r.normal(0, 0.01, N)
    return m, r


def test_relative_strength_ranks_and_spots_a_turn():
    m, r = market()
    bench = 100 * np.exp(np.cumsum(m))
    strong = 100 * np.exp(np.cumsum(m + 0.002 + r.normal(0, 0.003, N)))
    weak = 100 * np.exp(np.cumsum(m - 0.002 + r.normal(0, 0.003, N)))
    turn = np.r_[np.full(N - 15, -0.003), np.full(15, 0.01)]
    turning = 100 * np.exp(np.cumsum(m + turn))
    frames = {"IDX": bars(bench), "S": bars(strong), "W": bars(weak), "T": bars(turning)}
    out = intermarket(frames, "IDX", IntermarketParams())
    rs = out["relative_strength"]
    assert rs["ranking"][0] == "S" and rs["ranking"][-1] == "W"
    assert rs["symbols"]["S"]["above_ma"] and not rs["symbols"]["W"]["above_ma"]
    assert out["rotate_into"] == ["T"]


def test_correlation_lead_and_decoupling():
    m, r = market(1)
    a = 100 * np.exp(np.cumsum(m))
    lagged = np.r_[0, 0, 0, m[:-3]]  # B repeats A three bars later
    b = 100 * np.exp(np.cumsum(lagged + r.normal(0, 0.003, N)))
    split = np.r_[m[: N - 60], -m[N - 60 :]]  # C moves with A, then against it
    c = 100 * np.exp(np.cumsum(split + r.normal(0, 0.003, N)))
    out = intermarket({"A": bars(a), "B": bars(b), "C": bars(c)}, None, IntermarketParams())
    pairs = {tuple(x["pair"]): x for x in out["correlations"]}
    lead = pairs[("A", "B")]["lead"]
    assert lead["leader"] == "A" and lead["bars"] == 3 and lead["beyond_noise"]
    ac = pairs[("A", "C")]
    assert ac["recent"] < -0.5 and ac["decoupled"] is True
    assert "relative_strength" not in out


def universe(drift, k=40, seed=2):
    m, r = market(seed)
    return {
        f"S{i}": bars(100 * np.exp(np.cumsum(0.6 * m + drift + r.normal(0, 0.01, N))), seed=i)
        for i in range(k)
    }


def test_breadth_in_a_rising_market():
    out = breadth(universe(0.004), None, BreadthParams())
    assert out["ad_line"]["value"] > 0 and out["ad_line"]["change"]["60"] > 0
    assert out["mcclellan"]["summation"] > 0
    assert out["highs_lows"]["new_highs_avg"] > out["highs_lows"]["new_lows_avg"]
    assert out["volume"]["up_avg"] > out["volume"]["down_avg"]
    assert out["arms"]["average"] is not None
    assert "divergence" not in out and out["warnings"]


def test_breadth_divergence_when_the_index_rises_without_the_troops():
    m, r = market(3)
    rising = 100 * np.exp(np.cumsum(np.full(N, 0.003) + r.normal(0, 0.003, N)))
    out = breadth(universe(-0.002, seed=3), bars(rising), BreadthParams())
    assert out["divergence"]["daily"]["bearish"] is True


def test_mcclellan_and_arms_by_hand():
    # Three stocks, one bar each way: check the counts and the Arms index.
    close = {"A": [10, 11, 12], "B": [10, 9, 10], "C": [10, 10, 9]}
    vol = {"A": [1, 300, 100], "B": [1, 100, 50], "C": [1, 50, 400]}
    frames = {s: bars(np.array(c, float), np.array(vol[s], float)) for s, c in close.items()}
    out = breadth(frames, None, BreadthParams(high_low_bars=20))
    latest = out["latest"]
    assert (latest["advances"], latest["declines"]) == (2, 1)
    assert out["arms"]["latest"] == pytest.approx((2 / 1) / (150 / 400))
    assert out["recent"][-2]["net"] == 0  # bar 1: A up, B down, C unchanged


def test_equivolume_wide_breakout():
    close = np.r_[np.full(40, 100.0) + np.sin(np.arange(40)), 106.0]
    vol = np.r_[np.full(40, 1000.0), 3000.0]
    out = output("equivolume", {}, bars(close, vol))
    sig = out["signals"][-1]
    assert sig["type"] == "breakout_up" and sig["wide_box_confirms"] is True
    assert out["width"] == pytest.approx(3000 / 1100)


def store(engine, rows):
    with engine.begin() as conn:
        for token, (symbol, frame) in enumerate(rows.items(), start=1):
            exch, name = symbol.split(":")
            conn.execute(insert(instruments), [{"instrument_token": token, "tradingsymbol": name,
                                               "exchange": exch, "is_active": True}])  # fmt: skip
            conn.execute(
                insert(candles_1d),
                [{"instrument_token": token, "trade_date": ts.date(), "open": r.open,
                  "high": r.high, "low": r.low, "close": r.close, "volume": int(r.volume),
                  "oi": None}
                 for ts, r in frame.iterrows()],
            )  # fmt: skip
            conn.execute(
                insert(candle_coverage),
                [{"instrument_token": token, "interval": "day", "from_date": date(2000, 1, 1),
                  "to_date": date.today() + timedelta(days=1)}],
            )  # fmt: skip


def test_endpoints(db):
    stocks = {f"NSE:S{i}": f for i, f in enumerate(universe(0.002, k=12).values())}
    m, _ = market(2)
    stocks["NSE:IDX"] = bars(100 * np.exp(np.cumsum(m)))
    store(db, stocks)
    with TestClient(create_app(), headers={"X-API-Key": API_TOKEN}) as client:
        body = {"symbols": ["NSE:IDX", "NSE:S0", "NSE:S1"], "benchmark": "NSE:IDX", "bars": 200}
        reply = client.post("/api/v1/intermarket", json=body)
        assert reply.status_code == 200, reply.text
        assert set(reply.json()["output"]["relative_strength"]["ranking"]) == {"NSE:S0", "NSE:S1"}
        bad = {**body, "benchmark": "NSE:S9"}
        assert client.post("/api/v1/intermarket", json=bad).status_code == 422
        uni = [f"NSE:S{i}" for i in range(12)] + ["NSE:NOPE"]
        reply = client.post(
            "/api/v1/breadth", json={"symbols": uni, "index": "NSE:IDX", "bars": 200}
        )
        assert reply.status_code == 200, reply.text
        out = reply.json()
        assert out["symbols_missing"] == ["NSE:NOPE"] and len(out["symbols_used"]) == 12
        assert "divergence" in out["output"]
