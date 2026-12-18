"""Murphy chapter 7, batch 3: futures contracts combined (``futures_summary``)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from app.db import candle_coverage, candles_1d, instruments
from app.engine.futures import combine_contracts
from app.main import create_app
from tests.conftest import API_TOKEN

DAYS = pd.date_range("2024-01-01", periods=120, freq="B", tz="Asia/Kolkata")
SPOT = 100 * np.exp(np.linspace(0, 0.2, len(DAYS)))  # a steady rise


TOTAL_OI = np.linspace(100_000, 150_000, len(DAYS))  # the market's open interest, all expiries
ROLL = 10  # bars before expiry over which positions move to the next contract


def share(listed: int, expiry: int, previous_expiry: int | None) -> np.ndarray:
    """A contract's part of the total: it takes over during the previous contract's roll and
    hands over during its own."""
    out = np.zeros(len(DAYS))
    out[listed : expiry + 1] = 1.0
    if previous_expiry is not None:  # still small until the previous contract rolls into it
        out[listed : previous_expiry + 1] = 0.02
        out[previous_expiry - ROLL + 1 : previous_expiry + 1] = np.linspace(0.1, 1.0, ROLL)
    out[expiry - ROLL + 1 : expiry + 1] = np.minimum(
        out[expiry - ROLL + 1 : expiry + 1], np.linspace(0.9, 0.02, ROLL)
    )
    return out


def contract(listed: int, expiry: int, premium: float, previous_expiry: int | None = None):
    """A contract trading from bar ``listed`` to ``expiry`` at a premium to spot."""
    days = DAYS[listed : expiry + 1]
    oi = (TOTAL_OI * share(listed, expiry, previous_expiry))[listed : expiry + 1]
    close = SPOT[listed : expiry + 1] * (1 + premium)
    return pd.DataFrame(
        {
            "open": close, "high": close * 1.005, "low": close * 0.995, "close": close,
            "volume": np.round(oi / 10), "oi": np.round(oi),
        },
        index=days,
    )  # fmt: skip


NEAR = contract(0, 50, 0.0)
NEXT = contract(20, 90, 0.005, previous_expiry=50)
FAR = contract(60, 119, 0.01, previous_expiry=90)


def test_open_interest_is_summed_and_rolls_without_a_collapse():
    out = combine_contracts({"NEAR": NEAR, "NEXT": NEXT, "FAR": FAR})
    frame = out.frame
    assert len(frame) == len(DAYS)
    at = DAYS[45]  # inside NEAR's roll: its open interest drains, NEXT's builds
    assert frame.loc[at, "oi"] == pytest.approx(NEAR.loc[at, "oi"] + NEXT.loc[at, "oi"])
    assert frame.loc[at, "volume"] == pytest.approx(NEAR.loc[at, "volume"] + NEXT.loc[at, "volume"])
    # The single contract loses most of its open interest into expiry; the total does not.
    assert NEAR["oi"].iloc[-1] / NEAR["oi"].iloc[-10] < 0.1
    assert frame["oi"].iloc[50] / frame["oi"].iloc[40] > 0.9


def test_price_follows_the_contract_with_most_open_interest():
    out = combine_contracts({"NEAR": NEAR, "NEXT": NEXT, "FAR": FAR}, adjust=False)
    names = [x["symbol"] for x in out.leaders]
    assert names == ["NEAR", "NEXT", "FAR"]
    handover = out.leaders[1]
    assert DAYS[40] < handover["ts"] <= DAYS[50]  # once NEAR drains below NEXT
    assert handover["spread_pct"] == pytest.approx(0.5, abs=0.01)
    i = DAYS.get_loc(handover["ts"])
    assert out.frame["close"].iloc[i] == pytest.approx(NEXT["close"].loc[handover["ts"]])
    assert out.frame["close"].iloc[i - 1] == pytest.approx(NEAR["close"].iloc[i - 1])


def test_back_adjusting_removes_the_jump_at_rollovers():
    raw = combine_contracts({"NEAR": NEAR, "NEXT": NEXT, "FAR": FAR}, adjust=False).frame
    adjusted = combine_contracts({"NEAR": NEAR, "NEXT": NEXT, "FAR": FAR}).frame
    steady = np.diff(np.log(SPOT)).max()
    assert np.diff(np.log(raw["close"])).max() > steady * 1.5  # the premium shows as a jump
    assert np.diff(np.log(adjusted["close"])).max() == pytest.approx(steady, rel=0.01)
    assert adjusted["close"].iloc[-1] == pytest.approx(raw["close"].iloc[-1])  # latest is real
    assert (adjusted["oi"] == raw["oi"]).all()  # volume and open interest are never adjusted


def test_the_lead_never_returns_to_an_earlier_contract():
    bumped = NEAR.copy()
    bumped.iloc[-1, bumped.columns.get_loc("oi")] = 10_000_000  # a stray print on expiry day
    out = combine_contracts({"NEAR": bumped, "NEXT": NEXT})
    assert [x["symbol"] for x in out.leaders] == ["NEAR", "NEXT"]


def test_missing_bars_within_a_contract_are_reported():
    holed = NEXT.drop(NEXT.index[5:8])  # three days NEAR traded
    out = combine_contracts({"NEAR": NEAR, "NEXT": holed})
    assert any("NEXT: 3 bars missing" in w for w in out.warnings)


def test_a_gap_in_the_leader_gets_a_stand_in_and_the_lead_stays():
    clean = combine_contracts({"NEAR": NEAR, "NEXT": NEXT, "FAR": FAR}).frame
    holed = NEXT.drop(NEXT.index[45:47])  # NEXT leads; FAR has traded alongside it for days
    out = combine_contracts({"NEAR": NEAR, "NEXT": holed, "FAR": FAR})
    assert [x["symbol"] for x in out.leaders] == ["NEAR", "NEXT", "FAR"]
    gap = NEXT.index[45]
    assert out.frame.loc[gap, "close"] == pytest.approx(clean.loc[gap, "close"], rel=1e-6)
    assert any("FAR stands in" in w for w in out.warnings)


def test_a_gap_with_no_fair_stand_in_is_left_out():
    holed = NEXT.drop(NEXT.index[40:42])  # FAR lists on the first of these days
    out = combine_contracts({"NEAR": NEAR, "NEXT": holed, "FAR": FAR})
    assert NEXT.index[40] not in out.frame.index
    assert out.frame["close"].notna().all()
    assert any("nothing can stand in" in w for w in out.warnings)


def test_open_interest_rules_are_clean_on_the_combined_series():
    from app.engine.executor import run_calculator

    params = {"swing_bars": 5, "rollover_bars": 10}
    single = run_calculator("open_interest", params, NEAR)["output"]
    assert single["rollover_suspected"] is True  # a lone contract drains into expiry
    combined = combine_contracts({"NEAR": NEAR, "NEXT": NEXT, "FAR": FAR}).frame.iloc[:51]
    out = run_calculator("open_interest", params, combined)["output"]
    assert out["rollover_suspected"] is False
    assert out["reading"]["reading"] == "new_longs"  # rising price, open interest building


def store(engine, token, symbol, frame):
    with engine.begin() as conn:
        conn.execute(
            insert(instruments),
            [
                {
                    "instrument_token": token,
                    "tradingsymbol": symbol,
                    "exchange": "NFO",
                    "is_active": True,
                }
            ],
        )
        conn.execute(
            insert(candles_1d),
            [
                {"instrument_token": token, "trade_date": ts.date(), "open": r.open, "high": r.high,
                 "low": r.low, "close": r.close, "volume": int(r.volume), "oi": int(r.oi)}
                for ts, r in frame.iterrows()
            ],
        )  # fmt: skip
        conn.execute(
            insert(candle_coverage),
            [{"instrument_token": token, "interval": "day",
              "from_date": date(2023, 1, 1), "to_date": date.today() + timedelta(days=1)}],
        )  # fmt: skip


def test_futures_summary_endpoint(db):
    store(db, 1, "NIFTY24JANFUT", NEAR)
    store(db, 2, "NIFTY24FEBFUT", NEXT)
    store(db, 3, "NIFTY24MARFUT", FAR)
    body = {
        "symbols": ["NFO:NIFTY24JANFUT", "NFO:NIFTY24FEBFUT", "NFO:NIFTY24MARFUT"],
        "from_date": "2024-01-01",
        "calculators": [{"id": "open_interest", "params": {"swing_bars": 5}}],
        "include_candles": True,
    }
    with TestClient(create_app(), headers={"X-API-Key": API_TOKEN}) as client:
        reply = client.post("/api/v1/futures/summary", json=body)
        assert reply.status_code == 200, reply.text
        out = reply.json()
        assert out["candle_count"] == len(DAYS) and out["adjusted"] is True
        assert [c["candle_count"] for c in out["contracts"]] == [len(NEAR), len(NEXT), len(FAR)]
        assert [h["symbol"] for h in out["leaders"]] == [
            "NFO:NIFTY24JANFUT", "NFO:NIFTY24FEBFUT", "NFO:NIFTY24MARFUT",
        ]  # fmt: skip
        assert out["results"]["open_interest"]["error"] is None
        assert out["candles"][45]["oi"] == pytest.approx(
            NEAR["oi"].iloc[45] + NEXT["oi"].iloc[25], rel=1e-6
        )
        same = {**body, "symbols": ["NFO:NIFTY24JANFUT", "NFO:NIFTY24JANFUT"]}
        assert client.post("/api/v1/futures/summary", json=same).status_code == 422
        missing = {**body, "symbols": ["NFO:NIFTY24JANFUT", "NFO:NOPE"]}
        assert client.post("/api/v1/futures/summary", json=missing).status_code == 404
