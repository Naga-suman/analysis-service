"""Murphy appendix D: nearest, next and constant forward continuous contracts."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.engine.futures import combine_contracts, constant_forward
from app.main import create_app
from tests.conftest import API_TOKEN
from tests.test_ch07_futures_summary import DAYS, FAR, NEAR, NEXT, store

FRAMES = {"NEAR": NEAR, "NEXT": NEXT, "FAR": FAR}


def test_nearest_rolls_before_the_last_bar():
    out = combine_contracts(FRAMES, adjust=False, roll="nearest", roll_bars=5)
    handovers = [(x["ts"], x["symbol"]) for x in out.leaders]
    assert handovers == [(DAYS[0], "NEAR"), (DAYS[46], "NEXT"), (DAYS[86], "FAR")]
    assert out.frame["close"].iloc[46] == pytest.approx(NEXT["close"].loc[DAYS[46]])


def test_next_contract():
    out = combine_contracts(FRAMES, adjust=False, roll="nearest", offset=1)
    symbols = [x["symbol"] for x in out.leaders]
    assert symbols[:2] == ["NEAR", "NEXT"]  # before NEXT lists, the nearest stands in
    assert out.frame["close"].iloc[30] == pytest.approx(NEXT["close"].loc[DAYS[30]])


def test_constant_forward_matches_the_line():
    # Two contracts: December at 88.25 expiring Dec 19, March at 87.75 expiring Mar 20.
    idx = pd.DatetimeIndex([pd.Timestamp("2023-12-01", tz="Asia/Kolkata")])
    bar = lambda px: pd.DataFrame(  # noqa: E731
        {"open": px, "high": px, "low": px, "close": px, "volume": 1.0, "oi": np.nan}, index=idx
    )
    exp = {"DEC": date(2023, 12, 19), "MAR": date(2024, 3, 20)}
    out = constant_forward({"DEC": bar(88.25), "MAR": bar(87.75)}, exp, 84)  # 12 weeks
    w = (date(2024, 2, 23) - exp["DEC"]).days / (exp["MAR"] - exp["DEC"]).days
    assert out.frame["close"].iloc[0] == pytest.approx(88.25 + w * (87.75 - 88.25))
    assert 87.75 < out.frame["close"].iloc[0] < 88.25


def test_constant_forward_needs_every_expiry():
    with pytest.raises(ValueError, match="no expiry"):
        constant_forward(FRAMES, {"NEAR": date(2024, 3, 11)}, 30)


def test_endpoint_roll_choices(db):
    store(db, 1, "NIFTY24JANFUT", NEAR)
    store(db, 2, "NIFTY24FEBFUT", NEXT)
    store(db, 3, "NIFTY24MARFUT", FAR)
    body = {
        "symbols": ["NFO:NIFTY24JANFUT", "NFO:NIFTY24FEBFUT", "NFO:NIFTY24MARFUT"],
        "from_date": "2024-01-01",
        "calculators": [{"id": "trend_regime"}],
    }
    expiries = {
        s: str(f.index[-1].date()) for s, f in zip(body["symbols"], (NEAR, NEXT, FAR), strict=True)
    }
    with TestClient(create_app(), headers={"X-API-Key": API_TOKEN}) as client:
        near = client.post(
            "/api/v1/futures/summary",
            json={**body, "roll": "nearest", "roll_bars_before_expiry": 5},
        )
        assert near.status_code == 200, near.text
        assert near.json()["leaders"][1]["timestamp"].startswith(str(DAYS[46].date()))
        fwd = client.post(
            "/api/v1/futures/summary",
            json={**body, "roll": "constant_forward", "expiries": expiries, "forward_days": 30},
        )
        assert fwd.status_code == 200, fwd.text
        assert fwd.json()["adjusted"] is False and fwd.json()["candle_count"] > 0
        bad = client.post("/api/v1/futures/summary", json={**body, "roll": "constant_forward"})
        assert bad.status_code == 422
