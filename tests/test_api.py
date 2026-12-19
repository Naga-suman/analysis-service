import asyncio
from datetime import date, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from app.config import get_settings
from app.data.candles import CandleReader
from app.data.gateway import GatewayClient
from app.data.history import HistoryLoader
from app.db import candles_1m, get_engine
from app.main import create_app
from app.timeframes import IST
from tests.conftest import API_TOKEN, TOKEN, minute_rows, run, seed


@pytest.fixture()
def client(db):
    with TestClient(create_app(), headers={"X-API-Key": API_TOKEN}) as c:
        yield c


def test_auth_is_required(client):
    assert client.get("/api/v1/calculators", headers={"X-API-Key": "bad"}).status_code == 401


def test_list_calculators(client):
    ids = {c["id"] for c in client.get("/api/v1/calculators").json()}
    assert {"indicators", "candlestick", "chart", "harmonic", "supertrend"} <= ids


def test_analyze_any_interval_with_warmup(client, db):
    seed(db)
    body = {
        "symbol": "NSE:INFY",
        "interval": "15minute",
        "bars": 10,
        "calculators": [{"id": "supertrend", "params": {"period": 5}}, {"id": "candlestick"}],
        "include_candles": True,
    }
    data = client.post("/api/v1/analyze", json=body).json()
    assert data["instrument_token"] == TOKEN and data["tradingsymbol"] == "INFY"
    assert data["candle_count"] == 10 + 15  # bars + supertrend warm-up (3 x period)
    assert data["results"]["supertrend"]["output"]["direction"] in (1, -1)
    assert isinstance(data["results"]["candlestick"]["output"], list)
    assert data["warnings"] == []
    stamps = [c["timestamp"] for c in data["candles"]]
    assert all(datetime.fromisoformat(s).minute in (0, 15, 30, 45) for s in stamps)


def test_bad_params_and_unknown_symbol(client, db):
    seed(db)
    bad = {"symbol": "INFY", "calculators": [{"id": "supertrend", "params": {"period": 0}}]}
    assert client.post("/api/v1/analyze", json=bad).status_code == 422
    unknown = {"symbol": "NSE:NOPE", "calculators": [{"id": "indicators"}]}
    resp = client.post("/api/v1/analyze", json=unknown)
    assert resp.status_code == 404 and "instruments/sync" in resp.json()["detail"]


def test_gateway_compatible_scan(client, db):
    seed(db)
    today = datetime.now(IST).date()
    resp = client.get(
        "/api/v1/analysis/scan-by-symbol",
        params={"symbol": "NSE:INFY", "interval": "day", "include_candles": "true",
                "from_date": (today - timedelta(days=59)).isoformat(),
                "to_date": today.isoformat()},
    )  # fmt: skip
    data = resp.json()
    assert resp.status_code == 200, data
    assert set(data) == {
        "instrument_token", "tradingsymbol", "exchange", "interval", "candle_count",
        "indicators", "candlestick_patterns", "chart_patterns", "harmonic_patterns", "candles",
    }  # fmt: skip
    assert "rsi" in data["indicators"] and data["exchange"] == "NSE"
    assert data["candle_count"] == len(data["candles"]) >= 59


def test_missing_history_is_requested_from_the_gateway(db):
    seed(db, cover=False)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, request.content))
        if request.method == "POST":
            return httpx.Response(200, json={"id": 7, "status": "PENDING"})
        return httpx.Response(200, json={"id": 7, "status": "DONE"})

    settings = get_settings()
    settings.backfill_wait_seconds = 5
    gateway = GatewayClient(
        settings,
        httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://gw/api/v1"),
    )
    loader = HistoryLoader(CandleReader(get_engine()), gateway, settings)
    hist = run(loader.load(TOKEN, "5minute", bars=20))
    assert [c[:2] for c in calls] == [
        ("POST", "/api/v1/market-data/backfill"), ("GET", "/api/v1/market-data/backfill/7"),
    ]  # fmt: skip
    assert b'"interval":"minute"' in calls[0][2] and len(hist.frame) == 20
    assert hist.warnings == []


def test_unreachable_gateway_still_answers_with_a_warning(db):
    seed(db, cover=False)

    def down(request):
        raise httpx.ConnectError("refused")

    settings = get_settings()
    gateway = GatewayClient(
        settings, httpx.AsyncClient(transport=httpx.MockTransport(down), base_url="http://gw")
    )
    loader = HistoryLoader(CandleReader(get_engine()), gateway, settings)
    hist = run(loader.load(TOKEN, "day", bars=10, now=datetime.now(IST)))
    assert len(hist.frame) == 10
    assert "Gateway unreachable" in hist.warnings[0]


def test_a_range_with_no_data_answers_empty_with_warnings(db):
    seed(db)
    loader = HistoryLoader(CandleReader(get_engine()), None, get_settings())
    hist = run(loader.load(TOKEN, "day", from_date=date(2000, 1, 1), to_date=date(2000, 2, 1)))
    assert hist.frame.empty
    assert hist.warnings == [
        "History is incomplete and no gateway is configured to fetch it.",
        "No candles stored for this range.",
    ]


def _today_loader(status="DONE"):
    """A loader whose gateway answers every backfill with ``status``, and its requests."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.content)
        return httpx.Response(200, json={"id": 9, "status": status})

    settings = get_settings()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://gw")
    return HistoryLoader(
        CandleReader(get_engine()), GatewayClient(settings, client), settings
    ), calls


MONDAY = datetime(2026, 12, 14, 10, 0, tzinfo=IST)


def test_todays_candles_are_downloaded_once_for_parallel_requests(db):
    seed(db, today=MONDAY.date(), days=3)  # nothing stored for today, as off the watchlist
    loader, calls = _today_loader()

    async def both():
        return await asyncio.gather(
            loader.load(TOKEN, "5minute", bars=5, now=MONDAY, fresh=True),
            loader.load(TOKEN, "day", bars=5, now=MONDAY, fresh=True),
        )

    run(both())
    today = [c for c in calls if b'"from_date":"2026-12-14","to_date":"2026-12-14"' in c]
    assert len(today) == 1 and b'"interval":"minute"' in today[0]


@pytest.mark.parametrize(
    ("now", "stored_minutes", "downloads"),
    [
        (MONDAY, 44, 0),  # live feed is up to date (09:15..09:58)
        (MONDAY, 10, 1),  # the feed stopped at 09:25
        (MONDAY.replace(hour=9, minute=16), 0, 0),  # the session has only just opened
        (MONDAY - timedelta(days=1), 0, 0),  # Sunday
    ],
)
def test_todays_candles_are_fetched_only_when_behind(db, now, stored_minutes, downloads):
    if stored_minutes:
        with db.begin() as conn:
            conn.execute(insert(candles_1m), minute_rows(TOKEN, now.date(), count=stored_minutes))
    loader, calls = _today_loader()
    warnings = []
    run(loader.ensure_today(TOKEN, now, warnings))
    assert len(calls) == downloads and warnings == []


def test_unfinished_download_of_today_is_reported(db):
    loader, _ = _today_loader(status="PENDING")  # e.g. no Kite login yet
    warnings = []
    run(loader.ensure_today(TOKEN, MONDAY, warnings))
    assert warnings == ["Today's candles may be behind: backfill job 9 is PENDING."]
