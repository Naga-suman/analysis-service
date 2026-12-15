from datetime import datetime, time, timedelta

from fastapi.testclient import TestClient
from sqlalchemy import insert

from app.config import get_settings
from app.data.candles import CandleReader
from app.data.history import HistoryLoader
from app.db import candles_1m, get_engine
from app.engine.analyze import AnalysisService
from app.engine.executor import CalculatorExecutor
from app.engine.live import LiveEngine
from app.main import create_app
from app.schemas import LiveSubscribe
from app.timeframes import IST
from tests.conftest import API_TOKEN, TOKEN, minute_rows, run, seed


def make_engine():
    settings = get_settings()
    reader = CandleReader(get_engine())
    history = HistoryLoader(reader, None, settings)
    analysis = AnalysisService(reader, history, CalculatorExecutor(0), settings.max_bars)
    return LiveEngine(settings, reader, history, analysis)


def test_results_are_pushed_when_a_bar_closes(db):
    today = datetime.now(IST).date()
    seed(db, today=today + timedelta(days=1))  # sessions up to and including today
    last = datetime.combine(today, time(15, 29), tzinfo=IST)
    sent = []

    async def send(msg):
        sent.append(msg)

    async def go():
        live = make_engine()
        client = object()
        sub = LiveSubscribe(
            id="s1", symbol="NSE:INFY", interval="15minute", bars=20,
            calculators=[{"id": "supertrend", "params": {"period": 5}}],
        )  # fmt: skip
        await live.subscribe(client, sub, send)
        every = LiveSubscribe(
            id="s2", symbol="NSE:INFY", interval="day", on="minute", bars=30,
            calculators=[{"id": "indicators", "params": {"sma_periods": [5]}}],
        )  # fmt: skip
        await live.subscribe(client, every, send)
        assert [m["trigger"] for m in sent] == ["snapshot", "snapshot"]
        assert sent[0]["results"]["supertrend"]["output"]["direction"] in (1, -1)
        assert sent[0]["bar_time"] == datetime.combine(today, time(15, 15), tzinfo=IST).isoformat()

        # Two new minutes arrive the next morning (written by the gateway, then NOTIFY).
        nxt = today + timedelta(days=1)
        with db.begin() as conn:
            conn.execute(insert(candles_1m), minute_rows(TOKEN, nxt, count=15, base=500))
        sent.clear()
        await live.on_candles(datetime.combine(nxt, time(9, 28), tzinfo=IST), [TOKEN])
        assert [(m["id"], m["bar_closed"]) for m in sent] == [("s2", False)]  # not a 15m close
        sent.clear()
        await live.on_candles(datetime.combine(nxt, time(9, 29), tzinfo=IST), [TOKEN])
        by_id = {m["id"]: m for m in sent}
        assert by_id["s1"]["bar_closed"] and by_id["s1"]["trigger"] == "close"
        assert by_id["s1"]["bar_time"] == datetime.combine(nxt, time(9, 15), tzinfo=IST).isoformat()
        # the day subscription sees today's forming daily bar
        assert by_id["s2"]["bar_time"].startswith(nxt.isoformat())
        assert live.status()["subscriptions"] == 2

        live.drop_client(client)
        assert live.status()["subscriptions"] == 0 and not live.buffers
        assert last  # silence linters

    run(go())


def test_websocket_subscribe_and_unsubscribe(db):
    seed(db)
    with TestClient(create_app()) as client:
        with client.websocket_connect(f"/api/v1/ws/live?api_key={API_TOKEN}") as ws:
            ws.send_json(
                {"action": "subscribe", "id": "a", "symbol": "INFY", "interval": "5minute",
                 "calculators": [{"id": "indicators"}]}
            )  # fmt: skip
            assert ws.receive_json() == {"type": "subscribed", "id": "a"}
            result = ws.receive_json()
            assert result["type"] == "result" and result["trigger"] == "snapshot"
            assert "rsi" in result["results"]["indicators"]["output"]
            ws.send_json({"action": "list"})
            assert ws.receive_json()["items"][0]["id"] == "a"
            ws.send_json({"action": "subscribe", "id": "b", "symbol": "NSE:NOPE",
                          "calculators": [{"id": "indicators"}]})  # fmt: skip
            assert ws.receive_json()["type"] == "subscribed"
            err = ws.receive_json()
            assert err["type"] == "error" and err["id"] == "b"
            ws.send_json({"action": "unsubscribe", "id": "a"})
            assert ws.receive_json()["removed"] is True


def test_websocket_rejects_a_bad_key(db):
    with TestClient(create_app()) as client:
        try:
            with client.websocket_connect("/api/v1/ws/live?api_key=nope") as ws:
                ws.receive_json()
        except Exception as exc:  # starlette raises WebSocketDisconnect
            assert "1008" in repr(exc) or getattr(exc, "code", None) == 1008
