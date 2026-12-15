"""``/ws/live``: subscribe to calculators that re-run as new candles arrive.

Client -> server (JSON):
    {"action": "subscribe", "id": "infy5", "symbol": "NSE:INFY", "interval": "5minute",
     "calculators": [{"id": "indicators"}, {"id": "supertrend", "params": {"tail": 3}}],
     "on": "close", "bars": 250}
    {"action": "unsubscribe", "id": "infy5"}
    {"action": "list"}

Server -> client:
    {"type": "subscribed", "id": ...}
    {"type": "result", "id": ..., "trigger": "snapshot|close|minute|catch_up",
     "bar_time": ..., "bar_closed": ..., "results": {...}}
    {"type": "warning" | "error", ...}
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from pydantic import ValidationError

from app.api.deps import check_api_key
from app.errors import AnalysisServiceError
from app.logging_setup import get_logger
from app.schemas import LiveSubscribe

logger = get_logger(__name__)
router = APIRouter()

OUTBOX_SIZE = 1000


@router.websocket("/ws/live")
async def live(websocket: WebSocket, api_key: str | None = Query(default=None)) -> None:
    try:
        check_api_key(api_key or websocket.headers.get("x-api-key"))
    except HTTPException as exc:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=str(exc.detail))
        return
    await websocket.accept()
    engine = websocket.app.state.services.live
    outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=OUTBOX_SIZE)

    async def send(message: dict[str, Any]) -> None:
        if outbox.full():  # a slow client loses its oldest updates, not the server
            outbox.get_nowait()
        outbox.put_nowait(message)

    async def pump() -> None:
        while True:
            await websocket.send_json(await outbox.get())

    pump_task = asyncio.create_task(pump())
    try:
        while True:
            msg = await websocket.receive_json()
            action = msg.get("action") if isinstance(msg, dict) else None
            try:
                if action == "subscribe":
                    sub_msg = LiveSubscribe.model_validate(msg)
                    engine.unsubscribe(websocket, sub_msg.id)
                    await send({"type": "subscribed", "id": sub_msg.id})
                    await engine.subscribe(websocket, sub_msg, send)
                elif action == "unsubscribe":
                    removed = engine.unsubscribe(websocket, str(msg.get("id")))
                    await send({"type": "unsubscribed", "id": msg.get("id"), "removed": removed})
                elif action == "list":
                    subs = [s.describe() for s in engine.subscriptions_of(websocket)]
                    await send({"type": "subscriptions", "items": subs})
                else:
                    await send({"type": "error", "message": f"unknown action {action!r}"})
            except ValidationError as exc:
                await send({"type": "error", "id": msg.get("id"), "message": exc.errors()})
            except AnalysisServiceError as exc:
                engine.unsubscribe(websocket, str(msg.get("id")))
                await send({"type": "error", "id": msg.get("id"), "message": exc.message})
    except WebSocketDisconnect:
        pass
    finally:
        engine.drop_client(websocket)
        pump_task.cancel()
