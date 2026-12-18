"""Client for the gateway's backfill API (``/api/v1/market-data``)."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

import httpx

from app.config import Settings
from app.errors import GatewayError
from app.logging_setup import get_logger

logger = get_logger(__name__)

TERMINAL = ("DONE", "FAILED")
#: Above the gateway's own bulk (0) and reconcile (5) work.
ON_DEMAND_PRIORITY = 20


class GatewayClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        headers = {"X-API-Key": settings.service_api_key} if settings.service_api_key else {}
        self._client = client or httpx.AsyncClient(
            base_url=settings.kite_api_url.rstrip("/") + "/api/v1",
            headers=headers,
            timeout=settings.gateway_timeout_seconds + 65,  # covers ?wait=60
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            resp = await self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise GatewayError(f"Gateway unreachable: {exc.__class__.__name__}: {exc}") from exc
        if resp.status_code >= 400:
            raise GatewayError(f"{method} {path} -> {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    async def backfill(
        self, token: int, interval: str, from_date: date, to_date: date, *, wait: float
    ) -> dict[str, Any]:
        """Queue a backfill and wait up to ``wait`` seconds for it to finish."""
        job = await self._call(
            "POST",
            "/market-data/backfill",
            json={
                "instrument_token": token,
                "interval": interval,
                "from_date": from_date.isoformat(),
                "to_date": to_date.isoformat(),
                "priority": ON_DEMAND_PRIORITY,
            },
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait
        while job.get("status") not in TERMINAL:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            job = await self._call(
                "GET", f"/market-data/backfill/{job['id']}", params={"wait": min(remaining, 60)}
            )
        return job
