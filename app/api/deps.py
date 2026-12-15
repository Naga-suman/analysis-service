"""Auth and access to the services built at start-up (``app.state.services``)."""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, Request, status

from app.config import get_settings


def check_api_key(provided: str | None) -> None:
    """Fail closed: no ``API_AUTH_TOKEN`` configured means every call is refused."""
    expected = get_settings().api_auth_token
    if not expected:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "API_AUTH_TOKEN is not configured."
        )
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key.")


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    check_api_key(x_api_key)


def services(request: Request):
    return request.app.state.services
