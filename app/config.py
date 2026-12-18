"""Settings, from environment variables and an the shared ``../.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# One .env for every service, in the folder that contains them all.
SHARED_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=SHARED_ENV_FILE, env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    app_name: str = "analysis_service"
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"
    service_api_key: str | None = Field(
        default=None,
        description="Required in X-API-Key (or ?api_key= on WebSockets). Unset = refuse all.",
    )

    # --- PostgreSQL: the same database the gateway writes candles to ---
    database_url: str | None = None
    db_host: str = ""
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = "postgres"
    db_user: str = ""
    db_password: str = ""
    db_ssl_mode: Literal["disable", "prefer", "require", "verify-ca", "verify-full"] = "require"
    db_ssl_root_cert: str | None = None
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=5, ge=0)
    db_pool_recycle_seconds: int = Field(default=1800, ge=0)
    db_connect_timeout_seconds: int = Field(default=10, ge=1)
    db_use_pgbouncer: bool = Field(
        default=False, description="True only for a transaction pooler (port 6543)."
    )

    # --- Gateway (kite-connect-analysis): asked to backfill missing history ---
    # Authenticated with service_api_key, which all services share.
    kite_api_url: str = Field(default="http://localhost:8001", description="Without /api/v1.")
    gateway_timeout_seconds: float = Field(default=30.0, gt=0)
    backfill_wait_seconds: float = Field(
        default=120.0,
        ge=0,
        description="How long a request waits for a backfill before answering with what is stored.",
    )

    # --- Compute ---
    analysis_workers: int = Field(
        default=0,
        ge=0,
        description="Worker processes for calculators. 0 = threads in this process.",
    )
    analysis_plugins: str = Field(
        default="",
        description="Extra calculator modules to import, comma-separated (e.g. my_calcs.momentum).",
    )
    max_bars: int = Field(default=20_000, ge=10, description="Most bars one request may analyse.")

    # --- Live analysis ---
    live_enabled: bool = Field(
        default=True, description="LISTEN for new candles and push results to subscribers."
    )
    live_max_subscriptions: int = Field(default=500, ge=1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
