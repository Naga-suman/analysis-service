# Agent notes for analysis-service

## Environment
- Python 3.12 on Windows, virtualenv at `.venv/` (`.venv\Scripts\python`).
- Install: `.venv\Scripts\python -m pip install -r requirements-dev.txt`

## Verification
- Tests: `.venv\Scripts\python -m pytest -q` (SQLite + mocked gateway; no setup)
- Lint: `.venv\Scripts\python -m ruff check app tests` and `ruff format --check app tests`

## Rules
- Never call Kite from here. Missing history is requested from the gateway
  (`kite-connect-analysis`, `POST /api/v1/market-data/backfill`).
- Never write to the candle tables; they belong to the gateway's Flyway
  migrations. `app/db.py` mirrors their columns for queries only: keep it in
  step with the gateway's `db/migration/V*__*.sql`.
- Calculators are pure (no I/O, no clock) and declare `warmup`/`min_bars`.
  Bump `version` when output changes for the same input.
- `app/calculators/builtin/_*.py` are the gateway's analyzers carried over
  unchanged; prefer new calculators over editing them.
- The gateway-compatible routes (`/analysis/scan-by-symbol`, `/analysis/scan/{token}`)
  must keep the gateway's response shape (`ScanResponse`).

## Run
- `.venv\Scripts\uvicorn app.main:app --port 8001` (gateway on 8000).
