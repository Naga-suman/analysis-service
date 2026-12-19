# analysis-service

Technical analysis for the trading platform, split out of
[kite-connect-analysis](https://github.com/Naga-suman/kite-connect-analysis)
(the Kite gateway) so heavy calculations get their own CPU and memory and new
techniques can be added without touching the gateway.

* **Any interval** from stored 1-minute and daily candles: `minute`, `3minute`,
  `5minute`, `10minute`, `15minute`, `30minute`, `60minute`, `day`, `week`, `month`.
* **Pluggable calculators**: one class per technique, discovered automatically.
* **On demand** (`POST /api/v1/analyze`) and **live** (`/api/v1/ws/live`):
  results are pushed when each bar closes, or every minute.
* **Drop-in replacement** for the gateway's `/analysis/scan-by-symbol` and
  `/analysis/scan/{token}` (same parameters, same response).

## How it gets data

It never calls Kite. The gateway is the only holder of the Kite session and its
3-requests-per-second historical quota; it fills a shared candle store in
PostgreSQL that this service reads.

```
 kite-connect-analysis (gateway)                       analysis-service (this repo)
 ┌───────────────────────────────┐   candles_1m     ┌──────────────────────────────┐
 │ backfill worker  (Kite hist.) ├──► candles_1d ──►│ HistoryLoader ─► resample    │
 │ live feed (Kite WebSocket)    │   coverage       │      │             │         │
 │                               │                  │      ▼             ▼         │
 │ POST /market-data/backfill ◄──┼── missing days ──┤ gap fill    calculators      │
 │                               │                  │                 (processes)  │
 │ NOTIFY candles_1m  ───────────┼── new minute ───►│ LiveEngine ─► /ws/live       │
 └───────────────────────────────┘                  └──────────────────────────────┘
```

1. **Range.** The requested window (`bars`, or `from_date`/`to_date`) plus the
   largest **warm-up** of the requested calculators (a 200-period SMA needs 200
   earlier bars), converted to calendar days.
2. **Coverage.** `candle_coverage` says which dates the gateway has fully
   downloaded. If finished sessions are missing, the service calls the
   gateway's `POST /market-data/backfill` at a priority above the gateway's own
   bulk work and waits up to `BACKFILL_WAIT_SECONDS`. If the gateway is down or
   slow, it answers with what is stored and says so in `warnings`.
3. **Read and resample.** Intraday intervals are built from 1-minute candles,
   aligned to the 09:15 open as Kite's are (the 60-minute bars are 09:15,
   10:15, ... 15:15). `week`/`month` come from daily candles. During the
   session, day/week/month include today's forming bar built from today's
   1-minute candles.
4. **Live.** The gateway writes each closed 1-minute candle and sends
   `NOTIFY candles_1m {"ts", "tokens"}`. This service LISTENs on one
   connection, appends the new candle to an in-memory buffer per instrument
   and re-runs the subscriptions whose bar just closed (`on: "close"`) or all
   of them (`on: "minute"`). After a dropped connection it reconnects and
   catches up from the database.

## Run it

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
# settings come from the shared ..\.env: DB_*, SERVICE_API_KEY, KITE_API_URL
.venv\Scripts\uvicorn app.main:app --port 8002
```

Docs at http://127.0.0.1:8002/docs. The gateway must be running for gap
filling (live analysis only needs the database).

The candle store fills up once the gateway has a Kite login and a watchlist:
in the gateway, `POST /api/v1/instruments/sync?exchange=NSE`, then
`POST /api/v1/market-data/watchlist {"symbols": ["NSE:INFY", ...]}`.

## API (all need `X-API-Key`)

| Method and path | What it does |
|---|---|
| `GET /api/v1/calculators` | Every calculator with its params' JSON schema |
| `POST /api/v1/analyze` | Run chosen calculators on one instrument and interval |
| `POST /api/v1/dow/confirm` | Dow Theory trend of 2 to 5 averages and whether they confirm each other |
| `POST /api/v1/futures/summary` | Run calculators on one underlying's futures contracts combined; price by open interest, nearest/next contract or constant forward |
| `POST /api/v1/intermarket` | Relative strength against a benchmark and correlations with lead/lag (Murphy ch. 17) |
| `POST /api/v1/breadth` | Advance-decline, McClellan, new highs/lows, Arms index over a universe (Murphy ch. 18) |
| `GET /api/v1/analysis/scan-by-symbol` | Gateway-compatible scan (indicators + 3 pattern families) |
| `GET /api/v1/analysis/scan/{token}` | Gateway-compatible scan by token |
| `GET /api/v1/live/status` | Listener and subscription status |
| `WS /api/v1/ws/live?api_key=...` | Live subscriptions (below) |

```json
POST /api/v1/analyze
{
  "symbol": "NSE:INFY",
  "interval": "15minute",
  "bars": 100,
  "calculators": [
    {"id": "indicators", "params": {"sma_periods": [20, 50]}},
    {"id": "supertrend", "params": {"period": 10, "multiplier": 3, "tail": 5}}
  ]
}
```

The response has `results` keyed by calculator id (each with `version`,
the validated `params`, `output` or `error`, `elapsed_ms`), `candle_count`,
`last_bar`, `last_bar_complete` and `warnings`. One failing calculator does
not fail the others. With `"include_candles": true` it also returns the candles,
each with `oi` (open interest; `null` for cash stocks and indices). The
gateway-compatible scan returns candles without `oi`, as the gateway did.

Run `data_quality` alongside other calculators to catch impossible bars,
unadjusted splits or bonuses and missing sessions before trusting their output.

### Futures: contracts combined

A single NSE futures contract's open interest drains into its expiry as
positions roll to the next month, which open-interest rules would misread as
liquidation. `futures/summary` takes the contracts of one underlying, sums
their volume and open interest per bar, takes the price from the contract with
the most open interest (back-adjusted at each handover unless `"adjust": false`)
and runs the calculators on that series, e.g. `open_interest` and
`volume_analysis`. The response lists each handover (`leaders`, with the
premium of the new contract) and the contracts used. Only stored candles are
used: contracts the gateway has not stored, such as long-expired ones, cannot
be summed.

```json
POST /api/v1/futures/summary
{
  "symbols": ["NFO:NIFTY24DECFUT", "NFO:NIFTY25JANFUT", "NFO:NIFTY25FEBFUT"],
  "interval": "day",
  "bars": 120,
  "calculators": [{"id": "open_interest"}, {"id": "volume_analysis"}]
}
```

### Live

```json
→ {"action": "subscribe", "id": "infy-5m", "symbol": "NSE:INFY", "interval": "5minute",
   "calculators": [{"id": "supertrend"}], "on": "close", "bars": 250}
← {"type": "subscribed", "id": "infy-5m"}
← {"type": "result", "id": "infy-5m", "trigger": "snapshot", "bar_time": "...", "results": {...}}
← {"type": "result", "id": "infy-5m", "trigger": "close", "bar_closed": true, ...}   every 5 minutes
→ {"action": "unsubscribe", "id": "infy-5m"}        {"action": "list"}
```

## Adding a calculator

Create a module in `app/calculators/builtin/` (or anywhere, see plugins):

```python
from pydantic import BaseModel, Field
from app.calculators import Calculator, register

class Params(BaseModel):
    period: int = Field(default=20, ge=2)

@register
class Momentum(Calculator[Params]):
    id = "momentum"            # stable, unique
    version = "1"              # bump when output changes for the same input
    title = "Momentum"
    kind = "indicator"         # indicator | pattern | signal | other
    Params = Params

    def warmup(self, p): return p.period          # bars needed before output is valid
    def min_bars(self, p): return p.period + 1    # fewer than this -> error result
    def compute(self, frame, p):                  # pure: no I/O, no clock
        return {"value": float(frame["close"].iloc[-1] - frame["close"].iloc[-1 - p.period])}
```

`frame` has `open, high, low, close, volume, oi` indexed by bar open time
(IST), oldest first. Return anything JSON-serialisable. It then appears in
`GET /calculators`, works in `/analyze` and live subscriptions, on every
interval.

**Plugins outside this repo:** list modules in `ANALYSIS_PLUGINS`
(`my_calcs.momentum,my_calcs.ml_model`), or ship a package that declares the
entry-point group `analysis_service.calculators`.

**Heavy work:** set `ANALYSIS_WORKERS` (e.g. CPU cores - 1). Calculators then
run in worker processes, so they use several cores and never block the API.
Each worker loads the registry, plugins included.

## Configuration

All services read one shared file, `../.env` (names: `.env.example`). Key settings: `DB_*` / `DATABASE_URL` (the gateway's
database, **session pooler or direct connection, port 5432**: LISTEN does not
work through a transaction pooler), `KITE_API_URL` (the gateway),
`SERVICE_API_KEY` (the key all services share), `BACKFILL_WAIT_SECONDS`, `ANALYSIS_WORKERS`,
`ANALYSIS_PLUGINS`, `MAX_BARS`, `LIVE_ENABLED`.

### Database access

This service only reads `candles_1m`, `candles_1d`, `candle_coverage` and
`instruments`. A read-only role is safer than the gateway's credentials:

```sql
CREATE ROLE analysis_ro LOGIN PASSWORD '<strong password>';
GRANT USAGE ON SCHEMA public TO analysis_ro;
GRANT SELECT ON candles_1m, candles_1d, candle_coverage, instruments TO analysis_ro;
```

On Supabase's pooler the user name becomes `analysis_ro.<project-ref>`.

## Clients

`ai-trade-decision-service` gets all its analysis here. During market hours
`/analyze` and the scans first fetch today's candles for a stock that has none
or is behind, e.g. one that is not on the gateway's watchlist (at most one
download per stock per minute). If that fails the answer has a `warnings`
entry, and the AI service refuses old candles.

Watchlist stocks answer fastest. Others are fetched on first use (one Kite
request per 60 days of minutes). Open interest needs the gateway's NFO
instruments to be synced.

The UI still uses the gateway's own `/analysis/scan-by-symbol`; the same path
here gives the same response.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check app tests
```

Tests use SQLite and a mocked gateway; no database server or Kite login.

## Layout

| Path | What |
|---|---|
| `app/calculators/` | Contract (`base.py`), registry and plugin loading, built-ins |
| `app/data/` | Candle reader, resampling, gateway client, history loader (gap filling) |
| `app/engine/` | Executor (threads or processes), on-demand analysis, live engine |
| `app/api/` | HTTP routes and the live WebSocket |
| `app/timeframes.py` | Intervals, session times, history sizing, bar-close detection |
| `app/db.py` | Engine and the gateway's tables (read-only) |
