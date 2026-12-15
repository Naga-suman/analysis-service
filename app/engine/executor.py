"""Where calculators run.

``ANALYSIS_WORKERS=0`` runs them in threads of this process (fine for light
use and tests). ``ANALYSIS_WORKERS=N`` runs them in N worker processes, so
heavy calculators use several CPU cores and cannot stall the API's event loop;
each worker builds its own registry (built-ins + ``ANALYSIS_PLUGINS``).
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any

import pandas as pd

from app.calculators.registry import get_registry


def _init_worker(plugins: str) -> None:
    get_registry(plugins)


def run_calculator(calc_id: str, params: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    """Run one calculator; never raises (errors are part of the result)."""
    calc = get_registry().get(calc_id)
    started = time.perf_counter()
    out: dict[str, Any] = {"id": calc_id, "version": calc.version, "params": params}
    try:
        parsed = calc.parse_params(params)
        out["params"] = parsed.model_dump(mode="json")
        needed = calc.min_bars(parsed)
        if len(frame) < needed:
            raise ValueError(f"needs at least {needed} bars, got {len(frame)}")
        out["output"] = calc.compute(frame, parsed)
    except Exception as exc:  # noqa: BLE001 - reported per calculator
        out["error"] = f"{exc.__class__.__name__}: {exc}"
    out["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return out


class CalculatorExecutor:
    def __init__(self, workers: int = 0, plugins: str = "") -> None:
        self.workers = workers
        if workers > 0:
            self._pool: Executor = ProcessPoolExecutor(
                max_workers=workers, initializer=_init_worker, initargs=(plugins,)
            )
        else:
            self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="calc")

    async def run(
        self, calls: list[tuple[str, dict[str, Any]]], frame: pd.DataFrame
    ) -> list[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        futures = [
            loop.run_in_executor(self._pool, run_calculator, calc_id, params, frame)
            for calc_id, params in calls
        ]
        return list(await asyncio.gather(*futures))

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
