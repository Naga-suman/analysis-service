"""Murphy, appendix C: The Essentials of Building a Trading System (pp. 493-503,
by F. Schutzman).

* ``four_percent_model``: the example system of figure C.1 (Ned Davis, from
  Zweig): on weekly closes, buy when the close rises 4% from the lowest close
  since the last sell, sell when it falls 4% from the highest close since the
  last buy. Always in the market.
* ``system_test``: steps 4 and 5 of the five-step plan for any calculator
  here that lists trades. It reports the statistics of p. 500 (profit factor,
  average trade, maximum drawdown, plus the rest of the performance summary
  of figure C.3), and the robustness the author requires before trusting a
  result (p. 498): neighbouring parameter sets should also work, and so
  should different periods. Costs are factored in at the end, as he does.

Returns are per unit, in percent, added (not compounded). Drawdown is on the
equity of closed trades: the intraday drawdown of figure C.3 would be larger.
"""

from __future__ import annotations

import itertools
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import get_registry, register
from app.data.resample import resample


class FourPercentParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    percent: float = Field(default=4.0, gt=0, le=50)
    weekly: bool = Field(default=True, description="Use weekly closes (the model's design).")
    long_only: bool = False
    max_signals: int = Field(default=20, ge=1, le=1000)


@register
class FourPercentModel(Calculator[FourPercentParams]):
    id = "four_percent_model"
    title = "Zweig's 4% model (Murphy appendix C)"
    description = (
        "Weekly closes: long when the close is 4% above the lowest close since the last sell, "
        "short (or out) when 4% below the highest close since the last buy. Trades and state."
    )
    kind = "signal"
    Params = FourPercentParams

    def warmup(self, p: FourPercentParams) -> int:
        return 5000

    def min_bars(self, p: FourPercentParams) -> int:
        return 2

    def compute(self, frame: pd.DataFrame, p: FourPercentParams) -> dict[str, Any]:
        f = resample(frame, "week") if p.weekly else frame
        c = f["close"].to_numpy(dtype=float)
        k = p.percent / 100
        trend, lc, hc = 0, c[0], c[0]
        held, entry, entry_i = 0, 0.0, 0
        trades, signals = [], []
        for i in range(1, len(c)):
            new = trend
            if trend <= 0 and (c[i] - lc) / lc >= k:
                new = 1
            elif trend >= 0 and (hc - c[i]) / hc >= k:
                new = -1
            if new != trend:
                trend = new
                lc = hc = c[i]
                signals.append({"ts": _stamp(f, i), "direction": new, "close": float(c[i])})
                if held:
                    trades.append({"direction": held, "entry_ts": _stamp(f, entry_i),
                                   "exit_ts": _stamp(f, i),
                                   "return_pct": float((c[i] / entry - 1) * 100 * held),
                                   })  # fmt: skip
                    held = 0
                if new > 0 or not p.long_only:
                    held, entry, entry_i = new, float(c[i]), i
            lc, hc = min(lc, c[i]), max(hc, c[i])
        rets = [t["return_pct"] for t in trades]
        out = {
            "trend": trend,
            "position": held,
            "buy_above": float(lc * (1 + k)) if trend <= 0 else None,
            "sell_below": float(hc * (1 - k)) if trend >= 0 else None,
            "open_return_pct": _num((c[-1] / entry - 1) * 100 * held) if held else None,
            "trades": len(trades),
            "total_return_pct": float(np.sum(rets)) if rets else 0.0,
            "signals": signals[-p.max_signals :],
            "recent_trades": trades[-p.max_signals :],
        }
        if p.weekly:
            out["note"] = "the latest week may be incomplete: its close is the latest day's"
        return out


SYSTEMS = ("four_percent_model", "weekly_rule", "parabolic_sar", "keltner_channels")


class SystemTestParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system: Literal["four_percent_model", "weekly_rule", "parabolic_sar", "keltner_channels"]
    params: dict[str, Any] = Field(default_factory=dict)
    vary: dict[str, list[Any]] = Field(
        default_factory=dict, description="Neighbouring values per parameter (at most 60 sets)."
    )
    periods: int = Field(default=3, ge=1, le=10, description="Equal parts of history tested apart.")
    cost_pct: float = Field(default=0.0, ge=0, le=5, description="Round-trip cost per trade, %.")


def performance(
    trades: list[dict[str, Any]], bars_held: list[int], cost_pct: float = 0.0
) -> dict[str, Any]:
    """The performance summary of figure C.3, per unit, in percent."""
    r = np.array([t["return_pct"] - cost_pct for t in trades], dtype=float)
    if not len(r):
        return {"trades": 0}
    win, loss = r[r > 0], r[r <= 0]
    equity = np.cumsum(r)
    peak = np.maximum.accumulate(np.r_[0, equity])[1:]
    held = np.array(bars_held, dtype=float)

    def run(mask):
        best = cur = 0
        for m in mask:
            cur = cur + 1 if m else 0
            best = max(best, cur)
        return best

    gross_loss = -loss.sum()
    return {
        "trades": len(r), "net_pct": float(r.sum()),
        "gross_profit_pct": float(win.sum()), "gross_loss_pct": float(-gross_loss),
        "percent_profitable": float(len(win) / len(r) * 100),
        "winners": len(win), "losers": len(loss),
        "largest_win_pct": float(r.max()), "largest_loss_pct": float(r.min()),
        "avg_win_pct": _num(win.mean()) if len(win) else None,
        "avg_loss_pct": _num(loss.mean()) if len(loss) else None,
        "win_loss_ratio": _num(win.mean() / -loss.mean())
        if len(win) and len(loss) and loss.mean() < 0 else None,
        "avg_trade_pct": float(r.mean()),
        "max_consecutive_winners": run(r > 0), "max_consecutive_losers": run(r <= 0),
        "avg_bars_winners": _num(held[r > 0].mean()) if len(win) else None,
        "avg_bars_losers": _num(held[r <= 0].mean()) if len(loss) else None,
        "max_drawdown_pct": float((peak - equity).max()),
        "profit_factor": _num(win.sum() / gross_loss) if gross_loss > 0 else None,
    }  # fmt: skip


@register
class SystemTest(Calculator[SystemTestParams]):
    id = "system_test"
    title = "System test: performance summary and robustness (Murphy appendix C)"
    description = (
        "Runs a trading system here (4% model, weekly rule, parabolic, Keltner) over the history "
        "and reports profit factor, average trade, drawdown and the rest of the summary; then "
        "the same over neighbouring parameter sets and separate periods, with costs."
    )
    kind = "other"
    Params = SystemTestParams

    def warmup(self, p: SystemTestParams) -> int:
        return 5000

    def min_bars(self, p: SystemTestParams) -> int:
        return 60

    def _run(self, frame: pd.DataFrame, system: str, params: dict[str, Any]):
        calc = get_registry().get(system)
        base = {**params}
        fields = calc.Params.model_fields
        if "lookback" in fields:
            base["lookback"] = len(frame)
        for name in ("max_signals",):
            if name in fields:
                base[name] = 1000
        for _ in range(3):  # shrink what a field caps
            try:
                q = calc.parse_params(base)
                break
            except ValidationError as exc:
                bad = {e["loc"][0] for e in exc.errors()}
                if not bad & {"lookback", "max_signals"}:
                    raise
                for k in bad & {"lookback", "max_signals"}:
                    lim = next((e["ctx"].get("le") for e in exc.errors() if e["loc"][0] == k), None)
                    base[k] = lim if lim is not None else 200
        else:
            raise ValueError("could not fit lookback and max_signals")
        if len(frame) < calc.min_bars(q):
            return [], []
        out = calc.compute(frame, q)
        trades = out.get("recent_trades", [])
        if out.get("trades", 0) > len(trades):
            raise ValueError(f"{system} listed only {len(trades)} of {out['trades']} trades")
        pos = {ts: i for i, ts in enumerate(frame.index.map(lambda t: t.isoformat()))}
        held = [pos.get(t["exit_ts"], 0) - pos.get(t["entry_ts"], 0) for t in trades]
        return trades, held

    def compute(self, frame: pd.DataFrame, p: SystemTestParams) -> dict[str, Any]:
        trades, held = self._run(frame, p.system, p.params)
        out: dict[str, Any] = {"system": p.system, "params": p.params,
                               "performance": performance(trades, held, p.cost_pct)}  # fmt: skip
        if p.periods > 1:
            n = len(frame)
            edges = np.linspace(0, n, p.periods + 1).astype(int)
            parts = []
            for a, b in itertools.pairwise(edges):
                part = frame.iloc[a:b]
                t, h = self._run(part, p.system, p.params)
                perf = performance(t, h, p.cost_pct)
                parts.append({"from": _stamp(part, 0), "to": _stamp(part, len(part) - 1),
                              "trades": perf["trades"], "net_pct": perf.get("net_pct"),
                              "profit_factor": perf.get("profit_factor")})  # fmt: skip
            out["periods"] = parts
            out["periods_profitable_share"] = float(
                np.mean([(x["net_pct"] or 0) > 0 for x in parts])
            )
        if p.vary:
            keys = list(p.vary)
            combos = list(itertools.product(*(p.vary[k] for k in keys)))
            if len(combos) > 60:
                raise ValueError(f"{len(combos)} parameter sets; at most 60")
            sets = []
            for values in combos:
                q = {**p.params, **dict(zip(keys, values, strict=True))}
                t, h = self._run(frame, p.system, q)
                perf = performance(t, h, p.cost_pct)
                sets.append({"params": dict(zip(keys, values, strict=True)),
                             "trades": perf["trades"], "net_pct": perf.get("net_pct"),
                             "profit_factor": perf.get("profit_factor")})  # fmt: skip
            nets = [s["net_pct"] or 0 for s in sets]
            out["parameter_sets"] = sets
            out["parameter_sets_profitable_share"] = float(np.mean([x > 0 for x in nets]))
            out["parameter_sets_net_pct_median"] = float(np.median(nets))
        perf = out["performance"]
        pf = perf.get("profit_factor")
        out["checks"] = {
            # 2 or more for long-term traders (p. 501)
            "profit_factor_at_least_2": None if pf is None else pf >= 2,
            "avg_trade_covers_costs": None if not perf["trades"] else perf["avg_trade_pct"] > 0,
            "most_periods_profitable": None if p.periods < 2
            else out["periods_profitable_share"] > 0.5,
            "most_parameter_sets_profitable": None if not p.vary
            else out["parameter_sets_profitable_share"] > 0.5,
        }  # fmt: skip
        return out
