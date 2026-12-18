"""Murphy, ch. 17: Intermarket Analysis (pp. 413-431). Several instruments at once.

These are not registered calculators (a calculator sees one instrument):
``POST /api/v1/intermarket`` loads the symbols and calls :func:`intermarket`.

* relative strength (pp. 423-426): the ratio of each symbol to a benchmark.
  A rising ratio line means the symbol is outperforming. Trend tools on the
  ratio itself: its moving average, crosses of it ("just turning up" is the
  time to rotate in, p. 425), and a ratio at a new high (a relative strength
  breakout, fig. 17.10). Symbols are ranked for the top-down approach
  (p. 427): market, then sectors, then stocks within the strongest sectors.
* correlation (pp. 428-429): of returns between each pair, over the whole
  span and over a rolling window, and whether the latest window has
  decoupled from the usual relationship (fig. 17.11). Also which one leads:
  the lag at which past returns of one best match the other's.

The book's US links (bonds lead stocks; the dollar and commodities move
opposite) are not assumed: they are measured on whatever symbols are given.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.averages import crossings
from app.calculators.builtin.ch04_reversals_gaps import _num


class IntermarketParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lookbacks: list[int] = Field(
        default=[20, 60, 120], min_length=1, description="Bars for ratio change."
    )
    ratio_ma: int = Field(default=50, ge=2, le=500, description="Moving average of the ratio line.")
    turn_bars: int = Field(
        default=10, ge=1, le=200, description="A cross this recent is a fresh turn."
    )
    high_bars: int = Field(default=250, ge=10, le=2000, description="Window for a ratio new high.")
    corr_window: int = Field(default=60, ge=10, le=1000)
    max_lag: int = Field(default=5, ge=0, le=60, description="Bars of lead or lag to test.")
    decouple_by: float = Field(
        default=0.5, gt=0, le=2, description="Change in correlation that counts."
    )


def closes(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Closes on the bars all symbols share, with warnings for what was dropped."""
    table = pd.DataFrame({s: f["close"].astype(float) for s, f in frames.items()})
    full = table.dropna()
    warnings = []
    for s in table:
        lost = int(table[s].notna().sum() - len(full))
        if lost > 0:
            warnings.append(f"{s}: {lost} bars dropped where another symbol had none")
    return full, warnings


def _rs(ratio: pd.Series, p: IntermarketParams) -> dict[str, Any]:
    r = ratio.to_numpy()
    n = len(r)
    ma = ratio.rolling(p.ratio_ma).mean().to_numpy()
    out: dict[str, Any] = {"ratio": float(r[-1])}
    out["change_pct"] = {
        str(k): (_num((r[-1] / r[-1 - k] - 1) * 100) if n > k else None) for k in p.lookbacks
    }
    if np.isfinite(ma[-1]):
        cross = crossings(r, ma)
        last = cross[-1] if cross else None
        out |= {
            "above_ma": bool(r[-1] > ma[-1]),
            "ma_rising": bool(ma[-1] > ma[-2]) if np.isfinite(ma[-2]) else None,
            "last_cross": None
            if last is None
            else {"direction": last[1], "bars_ago": n - 1 - last[0]},
            "turning": None
            if last is None or n - 1 - last[0] > p.turn_bars
            else ("up" if last[1] > 0 else "down"),
        }
    window = r[-p.high_bars :]
    out["new_high"] = bool(len(window) > 1 and r[-1] >= window[:-1].max())
    out["new_low"] = bool(len(window) > 1 and r[-1] <= window[:-1].min())
    return out


def _lead(a: str, b: str, x: np.ndarray, y: np.ndarray, max_lag: int) -> dict[str, Any] | None:
    """Which of two return series moves first: the lag (bars) at which one's past best
    matches the other's present."""
    best = None
    for k in range(-max_lag, max_lag + 1):
        if k == 0:
            continue
        u, v = (x[:-k], y[k:]) if k > 0 else (x[-k:], y[:k])
        if len(u) < 10:
            continue
        c = float(np.corrcoef(u, v)[0, 1])
        if np.isfinite(c) and (best is None or abs(c) > abs(best[1])):
            best = (k, c)
    if best is None:
        return None
    # 95% band for no relation, widened for having picked the best of 2 * max_lag lags
    z = NormalDist().inv_cdf(1 - 0.025 / (2 * max_lag))
    noise = z / np.sqrt(len(x))
    return {
        "leader": a if best[0] > 0 else b, "bars": abs(best[0]), "correlation": best[1],
        "beyond_noise": bool(abs(best[1]) > noise),
    }  # fmt: skip


def intermarket(
    frames: dict[str, pd.DataFrame], benchmark: str | None, p: IntermarketParams
) -> dict[str, Any]:
    table, warnings = closes(frames)
    if len(table) < max(p.corr_window, 20) + 1:
        raise ValueError(f"only {len(table)} shared bars; need more than {max(p.corr_window, 20)}")
    rets = np.log(table).diff().dropna()
    out: dict[str, Any] = {
        "bars": len(table),
        "first_bar": table.index[0],
        "last_bar": table.index[-1],
    }

    if benchmark is not None:
        rs = {s: _rs(table[s] / table[benchmark], p) for s in table if s != benchmark}
        key = [str(k) for k in p.lookbacks]

        def score(v):
            xs = [v["change_pct"][k] for k in key if v["change_pct"][k] is not None]
            return float(np.mean(xs)) if xs else -np.inf

        ranked = sorted(rs, key=lambda s: score(rs[s]), reverse=True)
        out["relative_strength"] = {"benchmark": benchmark, "symbols": rs, "ranking": ranked}
        out["rotate_into"] = [s for s in ranked if rs[s].get("turning") == "up"]
        out["rotate_out_of"] = [s for s in ranked if rs[s].get("turning") == "down"]

    syms = list(table)
    pairs = []
    for i, a in enumerate(syms):
        for b in syms[i + 1 :]:
            x, y = rets[a].to_numpy(), rets[b].to_numpy()
            whole = float(np.corrcoef(x, y)[0, 1])
            roll = rets[a].rolling(p.corr_window).corr(rets[b]).dropna()
            now = float(roll.iloc[-1]) if len(roll) else None
            pairs.append({
                "pair": [a, b], "correlation": _num(whole),
                "recent": _num(now) if now is not None else None,
                "recent_percentile": _num((roll < now).mean()) if now is not None else None,
                "decoupled": bool(now is not None and abs(now - whole) >= p.decouple_by),
                "lead": _lead(a, b, x, y, p.max_lag) if p.max_lag else None,
            })  # fmt: skip
    out["correlations"] = pairs
    out["warnings"] = warnings
    return out
