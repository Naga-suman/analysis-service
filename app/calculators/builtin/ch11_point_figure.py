"""Murphy, ch. 11: Point and Figure Charting (pp. 265-296): ``point_and_figure``.

A point and figure chart records price only: columns of X's while price rises,
O's while it falls, and a new column only after a reversal of ``reversal``
boxes. Built here the Chartcraft way from each bar's high and low (p. 278): in
an X column look at the high first and only if no new X can be added, at the
low for a reversal; mirror in an O column. With ``method="close"`` only the
close is used.

Boxes are a fixed price (``scale="fixed"``) or a percentage, i.e. a log chart
(Tower, p. 292). Left unset, the box is half the median daily range of the
history, so a 3 box reversal is about one and a half typical days.

Reported:

* signals (Fig. 11.9): a buy when an X column rises a box above the previous
  X column, a sell when an O column falls below the previous O column, with
  the formation they complete: double top, triple top (two equal tops broken),
  spread triple top, ascending triple top, rising bottoms;
* the 45 degree bullish support and bearish resistance lines (p. 282), and
  whether the latest signal agrees with the line in force;
* horizontal count (columns across the base x box x reversal, p. 286) and
  vertical count (first column off the low x reversal);
* trailing stop one box beyond the latest opposite column (p. 287), poles of
  ten boxes or more without a correction (p. 288);
* 10 and 20 column averages of the columns' mid prices (p. 294).

The 1 box intraday chart needs tick data; on bars it is only an approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.calculators.base import Calculator
from app.calculators.builtin.ch04_reversals_gaps import _num
from app.calculators.builtin.ch04_trend import _stamp
from app.calculators.registry import register

EPS = 1e-9


class PnFParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scale: Literal["percent", "fixed"] = "percent"
    box: float | None = Field(
        default=None, gt=0,
        description="Box: percent (percent) or price (fixed). None: half the median day range.",
    )  # fmt: skip
    reversal: int = Field(default=3, ge=1, le=10, description="Boxes for a new column (1, 3 or 5).")
    method: Literal["high_low", "close"] = "high_low"
    pole_boxes: int = Field(default=10, ge=3, le=100, description="A column this long is a pole.")
    max_base_columns: int = Field(default=30, ge=2, le=200)
    history: int = Field(default=750, ge=20, le=20_000, description="Bars used.")
    max_columns: int = Field(default=40, ge=1, le=1000, description="Columns returned.")
    max_signals: int = Field(default=15, ge=1, le=500)

    @model_validator(mode="after")
    def _check(self):
        if self.scale == "percent" and self.box is not None and self.box >= 50:
            raise ValueError("percent box must be below 50")
        return self


class Grid:
    """Box index <-> price, for fixed or percentage boxes."""

    def __init__(self, scale: str, box: float) -> None:
        self.scale, self.box = scale, box
        self.step = math.log1p(box / 100) if scale == "percent" else box

    def pos(self, price: float) -> float:
        return (math.log(price) if self.scale == "percent" else price) / self.step

    def up(self, price: float) -> int:
        """Highest box price reaches (X filled up to)."""
        return math.floor(self.pos(price) + EPS)

    def down(self, price: float) -> int:
        """Lowest box price reaches (O filled down to)."""
        return math.ceil(self.pos(price) - EPS)

    def price(self, k: float) -> float:
        return math.exp(k * self.step) if self.scale == "percent" else k * self.step


@dataclass
class Column:
    kind: int  # 1 X, -1 O
    top: int
    bottom: int
    start: int  # bar
    end: int
    boxes_bars: list[tuple[int, int]] = field(default_factory=list)  # (bar, new extreme)

    @property
    def boxes(self) -> int:
        return self.top - self.bottom + 1


def _auto_box(f: pd.DataFrame) -> float:
    high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    prev = np.r_[close[0], close[:-1]]
    tr = np.maximum(high, prev) - np.minimum(low, prev)
    pct = float(np.nanmedian(tr / close) * 100) / 2
    return max(0.1, round(pct / 0.05) * 0.05)


def build_columns(f: pd.DataFrame, grid: Grid, reversal: int, method: str) -> list[Column]:
    high, low, close = (f[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    if method == "close":
        high = low = close
    cols: list[Column] = []
    anchor_up = anchor_dn = None
    for i in range(len(f)):
        if not cols:
            # Start once price has moved ``reversal`` boxes from the first bar.
            if anchor_up is None:
                anchor_up, anchor_dn = grid.up(close[0]), grid.down(close[0])
            u, d = grid.up(high[i]), grid.down(low[i])
            if u >= anchor_dn + reversal:
                cols.append(Column(1, u, anchor_dn, i, i, [(i, u)]))
            elif d <= anchor_up - reversal:
                cols.append(Column(-1, anchor_up, d, i, i, [(i, d)]))
            continue
        c = cols[-1]
        if c.kind == 1:
            u = grid.up(high[i])
            if u > c.top:
                c.top, c.end = u, i
                c.boxes_bars.append((i, u))
                continue
            d = grid.down(low[i])
            if d <= c.top - reversal:
                cols.append(Column(-1, c.top - 1, d, i, i, [(i, d)]))
        else:
            d = grid.down(low[i])
            if d < c.bottom:
                c.bottom, c.end = d, i
                c.boxes_bars.append((i, d))
                continue
            u = grid.up(high[i])
            if u >= c.bottom + reversal:
                cols.append(Column(1, u, c.bottom + 1, i, i, [(i, u)]))
    return cols


@register
class PointAndFigure(Calculator[PnFParams]):
    id = "point_and_figure"
    title = "Point and figure: 3 box reversal, signals, 45 degree lines, counts (Murphy ch. 11)"
    description = (
        "Columns of X's and O's from highs and lows; buy and sell signals with their formation "
        "(double, triple, spread or ascending triple top/bottom), 45 degree support and "
        "resistance lines, horizontal and vertical price counts, trailing stops, poles and "
        "10/20 column averages."
    )
    kind = "signal"
    Params = PnFParams

    def warmup(self, p: PnFParams) -> int:
        return p.history

    def min_bars(self, p: PnFParams) -> int:
        return 2

    def compute(self, frame: pd.DataFrame, p: PnFParams) -> dict[str, Any]:
        f = frame.tail(p.history)
        box = p.box if p.box is not None else (_auto_box(f) if p.scale == "percent" else None)
        if box is None:
            # fixed scale without a box: a round fraction of the price
            box = float(10 ** math.floor(math.log10(f["close"].iloc[-1] / 100)))
        grid = Grid(p.scale, box)
        cols = build_columns(f, grid, p.reversal, p.method)
        out: dict[str, Any] = {
            "scale": p.scale,
            "box": box,
            "reversal": p.reversal,
            "columns_count": len(cols),
        }
        if len(cols) < 2:
            only = cols[0] if cols else None
            return out | {
                "status": "forming",  # no reversal yet: no signals possible
                "current_column": ("X" if only.kind == 1 else "O") if only else None,
                "pole": bool(only and only.boxes >= p.pole_boxes),
                "columns": [_col(f, grid, c) for c in cols],
            }

        signals = self._signals(f, grid, cols, p)
        lines = self._lines(cols)
        for s in signals:
            j = s.pop("_col")
            line = lines["before"][j]
            s["trend_line"] = line  # the 45 degree line in force before this column
            s["with_trend_line"] = line == s["direction"] if line else None
            s["breaks_trend_line"] = lines["broken"][j]
        last = cols[-1]
        prev_opp = cols[-2]
        if last.kind == 1:
            stop = grid.price(prev_opp.bottom - 1)
            reversal_at = grid.price(last.top - p.reversal)
        else:
            stop = grid.price(prev_opp.top + 1)
            reversal_at = grid.price(last.bottom + p.reversal)
        mids = np.array([(grid.price(c.top) + grid.price(c.bottom)) / 2 for c in cols])
        ma = {k: _num(mids[-k:].mean()) if len(mids) >= k else None for k in (10, 20)}
        last_signal = signals[-1] if signals else None
        out.update({
            "current_column": "X" if last.kind == 1 else "O",
            "position": last_signal["direction"] if last_signal else 0,
            "last_signal": last_signal,
            "trend_line": lines["current"],
            "trailing_stop": stop,
            "reversal_price": reversal_at,  # where the next column would start
            "pole": last.boxes >= p.pole_boxes,
            "column_average_10": ma[10],
            "column_average_20": ma[20],
            "averages_bullish": (ma[10] > ma[20]) if ma[10] and ma[20] else None,
            "signals": signals[-p.max_signals :],
            "columns": [_col(f, grid, c) for c in cols[-p.max_columns :]],
        })  # fmt: skip
        return out

    def _signals(self, f, grid: Grid, cols: list[Column], p: PnFParams) -> list[dict[str, Any]]:
        out = []
        for c_i in range(2, len(cols)):
            c, prev = cols[c_i], cols[c_i - 2]
            d = c.kind
            level = prev.top if d == 1 else prev.bottom
            hit = next(
                ((b, k) for b, k in c.boxes_bars if (k > level if d == 1 else k < level)), None
            )
            if hit is None:
                continue
            # Earlier columns of the same kind: equal tops make it a triple top, etc.
            same = [cols[j] for j in range(c_i - 2, -1, -2)]
            ext = [(s.top if d == 1 else s.bottom) for s in same]
            run = []
            for v in ext:
                if (v > level) if d == 1 else (v < level):
                    break
                run.append(v)
            opp = [cols[j] for j in range(c_i - 1, -1, -2)][:2]
            rising = len(opp) == 2 and (
                (opp[0].bottom > opp[1].bottom) if d == 1 else (opp[0].top < opp[1].top)
            )
            equal = sum(1 for v in run if v == level)
            stepped = len(run) >= 3 and all(
                (a > b) if d == 1 else (a < b) for a, b in zip(run, run[1:3], strict=False)
            )
            if equal >= 2:
                formation = "triple" if run[1] == level else "spread_triple"
            elif stepped and rising:
                # B-4: tops and bottoms both ascending (S-4 mirrored)
                formation = "ascending_triple" if d == 1 else "descending_triple"
            else:
                formation = "double"
            counts = self._counts(grid, cols, c_i, level, p)
            out.append({
                "_col": c_i, "ts": _stamp(f, hit[0]), "direction": d,
                "type": "buy" if d == 1 else "sell",
                "formation": formation + ("_top" if d == 1 else "_bottom"),
                "rising_bottoms" if d == 1 else "declining_tops": bool(rising),
                "breakout_price": grid.price(level + d), **counts,
            })  # fmt: skip
        return out

    @staticmethod
    def _counts(
        grid: Grid, cols: list[Column], c_i: int, level: int, p: PnFParams
    ) -> dict[str, Any]:
        """Horizontal count across the base; vertical from the first column off it."""
        d = cols[c_i].kind
        base = [cols[c_i]]
        for j in range(c_i - 1, max(-1, c_i - 1 - p.max_base_columns), -1):
            c = cols[j]
            if (c.top > level) if d == 1 else (c.bottom < level):
                break
            base.append(c)
        width = len(base)
        # The extreme of the base can sit in the column that ran into it, so include it.
        first_j = c_i - width + 1
        span = range(max(0, first_j - 1), c_i + 1)
        if d == 1:
            low_col = min((j for j in span if cols[j].kind == -1), key=lambda j: cols[j].bottom)
            floor = cols[low_col].bottom
            horizontal = grid.price(floor + width * p.reversal)
            first = cols[low_col + 1] if low_col + 1 < c_i else None
            vertical = grid.price(first.bottom + first.boxes * p.reversal) if first else None
        else:
            high_col = max((j for j in span if cols[j].kind == 1), key=lambda j: cols[j].top)
            ceil_ = cols[high_col].top
            horizontal = grid.price(ceil_ - width * p.reversal)
            first = cols[high_col + 1] if high_col + 1 < c_i else None
            vertical = grid.price(first.top - first.boxes * p.reversal) if first else None
        return {
            "base_columns": width,
            "horizontal_target": _num(horizontal),
            "vertical_target": _num(vertical) if vertical is not None else None,
        }

    @staticmethod
    def _lines(cols: list[Column]) -> dict[str, Any]:
        """45 degree lines: one box per column, from below the low or above the high.

        ``before[j]`` is the line in force when column j began; ``broken[j]`` says column
        j broke it (an X column through a bearish resistance line, or an O column
        through a bullish support line).
        """
        before: list[int] = [0] * len(cols)
        broken: list[bool] = [False] * len(cols)
        trend, j0, start = 0, 0, 0
        for j, c in enumerate(cols):
            before[j] = trend
            if trend == 1 and c.kind == -1 and c.bottom <= start + (j - j0):
                trend, broken[j] = 0, True
            elif trend == -1 and c.kind == 1 and c.top >= start - (j - j0):
                trend, broken[j] = 0, True
            if j >= 2 and (trend == 0 or broken[j]):
                # A new line from the latest extreme once a column breaks the previous one.
                prev = cols[j - 2]
                if c.kind == 1 and c.top > prev.top:
                    k = min(range(max(0, j - 10), j + 1), key=lambda m: cols[m].bottom)
                    trend, j0, start = 1, k, cols[k].bottom - 1
                elif c.kind == -1 and c.bottom < prev.bottom:
                    k = max(range(max(0, j - 10), j + 1), key=lambda m: cols[m].top)
                    trend, j0, start = -1, k, cols[k].top + 1
        line = None
        if trend:
            line = {
                "direction": trend,
                "from_column": j0,
                "box_now": start + trend * (len(cols) - 1 - j0),
            }
        return {"before": before, "broken": broken, "current": trend, "line": line}


def _col(f: pd.DataFrame, grid: Grid, c: Column) -> dict[str, Any]:
    return {
        "type": "X" if c.kind == 1 else "O",
        "top": grid.price(c.top),
        "bottom": grid.price(c.bottom),
        "boxes": c.boxes,
        "start_ts": _stamp(f, c.start),
        "end_ts": _stamp(f, c.end),
    }
