"""One series from several futures contracts of an underlying (Murphy ch. 7, p. 159).

Murphy reads volume and open interest as totals over all delivery months, while
the price comes from one contract. NSE futures expire monthly and each contract's
open interest drains into its expiry as positions roll to the next month; on a
single contract that looks like liquidation every month. Summing the contracts
removes it.

* volume and open interest: summed over the contracts with a bar at that time;
* price: from the leading contract, the one with the most open interest (most
  volume when there is none). The lead only moves forward: once a contract has
  handed over it does not lead again;
* at each handover the next contract usually trades at a premium (cost of
  carry). With ``adjust`` the earlier prices are multiplied by the ratio of the
  two contracts' closes on that bar, so the series has no artificial jump at
  rollovers (the usual back-adjusted continuous contract). Volume and open
  interest are never adjusted.

Other ways to choose the price (Murphy appendix D):

* ``roll="nearest"``: the nearest contract (the one ending first) leads and is
  rolled ``roll_bars`` before its last bar, since nobody trades a contract into
  its final days; ``offset`` 1 or 2 takes the next or the one after (Next-1,
  Next-2). A contract's last stored bar stands for its expiry, so a contract
  still trading is never rolled early.
* :func:`constant_forward`: the price a constant time ahead, on the straight
  line through the nearest two contracts' prices at their expiries (fig. D.1).
  Needs the expiry dates. No rollover jumps, so nothing to adjust.

Pure: no I/O, the caller loads the frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

PRICES = ["open", "high", "low", "close"]


@dataclass
class Combined:
    frame: pd.DataFrame
    leaders: list[dict] = field(default_factory=list)  # each handover: ts, symbol, spread_pct
    warnings: list[str] = field(default_factory=list)


def combine_contracts(
    frames: dict[str, pd.DataFrame], adjust: bool = True, *, roll: str = "open_interest",
    roll_bars: int = 0, offset: int = 0,
) -> Combined:  # fmt: skip
    """Combine contract frames (columns open, high, low, close, volume, oi) keyed by symbol."""
    frames = {s: f for s, f in frames.items() if not f.empty}
    warnings: list[str] = []
    if not frames:
        return Combined(pd.DataFrame(columns=[*PRICES, "volume", "oi"]), [], ["No candles stored."])
    index = sorted(set().union(*(f.index for f in frames.values())))
    index = pd.DatetimeIndex(index)
    symbols = list(frames)
    wide = {s: f.reindex(index) for s, f in frames.items()}
    present = np.column_stack([wide[s]["close"].notna().to_numpy() for s in symbols])
    oi = np.column_stack([wide[s]["oi"].to_numpy(dtype=float) for s in symbols])
    volume = np.column_stack([wide[s]["volume"].to_numpy(dtype=float) for s in symbols])
    has_oi = bool(np.isfinite(oi).any())
    if not has_oi:
        warnings.append("No contract has open interest: the lead follows volume.")
    weight = np.where(present, np.nan_to_num(oi if has_oi else volume, nan=-1.0), -np.inf)

    # A contract missing bars inside its own life (not before listing or after expiry).
    for k, s in enumerate(symbols):
        alive = np.flatnonzero(present[:, k])
        gaps = int((~present[alive[0] : alive[-1] + 1, k]).sum())
        if gaps:
            warnings.append(f"{s}: {gaps} bars missing within its trading life.")

    closes = np.column_stack([wide[s]["close"].to_numpy(dtype=float) for s in symbols])

    def ratio(a: int, b: int, i: int) -> float | None:
        """Close of ``a`` over close of ``b`` on the latest bar up to ``i`` both traded."""
        both = np.flatnonzero(present[: i + 1, a] & present[: i + 1, b])
        return float(closes[both[-1], a] / closes[both[-1], b]) if both.size else None

    # The lead moves forward only: a contract hands over when another has more open
    # interest, or once it has traded its last bar.
    last = [int(np.flatnonzero(present[:, k])[-1]) for k in range(len(symbols))]
    leader = np.empty(len(index), dtype=int)
    done: set[int] = set()
    current = -1
    if roll == "nearest":
        first = [int(np.flatnonzero(present[:, k])[0]) for k in range(len(symbols))]
        order = sorted(range(len(symbols)), key=lambda k: (last[k], first[k]))
        end = len(index) - 1
        # A contract that has stopped trading is rolled ``roll_bars`` before its last bar.
        until = [last[k] - roll_bars if last[k] < end else end for k in range(len(symbols))]
        for i in range(len(index)):
            live = [k for k in order if until[k] >= i and first[k] <= i]
            pick = live[min(offset, len(live) - 1)] if live else order[-1]
            leader[i] = pick
        if offset and any(len([k for k in order if until[k] >= i]) <= offset for i in (0, end)):
            warnings.append(
                f"Fewer than {offset + 1} contracts on some bars: the furthest stands in."
            )
    for i in range(len(index) if roll != "nearest" else 0):
        if current >= 0 and i > last[current]:
            done.add(current)
            current = -1
        open_ = np.array([k not in done for k in range(len(symbols))])
        best = int(np.argmax(np.where(open_, weight[i], -np.inf)))
        if current < 0:
            current = best
        elif present[i, current] and best != current and weight[i, best] > weight[i, current]:
            done.add(current)
            current = best
        leader[i] = current

    columns = {
        c: np.column_stack([wide[s][c].to_numpy(dtype=float) for s in symbols]) for c in PRICES
    }
    prices = np.full((len(index), len(PRICES)), np.nan)
    for i, k in enumerate(leader):
        if present[i, k]:
            prices[i] = [columns[c][i, k] for c in PRICES]
            continue
        # The leader has no bar here (a gap in its data): stand in with the contract trading
        # with most open interest, scaled to the leader's level.
        # Without an earlier bar both traded there is no fair scale: the bar is left out.
        for j in sorted(np.flatnonzero(present[i]), key=lambda j: -weight[i, j]):
            scale = ratio(k, int(j), i)
            if scale is not None:
                prices[i] = [columns[c][i, j] * scale for c in PRICES]
                warnings.append(
                    f"{index[i].date()}: {symbols[k]} has no bar; {symbols[j]} stands in."
                )
                break
        else:
            warnings.append(f"{index[i].date()}: {symbols[k]} has no bar and nothing can stand in.")

    factor = np.ones(len(index))
    leaders = []
    for i in range(len(index)):
        if i and leader[i] == leader[i - 1]:
            continue
        old = int(leader[i - 1]) if i else None
        spread = None
        if old is not None:
            step = ratio(int(leader[i]), old, i)
            if step is not None:
                spread = float((step - 1) * 100)
                if adjust:
                    factor[:i] *= step
            else:
                warnings.append(
                    f"{symbols[old]} and {symbols[leader[i]]} never traded on the same bar: "
                    "prices before the handover are not adjusted."
                )
        leaders.append({"ts": index[i], "symbol": symbols[leader[i]], "spread_pct": spread})
    prices *= factor[:, None]

    keep = ~np.isnan(prices[:, 3])
    frame = pd.DataFrame(prices, index=index, columns=PRICES)
    frame["volume"] = np.nansum(np.where(present, volume, np.nan), axis=1)
    total_oi = np.nansum(np.where(present, oi, np.nan), axis=1)
    frame["oi"] = total_oi if has_oi else np.nan
    frame = frame[keep]
    frame.index.name = next(iter(frames.values())).index.name
    return Combined(frame, leaders, warnings)


def constant_forward(
    frames: dict[str, pd.DataFrame], expiries: dict[str, date], days: int
) -> Combined:
    """Each bar's price ``days`` calendar days ahead, read off the line through the two
    nearest unexpired contracts' prices at their expiries (extrapolated if beyond)."""
    frames = {s: f for s, f in frames.items() if not f.empty}
    missing = sorted(set(frames) - set(expiries))
    if missing:
        raise ValueError(f"no expiry for {missing}")
    index = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
    symbols = sorted(frames, key=lambda s: expiries[s])
    wide = {s: frames[s].reindex(index) for s in symbols}
    exp = np.array([pd.Timestamp(expiries[s]).toordinal() for s in symbols], dtype=float)
    out = np.full((len(index), len(PRICES)), np.nan)
    warnings: list[str] = []
    for i, ts in enumerate(index):
        today = ts.toordinal()
        near = [k for k, s in enumerate(symbols)
                if exp[k] >= today and not np.isnan(wide[s]["close"].iloc[i])][:2]  # fmt: skip
        if len(near) < 2:
            continue
        a, b = near
        w = (today + days - exp[a]) / (exp[b] - exp[a])
        pa = wide[symbols[a]][PRICES].iloc[i].to_numpy(dtype=float)
        pb = wide[symbols[b]][PRICES].iloc[i].to_numpy(dtype=float)
        out[i] = pa + w * (pb - pa)
    keep = ~np.isnan(out[:, 3])
    if not keep.any():
        warnings.append("No bar had two unexpired contracts trading.")
    frame = pd.DataFrame(out, index=index, columns=PRICES)
    vol = np.column_stack([wide[s]["volume"].to_numpy(dtype=float) for s in symbols])
    oi = np.column_stack([wide[s]["oi"].to_numpy(dtype=float) for s in symbols])
    frame["volume"] = np.nansum(vol, axis=1)
    frame["oi"] = np.nansum(oi, axis=1) if np.isfinite(oi).any() else np.nan
    return Combined(frame[keep], [], warnings)
