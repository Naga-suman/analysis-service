"""Murphy chapter 12: candle patterns."""

import numpy as np
import pandas as pd

from app.engine.executor import run_calculator
from tests.test_ch04_trend import output


def lead_in(direction: int, n: int = 25, start: float = 100.0):
    """Steady small candles (body 0.5) moving ``direction`` 0.5 a bar."""
    rows, p = [], start
    for _ in range(n):
        o, c = p, p + 0.5 * direction
        rows.append((o, max(o, c) + 0.1, min(o, c) - 0.1, c))
        p = c
    return rows


def candles(rows):
    o, h, l, c = (np.array(x, dtype=float) for x in zip(*rows, strict=True))  # noqa: E741
    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": 1000.0, "oi": np.nan},
        index=pd.date_range("2024-01-01", periods=len(rows), freq="B", tz="Asia/Kolkata"),
    )


def found(rows, **params):
    out = output("candle_patterns", {"max_patterns": 200, **params}, candles(rows))
    return out, {e["pattern"]: e for e in out["patterns"] if e["bars_ago"] == 0}


def test_hammer_in_a_downtrend_not_hanging_man():
    rows = lead_in(-1)
    L = rows[-1][3]
    rows.append((L - 0.4, L - 0.18, L - 1.4, L - 0.2))
    out, last = found(rows)
    assert "hammer" in last and "hanging_man" not in last
    e = last["hammer"]
    assert e["direction"] == 1 and e["confirmed"] is None
    assert e["filtered"] is True  # stochastic %D deep in its presignal area


def test_same_shape_after_an_uptrend_is_a_hanging_man():
    rows = lead_in(1)
    L = rows[-1][3]
    rows.append((L + 0.6, L + 0.82, L - 0.4, L + 0.8))
    _, last = found(rows)
    assert "hanging_man" in last and "hammer" not in last


def test_bullish_engulfing_and_three_outside_up():
    rows = lead_in(-1)
    L = rows[-1][3]
    rows += [(L, L + 0.1, L - 0.7, L - 0.6), (L - 0.8, L + 0.4, L - 0.9, L + 0.3)]
    _, last = found(rows)
    assert "engulfing_bullish" in last
    rows.append((L + 0.3, L + 1.0, L + 0.2, L + 0.9))
    _, last = found(rows)
    assert "three_outside_up" in last


def test_morning_star():
    rows = lead_in(-1)
    L = rows[-1][3]
    rows += [(L, L + 0.05, L - 1.05, L - 1.0),
             (L - 1.3, L - 1.15, L - 1.4, L - 1.2),
             (L - 1.1, L - 0.25, L - 1.15, L - 0.3)]  # fmt: skip
    _, last = found(rows)
    assert "morning_star" in last and last["morning_star"]["bars"] == 3


def test_kicking_bullish():
    rows = lead_in(-1)
    L = rows[-1][3]
    rows += [(L, L, L - 1.0, L - 1.0), (L + 0.2, L + 1.2, L + 0.2, L + 1.2)]
    _, last = found(rows)
    assert "kicking_bullish" in last


def test_dark_cloud_cover_and_piercing_line():
    up = lead_in(1)
    L = up[-1][3]
    up += [(L, L + 1.05, L - 0.05, L + 1.0), (L + 1.3, L + 1.35, L + 0.3, L + 0.4)]
    _, last = found(up)
    assert "dark_cloud_cover" in last
    dn = lead_in(-1)
    L = dn[-1][3]
    dn += [(L, L + 0.05, L - 1.05, L - 1.0), (L - 1.3, L - 0.3, L - 1.35, L - 0.4)]
    _, last = found(dn)
    assert "piercing_line" in last


def test_rising_three_methods_in_an_uptrend():
    rows = lead_in(1)
    L = rows[-1][3]
    rows += [(L, L + 1.6, L - 0.05, L + 1.5),
             (L + 1.3, L + 1.4, L + 1.0, L + 1.1),
             (L + 1.1, L + 1.2, L + 0.8, L + 0.9),
             (L + 0.9, L + 1.0, L + 0.6, L + 0.7),
             (L + 0.8, L + 2.4, L + 0.75, L + 2.3)]  # fmt: skip
    _, last = found(rows)
    assert "rising_three_methods" in last
    assert last["rising_three_methods"]["kind"] == "continuation"
    assert last["rising_three_methods"]["filtered"] is None


def test_reversal_pattern_against_the_trend_is_not_reported():
    rows = lead_in(1)  # uptrend: a bullish engulfing cannot exist here
    L = rows[-1][3]
    rows += [(L, L + 0.1, L - 0.7, L - 0.6), (L - 0.8, L + 0.4, L - 0.9, L + 0.3)]
    _, last = found(rows)
    assert "engulfing_bullish" not in last


def test_only_filtered_and_confirmation():
    rows = lead_in(-1)
    L = rows[-1][3]
    rows += [(L - 0.4, L - 0.18, L - 1.4, L - 0.2), (L - 0.1, L + 0.5, L - 0.2, L + 0.4)]
    out = output("candle_patterns", {"only_filtered": True}, candles(rows))
    ham = [e for e in out["patterns"] if e["pattern"] == "hammer"]
    assert ham and ham[0]["confirmed"] is True
    assert all(e["filtered"] for e in out["patterns"])


def test_latest_candle_anatomy():
    rows = lead_in(-1)
    L = rows[-1][3]
    rows.append((L, L + 0.01, L - 1.0, L + 0.005))
    out, _ = found(rows)
    assert out["latest_candle"]["kind"] == "dragonfly_doji"
    rows[-1] = (L, L + 1.0, L - 0.01, L + 0.005)
    out, _ = found(rows)
    assert out["latest_candle"]["kind"] == "gravestone_doji"


def test_filter_none():
    rows = lead_in(-1)
    L = rows[-1][3]
    rows.append((L - 0.4, L - 0.18, L - 1.4, L - 0.2))
    out = run_calculator("candle_patterns", {"filter": "none"}, candles(rows))["output"]
    assert all(e["filtered"] is None for e in out["patterns"])
