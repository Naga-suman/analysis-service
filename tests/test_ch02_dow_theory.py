"""Murphy chapter 2: dow_theory and the two-average confirmation."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from app.calculators.builtin.ch02_dow_theory import DowTrend, confirm
from app.db import candles_1d, instruments
from app.engine.executor import run_calculator
from app.main import create_app
from app.timeframes import IST
from tests.conftest import API_TOKEN, seed

RISING = [100, 120, 110, 135, 122]  # rising peaks and troughs


def path(*points, leg=12):
    """Quiet bars, then straight swings through ``points`` (figures 2.3 and 2.4)."""
    quiet = points[0] * (1 + 0.002 * np.array([0, 1] * 15))
    legs = [np.linspace(a, b, leg + 1)[1:] for a, b in zip(points, points[1:], strict=False)]
    return np.concatenate([quiet, *legs])


def bars(close, volume=1.0):
    c = np.asarray(close, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(c), freq="D", tz=IST)
    return pd.DataFrame(
        {"open": c, "high": c, "low": c, "close": c, "volume": volume, "oi": np.nan}, index=idx
    )


def dow(close, volume=1.0, **params):
    res = run_calculator("dow_theory", {"secondary_bars": 10, **params}, bars(close, volume))
    assert "error" not in res, res
    json.dumps(res["output"], allow_nan=False)
    return res["output"]


def flip(points):
    return [10_000 / p for p in points]  # the same shape upside down


def kinds(out):
    return [(s["direction"], s["kind"]) for s in out["signals"]]


@pytest.mark.parametrize(("shape", "way"), [(list, 1), (flip, -1)])
class TestFigures:
    """Figures 2.3a/2.3b (tops) and, upside down, 2.4a/2.4b (bottoms)."""

    def test_rising_peaks_and_troughs_are_an_uptrend(self, shape, way):
        # It starts once two peaks and two troughs have risen: at the close above 135.
        assert kinds(dow(path(*shape(RISING)))) == []
        out = dow(path(*shape([*RISING, 150])))
        assert out["primary"]["trend"] == way and kinds(out) == [(way, "start")]
        out = dow(path(*shape([*RISING, 150, 136, 165])))
        assert kinds(out) == [(way, "start"), (way, "continuation")]
        assert out["primary"]["warning"] is None

    def test_failure_swing_reverses_at_s(self, shape, way):
        # A=150, B=136, C=144 (lower than A), then below B.
        points = [*RISING, 150, 136, 144, 128]
        out = dow(path(*shape(points)))
        assert out["primary"]["trend"] == -way
        assert kinds(out)[-1] == (-way, "failure_swing")
        assert out["signals"][-1]["level"] == pytest.approx(shape([136])[0])

    def test_nonfailure_swing_warns_at_s1_and_reverses_at_s2(self, shape, way):
        # A=150, B=136, C=160 (higher than A), D=126 breaks B: S1. E=140, F below D: S2.
        s1 = [*RISING, 150, 136, 160, 126]
        out = dow(path(*shape(s1)))
        assert out["primary"]["trend"] == way
        assert out["primary"]["warning"]["level"] == pytest.approx(shape([136])[0])
        early = dow(path(*shape(s1)), reversal_rule="early")
        assert early["primary"]["trend"] == -way
        assert kinds(early)[-1] == (-way, "nonfailure_swing")

        out = dow(path(*shape([*s1, 140, 115])))
        assert out["primary"]["trend"] == -way and out["primary"]["warning"] is None
        assert kinds(out)[-1] == (-way, "nonfailure_swing")
        assert out["signals"][-1]["level"] == pytest.approx(shape([126])[0])

    def test_new_high_cancels_the_warning(self, shape, way):
        out = dow(path(*shape([*RISING, 150, 136, 160, 126, 175])))
        assert out["primary"]["trend"] == way and out["primary"]["warning"] is None

    def test_a_normal_correction_does_not_end_the_trend(self, shape, way):
        out = dow(path(*shape([*RISING, 150, 136])))
        assert out["primary"]["trend"] == way and out["primary"]["warning"] is None


def test_correction_size_is_measured_on_the_last_move():
    out = dow(path(*RISING, 150, 136))["primary"]["correction"]
    assert out["retracement"] == pytest.approx(0.5)  # 122 -> 150 -> 136
    assert out["size"] == "normal" and out["half_level"] == pytest.approx(136)


def test_only_closes_count():
    frame = bars(path(*RISING, 150))
    base = run_calculator("dow_theory", {"secondary_bars": 10}, frame)["output"]
    frame["low"], frame["high"] = 1.0, 1e6
    assert run_calculator("dow_theory", {"secondary_bars": 10}, frame)["output"] == base


def test_signals_never_use_later_bars():
    close = 100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.012, 700)))
    full = DowTrend(close, 10, "confirmed").signals
    assert len(full) > 10
    for n in range(60, 700, 9):
        assert DowTrend(close[:n], 10, "confirmed").signals == [s for s in full if s.i < n]


def test_default_swings_last_as_long_as_the_book_says():
    rng = np.random.default_rng(4)
    for swing_bars, shortest, longest in ((30, 15, 63), (7, 2, 15)):
        lengths = []
        for _ in range(20):
            close = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, 2000)))
            lengths += list(np.diff([p.i for p in DowTrend(close, swing_bars, "confirmed").pivots]))
        assert shortest <= np.median(lengths) <= longest


def test_volume_confirms_but_never_decides():
    close = path(*RISING, 150)
    rising = np.diff(close, prepend=close[0]) > 0
    good = dow(close, np.where(rising, 200.0, 100.0))
    bad = dow(close, np.where(rising, 100.0, 200.0))
    index = dow(close, 0.0)
    assert [o["volume"]["confirms"] for o in (good, bad, index)] == [True, False, None]
    assert good["signals"] == bad["signals"] == index["signals"]


def test_flat_prices_and_bad_params():
    out = dow([100] * 120)
    assert out["primary"]["trend"] == 0 and out["signals"] == [] and out["timing"] is None
    assert "error" in run_calculator("dow_theory", {"minor_bars": 30}, bars([100] * 120))


def sig(day, direction, kind="start", level_day=1):
    return {
        "ts": f"2026-01-{day:02d}T00:00:00+05:30", "direction": direction, "kind": kind,
        "level_ts": f"2026-01-{level_day:02d}T00:00:00+05:30",
    }  # fmt: skip


def averages(**signals):
    return confirm({name: {"signals": s} for name, s in signals.items()})


def test_trend_needs_both_averages():
    assert averages(a=[sig(3, 1)], b=[])["status"] == "no_signal"
    both = averages(a=[sig(3, 1)], b=[sig(10, 1)])
    assert (both["status"], both["trend"], both["days_between_signals"]) == ("confirmed", 1, 7)
    assert both["since"] == sig(10, 1)["ts"]


def test_prior_trend_stands_while_they_diverge():
    up = [sig(3, 1)]
    one = averages(a=[*up, sig(12, -1, "failure_swing")], b=up)
    assert one["status"] == "diverging" and one["trend"] == 1
    assert one["trends"] == {"a": -1, "b": 1}
    two = averages(a=[*up, sig(12, -1, "failure_swing")], b=[*up, sig(14, -1, "failure_swing")])
    assert two["status"] == "confirmed" and two["trend"] == -1
    assert two["days_between_signals"] == 2


def test_a_return_to_agreement_keeps_the_original_date():
    wobble = [sig(3, 1), sig(8, -1, "failure_swing"), sig(12, 1, "failure_swing")]
    out = averages(a=wobble, b=[sig(4, 1)])
    assert out["status"] == "confirmed" and out["since"] == sig(4, 1)["ts"]


def test_new_high_without_the_other_is_flagged():
    a = [sig(3, 1), sig(20, 1, "continuation", level_day=10)]
    assert averages(a=a, b=[sig(4, 1)])["unconfirmed_by"] == ["b"]
    later = [sig(4, 1), sig(22, 1, "continuation", level_day=15)]
    assert averages(a=a, b=later)["unconfirmed_by"] == []


def add_index(engine, token, symbol, close):
    today = pd.Timestamp.now(tz=IST).date()
    days = [d.date() for d in pd.date_range(end=today, periods=len(close) + 1)[:-1]]
    with engine.begin() as conn:
        conn.execute(
            insert(instruments),
            {"instrument_token": token, "tradingsymbol": symbol, "exchange": "NSE",
             "is_active": True},
        )  # fmt: skip
        conn.execute(
            insert(candles_1d),
            [
                {"instrument_token": token, "trade_date": d, "open": c, "high": c, "low": c,
                 "close": float(c), "volume": 0, "oi": None}
                for d, c in zip(days, close, strict=True)
            ],
        )  # fmt: skip


def test_confirm_endpoint(db):
    seed(db)
    add_index(db, 256265, "NIFTY 50", path(*RISING, 150))
    add_index(db, 260105, "NIFTY BANK", path(*flip([*RISING, 150])))
    add_index(db, 1, "NIFTY IT", path(*RISING, 150) * 2)
    params = {"secondary_bars": 10, "history": 100}

    def post(*symbols, **extra):
        body = {"symbols": list(symbols), "params": params, **extra}
        return client.post("/api/v1/dow/confirm", json=body)

    with TestClient(create_app(), headers={"X-API-Key": API_TOKEN}) as client:
        same = post("NSE:NIFTY 50", "NSE:NIFTY IT").json()
        assert same["status"] == "confirmed" and same["trend"] == 1
        assert set(same["results"]) == {"NSE:NIFTY 50", "NSE:NIFTY IT"}
        split = post("NSE:NIFTY 50", "NSE:NIFTY BANK").json()
        assert split["status"] == "no_signal"
        assert split["trends"] == {"NSE:NIFTY 50": 1, "NSE:NIFTY BANK": -1}
        assert post("NSE:NIFTY 50").status_code == 422
        assert post("NSE:NIFTY 50", "NSE:NOPE").status_code == 404
        assert post("NSE:NIFTY 50", "NSE:NIFTY IT", params={"history": 1}).status_code == 422
