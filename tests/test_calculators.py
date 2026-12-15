import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from app.calculators import Calculator, get_registry, register
from app.engine.executor import run_calculator
from app.errors import NotFoundError
from app.timeframes import IST


def ohlc(closes):
    idx = pd.date_range("2026-01-01 09:15", periods=len(closes), freq="1min", tz=IST)
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1.0, "oi": np.nan},
        index=idx,
    )


def test_builtins_are_registered_with_param_schemas():
    reg = get_registry()
    for calc_id in ("indicators", "candlestick", "chart", "harmonic", "supertrend"):
        assert calc_id in reg
        assert "properties" in reg.get(calc_id).Params.model_json_schema()
    with pytest.raises(NotFoundError):
        reg.get("nope")


def test_a_new_calculator_needs_only_a_class():
    class P(BaseModel):
        n: int = 3

    @register
    class LastN(Calculator[P]):
        id = "test_last_n"
        Params = P

        def warmup(self, p):
            return p.n

        def compute(self, frame, p):
            return frame["close"].tail(p.n).tolist()

    out = run_calculator("test_last_n", {"n": 2}, ohlc([1, 2, 3]))
    assert out["output"] == [2.0, 3.0] and out["params"] == {"n": 2}


def test_errors_stay_inside_one_result():
    out = run_calculator("indicators", {"rsi_period": "x"}, ohlc([1, 2, 3]))
    assert "error" in out and "output" not in out
    out = run_calculator("harmonic", {}, ohlc([1, 2, 3]))
    assert "needs at least 30 bars" in out["error"]


def test_indicators_warmup_and_output():
    calc = get_registry().get("indicators")
    assert calc.warmup(calc.parse_params({})) == 200
    out = run_calculator("indicators", {"sma_periods": [5]}, ohlc(range(1, 60)))["output"]
    assert out["sma_5"] == pytest.approx(57.0)
    assert out["rsi"] == pytest.approx(100.0)


def test_supertrend_follows_the_trend():
    up = run_calculator("supertrend", {"tail": 3}, ohlc(np.linspace(100, 200, 80)))["output"]
    assert up["direction"] == 1 and len(up["series"]) == 3
    down = run_calculator("supertrend", {}, ohlc(np.linspace(200, 100, 80)))["output"]
    assert down["direction"] == -1
