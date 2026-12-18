"""Murphy appendix C: the 4% model and system testing."""

import numpy as np
import pytest

from app.calculators.builtin.chC_system_test import performance
from app.engine.executor import run_calculator
from tests.test_ch04_trend import output
from tests.test_ch09_moving_averages import frame


def test_four_percent_model_by_hand():
    close = [100, 101, 105, 103, 100.7, 99, 103.5, 104]
    out = output("four_percent_model", {"weekly": False}, frame(close))
    dirs = [(s["close"], s["direction"]) for s in out["signals"]]
    # 105 >= 100*1.04: buy. 100.7 <= 105*0.96 = 100.8: sell. 103.5 >= 99*1.04 = 102.96: buy.
    assert dirs == [(105, 1), (100.7, -1), (103.5, 1)]
    assert out["trades"] == 2 and out["position"] == 1
    assert out["recent_trades"][0]["return_pct"] == pytest.approx((100.7 / 105 - 1) * 100)


def test_long_only_stays_out_on_sells():
    close = [100, 105, 100.7, 99, 103.5]
    out = output("four_percent_model", {"weekly": False, "long_only": True}, frame(close))
    assert [t["direction"] for t in out["recent_trades"]] == [1]


def test_performance_summary():
    trades = [{"return_pct": x} for x in (5, -2, -3, 4, -1, -1, 6)]
    perf = performance(trades, [10, 2, 3, 8, 1, 1, 12])
    assert perf["net_pct"] == pytest.approx(8)
    assert perf["profit_factor"] == pytest.approx(15 / 7)
    assert perf["max_consecutive_losers"] == 2 and perf["max_consecutive_winners"] == 1
    assert perf["max_drawdown_pct"] == pytest.approx(5)  # 5 -> 0
    assert perf["avg_bars_winners"] == pytest.approx(10)
    costed = performance(trades, [1] * 7, cost_pct=1)
    assert costed["net_pct"] == pytest.approx(1)


def test_system_test_periods_and_parameter_sets():
    r = np.random.default_rng(0)
    data = frame(100 * np.exp(np.cumsum(r.normal(0.0005, 0.012, 1500))))
    out = output(
        "system_test", {"system": "four_percent_model", "vary": {"percent": [3, 4, 5]}}, data
    )
    assert len(out["periods"]) == 3 and len(out["parameter_sets"]) == 3
    assert out["performance"]["trades"] > 0
    assert set(out["checks"]) == {
        "profit_factor_at_least_2", "avg_trade_covers_costs", "most_periods_profitable",
        "most_parameter_sets_profitable",
    }  # fmt: skip


def test_system_test_runs_every_system():
    r = np.random.default_rng(1)
    data = frame(100 * np.exp(np.cumsum(r.normal(0, 0.012, 800))))
    for system in ("weekly_rule", "parabolic_sar", "keltner_channels"):
        out = output("system_test", {"system": system, "periods": 2}, data)
        assert out["performance"]["trades"] > 0, system


def test_too_many_parameter_sets():
    data = frame(np.linspace(100, 120, 300))
    vary = {"percent": list(range(1, 9)), "long_only": [True, False] * 4}
    res = run_calculator("system_test", {"system": "four_percent_model", "vary": vary}, data)
    assert "at most 60" in res["error"]
