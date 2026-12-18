"""Murphy, ch. 19: Pulling It All Together - A Checklist (pp. 453-461).

``technical_checklist`` answers the 23 questions of pp. 454-455 for one instrument
by running the calculators of the earlier chapters on the same bars. Each
answer keeps the few fields that settle the question; the full outputs are
one call away under their own ids.

Questions 1 and 2 (the overall market and its sectors) need other
instruments: ask ``/breadth`` and ``/intermarket``. Question 16 (contrary
opinion) needs sentiment data this service does not have.

``votes`` counts which way the directional answers lean. They are not
independent (several look at the same trend), so read it as a tally, not a
probability: Murphy's point is that agreement among many tools makes a
trend more likely to continue, and conflict is a reason for caution.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.calculators.base import Calculator
from app.calculators.registry import get_registry, register

USES = (
    "long_term_view", "trend_structure", "support_resistance", "trendlines", "volume_analysis",
    "open_interest", "retracements", "price_gaps", "reversal_patterns", "continuation_patterns",
    "flags_pennants", "measured_move", "ma_crossover", "oscillator", "elliott_waves",
    "fibonacci_targets", "dominant_cycle", "parabolic_sar", "adx_dmi", "point_and_figure",
    "candle_patterns",
)  # fmt: skip


class ChecklistParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    params: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Params for the calculators used, by id."
    )
    skip: list[str] = Field(default_factory=list, description="Calculator ids to leave out.")


def _sign(x) -> int:
    return 0 if not x else (1 if x > 0 else -1)


@register
class TechnicalChecklist(Calculator[ChecklistParams]):
    id = "technical_checklist"
    title = "Technical checklist: Murphy's 23 questions (ch. 19)"
    description = (
        "Runs the earlier chapters' calculators on the same bars and answers the checklist: "
        "trends on monthly, weekly and daily charts; support, resistance, trendlines; volume "
        "and open interest; retracements; gaps; reversal and continuation patterns and their "
        "objectives; moving averages; oscillators and divergences; Elliott waves; Fibonacci; "
        "cycles and translation; the computer trend; point and figure and candlesticks. With a "
        "tally of which way the answers lean."
    )
    kind = "other"
    Params = ChecklistParams

    def _calls(self, p: ChecklistParams):
        reg = get_registry()
        for cid in USES:
            if cid in p.skip:
                continue
            calc = reg.get(cid)
            yield cid, calc, calc.parse_params(p.params.get(cid, {}))

    def warmup(self, p: ChecklistParams) -> int:
        return max(calc.warmup(q) for _, calc, q in self._calls(p))

    def min_bars(self, p: ChecklistParams) -> int:
        return 250

    def compute(self, frame: pd.DataFrame, p: ChecklistParams) -> dict[str, Any]:
        unknown = set(p.params) - set(USES)
        if unknown:
            raise ValueError(f"not used by the checklist: {sorted(unknown)}")
        out: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for cid, calc, q in self._calls(p):
            f = frame.tail(calc.warmup(q))
            if len(f) < calc.min_bars(q):
                errors[cid] = f"needs {calc.min_bars(q)} bars, got {len(f)}"
                continue
            try:
                out[cid] = calc.compute(f, q)
            except Exception as exc:  # noqa: BLE001 - one failure should not sink the list
                errors[cid] = f"{exc.__class__.__name__}: {exc}"
        return self._answers(out) | {"errors": errors}

    @staticmethod
    def _answers(o: dict[str, Any]) -> dict[str, Any]:
        a: dict[str, Any] = {}
        votes: dict[str, int] = {}
        g = o.get

        a["1_overall_market"] = "ask /breadth and /intermarket with the index"
        a["2_market_sectors"] = "ask /intermarket with the sector indices and a benchmark"
        if lt := g("long_term_view"):
            t = lt["trends"]
            a["3_weekly_monthly"] = {
                "month": t["month"]["direction"], "week": t["week"]["direction"],
                "allowed_direction": lt["allowed_direction"], "aligned": lt["aligned"],
                "weekly_reversal": lt.get("weekly_reversal"),
            }  # fmt: skip
            votes["monthly_trend"] = t["month"]["direction"]
            votes["weekly_trend"] = t["week"]["direction"]
        if ts := g("trend_structure"):
            a["4_trends"] = {k: {"direction": ts[k]["direction"], "status": ts[k]["status"]}
                             for k in ("major", "intermediate", "near")}  # fmt: skip
            a["4_trends"]["aligned"] = ts["aligned"]
            votes["intermediate_trend"] = ts["intermediate"]["direction"]
        if sr := g("support_resistance"):
            a["5_support_resistance"] = {
                "support": [{"low": z["low"], "high": z["high"], "touches": z["touches"]}
                            for z in sr["support"][:2]],
                "resistance": [{"low": z["low"], "high": z["high"], "touches": z["touches"]}
                               for z in sr["resistance"][:2]],
                "inside": bool(sr["inside"]),
            }  # fmt: skip
        if tl := g("trendlines"):
            a["6_trendlines"] = {
                side: None if not tl.get(side) else {
                    "status": tl[side].get("status"), "value": tl[side].get("value"),
                    "touches": tl[side].get("touches"),
                    "distance_pct": tl[side].get("distance_pct"),
                } for side in ("up", "down")
            }  # fmt: skip
        if va := g("volume_analysis"):
            obv = va.get("obv") or {}
            a["7_volume_open_interest"] = {
                "volume_confirms_trend": va["with_trend"].get("confirms"),
                "obv_confirms": obv.get("confirms_trend"),
                "obv_bearish_divergence": obv.get("bearish_divergence"),
                "obv_bullish_divergence": obv.get("bullish_divergence"),
                "open_interest": (g("open_interest") or {}).get("reading"),
            }
            votes["obv"] = obv.get("direction", 0) or 0
        if rt := g("retracements"):
            a["8_retracements"] = {
                "move_direction": rt["move"]["direction"], "retraced": rt["retraced"],
                "zone": rt["zone"], "levels": rt["levels"],
            }  # fmt: skip
        if pg := g("price_gaps"):
            a["9_gaps"] = {
                "open_below": len(pg["open_below"]), "open_above": len(pg["open_above"]),
                "latest": pg["gaps"][-1] if pg["gaps"] else None,
            }  # fmt: skip
        if rp := g("reversal_patterns"):
            act = rp.get("active") or []
            a["10_reversal_patterns"] = [
                {k: x.get(k) for k in ("type", "direction", "status", "neckline", "target")}
                for x in act
            ]
            done = [x for x in act if x.get("status") == "completed"]
            if done:
                votes["reversal_pattern"] = _sign(done[-1].get("direction"))
        cont = []
        for cid in ("continuation_patterns", "flags_pennants"):
            if c := g(cid):
                act = c.get("active")
                act = [act] if isinstance(act, dict) else act or []
                cont += [{k: x.get(k) for k in ("type", "bias", "status", "target")} for x in act]
        if g("continuation_patterns") or g("flags_pennants"):
            a["11_continuation_patterns"] = cont
        objectives = [x.get("target") for x in a.get("10_reversal_patterns", []) + cont]
        if mm := g("measured_move"):
            act = mm.get("active")
            if act:
                objectives.append(act.get("target"))
        a["12_price_objectives"] = [t for t in objectives if t is not None]
        if ma := g("ma_crossover"):
            a["13_moving_averages"] = {
                "position": ma["position"], "alignment": ma["alignment"],
                "last_signal": ma.get("last_signal"), "whipsaw_share": ma.get("whipsaw_share"),
            }  # fmt: skip
            votes["moving_averages"] = ma["position"]
        if osc := g("oscillator"):
            sig = osc.get("signals") or []
            div = [s for s in sig if "divergence" in s["type"] and s.get("bars_ago", 99) <= 20]
            a["14_overbought_oversold"] = {"type": osc["type"], "value": osc["value"],
                                           "zone": osc["zone"]}  # fmt: skip
            a["15_divergences"] = div[-3:]
            if div:
                votes["oscillator_divergence"] = div[-1]["direction"]
        a["16_contrary_opinion"] = "needs sentiment data; not available"
        if ew := g("elliott_waves"):
            best = ew["counts"][0] if ew.get("counts") else None
            a["17_18_elliott"] = None if best is None else {
                k: best.get(k) for k in ("direction", "in_progress", "score", "targets",
                                         "invalid_if_beyond", "notes")
            }  # fmt: skip
        if fb := g("fibonacci_targets"):
            a["19_fibonacci"] = {"price": fb["price"], "time_clusters": fb.get("time_clusters")}
        if dc := g("dominant_cycle"):
            a["20_cycles"] = {
                "period": dc["period"], "significant": dc["significant"],
                "bars_to_trough": dc["phase"]["bars_to_trough"],
                "bars_to_crest": dc["phase"]["bars_to_crest"],
                "next_trough_in_bars": dc["trough_spacing"].get("next_trough_in_bars"),
            }  # fmt: skip
            a["21_translation"] = dc["translation"]
            if dc["significant"] and dc["translation"]["bias"] in ("right_bullish", "left_bearish"):
                votes["translation"] = 1 if dc["translation"]["bias"] == "right_bullish" else -1
        if (sar := g("parabolic_sar")) or g("adx_dmi"):
            adx = g("adx_dmi") or {}
            a["22_computer_trend"] = {
                "parabolic_position": (sar or {}).get("position"),
                "di_direction": adx.get("direction"), "adx": adx.get("adx"),
                "regime": adx.get("regime"),
            }  # fmt: skip
            if sar:
                votes["parabolic"] = sar["position"]
        if (pf := g("point_and_figure")) or g("candle_patterns"):
            cp = g("candle_patterns") or {}
            a["23_point_figure_candles"] = {
                "pf_position": (pf or {}).get("position"),
                "pf_last_signal": (pf or {}).get("last_signal"),
                "candles_on_last_bar": cp.get("on_last_bar"),
            }
            if pf:
                votes["point_and_figure"] = pf["position"]
        up = sorted(k for k, v in votes.items() if v > 0)
        down = sorted(k for k, v in votes.items() if v < 0)
        a["votes"] = {
            "up": up, "down": down, "neutral": sorted(k for k, v in votes.items() if not v),
            "lean": _sign(len(up) - len(down)),
        }  # fmt: skip
        return a
