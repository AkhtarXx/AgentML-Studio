"""Wave 1 (TS batch) upgrades: the exponential-smoothing benchmark family + ES_bu,
the universal skill-vs-baseline-family gate (TS_GATE_10, the M5 7.5%/92.5% rule),
per-quantile empirical coverage with overconfidence warnings, and the WIS
sharpness/over-/under-prediction decomposition.

Item 1 — studio/forecast.py gains SES, Holt and Damped-trend (fixed smoothing
constants: the M4 benchmark optimized them per series, but fixed constants stay
hand-checkable and deterministic) plus "Comb", the arithmetic mean of the three
(Makridakis, Spiliotis & Assimakopoulos 2020, the M4 competition: the benchmark
Comb was beaten by only-combination methods). ES_bu = SES fitted per bottom-level
series and aggregated upward through m5_replay.aggregate() — the M5 benchmark
only 7.5% of the 5,507 Accuracy teams beat (92.5% did not).

Item 2 — TS_GATE_10_SKILL_VS_BASELINE_FAMILY: ANY metadata-declared forecast
model without skill evidence fails, citing the M5 7.5%/92.5% evidence and naming
the required baselines (seasonal_naive + ES_bu/Comb). Complementary to Wave 0's
TS_GATE_09 (FM burden of proof): the same `baseline_skill` key satisfies both,
and computed skill rows (a benchmark-family row in declared cv_fold_scores) also
count. Gate count moves 9 -> 10 (pinned in test_swarm_timeseries.py).

Item 3 — ts_finding_quantile_coverage_calibration: dollar-weighted (WSPL-style
|actual| volume) empirical-vs-nominal coverage per quantile and per declared
level column; overconfidence WARNING beyond 2pp, citing the M5-Uncertainty grand
miscalibration ~ -4.6% (worst series -15%). Structural zeros carry no weight, so
zero actuals never flatter the structurally-zero low quantiles. Forecast-only
payloads get the honest "coverage not computable - mandate empirical coverage
reporting" informational finding.

Item 4 — benchmark/kaggle/m5_replay.py: wis() next to wspl() (Bracher et al.
2021: WIS = weighted average of interval scores + |median error|, ~ CRPS at
K=11 intervals) with the sharpness / overprediction / underprediction /
median-error decomposition per level. On a symmetric grid WIS = 2 x mean pinball
EXACTLY (w_k*IS_k = rho_{alpha/2} + rho_{1-alpha/2}), so WIS and WSPL orderings
rank-correlate perfectly; unpaired quantile sets fall back to mean-pinball x 2.

Honest contradiction, documented here and in the test below: the Wave 1 spec
asks that "forecast always above actuals" yield "a nonzero under-prediction
component"; under the Bracher et al. (2021) naming the decomposition uses — and
this module implements — observations below the lower bounds are the
OVER-prediction penalty (the forecast was too high). The standard convention is
implemented and asserted instead.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

from benchmark.kaggle.m5_replay import QUANTILES, aggregate, scales, wis, wrmsse, wspl
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)
from studio.datalake import DataLake
from studio.forecast import (
    COMB,
    DAMPED,
    HOLT,
    SES,
    ForecastPlan,
    benchmark_forecast,
    damped_predictions,
    es_bu_predictions,
    holt_predictions,
    seasonal_mean_predictions,
    ses_predictions,
    verify_forecast,
)
from studio.lineage import canonical_json

ORCHESTRATOR = HarnessOrchestrator()


def _orchestrate(name: str, rows: list[dict[str, Any]], metadata: dict[str, Any]):
    return ORCHESTRATOR.orchestrate(
        OrchestrationRequest(dataset_name=name, rows=rows, metadata=metadata)
    )


def _gate_map(payload) -> dict[str, Any]:
    return {gate.gate_id: gate for gate in payload.gate_results}


def _finding(payload, finding_id: str):
    for finding in payload.real_data_findings:
        if finding.finding_id == finding_id:
            return finding
    return None


_PANEL_ROWS: list[dict[str, Any]] = [
    {"series_id": "W1_A", "timestamp": f"2026-01-{day:02d}", "demand_qty": value}
    for day, value in zip(range(1, 11), [0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 5.0, 0.0, 0.0, 5.0])
]


# ---------------------------------------------------------------------------
# Item 1: SES / Holt / Damped / Comb — hand-computed fixtures
# ---------------------------------------------------------------------------


def test_ses_matches_hand_computed_fixture() -> None:
    """Item 1 acceptance: hand-computed SES values on a small fixture (1e-9).

    alpha=0.3 on [10, 20, 30]: l0 = 10; l1 = 0.3*20 + 0.7*10 = 13;
    l2 = 0.3*30 + 0.7*13 = 18.1 -> flat forecast [18.1, 18.1].
    """
    assert ses_predictions([10.0, 20.0, 30.0], 2) == pytest.approx([18.1, 18.1], abs=1e-9)
    # An explicit alpha overrides the default and stays hand-checkable.
    assert ses_predictions([10.0, 20.0], 1, alpha=0.5) == pytest.approx([15.0], abs=1e-9)
    # Zeros are smoothed like any other observation - never masked.
    assert ses_predictions([0.0, 0.0, 5.0, 0.0], 2) == pytest.approx(
        [0.3 * 5.0 * 0.7 + 0.3 * 0.0, 0.3 * 5.0 * 0.7 + 0.3 * 0.0], abs=1e-12
    )
    # A single observation cannot seed a recursion: honest flat fallback.
    assert ses_predictions([7.0], 3) == [7.0, 7.0, 7.0]
    with pytest.raises(ValueError):
        ses_predictions([], 1)


def test_holt_damped_comb_recursions_match_hand_math() -> None:
    """Item 1: Holt extrapolates a perfect ramp exactly; Damped decays it.

    Holt (alpha=0.3, beta=0.1) on [10, 20, 30]: the level/slope recursions lock
    onto l=30, b=10 -> forecasts [40, 50]. Damped (phi=0.98) tracks the same
    ramp but the slope decays: h=1 -> 29.628916 + 9.6257836*0.98 = 39.0621839,
    h=2 -> 29.628916 + 9.6257836*(0.98 + 0.9604) = 48.3067865. Comb is the
    arithmetic mean of the three (the M4 benchmark).
    """
    holt = holt_predictions([10.0, 20.0, 30.0], 2)
    assert holt == pytest.approx([40.0, 50.0], abs=1e-9)
    damped = damped_predictions([10.0, 20.0, 30.0], 2)
    assert damped == pytest.approx([39.062183927999996, 48.30678649744], abs=1e-9)
    assert damped[0] < holt[0] < damped[0] + 10.0  # damped tames, never inverts
    ses = ses_predictions([10.0, 20.0, 30.0], 2)
    comb = [(a + b + c) / 3.0 for a, b, c in zip(ses, holt, damped)]
    assert comb[0] == pytest.approx((18.1 + 40.0 + 39.062183927999996) / 3.0, abs=1e-9)
    # Short histories fall back honestly; the flat series stays flat.
    assert holt_predictions([4.0], 2) == [4.0, 4.0]
    assert damped_predictions([4.0], 2) == [4.0, 4.0]
    assert damped_predictions([5.0] * 6, 3) == pytest.approx([5.0, 5.0, 5.0], abs=1e-9)
    for fn in (holt_predictions, damped_predictions):
        with pytest.raises(ValueError):
            fn([], 1)


def test_benchmark_forecast_ships_smoothing_family_rows(tmp_path) -> None:
    """Item 1 acceptance: benchmark_forecast returns ses/holt/damped/comb rows,
    replays bit-identically, and is deterministic across runs."""
    lake = DataLake(tmp_path)
    start = datetime(2026, 1, 1)
    season = [0.0, 2.0, 4.0, 2.0]
    rows = [
        {"date": (start + timedelta(days=i)).isoformat(), "demand": 0.5 * i + season[i % 4] + 20.0}
        for i in range(36)
    ]
    lake.register_rows("trend_seasonal", rows)
    plan = ForecastPlan(
        snapshot={"dataset": "trend_seasonal", "version": 1},
        time_column="date",
        value_column="demand",
        cadence_seconds=86400,
        season_steps=4,
        horizons=4,
        seasonal_mean_cycles=6,
    )
    report = benchmark_forecast(lake, plan)
    for method in (SES, HOLT, DAMPED, COMB):
        assert method in report["metrics"], method
        assert len(report["metrics"][method]) == 4
        assert method in report["windows"][0]["predictions"]
        assert all(isinstance(v, float) and math.isfinite(v) for v in report["windows"][0]["predictions"][method])
    verify_forecast(lake, report)
    # Deterministic across runs: the replayed artifact is canonical-JSON identical.
    assert canonical_json(benchmark_forecast(lake, plan)) == canonical_json(report)
    # On a trending fixture the trend-aware family must beat flat SES somewhere.
    means = {
        method: sum(m["mae"] for m in report["metrics"][method]) / len(report["metrics"][method])
        for method in (SES, HOLT, DAMPED)
    }
    assert means[HOLT] < means[SES], "Holt must beat flat SES on a trending series"


def test_es_bu_reproduces_published_direction_on_wide_grid_analog() -> None:
    """Item 1 acceptance: on an M5-style wide grid analog, a winner-style weekday
    model beats the ES_bu bottom-up row — the published M5 direction (the winner
    was ~22% better than ES_bu; only 7.5% of the 5,507 teams beat it). The
    relative ordering is asserted, not the exact number.
    """
    weekday = np.array([80.0, 90.0, 100.0, 105.0, 110.0, 70.0, 60.0])
    trend = 1.0 + 0.0015 * np.arange(112)
    stores, items = ["S1", "S2"], ["I1", "I2", "I3"]
    item_scale = {"I1": 1.0, "I2": 0.7, "I3": 1.4}
    bottom = np.zeros((6, 112))
    for store_index, _store in enumerate(stores):
        for item_index, item in enumerate(items):
            bottom[store_index * 3 + item_index] = (
                weekday[np.arange(112) % 7] * trend * item_scale[item] * (1.0 + 0.05 * store_index)
            )
    categories = pd.DataFrame(
        [
            {"item_id": item, "dept_id": "D1", "cat_id": "C1", "store_id": store, "state_id": "CA"}
            for store in stores
            for item in items
        ]
    ).assign(total="Total")
    train, test = bottom[:, :84], bottom[:, 84:]
    hierarchy = aggregate(train, categories)
    squared_scale, _absolute_scale = scales(hierarchy.to_numpy())
    weights = pd.Series(1.0, index=hierarchy.index)
    actual = aggregate(test, categories).to_numpy()

    es_bu_forecast = np.asarray(es_bu_predictions(train, 28)).T
    assert es_bu_forecast.shape == (6, 28) and np.isfinite(es_bu_forecast).all()
    es_bu_score = wrmsse(aggregate(es_bu_forecast, categories).to_numpy(), actual, squared_scale, weights)
    # Winner-style analog: the four-week weekday mean (the replay's best simple row).
    winner_forecast = np.asarray(seasonal_mean_predictions(train[:, -28:].T, 7, 28)).T
    winner_score = wrmsse(
        aggregate(winner_forecast, categories).to_numpy(), actual, squared_scale, weights
    )
    assert winner_score["overall"] < es_bu_score["overall"], (
        f"winner-style {winner_score['overall']:.4f} must beat ES_bu {es_bu_score['overall']:.4f} "
        "(published M5 direction)"
    )
    for level, score in es_bu_score["levels"].items():
        assert winner_score["levels"][level] < score, f"ordering must hold at {level}"


# ---------------------------------------------------------------------------
# Item 2: TS_GATE_10 — the universal 7.5% / 92.5% skill-vs-baseline rule
# ---------------------------------------------------------------------------


def test_gate10_declared_model_without_evidence_fails() -> None:
    """Item 2 acceptance: {"forecast_model": "lightgbm"} with no evidence -> the
    new gate FAILS citing the M5 7.5%/92.5% evidence and naming the required
    baselines; the classical model still passes gate 09 (no double standard)."""
    payload = _orchestrate("w1_gate_panel", _PANEL_ROWS, {"forecast_model": "lightgbm"}).primary_harness
    gates = _gate_map(payload)
    gate10 = gates["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"]
    assert gate10.passed is False
    assert gate10.severity == "warning"
    for token in ("7.5%", "92.5%", "5,507", "ES_bu", "seasonal_naive", "Comb", "baseline_skill"):
        assert token in gate10.details, token
    # Gate 09 stays the FM burden-of-proof gate: lightgbm is exempt THERE.
    assert gates["TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF"].passed is True
    # The library entry ships the typed remediation for downstream consumers.
    library = {gate.gate_id: gate for gate in payload.quality_gates}
    assert "TS_GATE_10_SKILL_VS_BASELINE_FAMILY" in library
    for token in ("7.5%", "5,507", "92.5%", "seasonal_naive", "ES_bu"):
        assert token in library["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"].remediation, token


def test_gate10_passes_with_baseline_skill_or_computed_rows() -> None:
    """Item 2: declared baseline_skill echoes through; computed skill rows (a
    benchmark-family row in cv_fold_scores) count as evidence too."""
    payload = _orchestrate(
        "w1_gate_panel",
        _PANEL_ROWS,
        {"forecast_model": "lightgbm", "baseline_skill": {"mase_vs_seasonal_naive": 0.9}},
    ).primary_harness
    gate10 = _gate_map(payload)["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"]
    assert gate10.passed is True
    assert "mase_vs_seasonal_naive=0.9" in gate10.details

    rows_payload = _orchestrate(
        "w1_gate_panel",
        _PANEL_ROWS,
        {
            "forecast_model": "lightgbm",
            "cv_fold_scores": {"lightgbm": [0.91, 0.90], "seasonal_naive": [1.00, 1.01]},
        },
    ).primary_harness
    rows_gate = _gate_map(rows_payload)["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"]
    assert rows_gate.passed is True
    assert "seasonal_naive" in rows_gate.details and "computed skill rows" in rows_gate.details

    # 'naive_bayes' is not a baseline row: exact token matching, no substring luck.
    poisoned = _orchestrate(
        "w1_gate_panel",
        _PANEL_ROWS,
        {"forecast_model": "model_x", "cv_fold_scores": {"model_x": [0.9], "naive_bayes": [1.2]}},
    ).primary_harness
    assert _gate_map(poisoned)["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"].passed is False


def test_gate10_chronos_evidence_satisfies_both_gates() -> None:
    """Item 2 acceptance: {"forecast_model": "chronos"} with evidence -> BOTH
    TS_GATE_09 and TS_GATE_10 pass on the same baseline_skill key (never failed
    twice through divergent requirements)."""
    payload = _orchestrate(
        "w1_gate_panel",
        _PANEL_ROWS,
        {"forecast_model": "chronos", "baseline_skill": {"mase_vs_seasonal_naive": 0.88}},
    ).primary_harness
    gates = _gate_map(payload)
    assert gates["TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF"].passed is True
    assert gates["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"].passed is True
    assert "TS_GATE_09" in gates["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"].details

    # Without evidence both gates fail - complementary citations, not duplication:
    # 09 = the FM burden of proof (Tan et al. 26/26), 10 = the universal rule
    # (M5 7.5%/92.5%). Each failure names its own evidence.
    bare = _orchestrate("w1_gate_panel", _PANEL_ROWS, {"forecast_model": "chronos"}).primary_harness
    bare_gates = _gate_map(bare)
    assert bare_gates["TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF"].passed is False
    assert bare_gates["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"].passed is False
    assert "TS_GATE_09" in bare_gates["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"].details


def test_gate10_without_declared_model_passes() -> None:
    """Item 2: no declared model -> nothing to cross-examine; the pass branch
    still carries the M5 evidence and names the benchmark rows."""
    payload = _orchestrate("w1_gate_panel", _PANEL_ROWS, {}).primary_harness
    gate10 = _gate_map(payload)["TS_GATE_10_SKILL_VS_BASELINE_FAMILY"]
    assert gate10.passed is True
    assert "7.5%" in gate10.details and "5,507" in gate10.details
    # The classical pass branch of gate 09 now points at the universal gate.
    gate09 = _gate_map(payload)["TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF"]
    assert gate09.passed is True
    assert "TS_GATE_10" in gate09.details


# ---------------------------------------------------------------------------
# Item 3: per-quantile empirical coverage + overconfidence warnings
# ---------------------------------------------------------------------------

_COVERAGE_LEVELS = [0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95]
_COVERAGE_COUNTS = {0.05: 1, 0.1: 2, 0.25: 5, 0.4: 8, 0.5: 10, 0.6: 12, 0.75: 15, 0.9: 18, 0.95: 19}


def _coverage_rows(overrides: dict[int, dict[str, float]] | None = None) -> list[dict[str, Any]]:
    """20 rows, actual=100 each: column q_tau covers exactly COUNT[tau] rows, so
    unweighted == dollar-weighted coverage (weights are |actual| = 100)."""
    overrides = overrides or {}
    rows: list[dict[str, Any]] = []
    for i in range(20):
        row = {
            "item_id": f"ITEM_{i % 2}",
            "date": f"2026-04-{i + 1:02d}",
            "sales": 100.0,
            "store_id": "S1" if i < 10 else "S2",
        }
        for level, count in _COVERAGE_COUNTS.items():
            row[f"q_{level:g}"] = 101.0 if i >= 20 - count else 99.0
        row.update(overrides.get(i, {}))
        rows.append(row)
    return rows


def test_coverage_overconfident_upper_bounds_warn() -> None:
    """Item 3 acceptance: 9 quantile columns + actuals with systematically tight
    upper bounds -> empirical 90% coverage == 0.85 reported + overconfidence
    warning citing the M5-U -4.6% benchmark; per-level table when level metadata
    exists; deterministic."""
    # Row 2's q_0.9 and q_0.95 tighten below the actual: q_0.9 covers 17/20.
    rows = _coverage_rows(overrides={2: {"q_0.9": 99.0, "q_0.95": 99.0}})
    payload = _orchestrate("w1_overconfident", rows, {"level_column": "store_id"}).primary_harness
    finding = _finding(payload, "ts_finding_quantile_coverage_calibration")
    assert finding is not None
    assert finding.severity == "warning"
    metric = finding.metric_value
    by_quantile = {row["quantile"]: row for row in metric["coverage_table"]}
    assert by_quantile[0.9]["empirical"] == pytest.approx(0.85, abs=1e-9)
    assert by_quantile[0.9]["gap_pp"] == pytest.approx(-5.0, abs=1e-9)
    assert by_quantile[0.95]["empirical"] == pytest.approx(0.90, abs=1e-9)
    assert metric["overconfident"] is True
    assert metric["worst_under_gap_pp"] == pytest.approx(5.0, abs=1e-9)
    assert metric["effective_obs"] == 20
    assert metric["actual_column"] == "sales"
    assert "dollar" in metric["weighting"].lower()
    for token in ("-4.6%", "-15%", "M5-Uncertainty"):
        assert token in finding.interpretation, token
    # Per-level breakdown: hand-derived from the row construction
    # (S1 = rows 0..9: q_0.9 covered by rows 3..9 -> 7/10; S2 = rows 10..19: 10/10).
    per_level = metric["per_level"]
    assert set(per_level) == {"S1", "S2"}
    assert per_level["S1"]["empirical_by_quantile"]["0.9"] == pytest.approx(0.7, abs=1e-9)
    assert per_level["S2"]["empirical_by_quantile"]["0.9"] == pytest.approx(1.0, abs=1e-9)
    assert per_level["S1"]["effective_obs"] == 10
    # Determinism: a second orchestration produces the identical finding payload.
    twin = _orchestrate("w1_overconfident", rows, {"level_column": "store_id"}).primary_harness
    twin_finding = _finding(twin, "ts_finding_quantile_coverage_calibration")
    assert canonical_json(twin_finding.model_dump(mode="json")) == canonical_json(
        finding.model_dump(mode="json")
    )


def test_coverage_well_calibrated_fixture_warns_nowhere() -> None:
    """Item 3 acceptance: a fixture where every quantile's empirical coverage
    equals nominal (0.05->1/20, 0.1->2/20, ..., 0.95->19/20) -> no warning."""
    payload = _orchestrate("w1_calibrated", _coverage_rows(), {}).primary_harness
    finding = _finding(payload, "ts_finding_quantile_coverage_calibration")
    assert finding is not None
    assert finding.severity == "insight"
    metric = finding.metric_value
    assert metric["overconfident"] is False
    assert metric["worst_under_gap_pp"] == 0.0  # never -0.0
    for row in metric["coverage_table"]:
        assert row["empirical"] == pytest.approx(row["nominal"], abs=1e-9)
        assert row["gap_pp"] == pytest.approx(0.0, abs=1e-9)
    assert "within tolerance" in finding.title


def test_coverage_forecast_only_payload_mandates_reporting() -> None:
    """Item 3 acceptance: quantile columns without actuals -> the honest
    'coverage not computable - mandate empirical coverage reporting' finding."""
    rows = [
        {
            "item_id": f"ITEM_{i % 2}",
            "date": f"2026-04-{i + 1:02d}",
            "sell_price": 3.99,
            **{f"q_{level:g}": 101.0 for level in _COVERAGE_LEVELS},
        }
        for i in range(6)
    ]
    payload = _orchestrate("w1_forecast_only", rows, {}).primary_harness
    finding = _finding(payload, "ts_finding_quantile_coverage_calibration")
    assert finding is not None
    assert finding.severity == "insight"
    assert finding.metric_value["reason"] == "no_actuals"
    assert "coverage not computable" in finding.recommended_action
    assert "mandate empirical coverage reporting" in finding.recommended_action
    assert "-4.6%" in finding.interpretation  # the M5-U evidence travels with the mandate


def test_coverage_zero_inflation_never_flatters_low_quantiles() -> None:
    """Item 3: dollar weighting (the WSPL analog) — structural zeros carry no
    weight, so unweighted coverage of 0.4 (4 zero rows covered by q=0) must NOT
    be reported; the nonzero demand rows tell the truth (0.0)."""
    rows: list[dict[str, Any]] = []
    for i in range(10):
        actual = 0.0 if i < 4 else 10.0
        rows.append(
            {
                "item_id": f"ITEM_{i % 2}",
                "date": f"2026-04-{i + 1:02d}",
                "sales": actual,
                **{f"q_{level:g}": 0.0 if actual == 0.0 else 5.0 for level in _COVERAGE_LEVELS},
            }
        )
    payload = _orchestrate("w1_zero_inflated", rows, {}).primary_harness
    finding = _finding(payload, "ts_finding_quantile_coverage_calibration")
    assert finding is not None
    metric = finding.metric_value
    assert metric["effective_obs"] == 6  # only the nonzero-volume rows count
    by_quantile = {row["quantile"]: row for row in metric["coverage_table"]}
    # Unweighted would report 4/10 = 0.4 covered by the zero quantiles; the
    # dollar-weighted table reports 0.0 - zeros never flatter coverage.
    assert by_quantile[0.5]["empirical"] == 0.0
    assert by_quantile[0.5]["gap_pp"] == pytest.approx(-50.0, abs=1e-9)
    assert metric["overconfident"] is True
    assert finding.severity == "warning"


# ---------------------------------------------------------------------------
# Item 4: WIS with sharpness / over- / under-prediction decomposition
# ---------------------------------------------------------------------------


def _single_series_wis(values: list[float], actual: float):
    forecast = np.zeros((len(QUANTILES), 1, 1))
    for index, value in enumerate(values):
        forecast[index, 0, 0] = value
    actuals = np.array([[actual]])
    return wis(forecast, actuals, np.array([1.0]), pd.Series([1.0], index=pd.Index(["s1"])))


def test_wis_constant_width_interval_containing_actual() -> None:
    """Item 4 acceptance: a constant-width interval grid containing the actual ->
    over = under = 0 and sharpness = the width term, hand-computed.

    Grid [8, 9, 9.5, 9.75, 10, 10.25, 10.5, 11, 12] around y=10 (median = y, so
    the median term is 0). Weighted widths sum to
    (0.01/2)*4 + (0.05/2)*2 + (0.33/2)*1 + (0.5/2)*0.5 = 0.36, over K+1/2 = 4.5
    -> WIS = sharpness = 0.08 exactly.
    """
    grid = [8.0, 9.0, 9.5, 9.75, 10.0, 10.25, 10.5, 11.0, 12.0]
    result = _single_series_wis(grid, 10.0)
    assert result["mode"] == "symmetric_intervals"
    assert result["interval_pair_count"] == 4
    assert result["overall"] == pytest.approx(0.08, abs=1e-12)
    decomposition = result["decomposition"]
    assert decomposition["sharpness"]["overall"] == pytest.approx(0.08, abs=1e-12)
    assert decomposition["overprediction"]["overall"] == 0.0
    assert decomposition["underprediction"]["overall"] == 0.0
    assert decomposition["median_error"]["overall"] == 0.0


def test_wis_forecast_above_actuals_is_overprediction() -> None:
    """Item 4: forecasts systematically ABOVE the actuals -> nonzero
    OVER-prediction component, zero under-prediction.

    Honest contradiction with the Wave 1 spec (which asked for "nonzero
    under-prediction"): under the Bracher et al. (2021) naming the decomposition
    implements, observations falling below the lower bounds are the
    over-prediction penalty - the forecast was too high. Reversing the names
    would contradict the source; the standard convention is asserted instead.
    Shifting the whole grid +5: over = (3+4+4.5+4.75)/4.5 = 16.25/4.5.
    """
    grid = [value + 5.0 for value in [8.0, 9.0, 9.5, 9.75, 10.0, 10.25, 10.5, 11.0, 12.0]]
    result = _single_series_wis(grid, 10.0)
    decomposition = result["decomposition"]
    assert decomposition["overprediction"]["overall"] == pytest.approx(16.25 / 4.5, abs=1e-12)
    assert decomposition["underprediction"]["overall"] == 0.0
    assert decomposition["median_error"]["overall"] == pytest.approx(2.5 / 4.5, abs=1e-12)
    assert decomposition["sharpness"]["overall"] == pytest.approx(0.08, abs=1e-12)


def test_wis_rank_correlates_with_wspl_and_decomposes() -> None:
    """Item 4 acceptance: M5-U winner-style data -> wis and wspl orderings
    rank-correlate (exactly: on the symmetric 9-quantile grid WIS = 2 x mean
    pinball, the Bracher identity), and the decomposition exposes the winner as
    the sharper, better-calibrated forecast."""
    state = 7
    actual = np.zeros((6, 4))
    for series in range(6):
        for horizon in range(4):
            state = (state * 1103515245 + 12345) % (2**31)
            actual[series, horizon] = 100.0 + ((state / 2**30) - 0.5) * 20.0
    winner = np.tile(
        np.array([85.0, 88.0, 92.0, 96.0, 100.0, 104.0, 108.0, 112.0, 115.0])[:, None, None],
        (1, 6, 4),
    )
    naive = np.tile(
        np.array([55.0, 62.0, 70.0, 78.0, 86.0, 94.0, 100.0, 106.0, 112.0])[:, None, None],
        (1, 6, 4),
    )
    index = pd.MultiIndex.from_product([["L1", "L2"], ["a", "b", "c"]])
    weights = pd.Series(1.0, index=index)
    scale = np.full(6, 5.0)

    winner_wis, winner_wspl = wis(winner, actual, scale, weights), wspl(winner, actual, scale, weights)
    naive_wis, naive_wspl = wis(naive, actual, scale, weights), wspl(naive, actual, scale, weights)
    for name, wis_result, wspl_result in (
        ("winner", winner_wis, winner_wspl),
        ("naive", naive_wis, naive_wspl),
    ):
        # The exact identity: WIS = 2 x mean pinball on a symmetric grid.
        np.testing.assert_allclose(wis_result["overall"], 2.0 * wspl_result["overall"], rtol=1e-12)
        np.testing.assert_allclose(
            [wis_result["levels"][level] for level in sorted(wis_result["levels"])],
            [2.0 * wspl_result["levels"][level] for level in sorted(wspl_result["levels"])],
            rtol=1e-12,
        )
    # The winner-style forecast beats the naive one under BOTH scores.
    assert winner_wis["overall"] < naive_wis["overall"]
    assert winner_wspl["overall"] < naive_wspl["overall"]
    # The business-legible diagnostic: the winner is the sharper forecast.
    assert winner_wis["decomposition"]["sharpness"]["overall"] < (
        naive_wis["decomposition"]["sharpness"]["overall"]
    )


def test_wis_unpaired_quantile_set_falls_back() -> None:
    """Item 4 acceptance: an unsymmetric quantile set never crashes - the score
    falls back to mean-pinball x 2 with a documented note and no decomposition.

    Hand math for q=[0.1, 0.5, 0.8] on forecasts [4, 5, 6], y=10: pinballs are
    (10-4)*0.1 + (10-5)*0.5 + (10-6)*0.8 = 0.6 + 2.5 + 3.2 -> mean 2.1 -> x2 = 4.2.
    """
    forecast = np.zeros((3, 1, 1))
    forecast[:, 0, 0] = [4.0, 5.0, 6.0]
    result = wis(
        forecast,
        np.array([[10.0]]),
        np.array([1.0]),
        pd.Series([1.0], index=pd.Index(["s1"])),
        quantiles=[0.1, 0.5, 0.8],
    )
    assert result["mode"] == "mean_pinball_x2_fallback"
    assert result["fallback_reason"] == "unpaired quantile set"
    assert result["unpaired_quantiles"] == [0.1, 0.8]
    assert result["decomposition"] is None
    assert result["overall"] == pytest.approx(4.2, abs=1e-12)


def test_wis_median_only_reduces_to_mae() -> None:
    """Item 4 property: with K=0 (a lone median) WIS degenerates to the MAE —
    w0*|y-m| / (K+1/2) = |y-m| / 0.5 (Bracher et al.: the median term alone)."""
    forecast = np.zeros((1, 1, 2))
    forecast[0, 0, :] = [10.0, 12.0]
    result = wis(
        forecast,
        np.array([[13.0, 9.0]]),
        np.array([1.0]),
        pd.Series([1.0], index=pd.Index(["s1"])),
        quantiles=[0.5],
    )
    assert result["mode"] == "symmetric_intervals"
    assert result["interval_pair_count"] == 0
    assert result["overall"] == pytest.approx((3.0 + 3.0) / 2, abs=1e-12)  # MAE
    assert result["decomposition"]["median_error"]["overall"] == pytest.approx(3.0, abs=1e-12)
    assert result["decomposition"]["sharpness"]["overall"] == 0.0
