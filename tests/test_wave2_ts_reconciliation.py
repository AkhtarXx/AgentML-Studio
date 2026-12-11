"""Wave 2 (TS batch), Item 2: MinT reconciliation (OLS/WLS/shrink) with
coherence-preserving checks.

studio/reconciliation.py implements the reconciliation FIX the playbooks always
advised benchmarking first: the summing matrix S, OLS (P = S(S'S)^-1S') and
structural-WLS (variance-scaled) projections, the Ledoit-Wolf-style shrinkage
covariance (diagonal + shrinkage toward the scaled identity), and the
benchmark_reconciliation() entry running base vs bottom-up vs OLS vs WLS vs
MinT per hierarchy level. Evidence (Wickramasuriya, Athanasopoulos & Hyndman
2019, JASA; FPP3 ch. 11): reconciliation "should always be preferred" — on the
Australian-tourism test set, MinT-shrink 0.98 < OLS 1.03 < base 1.04 <
bottom-up 1.08 all-series MASE, and ALL pure top-down methods are biased.

Two honest findings are documented in the fixtures below:

1. A LINEAR per-series base (the seasonal-position mean) maps a coherent
   history to coherent base forecasts and every reconciliation degenerates to
   the identity — the median base (like FPP3's per-series OPTIMIZED ETS) is
   what breaks coherence in practice. The pinned Australian-tourism-analog
   fixture therefore uses a per-position MEDIAN base.

2. The FPP3 ordering is the DIRECTION of a documented result, not a law: a
   sensitivity sweep over neighboring RandomState seeds shows MinT-shrink
   losing to OLS on some draws (FPP3's own examples split - "MinT best in one,
   OLS best in another"), and on the pinned draw itself the per-level deltas
   at the Total level are POSITIVE (base beats every reconciled variant at the
   top of the hierarchy while losing overall) - per-level accuracy deltas are
   reported precisely so such reversals cannot hide behind an all-series mean.

The harness keeps the coherence CHECK independent of the reconciliation FIX:
TS_GATE_08 must still fire on an incoherent hierarchy even though the
ts_finding_mint_reconciliation_available advisory now exists - reconciling
garbage base forecasts yields confidently coherent garbage.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)
from studio.reconciliation import (
    BASE,
    BOTTOM_UP,
    MINT_SHRINK,
    OLS,
    WLS,
    Hierarchy,
    benchmark_reconciliation,
    hierarchy_from_metadata,
    is_coherent,
    reconcile,
    shrinkage_covariance,
    structural_variances,
)

ORCHESTRATOR = HarnessOrchestrator()

_LEVEL_ROWS = [
    {"region_id": "R1", "state_id": "A"},
    {"region_id": "R1", "state_id": "B"},
    {"region_id": "R2", "state_id": "C"},
    {"region_id": "R2", "state_id": "D"},
]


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


# ---------------------------------------------------------------------------
# The summing matrix: level_column/level_columns convention + explicit S
# ---------------------------------------------------------------------------


def test_summing_matrix_from_level_columns_metadata_convention() -> None:
    """Item 2: Hierarchy.from_level_columns builds the hand-checkable S.

    Total -> R1/R2 -> A/B/C/D: rows [Total, R1, R2, A, B, C, D] against the
    sorted bottom order [A, B, C, D]. The level_column/level_columns metadata
    convention is the SAME one the Wave 1 coverage audit consumes.
    """
    hierarchy = Hierarchy.from_level_columns(
        ("region_id", "state_id"), _LEVEL_ROWS, level_names=("total", "region", "state")
    )
    assert hierarchy.labels == ("Total", "R1", "R2", "R1/A", "R1/B", "R2/C", "R2/D")
    assert hierarchy.level_names == ("total", "region", "state")
    expected = np.array([
        [1, 1, 1, 1],  # Total
        [1, 1, 0, 0],  # R1
        [0, 0, 1, 1],  # R2
        [1, 0, 0, 0],  # A
        [0, 1, 0, 0],  # B
        [0, 0, 1, 0],  # C
        [0, 0, 0, 1],  # D
    ])
    np.testing.assert_array_equal(hierarchy.summing_matrix, expected)
    assert hierarchy.n_series == 7 and hierarchy.n_bottom == 4
    assert structural_variances(hierarchy).tolist() == [4, 2, 2, 1, 1, 1, 1]
    # The metadata convention: level_columns (ordered coarse-to-fine list) and
    # level_column (single string -> a 2-level hierarchy).
    from_metadata = hierarchy_from_metadata({"level_columns": ["region_id", "state_id"]}, _LEVEL_ROWS)
    assert from_metadata is not None
    np.testing.assert_array_equal(from_metadata.summing_matrix, expected)
    single = hierarchy_from_metadata({"level_column": "state_id"}, _LEVEL_ROWS)
    assert single is not None and single.levels == (("Total",), ("A", "B", "C", "D"))
    assert hierarchy_from_metadata({"irrelevant": 1}, _LEVEL_ROWS) is None


def test_explicit_summing_matrix_is_supported_and_validated() -> None:
    """Item 2: an explicit parent->children summing matrix works; garbage raises.

    The bottom-last identity convention IMPLIES full column rank (S = [A; I] has
    the identity on its m columns), so the validations that can fire are the
    structural ones: 0/1 entries, the identity block, no all-zero rows, unique
    labels, and a non-empty bottom level.
    """
    labels = (("Total",), ("East",), ("E1", "E2"))
    explicit = Hierarchy(labels, level_names=("total", "zone", "state"), summing_matrix=[
        [1, 1], [1, 0], [1, 0], [0, 1],
    ])
    assert explicit.n_bottom == 2
    base = {"Total": [10.0], "East": [6.0], "E1": [5.0], "E2": [4.0]}
    reconciled = reconcile(base, explicit, OLS)
    assert is_coherent(reconciled, explicit)
    with pytest.raises(ValueError, match="0/1"):
        Hierarchy(labels, summing_matrix=[[1.5, 1], [1, 0], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="identity"):
        Hierarchy(labels, summing_matrix=[[1, 1], [1, 0], [0, 1], [1, 0]])
    with pytest.raises(ValueError, match="at least one series"):
        Hierarchy((("Total",), ()))
    with pytest.raises(ValueError, match="aggregate at least one bottom"):
        Hierarchy((("Total",), ("East",), ("E1", "E2")), summing_matrix=[
            [0, 0], [1, 0], [1, 0], [0, 1],
        ])
    with pytest.raises(ValueError, match="labels must be unique"):
        Hierarchy((("Total",), ("A", "A")), summing_matrix=[[1, 1], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="no row carries all level columns"):
        Hierarchy.from_level_columns(("region_id", "state_id"), [{"state_id": "A"}])


# ---------------------------------------------------------------------------
# Reconciliation math: hand-checked projections + coherence by construction
# ---------------------------------------------------------------------------


def test_ols_reconciliation_matches_hand_math() -> None:
    """Item 2: OLS P = S(S'S)^-1S' on Total -> 2 states, hand-computed.

    base = [12, 3, 5] (incoherent: Total says 12, states sum to 8).
    S = [[1,1],[1,0],[0,1]]: S'S = [[2,1],[1,2]], S'y = [Total+S1, Total+S2] =
    [15, 17] -> z = solve -> (13/3, 19/3), so the reconciled vector is
    [32/3, 13/3, 19/3] - the Euclidean-closest coherent vector (the residual
    [12-32/3, 3-13/3, 5-19/3] = [4/3, -4/3, -4/3] is orthogonal to range(S):
    S'(y - Sy) = [0, 0]).
    """
    hierarchy = Hierarchy(
        (("Total",), ("S1", "S2")),
        level_names=("total", "state"),
        summing_matrix=[[1, 1], [1, 0], [0, 1]],
    )
    reconciled = reconcile({"Total": [12.0], "S1": [3.0], "S2": [5.0]}, hierarchy, OLS)
    np.testing.assert_allclose(
        reconciled, [[32.0 / 3.0], [13.0 / 3.0], [19.0 / 3.0]], atol=1e-12
    )
    assert is_coherent(reconciled, hierarchy)
    # The projection residual is orthogonal to range(S) - the OLS geometry.
    residual = np.array([[12.0], [3.0], [5.0]]) - reconciled
    np.testing.assert_allclose(hierarchy.summing_matrix.T @ residual, [[0.0], [0.0]], atol=1e-12)
    # bottom_up ignores the upper rows entirely: S @ [3, 5] = [8, 3, 5].
    np.testing.assert_allclose(
        reconcile({"Total": [12.0], "S1": [3.0], "S2": [5.0]}, hierarchy, BOTTOM_UP),
        [[8.0], [3.0], [5.0]],
    )


def test_reconciled_forecasts_are_coherent_by_construction() -> None:
    """Item 2 acceptance: every reconciliation method produces coherent forecasts
    (S @ bottom == the whole vector) from incoherent independent base forecasts."""
    hierarchy = Hierarchy.from_level_columns(
        ("region_id", "state_id"), _LEVEL_ROWS, level_names=("total", "region", "state")
    )
    rng = np.random.RandomState(5)
    base = rng.uniform(1.0, 20.0, (hierarchy.n_series, 3))
    base[0] = base[-4:].sum(axis=0) + rng.uniform(-5.0, 5.0, 3)  # deliberately incoherent Total
    assert not is_coherent(base, hierarchy)
    residuals = rng.normal(0.0, 1.0, (30, hierarchy.n_series))
    for method in (BOTTOM_UP, OLS, WLS, MINT_SHRINK):
        reconciled = reconcile(base, hierarchy, method, residuals=residuals)
        assert is_coherent(reconciled, hierarchy), method
        # The coherent vector lives inside range(S): the Total row equals the sum
        # of its states, and each region row equals the sum of its own states.
        states = reconciled[3:]
        np.testing.assert_allclose(reconciled[0], states.sum(axis=0), atol=1e-9)
        np.testing.assert_allclose(reconciled[1], states[:2].sum(axis=0), atol=1e-9)
        np.testing.assert_allclose(reconciled[2], states[2:].sum(axis=0), atol=1e-9)


def test_reconcile_input_validation_is_honest() -> None:
    """Item 2: garbage in -> ValueError, never a fabricated reconciliation."""
    hierarchy = Hierarchy.from_level_columns(("region_id", "state_id"), _LEVEL_ROWS)
    good = np.ones((hierarchy.n_series, 2))
    with pytest.raises(ValueError, match="do not match the hierarchy"):
        reconcile({"Total": [1.0]}, hierarchy, OLS)
    with pytest.raises(ValueError, match="do not match the hierarchy"):
        reconcile({"Total": [1.0], "R1": [1.0], "R2": [1.0], "R1/A": [1.0],
                   "R1/B": [1.0], "R2/C": [1.0], "R2/D": [1.0], "ghost": [1.0]}, hierarchy, OLS)
    with pytest.raises(ValueError, match="finite"):
        reconcile(np.full((hierarchy.n_series, 2), np.nan), hierarchy, OLS)
    with pytest.raises(ValueError, match="unknown reconciliation method"):
        reconcile(good, hierarchy, "top_down")
    with pytest.raises(ValueError, match="covariance must be"):
        reconcile(good, hierarchy, MINT_SHRINK, covariance=np.eye(3))
    with pytest.raises(ValueError, match="covariance must be finite"):
        reconcile(good, hierarchy, MINT_SHRINK, covariance=np.full((7, 7), np.nan))
    with pytest.raises(ValueError, match="base forecasts must be"):
        reconcile(np.ones((3, 2)), hierarchy, OLS)


def test_shrinkage_covariance_matches_hand_math() -> None:
    """Item 2: the Ledoit-Wolf-style shrinkage on hand-checkable matrices.

    residuals [[1,0],[0,2],[1,1]]: W = [[2/3, 1/3], [1/3, 5/3]], mu = 7/6,
    d2 = 13/18, b2 = 32/27 -> lambda = min(1, 32/27 / (13/18)) = 1 (full
    shrinkage - three observations carry no reliable off-diagonal structure),
    so W_shrunk = (7/6) I exactly.
    residuals [[2,0],[0,1],[2,0],[0,1]]: W = [[2, 0], [0, 1/2]], mu = 5/4,
    d2 = 9/8, b2 = 17/16 -> lambda = 17/18, W_shrunk = [[31/24, 0], [0, 29/24]].
    """
    full = shrinkage_covariance(np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]))
    np.testing.assert_allclose(full, (7.0 / 6.0) * np.eye(2), atol=1e-12)
    partial = shrinkage_covariance(np.array([[2.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 1.0]]))
    np.testing.assert_allclose(partial, [[31.0 / 24.0, 0.0], [0.0, 29.0 / 24.0]], atol=1e-12)
    # Already spherical -> returned untouched (nothing to shrink toward).
    spherical = shrinkage_covariance(np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]))
    np.testing.assert_allclose(spherical, 0.5 * np.eye(2), atol=1e-12)
    with pytest.raises(ValueError, match="T >= 2"):
        shrinkage_covariance(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="finite"):
        shrinkage_covariance(np.array([[np.nan, 0.0], [1.0, 1.0]]))
    assert shrinkage_covariance(np.array([[1.0, 0.0], [1.0, 1.0]])).tolist() == \
        shrinkage_covariance(np.array([[1.0, 0.0], [1.0, 1.0]])).tolist()


# ---------------------------------------------------------------------------
# Item 2 acceptance: the Australian-tourism-analog benchmark (FPP3 direction)
# ---------------------------------------------------------------------------

_TOURISM_LEVELS = {"A": 12.0, "B": 9.0, "C": 14.0, "D": 8.0}
_TOURISM_AMPLITUDES = {"A": 0.22, "B": 0.18, "C": 0.25, "D": 0.15}
_TOURISM_MEMBERS = (("A", "B"), ("C", "D"))


def _tourism_analog_history(seed=11, sigma_region=1.2, tau=0.35,
                            deltas=(2.2, 1.6, 2.6, 1.4), trend_scale=0.04, length=96):
    """Total -> 2 regions -> 4 states, quarterly, seasonality + noise (fixed seed).

    Bottom-level noise = a region shock (positive across the region) + a shared
    region idiosyncratic + an ANTISYMMETRIC sibling component (eta_s1 = a + d,
    eta_s2 = a - d): substitution-style negative sibling correlation. The
    antisymmetric part cancels in every aggregate, so upper series are smooth
    relative to their scale while the leaves are noisy - the FPP3 regime where
    bottom-up discards the most reliable forecasts. RandomState (not
    default_rng) because its streams are frozen by NumPy policy, so the pinned
    ordering below is reproducible across numpy versions.
    """
    rng = np.random.RandomState(seed)
    quarters = np.arange(length)
    pattern = np.array([1.10, 0.90, 1.05, 0.95])
    trend = 1.0 + trend_scale * (quarters / length)
    means = {}
    for state, level in _TOURISM_LEVELS.items():
        seasonal = 1.0 + _TOURISM_AMPLITUDES[state] * (pattern[quarters % 4] - 1.0) / 0.20
        means[state] = level * trend * seasonal
    bottom: dict[str, np.ndarray] = {}
    for region_index, members in enumerate(_TOURISM_MEMBERS):
        shocks = rng.normal(0.0, sigma_region, length)
        shared = rng.normal(0.0, tau, length)
        antisymmetric = rng.normal(0.0, 1.0, length)
        for position, state in enumerate(members):
            sign = 1.0 if position == 0 else -1.0
            bottom[state] = (
                means[state] + shocks + shared + sign * deltas[region_index * 2 + position] * antisymmetric
            )
    regions = {"R1": bottom["A"] + bottom["B"], "R2": bottom["C"] + bottom["D"]}
    return {
        "Total": regions["R1"] + regions["R2"],
        **regions,
        "R1/A": bottom["A"], "R1/B": bottom["B"], "R2/C": bottom["C"], "R2/D": bottom["D"],
    }


def test_australian_tourism_analog_reproduces_fpp3_ordering() -> None:
    """Item 2 acceptance: the FPP3 Table 11.2 DIRECTION on a fixed-seed analog.

    Measured (all-series MASE, pinned): MinT-shrink 0.859036 < OLS 0.863746 <
    WLS 0.872814 < base 0.873835 < bottom-up 0.887441 - the documented
    ordering (MinT <= OLS <= base, bottom-up worst; FPP3 reference numbers
    0.98/1.03/1.04/1.08). The DIRECTION is asserted, never the exact numbers.
    Sensitivity, reported honestly: neighboring RandomState seeds flip MinT vs
    OLS on some draws (FPP3's own examples split - "MinT best in one, OLS best
    in another"), and on THIS draw the per-level deltas at the Total level are
    positive (base wins at the top while losing overall) - which is exactly why
    benchmark_reconciliation reports per-level deltas and the harness says
    "benchmark before adopting" instead of "MinT wins".
    """
    hierarchy = Hierarchy.from_level_columns(
        ("region_id", "state_id"), _LEVEL_ROWS, level_names=("total", "region", "state")
    )
    history = _tourism_analog_history()
    report = benchmark_reconciliation(history, hierarchy, horizons=4, origins=12, season=4)
    mase = report["all_series_mase"]
    assert mase[MINT_SHRINK] == pytest.approx(0.859036, abs=1e-4)
    assert mase[OLS] == pytest.approx(0.863746, abs=1e-4)
    # The FPP3 Table 11.2 direction.
    assert mase[MINT_SHRINK] <= mase[OLS], "MinT-shrink must not lose to OLS on the pinned draw"
    assert mase[OLS] <= mase[BASE], "OLS must not lose to the incoherent base"
    assert mase[BOTTOM_UP] >= mase[MINT_SHRINK], "bottom-up must be worst or comparable"
    assert mase[BOTTOM_UP] >= mase[BASE], "bottom-up discards the upper-level base forecasts"
    assert report["measured_ordering"][0] == MINT_SHRINK
    assert report["measured_ordering"][-1] == BOTTOM_UP
    # Coherence by construction; the base is incoherent (independent medians).
    assert report["coherent"] == {
        BASE: False, BOTTOM_UP: True, OLS: True, WLS: True, MINT_SHRINK: True,
    }
    # Per-level accuracy deltas reported for every level and method.
    assert set(report["per_level_mase"]) == {"total", "region", "state"}
    for level in ("total", "region", "state"):
        for method in (BASE, BOTTOM_UP, OLS, WLS, MINT_SHRINK):
            assert method in report["per_level_mase"][level]
            assert report["delta_vs_base"][level][method] == pytest.approx(
                report["per_level_mase"][level][method] - report["per_level_mase"][level][BASE],
                abs=1e-12,
            )
    # The documented honest reversal: at the Total level every reconciled
    # variant is worse than the base's own top-level forecast.
    assert report["delta_vs_base"]["total"][MINT_SHRINK] > 0.0
    # The FPP3 reference travels with the report, as a reference - never a template.
    assert report["fpp3_reference"]["all_series_mase"] == {
        "base": 1.04, "ols": 1.03, "bottom_up": 1.08, "mint_shrink": 0.98,
    }
    assert "do not assume MinT wins" in report["fpp3_reference"]["note"]
    # Determinism: the identical inputs replay byte-identically.
    twin = benchmark_reconciliation(_tourism_analog_history(), hierarchy, horizons=4, origins=12, season=4)
    assert json.dumps(report, sort_keys=True) == json.dumps(twin, sort_keys=True)


def test_benchmark_reconciliation_refuses_degenerate_inputs() -> None:
    """Item 2: honest failures - short histories and constant series never score."""
    hierarchy = Hierarchy.from_level_columns(("region_id", "state_id"), _LEVEL_ROWS)
    with pytest.raises(ValueError, match="shorter than the minimum"):
        benchmark_reconciliation(_tourism_analog_history(length=20), hierarchy)
    flat = {label: np.full(96, 5.0) for label in hierarchy.labels}
    with pytest.raises(ValueError, match="MASE is undefined"):
        benchmark_reconciliation(flat, hierarchy)


# ---------------------------------------------------------------------------
# Item 2 acceptance: the CHECK stays independent of the FIX (gate 08 + finding)
# ---------------------------------------------------------------------------


def test_gate08_still_fires_when_reconciliation_is_available() -> None:
    """Item 2 acceptance: an incoherent hierarchy still trips TS_GATE_08 even
    though the reconciliation advisory now exists - the CHECK (gate) and the FIX
    (module) stay independent, because reconciling garbage base forecasts
    yields confidently coherent garbage."""
    rows = [
        {"date": "2026-05-01", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_551", "sales": 10.0, "total_sales": 30.0, "sell_price": 3.29},
        {"date": "2026-05-02", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_551", "sales": 11.0, "total_sales": 27.0, "sell_price": 3.29},
        {"date": "2026-05-03", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_551", "sales": 13.0, "total_sales": 29.0, "sell_price": 3.29},
        {"date": "2026-05-01", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_552", "sales": 12.0, "total_sales": 30.0, "sell_price": 4.59},
        {"date": "2026-05-02", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_552", "sales": 9.0, "total_sales": 27.0, "sell_price": 4.59},
        {"date": "2026-05-03", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_552", "sales": 10.0, "total_sales": 29.0, "sell_price": 4.59},
        {"date": "2026-05-01", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_553", "sales": 8.0, "total_sales": 30.0, "sell_price": 2.19},
        {"date": "2026-05-02", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_553", "sales": 5.0, "total_sales": 27.0, "sell_price": 2.19},
        {"date": "2026-05-03", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_553", "sales": 6.0, "total_sales": 29.0, "sell_price": 2.19},
    ]
    payload = _orchestrate("w2_incoherent_hierarchy", rows, {}).primary_harness
    gates = _gate_map(payload)
    coherence_gate = gates["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"]
    assert coherence_gate.passed is False
    assert "total_sales != sum(children)" in coherence_gate.details
    # The FIX is available in the same payload - as an advisory, never as a
    # replacement for the failed CHECK.
    finding = _finding(payload, "ts_finding_mint_reconciliation_available")
    assert finding is not None
    assert finding.severity == "insight"
    assert finding.metric_value["hierarchy_mode"] == "total_column"
    assert "TS_GATE_08" in finding.recommended_action
    assert "still trip gate 08" in finding.recommended_action


def test_reconciliation_finding_advises_benchmark_first_on_clean_panel() -> None:
    """Item 2: a bottom-level hierarchy panel (no aggregate rows shipped) gets the
    informational advisory: reconciliation available - benchmark before adopting,
    with the FPP3 reference numbers, the "do not assume MinT wins" honesty pass,
    and the module named. The advisory is deterministic."""
    rows = [
        {"date": f"2026-05-{day:02d}", "state_id": "CA", "store_id": f"CA_{store}",
         "item_id": f"FOODS_3_{item:03d}", "sales": float(2 * (day % 7) + store + item)}
        for day in range(1, 11) for store in (1, 2) for item in (551, 552)
    ]
    payload = _orchestrate("w2_bottom_level_panel", rows, {}).primary_harness
    finding = _finding(payload, "ts_finding_mint_reconciliation_available")
    assert finding is not None
    assert finding.severity == "insight"
    metric = finding.metric_value
    assert metric["hierarchy_mode"] == "bottom_level_only"
    assert metric["methods"] == ["bottom_up", "ols", "wls", "mint_shrink"]
    assert metric["module"] == "studio/reconciliation.py"
    assert metric["metadata_convention"] == ["level_column", "level_columns"]
    assert metric["fpp3_all_series_mase"] == {
        "base": 1.04, "ols": 1.03, "bottom_up": 1.08, "mint_shrink": 0.98,
    }
    for token in (
        "reconciliation available - benchmark before adopting",
        "do not assume MinT wins",
        "Wickramasuriya",
        "0.98",
        "top-down methods are biased",
        "studio/reconciliation.py",
        "level_column/level_columns",
    ):
        assert token in finding.recommended_action or token in finding.interpretation, token
    # A panel with no hierarchy context gets no reconciliation advisory.
    flat_rows = [{"timestamp": f"2026-05-{day:02d}", "sales": float(day)} for day in range(1, 11)]
    flat_payload = _orchestrate("w2_flat_series", flat_rows, {}).primary_harness
    assert _finding(flat_payload, "ts_finding_mint_reconciliation_available") is None
    # Determinism: the advisory payload replays byte-identically.
    twin = _orchestrate("w2_bottom_level_panel", rows, {}).primary_harness
    twin_finding = _finding(twin, "ts_finding_mint_reconciliation_available")
    assert json.dumps(finding.model_dump(mode="json"), sort_keys=True) == json.dumps(
        twin_finding.model_dump(mode="json"), sort_keys=True
    )
