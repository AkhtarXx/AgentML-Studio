"""studio/ml_test_score.py — the ML-readiness score (Breck-aligned, honest).

The R2 evidence basis (Breck et al. 2017, "The ML Test Score"): 28 tests in
four categories (Data / Model / ML Infrastructure / Monitoring, 7 each). Even
at Google, "none of these tests was implemented by more than 80% of teams".
No competitor productizes the rubric and NOBODY — including us — passes all 28
from stored platform evidence. This score therefore NEVER claims full Breck
coverage: it counts only the Breck tests this platform can evidence from
STORED, REPLAYABLE state, and labels itself with that count everywhere:
"ML-readiness score (Breck-aligned, covering X of 28 tests)".

Evidence surfaces (all deterministic, all stored):
  * Data / Model slots — the sqlite-cached harness run per (dataset, version)
    (the run every ingest seeds), through the FROZEN mapping below;
  * Infrastructure slot — Breck Infra-1 "Training is reproducible": the
    deterministic ``verify_training_run`` replay of every stored training
    report (``<dataset>/models/<manifest>-<N>.json``);
  * Monitoring slots — stored ``monitor_model`` result files
    (``<dataset>/models/monitor*.json``, e.g. written by
    ``studio monitor ... --output``): input-drift checks (Breck N2) and
    prediction-quality alerts + observed outcomes (Breck N7).

Determinism contract (locked by tests): the score is a pure function of stored
state — same stored runs/reports/monitor files -> byte-identical score, in
this process or any other. The infra replay re-fits the recorded model and is
deterministic; dependency-version drift is REPORTED as environment warnings,
never silently ignored.

Honest limitation, by design: some model-category gates are MANDATES (the
temporal-validation mandate fires on any timestamp column, the
class-imbalance metric mandate on rare outcomes...) — they fail until the
discipline they mandate is followed, so a dataset whose shape triggers a
mandate caps below the top band even when the data is clean. That is the
Breck reading: a mandated test that has not been performed has not passed.

Scoring (Breck-shaped, honestly narrowed): each covered Breck test slot earns
1 point when its evidence currently passes, else 0. ``score`` is covered tests
passing; ``covered`` is how many of the 28 the platform can speak to for THIS
dataset; the label always shows both. We do NOT compute Breck's
minimum-of-categories over 7 — our per-category coverage is not the full 7
tests, so that formula would overstate; per-category covered/passing is
reported instead, with the gaps named.

FROZEN MAPPING — gate ids -> Breck category (published verbatim; pinned by
test_wave1_ml_test_score.py against the live harness catalogs; no gate maps
to infrastructure/monitoring — those categories are evidenced by the
verify_training_run and monitor_model joins, not by ingest-time gates)::

    GATE_BRECK_CATEGORIES = {
        # -- data: schema expectations / invariants / hygiene (Breck Data 1)
        "gen_gate_empty_or_constant": "data",
        "gen_gate_high_missingness": "data",
        "unbalanced_debits_credits": "data",
        "segregation_of_duties_violation": "data",
        "missing_gl_or_voucher_id": "data",
        "multi_currency_unnormalized": "data",
        "backdated_or_future_posting_anomaly": "data",
        "sign_convention_inconsistency": "data",
        "duplicate_invoice_or_payment": "data",
        "three_way_match_bypass": "data",
        "voucher_sequence_gap": "data",
        "physiological_vital_sign_impossibility": "data",
        "informative_missingness_lab_orders": "data",
        "claims_upcoding_or_allowed_exceeds_billed": "data",
        "BNK-GATE-02": "data",
        "BNK-GATE-03": "data",
        "BNK-GATE-04": "data",
        "ECM-GATE-02": "data",
        "ECM-GATE-04": "data",
        "ECM-GATE-05": "data",
        "HR-GATE-04": "data",
        "HR-GATE-06": "data",
        "HR-GATE-07": "data",
        "SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP": "data",
        "SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME": "data",
        "SC_GATE_04_BOM_UOM_MISMATCH": "data",
        "SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION": "data",
        "TS_GATE_01_TIMESTAMP_INDEX": "data",
        "TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES": "data",
        "TS_GATE_06_TEMPORAL_GRID_COMPLETENESS": "data",
        # -- data: features adhere to meta-level requirements (Breck Data 4:
        #    leakage / proxy / post-outcome features that must be excluded)
        "BNK-GATE-01": "data",
        "ECM-GATE-01": "data",
        "HR-GATE-01": "data",
        "discharge_post_outcome_leakage": "data",
        "clinician_action_proxy_feature": "data",
        "SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE": "data",
        # -- data: pipeline privacy controls (Breck Data 5)
        "hipaa_phi_unmasked_identifier": "data",
        "HR-GATE-05": "data",
        # -- model: evaluation validity (splits, metrics, fairness, censoring)
        "BNK-GATE-05": "model",
        "BNK-GATE-06": "model",
        "BNK-GATE-07": "model",
        "ECM-GATE-03": "model",
        "ECM-GATE-06": "model",
        "patient_level_group_kfold_enforcement": "model",
        "survival_right_censoring_analysis_mandate": "model",
        "class_imbalance_metric_mandate": "model",
        "outcome_calibration_metric_mandate": "model",
        "temporal_validation_mandate": "model",
        "HR-GATE-02": "model",
        "HR-GATE-03": "model",
        "SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD": "model",
        "TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD": "model",
        "TS_GATE_04_ZERO_INFLATION_MAPE_TRAP": "model",
        "TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY": "model",
        "TS_GATE_07_PROBABILISTIC_EVALUATION": "model",
        "TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE": "model",
        "TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF": "model",
        "TS_GATE_10_SKILL_VS_BASELINE_FAMILY": "model",
    }
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = [
    "BRECK_TEST_SLOTS",
    "BRECK_TESTS",
    "GATE_BRECK_CATEGORIES",
    "SCORE_LABEL_MAX_COVERAGE",
    "compute_ml_test_score",
    "score_label",
]

#: The frozen gate-id -> Breck category mapping. Pinned by test against the
#: live harness catalogs; ANY new harness gate must be added here (the test
#: fails until it is) — that is the point of freezing it.
GATE_BRECK_CATEGORIES: dict[str, str] = {
    # -- data: schema expectations / invariants / hygiene (Breck Data 1)
    "gen_gate_empty_or_constant": "data",
    "gen_gate_high_missingness": "data",
    "unbalanced_debits_credits": "data",
    "segregation_of_duties_violation": "data",
    "missing_gl_or_voucher_id": "data",
    "multi_currency_unnormalized": "data",
    "backdated_or_future_posting_anomaly": "data",
    "sign_convention_inconsistency": "data",
    "duplicate_invoice_or_payment": "data",
    "three_way_match_bypass": "data",
    "voucher_sequence_gap": "data",
    "physiological_vital_sign_impossibility": "data",
    "informative_missingness_lab_orders": "data",
    "claims_upcoding_or_allowed_exceeds_billed": "data",
    "BNK-GATE-02": "data",
    "BNK-GATE-03": "data",
    "BNK-GATE-04": "data",
    "ECM-GATE-02": "data",
    "ECM-GATE-04": "data",
    "ECM-GATE-05": "data",
    "HR-GATE-04": "data",
    "HR-GATE-06": "data",
    "HR-GATE-07": "data",
    "SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP": "data",
    "SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME": "data",
    "SC_GATE_04_BOM_UOM_MISMATCH": "data",
    "SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION": "data",
    "TS_GATE_01_TIMESTAMP_INDEX": "data",
    "TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES": "data",
    "TS_GATE_06_TEMPORAL_GRID_COMPLETENESS": "data",
    # -- data: features adhere to meta-level requirements (Breck Data 4)
    "BNK-GATE-01": "data",
    "ECM-GATE-01": "data",
    "HR-GATE-01": "data",
    "discharge_post_outcome_leakage": "data",
    "clinician_action_proxy_feature": "data",
    "SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE": "data",
    # -- data: pipeline privacy controls (Breck Data 5)
    "hipaa_phi_unmasked_identifier": "data",
    "HR-GATE-05": "data",
    # -- model: evaluation validity (splits, metrics, fairness, censoring)
    "BNK-GATE-05": "model",
    "BNK-GATE-06": "model",
    "BNK-GATE-07": "model",
    "ECM-GATE-03": "model",
    "ECM-GATE-06": "model",
    "patient_level_group_kfold_enforcement": "model",
    "survival_right_censoring_analysis_mandate": "model",
    "class_imbalance_metric_mandate": "model",
    "outcome_calibration_metric_mandate": "model",
    "temporal_validation_mandate": "model",
    "HR-GATE-02": "model",
    "HR-GATE-03": "model",
    "SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD": "model",
    "TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD": "model",
    "TS_GATE_04_ZERO_INFLATION_MAPE_TRAP": "model",
    "TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY": "model",
    "TS_GATE_07_PROBABILISTIC_EVALUATION": "model",
    "TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE": "model",
    "TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF": "model",
    "TS_GATE_10_SKILL_VS_BASELINE_FAMILY": "model",
}

#: Breck's canonical 28 tests (4 categories x 7), verbatim from the 2017
#: paper — the labeling anchor; the score only ever claims a subset.
BRECK_TESTS: dict[str, list[str]] = {
    "data": [
        "Feature expectations are captured in a schema",
        "All features are beneficial",
        "No feature's cost is too much",
        "Features adhere to meta-level requirements",
        "The data pipeline has appropriate privacy controls",
        "New features can be added quickly",
        "All input feature code is tested",
    ],
    "model": [
        "Model specs are reviewed and submitted",
        "Offline and online metrics correlate",
        "All hyperparameters have been tuned",
        "The impact of model staleness is known",
        "A simpler model is not better",
        "Model quality is sufficient on important data slices",
        "The model is tested for considerations of inclusion",
    ],
    "infrastructure": [
        "Training is reproducible",
        "Model specs are unit tested",
        "The ML pipeline is integration tested",
        "Model quality is validated before serving",
        "The model is debuggable",
        "Models are canaried before serving",
        "Serving models can be rolled back",
    ],
    "monitoring": [
        "Dependency changes result in notification",
        "Data invariants hold for inputs",
        "Training and serving are not skewed",
        "Models are not too stale",
        "Models are numerically stable",
        "Computing performance has not regressed",
        "Prediction quality has not regressed",
    ],
}

#: The gate sub-buckets behind each Breck test slot (subsets of the category
#: mapping above). Slot -> gate ids. A slot is COVERED for a dataset when at
#: least one of its gates ran (or, for the join slots, a stored artifact
#: exists), and PASSES when none of its evidence fails.
DATA_META_GATES = frozenset(
    {"BNK-GATE-01", "ECM-GATE-01", "HR-GATE-01", "discharge_post_outcome_leakage",
     "clinician_action_proxy_feature", "SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE"}
)
DATA_PRIVACY_GATES = frozenset({"hipaa_phi_unmasked_identifier", "HR-GATE-05"})
DATA_SCHEMA_GATES = frozenset(
    gate for gate, category in GATE_BRECK_CATEGORIES.items()
    if category == "data" and gate not in DATA_META_GATES and gate not in DATA_PRIVACY_GATES
)
MODEL_GATES = frozenset(
    gate for gate, category in GATE_BRECK_CATEGORIES.items() if category == "model"
)

#: The platform's maximum Breck coverage: 7 of the 28 tests (see docstring).
SCORE_LABEL_MAX_COVERAGE = 7

_BRECK_TEST_INDEX = {
    "data": BRECK_TESTS["data"],
    "model": BRECK_TESTS["model"],
    "infrastructure": BRECK_TESTS["infrastructure"],
    "monitoring": BRECK_TESTS["monitoring"],
}


def score_label(covered: int) -> str:
    """The honest label every surface must use — never 'ML Test Score' alone."""
    return f"ML-readiness score (Breck-aligned, covering {covered} of 28 tests)"


def _gate_slot(slot_id: str, category: str, breck_test: str, gate_ids: frozenset,
               alignment: str = "direct") -> dict[str, Any]:
    return {
        "slot": slot_id,
        "category": category,
        "breck_test": breck_test,
        "alignment": alignment,
        "gates": sorted(gate_ids),
    }


#: The seven Breck test slots the platform can evidence (frozen; the score's
#: shape). ``alignment`` records how honestly each maps to Breck's test.
BRECK_TEST_SLOTS: dict[str, dict[str, Any]] = {
    "data_schema_expectations": _gate_slot(
        "data_schema_expectations", "data", _BRECK_TEST_INDEX["data"][0], DATA_SCHEMA_GATES),
    "data_meta_level_requirements": _gate_slot(
        "data_meta_level_requirements", "data", _BRECK_TEST_INDEX["data"][3], DATA_META_GATES),
    "data_privacy_controls": _gate_slot(
        "data_privacy_controls", "data", _BRECK_TEST_INDEX["data"][4], DATA_PRIVACY_GATES),
    "model_slice_quality": _gate_slot(
        "model_slice_quality", "model", _BRECK_TEST_INDEX["model"][5], MODEL_GATES,
        alignment=(
            "approximate: the model gates evidence that evaluation is leakage-free, "
            "split-correct and metric-honest (a precondition for slice-quality claims), "
            "not that quality is sufficient on any particular slice"
        )),
    "infra_training_reproducible": {
        "slot": "infra_training_reproducible",
        "category": "infrastructure",
        "breck_test": _BRECK_TEST_INDEX["infrastructure"][0],
        "alignment": "direct",
        "evidence": "verify_training_run deterministic replay of every stored training report",
    },
    "monitor_input_invariants": {
        "slot": "monitor_input_invariants",
        "category": "monitoring",
        "breck_test": _BRECK_TEST_INDEX["monitoring"][1],
        "alignment": "direct",
        "evidence": "stored monitor_model result data-drift checks (compare_versions replay)",
    },
    "monitor_prediction_quality": {
        "slot": "monitor_prediction_quality",
        "category": "monitoring",
        "breck_test": _BRECK_TEST_INDEX["monitoring"][6],
        "alignment": "direct",
        "evidence": (
            "stored monitor_model outcome re-scoring and prediction-distribution "
            "PSI alerts (no alerts and observed outcomes required to pass)"
        ),
    },
}


def _slot_gate_ids(slot_id: str) -> frozenset:
    return frozenset(BRECK_TEST_SLOTS[slot_id].get("gates") or [])


def _resolve_version(lake: Any, name: str, version: Any) -> int:
    if version is None:
        return lake.latest_version(name)
    try:
        version = int(version)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"version must be an int or None, got {version!r}") from exc
    if version < 1 or not lake._version_exists(name, version):
        raise ValueError(
            f"dataset {name!r} has no version {version} "
            f"(available: {lake._available_versions(name)})"
        )
    return version


def _models_dir(lake: Any, name: str) -> Path:
    return Path(lake._dataset_dir(name)) / "models"


def _stored_training_reports(lake: Any, name: str) -> list[dict[str, Any]]:
    """Stored train_model reports: {report, manifest, path}, sorted by path name."""
    from libs.harness_core.training_split import SplitManifest

    models = _models_dir(lake, name)
    if not models.is_dir():
        return []
    manifests: dict[str, Any] = {}
    manifests_dir = Path(lake._dataset_dir(name)) / "manifests"
    if manifests_dir.is_dir():
        for path in sorted(manifests_dir.glob("*.json")):
            try:
                manifest = SplitManifest.model_validate_json(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            manifests[manifest.manifest_hash] = manifest
    reports = []
    for path in sorted(models.glob("*.json")):
        if path.name.startswith("monitor"):
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        manifest = manifests.get(report.get("manifest_hash")) if isinstance(report, dict) else None
        if manifest is None:
            continue
        reports.append({"report": report, "manifest": manifest, "path": path})
    return reports


def _stored_monitor_results(lake: Any, name: str) -> list[dict[str, Any]]:
    """Stored monitor_model result files (models/monitor*.json), sorted by name."""
    models = _models_dir(lake, name)
    results: list[dict[str, Any]] = []
    if not models.is_dir():
        return results
    for path in sorted(models.glob("monitor*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(payload, dict) and "manifest_hash" in payload and "candidate_version" in payload:
            results.append(payload)
    return results


def _replay_reports(lake: Any, name: str, reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Breck Infra-1: re-derive every stored training report deterministically."""
    from studio.trainer import verify_training_run

    failures: list[dict[str, Any]] = []
    warnings: list[str] = []
    for record in reports:
        manifest = record["manifest"]
        label = record["path"].name
        try:
            rows = lake.get_snapshot_rows(name, manifest.version)
            # meter_replay=False: scoring is a read-only replay, not a holdout consult.
            warnings.extend(
                f"{label}: {warning}"
                for warning in verify_training_run(rows, manifest, record["report"], meter_replay=False)
            )
        except Exception as exc:  # noqa: BLE001 — a broken artifact is a failing test
            failures.append({"report": label, "error": f"{type(exc).__name__}: {exc}"[:300]})
    return {"replayed": len(reports), "failures": failures, "environment_warnings": sorted(set(warnings))}


def compute_ml_test_score(lake: Any, name: str, version: Any = None) -> dict[str, Any]:
    """The ML-readiness score for one dataset version (deterministic; see docstring).

    Raises the lake's own ValueError for unknown datasets/versions.
    """
    name = lake._validate_name(name)
    lake._require_dataset(name)
    version = _resolve_version(lake, name, version)

    notes: list[str] = []
    run = lake._load_run(name, version, "all")
    gates = [gate for gate in (run or {}).get("gates") or [] if isinstance(gate, dict)]
    if run is None:
        notes.append(
            "no cached harness run for this version (never stored, or the engine "
            "fingerprint changed since) — run run_harness; data/model slots are "
            "uncovered until it exists"
        )
    run_gates = {str(gate.get("gate_id")): gate for gate in gates}

    unmapped = sorted(set(run_gates) - set(GATE_BRECK_CATEGORIES))
    if unmapped:
        notes.append(
            f"{len(unmapped)} gate id(s) in the stored run are outside the frozen "
            f"Breck mapping and are not scored: {unmapped}"
        )

    failing_gates = [
        {
            "gate_id": gate.get("gate_id"),
            "severity": gate.get("severity"),
            "details": str(gate.get("details") or "")[:200],
        }
        for gate in gates
        if not gate.get("passed")
    ]
    failing_gates.sort(key=lambda item: str(item.get("gate_id")))

    slots: dict[str, dict[str, Any]] = {}

    # ---- Data / Model slots from the cached run through the frozen mapping
    for slot_id in ("data_schema_expectations", "data_meta_level_requirements",
                    "data_privacy_controls", "model_slice_quality"):
        gate_ids = _slot_gate_ids(slot_id)
        present = sorted(gate_id for gate_id in gate_ids if gate_id in run_gates)
        entry: dict[str, Any] = {
            "category": BRECK_TEST_SLOTS[slot_id]["category"],
            "breck_test": BRECK_TEST_SLOTS[slot_id]["breck_test"],
            "alignment": BRECK_TEST_SLOTS[slot_id]["alignment"],
            "gates_present": present,
            "gates_failing": sorted(
                gate_id for gate_id in present if not run_gates[gate_id].get("passed")
            ),
        }
        entry["covered"] = bool(present)
        entry["passing"] = bool(present) and not entry["gates_failing"]
        slots[slot_id] = entry

    # ---- Infrastructure slot: the verify_training_run replay
    reports = _stored_training_reports(lake, name)
    replay = _replay_reports(lake, name, reports)
    infra = {
        "category": BRECK_TEST_SLOTS["infra_training_reproducible"]["category"],
        "breck_test": BRECK_TEST_SLOTS["infra_training_reproducible"]["breck_test"],
        "alignment": BRECK_TEST_SLOTS["infra_training_reproducible"]["alignment"],
        "reports_stored": len(reports),
        "replay_failures": replay["failures"],
        "environment_warnings": replay["environment_warnings"],
    }
    infra["covered"] = bool(reports)
    infra["passing"] = bool(reports) and not replay["failures"]
    if replay["environment_warnings"]:
        notes.append(
            "dependency drift between the recorded training environment and this "
            "engine is reported in infrastructure.environment_warnings; the replay "
            "still decides the slot"
        )
    slots["infra_training_reproducible"] = infra

    # ---- Monitoring slots: stored monitor_model results
    monitors = _stored_monitor_results(lake, name)
    input_failures: list[str] = []
    for result in monitors:
        for check in (result.get("data_drift") or {}).get("checks") or []:
            if isinstance(check, dict) and not check.get("passed") \
                    and check.get("severity") in ("blocker", "warning"):
                input_failures.append(
                    f"v{result.get('candidate_version')}: {check.get('gate_id')} "
                    f"on {check.get('affected_columns')}"
                )
    observed = [result for result in monitors
                if (result.get("outcomes") or {}).get("status") in ("observed", "partially_observed")]
    monitor_input = {
        "category": BRECK_TEST_SLOTS["monitor_input_invariants"]["category"],
        "breck_test": BRECK_TEST_SLOTS["monitor_input_invariants"]["breck_test"],
        "alignment": BRECK_TEST_SLOTS["monitor_input_invariants"]["alignment"],
        "covered": bool(monitors),
        "passing": bool(monitors) and not input_failures,
        "results_stored": len(monitors),
        "failures": sorted(set(input_failures)),
    }
    quality_alerts = sorted({alert for result in monitors for alert in result.get("alerts") or []})
    monitor_quality = {
        "category": BRECK_TEST_SLOTS["monitor_prediction_quality"]["category"],
        "breck_test": BRECK_TEST_SLOTS["monitor_prediction_quality"]["breck_test"],
        "alignment": BRECK_TEST_SLOTS["monitor_prediction_quality"]["alignment"],
        "covered": bool(monitors),
        "passing": bool(monitors) and not quality_alerts and bool(observed),
        "results_stored": len(monitors),
        "alerts": quality_alerts,
        "note": (
            "passing requires observed outcomes (labels arrived) and no "
            "prediction/calibration-drift alerts; unavailable labels leave the "
            "quality slot failing — honest, not punitive"
        ),
    }
    slots["monitor_input_invariants"] = monitor_input
    slots["monitor_prediction_quality"] = monitor_quality

    covered = sum(1 for slot in slots.values() if slot.get("covered"))
    passing = sum(1 for slot in slots.values() if slot.get("covered") and slot.get("passing"))

    categories = {
        category: {
            "covered": sum(1 for slot in slots.values()
                           if slot.get("category") == category and slot.get("covered")),
            "passing": sum(1 for slot in slots.values()
                           if slot.get("category") == category
                           and slot.get("covered") and slot.get("passing")),
        }
        for category in ("data", "model", "infrastructure", "monitoring")
    }

    if covered < SCORE_LABEL_MAX_COVERAGE:
        missing = sorted(
            slot_id for slot_id, slot in slots.items() if not slot.get("covered")
        )
        notes.append(
            f"this dataset has stored evidence for {covered} of the "
            f"{SCORE_LABEL_MAX_COVERAGE} Breck tests the platform can cover "
            f"(missing: {missing}); the other 21 Breck tests have no platform "
            "evidence surface and are never claimed"
        )

    if covered == SCORE_LABEL_MAX_COVERAGE and passing == covered:
        band = "top"
    elif covered == SCORE_LABEL_MAX_COVERAGE:
        band = "degraded"
    else:
        band = "partial"

    return {
        "label": score_label(covered),
        "dataset": name,
        "version": version,
        "score": passing,
        "covered": covered,
        "breck_total": 28,
        "platform_max_coverage": SCORE_LABEL_MAX_COVERAGE,
        "band": band,
        "categories": categories,
        "slots": slots,
        "failing_gates": failing_gates,
        "notes": notes,
    }
