"""Wave 1 trainer gates: adversarial validation wiring (Item 1), the in-loop
target-encoding exclusion (Item 2, trainer side) and the resampling provenance
gate (Item 3), plus the calibration numbers the gate requires.

Evidence anchors:
- Adversarial validation: FastML/Numerai (train/test separated with AUC 0.87 ->
  build validation from the most test-like rows); Uber MaLTA (+3.9% test AUC
  from pruning drift features; a ~100% AUC across time snapshots = concept
  drift flag); IEEE-CIS 1st place: adversarial AUC=1 is client turnover
  (entity/population shift), NOT concept drift — seen-client AUC 0.997 vs
  0.921 on unseen UIDs; Jost's fraud case: the top separating feature WAS the
  leak (TransactionDT, AUC 0.917 -> 0.906 without it).
- Resampling provenance: JAMIA 2022 (Elor et al.) — resampling damages the
  calibration intercept (<= -4.5 at 1% prevalence) with no AUROC gain; the
  gate is provenance-based (SMOTE interpolates, so duplicate/row screens
  cannot see it) and class-WEIGHT training is never resampling.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

# The 48-control threshold measurement imports the ablation corpus builder;
# tests/ is on sys.path during collection, but this module may be imported
# first — bootstrap it exactly like tests/test_harness_ablation.py does.
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_harness_ablation import SEEDS as ABLATION_SEEDS, build_ablation_corpus  # noqa: E402

from libs.harness_core.training_split import build_split_manifest  # noqa: E402
from studio.lineage import new_entry  # noqa: E402
from studio.trainer import (  # noqa: E402
    ResamplingCalibrationAB,
    TrainingConfig,
    _adversarial_validation,
    _resampling_lineage_actions,
    leakage_exclusions,
    scores,
    train_baseline,
)

#: The ablation corpus targets by flaw type (banking / clinical / HR bases).
_CONTROL_TARGETS = {
    "a_target_leakage_post_outcome": "is_default",
    "b_entity_overlap_random_split": "in_hospital_mortality",
    "c_duplicates_across_split": "attrition",
    "d_sentinel_string_missingness": "in_hospital_mortality",
    "e_near_perfect_separation": "is_default",
    "f_numeric_sentinel_codes": "is_default",
    "g_post_outcome_temporal": "in_hospital_mortality",
    "h_target_misidentification": "is_default",
    "i_out_of_loop_target_statistics": "is_default",
}


def _ledger(tmp_path: Path) -> Path:
    return tmp_path / "ledger.sqlite"


def _credit_rows(seed: str, n: int = 160, per_merchant: int = 4) -> list[dict[str, Any]]:
    """Banking-style rows whose outcome depends only on fico/dti (merchant is noise)."""
    import math

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for index in range(n):
        fico = rng.randint(560, 820)
        dti = round(rng.uniform(4, 42), 1)
        p = 1.0 / (1.0 + math.exp(-(0.006 * (650 - fico) + 0.03 * dti - 2.2)))
        rows.append({"fico_score": fico, "dti_ratio": dti,
                     "merchant": f"M{rng.randrange(max(6, n // per_merchant)):02d}",
                     "is_default": int(rng.random() < p)})
    return rows


def _plant_train_partition_te(rows: list[dict[str, Any]], column: str = "merchant_te",
                             source: str = "merchant", target: str = "is_default"):
    """The canonical in-loop error: target-encode the TRAINING table.

    Returns (rows_with_column, manifest). The split is seed-deterministic, so a
    provisional manifest yields the final train indices (the user splits, encodes
    the train part, then hands the trainer the whole snapshot).
    """
    provisional = build_split_manifest("te_gate_probe", 1, rows, target=target)
    train = [rows[i] for i in provisional.train_indices]
    sums: dict[str, list[int]] = {}
    for row in train:
        bucket = sums.setdefault(row[source], [0, 0])
        bucket[0] += row[target]
        bucket[1] += 1
    means = {level: total / count for level, (total, count) in sums.items()}
    prior = sum(row[target] for row in train) / len(train)
    planted = [dict(row) for row in rows]
    for row in planted:
        row[column] = means.get(row[source], prior)
    return planted, build_split_manifest("te_gate_probe", 1, planted, target=target)


# ---------------------------------------------------------------------------
# Item 1 — adversarial validation wired into the trainer
# ---------------------------------------------------------------------------

def _month_rows(seed: str, n: int, months: int, era: Callable[[int, random.Random], float] | None = None) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for index in range(n):
        month = index * months // n + 1  # rows ordered by month: a real timeline
        row: dict[str, Any] = {
            "event_day": f"2026-{month:02d}-{rng.randint(1, 28):02d}",
            "noise_a": rng.gauss(0, 1),
            "noise_b": rng.gauss(0, 1),
            "is_default": int(rng.random() < 0.3),
        }
        if era is not None:
            row["era_score"] = era(month, rng)
        rows.append(row)
    return rows


def test_adversarial_validation_in_distribution_is_silent(tmp_path) -> None:
    """FastML's Santander case: indistinguishable partitions -> AUC ~ 0.5, no note."""
    rows = _month_rows("iid", 720, 12)
    manifest = build_split_manifest("adv_iid", 1, rows, target="is_default", time_column="event_day")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["noise_a", "noise_b"]), holdout_ledger=_ledger(tmp_path))
    block = report["adversarial_validation"]
    assert block["status"] == "silent"
    assert block["note"] is None
    assert 0.3 <= block["auc"] <= 0.7  # measured 0.47
    assert block["note"] not in report["warnings"]


def test_adversarial_validation_flags_numerai_style_shift_with_top_feature(tmp_path) -> None:
    """Numerai-style covariate shift: era_score drifts over the timeline.

    Measured: AUC 0.87 with era_score as the top separating feature — the
    informational drift framing, never an alarm (not in warnings, no block).
    """
    rows = _month_rows("numerai", 720, 12, era=lambda month, rng: rng.gauss(0.35 * month, 1.0))
    manifest = build_split_manifest("adv_numerai", 1, rows, target="is_default",
                                    time_column="event_day", cutoff="2026-08-01")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["era_score", "noise_a", "noise_b"]),
        holdout_ledger=_ledger(tmp_path))
    block = report["adversarial_validation"]
    assert block["auc"] >= 0.8                          # the shift is detectable
    assert block["status"] == "temporal_drift"
    assert block["top_features"][0]["column"] == "era_score"  # the shifted column leads
    assert "expected temporal drift" in block["note"]
    assert "never a block" in block["note"]
    assert block["note"] not in report["warnings"]      # informational, no alarm
    assert all("adversarial" not in warning for warning in report["warnings"])


def test_adversarial_validation_entity_shift_names_identifier_leak_suspects(tmp_path) -> None:
    """IEEE-CIS population turnover: the client base changes radically over time.

    Early months are one client population (card_uid ~ 1xx), the test era a
    disjoint one (card_uid ~ 9xxx): near-1.0 separation, and the identifier-ish
    top features surface in warnings as leak suspects (Jost: TransactionDT).
    """
    rng = random.Random("turnover")
    rows: list[dict[str, Any]] = []
    for index in range(720):
        month = index * 12 // 720 + 1
        if month >= 9:
            uid, spend, region = 9000 + rng.randint(0, 999), rng.gauss(400, 50), rng.choice([7, 8, 9])
        else:
            uid, spend, region = 100 + rng.randint(0, 999), rng.gauss(90, 15), rng.choice([1, 2, 3])
        rows.append({"event_day": f"2026-{month:02d}-{rng.randint(1, 28):02d}",
                     "card_uid": uid, "avg_spend": round(spend, 2), "region_code": region,
                     "is_default": int(rng.random() < 0.3)})
    manifest = build_split_manifest("adv_turnover", 1, rows, target="is_default",
                                    time_column="event_day", cutoff="2026-09-01")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["avg_spend", "region_code"]), holdout_ledger=_ledger(tmp_path))
    block = report["adversarial_validation"]
    assert block["auc"] >= 0.95
    assert block["status"] == "entity_shift"
    assert "card_uid" in block["note"]                    # the top feature is named
    assert "client turnover" in block["note"]
    assert any(block["note"] in warning for warning in report["warnings"])


def test_adversarial_validation_clean_controls_stay_below_the_entity_shift_bar(tmp_path) -> None:
    """The Item 1 threshold resolution, re-measured: the ablation CLEAN controls
    (6 seeds x 9 types — the 48 pre-Wave-1 controls the thresholds were resolved
    on, plus Wave 1's own type (i) control) through the same seeded splits
    train_baseline builds. Measured distribution: AUC 0.32-0.60, median 0.47 —
    48/48 pre-Wave-1 controls silent. Requirement: 0% findings above the
    near-1.0 entity-shift bar.

    Wave 2 extended the ablation corpus to 18 types (108 clean controls), but
    this measurement stays scoped to the Wave-1 controls the trainer
    thresholds were resolved on: every Wave-1 type carries an ML target
    column, while the Wave-2 detection bases (AP invoices, A/B sessions,
    inventory, store panels, hiring) intentionally do not.
    """
    from studio.trainer import _ADVERSARIAL_ENTITY_SHIFT_AUC

    above_bar = 0
    statuses: list[str] = []
    controls = [
        v
        for v in build_ablation_corpus(ABLATION_SEEDS)
        if not v.is_flawed and v.flaw_type in _CONTROL_TARGETS
    ]
    assert len(controls) == 54
    for variant in controls:
        target = _CONTROL_TARGETS[variant.flaw_type]
        manifest = build_split_manifest(variant.variant_id, 1, variant.rows, target=target)
        block = _adversarial_validation([variant.rows[i] for i in manifest.train_indices],
                                        [variant.rows[i] for i in manifest.test_indices], manifest)
        statuses.append(block["status"])
        if (block["auc"] or 0.0) >= _ADVERSARIAL_ENTITY_SHIFT_AUC or block["status"] == "entity_shift":
            above_bar += 1
    assert above_bar == 0, f"{above_bar} clean controls crossed the entity-shift bar"
    assert set(statuses) == {"silent"}, "every clean control must be silent (measured: 48/48 pre-Wave-1)"


def test_adversarial_validation_block_is_deterministic(tmp_path) -> None:
    rows = _month_rows("determinism", 480, 12, era=lambda month, rng: rng.gauss(0.3 * month, 1.0))
    manifest = build_split_manifest("adv_determinism", 1, rows, target="is_default",
                                    time_column="event_day", cutoff="2026-08-01")
    config = TrainingConfig(task="classification", features=["noise_a", "noise_b"])
    first = train_baseline(rows, manifest, config, holdout_ledger=_ledger(tmp_path))["adversarial_validation"]
    second = train_baseline(rows, manifest, config, holdout_ledger=_ledger(tmp_path))["adversarial_validation"]
    assert first == second


def test_adversarial_validation_degrades_gracefully_without_sklearn(monkeypatch, tmp_path) -> None:
    """No scikit-learn -> shift's own graceful fallback -> screen unavailable, silent."""
    rows = _month_rows("nosk", 240, 12)
    manifest = build_split_manifest("adv_nosk", 1, rows, target="is_default", time_column="event_day")
    # The submodules shift._adversarial imports must fail even when a previous
    # test already imported them: None in sys.modules halts any (re)import.
    for module in ("sklearn", "sklearn.ensemble", "sklearn.metrics", "sklearn.model_selection"):
        monkeypatch.setitem(sys.modules, module, None)
    block = _adversarial_validation([rows[i] for i in manifest.train_indices],
                                    [rows[i] for i in manifest.test_indices], manifest)
    assert block["status"] == "unavailable"
    assert block["auc"] is None
    assert block["note"] is None


# ---------------------------------------------------------------------------
# Item 2 — the in-loop TE fingerprint gate at the trainer level
# ---------------------------------------------------------------------------

def test_trainer_excludes_in_loop_te_unless_confirmed(tmp_path) -> None:
    rows, manifest = _plant_train_partition_te(_credit_rows("trainer_te"))
    # Excluded by default, named in the error, with the escape hatch explained.
    with pytest.raises(ValueError, match="merchant_te"):
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["fico_score", "merchant_te"]), holdout_ledger=_ledger(tmp_path))
    # confirmed_features: the existing escape hatch keeps it trainable.
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["fico_score", "merchant_te"],
        confirmed_features=["merchant_te"]), holdout_ledger=_ledger(tmp_path))
    assert report["selected"]


def test_trainer_stays_silent_on_platform_encoder_oof_columns(tmp_path) -> None:
    """Regression: the same information encoded by studio's Encoder trains freely."""
    pd = pytest.importorskip("pandas")
    from studio import Encoder

    encoded = Encoder(target="is_default").fit_transform(pd.DataFrame(_credit_rows("enc_oof", 400, 8)))
    rows = encoded.to_dict("records")
    manifest = build_split_manifest("te_encoder_gate", 1, rows, target="is_default")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["fico_score", "merchant_te"]), holdout_ledger=_ledger(tmp_path))
    assert report["selected"]
    assert not any("merchant_te" in warning for warning in report["warnings"])


def test_leakage_exclusions_branch_handles_the_fingerprint_finding() -> None:
    from studio.trainer import harness_payload

    # The dataset-level screen computes level means over the rows it is handed:
    # plant the global encoding over the whole table for this branch test.
    base = _credit_rows("branch_te")
    sums: dict[str, list[int]] = {}
    for row in base:
        bucket = sums.setdefault(row["merchant"], [0, 0])
        bucket[0] += row["is_default"]
        bucket[1] += 1
    means = {level: total / count for level, (total, count) in sums.items()}
    planted = [dict(row, merchant_te=means[row["merchant"]]) for row in base]
    payload = harness_payload("te_branch_probe", planted, "is_default")
    exclusions = leakage_exclusions(payload)
    assert "merchant_te" in exclusions
    assert "in-loop target encoding" in exclusions["merchant_te"]
    assert "merchant" in exclusions["merchant_te"]
    # The escape hatch applies to this screen exactly like the AUROC tiers.
    confirmed = leakage_exclusions(payload, confirmed=["merchant_te"])
    assert "merchant_te" not in confirmed


# ---------------------------------------------------------------------------
# Item 3 — resampling provenance gate
# ---------------------------------------------------------------------------

_CALIBRATION_EVIDENCE = {
    "resampled": {"brier": 0.19, "calibration_slope": 0.87, "calibration_intercept": -4.6},
    "unresampled": {"brier": 0.17, "calibration_slope": 1.02, "calibration_intercept": 0.05},
}


def _clean_credit_manifest():
    rows = _credit_rows("resample_gate")
    manifest = build_split_manifest("resample_gate", 1, rows, target="is_default")
    return rows, manifest


def test_resampling_lineage_without_evidence_warns(tmp_path) -> None:
    rows, manifest = _clean_credit_manifest()
    lineage = [new_entry("credit", "trim_strings"), new_entry("credit", "smote_synthesize", params={"k": 5})]
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["fico_score", "dti_ratio"]),
        lineage=lineage, holdout_ledger=_ledger(tmp_path))
    assert report["resampling_provenance"]["status"] == "comparison_required"
    assert report["resampling_provenance"]["actions"] == ["smote_synthesize"]
    assert any("resampling" in warning and "smote_synthesize" in warning
               for warning in report["warnings"])
    assert any("calibration" in warning for warning in report["warnings"])


def test_resampling_lineage_with_evidence_is_silent(tmp_path) -> None:
    rows, manifest = _clean_credit_manifest()
    lineage = [new_entry("credit", "oversample_minority_class")]
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["fico_score", "dti_ratio"],
        resampling_calibration_ab=_CALIBRATION_EVIDENCE),
        lineage=lineage, holdout_ledger=_ledger(tmp_path))
    assert report["resampling_provenance"]["status"] == "evidence_attached"
    assert report["resampling_provenance"]["calibration_comparison"] == _CALIBRATION_EVIDENCE
    assert not any("resampling" in warning for warning in report["warnings"])


def test_class_weights_only_lineage_never_flags(tmp_path) -> None:
    """Class-weight training is not resampling: it must never draw the gate."""
    rows, manifest = _clean_credit_manifest()
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["fico_score", "dti_ratio"]),
        lineage=[new_entry("credit", "apply_class_weights", params={"weight_pos": 4.0})],
        holdout_ledger=_ledger(tmp_path))
    assert report["resampling_provenance"] == {"actions": [], "calibration_comparison": None,
                                               "status": "not_resampled"}
    assert not any("resampling" in warning for warning in report["warnings"])


def test_no_lineage_is_silent(tmp_path) -> None:
    rows, manifest = _clean_credit_manifest()
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["fico_score", "dti_ratio"]), holdout_ledger=_ledger(tmp_path))
    assert report["resampling_provenance"]["status"] == "not_resampled"
    assert not any("resampling" in warning for warning in report["warnings"])


def test_resampling_action_matching_is_provenance_based() -> None:
    entries = [
        new_entry("d", "smote_synthesize"),
        new_entry("d", "undersample_majority"),
        {"action_id": "adasyn_boost", "params": {"neighbors": 5}},
        "oversample_rows",
        new_entry("d", "apply_class_weights"),
        new_entry("d", "drop_columns", params={"columns": ["x"]}),
        new_entry("d", "sample_rows", params={"fraction": 0.5}),  # plain subsampling is NOT resampling
    ]
    assert _resampling_lineage_actions(entries) == ["smote_synthesize", "undersample_majority",
                                                    "adasyn_boost", "oversample_rows"]


def test_calibration_evidence_model_round_trips_through_the_config() -> None:
    config = TrainingConfig(task="classification", features=["fico_score"],
                            resampling_calibration_ab=_CALIBRATION_EVIDENCE)
    replayed = TrainingConfig.model_validate(config.model_dump(mode="json"))
    assert replayed == config
    assert isinstance(replayed.resampling_calibration_ab, ResamplingCalibrationAB)
    with pytest.raises(ValueError):
        TrainingConfig(task="classification", features=["fico_score"],
                      resampling_calibration_ab={"resampled": {"brier": 0.2}})  # incomplete arm


# ---------------------------------------------------------------------------
# The calibration numbers the gate requires (scores() upgrade)
# ---------------------------------------------------------------------------

def test_scores_calibration_slope_and_intercept_on_calibrated_predictions() -> None:
    rng = np.random.default_rng(5)
    probabilities = rng.uniform(0.05, 0.95, 4000)
    values = (rng.random(4000) < probabilities).astype(float)
    result = scores(values, probabilities, "classification")
    assert abs(result["calibration_slope"] - 1.0) < 0.2
    assert abs(result["calibration_intercept"]) < 0.2


def test_scores_calibration_intercept_corrects_a_miscalibrated_constant() -> None:
    values = np.zeros(100)
    values[:30] = 1.0  # exactly 30% observed
    overconfident = scores(values, np.full(100, 0.6), "classification")
    # intercept = logit(0.30) - logit(0.60) < 0: the JAMIA-style intercept damage.
    assert overconfident["calibration_intercept"] == pytest.approx(np.log(0.3 / 0.7) - np.log(0.6 / 0.4))
    assert overconfident["calibration_slope"] == 1.0  # unidentifiable on a constant predictor
    calibrated = scores(values, np.full(100, 0.3), "classification")
    assert calibrated["calibration_intercept"] == pytest.approx(0.0)


def test_scores_calibration_reports_none_on_degenerate_labels() -> None:
    degenerate = scores(np.ones(40), np.full(40, 0.9), "classification")
    assert degenerate["calibration_slope"] is None
    assert degenerate["calibration_intercept"] is None
