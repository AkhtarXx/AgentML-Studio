"""Wave 0 ML-eval batch: trainer evaluation upgrades (PR-AUC, review-tier wiring, env stamp).

- PR-AUC: scores() now computes average precision. Saito & Rehmsmeier (2015):
  with identical class-conditional score distributions, AUROC is invariant to a
  prevalence change while PR-AUC is not (its random baseline IS the prevalence)
  — so prevalence is co-reported and few-positive estimates carry an
  instability flag.
- Review tier: AUROC 0.85-0.95 features are excluded by default unless
  confirmed (confirmed_features), mirroring the critical screen; the Studio
  encoder's out-of-fold target maps must stay clean on noise.
- Env stamp: the training report records direct-dependency versions and a
  replay under different versions warns instead of failing.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    _dependency_versions,
    harness_payload,
    leakage_exclusions,
    scores,
    train_baseline,
    verify_training_run,
)


def _rows_for(task: str = "classification", count: int = 80) -> list[dict[str, Any]]:
    return [
        {"event_day": f"2026-01-{index // 4 + 1:02d}", "measurement": index % 10 + index / 1000,
         "segment": ("a", "b")[index % 2], "noise": (index * 29) % 17,
         # Label noise (index % 7 == 0) keeps 'measurement' below the AUROC leakage bar.
         "outcome": int((index % 10 >= 5) != (index % 7 == 0)) if task == "classification" else 2 * (index % 10) + .2 * (index % 2)}
        for index in range(count)
    ]


def _tiered_rows() -> list[dict[str, Any]]:
    """Same construction as tests/test_wave0_mleval_screens._tiered_rows.

    Fit-partition (trainer-screened) rank-AUROCs: leak_hi 0.9659 (critical),
    score_mid 0.9051 and score_mid2 0.8858 (review band), clean_noise ~0.5.
    """
    rows = [
        {"leak_hi": float(i), "score_mid": float(i), "score_mid2": float(i),
         "clean_noise": (i * 137 % 101) / 7.0, "is_default": 0}
        for i in range(120)
    ]
    rows += [
        {"leak_hi": 105.0 + i, "score_mid": 94.0 + i, "score_mid2": 91.0 + i,
         "clean_noise": (i * 29 % 101) / 7.0, "is_default": 1}
        for i in range(30)
    ]
    return rows


# ---------------------------------------------------------------------------
# Item 2 — PR-AUC (average precision) in scores()
# ---------------------------------------------------------------------------

def test_scores_pr_auc_is_standard_average_precision() -> None:
    values = np.array([1.0, 0.0, 1.0, 0.0])
    predictions = np.array([0.9, 0.9, 0.2, 0.1])
    result = scores(values, predictions, "classification")
    # Distinct thresholds: 0.9 -> precision 1/2 at recall 1/2; 0.2 -> precision 2/3 at recall 1.
    assert result["pr_auc"] == pytest.approx(0.5 * 0.5 + 0.5 * (2 / 3))
    assert result["pr_auc_unstable"] is True  # 2 positives < 20


def test_scores_pr_auc_matches_scikit_learn_average_precision() -> None:
    pytest.importorskip("sklearn")
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(3)
    predictions = rng.integers(0, 20, 400) / 20  # heavy ties
    values = (rng.random(400) < predictions / 1.21).astype(float)
    assert scores(values, predictions, "classification")["pr_auc"] == pytest.approx(
        average_precision_score(values, predictions), rel=1e-9
    )


def test_pr_auc_separates_prevalence_where_auc_does_not() -> None:
    """Saito & Rehmsmeier (2015): identical class-conditional score distributions at
    prevalence 1% vs 20% -> identical AUROC, different PR-AUC."""
    positive_scores = [0.3, 0.4, 0.4, 0.5, 0.5, 0.5]
    negative_scores = [0.1, 0.1, 0.1, 0.2, 0.2, 0.3]
    rare = scores(np.array([1.0] * 6 + [0.0] * 594),
                  np.array(positive_scores + negative_scores * 99), "classification")
    common = scores(np.array([1.0] * 6 + [0.0] * 24),
                    np.array(positive_scores + negative_scores * 4), "classification")
    assert rare["prevalence"] == pytest.approx(0.01)
    assert common["prevalence"] == pytest.approx(0.20)
    assert rare["auc"] == pytest.approx(common["auc"])          # AUROC is prevalence-invariant
    assert abs(rare["pr_auc"] - common["pr_auc"]) > 0.05       # PR-AUC is not
    assert rare["pr_auc"] < common["pr_auc"]


def test_scores_report_pr_auc_with_prevalence_on_imbalanced_fixture() -> None:
    rng = np.random.default_rng(11)
    predictions = rng.random(200)
    values = np.zeros(200)
    values[rng.choice(200, 10, replace=False)] = 1.0  # 5% positives
    result = scores(values, predictions, "classification")
    assert "pr_auc" in result
    assert result["prevalence"] == pytest.approx(0.05)
    assert 0.0 < result["pr_auc"] < 0.2  # weak scores track the prevalence baseline
    assert result["pr_auc_unstable"] is True  # 10 positives < 20
    stable = np.zeros(200)
    stable[:20] = 1.0
    assert scores(stable, predictions, "classification")["pr_auc_unstable"] is False


# ---------------------------------------------------------------------------
# Item 3b — trainer excludes review-tier features unless confirmed
# ---------------------------------------------------------------------------

def test_trainer_excludes_review_tier_features_unless_confirmed() -> None:
    rows = _tiered_rows()
    manifest = build_split_manifest("tiered", 1, rows, target="is_default")
    # Planted leak still fires the critical screen.
    with pytest.raises(ValueError, match="leak_hi"):
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["clean_noise", "leak_hi"]))
    # Review-tier offenders (0.85-0.95) are excluded by default, each by name.
    for feature in ("score_mid", "score_mid2"):
        with pytest.raises(ValueError, match=feature):
            train_baseline(rows, manifest, TrainingConfig(
                task="classification", features=["clean_noise", feature]))
    # The escape hatch: confirmed features (known to exist at prediction time) train.
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["clean_noise", "score_mid", "score_mid2"],
        confirmed_features=["score_mid", "score_mid2"]))
    assert {"auc", "pr_auc"} <= set(report["test"]["scores"])


def test_review_tier_stays_silent_on_platform_oof_target_encoding() -> None:
    """FP discipline: the Studio encoder's entity-grouped out-of-fold target maps must
    not trip the AUROC screens on noise (out-of-fold encoding stays at chance)."""
    pd = pytest.importorskip("pandas")
    from studio import Encoder

    rng = np.random.default_rng(0)
    n = 4000
    frame = pd.DataFrame({"customer_id": rng.integers(0, 900, n).astype(str),  # repeated entities
                          "noise_id": rng.integers(0, 1500, n).astype(str),     # many tiny levels, no signal
                          "y": (rng.random(n) < 0.3).astype(int)})
    encoded = Encoder(target="y", group="customer_id").fit_transform(frame)
    rows = encoded.to_dict("records")
    payload = harness_payload("oof_clean_probe", rows, "y")
    ids = {f.finding_id for f in payload.real_data_findings}
    assert "core_stat_target_leakage_auroc" not in ids
    assert "core_stat_target_leakage_auroc_review" not in ids
    exclusions = leakage_exclusions(payload)
    assert not {"noise_id_te", "noise_id_count", "customer_id"} & set(exclusions)


# ---------------------------------------------------------------------------
# Item 5 — dependency stamping + replay mismatch warning
# ---------------------------------------------------------------------------

def test_dependency_versions_stamps_present_direct_dependencies_sorted() -> None:
    stamp = _dependency_versions()
    assert list(stamp) == sorted(stamp)
    assert "numpy" in stamp  # a hard dependency is always present
    assert set(stamp) <= {"duckdb", "lightgbm", "numpy", "pandas", "scikit-learn"}


def test_training_report_stamps_dependencies_and_replay_warns_on_drift(tmp_path, monkeypatch) -> None:
    ledger = tmp_path / "ledger.sqlite"
    rows = _rows_for()
    manifest = build_split_manifest("stamped", 1, rows, target="outcome", time_column="event_day")
    config = TrainingConfig(task="classification", features=["measurement", "segment"])
    report = train_baseline(rows, manifest, config, holdout_ledger=ledger)
    assert report["dependencies"] == _dependency_versions()
    assert "numpy" in report["dependencies"]
    # Identical environment: the replay verifies cleanly with no warning.
    assert verify_training_run(rows, manifest, report, holdout_ledger=ledger) == []
    # Simulated dependency drift: the replay warns, naming the dependency — not a failure.
    drifted = dict(report["dependencies"], numpy="0.0.0-not-the-training-env")
    monkeypatch.setattr("studio.trainer._dependency_versions", lambda: drifted)
    warnings = verify_training_run(rows, manifest, report, holdout_ledger=ledger)
    assert any("numpy" in message for message in warnings)
    assert any("0.0.0-not-the-training-env" in message for message in warnings)


def test_verify_accepts_pre_stamp_reports_and_still_catches_tampering(tmp_path) -> None:
    ledger = tmp_path / "ledger.sqlite"
    rows = _rows_for()
    manifest = build_split_manifest("legacy", 1, rows, target="outcome", time_column="event_day")
    config = TrainingConfig(task="classification", features=["measurement", "segment"])
    report = train_baseline(rows, manifest, config, holdout_ledger=ledger)
    # A report written before the PR-AUC/dependency era: fewer score keys, no stamp.
    legacy = deepcopy(report)
    del legacy["dependencies"]
    legacy["test"]["scores"] = {key: value for key, value in legacy["test"]["scores"].items()
                                if not key.startswith("pr_auc")}
    assert verify_training_run(rows, manifest, legacy, holdout_ledger=ledger) == []
    # Subset comparison must not weaken tamper detection: a changed recorded metric still fails.
    tampered = deepcopy(legacy)
    tampered["test"]["scores"]["brier"] += 0.01
    with pytest.raises(ValueError, match="scores"):
        verify_training_run(rows, manifest, tampered, holdout_ledger=ledger)
