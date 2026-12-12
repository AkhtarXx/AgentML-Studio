"""Fix wave 3 — multiclass support in the governed trainer (KC5 §3.2, the wall).

Evidence anchors (KC5, Otto Group Product Classification, measured on the
real 61,877x95 mirror, 2026-12-12):

* ``train otto`` died at ``studio/trainer.py:243`` with "ValueError:
  classification requires two training classes and no unseen evaluation
  label" — hard-gated to exactly 2 labels, 111.7 seconds into the run
  (after the harness/profiling pre-work), with NO governed alternative:
  "No code path in the governed pipeline can fit a 9-class target" —
  registry row 11's purpose ("benchmark for our probability calibration")
  was unfulfillable. The ungoverned side paths did run, but carried no
  governance (no harness findings, no holdout ledger, no receipts).
* The multiclass LightGBM the trainer's own config should have fitted
  scored 0.49853 sealed log loss vs the class-prior constant's 1.94485
  and the winner's 0.38242 (KC5 §3.4) — the governed tool's depth was
  UNDEFINED because it could not produce a number at all.

The fix: ``task="classification"`` now accepts 3+ observed classes —
``_target`` maps k>2 labels to their sorted-index encoding, the boosted
candidate trains LightGBM's softmax objective with num_class (4.6 supports
it natively; the ungoverned multiclass-histogram path already proved it),
selection is by multiclass log loss (``scores()`` gains logloss, accuracy
and a per-class one-vs-rest Brier summary), and the logistic candidate
reports ``unavailable_multiclass`` instead of failing the run. Two classes
keep the byte-identical binary path; the split manifest needs no task hint
because the label count decides.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    _target,
    predict_with_report,
    scores,
    train_baseline,
    verify_training_run,
)


def _otto_rows(n: int = 1200, seed: int = 11) -> list[dict[str, Any]]:
    """A 9-class Otto-shaped fixture: class-conditional Gaussian features.

    The real Otto target is 9 string labels over 61,877 rows (KC5 §2);
    this fixture keeps the shape (string Class_1..Class_9, anonymous
    feat_* columns) at test scale. The class-prior constant's sealed log
    loss lands near KC5's measured 1.94485 (uniform-ish 9 classes =>
    ln(9) = 2.197).
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1.4, size=(9, 6))
    scales = rng.uniform(0.5, 1.1, size=9)
    labels = rng.integers(0, 9, size=n)
    rows = []
    for k in labels:
        feats = rng.normal(centers[k], scales[k])
        row = {f"feat_{j + 1}": round(float(v), 3) for j, v in enumerate(feats)}
        row["target"] = f"Class_{k + 1}"
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# _target: the sorted-index encoding, and the binary path untouched
# ---------------------------------------------------------------------------

def test_target_maps_three_plus_classes_to_sorted_indices() -> None:
    rows = [{"label": v} for v in ("Class_9", "Class_2", "Class_1", "Class_9")]
    values, labels = _target(rows, "label", "classification")
    # KC5 §3.2's wall: this exact call raised "classification requires two
    # training classes" before the fix. Now: sorted labels, index encoding.
    assert labels == ["Class_1", "Class_2", "Class_9"]
    assert values.dtype == np.int64
    assert values.tolist() == [2, 1, 0, 2]


def test_target_binary_path_is_byte_identical() -> None:
    rows = [{"label": v} for v in ("no", "yes", "no", "yes")]
    values, labels = _target(rows, "label", "classification")
    # Two observed classes keep the exact pre-multiclass behavior: sorted
    # labels, float 0/1 positive-class encoding.
    assert labels == ["no", "yes"]
    assert values.dtype == np.float64
    assert values.tolist() == [0.0, 1.0, 0.0, 1.0]


def test_target_still_refuses_one_class_and_unseen_evaluation_labels() -> None:
    with pytest.raises(ValueError, match="classification requires two training classes"):
        _target([{"label": "only"} for _ in range(4)], "label", "classification")
    # An evaluation label unseen in the fit partition still refuses loudly
    # (the second half of the original error's contract).
    with pytest.raises(ValueError, match="no unseen evaluation label"):
        _target([{"label": "c"} for _ in range(4)], "label", "classification",
                labels=["a", "b"])


# ---------------------------------------------------------------------------
# scores(): multiclass log loss + per-class Brier summary
# ---------------------------------------------------------------------------

def test_scores_multiclass_logloss_accuracy_and_per_class_brier() -> None:
    values = np.array([0, 1, 2, 2])
    predictions = np.array([
        [0.6, 0.3, 0.1],
        [0.2, 0.5, 0.3],
        [0.1, 0.2, 0.7],
        [0.3, 0.3, 0.4],
    ])
    result = scores(values, predictions, "multiclass")
    expected_logloss = -np.mean(np.log([0.6, 0.5, 0.7, 0.4]))
    assert result["logloss"] == pytest.approx(float(expected_logloss))
    assert result["accuracy"] == pytest.approx(1.0)  # every argmax matches its class
    # Per-class one-vs-rest Brier (deterministic summary, aligned with the
    # sorted label list — the report carries "classes" in the same order).
    assert len(result["per_class_brier"]) == 3
    assert result["brier_macro"] == pytest.approx(float(np.mean(result["per_class_brier"])))
    first = (values == 0).astype(float)
    assert result["per_class_brier"][0] == pytest.approx(float(np.mean((first - predictions[:, 0]) ** 2)))
    assert result["class_support"] == [1, 1, 2]


def test_scores_multiclass_fallback_detects_two_dimensional_predictions() -> None:
    # External callers (monitor, notebook) pass the recorded config task
    # ("classification") through; a k>2 probability matrix must still score
    # as multiclass.
    values = np.array([0, 1])
    predictions = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert scores(values, predictions, "classification")["logloss"] == pytest.approx(
        scores(values, predictions, "multiclass")["logloss"])


# ---------------------------------------------------------------------------
# The pool: naive class-prior, linear unavailable, lightgbm softmax
# ---------------------------------------------------------------------------

def test_multiclass_pool_reports_linear_unavailable_and_prior_naive() -> None:
    rows = _otto_rows(400, seed=5)
    manifest = build_split_manifest("otto_pool_probe", 1, rows, target="target")
    # No boosting: the pool is the class-prior constant plus the honest
    # "unavailable_multiclass" status for the binary logistic candidate.
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["feat_1", "feat_2"], budget_seconds=600))
    entries = {entry["candidate"]: entry for entry in report["validation"]}
    assert set(entries) == {"naive", "linear"}
    assert entries["naive"]["status"] == "completed"
    # KC5 §3.2: "the logistic candidate has no k>2 analogue; report it
    # honestly rather than fail" — the run completes.
    assert entries["linear"]["status"] == "unavailable_multiclass"
    assert report["selected"] == "naive"
    assert report["selection_metric"] == "logloss"
    assert report["classes"] == [f"Class_{i}" for i in range(1, 10)]
    # The naive baseline is the class prior: uniform-ish 9 classes put the
    # constant's validation log loss near ln(9) = 2.197 (KC5's real class
    # prior scored 1.94485 on the sealed holdout — same shape).
    assert entries["naive"]["scores"]["logloss"] == pytest.approx(np.log(9), abs=0.35)
    verify_training_run(rows, manifest, report)


def test_multiclass_constant_fallback_predicts_the_class_prior() -> None:
    rows = _otto_rows(300, seed=7)
    manifest = build_split_manifest("otto_prior_probe", 1, rows, target="target")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["feat_1", "feat_2"], budget_seconds=600))
    artifact = report["artifact"]
    assert artifact["kind"] == "constant"
    assert len(artifact["value"]) == 9
    assert pytest.approx(sum(artifact["value"])) == 1.0
    verify_training_run(rows, manifest, report)
    # predict_with_report tiles the prior per row, ordered like "classes".
    predictions = predict_with_report(report, rows[:4])
    assert len(predictions) == 4
    assert all(len(row) == 9 for row in predictions)
    assert predictions[0] == pytest.approx(artifact["value"])
    assert predictions[1] == predictions[0]


def test_multiclass_lightgbm_selected_replays_byte_identical() -> None:
    rows = _otto_rows(1200, seed=11)
    manifest = build_split_manifest("otto_gbm_probe", 1, rows, target="target")
    config = TrainingConfig(task="classification",
                            features=[f"feat_{j}" for j in range(1, 7)],
                            boosting=True, budget_seconds=600)
    report = train_baseline(rows, manifest, config)
    entries = {entry["candidate"]: entry for entry in report["validation"]}
    assert set(entries) == {"naive", "linear", "lightgbm"}
    assert entries["lightgbm"]["status"] == "completed"
    assert report["selected"] == "lightgbm"
    assert report["selection_metric"] == "logloss"
    # KC5 §3.4's shape: the GBM's log loss far below the class-prior
    # constant (0.49853 vs 1.94485 on the real data).
    assert entries["lightgbm"]["scores"]["logloss"] < entries["naive"]["scores"]["logloss"] - 0.3
    sealed = report["test"]["scores"]
    assert sealed["logloss"] < 0.75
    assert len(sealed["per_class_brier"]) == 9
    assert sealed["accuracy"] > 0.5
    # Byte-identical replay: the refit reproduces the recorded artifact and
    # the sealed predictions exactly; a fresh run does too.
    verify_training_run(rows, manifest, report)
    replay = train_baseline(rows, manifest, config)
    assert replay["artifact"] == report["artifact"]
    assert replay["validation"] == report["validation"]
    assert replay["test"]["prediction_hash"] == report["test"]["prediction_hash"]
    # The probability rows round-trip through predict_with_report.
    probabilities = predict_with_report(report, rows[:3])
    assert all(len(row) == 9 for row in probabilities)


def test_multiclass_unseen_test_label_still_refuses() -> None:
    rows = _otto_rows(300, seed=13)
    manifest = build_split_manifest("otto_unseen_probe", 1, rows, target="target")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["feat_1"], budget_seconds=600))
    # Tamper the class list: a sealed label outside the fit vocabulary must
    # still be caught on replay (the original contract's second half).
    tampered = json.loads(json.dumps(report))
    tampered["classes"] = tampered["classes"][:8]
    with pytest.raises(ValueError, match="unseen evaluation label"):
        verify_training_run(rows, manifest, tampered)


# ---------------------------------------------------------------------------
# Binary behavior is UNCHANGED (the GMSC/Ames regression suite guards it)
# ---------------------------------------------------------------------------

def test_binary_classification_path_after_multiclass() -> None:
    # Two observed classes must produce the exact pre-fix pool and metric:
    # naive + linear candidates, brier selection, float 0/1 targets, binary
    # score keys only. (The wave-1/wave-2 suites pin the deeper behaviors.)
    rows = [
        {"quality": float(i % 10), "area": 900.0 + 11.0 * (i % 13),
         "is_default": 1 if i % 6 == 0 else 0}
        for i in range(80)
    ]
    manifest = build_split_manifest("binary_after_multiclass", 1, rows, target="is_default")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["quality", "area"], budget_seconds=120))
    assert {entry["candidate"] for entry in report["validation"]} == {"naive", "linear"}
    assert all(entry["status"] == "completed" for entry in report["validation"])
    assert report["selection_metric"] == "brier"
    assert report["classes"] == ["0", "1"]
    assert "logloss" not in report["test"]["scores"]
    assert {"brier", "auc", "accuracy"} <= set(report["test"]["scores"])
    verify_training_run(rows, manifest, report)


# ---------------------------------------------------------------------------
# The Otto acceptance protocol through the real CLI: ingest -> check ->
# split -> train -> verify, all exit 0, lightgbm selected
# ---------------------------------------------------------------------------

def test_otto_protocol_cli_ingest_check_split_train_verify(tmp_path) -> None:
    pytest.importorskip("lightgbm")
    from studio.cli import main

    rows = _otto_rows(1200, seed=11)
    rows_json = tmp_path / "otto_rows.json"
    rows_json.write_text(json.dumps(rows), encoding="utf-8")
    root = tmp_path / "lake"

    # ingest
    assert main(["ingest", "--name", "otto_cli", "--rows-json", str(rows_json),
                 "--target", "target", "--root", str(root)]) == 0
    # check: the gate runs green on the 9-class target (KC5's real check
    # exit-2'd only on the 'id' column; this fixture has none).
    assert main(["check", "--name", "otto_cli", "--target", "target",
                 "--root", str(root)]) == 0
    # split
    manifest_path = tmp_path / "otto_manifest.json"
    assert main(["prep", "split", "otto_cli", "--version", "1", "--target", "target",
                 "--output", str(manifest_path), "--root", str(root)]) == 0
    # train: the config carries task="classification" only — the 9-class
    # label count routes it (KC5 §3.2's one-line ValueError is gone).
    config_path = tmp_path / "otto_config.json"
    config_path.write_text(json.dumps({
        "task": "classification", "features": [f"feat_{j}" for j in range(1, 7)],
        "boosting": True, "budget_seconds": 600,
    }), encoding="utf-8")
    run_path = tmp_path / "otto_run.json"
    assert main(["train", "otto_cli", "--manifest", str(manifest_path),
                 "--config", str(config_path), "--output", str(run_path),
                 "--root", str(root)]) == 0
    report = json.loads(run_path.read_text(encoding="utf-8"))
    assert report["selected"] == "lightgbm"
    assert report["selection_metric"] == "logloss"
    assert len(report["classes"]) == 9
    assert report["test"]["scores"]["logloss"] < 0.75
    # verify: the CLI's replay re-fits from the JSON-round-tripped report.
    assert main(["train", "otto_cli", "--manifest", str(manifest_path),
                 "--verify-run", str(run_path), "--root", str(root)]) == 0
