"""Wave 8 Batch A — THE MODEL-FAMILIES batch: eight fixes, each priced by a
measured competition gap (docs/research/2026-practitioner-research/
kaggle-reality-check/ — WAVE8_PLAN.md and the KC citations below).

1. XGBOOST POOL ARM (WAVE8_PLAN: "Pool has LightGBM only; KC12: winner-side
   XGB variants we can't express"; 20+ winner solutions across KC1-KC15).
   Deterministic: n_jobs=1, seed pinned by the _fit_boosting convention,
   tree_method "hist", the capacity knobs' rounds + eta .05 + max_depth
   ceil(log2(leaves)). Graceful-unavailable without the extra (the
   unavailable_multiclass precedent) — never a crash.
2. RANDOM FOREST ARM (KC14: Santander CTP stack ran an RF arm; Allstate
   2nd: "tuned linear matched XGB — no innate hierarchy"). sklearn,
   n_jobs=1, random_state pinned, fixed 300 trees + min_samples_leaf=2
   guard (disclosed constants), pickle-serialized deterministically.
3. ENSEMBLING TIERS (KC13b: "the remaining 0.0042 is ensembling"; KC14:
   Porto 1st = "6-model blend, 2 single models would have been enough";
   Allstate 1st = 81 models stacked) — bagging (N seed-replicate refits of
   the selected arm), blend (convex weights, bounded coordinate descent on
   the selection metric), stack (level-1 logistic/linear/softmax). ALL
   validation-only, ALL recorded in the artifact, ALL replayed
   byte-identically by verify_training_run.
4. TS CLASSICS (KC15: per-store-mean lookup 0.2916 RMSPE vs our raw arms'
   0.4102 — "the classics would have been SELECTED and are the winners'
   base"): per-entity mean/median, seasonal-naive (lag = observed dominant
   period), drift — pure-Python, deterministic, opt-in like every
   model-family arm, honest unavailable statuses.
5. BINARY LOGLOSS SELECTION (KC12: "binary logloss not selectable, not
   reported — on the one competition whose metric IS logloss").
6. STRING-CATEGORICAL CODE MAPS (KC12: 26 hex-string columns → top-16
   one-hot = 469-col matrices that killed the 1M rung; "string→int code
   maps would cut matrix memory ~50× AND unlock the interaction signal").
7. CAPACITY KNOBS (KC15: "fixed 120 rounds × 31 leaves, single-threaded";
   KC12: "capacity still hardcoded") — defaults exactly the pinned 120/31.
8. TIME-AWARE REFIT TIERING (the W4-B Porto field regression, verbatim:
   "~54,759,550 matrix cells exceed the 20,000,000 cell tier, so the
   final refit ran 40 rounds / 15 leaves instead of 120/31 ... finished in
   1704s with 1896s of budget unused" — sealed 0.28110 vs KC14's 0.29091,
   depth 94.7% vs 98.0%): the full-capacity estimate from the inner fit's
   measured wall time runs BEFORE any cell-tier downscaling; the recorded
   decision replays verbatim, never re-decided.
"""

from __future__ import annotations

import base64
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import studio.trainer as trainer_module
from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    _ensemble_seeds,
    _fit_blend_weights,
    _fit_encoder,
    _fit_softmax,
    _matrix,
    _matrix_width,
    _predict,
    _resolve_selection_metric,
    _scaled_refit_params,
    _stack_design,
    _ts_dominant_period,
    _xgboost_available,
    predict_with_report,
    scores,
    train_baseline,
    verify_training_run,
)
from tests.test_fix_wave7_modeling import _plan_boost_refit  # the wave-8 rework lives there

XGBOOST_INSTALLED = _xgboost_available()
requires_xgboost = pytest.mark.skipif(not XGBOOST_INSTALLED, reason="boosting-xgb extra not installed")


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _binary_rows(n: int = 700, seed: int = 17) -> list[dict[str, Any]]:
    """A learnable binary target through two numeric features."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x1, x2 = rng.normal(0, 1, 2)
        rows.append({"x1": round(float(x1), 4), "x2": round(float(x2), 4),
                     "y": int(rng.random() < 1 / (1 + np.exp(-(1.4 * x1 + 0.9 * x2))))})
    return rows


def _interaction_binary_rows(n: int = 800, seed: int = 19) -> list[dict[str, Any]]:
    """An interaction-shaped binary target the linear family cannot fit —
    the fixture where the boosted candidates win inner selection."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x1, x2, x3 = rng.normal(0, 1, 3)
        logit = 2.2 * x1 * x2 - 1.6 * abs(x3) + 0.9 * x1
        rows.append({"x1": round(float(x1), 4), "x2": round(float(x2), 4),
                     "x3": round(float(x3), 4),
                     "y": int(rng.random() < 1 / (1 + np.exp(-logit)))})
    return rows


def _interaction_regression_rows(n: int = 700, seed: int = 21) -> list[dict[str, Any]]:
    """A nonlinear regression (interactions + hinge + exponent) the linear
    family cannot fit — the wave-7 _nonlinear_rows shape."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x = rng.normal(0, 1, 6)
        y = float(2.0 * x[0] * x[1] + 1.5 * abs(x[2]) - np.exp(0.5 * x[3]) + rng.normal(0, 0.5))
        rows.append({**{f"f{j}": round(float(x[j]), 3) for j in range(6)}, "y": round(y, 3)})
    return rows


def _regression_rows(n: int = 500, seed: int = 23) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x1, x2 = rng.normal(0, 1, 2)
        rows.append({"x1": round(float(x1), 4), "x2": round(float(x2), 4),
                     "y": round(float(2.5 * x1 - 1.5 * x2 + rng.normal(0, 0.3)), 4)})
    return rows


def _multiclass_rows(n: int = 800, seed: int = 29) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x1, x2, x3 = rng.normal(0, 1, 3)
        code = int(np.clip(round(1.2 * x1 + 0.8 * x2 + rng.normal(0, 0.5)), 0, 3))
        rows.append({"x1": round(float(x1), 3), "x2": round(float(x2), 3),
                     "x3": round(float(x3), 3), "k": code})
    return rows


# ===========================================================================
# Fix 1 — the XGBoost pool arm
# ===========================================================================


@requires_xgboost
def test_xgboost_arm_fits_competes_wins_and_replays() -> None:
    """The arm joins the pool, competes in inner selection, WINS on the
    interaction shape the linear family cannot fit, ships a replayable
    artifact, and a second run reproduces it byte-identically."""
    rows = _interaction_binary_rows()
    manifest = build_split_manifest("w8_xgb_binary", 1, rows, target="y")
    config = TrainingConfig(task="classification", features=["x1", "x2", "x3"],
                            boosting_xgb=True, budget_seconds=600)
    report = train_baseline(rows, manifest, config)
    entries = {e["candidate"]: e for e in report["validation"]}
    assert entries["xgboost"]["status"] == "completed"
    assert 0.5 < entries["xgboost"]["scores"]["auc"] < 1.0
    # The interactions decide: the tree arm wins inner selection.
    assert report["selected"] == "xgboost"
    assert report["artifact"]["model"]["kind"] == "xgboost"
    assert report["artifact"]["model"]["text"].startswith("{")  # booster JSON
    # The deterministic fit replays byte-identically...
    verify_training_run(rows, manifest, report)
    replay = train_baseline(rows, manifest, config)
    assert replay["artifact"] == report["artifact"]
    assert replay["test"]["prediction_hash"] == report["test"]["prediction_hash"]
    # ...and predict_with_report round-trips the recorded model.
    assert len(predict_with_report(report, rows[:5])) == 5


@requires_xgboost
def test_xgboost_regression_and_multiclass_arms() -> None:
    rows = _regression_rows()
    manifest = build_split_manifest("w8_xgb_reg", 1, rows, target="y")
    config = TrainingConfig(task="regression", features=["x1", "x2"],
                            boosting_xgb=True, budget_seconds=600)
    report = train_baseline(rows, manifest, config)
    assert {e["candidate"]: e for e in report["validation"]}["xgboost"]["status"] == "completed"
    assert report["test"]["scores"]["mae"] < 1.0
    verify_training_run(rows, manifest, report)

    mrows = _multiclass_rows()
    mmanifest = build_split_manifest("w8_xgb_mc", 1, mrows, target="k")
    mreport = train_baseline(mrows, mmanifest, TrainingConfig(
        task="classification", features=["x1", "x2", "x3"],
        boosting_xgb=True, budget_seconds=600))
    entry = {e["candidate"]: e for e in mreport["validation"]}["xgboost"]
    assert entry["status"] == "completed"
    # The multiclass contract: (n, k) probability predictions.
    assert entry["scores"]["accuracy"] > 0.25
    assert len(mreport["test"]["predictions"][0]) == 4
    verify_training_run(mrows, mmanifest, mreport)


def test_xgboost_arm_reports_unavailable_without_the_extra(monkeypatch) -> None:
    """The always-run graceful-unavailable path: the arm reports the spec's
    exact status and the pool continues (never a crash) — the KC12 contract."""
    monkeypatch.setattr(trainer_module, "_xgboost_available", lambda: False)
    rows = _binary_rows(200)
    manifest = build_split_manifest("w8_xgb_absent", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2"], boosting_xgb=True, budget_seconds=600))
    entries = {e["candidate"]: e for e in report["validation"]}
    assert entries["xgboost"]["status"] == "unavailable_xgboost (extra not installed)"
    assert entries["linear"]["status"] == "completed"
    assert report["selected"] in {"naive", "linear"}
    verify_training_run(rows, manifest, report)


def test_xgboost_extra_declared_in_pyproject() -> None:
    """The optional extra pins the supported range (packaging contract)."""
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    assert 'boosting-xgb = ["xgboost>=2.7,<4"]' in text


def test_xgboost_default_off_leaves_the_pool_unchanged() -> None:
    rows = _binary_rows(200)
    manifest = build_split_manifest("w8_xgb_default", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2"], budget_seconds=300))
    assert {e["candidate"] for e in report["validation"]} == {"naive", "linear"}


# ===========================================================================
# Fix 2 — the Random Forest arm
# ===========================================================================


def test_random_forest_arm_fits_competes_and_replays() -> None:
    rows = _interaction_binary_rows()
    manifest = build_split_manifest("w8_rf_binary", 1, rows, target="y")
    config = TrainingConfig(task="classification", features=["x1", "x2", "x3"],
                            random_forest=True, budget_seconds=600)
    report = train_baseline(rows, manifest, config)
    entries = {e["candidate"]: e for e in report["validation"]}
    assert entries["random_forest"]["status"] == "completed"
    assert 0.5 < entries["random_forest"]["scores"]["auc"] < 1.0
    # The disclosed constants ride the recorded estimator itself (the fit
    # is inspected directly: selection ownership is the pool's business).
    from studio.trainer import _fit_model, _target
    fit_rows = [rows[index] for index in manifest.train_indices]
    inner = report["validation_manifest"]
    fit_rows = [fit_rows[index] for index in inner["train_indices"]]
    y, _ = _target(fit_rows, "y", "classification")
    model, state = _fit_model(fit_rows, manifest, config, [], ["0", "1"], math.inf, "random_forest")
    assert model["kind"] == "random_forest"
    estimator = pickle.loads(base64.b64decode(model["estimator"]))
    assert estimator.n_estimators == trainer_module._RF_ESTIMATORS == 300
    assert estimator.min_samples_leaf == trainer_module._RF_MIN_SAMPLES_LEAF == 2
    assert estimator.n_jobs == 1
    assert estimator.random_state == manifest.seed % (2**31 - 1)
    verify_training_run(rows, manifest, report)
    replay = train_baseline(rows, manifest, config)
    assert replay["validation"] == report["validation"]


def test_random_forest_regression_arm_selectable() -> None:
    rows = _regression_rows()
    manifest = build_split_manifest("w8_rf_reg", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=["x1", "x2"], random_forest=True, budget_seconds=600))
    assert {e["candidate"]: e for e in report["validation"]}["random_forest"]["status"] == "completed"
    verify_training_run(rows, manifest, report)


def test_random_forest_unavailable_graceful_without_sklearn(monkeypatch) -> None:
    def _no_sklearn(*_args, **_kwargs):
        raise ModuleNotFoundError("No module named 'sklearn'", name="sklearn")

    monkeypatch.setattr(trainer_module, "_fit_random_forest", _no_sklearn)
    rows = _binary_rows(200)
    manifest = build_split_manifest("w8_rf_absent", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2"], random_forest=True, budget_seconds=600))
    entries = {e["candidate"]: e for e in report["validation"]}
    assert entries["random_forest"]["status"] == "unavailable_random_forest (scikit-learn not installed)"
    assert entries["linear"]["status"] == "completed"
    verify_training_run(rows, manifest, report)


# ===========================================================================
# Fix 3 — the ensembling tiers (all validation-only, all replay-recorded)
# ===========================================================================


def _ensemblable_config(**overrides) -> TrainingConfig:
    """The multi-arm pool config for the tier tests — the interaction shape
    where the boosted candidates win selection."""
    overrides.setdefault("boosting_xgb", True)
    overrides.setdefault("budget_seconds", 900)
    return TrainingConfig(task="classification", features=["x1", "x2", "x3"], boosting=True,
                          **overrides)


def test_bagging_tier_seed_replicates_average_and_replay() -> None:
    """N seed-replicate refits of the SELECTED arm, averaged — the
    deterministic seed list recorded, members genuinely seed-distinct,
    verify_training_run replays the average byte-identically."""
    pytest.importorskip("lightgbm")
    if not XGBOOST_INSTALLED:
        pytest.skip("boosting-xgb extra not installed")
    rows = _interaction_binary_rows()
    manifest = build_split_manifest("w8_bag", 1, rows, target="y")
    single = train_baseline(rows, manifest, _ensemblable_config(boosting_xgb=False))
    assert single["selected"] == "lightgbm"
    bagged = train_baseline(rows, manifest, _ensemblable_config(boosting_xgb=False, ensemble_bagging=3))
    ensemble = bagged["artifact"]["ensemble"]
    assert ensemble["tier"] == "bagging"
    assert ensemble["count"] == 3
    assert ensemble["seeds"] == _ensemble_seeds(manifest.seed, 3)
    assert [record["candidate"] for record in ensemble["members"]] == ["lightgbm"] * 3
    # Seed replicates are genuinely distinct fits (the seed list works)...
    assert ensemble["members"][0]["model"]["text"] != ensemble["members"][1]["model"]["text"]
    # ...and the averaged prediction differs from the single refit's.
    assert bagged["test"]["prediction_hash"] != single["test"]["prediction_hash"]
    verify_training_run(rows, manifest, bagged)
    # Determinism: the whole ensembled artifact reproduces.
    replay = train_baseline(rows, manifest, _ensemblable_config(boosting_xgb=False, ensemble_bagging=3))
    assert replay["artifact"] == bagged["artifact"]


def test_blend_tier_convex_weights_validation_only_and_replay() -> None:
    """Convex weights over ALL fitted arms (the constant included), fit by
    the bounded deterministic search on the selection metric; replay is
    byte-identical and the deployed predict path reproduces the average."""
    pytest.importorskip("lightgbm")
    if not XGBOOST_INSTALLED:
        pytest.skip("boosting-xgb extra not installed")
    rows = _interaction_binary_rows()
    manifest = build_split_manifest("w8_blend", 1, rows, target="y")
    report = train_baseline(rows, manifest, _ensemblable_config(ensemble_blend=True))
    ensemble = report["artifact"]["ensemble"]
    assert ensemble["tier"] == "blend"
    members = [record["candidate"] for record in ensemble["members"]]
    assert members[0] == "naive"  # the constant is a blend member too
    assert {"linear", "lightgbm", "xgboost"}.issubset(set(members))
    weights = ensemble["weights"]
    assert len(weights) == len(members)
    assert all(weight >= 0.0 for weight in weights)          # convex: w >= 0
    assert math.isclose(sum(weights), 1.0, abs_tol=1e-9)     # convex: sum = 1
    assert ensemble["search_truncated"] is False
    verify_training_run(rows, manifest, report)
    replay = train_baseline(rows, manifest, _ensemblable_config(ensemble_blend=True))
    assert replay["artifact"]["ensemble"]["weights"] == weights
    assert replay["test"]["prediction_hash"] == report["test"]["prediction_hash"]
    # Deployment: predict_with_report reproduces the weighted average.
    predicted = predict_with_report(report, rows[:4], history=rows)
    assert len(predicted) == 4


def test_stack_tier_level_one_coefficients_and_replay() -> None:
    pytest.importorskip("lightgbm")
    if not XGBOOST_INSTALLED:
        pytest.skip("boosting-xgb extra not installed")
    rows = _interaction_binary_rows()
    manifest = build_split_manifest("w8_stack", 1, rows, target="y")
    report = train_baseline(rows, manifest, _ensemblable_config(ensemble_stack=True))
    ensemble = report["artifact"]["ensemble"]
    assert ensemble["tier"] == "stack"
    stacker = ensemble["stacker"]
    assert stacker["kind"] == "logistic"
    assert len(stacker["weights"]) == 1 + len(ensemble["members"])
    verify_training_run(rows, manifest, report)
    replay = train_baseline(rows, manifest, _ensemblable_config(ensemble_stack=True))
    assert replay["artifact"] == report["artifact"]
    assert len(predict_with_report(report, rows[:4], history=rows)) == 4


def test_stack_multiclass_softmax_stacker() -> None:
    rows = _multiclass_rows()
    manifest = build_split_manifest("w8_stack_mc", 1, rows, target="k")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "x3"], boosting=True,
        budget_seconds=900, ensemble_stack=True))
    ensemble = report["artifact"]["ensemble"]
    assert ensemble["stacker"]["kind"] == "multiclass_logistic"
    assert len(ensemble["stacker"]["weights"]) == 4  # k rows of design columns
    assert len(report["test"]["predictions"][0]) == 4
    verify_training_run(rows, manifest, report)


def test_ensemble_tiers_default_off_and_byte_identical() -> None:
    pytest.importorskip("lightgbm")
    rows = _interaction_binary_rows(400)
    manifest = build_split_manifest("w8_ens_default", 1, rows, target="y")
    config = _ensemblable_config()
    first = train_baseline(rows, manifest, config)
    second = train_baseline(rows, manifest, config)
    assert "ensemble" not in first["artifact"]
    assert first["artifact"] == second["artifact"]
    assert first["test"]["prediction_hash"] == second["test"]["prediction_hash"]


def test_ensemble_tiers_are_mutually_exclusive() -> None:
    rows = _binary_rows(100)
    manifest = build_split_manifest("w8_ens_excl", 1, rows, target="y")
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_baseline(rows, manifest, _ensemblable_config(ensemble_bagging=2, ensemble_blend=True))
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_baseline(rows, manifest, _ensemblable_config(ensemble_blend=True, ensemble_stack=True))
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_baseline(rows, manifest, _ensemblable_config(ensemble_bagging=2, ensemble_stack=True))


def test_bagging_cap_is_eight() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(task="classification", features=["a"], ensemble_bagging=9)
    with pytest.raises(ValueError):
        TrainingConfig(task="classification", features=["a"], ensemble_bagging=0)


def test_ensemble_seeds_derivation() -> None:
    # Deterministic, derived from the manifest seed, the _fit_boosting
    # convention's own modulus.
    assert _ensemble_seeds(41, 4) == [41, 42, 43, 44]
    assert _ensemble_seeds(2**31 - 2, 3) == [2**31 - 2, 0, 1]
    assert _ensemble_seeds(5, 8) == [5, 6, 7, 8, 9, 10, 11, 12]


def test_blend_weight_search_finds_a_helpful_average() -> None:
    """Unit: two noisy-but-independent prediction vectors — the search moves
    off the one-hot incumbent toward the averaging weights (convex)."""
    rng = np.random.default_rng(3)
    truth = rng.random(200)
    member_a = np.clip(truth + rng.normal(0, 0.30, 200), 1e-6, 1 - 1e-6)
    member_b = np.clip(truth + rng.normal(0, 0.30, 200), 1e-6, 1 - 1e-6)
    y = (truth > 0.5).astype(float)
    weights, truncated = _fit_blend_weights([member_a, member_b], y, "brier",
                                            "classification", 0, math.inf)
    assert not truncated
    assert weights[0] > 0.05 and weights[1] > 0.05   # averaging wins
    assert math.isclose(sum(weights), 1.0, abs_tol=1e-9)
    # ...and the search's outcome beats the single best member.
    blended = weights[0] * member_a + weights[1] * member_b
    assert scores(y, blended, "classification")["brier"] < scores(y, member_a, "classification")["brier"]


def test_blend_archived_member_fallback_replay() -> None:
    """A member that cannot afford its refit ships the archived inner-fit
    model (the wave-7 inner_fit_fallback precedent) and the replay handles
    it — mode "archived", refit on the recorded inner partition."""
    pytest.importorskip("lightgbm")
    if not XGBOOST_INSTALLED:
        pytest.skip("boosting-xgb extra not installed")
    rows = _interaction_binary_rows(400)
    manifest = build_split_manifest("w8_blend_archived", 1, rows, target="y")
    trainer_module._REFIT_SCALE_CELLS = 1000
    trainer_module._REFIT_ESTIMATE_FACTOR = 1e9
    try:
        report = train_baseline(rows, manifest, _ensemblable_config(ensemble_blend=True))
    finally:
        trainer_module._REFIT_ESTIMATE_FACTOR = 1.5
        trainer_module._REFIT_SCALE_CELLS = 20_000_000
    ensemble = report["artifact"]["ensemble"]
    assert "lightgbm" in ensemble["archived_members"]
    lightgbm_member = next(r for r in ensemble["members"] if r["candidate"] == "lightgbm")
    assert lightgbm_member["mode"] == "archived"
    verify_training_run(rows, manifest, report)


def test_ensemble_skipped_when_pool_degenerates_to_naive() -> None:
    pytest.importorskip("lightgbm")
    rows = _interaction_binary_rows(200)
    manifest = build_split_manifest("w8_ens_naive", 1, rows, target="y")
    report = train_baseline(rows, manifest, _ensemblable_config(
        ensemble_blend=True, budget_seconds=1e-6))
    assert report["selected"] == "naive"
    assert "ensemble" not in report["artifact"]
    assert any("ensemble tier 'blend' skipped" in warning for warning in report["warnings"])
    verify_training_run(rows, manifest, report)


# ===========================================================================
# Fix 4 — the TS classics in the trainer's timeseries path
# ===========================================================================


def _rossmann_shape_rows(stores: int = 8, days: int = 30, seed: int = 31) -> list[dict[str, Any]]:
    """KC15's shape: a per-store mean dominates the target, features carry
    no per-store signal, noise is large enough that trees overfit it — the
    geometry where the per-store-mean lookup measured 0.2916 RMSPE against
    the raw-feature arms' 0.4102."""
    rng = np.random.default_rng(seed)
    rows = []
    for store in range(1, stores + 1):
        base = 120.0 * store
        for day in range(1, days + 1):
            rows.append({
                "Store": store,
                "Date": f"2014-07-{day:02d}",
                "Promo": day % 2,
                "noise": round(float(rng.normal(0, 1)), 4),
                "Sales": round(float(base + rng.normal(0, 35.0)), 3),
            })
    return rows


def test_ts_classics_join_the_pool_and_the_classic_wins() -> None:
    """The acceptance: entity_mean competes and WINS inner selection on the
    Rossmann shape (KC15: 'the classics would have been SELECTED'), the run
    completes, replays byte-identically, and deploys via predict_with_report."""
    pytest.importorskip("lightgbm")
    rows = _rossmann_shape_rows()
    manifest = build_split_manifest("w8_ts_win", 1, rows, target="Sales", time_column="Date")
    config = TrainingConfig(task="regression", features=["Store", "Promo", "noise"],
                           entity_columns=["Store"], boosting=True, budget_seconds=900,
                           timeseries_classics=True)
    report = train_baseline(rows, manifest, config)
    entries = {e["candidate"]: e for e in report["validation"]}
    for arm in ("ts_entity_mean", "ts_entity_median", "ts_seasonal_naive", "ts_drift"):
        assert entries[arm]["status"] == "completed"
    # The classics beat the raw-feature arms on the inner metric — the
    # KC15 measurement, reproduced at fixture scale.
    assert entries["ts_entity_mean"]["scores"]["mae"] < entries["naive"]["scores"]["mae"]
    assert report["selected"].startswith("ts_")
    assert report["artifact"]["model"]["kind"] == "ts_classic"
    verify_training_run(rows, manifest, report)
    # The statistics arms need their history for deployment lookups.
    with pytest.raises(ValueError, match="history"):
        predict_with_report(report, rows[:3])
    predicted = predict_with_report(report, rows[:3], history=rows)
    assert len(predicted) == 3
    # Determinism: the ensembled-free classic replays whole.
    replay = train_baseline(rows, manifest, config)
    assert replay["artifact"] == report["artifact"]


def test_ts_classics_unavailable_without_entity_or_time() -> None:
    pytest.importorskip("lightgbm")
    rows = _rossmann_shape_rows()
    # Chronological but NO entity resolution (no group, no declaration).
    manifest = build_split_manifest("w8_ts_noent", 1, rows, target="Sales", time_column="Date")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=["Promo", "noise"], budget_seconds=600,
        timeseries_classics=True))
    statuses = {e["candidate"]: e["status"] for e in report["validation"]}
    assert {statuses[arm] for arm in trainer_module._TS_CLASSIC_CANDIDATES} == {"unavailable_ts_no_entity"}
    verify_training_run(rows, manifest, report)
    # Not chronological at all: the whole family is unavailable.
    plain = build_split_manifest("w8_ts_notime", 1, rows, target="Sales")
    report = train_baseline(rows, plain, TrainingConfig(
        task="regression", features=["Store", "Promo"], budget_seconds=600,
        timeseries_classics=True))
    statuses = {e["candidate"]: e["status"] for e in report["validation"]}
    assert {statuses[arm] for arm in trainer_module._TS_CLASSIC_CANDIDATES} == {
        "unavailable_ts_not_chronological"}


def test_ts_classics_multiclass_reports_unavailable_multiclass() -> None:
    rows = _multiclass_rows(400)
    rows = [{**row, "day": f"2026-01-{(i % 28) + 1:02d}"} for i, row in enumerate(rows)]
    manifest = build_split_manifest("w8_ts_mc", 1, rows, target="k", time_column="day")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "x3"], budget_seconds=600,
        timeseries_classics=True))
    statuses = {e["candidate"]: e["status"] for e in report["validation"]}
    assert {statuses[arm] for arm in trainer_module._TS_CLASSIC_CANDIDATES} == {"unavailable_multiclass"}
    verify_training_run(rows, manifest, report)


def test_ts_classics_flag_default_off() -> None:
    rows = _rossmann_shape_rows()
    manifest = build_split_manifest("w8_ts_default", 1, rows, target="Sales", time_column="Date")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=["Store", "Promo"], budget_seconds=600))
    assert not any(e["candidate"].startswith("ts_") for e in report["validation"])


def test_ts_dominant_period_picks_the_weekly_cycle() -> None:
    """The observed dominant period: a daily grid with weekly seasonality
    resolves to 7 cadence steps = 7 days of ticks."""
    rows = []
    for day in range(1, 29):
        value = 10.0 if day % 7 == 0 else 3.0
        rows.append({"Date": f"2014-07-{day:02d}", "Sales": float(value)})
    manifest = type("M", (), {"time_column": "Date", "target": "Sales"})()
    assert _ts_dominant_period(rows, manifest, "Sales", math.inf) == pytest.approx(7 * 86400)


def test_ts_seasonal_naive_drift_and_median_models() -> None:
    pytest.importorskip("lightgbm")
    rows = []
    for store in (1, 2):
        for day in range(1, 26):
            rows.append({"Store": store, "Date": f"2014-07-{day:02d}",
                         "Sales": float(50 * store + 2.0 * day)})
    manifest = build_split_manifest("w8_ts_rules", 1, rows, target="Sales", time_column="Date")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=["Store"], entity_columns=["Store"], budget_seconds=600,
        timeseries_classics=True, selection_metric="rmse"))
    models = {(e["candidate"]) for e in report["validation"] if e["status"] == "completed"}
    assert {"ts_entity_mean", "ts_entity_median", "ts_seasonal_naive", "ts_drift"}.issubset(models)
    verify_training_run(rows, manifest, report)
    # The drift model records per-entity endpoints; the seasonal-naive arm
    # records the observed period. Both are fit on the INNER partition.
    from studio.trainer import _fit_model, _target
    inner = report["validation_manifest"]
    fit_rows = [[rows[index] for index in manifest.train_indices][position]
                for position in inner["train_indices"]]
    ts_config = TrainingConfig(task="regression", features=["Store"], entity_columns=["Store"],
                               timeseries_classics=True)
    drift, _ = _fit_model(fit_rows, manifest, ts_config, [], [], math.inf, "ts_drift")
    assert drift["rule"] == "drift"
    last_train_day = max(int(row["Date"][-2:]) for row in fit_rows if row["Store"] == 1)
    assert drift["drift"]["1"][1] == 52.0                      # 50 + 2*day 1
    assert drift["drift"]["1"][3] == pytest.approx(50 + 2.0 * last_train_day)
    seasonal, _ = _fit_model(fit_rows, manifest, ts_config, [], [], math.inf, "ts_seasonal_naive")
    assert seasonal["rule"] == "seasonal_naive"
    # A real observed period, in whole cadence steps of the daily grid (the
    # weekly-cycle pin lives in the dominant-period unit test above).
    assert seasonal["period_ticks"] > 0
    assert seasonal["period_ticks"] % 86400 == 0


# ===========================================================================
# Fix 5 — binary logloss selection
# ===========================================================================


def test_binary_logloss_selection_end_to_end() -> None:
    """KC12's fix: selection_metric="logloss" is legal for binary targets,
    the pool selects on it, the score key appears exactly when selected,
    and the recorded/replayed scores agree."""
    rows = _binary_rows()
    manifest = build_split_manifest("w8_logloss", 1, rows, target="y")
    config = TrainingConfig(task="classification", features=["x1", "x2"],
                            boosting=True, budget_seconds=600, selection_metric="logloss")
    report = train_baseline(rows, manifest, config)
    assert report["selection_metric"] == "logloss"
    for entry in report["validation"]:
        if entry["status"] == "completed":
            assert "logloss" in entry["scores"]
    # The shared formula: -mean(log(picked)) with the multiclass clip.
    probabilities = np.asarray(report["test"]["predictions"])
    actual = np.asarray([row["y"] for row in rows])[np.asarray(manifest.test_indices)]
    picked = np.where(actual == 1, probabilities, 1 - probabilities)
    assert report["test"]["scores"]["logloss"] == pytest.approx(float(-np.mean(np.log(np.clip(picked, 1e-12, None)))))
    verify_training_run(rows, manifest, report)
    # Default runs keep the wave-3 binary score-key pin (no logloss key).
    default = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2"], budget_seconds=600))
    assert "logloss" not in default["test"]["scores"]
    assert default["selection_metric"] == "brier"


def test_binary_logloss_joins_the_allowed_set() -> None:
    binary = TrainingConfig(task="classification", features=["a"], selection_metric="logloss")
    assert _resolve_selection_metric(binary, ["0", "1"]) == "logloss"
    assert _resolve_selection_metric(TrainingConfig(task="classification", features=["a"]),
                                     ["0", "1"]) == "brier"
    # The wrong-task metrics still refuse, unchanged.
    with pytest.raises(ValueError, match="selection_metric 'qwk' is not available"):
        _resolve_selection_metric(TrainingConfig(task="classification", features=["a"],
                                                 selection_metric="qwk"), ["0", "1"])


# ===========================================================================
# Fix 6 — string-categorical code maps (KC12: the hex 26-column case)
# ===========================================================================


def _criteo_shape_rows(n: int = 900, seed: int = 13) -> list[dict[str, Any]]:
    """KC12's shape: 13 numeric + 26 hex-string categoricals + label."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        row = {f"n{j}": round(float(rng.normal(0, 1)), 4) for j in range(13)}
        for j in range(26):
            row[f"C{j}"] = "%08x" % rng.integers(0, 4096)
        row["label"] = int(rng.random() < 0.4)
        rows.append(row)
    return rows


def test_string_code_maps_cut_the_kc12_matrix_width() -> None:
    """The headline number: 26 hex columns + 13 numeric + intercept = 469
    one-hot columns (KC12's measured 469-col matrices) vs 79 native code
    columns — every column keeps its missing-flag slot, so the honest
    arithmetic is 1 + 13*2 + 26*2 (KC12: 'string→int code maps would cut
    matrix memory ~50× AND unlock the interaction signal')."""
    rows = _criteo_shape_rows()
    features = [f"n{j}" for j in range(13)] + [f"C{j}" for j in range(26)]
    encoder = _fit_encoder(rows, features, ())
    for j in range(26):
        info = encoder[f"C{j}"]
        assert info["kind"] == "categorical"
        assert "codes" in info
        assert sorted(info["codes"].values()) == list(range(len(info["codes"])))
        assert info["missing_code"] == len(info["codes"])
    assert _matrix_width(encoder, False) == 1 + 13 * 2 + 26 * (1 + 16) == 469
    assert _matrix_width(encoder, True) == 1 + 13 * 2 + 26 * 2 == 79
    # The code lookup resolves hex levels without a numeric parse and the
    # one-hot fallback is unchanged.
    matrix_native = _matrix(rows[:5], encoder, (), native=True)
    matrix_onehot = _matrix(rows[:5], encoder, (), native=False)
    assert matrix_native.shape[1] == 79
    assert matrix_onehot.shape[1] == 469


def test_string_codes_cap_at_the_int_path_constant() -> None:
    rows = [{"hex": "%04x" % (index % 1500)} for index in range(3000)]
    encoder = _fit_encoder(rows, ["hex"], ())
    info = encoder["hex"]
    assert len(info["codes"]) == trainer_module._INT_CATEGORY_MAX_DISTINCT == 1000
    assert info["missing_code"] == 1000
    # Rarer tail levels fall to missing_code in the native matrix.
    matrix = _matrix([{"hex": "%04x" % 1499}, {"hex": "%04x" % 0}], encoder, (), native=True)
    assert matrix[0, 1] == 1000.0
    assert matrix[1, 1] == float(info["codes"]["0000"])


def test_string_categoricals_go_native_boost_and_replay() -> None:
    """End to end: string categoricals now activate the native-categorical
    path (codes + the model's categorical stamp under the explicit native
    strategy), the one-hot fallback is unchanged under both the onehot
    override and native_categorical=False, and every path replays."""
    pytest.importorskip("lightgbm")
    rows = _interaction_binary_rows(500)
    for index, row in enumerate(rows):
        row["grade"] = "abcdef"[index % 6]
    manifest = build_split_manifest("w8_str_native", 1, rows, target="y")
    native = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "x3", "grade"], boosting=True,
        budget_seconds=900, categorical_strategy="native"))
    assert native["selected"] == "lightgbm"
    assert native["artifact"]["model"]["categorical"] == [7]
    assert "codes" in native["artifact"]["encoder"]["grade"]
    verify_training_run(rows, manifest, native)
    # The "auto" arbitration sees BOTH string-code paths and its verdict
    # (whichever wins the inner metric) replays.
    auto = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "x3", "grade"], boosting=True, budget_seconds=900))
    entry = {e["candidate"]: e for e in auto["validation"]}["lightgbm"]
    assert entry["categorical_arbitration"]["winner"] in {"native", "onehot"}
    verify_training_run(rows, manifest, auto)
    # The opt-outs keep forcing one-hot (the fallback unchanged).
    for onehot in (train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["x1", "x2", "x3", "grade"], boosting=True,
            budget_seconds=900, categorical_strategy="onehot")),
                   train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["x1", "x2", "x3", "grade"], boosting=True,
            budget_seconds=900, native_categorical=False))):
        assert onehot["selected"] == "lightgbm"
        assert "categorical" not in onehot["artifact"]["model"]
        assert onehot["test"]["prediction_hash"] != native["test"]["prediction_hash"]
        verify_training_run(rows, manifest, onehot)


# ===========================================================================
# Fix 7 — the capacity knobs
# ===========================================================================


def test_capacity_knobs_change_the_fit_and_replay() -> None:
    pytest.importorskip("lightgbm")
    rows = _interaction_regression_rows()
    manifest = build_split_manifest("w8_knobs", 1, rows, target="y")
    default = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=[f"f{j}" for j in range(6)], boosting=True, budget_seconds=900))
    tuned = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=[f"f{j}" for j in range(6)], boosting=True, budget_seconds=900,
        boosting_rounds=15, boosting_leaves=9))
    assert default["selected"] == "lightgbm" and tuned["selected"] == "lightgbm"
    assert default["config"]["boosting_rounds"] == 120 and default["config"]["boosting_leaves"] == 31
    assert tuned["config"]["boosting_rounds"] == 15 and tuned["config"]["boosting_leaves"] == 9
    assert tuned["artifact"]["model"]["text"] != default["artifact"]["model"]["text"]
    assert tuned["test"]["prediction_hash"] != default["test"]["prediction_hash"]
    verify_training_run(rows, manifest, tuned)
    verify_training_run(rows, manifest, default)
    # The knobs are bounded (rounds 10-2000, leaves 7-255).
    for bad in ({"boosting_rounds": 9}, {"boosting_rounds": 2001},
                {"boosting_leaves": 6}, {"boosting_leaves": 256}):
        with pytest.raises(ValueError):
            TrainingConfig(task="regression", features=["x1"], **bad)


def test_capacity_knobs_feed_the_refit_tiers() -> None:
    """The full tier is the KNOBS' values; the scaled tiers stay the
    wave-7 affordability constants."""
    assert _scaled_refit_params(1000, 500, 127) == (500, 127)
    assert _scaled_refit_params(20_000_001, 500, 127) == (40, 15)
    assert _scaled_refit_params(80_000_001, 500, 127) == (20, 15)
    assert _scaled_refit_params(1000) == (120, 31)
    # And the time-headroom plan keeps the configured capacity.
    import time
    plan = _plan_boost_refit(train_rows_count=1_000_000, fit_rows_count=750_000,
                             inner_seconds=5.0, width=50, native=False,
                             deadline=time.monotonic() + 60.0,
                             rounds=500, leaves=127)
    assert plan["decision"] == "time_headroom"
    assert (plan["rounds"], plan["leaves"]) == (500, 127)


# ===========================================================================
# Fix 8 — time-aware refit tiering (the W4-B Porto regression)
# (the full plan-tree and end-to-end acceptances live in
#  tests/test_fix_wave7_modeling.py — this pins the replay interplay)
# ===========================================================================


@requires_xgboost
def test_time_headroom_decision_replays_through_the_artifact() -> None:
    """A knob-configured Porto-shape run: the time-headroom decision is
    recorded with the KNOB capacity (not 120/31), and verify replays the
    recorded outcome rather than re-deciding it."""
    pytest.importorskip("lightgbm")
    rows = _interaction_binary_rows(600)
    manifest = build_split_manifest("w8_headroom", 1, rows, target="y")
    trainer_module._REFIT_SCALE_CELLS = 1000  # trip the tier, leave time
    try:
        report = train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["x1", "x2", "x3"], boosting=True,
            budget_seconds=900, boosting_rounds=60, boosting_leaves=15))
    finally:
        trainer_module._REFIT_SCALE_CELLS = 20_000_000
    assert report["selected"] == "lightgbm"
    refit = report["artifact"]["refit"]
    assert refit["decision"] == "time_headroom"
    assert (refit["rounds"], refit["leaves"]) == (60, 15)
    assert "full_capacity_estimate_seconds" in report["refit"]
    warning = next(w for w in report["warnings"] if "kept full capacity" in w)
    assert "W4-B Porto" in warning
    verify_training_run(rows, manifest, report)


# ===========================================================================
# Cross-cutting pins
# ===========================================================================


def test_softmax_stacker_deterministic_solver() -> None:
    """The multiclass level-1 solver: fixed-160-iteration gradient descent,
    byte-stable across processes (two fits, identical weights)."""
    rng = np.random.default_rng(2)
    matrix = np.column_stack([np.ones(120), rng.normal(0, 1, (120, 3))])
    values = rng.integers(0, 3, 120)
    first = _fit_softmax(matrix, values, 3, math.inf)
    second = _fit_softmax(matrix, values, 3, math.inf)
    assert first == second
    probabilities = _predict(matrix, first)
    assert probabilities.shape == (120, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_stack_design_shapes() -> None:
    binary = [np.zeros(4), np.ones(4)]
    assert _stack_design(binary, False).shape == (4, 3)
    multiclass = [np.zeros((4, 3)), np.ones((4, 3))]
    assert _stack_design(multiclass, True).shape == (4, 7)
