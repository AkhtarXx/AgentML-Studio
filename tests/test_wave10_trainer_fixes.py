"""Wave 10 Batch A — three trainer fixes, each priced by a measured field-test
finding from this week's parallel campaign (docs/research/2026-practitioner-
research/kaggle-reality-check/).

1. BUDGET CAP RAISE (KC12b, the Criteo Colab campaign: "The 5M rung remains
   budget-capped — the next wall is the BUDGET CAP, not memory"; measured: the
   5M×79-col fit exceeded 3600s on a 51GB VM while the 2M rung fit inside its
   1393s×1.5 full-capacity estimate): ``budget_seconds`` cap 3600 → 14400.
   The default stays 10 — only the CAP moves, unblocking the Criteo 5M/10M
   rungs on big-RAM machines.
2. XGB NATIVE CATEGORICALS (the w5-criteo agent's code-reading finding:
   "_resolve_native is lightgbm-only — the XGB arm rides the one-hot matrix
   while lightgbm gets the code-mapped matrix"; on Criteo 1M that meant XGB
   training on 469 columns vs lightgbm's 79): ONE consistent encoder choice
   per run — the arbitration decides the encoding, BOTH boosting arms ride
   it. XGBoost >= 2 native categoricals (enable_categorical with
   category-dtype codes, CPU hist, n_jobs=1, pinned seed) — measured
   byte-stable in-process and cross-process on xgboost 3.2.0 for the
   binary/multiclass/regression objectives, so the arm keeps the pool's
   refit-and-compare replay contract.
3. REPLAY-CONTRACT FINGERPRINT MESSAGING (the W4-D Rossmann finding: KC15's
   sealed report cannot verify-run under main cc4370f — "fitted model or
   encoder disagrees with training partition"; wave-8's code-map encoder
   change made pre-wave-8 artifacts unverifiable with a RAW mismatch error):
   the artifact records an encoder-generation fingerprint at fit time (the
   datalake runs-cache engine-fingerprint concept, reused for the trainer);
   verify emits a clear actionable message when the artifact predates the
   current encoder/feature layout instead of the bare mismatch error.
   Current-code artifacts still verify byte-identically; cross-generation
   verification stays out of scope (honest: an artifact verifies under the
   code that fit it).
"""

from __future__ import annotations

import copy
import sys
from typing import Any

import numpy as np
import pytest

import studio.trainer as trainer_module
from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    _categorical_feature,
    _encoder_fingerprint,
    _fit_encoder,
    _fit_model,
    _matrix,
    _resolve_native,
    _xgboost_available,
    default_budget_seconds,
    train_baseline,
    verify_training_run,
)

XGBOOST_INSTALLED = _xgboost_available()
requires_xgboost = pytest.mark.skipif(not XGBOOST_INSTALLED, reason="boosting-xgb extra not installed")


def _categorical_binary_rows(n: int = 720, seed: int = 31) -> list[dict[str, Any]]:
    """A binary target through a numeric interaction plus a 6-level string
    categorical carrying moderate signal — the shape where the tree arms win
    inner selection and the categorical encoding visibly decides the matrix
    (the w5-criteo asymmetry fixture: native code columns vs top-16 dummies
    are different fits here, not a tie)."""
    rng = np.random.default_rng(seed)
    shifts = {"a": 0.9, "b": 0.45, "c": 0.0, "d": -0.35, "e": -0.7, "f": 0.2}
    rows = []
    for _ in range(n):
        x1, x2 = rng.normal(0, 1, 2)
        grade = "abcdef"[int(rng.integers(0, 6))]
        logit = 1.7 * x1 * x2 + shifts[grade]
        rows.append({"x1": round(float(x1), 4), "x2": round(float(x2), 4),
                     "grade": grade, "y": int(rng.random() < 1 / (1 + np.exp(-logit)))})
    return rows


def _plain_binary_rows(n: int = 160, seed: int = 37) -> list[dict[str, Any]]:
    """A small linear-shape binary fixture — fast fits for the fingerprint
    contract tests (no boosting dependency)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        quality = rng.normal(0, 1)
        rows.append({"quality": round(float(quality), 4), "area": round(float(quality * 11 - 3), 4),
                     "y": int(rng.random() < 1 / (1 + np.exp(-1.5 * quality)))})
    return rows


# ===========================================================================
# Fix 1 — the budget cap raise (KC12b: the Criteo 5M wall)
# ===========================================================================


def test_budget_cap_14400_and_the_row_scaled_default() -> None:
    """KC12b measured the Criteo 5M×79 rung exceeding the old 3600s cap on a
    51GB VM ("the next wall is the BUDGET CAP, not memory") while 2M fit
    inside its 1393s×1.5 estimate — the cap is 14400. Wave 12 (B2, Panel-3
    blocker #7) RETIRED the fixed 10s default: unset budgets now resolve to
    the deterministic row-scaled ladder (small data 600s, up to the cap),
    disclosed on every defaulted run — KC3 measured the old default 10
    starving 'linear' so the naive constant won at AUC 0.500 with zero
    headline warnings, and KC12b measured the silent tier cost at −0.036
    AUC on top of a budget the operator never chose."""
    config = TrainingConfig(task="classification", features=["x"], budget_seconds=14400)
    assert config.budget_seconds == 14400
    # The old cap's own value stays legal (KC12b's 5M rung asks for MORE than
    # 3600 — 3600 itself was never the problem).
    assert TrainingConfig(task="classification", features=["x"], budget_seconds=3600).budget_seconds == 3600
    # The default is now UNSET (None) — the row-scaled ladder resolves it
    # (the old fixed default 10 was the silent trap the panel priced).
    assert TrainingConfig(task="classification", features=["x"]).budget_seconds is None
    assert default_budget_seconds(80) == 600.0  # small data: the ladder's floor
    assert default_budget_seconds(45_840_617) == 14400.0  # Criteo's full size: the cap
    # The bound itself is still enforced at the new max.
    with pytest.raises(ValueError):
        TrainingConfig(task="classification", features=["x"], budget_seconds=14400.5)
    with pytest.raises(ValueError):
        TrainingConfig(task="classification", features=["x"], budget_seconds=0)


# ===========================================================================
# Fix 2 — XGB native categoricals (the w5-criteo one-hot asymmetry)
# ===========================================================================


def test_resolve_native_now_covers_both_boosting_arms() -> None:
    """The w5-criteo finding, killed at the source: _resolve_native used to
    key on candidate == "lightgbm" only, so the XGB arm resolved native=False
    unconditionally and rode the one-hot matrix while lightgbm got the
    code-mapped one. Both boosting arms now resolve identically — the same
    guards, the same verdicts."""
    rows = _categorical_binary_rows(200)
    state = _fit_encoder(rows, ["x1", "x2", "grade"], ())
    assert any(info["kind"] == "categorical" and "codes" in info for info in state.values())
    for candidate in ("lightgbm", "xgboost"):
        assert _resolve_native(candidate, TrainingConfig(
            task="classification", features=["x1", "x2", "grade"],
            categorical_strategy="native"), state) is True
        assert _resolve_native(candidate, TrainingConfig(
            task="classification", features=["x1", "x2", "grade"],
            categorical_strategy="onehot"), state) is False
        assert _resolve_native(candidate, TrainingConfig(
            task="classification", features=["x1", "x2", "grade"],
            native_categorical=False), state) is False
    # No code maps -> no native path for either arm (the wave-3 rule).
    numeric_state = _fit_encoder(rows, ["x1", "x2"], ())
    for candidate in ("lightgbm", "xgboost"):
        assert _resolve_native(candidate, TrainingConfig(
            task="classification", features=["x1", "x2"],
            categorical_strategy="native"), numeric_state) is False
    # Non-boosting candidates never resolve native (unchanged).
    assert _resolve_native("linear", TrainingConfig(
        task="classification", features=["x1", "x2", "grade"]), state) is False


@requires_xgboost
def test_xgb_fit_model_stamps_the_native_code_matrix() -> None:
    """The XGB arm's own fit consumes the SAME code-mapped matrix the
    lightgbm native path builds and records the replay stamps: the code
    column indices (lightgbm's own "categorical" convention) plus the
    per-column category vocabularies (codes 0..missing_code) the
    category-dtype frames are built from at fit AND predict time."""
    rows = _categorical_binary_rows(400)
    manifest = build_split_manifest("w10_xgb_stamp", 1, rows, target="y")
    config = TrainingConfig(task="classification", features=["x1", "x2", "grade"],
                           boosting_xgb=True, categorical_strategy="native",
                           budget_seconds=600)
    fit_rows = [rows[index] for index in manifest.train_indices]
    model, state = _fit_model(fit_rows, manifest, config, [], ["0", "1"], float("inf"), "xgboost")
    assert model["kind"] == "xgboost"
    codes = _categorical_feature(state, True)
    assert codes == [5]  # intercept + x1(2) + x2(2) -> the grade code column
    assert model["categorical"] == codes
    assert model["categorical_levels"] == [int(state["grade"]["missing_code"]) + 1]
    # One-hot strategy keeps the unstamped one-hot matrix (the fallback).
    onehot_model, _ = _fit_model(fit_rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting_xgb=True,
        categorical_strategy="onehot", budget_seconds=600), [], ["0", "1"], float("inf"), "xgboost")
    assert "categorical" not in onehot_model
    assert onehot_model["text"] != model["text"]


@requires_xgboost
def test_xgb_native_selected_run_ships_codes_and_replays_byte_identically() -> None:
    """End to end on the w5-criteo shape: the XGB arm rides the code-mapped
    matrix under the explicit native strategy (469→79 arithmetic on the hex
    shape; 12→7 columns here), WINS inner selection on the interaction
    target, ships a stamped artifact, and the whole run replays
    byte-identically — the determinism pin (measured in-process and
    cross-process on xgboost 3.2.0 before implementation)."""
    rows = _categorical_binary_rows()
    manifest = build_split_manifest("w10_xgb_native", 1, rows, target="y")
    native = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting_xgb=True,
        categorical_strategy="native", budget_seconds=600))
    assert native["selected"] == "xgboost"
    artifact = native["artifact"]
    assert artifact["model"]["kind"] == "xgboost"
    assert artifact["model"]["categorical"] == [5]
    assert artifact["model"]["categorical_levels"] == [7]
    # Byte-identical replay: verify refits and re-scores exactly, and a fresh
    # run reproduces the artifact and the sealed prediction hash.
    verify_training_run(rows, manifest, native)
    replay = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting_xgb=True,
        categorical_strategy="native", budget_seconds=600))
    assert replay["artifact"] == native["artifact"]
    assert replay["test"]["prediction_hash"] == native["test"]["prediction_hash"]
    # The recorded model round-trips through the category-dtype predict path:
    # scoring the full row set and slicing the sealed test partition
    # reproduces the recorded test predictions exactly.
    from studio.trainer import predict_with_report
    scored = predict_with_report(native, rows)
    assert [scored[index] for index in manifest.test_indices] == native["test"]["predictions"]


@requires_xgboost
def test_xgb_onehot_strategy_keeps_the_one_hot_matrix() -> None:
    """The one-hot override stays exactly what it was for the XGB arm: no
    native stamps, and a different (one-hot) fit — the encoding the run
    selects is the encoding the arm rides, in BOTH directions."""
    rows = _categorical_binary_rows()
    manifest = build_split_manifest("w10_xgb_onehot", 1, rows, target="y")
    onehot = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting_xgb=True,
        categorical_strategy="onehot", budget_seconds=600))
    assert onehot["selected"] == "xgboost"
    assert "categorical" not in onehot["artifact"]["model"]
    verify_training_run(rows, manifest, onehot)
    native = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting_xgb=True,
        categorical_strategy="native", budget_seconds=600))
    assert onehot["test"]["prediction_hash"] != native["test"]["prediction_hash"]


@requires_xgboost
def test_auto_arbitration_decides_one_encoding_both_arms_ride() -> None:
    """One consistent encoder choice per run (the wave-10 contract): with
    BOTH boosting arms in the pool the lightgbm candidate arbitrates the
    categorical path on the inner split (KC14 Porto), the XGB arm RIDES the
    verdict — no second arbitration, no silent divergence — and the
    encoding demonstrably reaches the XGB arm's own fit (its inner scores
    move with the strategy). The run replays byte-identically."""
    pytest.importorskip("lightgbm")
    rows = _categorical_binary_rows()
    manifest = build_split_manifest("w10_both_auto", 1, rows, target="y")
    auto = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting=True,
        boosting_xgb=True, budget_seconds=900))
    entries = {entry["candidate"]: entry for entry in auto["validation"]}
    # The arbitration fired exactly once, on the lightgbm candidate.
    assert "categorical_arbitration" in entries["lightgbm"]
    assert "categorical_arbitration" not in entries["xgboost"]
    assert entries["xgboost"]["status"] == "completed"
    verify_training_run(rows, manifest, auto)
    replay = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting=True,
        boosting_xgb=True, budget_seconds=900))
    assert replay["artifact"] == auto["artifact"]

    # The encoding reaches the XGB arm's own pool fit: pin the strategy
    # explicitly and the arm's inner scores follow the matrix.
    pinned = {}
    for strategy in ("native", "onehot"):
        run = train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["x1", "x2", "grade"], boosting=True,
            boosting_xgb=True, categorical_strategy=strategy, budget_seconds=900))
        pinned[strategy] = {entry["candidate"]: entry for entry in run["validation"]}
        verify_training_run(rows, manifest, run)
    assert (pinned["native"]["xgboost"]["scores"]["auc"]
            != pinned["onehot"]["xgboost"]["scores"]["auc"])


@requires_xgboost
def test_xgb_only_auto_arbitrates_itself() -> None:
    """With lightgbm out of the pool (boosting unset) the XGB arm carries the
    auto arbitration itself — both categorical paths fit on the inner split,
    the better inner metric wins, the verdict rides to the refit, and the
    run replays byte-identically."""
    rows = _categorical_binary_rows(500)
    manifest = build_split_manifest("w10_xgb_auto", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting_xgb=True,
        budget_seconds=600))
    entry = {entry["candidate"]: entry for entry in report["validation"]}["xgboost"]
    assert entry["categorical_arbitration"]["winner"] in {"native", "onehot"}
    assert report["selected"] == "xgboost"
    stamped = bool(report["artifact"]["model"].get("categorical"))
    assert stamped == (entry["categorical_arbitration"]["winner"] == "native")
    verify_training_run(rows, manifest, report)


@requires_xgboost
def test_xgb_native_without_pandas_degrades_gracefully(monkeypatch) -> None:
    """The native-categorical path needs pandas category dtypes; without the
    extra the arm never crashes a run — the explicit strategy reports the
    named unavailable status, and the auto arbitration falls to one-hot with
    the reason disclosed (the unavailable_multiclass precedent)."""
    monkeypatch.setitem(sys.modules, "pandas", None)
    rows = _categorical_binary_rows(300)
    manifest = build_split_manifest("w10_xgb_nopandas", 1, rows, target="y")
    native = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting_xgb=True,
        categorical_strategy="native", budget_seconds=600))
    entry = {entry["candidate"]: entry for entry in native["validation"]}["xgboost"]
    assert entry["status"].startswith("unavailable_xgboost_native")
    assert "pandas" in entry["status"]
    assert native["selected"] in {"naive", "linear"}
    verify_training_run(rows, manifest, native)

    auto = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting_xgb=True,
        budget_seconds=600))
    auto_entry = {entry["candidate"]: entry for entry in auto["validation"]}["xgboost"]
    assert auto_entry["status"] == "completed"
    assert auto_entry["categorical_arbitration"]["winner"] == "onehot"
    assert "pandas" in auto_entry["categorical_arbitration"]["reason"]
    assert auto["selected"] == "xgboost"
    assert "categorical" not in auto["artifact"]["model"]
    verify_training_run(rows, manifest, auto)


# ===========================================================================
# Fix 3 — the replay-contract fingerprint (the W4-D Rossmann finding)
# ===========================================================================


def _fingerprint_report(rows=None, manifest=None):
    """A fast linear-selected run whose artifact carries the stamp."""
    rows = rows if rows is not None else _plain_binary_rows()
    manifest = manifest if manifest is not None else build_split_manifest(
        "w10_fingerprint", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["quality", "area"], budget_seconds=120))
    return rows, manifest, report


def test_artifact_carries_the_encoder_fingerprint_and_current_code_verifies() -> None:
    """The fit-time stamp: every model artifact records the encoder-
    generation fingerprint (the datalake engine-fingerprint concept, reused
    for the trainer's encoder/feature-layout sources), a fresh run under the
    same code records the SAME stamp, and current-code artifacts verify
    byte-identically — the pinned fit-then-verify contract."""
    rows, manifest, report = _fingerprint_report()
    assert report["artifact"]["encoder_fingerprint"] == _encoder_fingerprint()
    assert report["selected"] == "linear"
    verify_training_run(rows, manifest, report)
    _, _, second = _fingerprint_report(rows, manifest)
    assert second["artifact"] == report["artifact"]
    assert second["artifact"]["encoder_fingerprint"] == report["artifact"]["encoder_fingerprint"]


def test_stale_fingerprint_raises_the_actionable_message() -> None:
    """The direct detection path: when the artifact's recorded fingerprint
    differs from the current code's, verify says exactly what to do — no
    bare mismatch error, no doomed refit attempt (cross-generation
    verification is out of scope by design: an artifact verifies under the
    code that fit it)."""
    rows, manifest, report = _fingerprint_report()
    stale = copy.deepcopy(report)
    stale["artifact"]["encoder_fingerprint"] = "0" * 16
    with pytest.raises(ValueError) as excinfo:
        verify_training_run(rows, manifest, stale)
    message = str(excinfo.value)
    assert "artifact predates the current encoder generation" in message
    assert "refit under current code to verify, or replay on the fitting commit" in message


def test_pre_stamp_artifact_mismatch_gets_the_actionable_message() -> None:
    """The W4-D shape: an artifact with NO fingerprint (pre-wave-10) whose
    replay disagrees used to die with the raw "fitted model or encoder
    disagrees with training partition" — unreadable, unactionable. Verify
    now explains that the artifact predates the fingerprint stamp, so the
    mismatch likely means an encoder-generation change, and says what to do."""
    rows, manifest, report = _fingerprint_report()
    unstamped = copy.deepcopy(report)
    del unstamped["artifact"]["encoder_fingerprint"]
    # The encoder-generation drift surrogate: tamper the recorded encoder so
    # the refit cannot reproduce it (the wave-8 code-map change is the
    # measured case — the artifact was fit under a different layout).
    first = sorted(unstamped["artifact"]["encoder"])[0]
    unstamped["artifact"]["encoder"][first]["fill"] = 1234.5
    with pytest.raises(ValueError) as excinfo:
        verify_training_run(rows, manifest, unstamped)
    message = str(excinfo.value)
    assert "predates the current encoder generation" in message
    assert "refit under current code to verify, or replay on the fitting commit" in message
    assert "disagrees with training partition" not in message.split("predates")[0]


def test_current_generation_mismatch_keeps_the_bare_error() -> None:
    """Tamper detection is NOT weakened: a CURRENT-generation artifact (stamp
    present and matching) whose replay still disagrees keeps the bare
    mismatch error — that is a genuine partition/tamper problem, not an
    encoder-generation gap."""
    rows, manifest, report = _fingerprint_report()
    tampered = copy.deepcopy(report)
    first = sorted(tampered["artifact"]["encoder"])[0]
    tampered["artifact"]["encoder"][first]["fill"] = 1234.5
    with pytest.raises(ValueError, match="fitted model or encoder disagrees with training partition"):
        verify_training_run(rows, manifest, tampered)


def test_stale_fingerprint_gate_covers_ensemble_artifacts() -> None:
    """The ensemble artifact carries the same stamp and the same gate — the
    W4-D sealed report could be an ensemble; the actionable message fires
    before any member refit is attempted."""
    pytest.importorskip("lightgbm")
    rows = _categorical_binary_rows(400)
    manifest = build_split_manifest("w10_ensemble_stamp", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2", "grade"], boosting=True,
        ensemble_bagging=2, budget_seconds=600))
    assert report["artifact"]["ensemble"] is not None
    assert report["artifact"]["encoder_fingerprint"] == _encoder_fingerprint()
    verify_training_run(rows, manifest, report)
    stale = copy.deepcopy(report)
    stale["artifact"]["encoder_fingerprint"] = "0" * 16
    with pytest.raises(ValueError, match="artifact predates the current encoder generation"):
        verify_training_run(rows, manifest, stale)


def test_constant_artifact_stays_unstamped_and_verifies() -> None:
    """The naive constant has no encoder to fingerprint — its artifact stays
    byte-identical to the pre-wave-10 shape (the disclosure decision), and
    verification of it is unchanged."""
    rows = _plain_binary_rows()
    manifest = build_split_manifest("w10_naive_stamp", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["quality", "area"], budget_seconds=1e-6))
    assert report["artifact"] == {"kind": "constant", "value": report["artifact"]["value"]}
    verify_training_run(rows, manifest, report)
