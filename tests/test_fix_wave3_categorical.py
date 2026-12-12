"""Fix wave 3 — dtype-aware categorical encoding (KC5 §3.7, Amazon).

Evidence anchors (KC5, Amazon Employee Access, measured on the real
32,769-row mirror, 2026-12-12):

* "The 16-category cap never fires": ``_fit_encoder`` typed a column
  categorical only when <85% of observed values parsed as numbers, so all
  nine integer-coded ROLE_* columns took the numeric scale/center/clip
  path — value AUROCs all ~0.5 (the signal lives in per-category rates,
  not code magnitudes).
* Native-categorical LightGBM was worth **+0.016 AUC** on the real mirror
  (0.84988 vs the shipped encoding's 0.83383); the winner's method is
  entirely per-category rate craft.
* The heuristic must be conservative: KC2 measured the tool logistic on
  GMSC at 0.65040 raw / 0.80553 cleaned validation AUC carried by
  low-cardinality COUNT columns (NumberOfTime30-59DaysPastDueNotWorse:
  13-28 distinct over 150,000 rows) and age — continuous-measured small-int
  features that must stay numeric.

The fix: an integer column routes to the categorical path only when it is
nominal-coded — every observed value integral, distinct count <= 1000 and
< 5% of observed rows (entity-scale keys like Amazon's RESOURCE at 7,518
distinct stay numeric; KC5's GROUP run measured +0.14 AUC of pure
memorization on MGR_ID), and the distinct values NOT packed on their
integer scale (a count/ordinal scale keeps >= half its consecutive gaps at
1 even with the 96/98 sentinel family padding the top). Routed columns keep
the one-hot top-16 treatment for every candidate, and the boosted candidate
additionally reads them natively (LightGBM categorical_feature,
``native_categorical=True`` default) with raw code columns.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import studio.trainer as trainer_module
from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    _categorical_feature,
    _fit_encoder,
    _integer_nominal_codes,
    _matrix,
    train_baseline,
    verify_training_run,
)


# ---------------------------------------------------------------------------
# The nominal detection heuristic, guard by guard
# ---------------------------------------------------------------------------

def test_integer_nominal_codes_routes_sparse_code_scales() -> None:
    # Amazon's ROLE_* shape: 6-digit codes, large gaps everywhere.
    codes = _integer_nominal_codes([100000.0, 117961.0, 100274.0, 100548.0], observed_count=8000)
    assert codes is not None
    assert codes["codes"] == {"100000": 0, "100274": 1, "100548": 2, "117961": 3}
    assert codes["missing_code"] == 4


def test_integer_nominal_codes_keeps_packed_count_scales_numeric() -> None:
    # KC2's GMSC delinquency counts: 0..13 with the 96/98 sentinel family —
    # packed at the bottom, so the count stays a measurement scale.
    values = [float(v) for v in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 96, 98)]
    assert _integer_nominal_codes(values * 40, observed_count=640) is None


def test_integer_nominal_codes_keeps_age_and_guard_failures_numeric() -> None:
    # Age: packed 1-year scale.
    assert _integer_nominal_codes([float(21 + i) for i in range(80)] * 30, 2400) is None
    # Entity-scale cardinality: Amazon's RESOURCE (7,518 distinct) stays numeric.
    assert _integer_nominal_codes([float(i) for i in range(1001)], observed_count=40000) is None
    # Distinct share >= 5% of observed rows (small fixtures stay numeric).
    assert _integer_nominal_codes([1.0, 7.0, 13.0, 21.0], observed_count=20) is None
    # Continuous scales never route, whatever the cardinality.
    assert _integer_nominal_codes([0.5, 1.5, 2.5], observed_count=1000) is None
    # A single distinct value is a constant, not a vocabulary.
    assert _integer_nominal_codes([5.0] * 100, 100) is None


def test_encoder_routes_amazon_role_columns_to_categorical_with_codes() -> None:
    rng = np.random.default_rng(5)
    codes = rng.integers(0, 240, size=8000)
    rows = [{"role_a": int(100000 + int(c) * 137),
             "role_b": int(200000 + int(c) % 60 * 911)} for c in codes]
    encoder = _fit_encoder(rows, ["role_a", "role_b"], ())
    for column in ("role_a", "role_b"):
        info = encoder[column]
        # The categorical path with BOTH representations: the existing
        # one-hot top-16 treatment for non-boosted candidates...
        assert info["kind"] == "categorical"
        assert len(info["categories"]) == 16
        assert info["fill"] == info["categories"][0]
        # ...and the sorted code map for the native-categorical boost.
        assert info["missing_code"] == len(info["codes"])
        assert sorted(info["codes"].values()) == list(range(len(info["codes"])))
    # Matrix layouts: one-hot width = 1 + (1 + 16) per column; native width
    # = 1 + 2 per column; the code column indices point at the code slots.
    onehot = _matrix(rows[:4], encoder, (), native=False)
    native = _matrix(rows[:4], encoder, (), native=True)
    assert onehot.shape == (4, 1 + 2 * 17)
    assert native.shape == (4, 5)
    assert _categorical_feature(encoder, native=True) == [1, 3]
    assert _categorical_feature(encoder, native=False) == []
    # The codes dict survives the JSON round-trip (string keys, replay-safe).
    import json

    replayed = json.loads(json.dumps(encoder))
    assert np.array_equal(native, _matrix(rows[:4], replayed, (), native=True))


def test_native_code_matrix_handles_missing_sentinel_and_unseen_values() -> None:
    # The nominal route requires every OBSERVED value to parse, so the code
    # path's degenerate cases are: blank (missing), a configured sentinel,
    # and unseen-but-integral values at prediction time. The encoder is fit
    # on the training rows; the three probe rows arrive at predict time.
    fit_rows = [{"role": 100000 + 137 * (i % 20)} for i in range(600)]
    encoder = _fit_encoder(fit_rows, ["role"], sentinels=("100137",))
    assert encoder["role"]["kind"] == "categorical"
    missing_code = encoder["role"]["missing_code"]
    rows = fit_rows + [
        {"role": 100137},   # sentinel-excluded at fit time (config below)
        {"role": 999999},   # unseen integral code
        {"role": None},     # missing
    ]
    matrix = _matrix(rows, encoder, sentinels=("100137",), native=True)
    assert matrix[-3, 1] == float(missing_code) and matrix[-3, 2] == 1.0  # sentinel
    # Unseen integral value: the one-hot path's all-zero-dummies analogue —
    # missing_code WITHOUT the missing flag (the value was observed, just
    # unknown at fit time).
    assert matrix[-2, 1] == float(missing_code) and matrix[-2, 2] == 0.0
    assert matrix[-1, 1] == float(missing_code) and matrix[-1, 2] == 1.0  # None
    assert matrix[0, 2] == 0.0


# ---------------------------------------------------------------------------
# The GMSC guard: continuous-measured counts stay numeric, byte-identical
# ---------------------------------------------------------------------------

def _gmsc_rows(n: int = 900, seed: int = 31) -> list[dict[str, Any]]:
    """KC2's shape: delinquency counts with the 96/98 sentinel family, age,
    quasi-continuous income and a fractional utilization ratio; the target
    driven by the counts (the real signal).

    The prevalence is deliberately higher than GMSC's real 6.7% so the
    900-row fixture's inner split carries enough positives for a STABLE
    AUC pin; what protects the real 0.65040/0.80553 numbers is the
    structural guarantee tested below (counts stay numeric -> the encoder
    output and every fitted model are byte-identical to the pre-fix code).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        age = int(rng.integers(21, 92))
        late_30_59 = int(min(rng.integers(0, 15), 13))
        if rng.random() < 0.07:
            late_30_59 = 96 if rng.random() < 0.5 else 98
        late_90 = int(rng.integers(0, 6))
        if rng.random() < 0.05:
            late_90 = 96
        logit = (-4.6 + 0.32 * min(late_30_59, 13) + 0.30 * min(late_90, 5)
                 + 0.03 * (55 - age) + (2.0 if late_30_59 >= 96 or late_90 >= 96 else 0.0))
        rows.append({
            "age": age,
            "NumberOfTime30_59DaysPastDueNotWorse": late_30_59,
            "NumberOfTime90DaysLate": late_90,
            "NumberOfDependents": int(rng.integers(0, 21)),
            "MonthlyIncome": int(rng.integers(1200, 22000)),
            "RevolvingUtilizationOfUnsecuredLines": round(float(rng.uniform(0, 1.2)), 4),
            "SeriousDlqin2yrs": int(rng.random() < 1 / (1 + np.exp(-logit))),
        })
    return rows


_GMSC_FEATURES = ["age", "NumberOfTime30_59DaysPastDueNotWorse", "NumberOfTime90DaysLate",
                   "NumberOfDependents", "MonthlyIncome", "RevolvingUtilizationOfUnsecuredLines"]


def test_gmsc_count_columns_stay_numeric_and_the_run_is_byte_identical(monkeypatch) -> None:
    rows = _gmsc_rows()
    manifest = build_split_manifest("gmsc_encoder_probe", 1, rows, target="SeriousDlqin2yrs")

    # KC2's discipline: every count/age column keeps the numeric path.
    encoder = _fit_encoder(rows, _GMSC_FEATURES, [])
    assert {info["kind"] for info in encoder.values()} == {"numeric"}

    config = TrainingConfig(task="classification", features=_GMSC_FEATURES, budget_seconds=600)
    report = train_baseline(rows, manifest, config)

    # The heuristic-disabled run (the pre-fix encoder) must produce the
    # byte-identical artifact and validation table — the guarantee behind
    # KC2's pinned 0.65040 raw / 0.80553 cleaned logistic AUCs.
    monkeypatch.setattr(trainer_module, "_INT_CATEGORY_MAX_DISTINCT", 1)
    disabled = train_baseline(rows, manifest, config)
    monkeypatch.setattr(trainer_module, "_INT_CATEGORY_MAX_DISTINCT", 1000)
    assert disabled["artifact"] == report["artifact"]
    assert disabled["validation"] == report["validation"]
    assert disabled["test"]["prediction_hash"] == report["test"]["prediction_hash"]

    # The fixture's own logistic pins (raw vs sentinel-cleaned — KC2's
    # measured pair was 0.65040 -> 0.80553, +0.155 AUC from cleaning).
    entry = {e["candidate"]: e for e in report["validation"]}
    assert entry["linear"]["scores"]["auc"] == pytest.approx(0.74745, abs=0.02)
    cleaned = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=_GMSC_FEATURES, sentinels=["96", "98"],
        budget_seconds=600))
    cleaned_entry = {e["candidate"]: e for e in cleaned["validation"]}
    assert cleaned_entry["linear"]["scores"]["auc"] == pytest.approx(0.78951, abs=0.02)
    assert cleaned_entry["linear"]["scores"]["auc"] > entry["linear"]["scores"]["auc"]
    verify_training_run(rows, manifest, report)
    verify_training_run(rows, manifest, cleaned)


# ---------------------------------------------------------------------------
# The Amazon acceptance: native categorical >= the old numeric path
# ---------------------------------------------------------------------------

_AMZ_CARDINALITIES = [120, 250, 350, 180, 90, 60, 40, 30, 20]


def _amazon_rows(n: int = 12000, seed: int = 29) -> list[dict[str, Any]]:
    """Nine integer-coded role columns at KC5's cardinality profile, scaled:
    per-category logit contributions on role_1/2/3 (access-control
    semantics — the signal lives in category membership), 6-digit code
    values (KC5 §3.3: ROLE_ROLLUP_1=117961)."""
    rng = np.random.default_rng(seed)
    logits_1 = rng.normal(0, 1.6, size=_AMZ_CARDINALITIES[0])
    logits_2 = rng.normal(0, 0.9, size=_AMZ_CARDINALITIES[1])
    logits_3 = rng.normal(0, 0.7, size=_AMZ_CARDINALITIES[2])
    rows = []
    for _ in range(n):
        levels = [int(rng.integers(0, size)) for size in _AMZ_CARDINALITIES]
        logit = logits_1[levels[0]] + logits_2[levels[1]] + logits_3[levels[2]]
        row = {f"ROLE_{j + 1}": int(100000 + levels[j] * (1009 + 137 * j)) for j in range(9)}
        row["ACTION"] = int(rng.random() < 1 / (1 + np.exp(-(logit - 0.4))))
        rows.append(row)
    return rows


def test_amazon_native_categorical_path_beats_the_numeric_path(monkeypatch) -> None:
    pytest.importorskip("lightgbm")
    rows = _amazon_rows()
    manifest = build_split_manifest("amz_native_probe", 1, rows, target="ACTION")
    features = [f"ROLE_{j + 1}" for j in range(9)]
    config = TrainingConfig(task="classification", features=features,
                            boosting=True, budget_seconds=900)

    native = train_baseline(rows, manifest, config)
    # The boosted candidate used the native categorical path: the artifact
    # carries the code-column stamp (replay/monitor rebuild the matrix from
    # it) and the encoder routed the role columns with code maps.
    assert native["selected"] == "lightgbm"
    assert native["artifact"]["model"]["categorical"] == [1, 3, 5, 7, 9, 11, 13, 15, 17]
    encoder = native["artifact"]["encoder"]
    assert all("codes" in info for info in encoder.values())

    # The old numeric path (the pre-fix encoder: heuristic disabled ->
    # every ROLE_* takes scale/center/clip) — KC5 §3.7's measured baseline.
    monkeypatch.setattr(trainer_module, "_INT_CATEGORY_MAX_DISTINCT", 1)
    numeric = train_baseline(rows, manifest, config)
    monkeypatch.setattr(trainer_module, "_INT_CATEGORY_MAX_DISTINCT", 1000)
    assert "categorical" not in numeric["artifact"]["model"]

    # KC5 measured +0.016 AUC on the real mirror; this fixture's gap is
    # larger (measured 0.8230 vs 0.7790 sealed) — the pin is the direction.
    auc_native = native["test"]["scores"]["auc"]
    auc_numeric = numeric["test"]["scores"]["auc"]
    assert auc_native >= auc_numeric
    assert auc_native == pytest.approx(0.823, abs=0.05)
    assert auc_numeric == pytest.approx(0.779, abs=0.05)

    # Determinism: the native run replays byte-identically (the numeric run
    # cannot replay under the merged encoder by construction — the config
    # does not carry the monkeypatch — which is exactly why the heuristic
    # guards are the contract, not the patch).
    verify_training_run(rows, manifest, native)
    replay = train_baseline(rows, manifest, config)
    assert replay["artifact"] == native["artifact"]
    assert replay["test"]["prediction_hash"] == native["test"]["prediction_hash"]


def test_native_categorical_disabled_keeps_one_hot_for_the_boost() -> None:
    pytest.importorskip("lightgbm")
    rows = _amazon_rows(4000, seed=3)
    manifest = build_split_manifest("amz_onehot_probe", 1, rows, target="ACTION")
    config = TrainingConfig(task="classification",
                            features=[f"ROLE_{j + 1}" for j in range(9)],
                            boosting=True, budget_seconds=600, native_categorical=False)
    report = train_baseline(rows, manifest, config)
    # native_categorical=False: LightGBM trains on the one-hot dummies and
    # the artifact carries no code-column stamp (the opt-out is honest).
    assert "categorical" not in report["artifact"]["model"]
    assert report["artifact"]["encoder"]["ROLE_1"]["kind"] == "categorical"
    verify_training_run(rows, manifest, report)


def test_notebook_importance_supports_native_categorical_models() -> None:
    # studio.notebook's permutation-importance fast path builds the design
    # matrix directly: a native-categorical artifact's blocks are
    # (code, flag) pairs, not one-hot dummy spans — the fix that keeps the
    # notebook's ModelWrapper usable on the new artifact kind.
    pytest.importorskip("lightgbm")
    from studio.notebook import TrainedModel

    rng = np.random.default_rng(5)
    rates = rng.normal(0, 1.2, size=90)
    rows = []
    for _ in range(6000):
        level = int(rng.integers(0, 90))
        rows.append({"role_a": int(100000 + level * 613),
                     "x_noise": round(float(rng.normal(0, 1)), 3),
                     "ACTION": int(rng.random() < 1 / (1 + np.exp(-(rates[level] - 0.3))))})
    manifest = build_split_manifest("nb_native_probe", 1, rows, target="ACTION")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["role_a", "x_noise"],
        boosting=True, budget_seconds=600))
    assert report["artifact"]["model"].get("categorical") == [1]
    model = TrainedModel(report=report, features=["role_a", "x_noise"], target="ACTION")
    importance = model.importance(rows[:800], n_repeats=2)
    ranked = [(entry["feature"], entry["importance"]) for entry in importance]
    # The per-category-rate signal dominates the noise column (measured
    # 0.324 vs 0.089 importance).
    assert ranked[0] == ("role_a", ranked[0][1])
    assert ranked[0][1] > ranked[1][1]
