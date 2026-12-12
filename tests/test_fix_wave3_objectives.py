"""Fix wave 3 — configurable regression objective (KC4 HHP §3.4).

Evidence anchors (KC4, Heritage Health Prize, measured on the real mirror,
2026-12-12):

* "The fixed-L1 LightGBM predicts ~0 for everyone on an 84.5%-zero target
  (mean predicted-days 0.001) — the GBM is unusable for zero-inflated
  RMSLE, −0.054 vs its own pool's Ridge" (run D sealed 0.51939 where the
  pool's linear_cv scored 0.46532).
* External anchors: HistGB squared-on-log 0.46178; LightGBM L2-on-log
  0.46333 — the pool's own booster reaches the champion band with the
  right objective.
* "MAE selection shipped the wrong model — lightgbm won inner MAE while
  losing RMSE" — the L1 objective WINS the default MAE selection on
  zero-inflated targets while losing the competition's actual metric.

The fix: ``boosting_objective`` joins TrainingConfig for the regression
boosted candidate — "regression_l1" (default, unchanged), "regression"
(L2) or "tweedie" (variance_power from config, default 1.5 — the
compound-Poisson semi-continuous convention for zero-inflated
non-negative targets in the health-costs literature). A classification
config carrying the option fails loudly before any fitting; the recorded
config replays the objective exactly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import TrainingConfig, train_baseline, verify_training_run


def _hhp_rows(n: int = 3600, seed: int = 23) -> list[dict[str, Any]]:
    """DaysInHospital-shaped: ~80% zeros, feature-linked positive days.

    The risk score drives both the admission probability and the length of
    stay; the target column carries the log1p transform the entire HHP
    field used (KC4 §3.3: the operator applies log1p because the tool's own
    log action nulls 84.5% of a zero-inflated target)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        age = int(rng.integers(19, 90))
        prior_claims = int(rng.integers(0, 14))
        charlson = float(rng.integers(0, 5))
        risk = max(0.05, 0.09 * (age - 40) / 10 + 0.11 * prior_claims + 0.30 * charlson)
        hospitalized = rng.random() < 1 / (1 + np.exp(-(1.4 * risk - 3.6)))
        days = 0
        if hospitalized:
            days = max(1, int(np.exp(rng.normal(np.log(1 + 5 * risk), 0.85))))
        rows.append({
            "age_years": float(age),
            "prior_claim_count": float(prior_claims),
            "charlson_index": charlson,
            "DaysInHospital_log1p": float(np.log1p(days)),
        })
    return rows


_HHP_FEATURES = ["age_years", "prior_claim_count", "charlson_index"]


def test_hhp_zero_inflated_l1_wins_mae_and_loses_rmse() -> None:
    # KC4's measured mismatch, reproduced on the fixture: the L1 GBM wins
    # the default MAE selection while its inner RMSE loses to the pool's
    # linear_cv — the zero-inflated shape that makes L1 structurally wrong
    # for RMSLE-family metrics.
    rows = _hhp_rows()
    manifest = build_split_manifest("hhp_l1_probe", 1, rows, target="DaysInHospital_log1p")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=_HHP_FEATURES, boosting=True, budget_seconds=600))
    entries = {e["candidate"]: e for e in report["validation"]}
    assert report["selected"] == "lightgbm"  # inner MAE winner
    assert entries["lightgbm"]["scores"]["mae"] < entries["linear_cv"]["scores"]["mae"]
    assert entries["lightgbm"]["scores"]["rmse"] > entries["linear_cv"]["scores"]["rmse"]
    verify_training_run(rows, manifest, report)


def test_hhp_l2_objective_beats_l1_on_sealed_rmse() -> None:
    # THE acceptance: the same fixture, the same pool, only the objective
    # changes — L2's sealed RMSE-of-log1p beats L1's (KC4: the L2-on-log
    # anchor 0.46333 vs the L1 run's 0.51939; fixture: 0.92941 vs
    # 1.03877). Direction pinned, not exact numbers.
    rows = _hhp_rows()
    manifest = build_split_manifest("hhp_objective_probe", 1, rows, target="DaysInHospital_log1p")
    l1 = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=_HHP_FEATURES, boosting=True, budget_seconds=600))
    l2 = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=_HHP_FEATURES, boosting=True, budget_seconds=600,
        boosting_objective="regression"))
    assert l1["config"]["boosting_objective"] == "regression_l1"
    assert l2["config"]["boosting_objective"] == "regression"
    assert l1["selected"] == l2["selected"] == "lightgbm"
    assert l2["test"]["scores"]["rmse"] < l1["test"]["scores"]["rmse"]
    # The L2 candidate also beats the L1 candidate head-to-head on the
    # inner validation RMSE (measured 1.0069 vs 1.086).
    l1_entry = {e["candidate"]: e for e in l1["validation"]}["lightgbm"]
    l2_entry = {e["candidate"]: e for e in l2["validation"]}["lightgbm"]
    assert l2_entry["scores"]["rmse"] < l1_entry["scores"]["rmse"]
    verify_training_run(rows, manifest, l1)
    verify_training_run(rows, manifest, l2)


def test_tweedie_objective_runs_replays_and_wins_mae_vs_naive() -> None:
    # The tweedie option (variance_power 1.5 default): fits, replays and —
    # per the semi-continuous health-costs convention — prices the
    # zero-inflated target better than the constant on the sealed split
    # (measured sealed RMSE 0.91613 vs the L1 run's 1.03877).
    rows = _hhp_rows()
    manifest = build_split_manifest("hhp_tweedie_probe", 1, rows, target="DaysInHospital_log1p")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=_HHP_FEATURES, boosting=True, budget_seconds=600,
        boosting_objective="tweedie"))
    assert report["config"]["boosting_objective"] == "tweedie"
    assert report["config"]["tweedie_variance_power"] == pytest.approx(1.5)
    entries = {e["candidate"]: e for e in report["validation"]}
    assert entries["lightgbm"]["scores"]["mae"] < entries["naive"]["scores"]["mae"]
    verify_training_run(rows, manifest, report)


def test_tweedie_variance_power_is_configurable_and_replays() -> None:
    rows = _hhp_rows(1500, seed=7)
    manifest = build_split_manifest("hhp_tweedie_power_probe", 1, rows,
                                    target="DaysInHospital_log1p")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=_HHP_FEATURES, boosting=True, budget_seconds=600,
        boosting_objective="tweedie", tweedie_variance_power=1.2))
    assert report["config"]["tweedie_variance_power"] == pytest.approx(1.2)
    verify_training_run(rows, manifest, report)


def test_classification_config_with_objective_option_fails_loudly() -> None:
    rows = [{"v": float(i % 5), "y": i % 2} for i in range(40)]
    manifest = build_split_manifest("objective_guard_probe", 1, rows, target="y")
    with pytest.raises(ValueError, match="regression-pool option"):
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["v"], boosting=True,
            boosting_objective="regression"))
    # Pydantic guards the tweedie power range (1 < p <= 2).
    with pytest.raises(ValueError):
        TrainingConfig(task="regression", features=["v"], boosting_objective="tweedie",
                       tweedie_variance_power=1.0)


def test_default_l1_objective_unchanged_on_a_plain_regression() -> None:
    # A vanilla regression fixture (no zero inflation): the default
    # objective stays regression_l1 and the pool behaves exactly as before
    # the knob existed (KC1's linear_cv fixture shape).
    import math

    rows = [{
        "row_key": i,
        "quality": float(i % 10 + 1),
        "area": 900.0 + 11.0 * (i % 13) + 0.5,
        "SalePrice": math.exp(10.0 + 0.06 * (i % 10) + 0.0009 * (900.0 + 11.0 * (i % 13))),
    } for i in range(72)]
    manifest = build_split_manifest("l1_default_probe", 1, rows, target="SalePrice")
    config = TrainingConfig(task="regression", features=["quality", "area"],
                            boosting=True, budget_seconds=600)
    report = train_baseline(rows, manifest, config)
    assert report["config"]["boosting_objective"] == "regression_l1"
    assert report["selection_metric"] == "mae"
    verify_training_run(rows, manifest, report)
