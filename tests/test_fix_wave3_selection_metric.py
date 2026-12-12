"""Fix wave 3 — selection-metric options (KC4 §3.4, both competitions).

Evidence anchors (KC4, measured on the real mirrors, 2026-12-12):

* WNV (future-year task): "the tool's brier selection shipped the constant
  (inner brier 0.0272 beat lightgbm's 0.0282 despite lightgbm's inner AUC
  0.7015)" — the fixed default metric selected a model by the wrong
  criterion for an AUC competition; the same LightGBM scored 0.64059 on
  the 2013 holdout externally.
* HHP: "MAE selection shipped the wrong model — lightgbm won inner MAE
  while losing RMSE" — the metric-blind selection cost ~0.02-0.06 across
  the two competitions, more than the winner-gaps being judged.

The fix: ``selection_metric`` joins TrainingConfig — "auto" (default)
resolves to the historical brier/mae/logloss so the default path stays
byte-identical, while "auc" (binary), "rmse" (regression) and "logloss"
(multiclass) select on the corresponding inner-validation score. AUC is
the one higher-is-better metric (the trainer's comparison is loss-shaped);
invalid task/metric combinations fail loudly before any fitting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    _resolve_selection_metric,
    train_baseline,
    verify_training_run,
)


# ---------------------------------------------------------------------------
# Resolution and validation
# ---------------------------------------------------------------------------

def test_resolve_selection_metric_defaults_match_historical_behavior() -> None:
    binary = TrainingConfig(task="classification", features=["a"])
    assert _resolve_selection_metric(binary, ["0", "1"]) == "brier"
    regression = TrainingConfig(task="regression", features=["a"])
    assert _resolve_selection_metric(regression, []) == "mae"
    multiclass = TrainingConfig(task="classification", features=["a"])
    assert _resolve_selection_metric(multiclass, ["a", "b", "c"]) == "logloss"


def test_resolve_selection_metric_validates_task_combinations() -> None:
    with pytest.raises(ValueError, match="selection_metric 'rmse' is not available"):
        _resolve_selection_metric(TrainingConfig(task="classification", features=["a"],
                                                 selection_metric="rmse"), ["0", "1"])
    with pytest.raises(ValueError, match="selection_metric 'brier' is not available"):
        _resolve_selection_metric(TrainingConfig(task="classification", features=["a"],
                                                 selection_metric="brier"), ["a", "b", "c"])
    with pytest.raises(ValueError, match="selection_metric 'auc' is not available"):
        _resolve_selection_metric(TrainingConfig(task="regression", features=["a"],
                                                 selection_metric="auc"), [])
    # The error cites the measured cost of the fixed defaults (KC4).
    with pytest.raises(ValueError, match="KC4"):
        _resolve_selection_metric(TrainingConfig(task="regression", features=["a"],
                                                 selection_metric="brier"), [])


def test_default_report_records_the_resolved_metric_only() -> None:
    # The report's "selection_metric" keeps recording the RESOLVED metric
    # (brier/mae/logloss), so pre-wave-3 report consumers are unchanged and
    # "auto" never leaks into the recorded selection.
    rows = [{"v": float(i % 7), "y": 1 if i % 5 == 0 else 0} for i in range(60)]
    manifest = build_split_manifest("metric_default_probe", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["v"], budget_seconds=120))
    assert report["selection_metric"] == "brier"
    assert report["config"]["selection_metric"] == "auto"


# ---------------------------------------------------------------------------
# The WNV acceptance: brier keeps the current selection, auc ships the GBM
# ---------------------------------------------------------------------------

def _wnv_rows(n: int = 2400, seed: int = 17) -> list[dict[str, Any]]:
    """KC4 WNV's shape: a temporal split, ~5% prevalence, a weak
    linear-in-features signal — lightgbm ranks it (inner AUC 0.7409 here;
    0.7015 on the real future-year task) but its 120-round probabilities
    are miscalibrated enough to LOSE inner brier to the constant (KC4
    measured 0.0282 vs 0.0272), exactly the tension that shipped the
    wrong model under the fixed default.

    The rng draw order (day, warmth, humidity, noise, uniform) is part of
    the fixture's pinned numbers."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        month = i * 18 // n + 1
        day = int(rng.integers(1, 28))
        warmth = rng.normal(0, 1)
        humidity = rng.normal(0, 1)
        logit = -3.1 + 0.55 * warmth + 0.45 * humidity
        noise = rng.normal(0, 1)
        rows.append({
            "observed_at": f"2026-{month:02d}-{day:02d}",
            "trap_warmth_index": round(float(warmth), 3),
            "humidity_index": round(float(humidity), 3),
            "noise_a": round(float(noise), 3),
            "wnv_present": int(rng.random() < 1 / (1 + np.exp(-logit))),
        })
    return rows


def test_wnv_default_brier_keeps_current_selection() -> None:
    pytest.importorskip("lightgbm")
    rows = _wnv_rows()
    manifest = build_split_manifest("wnv_metric_probe", 1, rows, target="wnv_present",
                                   time_column="observed_at")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["trap_warmth_index", "humidity_index", "noise_a"],
        boosting=True, budget_seconds=600))
    entries = {e["candidate"]: e for e in report["validation"]}
    # KC4's measured tension, pinned: the constant's inner brier beats the
    # GBM's (0.0272 vs 0.0282 on the real data) while the GBM's inner AUC
    # is far above chance (0.7015 real, 0.7409 here).
    assert entries["naive"]["scores"]["brier"] < entries["lightgbm"]["scores"]["brier"]
    assert entries["lightgbm"]["scores"]["auc"] == pytest.approx(0.7409, abs=0.03)
    # The default (brier) selection keeps its current behavior: the best
    # inner brier wins, and that is the linear candidate on this fixture.
    assert report["selection_metric"] == "brier"
    assert report["selected"] == "linear"
    verify_training_run(rows, manifest, report)


def test_wnv_auc_selection_ships_the_gbm() -> None:
    pytest.importorskip("lightgbm")
    rows = _wnv_rows()
    manifest = build_split_manifest("wnv_metric_probe", 1, rows, target="wnv_present",
                                   time_column="observed_at")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["trap_warmth_index", "humidity_index", "noise_a"],
        boosting=True, budget_seconds=600, selection_metric="auc"))
    entries = {e["candidate"]: e for e in report["validation"]}
    # The escape metric ships the discrimination winner, not the constant —
    # the model KC4's external anchor put at 0.64059 on the 2013 holdout.
    assert report["selection_metric"] == "auc"
    assert report["selected"] == "lightgbm"
    assert entries["lightgbm"]["scores"]["auc"] > entries["naive"]["scores"]["auc"]
    verify_training_run(rows, manifest, report)
    # And the auc-run's sealed score beats the brier-run's selection on
    # this fixture (0.5668 vs 0.5446 measured) — the point of the option.
    default = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["trap_warmth_index", "humidity_index", "noise_a"],
        boosting=True, budget_seconds=600))
    assert report["test"]["scores"]["auc"] > default["test"]["scores"]["auc"]


# ---------------------------------------------------------------------------
# Regression: rmse selection (the HHP escape metric)
# ---------------------------------------------------------------------------

def _hhp_small_rows(n: int = 900, seed: int = 41) -> list[dict[str, Any]]:
    """A zero-inflated log1p target where the L1 GBM wins inner MAE while
    losing inner RMSE — KC4 HHP's measured selection mismatch."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        risk = rng.uniform(0, 1)
        days = 0 if rng.random() < 0.8 else max(1, int(rng.exponential(1 + 6 * risk)))
        rows.append({"risk_score": round(float(risk), 4),
                     "prior_visits": float(rng.integers(0, 12)),
                     "log1p_days": float(np.log1p(days))})
    return rows


def test_regression_rmse_selection_ships_the_rmse_winner() -> None:
    pytest.importorskip("lightgbm")
    rows = _hhp_small_rows()
    manifest = build_split_manifest("rmse_metric_probe", 1, rows, target="log1p_days")
    config = TrainingConfig(task="regression", features=["risk_score", "prior_visits"],
                            boosting=True, budget_seconds=600)
    default = train_baseline(rows, manifest, config)
    assert default["selection_metric"] == "mae"
    rmse_run = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=["risk_score", "prior_visits"],
        boosting=True, budget_seconds=600, selection_metric="rmse"))
    assert rmse_run["selection_metric"] == "rmse"
    entries = {e["candidate"]: e for e in rmse_run["validation"]}
    # The recorded winner must actually have the best inner RMSE among the
    # completed candidates — the selection reads the metric it claims.
    completed = {name: e["scores"]["rmse"] for name, e in entries.items() if e["status"] == "completed"}
    assert completed[rmse_run["selected"]] == min(completed.values())
    verify_training_run(rows, manifest, default)
    verify_training_run(rows, manifest, rmse_run)
