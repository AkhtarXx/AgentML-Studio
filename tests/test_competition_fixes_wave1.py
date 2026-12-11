"""Competition fix wave 1 — the KC1/KC2 reality-check fix batch.

Evidence anchors (both reports measured on the real mirrors, 2026-12-12):

* KC1 House Prices (Ames): the default regression pool's gradient-descent
  candidate cannot fit a log-transformed monetary target (validation MAE
  0.41279 vs the naive constant's 0.32268 on log(SalePrice)) so the pool fell
  back to the constant and scored 0.4242 log-RMSE - at naive level - where a
  plain sklearn regularized anchor scored 0.14847 on the identical split
  ("the single most damning number in this report"). The skew audit never
  listed SalePrice; the class-imbalance screen misfired verbatim ("SalePrice,
  minority_share 0.0, positives 1460, negatives 0"); the sentinel screen
  flagged ordinal modes (OverallCond=5 at 56%, BedroomAbvGr=3 at 55%); the
  famous GrLivArea outliers (Ids 524, 1299) were "flagged by NOTHING"; and the
  trainer used the profiler's own 'Id' as a feature with no flag (A4 probe).
* KC2 Give Me Some Credit: the 96/98 delinquency sentinel family must keep
  firing by name, and the profiler's 'identifier' tag misfires on the
  low-cardinality count columns (NumberOfTime30-59DaysPastDueNotWorse et al.)
  which are real features - the trainer's identifier exclusion must not eat
  them (measured home-turf numbers that must not regress: tool logistic raw
  0.65040 / cleaned 0.80553 validation AUC).

The fixes under test (all in this release, deliberately paired):
1. linear_cv: a deterministic RidgeCV candidate in the DEFAULT regression
   pool (KC1's caution: the target-skew recommendation is only safe because
   this candidate lands with it).
2. The skew audit's target-first transform recommendation pointing at the
   registered log_transform action.
3. The class-imbalance screen skips continuous (regression) targets.
4. The sentinel screen's ordinal-mode exclusion (999.99 and 96/98 still fire).
5. A new extreme-point review screen (never blocking) that surfaces the Ames
   GrLivArea outliers.
6. Profiler-identifier features are excluded by default with a report note and
   the confirmed_features escape hatch.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings
from libs.harness_core.training_split import build_split_manifest
from studio.trainer import TrainingConfig, predict_with_report, train_baseline, verify_training_run


def _findings_by_id(profile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


# ---------------------------------------------------------------------------
# Fix 2 — the skew audit includes the regression/monetary target
# ---------------------------------------------------------------------------

def _ames_price_rows(count: int = 60) -> list[dict[str, Any]]:
    """A right-skewed monetary target (KC1: SalePrice skew 1.88) over features.

    The tail-mix shape (mostly moderate prices, a few extreme ones) measures
    skew 2.63 on this fixture - the same shape the real SalePrice carries.
    """
    return [
        {
            "lot_area": 8000.0 + 137.0 * (i * 7 % 900) + 0.5,
            "overall_qual": float(i % 10 + 1),
            "SalePrice": 90000.0 + 1200.0 * (i % 15)
            + (180000.0 if i % 10 == 7 else 0.0) + 50.0 * (i % 7),
        }
        for i in range(count)
    ]


def test_skew_audit_recommends_the_target_transform_first() -> None:
    rows = _ames_price_rows()
    profile = profile_tabular_data("ames_skew_probe", rows, metadata={"target_column": "SalePrice"})
    finding = _findings_by_id(profile, rows)["sota_stat_distribution_skew_and_transforms"]
    # The target leads the displayed transform candidates (KC1: "SalePrice never
    # listed" because the [:5] display windows truncated it out).
    assert finding.metric_value["transform_recommended_columns"][0].startswith("SalePrice")
    assert finding.affected_columns[0] == "SalePrice"
    recommendation = finding.metric_value["target_transform_recommendation"]
    assert recommendation["registered_action"] == "log_transform"
    assert recommendation["targets"][0]["target"] == "SalePrice"
    assert recommendation["targets"][0]["skewness"] > 1.2
    # The recommendation names the registered action and the pairing caution.
    assert "log_transform" in finding.recommended_action
    assert "SalePrice" in finding.recommended_action


def test_skew_audit_binary_target_gets_no_transform_recommendation() -> None:
    rows = [
        {"v": float(i), "is_default": 1 if i % 12 == 0 else 0} for i in range(60)
    ]
    profile = profile_tabular_data("binary_target_skew_probe", rows, metadata={"target_column": "is_default"})
    finding = _findings_by_id(profile, rows)["sota_stat_distribution_skew_and_transforms"]
    assert finding.metric_value["target_transform_recommendation"] is None


# ---------------------------------------------------------------------------
# Fix 3 — the class-imbalance screen is task-aware
# ---------------------------------------------------------------------------

def test_class_imbalance_screen_skips_continuous_regression_targets() -> None:
    # KC1's verbatim misfire: "SalePrice, minority_share 0.0, positives 1460,
    # negatives 0" - every price exceeded the binary 0.5 threshold.
    continuous = [{"SalePrice": 50000.0 + 977.0 * i, "lot_area": float(i)} for i in range(50)]
    profile = profile_tabular_data("ames_imbalance_probe", continuous, metadata={"target_column": "SalePrice"})
    assert "core_stat_class_imbalance" not in _findings_by_id(profile, continuous)
    # Control: the same shape with a genuinely binary rare target still fires.
    binary = [{"is_default": 1 if i < 2 else 0, "v": float(i)} for i in range(50)]
    profile = profile_tabular_data("binary_imbalance_probe", binary, metadata={"target_column": "is_default"})
    assert "core_stat_class_imbalance" in _findings_by_id(profile, binary)


# ---------------------------------------------------------------------------
# Fix 4 — ordinal-mode sentinel exclusion (all three measured classes)
# ---------------------------------------------------------------------------

def test_sentinel_screen_silent_on_bounded_ordinal_modes() -> None:
    # KC1's false positives: OverallCond=5 (56%) and BedroomAbvGr=3 (55%) are
    # ordinal modes on bounded integer scales, not defaulted sentinels.
    rows = [
        {
            "OverallCond": 5 if i % 3 else 1 + (i % 5),
            "BedroomAbvGr": 3 if i % 4 < 2 else (i % 5),
            "unit_price": 5.0 + (i * 37 % 100) / 7.0,
        }
        for i in range(40)
    ]
    profile = profile_tabular_data("ordinal_mode_probe", rows)
    assert "core_stat_sentinel_numeric_columns" not in _findings_by_id(profile, rows)


def test_sentinel_screen_fires_on_fractional_999_family() -> None:
    # The $1.2T / HPSA class: a fractional dominant magnitude is never an
    # ordinal mode, whatever its share (regression-tested in test_wave0 too;
    # kept here so all three classes live in one place).
    rows = [{"price": 999.99 if i % 5 < 2 else 10.0 + 1.37 * i} for i in range(40)]
    profile = profile_tabular_data("numeric_sentinel_999_probe", rows)
    finding = _findings_by_id(profile, rows)["core_stat_sentinel_numeric_columns"]
    assert finding.metric_value["columns"][0]["value"] == pytest.approx(999.99)


def test_sentinel_screen_fires_on_wide_range_96_98_family() -> None:
    # The GMSC delinquency markers: an all-integer count column whose full
    # range spans far beyond any ordinal scale keeps its sentinel detection.
    rows = [
        {"late_days_90": 98.0 if i % 3 == 0 else float(i % 14), "age": 25.0 + (i % 40)}
        for i in range(40)
    ]
    profile = profile_tabular_data("gmsc_sentinel_probe", rows)
    finding = _findings_by_id(profile, rows)["core_stat_sentinel_numeric_columns"]
    entry = finding.metric_value["columns"][0]
    assert entry["column"] == "late_days_90"
    assert entry["value"] == pytest.approx(98.0)


# ---------------------------------------------------------------------------
# Fix 5 — the extreme-point review screen (new, never blocking)
# ---------------------------------------------------------------------------

def _outlier_rows(count: int = 40) -> list[dict[str, Any]]:
    rows = [
        {
            "GrLivArea": 1200.5 + (i * 37 % 400) + (i % 7) * 0.25,
            "OverallCond": 5 if i % 3 else 1 + (i % 5),
            "enclosed_porch": 0.0 if i % 8 else 50.0,
            "SalePrice": 150000.0 + (i * 977 % 90000) + 0.5 * (i % 3),
        }
        for i in range(count)
    ]
    # The famous Ames shape: two far-out living areas (KC1 Ids 524, 1299).
    if count > 29:
        rows[7]["GrLivArea"] = 5400.0
        rows[29]["GrLivArea"] = 4600.5
    return rows


def test_extreme_point_screen_names_far_out_rows_and_spares_ordinals() -> None:
    rows = _outlier_rows()
    profile = profile_tabular_data("ames_outlier_probe", rows, metadata={"target_column": "SalePrice"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_extreme_points"]
    assert finding.severity in ("insight", "warning")  # review-only, never blocking
    entries = {entry["column"]: entry for entry in finding.metric_value["columns"]}
    grlivarea = entries["GrLivArea"]
    assert grlivarea["count"] == 2
    # 1-based row positions, most extreme first: rows 8 (5400.0) and 30 (4600.5).
    assert grlivarea["row_positions_1_based"] == [8, 30]
    assert grlivarea["worst_value"] == pytest.approx(5400.0)
    # FP discipline: the bounded ordinal scale, the binary-ish porch column and
    # the fence-free SalePrice stay out of the finding.
    assert "OverallCond" not in entries
    assert "enclosed_porch" not in entries
    assert "SalePrice" not in entries


def test_extreme_point_screen_silent_below_row_guard() -> None:
    rows = _outlier_rows(20)
    profile = profile_tabular_data("small_outlier_probe", rows, metadata={"target_column": "SalePrice"})
    assert "core_stat_extreme_points" not in _findings_by_id(profile, rows)


def test_extreme_point_screen_flags_heavy_tail_rate_column_as_systematic() -> None:
    # GMSC discipline (KC2): DebtRatio max 329,664 / RUOL max 50,708 class
    # extremes must surface - here a heavy-tail rate column with >=1% of rows
    # beyond the fence lands at warning severity (systematic contamination).
    rows = [{"DebtRatio": 329664.0 if i == 0 else (0.4 + 0.02 * i if i < 38 else 12.0 + i)
             for i in range(40)}]
    rows = [{"DebtRatio": value} for value in
            ([329664.0] + [0.4 + 0.02 * i for i in range(30)] + [15.0 + i for i in range(10)])]
    profile = profile_tabular_data("gmsc_ratio_probe", rows)
    finding = _findings_by_id(profile, rows)["core_stat_extreme_points"]
    assert finding.severity == "warning"
    entry = finding.metric_value["columns"][0]
    assert entry["column"] == "DebtRatio"
    assert entry["row_positions_1_based"][0] == 1  # the 329,664 row leads


# ---------------------------------------------------------------------------
# Fix 1 — the linear_cv (RidgeCV) regression candidate
# ---------------------------------------------------------------------------

def _log_target_rows(count: int = 72) -> list[dict[str, Any]]:
    """A log-shaped monetary target of the kind the GD candidate could not fit."""
    return [
        {
            "row_key": i,
            "quality": float(i % 10 + 1),
            "area": 900.0 + 11.0 * (i % 13) + 0.5,
            "SalePrice": math.exp(10.0 + 0.06 * (i % 10) + 0.0009 * (900.0 + 11.0 * (i % 13))),
        }
        for i in range(count)
    ]


def test_regression_default_pool_contains_deterministic_linear_cv() -> None:
    rows = _log_target_rows()
    manifest = build_split_manifest("linear_cv_probe", 1, rows, target="SalePrice")
    config = TrainingConfig(task="regression", features=["quality", "area"], budget_seconds=120)
    report = train_baseline(rows, manifest, config)
    candidates = {entry["candidate"]: entry for entry in report["validation"]}
    # The pool: naive + the kept GD candidate + the new regularized candidate.
    assert set(candidates) == {"naive", "linear", "linear_cv"}
    assert candidates["linear_cv"]["status"] == "completed"
    assert candidates["linear"]["status"] == "completed"
    # The new candidate must FIT the log-shaped target (KC1's damning number:
    # the GD candidate's MAE was worse than the naive constant's).
    assert candidates["linear_cv"]["scores"]["mae"] < candidates["naive"]["scores"]["mae"]
    assert report["selected"] in {"linear", "linear_cv"}
    # Byte-identical replay: verify_training_run refits the selected model and
    # requires the recorded artifact and predictions to reproduce exactly.
    verify_training_run(rows, manifest, report)
    # A second training run on the identical input reproduces the artifact
    # and validation table (the wall-clock "seconds" key is the only drift).
    replay = train_baseline(rows, manifest, config)
    assert replay["validation"] == report["validation"]
    assert replay["artifact"] == report["artifact"]
    assert replay["test"]["prediction_hash"] == report["test"]["prediction_hash"]
    # predict_with_report round-trips the recorded model.
    predictions = predict_with_report(report, rows[:5])
    assert len(predictions) == 5


def test_linear_cv_reports_unavailable_without_sklearn(monkeypatch) -> None:
    def _no_sklearn(*_args, **_kwargs):
        raise ModuleNotFoundError("No module named 'sklearn'", name="sklearn")

    monkeypatch.setattr("studio.trainer._fit_ridge_cv", _no_sklearn)
    rows = _log_target_rows()
    manifest = build_split_manifest("linear_cv_absent_probe", 1, rows, target="SalePrice")
    config = TrainingConfig(task="regression", features=["quality", "area"])
    report = train_baseline(rows, manifest, config)
    candidates = {entry["candidate"]: entry for entry in report["validation"]}
    # The optional dependency is reported honestly; the numpy-only GD candidate
    # still carries the pool (the keep decision for the GD candidate).
    assert candidates["linear_cv"]["status"] == "unavailable"
    assert candidates["linear"]["status"] == "completed"
    assert report["selected"] in {"naive", "linear"}
    verify_training_run(rows, manifest, report)


def test_classification_pool_has_no_linear_cv() -> None:
    rows = [
        {"quality": float(i % 10), "area": 900.0 + 11.0 * (i % 13), "is_default": 1 if i % 6 == 0 else 0}
        for i in range(60)
    ]
    manifest = build_split_manifest("classification_pool_probe", 1, rows, target="is_default")
    config = TrainingConfig(task="classification", features=["quality", "area"])
    report = train_baseline(rows, manifest, config)
    assert {entry["candidate"] for entry in report["validation"]} == {"naive", "linear"}


# ---------------------------------------------------------------------------
# Fix 6 — profiler-identifier features excluded by default, escape hatch kept
# ---------------------------------------------------------------------------

def _ames_id_probe_rows(count: int = 60) -> list[dict[str, Any]]:
    """KC1 A4's shape: an accounting-routed dataset carrying a unique 'Id' key.

    The accounting harness has no catch-all identifier ignore rule (that is
    the measured gap: the A4 probe used 'Id' as a feature, no flag, exit 0),
    so this fixture exercises the trainer-level exclusion. The invoice_amount
    column routes the payload to accounting, exactly like the real Ames run.
    """
    return [
        {
            "Id": i,
            "quality": float(i % 10 + 1),
            "area": 900.0 + 11.0 * (i % 13) + 0.5,
            "invoice_amount": 100.0 * (i % 9 + 1),
            "SalePrice": 50000.0 + 900.0 * i,
        }
        for i in range(count)
    ]


def test_identifier_features_excluded_with_note_and_replayable() -> None:
    rows = _ames_id_probe_rows()
    manifest = build_split_manifest("identifier_probe", 1, rows, target="SalePrice")
    config = TrainingConfig(task="regression", features=["Id", "quality", "area"])
    report = train_baseline(rows, manifest, config)
    # KC1 A4: the trainer previously used 'Id' as a feature, no flag, exit 0.
    assert "Id" not in report["config"]["features"]
    assert report["config"]["features"] == ["quality", "area"]
    assert any("profiler-identifier" in warning for warning in report["warnings"])
    assert any("'Id'" in warning for warning in report["warnings"])
    # The effective config is recorded, so the replay refits exactly.
    verify_training_run(rows, manifest, report)

    # The escape hatch: a confirmed key stays a feature, note silent.
    confirmed = TrainingConfig(task="regression", features=["Id", "quality", "area"],
                              confirmed_features=["Id"])
    confirmed_report = train_baseline(rows, manifest, confirmed)
    assert "Id" in confirmed_report["config"]["features"]
    assert not any("profiler-identifier" in warning for warning in confirmed_report["warnings"])
    verify_training_run(rows, manifest, confirmed_report)


def test_identifier_tagged_low_cardinality_counts_stay_features() -> None:
    # KC2's measured misfire: the profiler tags count columns like
    # NumberOfTime30-59DaysPastDueNotWorse as 'identifier' - they are real
    # features (the banking home-turf run trained on them). The near-unique
    # value test keeps them in the matrix; credit_utilization routes banking.
    rows = [
        {"number_of_late_days": float(i % 6), "quality": float(i % 10),
         "credit_utilization": 0.1 * (i % 12), "SalePrice": 100.0 + 3.0 * i}
        for i in range(50)
    ]
    manifest = build_split_manifest("tag_misfire_probe", 1, rows, target="SalePrice")
    config = TrainingConfig(task="regression", features=["number_of_late_days", "quality"])
    report = train_baseline(rows, manifest, config)
    assert report["config"]["features"] == ["number_of_late_days", "quality"]
    assert not any("profiler-identifier" in warning for warning in report["warnings"])


def test_all_identifier_feature_request_fails_loud() -> None:
    rows = _ames_id_probe_rows()
    manifest = build_split_manifest("all_identifier_probe", 1, rows, target="SalePrice")
    config = TrainingConfig(task="regression", features=["Id"])
    with pytest.raises(ValueError, match="profiler-identifier"):
        train_baseline(rows, manifest, config)
