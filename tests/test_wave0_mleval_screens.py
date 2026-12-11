"""Wave 0 ML-eval batch: core-screen upgrades (imbalance guidance, review tier, numeric sentinels).

Evidence anchors, in the neighbouring screens' citation style:
- Imbalance guidance: resampling shows no AUROC gain and damages calibration
  (Elor 2022; van den Goorbergh 2022; Blagus & Lusa 2013;
  docs/research/round7/00_MASTER_REPORT.md "Stop recommending SMOTE") — threshold
  tuning plus before/after calibration checks is the evidence-backed path.
- Review tier: the 0.85-0.95 AUROC band reports EVERY offender, not only the
  single best one, so a second borderline leak cannot ride behind the first.
- Numeric sentinels: the 999.99 / $1.2T class of defaulted values that the
  string-sentinel screen (core_stat_sentinel_string_columns) cannot see.
"""

from __future__ import annotations

from typing import Any

import pytest

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings


def _findings_by_id(profile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


def _tiered_rows() -> list[dict[str, Any]]:
    """120 negatives (features = row index) + 30 positives (features = index + offset).

    Tie-aware rank-AUROC on the full 150 rows:
      leak_hi    positives 105..134 vs negatives 0..119 -> 0.9688 (critical, > 0.95)
      score_mid  positives  94..123                       -> 0.9061 (review band)
      score_mid2 positives  91..120                       -> 0.8832 (review band)
      clean_noise pseudo-noise                           -> ~0.5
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
# Item 1 — SMOTE recommendation removal (imbalance finding text)
# ---------------------------------------------------------------------------

def test_class_imbalance_finding_replaces_smote_with_threshold_and_calibration() -> None:
    rows = [{"v": float(i), "is_fraud": 1 if i < 2 else 0} for i in range(50)]
    profile = profile_tabular_data("imbalance_guidance_probe", rows)
    finding = _findings_by_id(profile, rows)["core_stat_class_imbalance"]
    assert finding.severity == "warning"
    text = (finding.recommended_action + " " + finding.interpretation).lower()
    assert "smote" not in text, "the imbalance finding must not recommend SMOTE/resampling"
    action = finding.recommended_action
    assert "threshold" in action.lower()          # tune the decision threshold first
    assert "calibration" in action.lower()        # Brier/slope/intercept before AND after
    assert "optimistic" in action.lower()         # resampled CV scores are optimistic
    assert "PR-AUC" in action                     # imbalance-aware metric guidance stays


# ---------------------------------------------------------------------------
# Item 3a — review tier reports ALL offenders (each with its AUROC)
# ---------------------------------------------------------------------------

def test_review_tier_reports_every_offender_alongside_the_critical_screen() -> None:
    rows = _tiered_rows()
    profile = profile_tabular_data("auroc_tiered_probe", rows, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, rows)
    critical = findings["core_stat_target_leakage_auroc"]
    assert [rec["feature"] for rec in critical.metric_value["all_offenders"]] == ["leak_hi"]
    review = findings["core_stat_target_leakage_auroc_review"]
    assert review.severity == "info"
    offenders = review.metric_value["all_offenders"]
    assert {rec["feature"] for rec in offenders} == {"score_mid", "score_mid2"}
    for record in offenders:
        assert 0.85 <= record["auroc"] <= 0.95
        assert record["tier"] == "review"
        assert record["target"] == "is_default"
        assert record["features_screened"] == 4  # leak_hi, score_mid, score_mid2, clean_noise
    assert review.metric_value["top_offender"]["feature"] == "score_mid"
    assert set(review.affected_columns) == {"score_mid", "score_mid2", "is_default"}
    assert "review tier" in review.interpretation.lower()
    assert "drop-the-feature ablation" in review.interpretation


def test_review_tier_without_critical_still_lists_all_band_features() -> None:
    rows = [{k: v for k, v in row.items() if k != "leak_hi"} for row in _tiered_rows()]
    profile = profile_tabular_data("auroc_review_only_probe", rows, metadata={"target_column": "is_default"})
    findings = _findings_by_id(profile, rows)
    assert "core_stat_target_leakage_auroc" not in findings
    review = findings["core_stat_target_leakage_auroc_review"]
    assert {rec["feature"] for rec in review.metric_value["all_offenders"]} == {"score_mid", "score_mid2"}


# ---------------------------------------------------------------------------
# Item 4 — numeric sentinel screen (core_stat_sentinel_numeric_columns)
# ---------------------------------------------------------------------------

def test_numeric_sentinel_screen_fires_on_dominant_defaulted_price() -> None:
    rows = [
        {"price": 999.99 if i % 5 < 2 else 10.0 + 1.37 * i, "is_default": i % 2}
        for i in range(40)
    ]
    profile = profile_tabular_data("numeric_sentinel_probe", rows)
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_sentinel_numeric_columns"]
    assert finding.severity == "warning"
    entry = finding.metric_value["columns"][0]
    assert entry["column"] == "price"
    assert entry["value"] == pytest.approx(999.99)
    assert entry["share"] == pytest.approx(0.4)
    assert "999.99" in finding.interpretation      # the value is named...
    assert "40.0%" in finding.interpretation       # ...with its share
    assert finding.affected_columns == ["price"]


def test_numeric_sentinel_screen_flags_non_monetary_rate_cap() -> None:
    rows = [
        {"utilization_pct": 999.0 if i % 5 < 2 else 0.05 * i, "is_default": i % 2}
        for i in range(40)
    ]
    profile = profile_tabular_data("numeric_rate_sentinel_probe", rows)
    findings = _findings_by_id(profile, rows)
    entry = findings["core_stat_sentinel_numeric_columns"].metric_value["columns"][0]
    assert entry["column"] == "utilization_pct"
    assert entry["value"] == pytest.approx(999.0)
    assert entry["share"] == pytest.approx(0.4)


def test_numeric_sentinel_screen_spares_categorical_and_status_roles() -> None:
    rows = [
        {"account_status": "active" if i % 10 else "closed",      # 90% one level, string dtype
         "account_status_code": 7 if i % 10 else 3,               # 90% one code, identifier/status role
         "unit_price": 5.0 + (i * 37 % 100) / 7.0,               # continuous spread, no dominant value
         "is_default": i % 2}
        for i in range(40)
    ]
    profile = profile_tabular_data("numeric_sentinel_controls_probe", rows)
    findings = _findings_by_id(profile, rows)
    assert "core_stat_sentinel_numeric_columns" not in findings
