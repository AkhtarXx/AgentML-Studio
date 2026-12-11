"""Wave 2, Item 2 — BNK-FIND-15 structured label-maturity upgrade.

The Round-7 token-matched warning (origination/disbursement date +
observation-window columns) gains structured fields: the recommended
maturation window (14-day fraud chargeback / 90+ DPD credit; provisional -
confirm profile), the measured-magnitude citation (Report 11 F8: naive
AUC-PR 0.158 vs 0.930 with 14-day-matured labels), and - when the profile
carries split metadata naming an as-of time - a cross-check of the immature
recent-vintage share against a tolerance. Warning severity is unchanged and
the finding never blocks; every text the pre-existing
test_32_label_maturity_recent_vintages asserts on stays byte-identical
(additive-only upgrade).
"""

from __future__ import annotations

from typing import Any

from libs.harness_core.profiler import profile_tabular_data
from services.banking_harness.harness import BankingHarness

# Eight matured vintages (on/before 2026-04-16) and four inside the 14-day
# chargeback maturation window of the 2026-04-30 snapshot as-of time.
_DATES = [
    "2026-01-15", "2026-02-15", "2026-03-15", "2026-04-01",
    "2026-04-05", "2026-04-10", "2026-04-12", "2026-04-14",
    "2026-04-17", "2026-04-20", "2026-04-25", "2026-04-28",
]


def _findings(rows: list[dict[str, Any]], metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    profile = profile_tabular_data("card chargeback disbursement tape", rows, metadata=metadata or {})
    harness = BankingHarness()
    return {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}


def test_bnk_find_15_fraud_style_structured_fields_citation_and_cross_check() -> None:
    """A fraud-style profile fires the upgraded finding: structured window +
    profile fields, the 0.158-vs-0.930 evidence citation in both the metric
    block and the interpretation, and the split-metadata cross-check measuring
    the immature recent-vintage share (4/12 = 33% > the 25% tolerance)."""
    rows = [
        {
            "loan_id": f"V{i:02d}",
            "disbursement_date": day,
            "observation_window_months": 1,
            "card_charge_amount": 100.0 + i,
            "is_chargeback_fraud": 1 if i % 6 == 0 else 0,
        }
        for i, day in enumerate(_DATES)
    ]
    findings = _findings(rows, {"target_column": "is_chargeback_fraud", "snapshot_date": "2026-04-30"})

    f15 = findings["BNK-FIND-15"]
    assert f15.severity == "warning"
    assert f15.metric_name == "label_maturity"

    metric = f15.metric_value
    # Pre-existing detection fields stay intact (test_32 parity, additive-only).
    assert metric["origination_date_column"] == "disbursement_date"
    assert metric["observation_window_column"] == "observation_window_months"
    assert metric["target"] == "is_chargeback_fraud"
    assert {"disbursement_date", "observation_window_months"} <= set(f15.affected_columns)

    # Structured upgrade: the provisional recommended window for fraud-style
    # labels is the 14-day chargeback maturation (Report 11 F8).
    assert metric["label_style"] == "fraud"
    assert metric["maturation_recommended_days"] == 14
    assert metric["maturation_profile"] == "provisional_default"
    assert "provisional, confirm profile" in metric["maturation_source"]
    assert "0.158" in metric["evidence"] and "0.930" in metric["evidence"]

    # Split-metadata cross-check: 8 of 12 rows sit in matured vintages as of
    # 2026-04-30; the 4 recent vintages exceed the quarter-of-rows tolerance.
    assert metric["as_of_metadata_key"] == "snapshot_date"
    assert metric["matured_rows"] == 8
    assert metric["evaluated_rows"] == 12
    assert metric["immature_vintage_share"] == round(4 / 12, 4)
    assert metric["immature_share_threshold"] == 0.25
    assert metric["immature_share_exceeded"] is True

    # The interpretation keeps the legacy sentence verbatim and appends the
    # citation + cross-check (additive; never blocks).
    assert ("label maturity: defaults may not have matured for recent vintages - "
            "vintage analysis required") in f15.interpretation
    assert "0.158" in f15.interpretation and "0.930" in f15.interpretation
    assert "EXCEEDS the 25% tolerance" in f15.interpretation
    assert "vintage" in f15.recommended_action
    assert "14-day fraud" in f15.recommended_action
    assert "provisional" in f15.recommended_action


def test_bnk_find_15_credit_style_recommends_90_days_without_cross_check() -> None:
    """A credit-style target (is_default) recommends the 90+ DPD maturation
    window; without split metadata there is no cross-check (no invented
    numbers), and the legacy texts stay byte-identical."""
    rows = [
        {
            "loan_id": f"V{i:03d}",
            "disbursement_date": f"2025-{(i % 12) + 1:02d}-15",
            "observation_window_months": 12,
            "fico_score": 690 + 2 * i,
            "loan_amount": 12000.0 + 500.0 * i,
            "is_default": 1 if i % 6 == 0 else 0,
        }
        for i in range(14)
    ]
    findings = _findings(rows)

    f15 = findings["BNK-FIND-15"]
    assert f15.severity == "warning"
    assert f15.metric_value["label_style"] == "credit"
    assert f15.metric_value["maturation_recommended_days"] == 90
    assert "90+ days-past-due" in f15.metric_value["maturation_source"]
    assert not any(key in f15.metric_value for key in (
        "as_of_metadata_key", "matured_rows", "evaluated_rows",
        "immature_vintage_share", "immature_share_exceeded",
    ))
    # Legacy test_32 assertions keep passing on the credit-style fixture.
    assert ("label maturity: defaults may not have matured for recent vintages - "
            "vintage analysis required") in f15.interpretation
    assert "vintage" in f15.recommended_action


def test_bnk_find_15_unresolved_target_leaves_window_unrecommended() -> None:
    """With no resolvable label there is no label style and no recommended
    window - the structured fields say so instead of guessing."""
    rows = [
        {
            "loan_id": f"V{i:02d}",
            "disbursement_date": day,
            "observation_window_months": 1,
            "loan_amount": 1000.0 + i,
        }
        for i, day in enumerate(_DATES)
    ]
    findings = _findings(rows)

    f15 = findings["BNK-FIND-15"]
    assert f15.severity == "warning"
    assert f15.metric_value["label_style"] == "unresolved"
    assert f15.metric_value["maturation_recommended_days"] is None
    assert f15.metric_value["maturation_source"] == ""
    assert "0.158" not in f15.interpretation  # no target -> no measured-magnitude citation


def test_bnk_find_15_cross_check_within_tolerance_when_vintages_matured() -> None:
    """When the snapshot as-of time leaves every sampled vintage matured, the
    cross-check reports a 0% immature share within tolerance (and the wording
    does not claim a breach)."""
    rows = [
        {
            "loan_id": f"V{i:02d}",
            "disbursement_date": day,
            "observation_window_months": 1,
            "card_charge_amount": 100.0 + i,
            "is_chargeback_fraud": 1 if i % 6 == 0 else 0,
        }
        for i, day in enumerate(_DATES[:8])
    ]
    findings = _findings(rows, {"target_column": "is_chargeback_fraud", "snapshot_date": "2026-05-10"})

    f15 = findings["BNK-FIND-15"]
    metric = f15.metric_value
    assert metric["matured_rows"] == 8
    assert metric["evaluated_rows"] == 8
    assert metric["immature_vintage_share"] == 0.0
    assert metric["immature_share_exceeded"] is False
    assert "EXCEEDS" not in f15.interpretation
    assert "within the 25% tolerance" in f15.interpretation
