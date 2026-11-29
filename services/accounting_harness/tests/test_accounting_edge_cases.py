"""Edge-case and real-data quantitative findings tests for the Accounting & Corporate Finance Harness."""

from __future__ import annotations

from typing import Any

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.accounting_harness.harness import AccountingHarness


@pytest.fixture
def harness() -> AccountingHarness:
    return AccountingHarness()


def test_sap_bseg_bkpf_schema_and_double_entry_findings(harness: AccountingHarness) -> None:
    """Verify SAP FI BSEG/BKPF schema (BELNR, HKONT, DMBTR, SHKZG 'S'/'H', BUDAT, BLDAT, USNAM) and unbalanced voucher detection."""
    sap_rows: list[dict[str, Any]] = [
        {
            "BUKRS": "1000",
            "BELNR": "1900001001",
            "HKONT": "0000101000",
            "SHKZG": "S",  # Soll = Debit
            "DMBTR": "$15,000.00",
            "WAERS": "USD",
            "KURSF": "1.0",
            "BLDAT": "20260310",
            "BUDAT": "20260312",
            "USNAM": "SAP_CLERK1",
            "approved_by": "SAP_MGR1",
        },
        {
            "BUKRS": "1000",
            "BELNR": "1900001001",
            "HKONT": "0000400000",
            "SHKZG": "H",  # Haben = Credit
            "DMBTR": "15,000.00",
            "WAERS": "USD",
            "KURSF": "1.0",
            "BLDAT": "20260310",
            "BUDAT": "20260312",
            "USNAM": "SAP_CLERK1",
            "approved_by": "SAP_MGR1",
        },
        {
            "BUKRS": "1000",
            "BELNR": "1900001002",
            "HKONT": "0000610000",
            "SHKZG": "S",
            "DMBTR": "4,950.00",  # Sub-threshold split ($4,500-$4,999) and unbalanced voucher!
            "WAERS": "USD",
            "KURSF": "1.0",
            "BLDAT": "20260301",
            "BUDAT": "20260328",  # 27-day backdated lag + Saturday posting (2026-03-28 is Saturday)
            "USNAM": "CFO_ADMIN",
            "approved_by": "CFO_ADMIN",  # SoD violation
        },
    ]

    profile = profile_tabular_data("sap_bseg_bkpf_extract", sap_rows)
    assert harness.detect_affinity(profile) >= 0.85
    assert harness.detect_sub_domain(profile) == "general_ledger_and_journal_audit"

    payload = harness.build_harness_payload(profile, sample_rows=sap_rows)
    assert payload.industry == IndustryType.ACCOUNTING
    assert len(payload.real_data_findings) >= 3

    findings_by_id = {f.finding_id: f for f in payload.real_data_findings}

    # 1. Double-entry tie-out finding must catch BELNR 1900001002 imbalance of 4,950.00
    de_finding = findings_by_id["acct_finding_double_entry_tie_out"]
    assert de_finding.severity == "critical"
    assert de_finding.metric_value["total_debit"] == pytest.approx(19950.0)
    assert de_finding.metric_value["total_credit"] == pytest.approx(15000.0)
    assert de_finding.metric_value["net_imbalance"] == pytest.approx(4950.0)
    assert "1900001002" in de_finding.metric_value["unbalanced_vouchers"]

    # 2. SoD, weekend, and backdating scan must catch CFO_ADMIN, weekend 2026-03-28, and +27d lag
    ctrl_finding = findings_by_id["acct_finding_sod_weekend_and_backdating"]
    assert ctrl_finding.severity == "critical"
    assert ctrl_finding.metric_value["sod_violation_count"] == 1
    assert ctrl_finding.metric_value["weekend_posting_count"] >= 1
    assert ctrl_finding.metric_value["backdated_cutoff_count"] == 1


def test_benford_fraud_spikes_and_threshold_splitting(harness: AccountingHarness) -> None:
    """Verify Benford's Law First-Digit MAD and round-number/sub-threshold splitting detection on fabricated numbers."""
    fabricated_rows = [
        {"je_id": f"JE-{i}", "gl_account": "6000", "debit": 4900.0, "credit": 4900.0}
        for i in range(1, 21)
    ]
    profile = profile_tabular_data("manual_round_threshold_jes", fabricated_rows)
    findings = harness.compute_real_data_findings(profile, sample_rows=fabricated_rows)
    f_map = {f.finding_id: f for f in findings}

    assert "acct_finding_benford_and_thresholds" in f_map
    bf = f_map["acct_finding_benford_and_thresholds"]
    assert bf.severity == "warning"
    # All leading digits are 4 -> MAD is very high (> 0.15 >> 0.015 threshold)
    assert bf.metric_value["benford_mad"] > 0.15
    assert bf.metric_value["round_number_pct"] == 100.0
    assert bf.metric_value["sub_threshold_split_count"] == 40
    assert bf.metric_value["leading_digit_distribution"][4] == 1.0


def test_duplicate_invoices_vs_credit_memo_reversals_and_parentheses(
    harness: AccountingHarness,
) -> None:
    """Verify duplicate invoice detection separates true duplicates from credit-memo reversals '(2,500.00)'."""
    ap_rows = [
        # True duplicate invoice pair for VENDOR-100 ($8,200.00)
        {
            "invoice_id": "INV-5001",
            "vendor_id": "VENDOR-100",
            "invoice_date": "2026-03-01",
            "invoice_amount": "$8,200.00",
        },
        {
            "invoice_id": "INV-5001A",
            "vendor_id": "VENDOR-100",
            "invoice_date": "2026-03-02",
            "invoice_amount": "8,200.00",
        },
        # Original invoice + legitimate credit-memo reversal in accounting parentheses '(2,500.00)'
        {
            "invoice_id": "INV-6001",
            "vendor_id": "VENDOR-200",
            "invoice_date": "2026-03-05",
            "invoice_amount": "$2,500.00",
        },
        {
            "invoice_id": "CM-6001",
            "vendor_id": "VENDOR-200",
            "invoice_date": "2026-03-06",
            "invoice_amount": "(2,500.00)",
        },
    ]

    profile = profile_tabular_data("ap_disbursement_audit", ap_rows)
    findings = harness.compute_real_data_findings(profile, sample_rows=ap_rows)
    f_map = {f.finding_id: f for f in findings}

    assert "acct_finding_duplicate_invoices_and_reversals" in f_map
    dup_f = f_map["acct_finding_duplicate_invoices_and_reversals"]
    assert dup_f.severity == "warning"
    assert dup_f.metric_value["duplicate_cluster_count"] == 1
    assert dup_f.metric_value["duplicate_exposure_amount"] == pytest.approx(8200.0)
    assert dup_f.metric_value["credit_memo_reversal_count"] == 1


def test_degenerate_empty_and_dirty_null_inputs(harness: AccountingHarness) -> None:
    """Ensure AccountingHarness handles empty rows, single empty dict, and dirty null strings gracefully."""
    empty_profile = profile_tabular_data("empty_gl", [])
    payload_empty = harness.build_harness_payload(empty_profile, sample_rows=[])
    assert payload_empty.industry == IndustryType.ACCOUNTING

    dirty_rows = [
        {"je_id": "N/A", "gl_account": "null", "debit": "-", "credit": "None", "posting_date": "NaN"}
    ]
    dirty_profile = profile_tabular_data("dirty_gl", dirty_rows)
    payload_dirty = harness.build_harness_payload(dirty_profile, sample_rows=dirty_rows)
    assert payload_dirty.industry == IndustryType.ACCOUNTING
    gate_map = {g.gate_id: g for g in payload_dirty.gate_results}
    assert gate_map["missing_gl_or_voucher_id"].passed is False
