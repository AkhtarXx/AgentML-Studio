"""Comprehensive pytest suite for the Accounting & Corporate Finance Harness microservice."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
import pytest

from libs.harness_core.models import (
    ColumnSchema,
    CriticalityLevel,
    DatasetProfile,
    IndustryType,
)
from libs.harness_core.profiler import profile_tabular_data
from services.accounting_harness.app import app
from services.accounting_harness.harness import AccountingHarness
from services.accounting_harness.playbooks import (
    ACCOUNTING_SUB_DOMAINS,
    BENFORD_FIRST_DIGIT_PROBS,
    get_all_playbooks,
    get_sub_domain_playbook,
)

client = TestClient(app)


@pytest.fixture
def harness() -> AccountingHarness:
    """Return a fresh AccountingHarness instance."""
    return AccountingHarness()


@pytest.fixture
def balanced_gl_rows() -> list[dict[str, Any]]:
    """Sample balanced General Ledger / Journal Entry rows with clean SoD and single currency."""
    return [
        {
            "je_id": "JE-2026-0001",
            "gl_account": "1010-CASH",
            "cost_center": "CC-100",
            "posting_date": "2026-03-15",
            "effective_date": "2026-03-14",
            "debit": 12500.00,
            "credit": 0.00,
            "currency": "USD",
            "fx_rate": 1.0,
            "created_by": "j_smith",
            "approved_by": "m_controller",
            "ui_layout": "grid_compact",
            "print_timestamp": "2026-04-01T09:00:00",
            "row_id": 1,
        },
        {
            "je_id": "JE-2026-0001",
            "gl_account": "4000-REVENUE",
            "cost_center": "CC-100",
            "posting_date": "2026-03-15",
            "effective_date": "2026-03-14",
            "debit": 0.00,
            "credit": 12500.00,
            "currency": "USD",
            "fx_rate": 1.0,
            "created_by": "j_smith",
            "approved_by": "m_controller",
            "ui_layout": "grid_compact",
            "print_timestamp": "2026-04-01T09:00:00",
            "row_id": 2,
        },
        {
            "je_id": "JE-2026-0002",
            "gl_account": "6100-OPEX",
            "cost_center": "CC-200",
            "posting_date": "2026-03-18",
            "effective_date": "2026-03-18",
            "debit": 4320.50,
            "credit": 0.00,
            "currency": "USD",
            "fx_rate": 1.0,
            "created_by": "a_clerk",
            "approved_by": "m_controller",
            "ui_layout": "grid_compact",
            "print_timestamp": "2026-04-01T09:00:00",
            "row_id": 3,
        },
        {
            "je_id": "JE-2026-0002",
            "gl_account": "2010-AP",
            "cost_center": "CC-200",
            "posting_date": "2026-03-18",
            "effective_date": "2026-03-18",
            "debit": 0.00,
            "credit": 4320.50,
            "currency": "USD",
            "fx_rate": 1.0,
            "created_by": "a_clerk",
            "approved_by": "m_controller",
            "ui_layout": "grid_compact",
            "print_timestamp": "2026-04-01T09:00:00",
            "row_id": 4,
        },
    ]


@pytest.fixture
def ar_ap_reconciliation_rows() -> list[dict[str, Any]]:
    """Sample Accounts Payable / Accounts Receivable sub-ledger rows."""
    return [
        {
            "invoice_id": "INV-9001",
            "vendor_id": "VEND-44",
            "po_number": "PO-7781",
            "goods_receipt_id": "GR-5501",
            "invoice_date": "2026-02-01",
            "due_date": "2026-03-03",
            "posting_date": "2026-02-02",
            "invoice_amount": 18400.00,
            "payable_balance": 18400.00,
            "aging_bucket": "31-60",
            "dpo": 42,
            "currency": "USD",
        },
        {
            "invoice_id": "INV-9001A",
            "vendor_id": "VEND-44",
            "po_number": "PO-7781",
            "goods_receipt_id": "GR-5501",
            "invoice_date": "2026-02-03",
            "due_date": "2026-03-05",
            "posting_date": "2026-02-04",
            "invoice_amount": 18400.00,
            "payable_balance": 18400.00,
            "aging_bucket": "31-60",
            "dpo": 42,
            "currency": "USD",
        },
    ]


@pytest.fixture
def financial_statement_rows() -> list[dict[str, Any]]:
    """Sample Trial Balance & Financial Statement working capital rows."""
    return [
        {
            "fiscal_period": "2026-Q1",
            "trial_balance_account": "TB-SUMMARY",
            "total_assets": 2500000.0,
            "total_liabilities": 1500000.0,
            "equity": 1000000.0,
            "retained_earnings": 620000.0,
            "revenue": 1200000.0,
            "cogs": 700000.0,
            "gross_margin": 0.4167,
            "ebitda": 280000.0,
            "net_income": 195000.0,
            "operating_cash_flow": 140000.0,
            "accrual_ratio": 0.022,
            "working_capital": 410000.0,
        }
    ]


def test_playbooks_completeness() -> None:
    """Verify playbooks cover all 3 sub-domains and Benford's Law first-digit distribution sums to 1.0."""
    all_pb = get_all_playbooks()
    assert set(all_pb.keys()) == set(ACCOUNTING_SUB_DOMAINS)
    assert abs(sum(BENFORD_FIRST_DIGIT_PROBS.values()) - 1.0) < 1e-4
    assert BENFORD_FIRST_DIGIT_PROBS[1] == pytest.approx(0.30103, rel=1e-4)
    assert BENFORD_FIRST_DIGIT_PROBS[9] == pytest.approx(0.045757, rel=1e-4)

    for sd in ACCOUNTING_SUB_DOMAINS:
        pb = get_sub_domain_playbook(sd)
        assert pb["sub_domain"] == sd
        assert len(pb["core_invariants"]) >= 3
        assert len(pb["forensic_tests"]) >= 3
        assert len(pb["workflow_steps"]) >= 5


def test_gl_audit_affinity_subdomain_and_field_guidance(
    harness: AccountingHarness,
    balanced_gl_rows: list[dict[str, Any]],
) -> None:
    """Test GL & Journal Audit detection, field guidance (critical vs ignore), and passing quality gates."""
    profile = profile_tabular_data("sap_general_ledger_je_2026", balanced_gl_rows)
    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.85

    sub_domain = harness.detect_sub_domain(profile)
    assert sub_domain == "general_ledger_and_journal_audit"

    payload = harness.build_harness_payload(profile, sample_rows=balanced_gl_rows)
    assert payload.industry == IndustryType.ACCOUNTING
    assert payload.sub_domain == "general_ledger_and_journal_audit"
    assert len(payload.analysis_angles) >= 6

    # Check critical matched columns include debit, credit, gl_account, je_id, posting_date, created_by/approved_by
    critical_matched = {col for fg in payload.what_is_critical for col in fg.matched_columns}
    for expected_col in ("debit", "credit", "gl_account", "je_id", "posting_date", "created_by", "approved_by"):
        assert expected_col in critical_matched

    # Check ignored matched columns include ERP UI layout, print timestamp, and surrogate row_id
    ignore_matched = {col for fg in payload.what_to_ignore for col in fg.matched_columns}
    for ignored_col in ("ui_layout", "print_timestamp", "row_id"):
        assert ignored_col in ignore_matched
    for fg in payload.what_to_ignore:
        assert fg.criticality == CriticalityLevel.IGNORE_OR_DROP

    # All quality gates should pass on balanced_gl_rows
    gate_map = {g.gate_id: g for g in payload.gate_results}
    assert gate_map["unbalanced_debits_credits"].passed is True
    assert gate_map["segregation_of_duties_violation"].passed is True
    assert gate_map["missing_gl_or_voucher_id"].passed is True
    assert gate_map["multi_currency_unnormalized"].passed is True
    assert gate_map["backdated_or_future_posting_anomaly"].passed is True
    assert gate_map["sign_convention_inconsistency"].passed is True
    assert "AI Agent Data Analysis Harness Directive: ACCOUNTING" in payload.system_prompt_directive


def test_ar_ap_reconciliation_subdomain_classification(
    harness: AccountingHarness,
    ar_ap_reconciliation_rows: list[dict[str, Any]],
) -> None:
    """Test AR/AP & Reconciliation sub-domain detection and prioritized analysis angles."""
    profile = profile_tabular_data("ap_vendor_invoices_aging", ar_ap_reconciliation_rows)
    assert harness.detect_affinity(profile) >= 0.75
    sub_domain = harness.detect_sub_domain(profile)
    assert sub_domain == "accounts_receivable_payable_and_reconciliation"

    angles = harness.get_analysis_angles(profile, sub_domain)
    top_ids = {a.angle_id for a in angles[:3]}
    assert "duplicate_invoice_and_vendor_anomaly" in top_ids
    assert "ar_ap_aging_and_working_capital_bridge" in top_ids


def test_financial_statements_subdomain_classification(
    harness: AccountingHarness,
    financial_statement_rows: list[dict[str, Any]],
) -> None:
    """Test Financial Statements & Working Capital sub-domain detection."""
    profile = profile_tabular_data("corporate_trial_balance_and_wc", financial_statement_rows)
    assert harness.detect_affinity(profile) >= 0.75
    sub_domain = harness.detect_sub_domain(profile)
    assert sub_domain == "financial_statements_and_working_capital"

    angles = harness.get_analysis_angles(profile, sub_domain)
    top_ids = {a.angle_id for a in angles[:2]}
    assert "accrual_to_cash_quality_and_cutoff" in top_ids


def test_quality_gate_failures_unbalanced_sod_multicurrency_backdated(
    harness: AccountingHarness,
) -> None:
    """Verify quality gates fail on unbalanced debits/credits, SoD violations, multi-currency without FX, backdating, and negative sign conventions."""
    corrupted_rows = [
        {
            "je_id": "JE-9901",
            "gl_account": "1010-CASH",
            "posting_date": "2026-04-25",
            "effective_date": "2026-03-01",  # 55-day backdated lag (> 15 days)
            "debit": 50000.00,
            "credit": 0.00,
            "currency": "USD",
            "created_by": "cfo_override",
            "approved_by": "cfo_override",  # SoD violation: created_by == approved_by
        },
        {
            "je_id": "JE-9901",
            "gl_account": "",  # Missing GL account identifier
            "posting_date": "2026-04-25",
            "effective_date": "2026-03-01",
            "debit": 0.00,
            "credit": 42000.00,  # Unbalanced by 8,000.00!
            "currency": "EUR",  # Mixed USD and EUR without fx_rate column!
            "created_by": "j_doe",
            "approved_by": "m_approver",
        },
        {
            "je_id": "JE-9902",
            "gl_account": "5000-EXPENSE",
            "posting_date": "2026-04-25",
            "effective_date": "2026-04-24",
            "debit": -1000.00,  # Negative value in explicit debit column!
            "credit": -1000.00,
            "currency": "USD",
            "created_by": "j_doe",
            "approved_by": "m_approver",
        },
    ]

    profile = DatasetProfile(
        dataset_name="corrupted_general_ledger",
        row_count=3,
        column_count=9,
        columns=[
            ColumnSchema(name="je_id", dtype="identifier", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="gl_account", dtype="categorical", null_ratio=0.333, unique_count=2),
            ColumnSchema(name="posting_date", dtype="datetime", null_ratio=0.0, unique_count=1),
            ColumnSchema(name="effective_date", dtype="datetime", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="debit", dtype="numeric", null_ratio=0.0, unique_count=3),
            ColumnSchema(name="credit", dtype="numeric", null_ratio=0.0, unique_count=3),
            ColumnSchema(name="currency", dtype="categorical", null_ratio=0.0, unique_count=2, sample_values=["USD", "EUR"]),
            ColumnSchema(name="created_by", dtype="identifier", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="approved_by", dtype="identifier", null_ratio=0.0, unique_count=2),
        ],
    )

    gate_results = harness.evaluate_quality_gates(profile, sample_rows=corrupted_rows)
    gate_map = {g.gate_id: g for g in gate_results}

    # 1. Unbalanced Debits vs Credits must fail
    assert gate_map["unbalanced_debits_credits"].passed is False
    assert "imbalance=8,000.00" in gate_map["unbalanced_debits_credits"].details
    assert "JE-9901" in gate_map["unbalanced_debits_credits"].details

    # 2. SoD violation must fail and name cfo_override
    assert gate_map["segregation_of_duties_violation"].passed is False
    assert "cfo_override" in gate_map["segregation_of_duties_violation"].details

    # 3. Missing GL account must fail
    assert gate_map["missing_gl_or_voucher_id"].passed is False
    assert "gl_account" in gate_map["missing_gl_or_voucher_id"].affected_columns

    # 4. Multi-currency without FX normalization must fail
    assert gate_map["multi_currency_unnormalized"].passed is False
    assert "currency" in gate_map["multi_currency_unnormalized"].affected_columns

    # 5. Backdated posting anomaly must fail
    assert gate_map["backdated_or_future_posting_anomaly"].passed is False
    assert "lag=55d" in gate_map["backdated_or_future_posting_anomaly"].details

    # 6. Sign convention inconsistency must fail
    assert gate_map["sign_convention_inconsistency"].passed is False
    assert "debit" in gate_map["sign_convention_inconsistency"].affected_columns


def test_fastapi_endpoints(balanced_gl_rows: list[dict[str, Any]]) -> None:
    """Test /health, /detect-affinity, /analyze-profile, and /playbooks FastAPI endpoints."""
    # 1. /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"
    assert health_resp.json()["industry"] == "accounting"

    # 2. /playbooks (all and filtered)
    pb_resp = client.get("/playbooks")
    assert pb_resp.status_code == 200
    assert len(pb_resp.json()["sub_domains"]) == 3

    pb_gl = client.get("/playbooks", params={"sub_domain": "general_ledger_and_journal_audit"})
    assert pb_gl.status_code == 200
    assert pb_gl.json()["sub_domain"] == "general_ledger_and_journal_audit"

    pb_invalid = client.get("/playbooks", params={"sub_domain": "non_existent"})
    assert pb_invalid.status_code == 404

    # 3. /detect-affinity (both raw profile body and wrapped profile body)
    profile = profile_tabular_data("gl_audit_extract", balanced_gl_rows)
    aff_resp = client.post("/detect-affinity", json=profile.model_dump())
    assert aff_resp.status_code == 200
    aff_data = aff_resp.json()
    assert aff_data["industry"] == "accounting"
    assert aff_data["affinity"] >= 0.85
    assert aff_data["sub_domain"] == "general_ledger_and_journal_audit"

    # 4. /analyze-profile with profile + sample_rows
    analyze_resp = client.post(
        "/analyze-profile",
        json={"profile": profile.model_dump(), "sample_rows": balanced_gl_rows},
    )
    assert analyze_resp.status_code == 200
    payload_data = analyze_resp.json()
    assert payload_data["industry"] == "accounting"
    assert payload_data["sub_domain"] == "general_ledger_and_journal_audit"
    assert len(payload_data["what_is_critical"]) >= 5
    assert len(payload_data["what_to_ignore"]) >= 3
    assert len(payload_data["analysis_angles"]) == 6
    assert len(payload_data["quality_gates"]) == 9
    assert all(g["passed"] is True for g in payload_data["gate_results"])
    assert "Double-Entry" in payload_data["system_prompt_directive"]


def test_cross_domain_negative_affinity(harness: AccountingHarness) -> None:
    """Ensure non-accounting datasets (Banking credit risk, IoT time-series) receive low accounting affinity."""
    banking_profile = profile_tabular_data(
        "retail_credit_default_risk",
        [
            {
                "loan_id": "LN-100",
                "customer_id": "CUST-1",
                "credit_score": 710,
                "credit_limit": 15000.0,
                "credit_utilization": 0.42,
                "days_past_due": 35,
                "is_default": 0,
            }
        ],
    )
    assert harness.detect_affinity(banking_profile) < 0.20

    ts_profile = profile_tabular_data(
        "iot_sensor_telemetry",
        [
            {
                "timestamp": "2026-01-01T00:00:00",
                "sensor_id": "SENS-01",
                "temperature": 72.4,
                "vibration_hz": 12.1,
            }
        ],
    )
    assert harness.detect_affinity(ts_profile) < 0.15

