"""Unit and integration tests for the Banking Industry Data Analysis Harness microservice."""

from __future__ import annotations

from fastapi.testclient import TestClient

from libs.harness_core.models import (
    ColumnSchema,
    CriticalityLevel,
    DatasetProfile,
    IndustryType,
)
from libs.harness_core.profiler import profile_tabular_data
from services.banking_harness.app import app
from services.banking_harness.harness import BankingHarness
from services.banking_harness.playbooks import SUB_DOMAINS

client = TestClient(app)


def _build_credit_risk_profile(include_leakage: bool = False) -> DatasetProfile:
    cols = [
        ColumnSchema(name="customer_id", dtype="identifier", unique_count=250, sample_values=["C001", "C001", "C002"]),
        ColumnSchema(name="transaction_id", dtype="identifier", unique_count=500, sample_values=["uuid-1", "uuid-2"]),
        ColumnSchema(name="statement_date", dtype="datetime", unique_count=12, sample_values=["2025-01-31", "2025-02-28"]),
        ColumnSchema(name="fico_score", dtype="numeric", null_ratio=0.05, unique_count=120, sample_values=[720, 640, 580]),
        ColumnSchema(name="days_past_due", dtype="numeric", null_ratio=0.0, unique_count=45, sample_values=[0, 15, 95]),
        ColumnSchema(name="credit_utilization", dtype="numeric", null_ratio=0.02, unique_count=200, sample_values=[0.25, 0.88]),
        ColumnSchema(name="loan_amount", dtype="numeric", null_ratio=0.0, unique_count=150, sample_values=[15000.0, 25000.0]),
        ColumnSchema(name="credit_limit", dtype="numeric", null_ratio=0.0, unique_count=100, sample_values=[20000.0, 30000.0]),
        ColumnSchema(name="interest_rate", dtype="numeric", null_ratio=0.0, unique_count=30, sample_values=[12.5, 18.9]),
        ColumnSchema(name="debt_to_income", dtype="numeric", null_ratio=0.01, unique_count=90, sample_values=[0.32, 0.48]),
        ColumnSchema(name="ext_source_bureau", dtype="numeric", null_ratio=0.15, unique_count=180, sample_values=[0.65, 0.21]),
        ColumnSchema(name="is_default", dtype="numeric", null_ratio=0.0, unique_count=2, sample_values=[0, 0, 1, 0]),
    ]
    if include_leakage:
        cols.extend(
            [
                ColumnSchema(
                    name="charge_off_date",
                    dtype="datetime",
                    null_ratio=0.88,
                    unique_count=15,
                    sample_values=[None, "2025-06-15"],
                ),
                ColumnSchema(
                    name="recovery_amount",
                    dtype="numeric",
                    null_ratio=0.88,
                    unique_count=20,
                    sample_values=[0.0, 1250.0],
                ),
                ColumnSchema(
                    name="collection_fee",
                    dtype="numeric",
                    null_ratio=0.90,
                    unique_count=10,
                    sample_values=[0.0, 250.0],
                ),
            ]
        )
    return DatasetProfile(
        dataset_name="amex_home_credit_default_panel",
        row_count=500,
        column_count=len(cols),
        columns=cols,
    )


def _build_fraud_profile() -> DatasetProfile:
    cols = [
        ColumnSchema(name="TransactionID", dtype="identifier", unique_count=1000, sample_values=["T1", "T2"]),
        ColumnSchema(name="TransactionDT", dtype="numeric", unique_count=980, sample_values=[86400, 86455]),
        ColumnSchema(name="TransactionAmt", dtype="numeric", unique_count=320, sample_values=[49.99, 9850.00]),
        ColumnSchema(name="card1", dtype="categorical", unique_count=210, sample_values=[13926, 2755]),
        ColumnSchema(name="addr1", dtype="categorical", unique_count=80, sample_values=[315, 325]),
        ColumnSchema(name="merchant_category_mcc", dtype="categorical", unique_count=45, sample_values=["5411", "5999"]),
        ColumnSchema(name="device_info", dtype="categorical", unique_count=65, sample_values=["iOS Device", "Windows"]),
        ColumnSchema(name="chargeback_date", dtype="datetime", null_ratio=0.99, unique_count=5, sample_values=[None]),
        ColumnSchema(name="is_fraud", dtype="numeric", unique_count=2, sample_values=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ]
    return DatasetProfile(
        dataset_name="ieee_cis_card_transaction_fraud_aml",
        row_count=1000,
        column_count=len(cols),
        columns=cols,
        metadata={"fraud_rate": 0.012},
    )


def _build_portfolio_profile() -> DatasetProfile:
    cols = [
        ColumnSchema(name="account_id", dtype="identifier", unique_count=300, sample_values=["A1", "A2"]),
        ColumnSchema(name="origination_date", dtype="datetime", unique_count=24, sample_values=["2023-01-01"]),
        ColumnSchema(name="maturity_date", dtype="datetime", unique_count=24, sample_values=["2028-01-01"]),
        ColumnSchema(name="principal_balance", dtype="numeric", unique_count=290, sample_values=[250000.0, 180000.0]),
        ColumnSchema(name="collateral_value", dtype="numeric", unique_count=250, sample_values=[320000.0, 220000.0]),
        ColumnSchema(name="loan_to_value_ltv", dtype="numeric", unique_count=120, sample_values=[0.78, 0.81]),
        ColumnSchema(name="net_interest_margin_nim", dtype="numeric", unique_count=80, sample_values=[0.034, 0.041]),
        ColumnSchema(name="prepayment_cpr", dtype="numeric", unique_count=90, sample_values=[0.06, 0.11]),
        ColumnSchema(name="npl_flag", dtype="numeric", unique_count=2, sample_values=[0, 1, 0, 0, 0, 0, 0, 0, 0, 1]),
    ]
    return DatasetProfile(
        dataset_name="commercial_loan_portfolio_deposits_vintage",
        row_count=300,
        column_count=len(cols),
        columns=cols,
    )


def test_detect_affinity_and_sub_domains() -> None:
    harness = BankingHarness()

    credit_profile = _build_credit_risk_profile()
    credit_score = harness.detect_affinity(credit_profile)
    assert credit_score >= 0.80
    assert harness.detect_sub_domain(credit_profile) == "credit_risk_and_default"

    fraud_profile = _build_fraud_profile()
    fraud_score = harness.detect_affinity(fraud_profile)
    assert fraud_score >= 0.70
    assert harness.detect_sub_domain(fraud_profile) == "transaction_fraud_and_aml"

    portfolio_profile = _build_portfolio_profile()
    portfolio_score = harness.detect_affinity(portfolio_profile)
    assert portfolio_score >= 0.70
    assert harness.detect_sub_domain(portfolio_profile) == "loan_portfolio_and_deposits"

    # Non-banking general ledger accounting dataset should score low
    gl_profile = DatasetProfile(
        dataset_name="erp_general_ledger_journal_entries",
        row_count=100,
        column_count=5,
        columns=[
            ColumnSchema(name="journal_id", dtype="identifier"),
            ColumnSchema(name="gl_account", dtype="categorical"),
            ColumnSchema(name="debit_amount", dtype="numeric"),
            ColumnSchema(name="credit_amount", dtype="numeric"),
            ColumnSchema(name="posting_date", dtype="datetime"),
        ],
    )
    assert harness.detect_affinity(gl_profile) < 0.25


def test_field_guidance_separates_critical_from_leakage_and_ids() -> None:
    harness = BankingHarness()
    profile = _build_credit_risk_profile(include_leakage=True)

    critical, ignore = harness.get_field_guidance(profile)
    assert len(critical) >= 4
    assert len(ignore) >= 2

    critical_matched = {col for fg in critical for col in fg.matched_columns}
    ignore_matched = {col for fg in ignore for col in fg.matched_columns}

    # Key banking drivers must be matched in what_is_critical
    assert "days_past_due" in critical_matched
    assert "credit_utilization" in critical_matched
    assert "fico_score" in critical_matched
    assert "is_default" in critical_matched
    assert "customer_id" in critical_matched

    # Leaked post-default columns and raw transaction UUIDs must be in what_to_ignore and NOT in what_is_critical
    for leaked in ("charge_off_date", "recovery_amount", "collection_fee", "transaction_id"):
        assert leaked in ignore_matched
        assert leaked not in critical_matched

    # Verify customer_id guidance warns against raw numeric usage and mandates GroupKFold
    customer_fg = next(fg for fg in critical if "customer_id" in fg.matched_columns)
    assert "GroupKFold" in customer_fg.handling_instruction
    assert customer_fg.criticality in (CriticalityLevel.RECOMMENDED, CriticalityLevel.MANDATORY)


def test_quality_gates_detect_leakage_negative_principal_bad_rates_and_imbalance() -> None:
    harness = BankingHarness()
    profile = _build_credit_risk_profile(include_leakage=True)
    # Set high null ratio on ext_source_bureau
    for col in profile.columns:
        if col.name == "ext_source_bureau":
            col.null_ratio = 0.72

    sample_rows = [
        {
            "customer_id": "C001",
            "loan_amount": -5000.0,  # Negative principal anomaly!
            "credit_limit": 20000.0,
            "interest_rate": 145.0,  # Out-of-bounds APR (>100%)!
            "is_default": 0,
        },
        {
            "customer_id": "C001",  # Repeated customer entity
            "loan_amount": 12000.0,
            "credit_limit": -100.0,  # Negative credit limit!
            "interest_rate": 15.5,
            "is_default": 0,
        },
        *[
            {
                "customer_id": f"C{i:03d}",
                "loan_amount": 10000.0,
                "credit_limit": 15000.0,
                "interest_rate": 12.0,
                "is_default": 0,
            }
            for i in range(2, 30)
        ],
    ]

    results = {r.gate_id: r for r in harness.evaluate_quality_gates(profile, sample_rows=sample_rows)}

    # BNK-GATE-01: Target leakage blocker must fail
    assert results["BNK-GATE-01"].passed is False
    assert results["BNK-GATE-01"].severity == "blocker"
    assert set(results["BNK-GATE-01"].affected_columns) >= {"charge_off_date", "recovery_amount", "collection_fee"}

    # BNK-GATE-02: Negative principal/limit blocker must fail
    assert results["BNK-GATE-02"].passed is False
    assert results["BNK-GATE-02"].severity == "blocker"
    assert set(results["BNK-GATE-02"].affected_columns) == {"loan_amount", "credit_limit"}

    # BNK-GATE-03: Interest rate bounds warning must fail
    assert results["BNK-GATE-03"].passed is False
    assert "interest_rate" in results["BNK-GATE-03"].affected_columns

    # BNK-GATE-04: High null ratio in bureau field must fail
    assert results["BNK-GATE-04"].passed is False
    assert "ext_source_bureau" in results["BNK-GATE-04"].affected_columns

    # BNK-GATE-05: Severe class imbalance (0% positive in 30 rows) must trigger warning
    assert results["BNK-GATE-05"].passed is False
    assert "is_default" in results["BNK-GATE-05"].affected_columns

    # BNK-GATE-06: Customer entity GroupKFold gate identifies customer_id & statement_date
    assert results["BNK-GATE-06"].passed is True
    assert "customer_id" in results["BNK-GATE-06"].affected_columns
    assert "GroupKFold" in results["BNK-GATE-06"].details


def test_build_harness_payload_and_competition_insights() -> None:
    harness = BankingHarness()
    profile = _build_fraud_profile()
    payload = harness.build_harness_payload(profile)

    assert payload.industry == IndustryType.BANKING
    assert payload.sub_domain == "transaction_fraud_and_aml"
    assert len(payload.analysis_angles) >= 6
    assert len(payload.quality_gates) >= 6
    assert len(payload.competition_insights) >= 3
    assert len(payload.step_by_step_workflow) >= 5

    # IEEE-CIS should be top insight for transaction_fraud_and_aml
    assert "IEEE-CIS" in payload.competition_insights[0].source_competition_or_benchmark
    assert "Amex" in " ".join(c.source_competition_or_benchmark for c in payload.competition_insights)
    assert "Home Credit" in " ".join(c.source_competition_or_benchmark for c in payload.competition_insights)

    # Verify compiled system prompt contains all core sections
    prompt = payload.system_prompt_directive
    assert "BANKING (transaction_fraud_and_aml)" in prompt
    assert "What Is Critical" in prompt
    assert "What To Ignore or Drop" in prompt
    assert "BNK-GATE-01" in prompt
    assert "chargeback_date" in prompt


def test_fastapi_endpoints() -> None:
    # 1. GET /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "healthy"
    assert health_data["industry"] == "banking"
    assert set(health_data["sub_domains"]) == set(SUB_DOMAINS)

    # 2. GET /playbooks
    pb_resp = client.get("/playbooks")
    assert pb_resp.status_code == 200
    pb_data = pb_resp.json()
    assert len(pb_data["playbooks"]) == 3
    assert len(pb_data["analysis_angles"]) >= 6

    pb_filtered = client.get("/playbooks", params={"sub_domain": "credit_risk_and_default"})
    assert pb_filtered.status_code == 200
    assert list(pb_filtered.json()["playbooks"].keys()) == ["credit_risk_and_default"]

    pb_invalid = client.get("/playbooks", params={"sub_domain": "unknown_domain"})
    assert pb_invalid.status_code == 404

    # 3. POST /detect-affinity with direct DatasetProfile body
    profile = _build_credit_risk_profile()
    aff_resp = client.post("/detect-affinity", json=profile.model_dump())
    assert aff_resp.status_code == 200
    aff_data = aff_resp.json()
    assert aff_data["industry"] == "banking"
    assert aff_data["affinity_score"] >= 0.80
    assert aff_data["sub_domain"] == "credit_risk_and_default"

    # 4. POST /analyze-profile with wrapped profile + sample_rows
    raw_rows = [
        {
            "customer_id": "C100",
            "statement_date": "2025-01-31",
            "fico_score": 695,
            "days_past_due": 35,
            "credit_utilization": 0.74,
            "loan_amount": 18000.0,
            "credit_limit": 24000.0,
            "interest_rate": 14.2,
            "debt_to_income": 0.39,
            "ext_source_bureau": 0.51,
            "is_default": 1,
        },
        {
            "customer_id": "C101",
            "statement_date": "2025-01-31",
            "fico_score": 760,
            "days_past_due": 0,
            "credit_utilization": 0.18,
            "loan_amount": 10000.0,
            "credit_limit": 30000.0,
            "interest_rate": 9.5,
            "debt_to_income": 0.21,
            "ext_source_bureau": 0.82,
            "is_default": 0,
        },
    ]
    profiled = profile_tabular_data("live_credit_sample", raw_rows)
    analyze_resp = client.post(
        "/analyze-profile",
        json={"profile": profiled.model_dump(), "sample_rows": raw_rows},
    )
    assert analyze_resp.status_code == 200
    payload_dict = analyze_resp.json()
    assert payload_dict["industry"] == "banking"
    assert payload_dict["sub_domain"] == "credit_risk_and_default"
    assert all(g["passed"] is True for g in payload_dict["gate_results"])
