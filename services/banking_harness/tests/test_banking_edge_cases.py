"""Real-world Kaggle competition schema and edge-case tests for BankingHarness."""

from __future__ import annotations

from libs.harness_core.models import ColumnSchema, DatasetProfile, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.banking_harness.harness import BankingHarness


def test_amex_home_credit_and_ieee_cis_competition_schemas() -> None:
    harness = BankingHarness()

    # 1. Kaggle Amex Default Prediction schema
    amex_rows = [
        {"customer_ID": "CUST_A", "S_2": "2025-01-31", "P_2": 0.85, "D_39": 0.01, "B_1": 0.12, "S_3": 0.15, "target": 0},
        {"customer_ID": "CUST_A", "S_2": "2025-02-28", "P_2": 0.82, "D_39": 0.02, "B_1": 0.18, "S_3": 0.16, "target": 0},
        {"customer_ID": "CUST_B", "S_2": "2025-02-28", "P_2": 0.24, "D_39": 0.91, "B_1": 0.94, "S_3": 0.65, "target": 1},
        {"customer_ID": "CUST_C", "S_2": "2025-02-28", "P_2": 0.19, "D_39": 0.88, "B_1": 0.96, "S_3": 0.72, "target": 1},
    ]
    amex_profile = profile_tabular_data("amex_default_prediction_train", amex_rows)
    assert harness.detect_affinity(amex_profile) >= 0.70
    assert harness.detect_sub_domain(amex_profile) == "credit_risk_and_default"

    amex_payload = harness.build_harness_payload(amex_profile, sample_rows=amex_rows)
    assert amex_payload.industry == IndustryType.BANKING
    amex_findings = {f.finding_id: f for f in amex_payload.real_data_findings}
    assert "BNK-FIND-01" in amex_findings
    assert "BNK-FIND-02" in amex_findings
    assert amex_findings["BNK-FIND-02"].metric_value == 50.0  # 2 of 4 rows have B_1 > 0.85

    # 2. Kaggle Home Credit Default Risk schema
    hc_rows = [
        {
            "SK_ID_CURR": 100001,
            "AMT_CREDIT": "$450,000.00",
            "AMT_ANNUITY": "$45,000.00",
            "AMT_INCOME_TOTAL": "$90,000.00",  # 50% annuity-to-income (> 40% distress!)
            "EXT_SOURCE_1": 0.22,
            "DAYS_BIRTH": -12000,
            "DAYS_EMPLOYED": -1500,
            "TARGET": 1,
        },
        {
            "SK_ID_CURR": 100002,
            "AMT_CREDIT": "$200,000.00",
            "AMT_ANNUITY": "$12,000.00",
            "AMT_INCOME_TOTAL": "$120,000.00",  # 10% annuity-to-income
            "EXT_SOURCE_1": 0.78,
            "DAYS_BIRTH": -16000,
            "DAYS_EMPLOYED": -4500,
            "TARGET": 0,
        },
        {
            "SK_ID_CURR": 100003,
            "AMT_CREDIT": "$300,000.00",
            "AMT_ANNUITY": "$18,000.00",
            "AMT_INCOME_TOTAL": "$100,000.00",
            "EXT_SOURCE_1": 0.68,
            "DAYS_BIRTH": -14500,
            "DAYS_EMPLOYED": -3200,
            "TARGET": 0,
        },
        {
            "SK_ID_CURR": 100004,
            "AMT_CREDIT": "$500,000.00",
            "AMT_ANNUITY": "$55,000.00",
            "AMT_INCOME_TOTAL": "$100,000.00",  # 55% annuity-to-income (> 40% distress!)
            "EXT_SOURCE_1": 0.15,
            "DAYS_BIRTH": -11000,
            "DAYS_EMPLOYED": -800,
            "TARGET": 1,
        },
    ]
    hc_profile = profile_tabular_data("home_credit_application_train", hc_rows)
    assert harness.detect_affinity(hc_profile) >= 0.80
    assert harness.detect_sub_domain(hc_profile) == "credit_risk_and_default"

    hc_findings = {f.finding_id: f for f in harness.compute_real_data_findings(hc_profile, sample_rows=hc_rows)}
    assert hc_findings["BNK-FIND-02"].metric_value == 50.0  # 2 of 4 rows exceed 40% annuity-to-income
    assert hc_findings["BNK-FIND-04"].metric_value > 0  # Positive Basel Expected Loss computed on dirty $ strings

    # 3. Kaggle IEEE-CIS Fraud Detection schema
    ieee_rows = [
        {"TransactionID": 2987000, "TransactionDT": 86400, "TransactionAmt": "$50.00", "ProductCD": "W", "card1": 13926, "addr1": 315, "C1": 1.0, "D1": 14.0, "isFraud": 0},
        {"TransactionID": 2987001, "TransactionDT": 86460, "TransactionAmt": "$65.00", "ProductCD": "W", "card1": 13926, "addr1": 315, "C1": 2.0, "D1": 14.0, "isFraud": 0},
        {"TransactionID": 2987002, "TransactionDT": 86500, "TransactionAmt": "$9,500.00", "ProductCD": "H", "card1": 13926, "addr1": 315, "C1": 5.0, "D1": 0.0, "isFraud": 1},
        {"TransactionID": 2987003, "TransactionDT": 86600, "TransactionAmt": "$45.00", "ProductCD": "C", "card1": 4500, "addr1": 204, "C1": 1.0, "D1": 30.0, "isFraud": 0},
    ]
    ieee_profile = profile_tabular_data("ieee_cis_fraud_transaction", ieee_rows)
    assert harness.detect_affinity(ieee_profile) >= 0.80
    assert harness.detect_sub_domain(ieee_profile) == "transaction_fraud_and_aml"

    ieee_findings = {f.finding_id: f for f in harness.compute_real_data_findings(ieee_profile, sample_rows=ieee_rows)}
    assert "BNK-FIND-03" in ieee_findings
    assert "structuring band [$8k-$10k) hits=1" in ieee_findings["BNK-FIND-03"].interpretation


def test_dirty_currency_strings_leakage_iv_and_degenerate_inputs() -> None:
    harness = BankingHarness()

    dirty_rows = [
        {
            "customer_id": "C01",
            "loan_amount": "($2,500.00)",  # Accounting parenthesis negative principal!
            "credit_limit": "$10,000.00",
            "credit_utilization": "92.5%",
            "interest_rate": "135.0%",  # Out-of-bounds >100% APR!
            "recovery_amount": "$1,200.00",  # Post-default leakage!
            "is_default": 1,
        },
        {
            "customer_id": "C02",
            "loan_amount": "$15,000.00",
            "credit_limit": "$30,000.00",
            "credit_utilization": "25.0%",
            "interest_rate": "11.5%",
            "recovery_amount": "N/A",
            "is_default": 0,
        },
        {
            "customer_id": "C03",
            "loan_amount": "$20,000.00",
            "credit_limit": "$40,000.00",
            "credit_utilization": "30.0%",
            "interest_rate": "10.0%",
            "recovery_amount": "NULL",
            "is_default": 0,
        },
        {
            "customer_id": "C04",
            "loan_amount": "$12,000.00",
            "credit_limit": "$13,000.00",
            "credit_utilization": "91.0%",
            "interest_rate": "18.5%",
            "recovery_amount": "$950.00",
            "is_default": 1,
        },
    ]
    profile = profile_tabular_data("dirty_banking_ledger", dirty_rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=dirty_rows)}

    # Leakage gate & negative principal gate & APR bounds gate must all trigger on dirty strings
    assert gates["BNK-GATE-01"].passed is False
    assert "recovery_amount" in gates["BNK-GATE-01"].affected_columns
    assert gates["BNK-GATE-02"].passed is False
    assert "loan_amount" in gates["BNK-GATE-02"].affected_columns
    assert gates["BNK-GATE-03"].passed is False
    assert "interest_rate" in gates["BNK-GATE-03"].affected_columns

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=dirty_rows)}
    assert findings["BNK-FIND-01"].severity == "critical"
    assert findings["BNK-FIND-01"].metric_value > 0.50
    assert "recovery_amount" in findings["BNK-FIND-01"].affected_columns

    # Degenerate empty dataset and single empty dict row must not crash
    empty_profile = DatasetProfile(dataset_name="empty_bank", row_count=0, column_count=0, columns=[])
    assert harness.compute_real_data_findings(empty_profile, sample_rows=[]) == []
    assert harness.compute_real_data_findings(empty_profile, sample_rows=[{}]) == []

    # Profile-only execution (sample_rows=None, values in ColumnSchema.sample_values)
    profile_only = DatasetProfile(
        dataset_name="credit_profile_only",
        row_count=4,
        column_count=3,
        columns=[
            ColumnSchema(name="customer_id", dtype="identifier", sample_values=["C1", "C2", "C3", "C4"]),
            ColumnSchema(name="loan_amount", dtype="numeric", sample_values=[10000, 20000, 15000, 30000]),
            ColumnSchema(name="is_default", dtype="numeric", sample_values=[0, 1, 0, 1]),
        ],
    )
    po_findings = harness.compute_real_data_findings(profile_only, sample_rows=None)
    assert len(po_findings) >= 3
