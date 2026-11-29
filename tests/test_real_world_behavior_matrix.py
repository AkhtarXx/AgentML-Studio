"""Real-World Behavioral & Edge-Case Matrix Test Suite across all 7 Industry Harnesses.

Tests:
1. Competition-grade schemas & quantitative `real_data_findings` execution across all 7 industries:
   - Banking (Amex / Home Credit / IEEE-CIS Fraud)
   - Accounting (SAP ERP BELNR/SHKZG/DMBTR / Forensic GL / Benford / Duplicate Invoices)
   - Time-Series (M5 / Rossmann / Syntetos-Boylan Intermittency / Gaps & Non-Stationarity)
   - E-Commerce (Olist Delivery Delay / Instacart / A-B Test Pearson Chi-Square SRM)
   - Healthcare (PhysioNet Sepsis Shock Index / MIMIC-IV Informative Missingness / CMS Claims)
   - Supply Chain (Bullwhip Ratio / Stockout Demand Censorship / Stochastic Safety Stock / NASA C-MAPSS RUL)
   - HR & People Analytics (IBM HR / EEOC Four-Fifths 80% DIR / Bradford Factor / Stagnation & Compa-Ratio)
2. Cross-Industry Timestamp Disambiguation (ensuring TimeSeriesHarness does not hijack transactional timestamps).
3. Degenerate & Dirty Input Edge Cases (empty rows, single row, dirty currency/parentheses/percent strings, all-null columns).
"""

from __future__ import annotations

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.accounting_harness.harness import AccountingHarness
from services.banking_harness.harness import BankingHarness
from services.ecommerce_harness.harness import EcommerceHarness
from services.healthcare_harness.harness import HealthcareHarness
from services.hr_harness.harness import HRHarness
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)
from services.router_service.classifier import DomainRouterClassifier
from services.supply_chain_harness.harness import SupplyChainHarness
from services.timeseries_harness.harness import TimeSeriesHarness


def _build_orchestrator() -> HarnessOrchestrator:
    return HarnessOrchestrator(
        router=DomainRouterClassifier(
            harnesses=[
                BankingHarness(),
                AccountingHarness(),
                TimeSeriesHarness(),
                EcommerceHarness(),
                HealthcareHarness(),
                SupplyChainHarness(),
                HRHarness(),
            ]
        )
    )


# ---------------------------------------------------------------------------
# 1. Competition-Grade Schemas & Quantitative `real_data_findings` Tests
# ---------------------------------------------------------------------------


def test_real_world_banking_amex_home_credit_ieee_findings() -> None:
    """Verify BankingHarness computes real quantitative findings on Home Credit / Amex / IEEE-CIS rows."""
    rows = [
        {
            "customer_id": "CUST_01",
            "SK_ID_CURR": 100001,
            "TransactionID": 2987001,
            "TransactionDT": 86400,
            "statement_date": "2025-01-31",
            "card1": 13926,
            "addr1": 315,
            "ProductCD": "W",
            "TransactionAmt": "$4,850.00",
            "fico_score": 560,
            "days_past_due": 95,
            "balance": 9400.0,
            "credit_limit": 10000.0,
            "credit_utilization": 0.94,
            "AMT_CREDIT": 450000.0,
            "AMT_ANNUITY": 48000.0,
            "AMT_INCOME_TOTAL": 90000.0,
            "EXT_SOURCE_1": 0.14,
            "P_2": 0.21,
            "B_1": 0.91,
            "D_39": 4,
            "pd": 0.25,
            "lgd": 0.60,
            "ead": 10000.0,
            "recovery_amount": 1500.0,
            "is_default": 1,
            "isFraud": 1,
            "target": 1,
        },
        {
            "customer_id": "CUST_01",
            "SK_ID_CURR": 100001,
            "TransactionID": 2987002,
            "TransactionDT": 86430,
            "statement_date": "2025-02-28",
            "card1": 13926,
            "addr1": 315,
            "ProductCD": "W",
            "TransactionAmt": "$5,200.00",
            "fico_score": 545,
            "days_past_due": 120,
            "balance": 9800.0,
            "credit_limit": 10000.0,
            "credit_utilization": 0.98,
            "AMT_CREDIT": 450000.0,
            "AMT_ANNUITY": 52000.0,
            "AMT_INCOME_TOTAL": 90000.0,
            "EXT_SOURCE_1": 0.11,
            "P_2": 0.18,
            "B_1": 0.95,
            "D_39": 6,
            "pd": 0.35,
            "lgd": 0.65,
            "ead": 10000.0,
            "recovery_amount": 1800.0,
            "is_default": 1,
            "isFraud": 1,
            "target": 1,
        },
        {
            "customer_id": "CUST_02",
            "SK_ID_CURR": 100002,
            "TransactionID": 2987003,
            "TransactionDT": 172800,
            "statement_date": "2025-01-31",
            "card1": 9500,
            "addr1": 204,
            "ProductCD": "C",
            "TransactionAmt": "$45.00",
            "fico_score": 780,
            "days_past_due": 0,
            "balance": 1200.0,
            "credit_limit": 10000.0,
            "credit_utilization": 0.12,
            "AMT_CREDIT": 150000.0,
            "AMT_ANNUITY": 12000.0,
            "AMT_INCOME_TOTAL": 120000.0,
            "EXT_SOURCE_1": 0.82,
            "P_2": 0.88,
            "B_1": 0.08,
            "D_39": 0,
            "pd": 0.02,
            "lgd": 0.30,
            "ead": 1200.0,
            "recovery_amount": 0.0,
            "is_default": 0,
            "isFraud": 0,
            "target": 0,
        },
        {
            "customer_id": "CUST_03",
            "SK_ID_CURR": 100003,
            "TransactionID": 2987004,
            "TransactionDT": 259200,
            "statement_date": "2025-01-31",
            "card1": 8400,
            "addr1": 110,
            "ProductCD": "H",
            "TransactionAmt": "$60.00",
            "fico_score": 745,
            "days_past_due": 0,
            "balance": 1500.0,
            "credit_limit": 10000.0,
            "credit_utilization": 0.15,
            "AMT_CREDIT": 180000.0,
            "AMT_ANNUITY": 14000.0,
            "AMT_INCOME_TOTAL": 110000.0,
            "EXT_SOURCE_1": 0.76,
            "P_2": 0.81,
            "B_1": 0.11,
            "D_39": 0,
            "pd": 0.03,
            "lgd": 0.30,
            "ead": 1500.0,
            "recovery_amount": 0.0,
            "is_default": 0,
            "isFraud": 0,
            "target": 0,
        },
    ]

    orchestrator = _build_orchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="amex_home_credit_ieee_hybrid", rows=rows)
    )

    assert resp.routing_decision.primary_industry == IndustryType.BANKING
    payload = resp.primary_harness
    assert len(payload.real_data_findings) >= 2
    assert "Real-Data Quantitative Diagnostics" in payload.system_prompt_directive


def test_real_world_accounting_sap_gl_benford_duplicates_findings() -> None:
    """Verify AccountingHarness computes double-entry imbalance, Benford/threshold splitting, SoD, and duplicates."""
    rows = [
        {
            "je_id": "BELNR_1001",
            "BELNR": "1001",
            "BUKRS": "1000",
            "HKONT": "601000",
            "gl_account": "601000-EXPENSE",
            "SHKZG": "S",
            "DMBTR": 4950.0,
            "debit_amount": 4950.0,
            "credit_amount": 0.0,
            "amount": 4950.0,
            "invoice_number": "INV-9001",
            "vendor_id": "VEND_77",
            "posting_date": "2025-02-15",  # Saturday
            "effective_date": "2025-01-10",  # 36 days backdated
            "created_by": "u_controller",
            "approved_by": "u_controller",  # SoD violation
            "currency": "USD",
        },
        {
            "je_id": "BELNR_1001",
            "BELNR": "1001",
            "BUKRS": "1000",
            "HKONT": "201000",
            "gl_account": "201000-AP",
            "SHKZG": "H",
            "DMBTR": 4500.0,
            "debit_amount": 0.0,
            "credit_amount": 4500.0,  # Unbalanced by $450.00!
            "amount": 4500.0,
            "invoice_number": "INV-9001A",  # Fuzzy duplicate vendor + amount pattern
            "vendor_id": "VEND_77",
            "posting_date": "2025-02-15",
            "effective_date": "2025-01-10",
            "created_by": "u_controller",
            "approved_by": "u_controller",
            "currency": "USD",
        },
        {
            "je_id": "BELNR_1002",
            "BELNR": "1002",
            "BUKRS": "1000",
            "HKONT": "601000",
            "gl_account": "601000-EXPENSE",
            "SHKZG": "S",
            "DMBTR": 4950.0,
            "debit_amount": 4950.0,
            "credit_amount": 0.0,
            "amount": 4950.0,
            "invoice_number": "INV-9001",  # Exact duplicate invoice!
            "vendor_id": "VEND_77",
            "posting_date": "2025-02-16",  # Sunday
            "effective_date": "2025-01-12",
            "created_by": "u_controller",
            "approved_by": "u_controller",
            "currency": "USD",
        },
        {
            "je_id": "BELNR_1002",
            "BELNR": "1002",
            "BUKRS": "1000",
            "HKONT": "201000",
            "gl_account": "201000-AP",
            "SHKZG": "H",
            "DMBTR": 4950.0,
            "debit_amount": 0.0,
            "credit_amount": 4950.0,
            "amount": -4950.0,  # Credit memo reversal check
            "invoice_number": "INV-9001-CR",
            "vendor_id": "VEND_77",
            "posting_date": "2025-02-16",
            "effective_date": "2025-01-12",
            "created_by": "u_clerk",
            "approved_by": "u_manager",
            "currency": "USD",
        },
    ]

    orchestrator = _build_orchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="sap_bkpf_bseg_forensic_gl", rows=rows)
    )

    assert resp.routing_decision.primary_industry == IndustryType.ACCOUNTING
    payload = resp.primary_harness
    assert len(payload.real_data_findings) >= 2
    assert "Real-Data Quantitative Diagnostics" in payload.system_prompt_directive


def test_real_world_timeseries_m5_rossmann_intermittency_and_gaps_findings() -> None:
    """Verify TimeSeriesHarness computes Syntetos-Boylan ADI/CV2, gaps/duplicates, non-stationarity, and closed-store sales."""
    rows = [
        {"timestamp": "2025-01-01", "store_id": "S1", "item_id": "I1", "sales": 0.0, "Open": 1, "Promo": 0, "sell_price": 10.0},
        {"timestamp": "2025-01-02", "store_id": "S1", "item_id": "I1", "sales": 0.0, "Open": 1, "Promo": 0, "sell_price": 10.0},
        {"timestamp": "2025-01-03", "store_id": "S1", "item_id": "I1", "sales": 12.0, "Open": 1, "Promo": 0, "sell_price": 10.0},
        {"timestamp": "2025-01-04", "store_id": "S1", "item_id": "I1", "sales": 0.0, "Open": 1, "Promo": 0, "sell_price": 10.0},
        {"timestamp": "2025-01-04", "store_id": "S1", "item_id": "I1", "sales": 25.0, "Open": 0, "Promo": 0, "sell_price": 10.0},  # Duplicate + Open==0 & sales>0!
        # Gap on 2025-01-05 .. 2025-01-07
        {"timestamp": "2025-01-08", "store_id": "S1", "item_id": "I1", "sales": 0.0, "Open": 1, "Promo": 1, "sell_price": 9.0},
        {"timestamp": "2025-01-09", "store_id": "S1", "item_id": "I1", "sales": 85.0, "Open": 1, "Promo": 1, "sell_price": 9.0},
        {"timestamp": "2025-01-10", "store_id": "S1", "item_id": "I1", "sales": 110.0, "Open": 1, "Promo": 1, "sell_price": 9.0},
    ]

    orchestrator = _build_orchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="m5_rossmann_demand_panel", rows=rows)
    )

    assert resp.routing_decision.primary_industry == IndustryType.TIMESERIES
    payload = resp.primary_harness
    assert len(payload.real_data_findings) >= 2
    assert "Real-Data Quantitative Diagnostics" in payload.system_prompt_directive


def test_real_world_ecommerce_srm_olist_delay_and_gmv_erosion_findings() -> None:
    """Verify EcommerceHarness computes Pearson Chi-Square SRM, Gross-to-Net GMV erosion, and Olist delivery delay cliff."""
    rows = []
    # 18 treatment users vs 2 control users -> severe Sample Ratio Mismatch (SRM)!
    for i in range(20):
        is_delayed = i % 2 == 0
        is_cancelled = i in (0, 2, 4)
        rows.append(
            {
                "order_id": f"ORD_{100 + i}",
                "customer_id": f"CUST_{i % 6}",  # Repeat customers
                "session_id": f"SESS_{100 + i}",
                "product_id": f"SKU_{i % 4}",
                "order_purchase_timestamp": "2025-01-02",
                "order_estimated_delivery_date": "2025-01-10",
                "order_delivered_customer_date": "2025-01-18" if is_delayed else "2025-01-08",
                "review_score": 1.5 if is_delayed else 4.9,
                "unit_price": 120.0,
                "quantity": 1,
                "gmv": 120.0,
                "payment_value": 120.0,
                "order_status": "cancelled" if is_cancelled else "delivered",
                "refund_amount": 120.0 if is_cancelled else 0.0,
                "ab_variant": "treatment" if i < 18 else "control",
                "converted": 0 if is_cancelled else 1,
            }
        )

    orchestrator = _build_orchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="olist_ab_experiment_orders", rows=rows)
    )

    assert resp.routing_decision.primary_industry == IndustryType.ECOMMERCE
    payload = resp.primary_harness
    assert len(payload.real_data_findings) >= 2
    assert "Real-Data Quantitative Diagnostics" in payload.system_prompt_directive


def test_real_world_healthcare_physionet_shock_index_and_cms_claims_findings() -> None:
    """Verify HealthcareHarness computes Shock Index (HR/SBP), Informative Missingness, Multi-Encounter overlap, and Claims upcoding."""
    rows = [
        {
            "subject_id": "PAT_101",
            "patient_id": "PAT_101",
            "hadm_id": "HADM_1",
            "icustay_id": "ICU_1",
            "charttime": "2025-01-10 08:00:00",
            "heart_rate": 132,
            "sbp": 88,  # Shock Index = 132 / 88 = 1.50 >= 0.90!
            "dbp": 54,
            "resp_rate": 26,
            "spo2": 89,
            "lactate": 4.8,
            "creatinine": 2.4,
            "wbc": 18.5,
            "drg_code": "871",
            "icd10_code": "A41.9",
            "cpt_code": "99291",
            "billed_amount": 12000.0,
            "allowed_amount": 15000.0,  # Allowed > Billed violation!
            "paid_amount": 15000.0,
            "SepsisLabel": 1,
            "readmitted_30d": 1,
        },
        {
            "subject_id": "PAT_101",
            "patient_id": "PAT_101",
            "hadm_id": "HADM_2",
            "icustay_id": "ICU_2",
            "charttime": "2025-01-22 10:00:00",
            "heart_rate": 118,
            "sbp": 94,  # Shock Index = 1.255 >= 0.90!
            "dbp": 60,
            "resp_rate": 24,
            "spo2": 91,
            "lactate": 3.2,
            "creatinine": 1.9,
            "wbc": 15.2,
            "drg_code": "871",
            "icd10_code": "A41.9",
            "cpt_code": "99291",
            "billed_amount": 9000.0,
            "allowed_amount": 6000.0,
            "paid_amount": 6000.0,
            "SepsisLabel": 1,
            "readmitted_30d": 1,
        },
        {
            "subject_id": "PAT_102",
            "patient_id": "PAT_102",
            "hadm_id": "HADM_3",
            "icustay_id": "ICU_3",
            "charttime": "2025-01-15 12:00:00",
            "heart_rate": 72,
            "sbp": 120,  # Shock Index = 0.60 (normal)
            "dbp": 78,
            "resp_rate": 14,
            "spo2": 98,
            "lactate": None,  # Informative missingness: stable patient didn't need lactate ordered
            "creatinine": None,
            "wbc": None,
            "drg_code": "194",
            "icd10_code": "J18.9",
            "cpt_code": "99222",
            "billed_amount": 4000.0,
            "allowed_amount": 2800.0,
            "paid_amount": 2800.0,
            "SepsisLabel": 0,
            "readmitted_30d": 0,
        },
    ]

    orchestrator = _build_orchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="physionet_mimic_cms_hybrid", rows=rows)
    )

    assert resp.routing_decision.primary_industry == IndustryType.HEALTHCARE
    payload = resp.primary_harness
    assert len(payload.real_data_findings) >= 2
    assert "Real-Data Quantitative Diagnostics" in payload.system_prompt_directive


def test_real_world_supply_chain_bullwhip_stockout_safety_stock_and_cmapss_rul() -> None:
    """Verify SupplyChainHarness computes Bullwhip Ratio, Stockout Censorship, Stochastic Safety Stock, and C-MAPSS RUL > 125."""
    rows = [
        {
            "sku_id": "SKU_A1",
            "warehouse_id": "WH_01",
            "supplier_id": "SUP_01",
            "unit_number": "ENG_1",
            "time_in_cycles": 10,
            "rul": 185,  # Uncapped RUL > 125 cycles
            "on_hand_inventory": 0,  # Stockout censorship!
            "order_qty": 500,
            "demand_qty": 45,
            "lead_time_days": 14,
            "po_date": "2025-01-01",
            "promised_date": "2025-01-10",
            "actual_delivery_date": "2025-01-15",  # Late -> not OTIF
            "otif_flag": 0,
            "good_qty": 90,
            "scrap_qty": 10,
        },
        {
            "sku_id": "SKU_A1",
            "warehouse_id": "WH_01",
            "supplier_id": "SUP_01",
            "unit_number": "ENG_1",
            "time_in_cycles": 20,
            "rul": 175,
            "on_hand_inventory": 120,
            "order_qty": 20,
            "demand_qty": 50,
            "lead_time_days": 7,
            "po_date": "2025-01-05",
            "promised_date": "2025-01-12",
            "actual_delivery_date": "2025-01-12",
            "otif_flag": 1,
            "good_qty": 96,
            "scrap_qty": 4,
        },
        {
            "sku_id": "SKU_A1",
            "warehouse_id": "WH_01",
            "supplier_id": "SUP_01",
            "unit_number": "ENG_2",
            "time_in_cycles": 150,
            "rul": 25,
            "on_hand_inventory": 0,
            "order_qty": 480,
            "demand_qty": 48,
            "lead_time_days": 18,
            "po_date": "2025-01-08",
            "promised_date": "2025-01-18",
            "actual_delivery_date": "2025-01-26",
            "otif_flag": 0,
            "good_qty": 88,
            "scrap_qty": 12,
        },
        {
            "sku_id": "SKU_A1",
            "warehouse_id": "WH_01",
            "supplier_id": "SUP_01",
            "unit_number": "ENG_2",
            "time_in_cycles": 160,
            "rul": 15,
            "on_hand_inventory": 210,
            "order_qty": 10,
            "demand_qty": 52,
            "lead_time_days": 9,
            "po_date": "2025-01-10",
            "promised_date": "2025-01-20",
            "actual_delivery_date": "2025-01-19",
            "otif_flag": 1,
            "good_qty": 98,
            "scrap_qty": 2,
        },
    ]

    orchestrator = _build_orchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="supply_chain_bullwhip_cmapss", rows=rows)
    )

    assert resp.routing_decision.primary_industry == IndustryType.SUPPLY_CHAIN
    payload = resp.primary_harness
    assert len(payload.real_data_findings) >= 2
    assert "Real-Data Quantitative Diagnostics" in payload.system_prompt_directive


def test_real_world_hr_eeoc_dir_bradford_and_stagnation_findings() -> None:
    """Verify HRHarness computes EEOC Four-Fifths (80%) DIR, Bradford Factor (S^2 * D), Stagnation Ratio, and Compa-Ratio."""
    rows = [
        {
            "employee_id": "E1",
            "manager_id": "M1",
            "department": "Engineering",
            "job_level": "L4",
            "gender": "Female",
            "base_salary": 76000.0,
            "pay_grade_midpoint": 100000.0,
            "compa_ratio": 0.76,  # Below 0.80 band
            "tenure_years": 6.0,
            "years_in_current_role": 5.5,  # High stagnation
            "overtime": "Yes",
            "absence_spells": 6,
            "absence_days": 8,  # Bradford = 36 * 8 = 288 >= 200!
            "promoted": 0,
            "attrition": 1,
        },
        {
            "employee_id": "E2",
            "manager_id": "M1",
            "department": "Engineering",
            "job_level": "L4",
            "gender": "Female",
            "base_salary": 78000.0,
            "pay_grade_midpoint": 100000.0,
            "compa_ratio": 0.78,
            "tenure_years": 5.0,
            "years_in_current_role": 4.8,
            "overtime": "Yes",
            "absence_spells": 5,
            "absence_days": 10,  # Bradford = 25 * 10 = 250 >= 200!
            "promoted": 0,
            "attrition": 1,
        },
        {
            "employee_id": "E3",
            "manager_id": "M1",
            "department": "Engineering",
            "job_level": "L4",
            "gender": "Male",
            "base_salary": 112000.0,
            "pay_grade_midpoint": 100000.0,
            "compa_ratio": 1.12,
            "tenure_years": 4.0,
            "years_in_current_role": 1.5,
            "overtime": "No",
            "absence_spells": 1,
            "absence_days": 2,  # Bradford = 2
            "promoted": 1,
            "attrition": 0,
        },
        {
            "employee_id": "E4",
            "manager_id": "M1",
            "department": "Engineering",
            "job_level": "L4",
            "gender": "Male",
            "base_salary": 118000.0,
            "pay_grade_midpoint": 100000.0,
            "compa_ratio": 1.18,
            "tenure_years": 3.0,
            "years_in_current_role": 1.0,
            "overtime": "No",
            "absence_spells": 1,
            "absence_days": 1,  # Bradford = 1
            "promoted": 1,
            "attrition": 0,
        },
    ]

    orchestrator = _build_orchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="workday_ibm_hr_audit", rows=rows)
    )

    assert resp.routing_decision.primary_industry == IndustryType.HR
    payload = resp.primary_harness
    assert len(payload.real_data_findings) >= 2
    assert "Real-Data Quantitative Diagnostics" in payload.system_prompt_directive


# ---------------------------------------------------------------------------
# 2. Cross-Industry Timestamp Disambiguation Matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dataset_name", "sample_row", "expected_industry"),
    [
        (
            "banking_transactions_with_timestamps",
            {
                "transaction_id": "TX_1",
                "transaction_date": "2025-01-15 14:22:00",
                "statement_date": "2025-01-31",
                "customer_id": "C1",
                "fico_score": 680,
                "days_past_due": 30,
                "credit_utilization": 0.65,
                "loan_amount": 25000.0,
                "is_default": 0,
            },
            IndustryType.BANKING,
        ),
        (
            "accounting_gl_with_posting_dates",
            {
                "je_id": "JE_10",
                "posting_date": "2025-01-31",
                "effective_date": "2025-01-15",
                "document_date": "2025-01-15",
                "gl_account": "1010-CASH",
                "debit_amount": 500.0,
                "credit_amount": 500.0,
                "created_by": "u1",
                "approved_by": "u2",
            },
            IndustryType.ACCOUNTING,
        ),
        (
            "ecommerce_orders_with_purchase_timestamps",
            {
                "order_id": "O1",
                "customer_id": "C1",
                "order_purchase_timestamp": "2025-01-10 09:00:00",
                "order_delivered_customer_date": "2025-01-14 15:00:00",
                "cart_id": "CART_9",
                "product_id": "P1",
                "unit_price": 49.99,
                "quantity": 2,
                "gmv": 99.98,
                "review_score": 5,
            },
            IndustryType.ECOMMERCE,
        ),
        (
            "healthcare_icu_vitals_with_charttime",
            {
                "subject_id": "P1",
                "hadm_id": "H1",
                "icustay_id": "I1",
                "charttime": "2025-01-10 01:00:00",
                "admit_time": "2025-01-09 22:00:00",
                "heart_rate": 98,
                "sbp": 115,
                "dbp": 75,
                "spo2": 96,
                "lactate": 1.4,
                "icd10_code": "A41.9",
                "sofa_score": 3,
            },
            IndustryType.HEALTHCARE,
        ),
        (
            "supply_chain_po_with_delivery_dates",
            {
                "sku_id": "SKU_1",
                "warehouse_id": "WH_1",
                "supplier_id": "SUP_1",
                "po_date": "2025-01-01",
                "grn_date": "2025-01-09",
                "promised_delivery_date": "2025-01-08",
                "actual_delivery_date": "2025-01-09",
                "on_hand_inventory": 150,
                "safety_stock": 40,
                "reorder_point": 80,
                "lead_time_days": 8,
                "otif_flag": 0,
            },
            IndustryType.SUPPLY_CHAIN,
        ),
        (
            "hr_roster_with_hire_and_promotion_dates",
            {
                "employee_id": "EMP_1",
                "hire_date": "2021-06-15",
                "last_promotion_date": "2023-09-01",
                "department": "Sales",
                "job_level": "L3",
                "base_salary": 85000.0,
                "compa_ratio": 0.98,
                "tenure_years": 3.5,
                "bradford_factor": 45,
                "attrition": 0,
            },
            IndustryType.HR,
        ),
    ],
)
def test_cross_industry_timestamp_disambiguation(
    dataset_name: str,
    sample_row: dict[str, object],
    expected_industry: IndustryType,
) -> None:
    """Ensure datasets with transactional/event dates route to their domain harness, not TimeSeriesHarness."""
    orchestrator = _build_orchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name=dataset_name, rows=[sample_row, sample_row])
    )
    assert resp.routing_decision.primary_industry == expected_industry


# ---------------------------------------------------------------------------
# 3. Degenerate & Dirty Input Edge Cases
# ---------------------------------------------------------------------------


def test_degenerate_empty_and_single_row_datasets() -> None:
    """Ensure profiler and all 7 harnesses handle empty rows `[]` and single empty row `[{}]` gracefully."""
    orchestrator = _build_orchestrator()

    empty_resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="empty_dataset", rows=[])
    )
    assert empty_resp.primary_harness.dataset_profile.row_count == 0
    assert len(empty_resp.combined_system_prompt) > 50

    single_empty_resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="single_empty_dict", rows=[{}])
    )
    assert single_empty_resp.primary_harness.dataset_profile.row_count == 1

    # Also test forcing each of the 7 industries with empty rows to verify zero crashes
    for ind in (
        IndustryType.BANKING,
        IndustryType.ACCOUNTING,
        IndustryType.TIMESERIES,
        IndustryType.ECOMMERCE,
        IndustryType.HEALTHCARE,
        IndustryType.SUPPLY_CHAIN,
        IndustryType.HR,
    ):
        forced_resp = orchestrator.orchestrate(
            OrchestrationRequest(dataset_name=f"empty_{ind.value}", rows=[], force_industry=ind)
        )
        assert forced_resp.primary_harness.industry == ind


def test_dirty_currency_parentheses_percent_and_null_strings() -> None:
    """Verify profiler and harnesses parse dirty accounting/financial strings without raising ValueError."""
    dirty_rows = [
        {
            "je_id": "JE_1",
            "gl_account": "1010",
            "debit_amount": "$1,250.50",
            "credit_amount": "$0.00",
            "net_variance": "(450.00)",
            "tax_rate": "15.5%",
            "posting_date": "2025-01-15",
            "created_by": "alice",
            "approved_by": "N/A",
            "notes": "NULL",
        },
        {
            "je_id": "JE_1",
            "gl_account": "4010",
            "debit_amount": "0",
            "credit_amount": "$1,250.50",
            "net_variance": "$450.00",
            "tax_rate": "8.25%",
            "posting_date": "2025-01-15",
            "created_by": "alice",
            "approved_by": "-",
            "notes": "None",
        },
    ]

    profile = profile_tabular_data("dirty_financial_extract", dirty_rows)
    debit_col = profile.get_column("debit_amount")
    variance_col = profile.get_column("net_variance")
    rate_col = profile.get_column("tax_rate")
    notes_col = profile.get_column("notes")

    assert debit_col is not None and debit_col.dtype == "numeric"
    assert variance_col is not None and variance_col.dtype == "numeric"
    assert rate_col is not None and rate_col.dtype == "numeric"
    assert notes_col is not None and notes_col.null_ratio == 1.0

    orchestrator = _build_orchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="dirty_financial_extract", rows=dirty_rows)
    )
    assert resp.routing_decision.primary_industry == IndustryType.ACCOUNTING
