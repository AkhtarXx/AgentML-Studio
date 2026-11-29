"""End-to-End Integration Tests for the 7-Industry AI Agent Data Analysis Harness."""

from __future__ import annotations

from fastapi.testclient import TestClient

from libs.harness_core.models import CriticalityLevel, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.accounting_harness.app import app as accounting_app
from services.accounting_harness.harness import AccountingHarness
from services.banking_harness.app import app as banking_app
from services.banking_harness.harness import BankingHarness
from services.ecommerce_harness.app import app as ecommerce_app
from services.ecommerce_harness.harness import EcommerceHarness
from services.healthcare_harness.app import app as healthcare_app
from services.healthcare_harness.harness import HealthcareHarness
from services.hr_harness.app import app as hr_app
from services.hr_harness.harness import HRHarness
from services.orchestrator_service.app import app as orchestrator_app
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)
from services.router_service.app import app as router_app
from services.router_service.classifier import DomainRouterClassifier
from services.supply_chain_harness.app import app as supply_chain_app
from services.supply_chain_harness.harness import SupplyChainHarness
from services.timeseries_harness.app import app as timeseries_app
from services.timeseries_harness.harness import TimeSeriesHarness


def _build_full_orchestrator() -> HarnessOrchestrator:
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


def test_e2e_banking_credit_risk_and_leakage_detection() -> None:
    """Verify full pipeline on a Banking Credit Default dataset with a post-default leakage column."""
    rows = [
        {
            "customer_id": "CUST_1001",
            "loan_id": "LN_9001",
            "as_of_date": "2025-01-31",
            "fico_score": 615,
            "days_past_due": 62,
            "credit_utilization": 0.91,
            "loan_amount": 18500.0,
            "interest_rate": 0.135,
            "charge_off_date": "2025-03-10",
            "recovery_amount": 1200.0,
            "is_default": 1,
        },
        {
            "customer_id": "CUST_1002",
            "loan_id": "LN_9002",
            "as_of_date": "2025-01-31",
            "fico_score": 755,
            "days_past_due": 0,
            "credit_utilization": 0.22,
            "loan_amount": 32000.0,
            "interest_rate": 0.059,
            "charge_off_date": None,
            "recovery_amount": 0.0,
            "is_default": 0,
        },
    ]

    orchestrator = _build_full_orchestrator()
    response = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="retail_credit_default_portfolio", rows=rows)
    )

    assert response.routing_decision.primary_industry == IndustryType.BANKING
    assert response.primary_harness.industry == IndustryType.BANKING
    assert len(response.primary_harness.what_is_critical) >= 2
    assert len(response.primary_harness.what_to_ignore) >= 1
    assert any(
        fg.criticality in (CriticalityLevel.MANDATORY, CriticalityLevel.RECOMMENDED)
        for fg in response.primary_harness.what_is_critical
    )
    assert len(response.primary_harness.quality_gates) >= 4
    assert any(not g.passed for g in response.primary_harness.gate_results)
    assert len(response.primary_harness.analysis_angles) >= 6
    assert len(response.primary_harness.real_data_findings) >= 1
    assert "BANKING" in response.combined_system_prompt


def test_e2e_accounting_general_ledger_and_audit_gates() -> None:
    """Verify full pipeline on an Accounting General Ledger dataset with unbalanced entries and SoD violation."""
    rows = [
        {
            "journal_id": "JE_2025_101",
            "gl_account": "1010-CASH",
            "posting_date": "2025-02-15",
            "effective_date": "2025-01-20",
            "debit_amount": 10000.0,
            "credit_amount": 0.0,
            "currency": "USD",
            "created_by": "usr_jsmith",
            "approved_by": "usr_jsmith",
            "vendor_id": "V_500",
        },
        {
            "journal_id": "JE_2025_101",
            "gl_account": "4010-REVENUE",
            "posting_date": "2025-02-15",
            "effective_date": "2025-01-20",
            "debit_amount": 0.0,
            "credit_amount": 9500.0,
            "currency": "EUR",
            "created_by": "usr_jsmith",
            "approved_by": "usr_jsmith",
            "vendor_id": "V_500",
        },
    ]

    orchestrator = _build_full_orchestrator()
    response = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="erp_general_ledger_extract", rows=rows)
    )

    assert response.routing_decision.primary_industry == IndustryType.ACCOUNTING
    assert response.primary_harness.industry == IndustryType.ACCOUNTING
    assert len(response.primary_harness.what_is_critical) >= 2
    assert len(response.primary_harness.analysis_angles) >= 6
    assert any(not g.passed for g in response.primary_harness.gate_results)
    assert len(response.primary_harness.real_data_findings) >= 1
    assert "ACCOUNTING" in response.combined_system_prompt


def test_e2e_timeseries_demand_forecasting_and_zero_inflation_gates() -> None:
    """Verify full pipeline on a Multi-Series Retail Demand Forecasting dataset."""
    rows = [
        {
            "timestamp": "2025-01-03",
            "store_id": "STORE_01",
            "item_id": "SKU_100",
            "demand": 0.0,
            "is_holiday": 0,
            "promo_flag": 1,
            "sell_price": 9.99,
        },
        {
            "timestamp": "2025-01-01",
            "store_id": "STORE_01",
            "item_id": "SKU_100",
            "demand": 0.0,
            "is_holiday": 1,
            "promo_flag": 0,
            "sell_price": 9.99,
        },
        {
            "timestamp": "2025-01-01",
            "store_id": "STORE_01",
            "item_id": "SKU_100",
            "demand": 18.0,
            "is_holiday": 1,
            "promo_flag": 0,
            "sell_price": 9.99,
        },
    ]

    orchestrator = _build_full_orchestrator()
    response = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="m5_retail_demand_series", rows=rows)
    )

    assert response.routing_decision.primary_industry == IndustryType.TIMESERIES
    assert response.primary_harness.industry == IndustryType.TIMESERIES
    assert len(response.primary_harness.what_is_critical) >= 2
    assert len(response.primary_harness.analysis_angles) >= 6
    assert any(not g.passed for g in response.primary_harness.gate_results)
    assert len(response.primary_harness.real_data_findings) >= 1
    assert "TIMESERIES" in response.combined_system_prompt


def test_e2e_ecommerce_customer_funnel_and_gates() -> None:
    """Verify full pipeline on an E-Commerce checkout/order dataset."""
    rows = [
        {
            "order_id": "ORD_101",
            "customer_id": "CUST_55",
            "session_id": "SESS_1",
            "cart_id": "CART_1",
            "product_id": "PROD_9",
            "unit_price": -15.0,
            "quantity": 2,
            "gmv": 45.0,
            "discount_amount": 60.0,
            "refund_amount": 45.0,
            "ab_variant": "treatment",
        },
        {
            "order_id": "ORD_102",
            "customer_id": "CUST_56",
            "session_id": "SESS_2",
            "cart_id": "CART_2",
            "product_id": "PROD_8",
            "unit_price": 50.0,
            "quantity": 1,
            "gmv": 50.0,
            "discount_amount": 5.0,
            "refund_amount": 0.0,
            "ab_variant": "control",
        },
    ]

    orchestrator = _build_full_orchestrator()
    response = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="ecommerce_orders_checkout", rows=rows)
    )

    assert response.routing_decision.primary_industry == IndustryType.ECOMMERCE
    assert response.primary_harness.industry == IndustryType.ECOMMERCE
    assert len(response.primary_harness.what_is_critical) >= 2
    assert len(response.primary_harness.analysis_angles) >= 6
    assert len(response.primary_harness.quality_gates) >= 5
    assert any(not g.passed for g in response.primary_harness.gate_results)
    assert len(response.primary_harness.real_data_findings) >= 1
    assert "ECOMMERCE" in response.combined_system_prompt


def test_e2e_healthcare_clinical_encounters_and_phi_vitals_gates() -> None:
    """Verify full pipeline on a Healthcare ICU encounter dataset with PHI and impossible vitals."""
    rows = [
        {
            "patient_id": "PAT_01",
            "encounter_id": "ENC_1001",
            "mrn": "MRN_998877",
            "patient_name": "John Doe",
            "icd10_code": "A41.9",
            "cpt_code": "99291",
            "heart_rate": 340,
            "sbp": 80,
            "dbp": 110,
            "spo2": 105,
            "sofa_score": 8,
            "discharge_disposition": "Expired",
            "readmitted_30d": 1,
        },
        {
            "patient_id": "PAT_01",
            "encounter_id": "ENC_1002",
            "mrn": "MRN_998877",
            "patient_name": "John Doe",
            "icd10_code": "J18.9",
            "cpt_code": "99223",
            "heart_rate": 88,
            "sbp": 122,
            "dbp": 78,
            "spo2": 97,
            "sofa_score": 2,
            "discharge_disposition": "Home",
            "readmitted_30d": 0,
        },
    ]

    orchestrator = _build_full_orchestrator()
    response = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="mimic_icu_patient_encounters", rows=rows)
    )

    assert response.routing_decision.primary_industry == IndustryType.HEALTHCARE
    assert response.primary_harness.industry == IndustryType.HEALTHCARE
    assert len(response.primary_harness.what_is_critical) >= 2
    assert len(response.primary_harness.analysis_angles) >= 6
    assert len(response.primary_harness.quality_gates) >= 5
    assert any(not g.passed for g in response.primary_harness.gate_results)
    assert len(response.primary_harness.real_data_findings) >= 1
    assert "HEALTHCARE" in response.combined_system_prompt


def test_e2e_supply_chain_inventory_and_stockout_censorship_gates() -> None:
    """Verify full pipeline on a Supply Chain & Inventory Replenishment dataset."""
    rows = [
        {
            "sku_id": "SKU_501",
            "warehouse_id": "WH_EAST",
            "supplier_id": "SUP_10",
            "on_hand_inventory": 0,
            "safety_stock": 50,
            "reorder_point": 80,
            "lead_time_days": -3,
            "order_qty": 200,
            "demand_qty": 0,
            "otif_flag": 0,
            "post_inspection_scrap_tag": "SCRAP_FAIL",
        },
        {
            "sku_id": "SKU_502",
            "warehouse_id": "WH_EAST",
            "supplier_id": "SUP_11",
            "on_hand_inventory": 140,
            "safety_stock": 40,
            "reorder_point": 75,
            "lead_time_days": 9,
            "order_qty": 100,
            "demand_qty": 35,
            "otif_flag": 1,
            "post_inspection_scrap_tag": "PASS",
        },
    ]

    orchestrator = _build_full_orchestrator()
    response = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="global_warehouse_inventory_otif", rows=rows)
    )

    assert response.routing_decision.primary_industry == IndustryType.SUPPLY_CHAIN
    assert response.primary_harness.industry == IndustryType.SUPPLY_CHAIN
    assert len(response.primary_harness.what_is_critical) >= 2
    assert len(response.primary_harness.analysis_angles) >= 6
    assert len(response.primary_harness.quality_gates) >= 5
    assert any(not g.passed for g in response.primary_harness.gate_results)
    assert len(response.primary_harness.real_data_findings) >= 1
    assert "SUPPLY_CHAIN" in response.combined_system_prompt


def test_e2e_hr_people_analytics_and_attrition_leakage_gates() -> None:
    """Verify full pipeline on an HR Workforce Attrition & Pay Equity dataset."""
    rows = [
        {
            "employee_id": "EMP_001",
            "department": "Engineering",
            "job_level": "L4",
            "base_salary": -95000.0,
            "compa_ratio": 0.94,
            "tenure_months": 28,
            "years_in_current_role": 2,
            "performance_rating": 4,
            "bradford_factor": 180,
            "gender": "F",
            "termination_date": "2025-02-01",
            "exit_interview_score": 2.1,
            "attrition": 1,
        },
        {
            "employee_id": "EMP_002",
            "department": "Engineering",
            "job_level": "L4",
            "base_salary": 115000.0,
            "compa_ratio": 1.08,
            "tenure_months": 48,
            "years_in_current_role": 3,
            "performance_rating": 5,
            "bradford_factor": 12,
            "gender": "M",
            "termination_date": None,
            "exit_interview_score": None,
            "attrition": 0,
        },
    ]

    orchestrator = _build_full_orchestrator()
    response = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name="hr_employee_attrition_and_comp", rows=rows)
    )

    assert response.routing_decision.primary_industry == IndustryType.HR
    assert response.primary_harness.industry == IndustryType.HR
    assert len(response.primary_harness.what_is_critical) >= 2
    assert len(response.primary_harness.analysis_angles) >= 6
    assert len(response.primary_harness.quality_gates) >= 5
    assert any(not g.passed for g in response.primary_harness.gate_results)
    assert len(response.primary_harness.real_data_findings) >= 1
    assert "HR" in response.combined_system_prompt


def test_all_nine_microservice_fastapi_apps_contract_compatibility() -> None:
    """Test all 9 FastAPI microservice apps (7 Industry Harnesses + Router + Orchestrator) via TestClient."""
    all_apps = (
        banking_app,
        accounting_app,
        timeseries_app,
        ecommerce_app,
        healthcare_app,
        supply_chain_app,
        hr_app,
        router_app,
        orchestrator_app,
    )
    for service_app in all_apps:
        client = TestClient(service_app)
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"

    sample_profile = profile_tabular_data(
        "loan_fraud_check",
        [
            {"loan_id": "L1", "fico_score": 650, "days_past_due": 30, "is_fraud": 0},
            {"loan_id": "L2", "fico_score": 590, "days_past_due": 90, "is_fraud": 1},
        ],
    )

    banking_client = TestClient(banking_app)
    aff_resp = banking_client.post("/detect-affinity", json=sample_profile.model_dump())
    assert aff_resp.status_code == 200

    orch_client = TestClient(orchestrator_app)
    full_resp = orch_client.post(
        "/orchestrate",
        json={
            "dataset_name": "loan_fraud_check",
            "rows": [
                {"loan_id": "L1", "fico_score": 650, "days_past_due": 30, "is_fraud": 0},
                {"loan_id": "L2", "fico_score": 590, "days_past_due": 90, "is_fraud": 1},
            ],
        },
    )
    assert full_resp.status_code == 200
    payload = full_resp.json()
    assert payload["primary_harness"]["industry"] == "banking"
    assert len(payload["combined_system_prompt"]) > 200
