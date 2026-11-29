"""Unit tests for the Agent Harness Orchestrator Service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from libs.harness_core.models import IndustryType
from services.orchestrator_service.app import app
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)

client = TestClient(app)


def test_orchestrator_banking_pipeline() -> None:
    orchestrator = HarnessOrchestrator()
    req = OrchestrationRequest(
        dataset_name="home_credit_risk_sample",
        rows=[
            {
                "customer_id": "C_10",
                "loan_id": "L_10",
                "fico_score": 620,
                "days_past_due": 45,
                "credit_limit": 10000.0,
                "current_balance": 8500.0,
                "is_default": 1,
            },
            {
                "customer_id": "C_11",
                "loan_id": "L_11",
                "fico_score": 760,
                "days_past_due": 0,
                "credit_limit": 20000.0,
                "current_balance": 3000.0,
                "is_default": 0,
            },
        ],
    )
    resp = orchestrator.orchestrate(req)
    assert resp.routing_decision.primary_industry == IndustryType.BANKING
    assert resp.primary_harness.industry in (IndustryType.BANKING, IndustryType.GENERAL)
    assert "AI Agent Data Analysis Harness Directive" in resp.combined_system_prompt
    assert len(resp.primary_harness.analysis_angles) >= 2
    assert len(resp.primary_harness.step_by_step_workflow) >= 3


def test_orchestrator_general_fallback_and_force_industry() -> None:
    orchestrator = HarnessOrchestrator()
    req = OrchestrationRequest(
        dataset_name="generic_survey_data",
        rows=[
            {"respondent_uid": "R1", "satisfaction_score": 4, "city_tier": "Tier1"},
            {"respondent_uid": "R2", "satisfaction_score": 5, "city_tier": "Tier2"},
        ],
    )
    resp = orchestrator.orchestrate(req)
    assert resp.routing_decision.primary_industry == IndustryType.GENERAL
    assert resp.primary_harness.industry == IndustryType.GENERAL
    assert any(fg.matched_columns for fg in resp.primary_harness.what_is_critical)
    assert any("respondent_uid" in fg.matched_columns for fg in resp.primary_harness.what_to_ignore)


def test_orchestrator_fastapi_endpoints() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    harnesses = client.get("/harnesses")
    assert harnesses.status_code == 200
    assert "banking" in harnesses.json()["harnesses"]

    orch_resp = client.post(
        "/orchestrate",
        json={
            "dataset_name": "gl_audit_sample",
            "rows": [
                {
                    "journal_id": "J1",
                    "gl_account": "1000",
                    "posting_date": "2025-03-01",
                    "debit_amount": 250.0,
                    "credit_amount": 0.0,
                },
                {
                    "journal_id": "J1",
                    "gl_account": "2000",
                    "posting_date": "2025-03-01",
                    "debit_amount": 0.0,
                    "credit_amount": 250.0,
                },
            ],
        },
    )
    assert orch_resp.status_code == 200
    data = orch_resp.json()
    assert data["routing_decision"]["primary_industry"] == "accounting"
    assert "combined_system_prompt" in data
