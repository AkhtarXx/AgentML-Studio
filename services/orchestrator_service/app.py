"""FastAPI application for the API Gateway & Agent Harness Orchestrator Microservice."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.orchestrator_service.contract import build_agent_report_contract
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
    OrchestrationResponse,
)
from services.orchestrator_service.verification import (
    VerifyAgentReportRequest,
    VerifyAgentReportResponse,
)

app = FastAPI(
    title="Multi-Industry AI Agent Data Analysis Harness Orchestrator",
    description=(
        "Coordinates tabular schema profiling, domain affinity routing, quality gate verification, "
        "and competition-grade AI Agent system prompt compilation across Banking, Accounting, and Time-Series."
    ),
    version="0.1.0",
)

orchestrator = HarnessOrchestrator()


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return orchestrator health and available industry harnesses."""
    return {
        "status": "healthy",
        "service": "orchestrator_service",
        "available_industries": [
            ind.value for ind in orchestrator.router.registered_industries
        ],
    }


@app.get("/harnesses")
def list_harnesses() -> dict[str, Any]:
    """List registered industry harnesses and routing configuration."""
    industries = orchestrator.router.registered_industries
    return {
        "harnesses": [ind.value for ind in industries],
        "fallback_industry": orchestrator.fallback_harness.industry.value,
    }


@app.post("/orchestrate", response_model=OrchestrationResponse)
def orchestrate_analysis(request: OrchestrationRequest) -> OrchestrationResponse:
    """Run full pipeline: profile dataset, route to industry harness, evaluate quality gates, and compile prompt."""
    if (
        request.profile is None
        and not request.rows
        and not request.sample_rows
        and not request.metadata
    ):
        raise HTTPException(
            status_code=400,
            detail="Provide either 'rows', 'sample_rows', 'profile', or 'metadata' to orchestrate an analysis harness.",
        )
    return orchestrator.orchestrate(request)


@app.post("/analyze", response_model=OrchestrationResponse)
def analyze_dataset(request: OrchestrationRequest) -> OrchestrationResponse:
    """Alias endpoint for /orchestrate."""
    return orchestrate_analysis(request)


@app.get("/contract/{industry}")
def get_agent_report_contract(industry: IndustryType) -> dict[str, Any]:
    """Return the per-industry JSON Schema contract for the downstream agent's final report (A1.2).

    The schema pins the five required report fields (declared_metrics, gates_acknowledged,
    checklist_item_ids, assumptions_made, leakage_columns_avoided). Enriched with the
    industry's default gate catalog when a harness is resolvable; per-dataset payloads
    carry the authoritative gate list in `report_json_schema`.
    """
    contract = build_agent_report_contract(industry)
    try:
        harness = orchestrator._resolve_harness(industry)
        probe_profile = profile_tabular_data(
            dataset_name=f"__contract_probe_{industry.value}", rows=[]
        )
        sub_domain = harness.detect_sub_domain(probe_profile)
        gate_ids = [gate.gate_id for gate in harness.get_quality_gates(sub_domain)]
        contract = build_agent_report_contract(
            industry, gate_ids=gate_ids, sub_domain=sub_domain
        )
    except Exception:  # noqa: BLE001 — contract must never 500 on domain churn.
        pass
    return contract


@app.post("/verify", response_model=VerifyAgentReportResponse)
def verify_agent_report(request: VerifyAgentReportRequest) -> VerifyAgentReportResponse:
    """Re-run the deterministic harness and cross-check the agent's reported claims (A1.3).

    Accepts {industry, dataset_name, sample_rows (optional), agent_report}. Every
    claim comes back verified / rejected / unverifiable with evidence; anything the
    harness cannot recompute deterministically is 'unverifiable', never 'verified'.
    """
    return orchestrator.verify_agent_report(request)
