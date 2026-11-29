"""FastAPI microservice for the Accounting, Forensic Audit & Corporate Finance Data Analysis Harness."""

from __future__ import annotations

from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from libs.harness_core.models import AgentHarnessPayload, DatasetProfile, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.accounting_harness.harness import AccountingHarness
from services.accounting_harness.playbooks import (
    ACCOUNTING_SUB_DOMAINS,
    BENFORD_FIRST_DIGIT_PROBS,
    get_all_playbooks,
    get_sub_domain_playbook,
)

app = FastAPI(
    title="Accounting & Corporate Finance Industry Data Analysis Harness",
    description=(
        "Microservice providing General Ledger forensic audit, AR/AP reconciliation, "
        "Trial Balance tie-out, Benford's Law digital analysis, and SOX 404 quality gates for AI data agents."
    ),
    version="1.0.0",
)

harness = AccountingHarness()


class AffinityResponse(BaseModel):
    """Response model for /detect-affinity."""

    model_config = ConfigDict(extra="allow")

    industry: IndustryType
    affinity: float
    affinity_score: float
    confidence: float
    sub_domain: str


def _extract_profile_and_rows(
    payload: dict[str, Any] | DatasetProfile,
) -> tuple[DatasetProfile, list[dict[str, Any]] | None]:
    """Flexibly extract a DatasetProfile and optional sample_rows from diverse request payloads."""
    if isinstance(payload, DatasetProfile):
        return payload, None

    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Invalid payload format; expected JSON object.")

    sample_rows: list[dict[str, Any]] | None = payload.get("sample_rows")
    if sample_rows is None and isinstance(payload.get("rows"), list):
        sample_rows = payload.get("rows")

    # Round 7 (P1.5): request metadata (trial_balance, provenance keys) must
    # survive every payload shape so the TB-reconciliation and extract-
    # provenance findings can consume it — mirror the orchestrator's merge.
    request_metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None

    def _merge_metadata(profile: DatasetProfile) -> DatasetProfile:
        if not request_metadata:
            return profile
        merged = dict(profile.metadata or {})
        for key, value in request_metadata.items():
            merged.setdefault(key, value)
        return profile.model_copy(update={"metadata": merged})

    if "profile" in payload and isinstance(payload["profile"], dict):
        profile = DatasetProfile.model_validate(payload["profile"])
        return _merge_metadata(profile), sample_rows

    if "columns" in payload and isinstance(payload["columns"], list):
        profile = DatasetProfile.model_validate(payload)
        return _merge_metadata(profile), sample_rows

    if sample_rows is not None:
        dataset_name = str(payload.get("dataset_name", "accounting_dataset"))
        profile = profile_tabular_data(
            dataset_name=dataset_name, rows=sample_rows, metadata=request_metadata
        )
        return profile, sample_rows

    raise HTTPException(
        status_code=422,
        detail="Payload must include a DatasetProfile ('profile' or 'columns') or raw 'sample_rows'/'rows'.",
    )


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Liveness and readiness check for the Accounting Harness microservice."""
    return {
        "status": "healthy",
        "service": "accounting_harness",
        "industry": IndustryType.ACCOUNTING.value,
        "supported_sub_domains": list(ACCOUNTING_SUB_DOMAINS),
    }


@app.post("/detect-affinity", response_model=AffinityResponse)
def detect_affinity_endpoint(
    payload: dict[str, Any] = Body(...),
) -> AffinityResponse:
    """Compute Accounting & Finance domain affinity score and sub-domain classification for a dataset profile."""
    profile, _ = _extract_profile_and_rows(payload)
    affinity = harness.detect_affinity(profile)
    sub_domain = harness.detect_sub_domain(profile)
    return AffinityResponse(
        industry=IndustryType.ACCOUNTING,
        affinity=affinity,
        affinity_score=affinity,
        confidence=affinity,
        sub_domain=sub_domain,
    )


@app.post("/analyze-profile", response_model=AgentHarnessPayload)
def analyze_profile_endpoint(
    payload: dict[str, Any] = Body(...),
) -> AgentHarnessPayload:
    """Compile the full Accounting AgentHarnessPayload including field guidance, quality gates, and system prompt."""
    profile, sample_rows = _extract_profile_and_rows(payload)
    return harness.build_harness_payload(profile=profile, sample_rows=sample_rows)


@app.get("/playbooks")
def get_playbooks_endpoint(
    sub_domain: str | None = Query(default=None, description="Optional accounting sub-domain filter"),
) -> dict[str, Any]:
    """Return deep accounting, forensic audit, and corporate finance domain playbooks."""
    if sub_domain:
        if sub_domain not in ACCOUNTING_SUB_DOMAINS:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown accounting sub_domain '{sub_domain}'. Valid options: {list(ACCOUNTING_SUB_DOMAINS)}",
            )
        return {
            "industry": IndustryType.ACCOUNTING.value,
            "sub_domain": sub_domain,
            "benford_first_digit_expected": BENFORD_FIRST_DIGIT_PROBS,
            "playbook": get_sub_domain_playbook(sub_domain),
        }

    return {
        "industry": IndustryType.ACCOUNTING.value,
        "sub_domains": list(ACCOUNTING_SUB_DOMAINS),
        "benford_first_digit_expected": BENFORD_FIRST_DIGIT_PROBS,
        "playbooks": get_all_playbooks(),
    }
