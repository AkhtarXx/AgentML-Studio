"""FastAPI microservice for the Healthcare, Clinical & Medical Claims Data Analysis Harness."""

from __future__ import annotations

from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from libs.harness_core.models import AgentHarnessPayload, DatasetProfile, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.healthcare_harness.harness import HealthcareHarness
from services.healthcare_harness.playbooks import (
    HEALTHCARE_SUB_DOMAINS,
    VITAL_SIGN_BOUNDS,
    get_all_playbooks,
    get_sub_domain_playbook,
)

app = FastAPI(
    title="Healthcare, Clinical & Medical Claims Industry Data Analysis Harness",
    description=(
        "Microservice providing HIPAA Safe Harbor PHI gates, MIMIC/PhysioNet ICU telemetry & sepsis "
        "playbooks, 30-day readmission survival analytics, and CMS medical claims upcoding/unbundling checks."
    ),
    version="1.0.0",
)

harness = HealthcareHarness()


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

    if "profile" in payload and isinstance(payload["profile"], dict):
        profile = DatasetProfile.model_validate(payload["profile"])
        return profile, sample_rows

    if "columns" in payload and isinstance(payload["columns"], list):
        profile = DatasetProfile.model_validate(payload)
        return profile, sample_rows

    if sample_rows is not None:
        dataset_name = str(payload.get("dataset_name", "healthcare_dataset"))
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None
        profile = profile_tabular_data(dataset_name=dataset_name, rows=sample_rows, metadata=metadata)
        return profile, sample_rows

    raise HTTPException(
        status_code=422,
        detail="Payload must include a DatasetProfile ('profile' or 'columns') or raw 'sample_rows'/'rows'.",
    )


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Liveness and readiness check for the Healthcare Harness microservice."""
    return {
        "status": "healthy",
        "service": "healthcare_harness",
        "industry": IndustryType.HEALTHCARE.value,
        "supported_sub_domains": list(HEALTHCARE_SUB_DOMAINS),
    }


@app.post("/detect-affinity", response_model=AffinityResponse)
def detect_affinity_endpoint(
    payload: dict[str, Any] = Body(...),
) -> AffinityResponse:
    """Compute Healthcare domain affinity score and sub-domain classification for a dataset profile."""
    profile, _ = _extract_profile_and_rows(payload)
    affinity = harness.detect_affinity(profile)
    sub_domain = harness.detect_sub_domain(profile)
    return AffinityResponse(
        industry=IndustryType.HEALTHCARE,
        affinity=affinity,
        affinity_score=affinity,
        confidence=affinity,
        sub_domain=sub_domain,
    )


@app.post("/analyze-profile", response_model=AgentHarnessPayload)
def analyze_profile_endpoint(
    payload: dict[str, Any] = Body(...),
) -> AgentHarnessPayload:
    """Compile the full Healthcare AgentHarnessPayload including field guidance, quality gates, and system prompt."""
    profile, sample_rows = _extract_profile_and_rows(payload)
    return harness.build_harness_payload(profile=profile, sample_rows=sample_rows)


@app.get("/playbooks")
def get_playbooks_endpoint(
    sub_domain: str | None = Query(default=None, description="Optional healthcare sub-domain filter"),
) -> dict[str, Any]:
    """Return deep clinical outcomes, ICU sepsis telemetry, and medical claims domain playbooks."""
    if sub_domain:
        if sub_domain not in HEALTHCARE_SUB_DOMAINS:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown healthcare sub_domain '{sub_domain}'. Valid options: {list(HEALTHCARE_SUB_DOMAINS)}",
            )
        return {
            "industry": IndustryType.HEALTHCARE.value,
            "sub_domain": sub_domain,
            "vital_sign_bounds": VITAL_SIGN_BOUNDS,
            "playbook": get_sub_domain_playbook(sub_domain),
        }

    return {
        "industry": IndustryType.HEALTHCARE.value,
        "sub_domains": list(HEALTHCARE_SUB_DOMAINS),
        "vital_sign_bounds": VITAL_SIGN_BOUNDS,
        "playbooks": get_all_playbooks(),
    }
