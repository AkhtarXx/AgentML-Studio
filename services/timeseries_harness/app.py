"""FastAPI microservice application for the Time-Series & Forecasting Data Analysis Harness."""

from __future__ import annotations

from typing import Any

from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.models import AgentHarnessPayload, DatasetProfile, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.timeseries_harness.harness import TimeSeriesHarness
from services.timeseries_harness.playbooks import (
    ANALYSIS_ANGLES_LIBRARY,
    COMPETITION_INSIGHTS_LIBRARY,
    QUALITY_GATES_LIBRARY,
    SUB_DOMAINS,
)

app = FastAPI(
    title="Time-Series & Forecasting Data Analysis Harness Service",
    description=(
        "Microservice providing competition-grade time-series analysis angles, "
        "horizon-safe feature guidance, temporal quality gates, and AI agent directives."
    ),
    version="1.0.0",
)

harness = TimeSeriesHarness()


class AffinityResponse(BaseModel):
    """Response model for `/detect-affinity`."""

    model_config = ConfigDict(extra="allow")

    industry: IndustryType = IndustryType.TIMESERIES
    affinity: float = Field(..., ge=0.0, le=1.0)
    affinity_score: float = Field(..., ge=0.0, le=1.0)
    sub_domain: str


def _extract_profile_and_rows(
    payload: dict[str, Any] | DatasetProfile,
) -> tuple[DatasetProfile, list[dict[str, Any]] | None]:
    """Flexibly parse either a direct DatasetProfile, a wrapped profile dict, or raw rows."""
    if isinstance(payload, DatasetProfile):
        return payload, None

    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Invalid request payload format.")

    sample_rows: list[dict[str, Any]] | None = payload.get("sample_rows") or payload.get("rows")

    if "profile" in payload and isinstance(payload["profile"], dict):
        return DatasetProfile.model_validate(payload["profile"]), sample_rows
    if "dataset_profile" in payload and isinstance(payload["dataset_profile"], dict):
        return DatasetProfile.model_validate(payload["dataset_profile"]), sample_rows

    if "columns" in payload and "dataset_name" in payload:
        return DatasetProfile.model_validate(payload), sample_rows

    if "rows" in payload and isinstance(payload["rows"], list):
        dataset_name = str(payload.get("dataset_name", "timeseries_dataset"))
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None
        profile = profile_tabular_data(dataset_name=dataset_name, rows=payload["rows"], metadata=metadata)
        return profile, payload["rows"]

    raise HTTPException(
        status_code=422,
        detail="Payload must contain a valid DatasetProfile (`dataset_name`, `columns`), a wrapped `profile`, or `rows`.",
    )


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint for the Time-Series harness service."""
    return {
        "status": "healthy",
        "service": "timeseries_harness",
        "industry": IndustryType.TIMESERIES.value,
        "supported_sub_domains": list(SUB_DOMAINS.keys()),
    }


@app.post("/detect-affinity", response_model=AffinityResponse)
def detect_affinity_endpoint(
    payload: dict[str, Any] = Body(...),
) -> AffinityResponse:
    """Compute time-series domain affinity score and sub-domain classification for a DatasetProfile."""
    profile, _ = _extract_profile_and_rows(payload)
    score = harness.detect_affinity(profile)
    sub_domain = harness.detect_sub_domain(profile)
    return AffinityResponse(
        industry=IndustryType.TIMESERIES,
        affinity=score,
        affinity_score=score,
        sub_domain=sub_domain,
    )


@app.post("/analyze-profile", response_model=AgentHarnessPayload)
def analyze_profile_endpoint(
    payload: dict[str, Any] = Body(...),
) -> AgentHarnessPayload:
    """Compile the full Time-Series AgentHarnessPayload for a DatasetProfile and optional sample_rows."""
    profile, sample_rows = _extract_profile_and_rows(payload)
    return harness.build_harness_payload(profile=profile, sample_rows=sample_rows)


@app.get("/playbooks")
def get_playbooks_endpoint() -> dict[str, Any]:
    """Return all Time-Series sub-domain playbooks, analysis angles, quality gates, and competition insights."""
    return {
        "industry": IndustryType.TIMESERIES.value,
        "sub_domains": {
            k: {
                "name": v["name"],
                "description": v["description"],
                "keywords": sorted(list(v["keywords"])),
                "workflow": v["workflow"],
            }
            for k, v in SUB_DOMAINS.items()
        },
        "analysis_angles": [a.model_dump() for a in ANALYSIS_ANGLES_LIBRARY],
        "quality_gates": [g.model_dump() for g in QUALITY_GATES_LIBRARY],
        "competition_insights": [c.model_dump() for c in COMPETITION_INSIGHTS_LIBRARY],
    }
