"""FastAPI microservice for the HR, Workforce & People Analytics Data Analysis Harness."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.models import (
    AgentHarnessPayload,
    ColumnSchema,
    DatasetProfile,
    IndustryType,
)
from libs.harness_core.profiler import profile_tabular_data
from services.hr_harness.harness import HRHarness
from services.hr_harness.playbooks import (
    HR_ANALYSIS_ANGLES,
    HR_COMPETITION_INSIGHTS,
    HR_PLAYBOOKS,
    HR_QUALITY_GATES,
    SUB_DOMAINS,
)

app = FastAPI(
    title="HR & People Analytics Data Analysis Harness Service",
    description=(
        "Specialized AI agent harness microservice for HR, Workforce & People Analytics "
        "(Attrition, Retention & Cox Survival, Compensation & Pay Equity, Talent Acquisition & Productivity)."
    ),
    version="0.1.0",
)

hr_harness = HRHarness()


class HRProfileRequest(BaseModel):
    """Flexible request model accepting either a direct DatasetProfile, wrapped profile, or raw rows."""

    model_config = ConfigDict(extra="allow")

    profile: DatasetProfile | None = None
    dataset_name: str = "unnamed_hr_dataset"
    row_count: int = Field(default=0, ge=0)
    column_count: int = Field(default=0, ge=0)
    columns: list[ColumnSchema] = Field(default_factory=list)
    detected_industry: IndustryType | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    sample_rows: list[dict[str, Any]] | None = None

    def resolve(self) -> tuple[DatasetProfile, list[dict[str, Any]] | None]:
        """Resolve a DatasetProfile and optional sample_rows from any supported payload shape."""
        effective_rows = self.sample_rows if self.sample_rows is not None else (self.rows or None)

        if self.profile is not None:
            return self.profile, effective_rows

        if self.columns:
            return (
                DatasetProfile(
                    dataset_name=self.dataset_name,
                    row_count=self.row_count or (len(effective_rows) if effective_rows else 0),
                    column_count=self.column_count or len(self.columns),
                    columns=self.columns,
                    detected_industry=self.detected_industry,
                    confidence=self.confidence,
                    metadata=self.metadata,
                ),
                effective_rows,
            )

        if effective_rows:
            profiled = profile_tabular_data(
                dataset_name=self.dataset_name,
                rows=effective_rows,
                metadata=self.metadata,
            )
            return profiled, effective_rows

        raise HTTPException(
            status_code=400,
            detail="Provide either a 'profile', 'columns' schema, or non-empty 'rows'/'sample_rows'.",
        )


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health and supported HR sub-domains."""
    return {
        "status": "healthy",
        "service": "hr_harness",
        "industry": hr_harness.industry.value,
        "sub_domains": list(SUB_DOMAINS),
    }


@app.post("/detect-affinity")
def detect_affinity(request: HRProfileRequest) -> dict[str, Any]:
    """Compute HR domain affinity score and detected sub-domain for a dataset profile."""
    profile, _ = request.resolve()
    score = hr_harness.detect_affinity(profile)
    sub_domain = hr_harness.detect_sub_domain(profile)
    return {
        "industry": hr_harness.industry.value,
        "dataset_name": profile.dataset_name,
        "affinity": score,
        "affinity_score": score,
        "confidence": score,
        "sub_domain": sub_domain,
    }


@app.post("/analyze-profile", response_model=AgentHarnessPayload)
def analyze_profile(request: HRProfileRequest) -> AgentHarnessPayload:
    """Compile the complete HR AgentHarnessPayload for a DatasetProfile and optional sample rows."""
    profile, sample_rows = request.resolve()
    return hr_harness.build_harness_payload(profile=profile, sample_rows=sample_rows)


@app.get("/playbooks")
def get_playbooks(
    sub_domain: str | None = Query(default=None, description="Optional HR sub-domain filter"),
) -> dict[str, Any]:
    """Return deep HR domain playbooks, analysis angles, quality gates, and competition insights."""
    if sub_domain is not None:
        if sub_domain not in HR_PLAYBOOKS:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown HR sub_domain '{sub_domain}'. Valid options: {list(SUB_DOMAINS)}",
            )
        selected_playbooks = {sub_domain: HR_PLAYBOOKS[sub_domain]}
    else:
        selected_playbooks = HR_PLAYBOOKS

    return {
        "industry": hr_harness.industry.value,
        "sub_domains": list(SUB_DOMAINS),
        "playbooks": selected_playbooks,
        "analysis_angles": [a.model_dump() for a in HR_ANALYSIS_ANGLES],
        "quality_gates": [g.model_dump() for g in HR_QUALITY_GATES],
        "competition_insights": [c.model_dump() for c in HR_COMPETITION_INSIGHTS],
    }
