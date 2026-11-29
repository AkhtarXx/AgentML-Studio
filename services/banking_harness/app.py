"""FastAPI microservice for the Banking Industry Data Analysis Harness."""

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
from services.banking_harness.harness import BankingHarness
from services.banking_harness.playbooks import (
    BANKING_ANALYSIS_ANGLES,
    BANKING_COMPETITION_INSIGHTS,
    BANKING_PLAYBOOKS,
    BANKING_QUALITY_GATES,
    SUB_DOMAINS,
)

app = FastAPI(
    title="Banking Industry Data Analysis Harness Service",
    description=(
        "Specialized AI agent harness microservice for Banking & Financial Services "
        "(Credit Risk & Default, Transaction Fraud & AML, Loan Portfolio & Deposits)."
    ),
    version="0.1.0",
)

banking_harness = BankingHarness()


class BankingProfileRequest(BaseModel):
    """Flexible request model accepting either a direct DatasetProfile, wrapped profile, or raw rows."""

    model_config = ConfigDict(extra="allow")

    profile: DatasetProfile | None = None
    dataset_name: str = "unnamed_banking_dataset"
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
    """Return service health and supported banking sub-domains."""
    return {
        "status": "healthy",
        "service": "banking_harness",
        "industry": IndustryType.BANKING.value,
        "sub_domains": list(SUB_DOMAINS),
    }


@app.post("/detect-affinity")
def detect_affinity(request: BankingProfileRequest) -> dict[str, Any]:
    """Compute banking domain affinity score and detected sub-domain for a dataset profile."""
    profile, _ = request.resolve()
    score = banking_harness.detect_affinity(profile)
    sub_domain = banking_harness.detect_sub_domain(profile)
    return {
        "industry": IndustryType.BANKING.value,
        "dataset_name": profile.dataset_name,
        "affinity": score,
        "affinity_score": score,
        "confidence": score,
        "sub_domain": sub_domain,
    }


@app.post("/analyze-profile", response_model=AgentHarnessPayload)
def analyze_profile(request: BankingProfileRequest) -> AgentHarnessPayload:
    """Compile the complete Banking AgentHarnessPayload for a DatasetProfile and optional sample rows."""
    profile, sample_rows = request.resolve()
    return banking_harness.build_harness_payload(profile=profile, sample_rows=sample_rows)


@app.get("/playbooks")
def get_playbooks(
    sub_domain: str | None = Query(default=None, description="Optional banking sub-domain filter"),
) -> dict[str, Any]:
    """Return deep banking domain playbooks, analysis angles, quality gates, and competition insights."""
    if sub_domain is not None:
        if sub_domain not in BANKING_PLAYBOOKS:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown banking sub_domain '{sub_domain}'. Valid options: {list(SUB_DOMAINS)}",
            )
        selected_playbooks = {sub_domain: BANKING_PLAYBOOKS[sub_domain]}
    else:
        selected_playbooks = BANKING_PLAYBOOKS

    return {
        "industry": IndustryType.BANKING.value,
        "sub_domains": list(SUB_DOMAINS),
        "playbooks": selected_playbooks,
        "analysis_angles": [a.model_dump() for a in BANKING_ANALYSIS_ANGLES],
        "quality_gates": [g.model_dump() for g in BANKING_QUALITY_GATES],
        "competition_insights": [c.model_dump() for c in BANKING_COMPETITION_INSIGHTS],
    }
