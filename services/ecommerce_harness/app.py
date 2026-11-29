"""FastAPI microservice for the E-Commerce, Retail & Customer Lifecycle Data Analysis Harness."""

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
from services.ecommerce_harness.harness import EcommerceHarness
from services.ecommerce_harness.playbooks import (
    ECOMMERCE_ANALYSIS_ANGLES,
    ECOMMERCE_COMPETITION_INSIGHTS,
    ECOMMERCE_PLAYBOOKS,
    ECOMMERCE_QUALITY_GATES,
    SUB_DOMAINS,
)

app = FastAPI(
    title="E-Commerce & Retail Industry Data Analysis Harness Service",
    description=(
        "Specialized AI agent harness microservice for E-Commerce, Retail & Customer Lifecycle "
        "(Customer Retention/CLV/RFM, Merchandising/Basket/Conversion Funnel, Experimentation/A-B Testing)."
    ),
    version="0.1.0",
)

ecommerce_harness = EcommerceHarness()


class EcommerceProfileRequest(BaseModel):
    """Flexible request model accepting either a direct DatasetProfile, wrapped profile, or raw rows."""

    model_config = ConfigDict(extra="allow")

    profile: DatasetProfile | None = None
    dataset_name: str = "unnamed_ecommerce_dataset"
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
    """Return service health and supported e-commerce sub-domains."""
    return {
        "status": "healthy",
        "service": "ecommerce_harness",
        "industry": IndustryType.ECOMMERCE.value,
        "sub_domains": list(SUB_DOMAINS),
    }


@app.post("/detect-affinity")
def detect_affinity(request: EcommerceProfileRequest) -> dict[str, Any]:
    """Compute e-commerce domain affinity score and detected sub-domain for a dataset profile."""
    profile, _ = request.resolve()
    score = ecommerce_harness.detect_affinity(profile)
    sub_domain = ecommerce_harness.detect_sub_domain(profile)
    return {
        "industry": IndustryType.ECOMMERCE.value,
        "dataset_name": profile.dataset_name,
        "affinity": score,
        "affinity_score": score,
        "confidence": score,
        "sub_domain": sub_domain,
    }


@app.post("/analyze-profile", response_model=AgentHarnessPayload)
def analyze_profile(request: EcommerceProfileRequest) -> AgentHarnessPayload:
    """Compile the complete E-Commerce AgentHarnessPayload for a DatasetProfile and optional sample rows."""
    profile, sample_rows = request.resolve()
    return ecommerce_harness.build_harness_payload(profile=profile, sample_rows=sample_rows)


@app.get("/playbooks")
def get_playbooks(
    sub_domain: str | None = Query(default=None, description="Optional e-commerce sub-domain filter"),
) -> dict[str, Any]:
    """Return deep e-commerce domain playbooks, analysis angles, quality gates, and competition insights."""
    if sub_domain is not None:
        if sub_domain not in ECOMMERCE_PLAYBOOKS:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown e-commerce sub_domain '{sub_domain}'. Valid options: {list(SUB_DOMAINS)}",
            )
        selected_playbooks = {sub_domain: ECOMMERCE_PLAYBOOKS[sub_domain]}
    else:
        selected_playbooks = ECOMMERCE_PLAYBOOKS

    return {
        "industry": IndustryType.ECOMMERCE.value,
        "sub_domains": list(SUB_DOMAINS),
        "playbooks": selected_playbooks,
        "analysis_angles": [a.model_dump() for a in ECOMMERCE_ANALYSIS_ANGLES],
        "quality_gates": [g.model_dump() for g in ECOMMERCE_QUALITY_GATES],
        "competition_insights": [c.model_dump() for c in ECOMMERCE_COMPETITION_INSIGHTS],
    }
