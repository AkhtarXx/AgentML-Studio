"""FastAPI application for the Domain Router & Classifier Microservice."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from libs.harness_core.models import DatasetProfile
from libs.harness_core.profiler import profile_tabular_data
from services.router_service.classifier import DomainRouterClassifier, RoutingDecision

app = FastAPI(
    title="AI Agent Harness Router Service",
    description="Profiles tabular datasets and routes them to specialized industry analysis harnesses.",
    version="0.1.0",
)

router_classifier = DomainRouterClassifier()


class RawDatasetRequest(BaseModel):
    """Request payload for profiling or routing raw tabular rows."""

    dataset_name: str = "unnamed_dataset"
    rows: list[dict[str, Any]] = Field(default_factory=list)
    profile: DatasetProfile | None = None
    # Accepts explicit JSON null from API clients (treated as "no metadata").
    metadata: dict[str, Any] | None = None


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health and registered industry domains."""
    return {
        "status": "healthy",
        "service": "router_service",
        "registered_industries": [ind.value for ind in router_classifier.registered_industries],
    }


@app.get("/industries")
def list_industries() -> dict[str, Any]:
    """List supported industry domains and routing thresholds."""
    return {
        "industries": [ind.value for ind in router_classifier.registered_industries],
        "min_confidence": router_classifier.min_confidence,
        "multi_perspective_threshold": router_classifier.multi_perspective_threshold,
    }


@app.post("/profile", response_model=DatasetProfile)
def profile_dataset(request: RawDatasetRequest) -> DatasetProfile:
    """Profile raw tabular rows into a structured DatasetProfile."""
    if request.profile is not None:
        return request.profile
    return profile_tabular_data(
        dataset_name=request.dataset_name,
        rows=request.rows,
        metadata=request.metadata,
    )


@app.post("/route", response_model=RoutingDecision)
def route_dataset(request: RawDatasetRequest) -> RoutingDecision:
    """Profile (if needed) and route a dataset to the optimal industry harness."""
    if request.profile is not None:
        profile = request.profile
    elif request.rows or request.metadata:
        profile = profile_tabular_data(
            dataset_name=request.dataset_name,
            rows=request.rows,
            metadata=request.metadata,
        )
    else:
        raise HTTPException(
            status_code=400,
            detail="Either 'profile' or non-empty 'rows'/'metadata' must be provided.",
        )
    return router_classifier.route(profile)
