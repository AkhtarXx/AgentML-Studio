"""Shared core library for the Multi-Industry AI Agent Data Analysis Harness."""

from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.models import (
    AgentHarnessPayload,
    AnalysisAngle,
    ColumnSchema,
    CompetitionInsight,
    CriticalityLevel,
    DatasetProfile,
    DomainFinding,
    FieldGuidance,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from libs.harness_core.profiler import (
    canonical_token,
    coerce_numeric_values,
    dotted_numeric_aliases,
    parse_dirty_numeric,
    profile_tabular_data,
)
from libs.harness_core.sota_stats import compute_sota_statistical_findings

__all__ = [
    "AgentHarnessPayload",
    "AnalysisAngle",
    "BaseIndustryHarness",
    "ColumnSchema",
    "CompetitionInsight",
    "CriticalityLevel",
    "DatasetProfile",
    "DomainFinding",
    "FieldGuidance",
    "GateCheckResult",
    "IndustryType",
    "QualityGate",
    "canonical_token",
    "coerce_numeric_values",
    "compute_sota_statistical_findings",
    "dotted_numeric_aliases",
    "parse_dirty_numeric",
    "profile_tabular_data",
]
