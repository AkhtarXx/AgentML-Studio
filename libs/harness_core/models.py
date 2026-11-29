"""Core Pydantic v2 data models for the Multi-Industry AI Agent Data Analysis Harness."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer


class IndustryType(str, Enum):
    """Supported industry domains for data analysis harnesses."""

    BANKING = "banking"
    ACCOUNTING = "accounting"
    TIMESERIES = "timeseries"
    ECOMMERCE = "ecommerce"
    HEALTHCARE = "healthcare"
    SUPPLY_CHAIN = "supply_chain"
    HR = "hr"
    GENERAL = "general"


class CriticalityLevel(str, Enum):
    """Criticality classification for dataset fields in a given domain."""

    MANDATORY = "mandatory"
    RECOMMENDED = "recommended"
    OPTIONAL = "optional"
    IGNORE_OR_DROP = "ignore_or_drop"


class ColumnSchema(BaseModel):
    """Profiled schema and semantic metadata for a single dataset column."""

    model_config = ConfigDict(extra="allow")

    name: str
    dtype: str
    null_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    unique_count: int = Field(default=0, ge=0)
    sample_values: list[Any] = Field(default_factory=list)
    semantic_tags: list[str] = Field(default_factory=list)

    @field_serializer("sample_values")
    def _redact_sample_values(self, values: list[Any]) -> list[Any]:
        # Raw samples stay in memory for the gates; anything serialized (API
        # responses, profile.json, MCP) gets PHI/PII redacted.
        from libs.harness_core.gate_spec import redact_value

        return [redact_value(v, self.name) for v in values]


class DatasetProfile(BaseModel):
    """Structured profile of a tabular dataset used for routing and harness compilation."""

    model_config = ConfigDict(extra="allow")

    dataset_name: str
    row_count: int = Field(default=0, ge=0)
    column_count: int = Field(default=0, ge=0)
    columns: list[ColumnSchema] = Field(default_factory=list)
    detected_industry: IndustryType | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def column_names(self) -> list[str]:
        """Return all column names in order."""
        return [col.name for col in self.columns]

    @property
    def column_names_lower(self) -> list[str]:
        """Return all column names normalized to lowercase."""
        return [col.name.lower() for col in self.columns]

    def get_column(self, name: str) -> ColumnSchema | None:
        """Look up a column by exact or case-insensitive name."""
        for col in self.columns:
            if col.name == name:
                return col
        name_lower = name.lower()
        for col in self.columns:
            if col.name.lower() == name_lower:
                return col
        return None

    def columns_by_tag(self, tag: str) -> list[ColumnSchema]:
        """Return all columns carrying a specific semantic tag."""
        return [col for col in self.columns if tag in col.semantic_tags]


class FieldGuidance(BaseModel):
    """Domain-specific guidance on how an AI agent should treat a column or field pattern."""

    model_config = ConfigDict(extra="allow")

    field_pattern: str
    matched_columns: list[str] = Field(default_factory=list)
    criticality: CriticalityLevel
    reason: str
    handling_instruction: str
    pitfalls: list[str] = Field(default_factory=list)


class AnalysisAngle(BaseModel):
    """A high-value analytical perspective or hypothesis to execute on the dataset."""

    model_config = ConfigDict(extra="allow")

    angle_id: str
    title: str
    business_question: str
    methodology: str
    statistical_or_domain_checks: list[str] = Field(default_factory=list)
    key_metrics: list[str] = Field(default_factory=list)
    priority: int = Field(default=1, ge=1)


class QualityGate(BaseModel):
    """A domain or statistical validation check that must be enforced before/during analysis.

    Round 7 (P2.2/P2.3/P2.4, lane 13 F1/F13): ``validation_logic`` stays the
    prose form (prompts need it), and three ADDITIVE fields make gates
    machine-comparable and exportable to ODCS / OpenLineage without parsing
    English:

    * ``check`` — optional typed form of the validation,
      ``{"metric": str, "arguments": dict, "operator": str, "threshold": float | list, "unit": str}``
      where ``operator`` is one of the ODCS v3.x comparison operators
      (``mustBe``, ``mustBeGreaterThan``, ``mustBeLessThan``, ``mustBeBetween``, ...).
      Exporters prefer it and fall back to prose-only entries when absent.
    * ``last_validated`` — ISO-8601 date of the last validation against real
      data (semantic-layer drift control, lane 13 F13).
    * ``owner`` — accountable owner of the gate (~50% of buyers cite ambiguous
      ownership, lane 6 F10 / plan P2.4).
    """

    model_config = ConfigDict(extra="allow")

    gate_id: str
    name: str
    severity: Literal["blocker", "warning", "info"]
    check_description: str
    validation_logic: str
    remediation: str
    # Round 7 typed-check + governance fields (additive; defaults keep every
    # existing constructor and serialized payload byte-compatible).
    check: dict[str, Any] | None = None
    last_validated: str = ""
    owner: str | None = None


class GateCheckResult(BaseModel):
    """Execution result of evaluating a QualityGate against a DatasetProfile and sample rows."""

    model_config = ConfigDict(extra="allow")

    gate_id: str
    passed: bool
    severity: str
    details: str
    affected_columns: list[str] = Field(default_factory=list)
    # Optional structured evidence backing the gate outcome (counts, ratios, offenders).
    evidence: dict[str, Any] | None = None


class CompetitionInsight(BaseModel):
    """Distilled best practice from data science competitions or industry benchmarks."""

    model_config = ConfigDict(extra="allow")

    source_competition_or_benchmark: str
    winning_technique: str
    when_to_apply: str
    anti_pattern_to_avoid: str


class DomainFinding(BaseModel):
    """Quantitative domain diagnostic computed directly on dataset rows."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    title: str
    severity: Literal["critical", "warning", "insight", "info"]
    metric_name: str
    metric_value: Any
    interpretation: str
    recommended_action: str
    affected_columns: list[str] = Field(default_factory=list)


class AgentChecklistItem(BaseModel):
    """Machine-verifiable compliance item the downstream agent must satisfy (or claim).

    Anthropic-harness pattern: agents reliably flip JSON ``satisfied: false`` flags
    after self-verification but tamper with prose; the checklist is therefore carried
    as data, mirrored into the system prompt, and cross-checkable via the
    orchestrator's ``POST /verify`` endpoint.
    """

    model_config = ConfigDict(extra="allow")

    item_id: str
    directive: str
    satisfied: bool
    severity: str
    # Set for items derived from a failed QualityGate; None for finding/workflow items.
    gate_id: str | None = None
    # Structured backing evidence (gate details, metric values, corresponding gates).
    evidence: dict[str, Any] | None = None


class AgentHarnessPayload(BaseModel):
    """Complete compiled domain harness directive ready for AI agent consumption."""

    model_config = ConfigDict(extra="allow")

    industry: IndustryType
    sub_domain: str
    dataset_profile: DatasetProfile
    what_is_critical: list[FieldGuidance] = Field(default_factory=list)
    what_to_ignore: list[FieldGuidance] = Field(default_factory=list)
    analysis_angles: list[AnalysisAngle] = Field(default_factory=list)
    quality_gates: list[QualityGate] = Field(default_factory=list)
    gate_results: list[GateCheckResult] = Field(default_factory=list)
    competition_insights: list[CompetitionInsight] = Field(default_factory=list)
    real_data_findings: list[DomainFinding] = Field(default_factory=list)
    step_by_step_workflow: list[str] = Field(default_factory=list)
    # Round 3 (A1): machine-verifiable agent compliance checklist, auto-derived in
    # BaseIndustryHarness.build_harness_payload (one item per failed gate, one per
    # critical finding, plus the fixed always-required workflow items per domain).
    agent_checklist: list[AgentChecklistItem] = Field(default_factory=list)
    system_prompt_directive: str
