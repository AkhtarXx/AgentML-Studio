"""Abstract base class and prompt compiler for industry data analysis harnesses."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

from libs.harness_core.models import (
    AgentChecklistItem,
    AgentHarnessPayload,
    AnalysisAngle,
    CompetitionInsight,
    DatasetProfile,
    DomainFinding,
    FieldGuidance,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from libs.harness_core.sota_stats import compute_sota_statistical_findings

# --------------------------------------------------------------------------------------
# Round 3 (A1): workflow-step -> quality-gate topic map for the always-required
# checklist items. (topic, step_regex, gate_regex) — matched against lowercased text.
# An always-required item is pre-satisfied ONLY when at least one gate corresponds
# to the step's topic AND every corresponding gate passed in the live evaluation;
# otherwise the agent must satisfy/claim it themselves (conservative by design).
# --------------------------------------------------------------------------------------
_WORKFLOW_GATE_TOPICS: tuple[tuple[str, str, str], ...] = (
    (
        "split_discipline",
        r"split|group\s?kfold|kfold|cross-?valid|holdout|walk-?forward|embargo|purge|\boot\b|leak-?free",
        r"split|group\s?kfold|kfold|cross-?valid|holdout|walk-?forward|embargo|purge|\boot\b|leakage|leak-?free|entity|chronolog",
    ),
    (
        "row_and_variance_hygiene",
        r"row count|zero-?variance|\bvariance\b|duplicat|primary key|empty",
        r"variance|constant|empty|duplicat|\brow\b",
    ),
    (
        "missingness_audit",
        r"missing|null|imputat|completeness",
        r"missing|null|imputat|completen",
    ),
    (
        "impossible_value_bounds",
        r"impossible|plausib|out-?of-?range|\bbounds\b|valid range|negative",
        r"impossible|plausib|out-?of-?range|\bbounds\b|negative|range",
    ),
    (
        "imbalance_metric_alignment",
        r"imbalance|class balance|event rate|pr-?auc|metric alignment",
        r"imbalance|balance|pr-?auc|event rate|metric",
    ),
    (
        "leakage_quarantine",
        r"leakage|leak-?free|quarantin",
        r"leakage|leak-?free|quarantin|post-?event|post-?default",
    ),
)


class BaseIndustryHarness(ABC):
    """Abstract base class defining the contract for an industry-specific AI analysis harness.

    Compliance-gate input policy — FAIL LOUD, NEVER SKIP SILENT (Round 5, P0-3)
    --------------------------------------------------------------------------

    A domain gate whose input column EXISTS but whose values are majority-
    unparseable must FAIL loudly ("input column unparseable — cannot certify
    compliance") rather than silently skipping the check. Real-data motivation:
    in the UCI CKD dataset, ``?`` strings coerced ``age`` to strings and the
    age>89 HIPAA Safe-Harbor screen silently skipped despite a 90-year-old
    patient — an unverified compliance claim reported as a pass.

    Implementation contract for every ``evaluate_quality_gates`` override:

    1. coerce gate inputs with ``coerce_numeric_values`` (libs.harness_core);
    2. if the input column exists but ``unparsable_count`` exceeds half of its
       present (non-null) values, emit a FAILED GateCheckResult with details
       starting "input column unparseable — cannot certify compliance";
    3. a column that is entirely missing/absent may still skip its gate (that
       is a different, honestly-reportable condition) — but dirty values on an
       existing column may never disable a compliance gate quietly.
    """

    industry: IndustryType

    @abstractmethod
    def detect_affinity(self, profile: DatasetProfile) -> float:
        """Compute an affinity score in [0.0, 1.0] indicating how well the dataset matches this industry."""

    @abstractmethod
    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        """Identify the specific sub-domain within the industry for the profiled dataset."""

    @abstractmethod
    def get_field_guidance(
        self, profile: DatasetProfile
    ) -> tuple[list[FieldGuidance], list[FieldGuidance]]:
        """Return (what_is_critical, what_to_ignore) field guidance lists matched against the profile."""

    @abstractmethod
    def get_analysis_angles(
        self, profile: DatasetProfile, sub_domain: str
    ) -> list[AnalysisAngle]:
        """Return prioritized analytical perspectives tailored to the dataset profile and sub-domain."""

    @abstractmethod
    def get_quality_gates(self, sub_domain: str) -> list[QualityGate]:
        """Return mandatory domain and data quality gates for the sub-domain."""

    @abstractmethod
    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        """Evaluate quality gates against the dataset profile and optional sample rows.

        Gate inputs must be defensively coerced (``coerce_numeric_values``) and a
        majority-unparseable input column must FAIL the gate loudly — see the
        fail-loud policy in this class's docstring (Round 5, P0-3).
        """

    @abstractmethod
    def get_competition_insights(self, sub_domain: str) -> list[CompetitionInsight]:
        """Return benchmark and competition-proven techniques and anti-patterns."""

    @abstractmethod
    def get_step_by_step_workflow(self, sub_domain: str) -> list[str]:
        """Return an ordered step-by-step execution workflow for the AI data analysis agent."""

    def compute_real_data_findings(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[DomainFinding]:
        """Compute quantitative domain findings directly on sample_rows. Override in subclasses."""
        return []

    def _build_agent_checklist(
        self,
        quality_gates: list[QualityGate],
        gate_results: list[GateCheckResult],
        real_data_findings: list[DomainFinding],
        workflow: list[str],
    ) -> list[AgentChecklistItem]:
        """Derive the machine-verifiable agent compliance checklist (A1).

        Three sources, in priority order:
          1. one ``satisfied=False`` item per FAILED gate (agent must remediate),
          2. one ``satisfied=False`` item per blocker-quality (critical) finding,
          3. a fixed set of always-required items derived from this domain's
             step-by-step workflow — pre-satisfied only when the corresponding
             gate(s) passed (see ``_WORKFLOW_GATE_TOPICS``).

        Deterministic and idempotent: identical inputs produce identical items, so
        ``build_harness_payload`` and ``_compile_system_prompt`` render the same list.
        """
        items: list[AgentChecklistItem] = []
        gate_catalog = {gate.gate_id: gate for gate in quality_gates}

        # 1) Failed gates -> unsatisfied remediation items.
        seen_gate_ids: set[str] = set()
        for result in gate_results:
            if result.passed or result.gate_id in seen_gate_ids:
                continue
            seen_gate_ids.add(result.gate_id)
            gate_meta = gate_catalog.get(result.gate_id)
            if gate_meta is not None:
                directive = (
                    f"Remediate failed quality gate {result.gate_id} ({gate_meta.name}) "
                    f"and re-run it before reporting results: {gate_meta.remediation}"
                )
            else:
                directive = (
                    f"Remediate failed quality gate {result.gate_id} before reporting results: "
                    f"{result.details}"
                )
            evidence: dict[str, Any] = {
                "details": result.details,
                "affected_columns": list(result.affected_columns),
            }
            if result.evidence:
                evidence.update(result.evidence)
            items.append(
                AgentChecklistItem(
                    item_id=f"chk_gate_{result.gate_id}",
                    directive=directive,
                    satisfied=False,
                    severity=result.severity or "blocker",
                    gate_id=result.gate_id,
                    evidence=evidence,
                )
            )

        # 2) Blocker-quality (critical) findings -> unsatisfied resolution items.
        seen_finding_ids: set[str] = set()
        for finding in real_data_findings:
            if finding.severity != "critical" or finding.finding_id in seen_finding_ids:
                continue
            seen_finding_ids.add(finding.finding_id)
            items.append(
                AgentChecklistItem(
                    item_id=f"chk_finding_{finding.finding_id}",
                    directive=(
                        f"Resolve critical finding '{finding.title}' ({finding.finding_id}): "
                        f"{finding.recommended_action}"
                    ),
                    satisfied=False,
                    severity="critical",
                    gate_id=None,
                    evidence={
                        "metric_name": finding.metric_name,
                        "metric_value": finding.metric_value,
                        "affected_columns": list(finding.affected_columns),
                    },
                )
            )

        # 3) Fixed always-required items per domain, derived from the workflow.
        passed_by_gate = {result.gate_id: result.passed for result in gate_results}
        for step_index, step in enumerate(workflow, start=1):
            step_lower = step.lower()
            corresponding_gate_ids: list[str] = []
            for _topic, step_pattern, gate_pattern in _WORKFLOW_GATE_TOPICS:
                if not re.search(step_pattern, step_lower):
                    continue
                gate_text_re = re.compile(gate_pattern)
                for gate in quality_gates:
                    if gate.gate_id in corresponding_gate_ids:
                        continue
                    gate_text = " ".join(
                        [gate.gate_id, gate.name, gate.check_description]
                    ).lower()
                    if gate_text_re.search(gate_text):
                        corresponding_gate_ids.append(gate.gate_id)
            satisfied = bool(corresponding_gate_ids) and all(
                passed_by_gate.get(gate_id, False)
                for gate_id in corresponding_gate_ids
            )
            items.append(
                AgentChecklistItem(
                    item_id=f"chk_wf_{step_index:02d}_{self.industry.value}",
                    directive=(
                        f"Always required ({self.industry.value} workflow step {step_index}): {step}"
                    ),
                    satisfied=satisfied,
                    severity="required",
                    gate_id=None,
                    evidence={
                        "workflow_step": step,
                        "corresponding_gate_ids": corresponding_gate_ids,
                    },
                )
            )
        return items

    def build_harness_payload(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> AgentHarnessPayload:
        """Compile the full AgentHarnessPayload including a structured Markdown system prompt directive."""
        affinity = max(0.0, min(1.0, float(self.detect_affinity(profile))))
        sub_domain = self.detect_sub_domain(profile)

        updated_profile = profile.model_copy(
            update={
                "detected_industry": self.industry,
                "confidence": max(profile.confidence, affinity),
            }
        )

        what_is_critical, what_to_ignore = self.get_field_guidance(updated_profile)
        # NO-FABRICATION INVARIANT (Round 5, P0-2): a guidance entry may only
        # list columns that actually exist in the dataset. Any "matched"
        # column that is not a real column is dropped here — defense in depth
        # so a domain-harness fallback can never fabricate pattern matches.
        _known_cols = {c.name for c in updated_profile.columns}
        _known_lower = {c.name.lower() for c in updated_profile.columns}
        for _guidance in (*what_is_critical, *what_to_ignore):
            _honest = [
                c for c in _guidance.matched_columns
                if c in _known_cols or c.lower() in _known_lower
            ]
            _guidance.matched_columns = _honest
        analysis_angles = sorted(
            self.get_analysis_angles(updated_profile, sub_domain),
            key=lambda a: a.priority,
        )
        quality_gates = self.get_quality_gates(sub_domain)
        gate_results = self.evaluate_quality_gates(updated_profile, sample_rows=sample_rows)
        competition_insights = self.get_competition_insights(sub_domain)
        domain_findings = self.compute_real_data_findings(updated_profile, sample_rows=sample_rows)
        sota_findings = compute_sota_statistical_findings(updated_profile, sample_rows=sample_rows)
        seen_finding_ids = {f.finding_id for f in domain_findings}
        real_data_findings = list(domain_findings) + [
            f for f in sota_findings if f.finding_id not in seen_finding_ids
        ]
        workflow = self.get_step_by_step_workflow(sub_domain)

        agent_checklist = self._build_agent_checklist(
            quality_gates=quality_gates,
            gate_results=gate_results,
            real_data_findings=real_data_findings,
            workflow=workflow,
        )

        system_prompt_directive = self._compile_system_prompt(
            profile=updated_profile,
            sub_domain=sub_domain,
            what_is_critical=what_is_critical,
            what_to_ignore=what_to_ignore,
            analysis_angles=analysis_angles,
            quality_gates=quality_gates,
            gate_results=gate_results,
            competition_insights=competition_insights,
            real_data_findings=real_data_findings,
            workflow=workflow,
        )

        return AgentHarnessPayload(
            industry=self.industry,
            sub_domain=sub_domain,
            dataset_profile=updated_profile,
            what_is_critical=what_is_critical,
            what_to_ignore=what_to_ignore,
            analysis_angles=analysis_angles,
            quality_gates=quality_gates,
            gate_results=gate_results,
            competition_insights=competition_insights,
            real_data_findings=real_data_findings,
            step_by_step_workflow=workflow,
            agent_checklist=agent_checklist,
            system_prompt_directive=system_prompt_directive,
        )

    def _compile_system_prompt(
        self,
        profile: DatasetProfile,
        sub_domain: str,
        what_is_critical: list[FieldGuidance],
        what_to_ignore: list[FieldGuidance],
        analysis_angles: list[AnalysisAngle],
        quality_gates: list[QualityGate],
        gate_results: list[GateCheckResult],
        competition_insights: list[CompetitionInsight],
        real_data_findings: list[DomainFinding],
        workflow: list[str],
    ) -> str:
        """Render a rich Markdown system prompt directive for an AI data analysis agent."""
        lines: list[str] = [
            f"# AI Agent Data Analysis Harness Directive: {self.industry.value.upper()} ({sub_domain})",
            "",
            "## 1. Dataset Overview",
            f"- **Dataset Name**: `{profile.dataset_name}`",
            f"- **Detected Industry**: `{self.industry.value}` (Confidence: `{profile.confidence:.2f}`)",
            f"- **Sub-Domain**: `{sub_domain}`",
            f"- **Shape**: `{profile.row_count}` rows x `{profile.column_count}` columns",
            "",
            "## 2. What Is Critical (Focus & Prioritize)",
        ]

        if what_is_critical:
            for fg in what_is_critical:
                matched = ", ".join(f"`{c}`" for c in fg.matched_columns) if fg.matched_columns else "_(pattern match)_"
                lines.append(
                    f"- **[{fg.criticality.value.upper()}] Pattern `{fg.field_pattern}`** (Matched: {matched})"
                )
                lines.append(f"  - **Why Critical**: {fg.reason}")
                lines.append(f"  - **Handling Instruction**: {fg.handling_instruction}")
                if fg.pitfalls:
                    lines.append(f"  - **Pitfalls to Avoid**: {'; '.join(fg.pitfalls)}")
        else:
            lines.append("- No specialized critical fields matched; inspect primary numerical and temporal columns.")

        lines.extend(["", "## 3. What To Ignore or Drop (Leakage, Noise & Traps)"])
        if what_to_ignore:
            for fg in what_to_ignore:
                matched = ", ".join(f"`{c}`" for c in fg.matched_columns) if fg.matched_columns else "_(pattern match)_"
                lines.append(
                    f"- **[{fg.criticality.value.upper()}] Pattern `{fg.field_pattern}`** (Matched: {matched})"
                )
                lines.append(f"  - **Reason to Ignore/Drop**: {fg.reason}")
                lines.append(f"  - **Handling Instruction**: {fg.handling_instruction}")
                if fg.pitfalls:
                    lines.append(f"  - **Traps**: {'; '.join(fg.pitfalls)}")
        else:
            lines.append("- No explicit drop patterns matched; still screen for high-cardinality surrogate IDs and leakage.")

        lines.extend(["", "## 4. Prioritized Analysis Angles (From What Perspectives to Analyze)"])
        for angle in analysis_angles:
            lines.append(f"### [Priority {angle.priority}] {angle.title} (`{angle.angle_id}`)")
            lines.append(f"- **Business Question**: {angle.business_question}")
            lines.append(f"- **Methodology**: {angle.methodology}")
            if angle.statistical_or_domain_checks:
                lines.append(f"- **Required Checks**: {', '.join(angle.statistical_or_domain_checks)}")
            if angle.key_metrics:
                lines.append(f"- **Key Metrics**: {', '.join(angle.key_metrics)}")

        lines.extend(["", "## 5. Mandatory Quality Gates & Live Gate Evaluation"])
        gate_map = {g.gate_id: g for g in quality_gates}
        if gate_results:
            for res in gate_results:
                status = "PASSED" if res.passed else "FAILED"
                gate_meta = gate_map.get(res.gate_id)
                gate_name = gate_meta.name if gate_meta else res.gate_id
                affected = f" (Columns: {', '.join(res.affected_columns)})" if res.affected_columns else ""
                lines.append(
                    f"- **[{status}] [{res.severity.upper()}] {gate_name} (`{res.gate_id}`)**{affected}: {res.details}"
                )
                if not res.passed and gate_meta:
                    lines.append(f"  - **Remediation**: {gate_meta.remediation}")
        else:
            for gate in quality_gates:
                lines.append(
                    f"- **[{gate.severity.upper()}] {gate.name} (`{gate.gate_id}`)**: {gate.check_description} "
                    f"(Remediation: {gate.remediation})"
                )

        if real_data_findings:
            lines.extend(["", "## Real-Data Quantitative Diagnostics & Findings"])
            for finding in real_data_findings:
                affected = (
                    f" (Columns: {', '.join(f'`{c}`' for c in finding.affected_columns)})"
                    if finding.affected_columns
                    else ""
                )
                lines.append(
                    f"- **[{finding.severity.upper()}] {finding.title} (`{finding.finding_id}`)**{affected}"
                )
                lines.append(f"  - **{finding.metric_name}**: `{finding.metric_value}`")
                lines.append(f"  - **Interpretation**: {finding.interpretation}")
                lines.append(f"  - **Recommended Action**: {finding.recommended_action}")

        lines.extend(["", "## 6. Competition & Benchmark Winning Insights"])
        for insight in competition_insights:
            lines.append(f"- **Source**: *{insight.source_competition_or_benchmark}*")
            lines.append(f"  - **Winning Technique**: {insight.winning_technique}")
            lines.append(f"  - **When to Apply**: {insight.when_to_apply}")
            lines.append(f"  - **Anti-Pattern to Avoid**: {insight.anti_pattern_to_avoid}")

        lines.extend(["", "## 7. Step-by-Step Agent Execution Workflow"])
        for idx, step in enumerate(workflow, start=1):
            lines.append(f"{idx}. {step}")

        # Round 3 (A1): machine-verifiable compliance checklist, mirrored from the
        # payload's `agent_checklist` JSON field (identically derived).
        agent_checklist = self._build_agent_checklist(
            quality_gates=quality_gates,
            gate_results=gate_results,
            real_data_findings=real_data_findings,
            workflow=workflow,
        )
        lines.extend(["", "## Agent Compliance Checklist"])
        lines.append(
            "Machine-verifiable compliance items (mirrored in the `agent_checklist` field of this "
            "payload). Complete every `[ ]` item before finishing, then claim satisfaction per "
            "`item_id` in your final report (contract: `GET /contract/{industry}`; claims are "
            "cross-checked by `POST /verify` — unverifiable claims are never accepted)."
        )
        for item in agent_checklist:
            checkbox = "x" if item.satisfied else " "
            gate_ref = f" (gate `{item.gate_id}`)" if item.gate_id else ""
            lines.append(
                f"- [{checkbox}] **[{item.severity.upper()}] `{item.item_id}`**{gate_ref} — {item.directive}"
            )

        return "\n".join(lines)
