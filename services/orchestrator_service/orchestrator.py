"""Agent Harness Orchestrator coordinating profiling, routing, and multi-industry prompt compilation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.models import (
    AgentChecklistItem,
    AgentHarnessPayload,
    AnalysisAngle,
    CompetitionInsight,
    CriticalityLevel,
    DatasetProfile,
    DomainFinding,
    FieldGuidance,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from libs.harness_core.profiler import parse_dirty_numeric, profile_tabular_data
from services.orchestrator_service.contract import build_agent_report_contract
from services.orchestrator_service.verification import (
    VerifyAgentReportRequest,
    VerifyAgentReportResponse,
    check_agent_report_claims,
    check_training_execution_evidence,
)
from services.router_service.classifier import (
    DomainRouterClassifier,
    RoutingDecision,
    public_utilities_shape_evidence,
)


class GeneralFallbackHarness(BaseIndustryHarness):
    """Fallback exploratory data analysis harness when no specialized industry threshold is met."""

    industry = IndustryType.GENERAL

    def detect_affinity(self, profile: DatasetProfile) -> float:
        return 0.15

    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        """GENERAL sub-domain, with the fix-wave-10-batch-B public-utilities
        branch (KC16): when the schema carries the water/utility vocabulary
        AND the measured KC16 water-point column shape (the router's own
        :func:`public_utilities_shape_evidence` — ONE shared definition, so
        the router and this fallback can never disagree), the sub-domain is
        public-utilities/infrastructure. The gate set stays exactly the
        GENERAL fallback's honest CORE screens (empty/constant + high
        missingness + the sota sentinel/zero-inflation screens) — the ones
        KC16 measured firing correctly on this data — with NO invented
        domain gates (v1: nothing public-utilities-specific is claimed
        without measurement)."""
        fires, _tokens = public_utilities_shape_evidence(profile)
        if fires:
            return "public_utilities_and_infrastructure"
        return "general_tabular_eda"

    def get_field_guidance(
        self, profile: DatasetProfile
    ) -> tuple[list[FieldGuidance], list[FieldGuidance]]:
        numeric_cols = [c.name for c in profile.columns if c.dtype == "numeric"]
        temporal_cols = [c.name for c in profile.columns if c.dtype == "datetime" or "temporal" in c.semantic_tags]
        # P0-4: prefer the profiler's disambiguated target (name tokens + value
        # evidence) over the legacy name-only 'target' tag.
        resolved = (profile.metadata or {}).get("resolved_target")
        resolved_cols = [resolved] if isinstance(resolved, str) and resolved else []
        target_cols = resolved_cols or [c.name for c in profile.columns if "target" in c.semantic_tags]
        id_cols = [c.name for c in profile.columns if c.dtype == "identifier" or "identifier" in c.semantic_tags]

        critical: list[FieldGuidance] = []
        if target_cols or numeric_cols:
            critical.append(
                FieldGuidance(
                    field_pattern="numeric_and_target_metrics",
                    matched_columns=target_cols + numeric_cols[:5],
                    criticality=CriticalityLevel.MANDATORY,
                    reason="Primary quantitative measures and target variables drive statistical analysis.",
                    handling_instruction="Inspect distributions, skewness, missingness mechanisms, and outlier bounds.",
                    pitfalls=["Mean imputation on skewed distributions distorts variance."],
                )
            )
        if temporal_cols:
            critical.append(
                FieldGuidance(
                    field_pattern="temporal_dimensions",
                    matched_columns=temporal_cols,
                    criticality=CriticalityLevel.RECOMMENDED,
                    reason="Temporal indexing governs drift and chronological split integrity.",
                    handling_instruction="Parse to UTC/ISO timestamps and check for temporal drift across periods.",
                    pitfalls=["Random splitting across time periods introduces lookahead bias."],
                )
            )

        ignore: list[FieldGuidance] = []
        if id_cols:
            ignore.append(
                FieldGuidance(
                    field_pattern="high_cardinality_surrogate_ids",
                    matched_columns=id_cols,
                    criticality=CriticalityLevel.IGNORE_OR_DROP,
                    reason="High-cardinality surrogate identifiers memorize rows and cause severe overfitting.",
                    handling_instruction="Use only for deduplication or group splits; drop prior to modeling.",
                    pitfalls=["Including raw row IDs as numerical features leaks dataset ordering."],
                )
            )
        return critical, ignore

    def get_analysis_angles(
        self, profile: DatasetProfile, sub_domain: str
    ) -> list[AnalysisAngle]:
        return [
            AnalysisAngle(
                angle_id="gen_01_missingness_and_distribution",
                title="Missingness Mechanism & Distributional Skew Audit",
                business_question="Are missing values random (MCAR/MAR) or informative (MNAR), and where do heavy tails exist?",
                methodology="Compute null ratios, missingness correlation matrix, and parametric vs non-parametric quantiles.",
                statistical_or_domain_checks=["Shapiro-Wilk / D'Agostino normality", "IQR & 99th percentile tail ratio"],
                key_metrics=["Null Ratio %", "Skewness", "Kurtosis"],
                priority=1,
            ),
            AnalysisAngle(
                angle_id="gen_02_target_and_feature_associations",
                title="Multivariate Association & Collinearity Screening",
                business_question="Which features carry genuine predictive signal versus redundant collinearity?",
                methodology="Compute Spearman rank correlations, mutual information, and Variance Inflation Factor (VIF).",
                statistical_or_domain_checks=["VIF < 5.0 check", "Mutual Information ranking"],
                key_metrics=["Spearman rho", "Mutual Information", "VIF"],
                priority=2,
            ),
        ]

    def get_quality_gates(self, sub_domain: str) -> list[QualityGate]:
        return [
            QualityGate(
                gate_id="gen_gate_empty_or_constant",
                name="Empty Dataset or Constant Column Check",
                severity="blocker",
                check_description="Verify dataset has rows and columns contain variance.",
                validation_logic="row_count > 0 and unique_count > 1 for analytical columns",
                remediation="Drop zero-variance columns and verify upstream data ingestion.",
            ),
            QualityGate(
                gate_id="gen_gate_high_missingness",
                name="Extreme Missingness Gate",
                severity="warning",
                check_description="Flag columns with >50% missing values.",
                validation_logic="col.null_ratio <= 0.50",
                remediation="Add explicit missingness indicator flags or drop columns with excessive nulls.",
            ),
        ]

    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        results: list[GateCheckResult] = []
        constant_cols = [c.name for c in profile.columns if profile.row_count > 1 and c.unique_count <= 1]
        results.append(
            GateCheckResult(
                gate_id="gen_gate_empty_or_constant",
                passed=profile.row_count > 0 and len(constant_cols) == 0,
                severity="blocker" if profile.row_count == 0 else "warning",
                details=(
                    "Dataset has valid rows and no constant columns."
                    if (profile.row_count > 0 and not constant_cols)
                    else f"Row count={profile.row_count}; constant columns={constant_cols}"
                ),
                affected_columns=constant_cols,
            )
        )
        high_null_cols = [c.name for c in profile.columns if c.null_ratio > 0.5]
        results.append(
            GateCheckResult(
                gate_id="gen_gate_high_missingness",
                passed=len(high_null_cols) == 0,
                severity="warning",
                details=(
                    "All columns have <=50% null ratio."
                    if not high_null_cols
                    else f"Columns exceeding 50% null ratio: {high_null_cols}"
                ),
                affected_columns=high_null_cols,
            )
        )
        return results

    def compute_real_data_findings(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[DomainFinding]:
        findings: list[DomainFinding] = []
        numeric_cols = [c.name for c in profile.columns if c.dtype == "numeric"]
        if sample_rows and numeric_cols:
            col = numeric_cols[0]
            vals = [
                v
                for v in (
                    parse_dirty_numeric(r.get(col)) for r in sample_rows if isinstance(r, dict)
                )
                if v is not None
            ]
            if vals:
                mean_val = round(sum(vals) / len(vals), 4)
                findings.append(
                    DomainFinding(
                        finding_id="gen_finding_numeric_summary",
                        title=f"Quantitative Summary for Primary Metric `{col}`",
                        severity="insight",
                        metric_name=f"mean({col})",
                        metric_value=mean_val,
                        interpretation=f"Computed empirical mean={mean_val} across {len(vals)} valid numeric observations.",
                        recommended_action="Check distribution tails and standardize numeric features inside CV folds.",
                        affected_columns=[col],
                    )
                )
        return findings

    def get_competition_insights(self, sub_domain: str) -> list[CompetitionInsight]:
        return [
            CompetitionInsight(
                source_competition_or_benchmark="Kaggle Tabular Playground & AutoML Grandmaster Playbooks",
                winning_technique="Out-of-fold target statistics, explicit null-count per row features, and rank-averaged GBDT ensembles.",
                when_to_apply="General tabular datasets with mixed numeric and categorical columns.",
                anti_pattern_to_avoid="Fitting scalers or target encoders on the full dataset before cross-validation split.",
            )
        ]

    def get_step_by_step_workflow(self, sub_domain: str) -> list[str]:
        return [
            "1. Validate row count, primary keys, and drop zero-variance or duplicate records.",
            "2. Audit missingness patterns and create binary `_is_null` indicator features where informative.",
            "3. Separate identifier columns from analytical features and establish leak-free cross-validation.",
            "4. Run univariate and multivariate distribution checks and report top statistical findings.",
        ]


class OrchestrationRequest(BaseModel):
    """Input payload for end-to-end AI agent harness orchestration."""

    model_config = ConfigDict(extra="allow")

    dataset_name: str = "unnamed_dataset"
    rows: list[dict[str, Any]] = Field(default_factory=list)
    # Optional alias for `rows` (accepted by the orchestration contract); used when `rows` is empty.
    sample_rows: list[dict[str, Any]] | None = None
    profile: DatasetProfile | None = None
    force_industry: IndustryType | None = None
    include_secondary_perspectives: bool = True
    # Accepts explicit JSON null from API clients (treated as "no metadata").
    metadata: dict[str, Any] | None = None


class OrchestrationResponse(BaseModel):
    """Comprehensive output containing routing decision, compiled harnesses, and unified system prompt."""

    model_config = ConfigDict(extra="allow")

    dataset_name: str
    routing_decision: RoutingDecision
    primary_harness: AgentHarnessPayload
    secondary_harnesses: list[AgentHarnessPayload] = Field(default_factory=list)
    combined_system_prompt: str
    # Round 3 (A1): JSON Schema contract for the downstream agent's final report
    # (industry-parameterized, gate ids from the compiled primary payload). Optional
    # and additive — older clients ignore it.
    report_json_schema: dict[str, Any] | None = None


def low_confidence_demotion_reason(confidence: float) -> str:
    """Deterministic reason embedded into every demoted gate result (KC1 fix).

    Measured motivation (docs/research/2026-practitioner-research/kaggle-reality-check/
    KC1_house_prices.md, Phase 3 items 1-2): Ames housing data auto-routed to the
    ACCOUNTING harness at confidence 0.2 (the accounting keyword ``dpo`` substring-
    matching ``EnclosedPorch``), where the domain gate ``missing_gl_or_voucher_id``
    fired at BLOCKER severity and ``studio check`` exited 2 on a perfectly good
    dataset. Demoted gate results carry this reason verbatim in ``details`` and
    ``evidence.demotion_reason`` so it surfaces in the ``check`` report, the
    ``harness`` JSON, and the compiled system prompt; pinned byte-exact by
    ``services/orchestrator_service/tests/test_routing_confidence_demotion.py``.
    """
    return f"low-confidence domain routing (conf={confidence:.2f}) — domain gate demoted"


def demote_low_confidence_blockers(
    gate_results: list[GateCheckResult],
    confidence: float,
    threshold: float,
) -> list[GateCheckResult]:
    """Demote FAILED blocker-severity gate results to warning below ``threshold`` (KC1).

    Only the live RESULT is demoted, never the finding: the gate catalog definition
    keeps its ``blocker`` severity, passed gates and non-blocker severities pass
    through untouched, and each demoted result gains the deterministic
    :func:`low_confidence_demotion_reason` in its details plus structured evidence
    (``demoted_from_severity`` / ``demotion_reason`` / ``routing_confidence`` /
    ``demotion_threshold``). The demotion removes the hard stop, not the signal:
    a demoted gate still fails and still appears in every report surface
    (``check`` issues, ``harness`` gate_failures, agent checklist items) — only
    its modelling-halt power is withdrawn while the domain route itself is
    uncertain. At or above ``threshold`` the input list is returned unchanged
    (KC2: high-confidence routes keep every severity exactly as-is).
    """
    if confidence >= threshold:
        return gate_results
    reason = low_confidence_demotion_reason(confidence)
    demoted: list[GateCheckResult] = []
    for result in gate_results:
        if result.passed or result.severity != "blocker":
            demoted.append(result)
            continue
        demoted.append(
            result.model_copy(
                update={
                    "severity": "warning",
                    "details": f"{result.details} — {reason}.",
                    "evidence": {
                        **(result.evidence or {}),
                        "demoted_from_severity": "blocker",
                        "demotion_reason": reason,
                        "routing_confidence": confidence,
                        "demotion_threshold": threshold,
                    },
                }
            )
        )
    return demoted


class _LowConfidenceGateDemoter:
    """Delegating harness proxy that demotes failing blocker gates on low-confidence routes.

    Why a proxy (KC1 seam design): the compiled payload's derived artifacts — the
    machine-verifiable agent checklist and the system prompt — are assembled INSIDE
    ``BaseIndustryHarness.build_harness_payload`` from the raw ``evaluate_quality_gates``
    results. Interception at the gate-evaluation seam lets the harness's own
    deterministic compilers rebuild every artifact from the demoted results, so the
    JSON ``agent_checklist`` and the rendered prompt checklist can never disagree
    (the same sync invariant ``_inject_low_evidence_directive`` upholds). Every
    public harness method delegates unchanged to the wrapped harness; only
    ``evaluate_quality_gates`` is intercepted. High-confidence routes (KC2: GMSC
    routed banking at confidence 1.0) never construct this proxy at all, so their
    payloads stay byte-identical to the raw harness output.
    """

    def __init__(
        self, inner: BaseIndustryHarness, *, confidence: float, threshold: float
    ) -> None:
        self._inner = inner
        # BaseIndustryHarness.build_harness_payload reads self.industry (and
        # _build_agent_checklist renders it into checklist item ids) — mirror
        # the wrapped harness's industry exactly.
        self.industry = inner.industry
        self._confidence = float(confidence)
        self._threshold = float(threshold)

    def __getattr__(self, name: str) -> Any:
        # Only called when normal attribute lookup fails; every harness method
        # not defined on the proxy resolves to the wrapped harness. Guard the
        # recursion edge (e.g. copy/pickle probing attributes before __init__ ran).
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        results = self._inner.evaluate_quality_gates(profile, sample_rows=sample_rows)
        return demote_low_confidence_blockers(results, self._confidence, self._threshold)

    def build_harness_payload(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> AgentHarnessPayload:
        # Run the base compiler with self=proxy so evaluate_quality_gates resolves
        # to the demoting override above; all other methods (affinity, guidance,
        # angles, findings, workflow) delegate to the wrapped harness untouched.
        return BaseIndustryHarness.build_harness_payload(
            self, profile=profile, sample_rows=sample_rows
        )


class HarnessOrchestrator:
    """Coordinates dataset profiling, industry classification, and domain harness compilation."""

    # Rows above this cap are excluded from findings/gate computation (profiling still
    # sees the full dataset) so payloads stay fast on very large submissions.
    MAX_FINDING_ROWS = 10_000
    # P2 (Round 5): below this max cross-industry affinity the compiled directive
    # must carry a prominent "insufficient domain evidence" section + checklist
    # item (UCI Adult with real names still scored 0.0 everywhere and fell back to
    # GENERAL silently). Honest signal, not a new industry.
    LOW_EVIDENCE_THRESHOLD = 0.20
    # Competition fix wave 1 (KC1) — routing-confidence-aware gate severity.
    # Measured (docs/research/2026-practitioner-research/kaggle-reality-check/
    # KC1_house_prices.md, Phase 3 items 1-2): Ames housing data auto-routed to the
    # ACCOUNTING harness at confidence 0.2 (the accounting keyword `dpo`
    # substring-matching `EnclosedPorch`); the domain gate `missing_gl_or_voucher_id`
    # fired at BLOCKER severity and `studio check` exited 2 — "the tool's own gate
    # says this dataset must not be modelled" — on a false domain-routing positive,
    # so a gate-obeying user stopped entirely on a perfectly good dataset. Below
    # this threshold, a specialized domain route's FAILING blocker gates are demoted
    # to warning severity with an explicit deterministic reason; the finding is
    # preserved, only the hard stop is removed. Threshold justification: 0.50 is the
    # midpoint of the [0, 1] affinity scale — below it the router's own top score
    # is more-likely-wrong-than-right; it sits above the router's
    # multi_perspective_threshold (0.45), so a route that only barely beat a
    # co-scorer is still treated as uncertain, and far above min_confidence (0.20),
    # so GENERAL-bound routes are untouched (their fallback gates are generic, not
    # domain-presupposed). HIGH-confidence routes are COMPLETELY unchanged (KC2:
    # GMSC routed banking at confidence 1.0 and every BNK gate keeps its exact
    # severity — pinned by test_routing_confidence_demotion.py).
    LOW_CONFIDENCE_DEMOTION_THRESHOLD = 0.50

    def __init__(self, router: DomainRouterClassifier | None = None) -> None:
        self.router = router or DomainRouterClassifier()
        self.fallback_harness = GeneralFallbackHarness()

    def _resolve_harness(self, industry: IndustryType) -> BaseIndustryHarness:
        if industry == IndustryType.GENERAL:
            return self.fallback_harness
        harness = self.router.get_harness(industry)
        if harness is not None:
            return harness
        return self.fallback_harness

    @staticmethod
    def _strided_finding_rows(
        safe_rows: list[dict[str, Any]], cap: int
    ) -> tuple[list[dict[str, Any]], int]:
        """Systematic strided selection of at most ``cap`` rows (P1-5).

        Real-data motivation (Bank Marketing): chronologically sorted files made
        the old head-slice sample wildly unrepresentative (head-10k event rate
        3.34% vs true 11.27%). Systematic sampling takes every ``stride``-th
        row across the FULL range — deterministic (starts at index 0), covering
        first and last rows, so any ordering trend (chronology, batch, price
        sort) is spanned instead of truncated.
        """
        stride = max(1, -(-len(safe_rows) // cap))  # ceil(n / cap)
        return safe_rows[::stride], stride

    def _inject_low_evidence_directive(
        self,
        payload: AgentHarnessPayload,
        max_affinity: float,
    ) -> AgentHarnessPayload:
        """Add the prominent low-domain-evidence section + checklist item (P2)."""
        section = (
            "## LOW DOMAIN EVIDENCE — READ FIRST\n"
            "Insufficient domain evidence — provide a data dictionary or semantic "
            "column names; analysis will be generic.\n"
            f"- Highest industry affinity: {max_affinity:.2f} "
            f"(threshold {self.LOW_EVIDENCE_THRESHOLD:.2f}); the dataset was routed to the "
            "GENERAL fallback harness.\n"
            "- Everything below is a generic EDA directive, NOT a domain-tailored one: "
            "treat domain-specific advice as unverified.\n"
            "- To get a domain-tailored harness, submit a data dictionary "
            "(column name -> meaning/unit) or rename columns semantically "
            "(e.g. 'col_7' -> 'loan_amnt')."
        )
        item = AgentChecklistItem(
            item_id="chk_core_low_evidence_directive",
            directive=(
                "Insufficient domain evidence — provide a data dictionary or semantic "
                "column names; analysis will be generic. State in your final report that "
                "domain-specific conclusions are NOT certified for this dataset."
            ),
            satisfied=False,
            severity="warning",
            gate_id=None,
            evidence={
                "max_affinity": round(max_affinity, 4),
                "low_evidence_threshold": self.LOW_EVIDENCE_THRESHOLD,
            },
        )
        directive = payload.system_prompt_directive
        lines = directive.split("\n")
        # Prominent: insert immediately after the title line.
        lines.insert(1, "")
        lines.insert(2, section)
        # Mirror the new checklist item into the prompt's checklist section
        # (the JSON agent_checklist and the prompt checklist must stay in sync).
        lines.append(
            f"- [ ] **[WARNING] `chk_core_low_evidence_directive`** — {item.directive}"
        )
        return payload.model_copy(
            update={
                "system_prompt_directive": "\n".join(lines),
                "agent_checklist": [*payload.agent_checklist, item],
            }
        )

    def orchestrate(self, request: OrchestrationRequest) -> OrchestrationResponse:
        """Execute end-to-end profiling, routing, quality gate evaluation, and prompt synthesis."""
        rows = request.rows if request.rows else (request.sample_rows or [])
        safe_rows = [r for r in rows if isinstance(r, dict)]

        if request.profile is not None:
            profile = request.profile
            # Preserve request metadata when a pre-built profile is supplied: the
            # profile's own metadata wins on key conflicts, but nothing is dropped.
            if request.metadata:
                merged_meta = dict(profile.metadata or {})
                for key, value in request.metadata.items():
                    merged_meta.setdefault(key, value)
                profile = profile.model_copy(update={"metadata": merged_meta})
        else:
            profile = profile_tabular_data(
                dataset_name=request.dataset_name,
                rows=rows,
                metadata=request.metadata,
            )

        routing_decision = self.router.route(profile)

        # P2 (Round 5): low-evidence signal — computed from the routing scores
        # BEFORE any force_industry override (forcing an industry on weak data is
        # exactly when the honest warning matters most).
        max_affinity = (
            max(routing_decision.scores.values()) if routing_decision.scores else 0.0
        )
        low_evidence = (
            max_affinity < self.LOW_EVIDENCE_THRESHOLD
            # Fix wave 10 batch B (KC16): a public-utilities-shaped GENERAL
            # route is NOT low-evidence — the router RECOGNIZED the domain
            # vocabulary; what is missing is a specialized industry harness,
            # which the public-utilities sub_domain and the routing
            # rationale already state honestly. Injecting "insufficient
            # domain evidence — provide a data dictionary" would contradict
            # both (the column names are exactly why the branch fired).
            and not (
                routing_decision.primary_industry == IndustryType.GENERAL
                and public_utilities_shape_evidence(profile)[0]
            )
        )

        # Cap the rows consumed by findings/gates; note the sampling on the profile.
        # P1-5: the cap is enforced via systematic STRIDED selection (every
        # Nth row across the full range), not a head slice — chronological files
        # made head-truncated findings wildly biased on real data.
        original_row_count = len(safe_rows)
        if original_row_count > self.MAX_FINDING_ROWS:
            finding_rows, stride = self._strided_finding_rows(
                safe_rows, self.MAX_FINDING_ROWS
            )
            noted_profile = routing_decision.profile.model_copy(
                update={
                    "metadata": {
                        **(routing_decision.profile.metadata or {}),
                        "sample_rows_truncated_to": self.MAX_FINDING_ROWS,
                        "sample_rows_original_count": original_row_count,
                        "sample_rows_used": len(finding_rows),
                        "sampling_method": "sampled_strided",
                        "sampling_stride": stride,
                    }
                }
            )
            routing_decision = routing_decision.model_copy(update={"profile": noted_profile})
        else:
            finding_rows = safe_rows or None

        if request.force_industry is not None:
            forced = request.force_industry
            forced_conf = routing_decision.scores.get(forced.value, 1.0)
            updated_profile = routing_decision.profile.model_copy(
                update={"detected_industry": forced, "confidence": forced_conf}
            )
            routing_decision = routing_decision.model_copy(
                update={
                    "primary_industry": forced,
                    "confidence": forced_conf,
                    "rationale": f"Industry explicitly forced to '{forced.value}' by request.",
                    "profile": updated_profile,
                }
            )

        primary_harness_impl = self._resolve_harness(routing_decision.primary_industry)
        # KC1 fix: on a low-confidence domain route, wrap the harness so its failing
        # BLOCKER gates demote to warnings (see LOW_CONFIDENCE_DEMOTION_THRESHOLD).
        # GENERAL routes are never wrapped (generic fallback gates, not
        # domain-presupposed); high-confidence routes keep the raw harness, so
        # their payloads are byte-identical to pre-fix behavior (KC2).
        if (
            routing_decision.primary_industry != IndustryType.GENERAL
            and routing_decision.confidence < self.LOW_CONFIDENCE_DEMOTION_THRESHOLD
        ):
            primary_harness_impl = _LowConfidenceGateDemoter(
                primary_harness_impl,
                confidence=routing_decision.confidence,
                threshold=self.LOW_CONFIDENCE_DEMOTION_THRESHOLD,
            )
        primary_payload = primary_harness_impl.build_harness_payload(
            profile=routing_decision.profile,
            sample_rows=finding_rows,
        )
        if low_evidence:
            primary_payload = self._inject_low_evidence_directive(
                primary_payload, max_affinity
            )

        secondary_payloads: list[AgentHarnessPayload] = []
        if request.include_secondary_perspectives and routing_decision.secondary_industries:
            for sec_ind in routing_decision.secondary_industries:
                if sec_ind == routing_decision.primary_industry:
                    continue
                sec_impl = self._resolve_harness(sec_ind)
                if sec_impl.industry != IndustryType.GENERAL:
                    secondary_payloads.append(
                        sec_impl.build_harness_payload(
                            profile=routing_decision.profile,
                            sample_rows=finding_rows,
                        )
                    )

        combined_prompt = self._build_combined_prompt(
            routing_decision=routing_decision,
            primary=primary_payload,
            secondaries=secondary_payloads,
        )

        # Round 3 (A1): attach the per-industry report contract, parameterized with the
        # authoritative per-dataset gate ids from the compiled primary payload.
        report_contract = build_agent_report_contract(
            industry=routing_decision.primary_industry,
            gate_ids=[gate.gate_id for gate in primary_payload.quality_gates],
            sub_domain=primary_payload.sub_domain,
        )

        return OrchestrationResponse(
            dataset_name=profile.dataset_name,
            routing_decision=routing_decision,
            primary_harness=primary_payload,
            secondary_harnesses=secondary_payloads,
            combined_system_prompt=combined_prompt,
            report_json_schema=report_contract,
        )

    def verify_agent_report(
        self, request: VerifyAgentReportRequest
    ) -> VerifyAgentReportResponse:
        """Re-run the deterministic harness and cross-check the agent's reported claims (A1.3).

        The re-run forces the claimed industry on the submitted sample_rows (no
        routing ambiguity), then every report claim is checked against the compiled
        payload: leakage avoidance vs. what_to_ignore matched columns, metric values
        recomputed from the rows, gate acknowledgements vs. the gate catalog and live
        failures, and checklist satisfaction claims vs. the derived checklist.
        Claims that cannot be verified deterministically are marked ``unverifiable``.
        """
        rows = [r for r in (request.sample_rows or []) if isinstance(r, dict)]
        orchestration = self.orchestrate(
            OrchestrationRequest(
                dataset_name=request.dataset_name,
                rows=rows,
                force_industry=request.industry,
                include_secondary_perspectives=False,
            )
        )
        claims = check_agent_report_claims(
            payload=orchestration.primary_harness,
            sample_rows=rows,
            report=request.agent_report,
        )
        if request.execution_evidence is not None:
            claims.append(
                check_training_execution_evidence(
                    request.execution_evidence,
                    dataset_name=request.dataset_name,
                    rows=rows,
                    declared_split=request.agent_report.split_procedure,
                )
            )
        summary = {"verified": 0, "rejected": 0, "unverifiable": 0}
        for claim in claims:
            summary[claim.status] += 1
        return VerifyAgentReportResponse(
            dataset_name=request.dataset_name,
            industry=request.industry,
            claims=claims,
            summary=summary,
        )

    def _build_combined_prompt(
        self,
        routing_decision: RoutingDecision,
        primary: AgentHarnessPayload,
        secondaries: list[AgentHarnessPayload],
    ) -> str:
        sections: list[str] = [
            f"<!-- ROUTING RATIONALE: {routing_decision.rationale} -->",
            primary.system_prompt_directive,
        ]
        if secondaries:
            sections.append("")
            sections.append("---")
            sections.append("## 8. Multi-Perspective Cross-Domain Overlays")
            for sec in secondaries:
                sections.append(
                    f"### Secondary Perspective: {sec.industry.value.upper()} ({sec.sub_domain})"
                )
                top_angles = ", ".join(f"{a.title}" for a in sec.analysis_angles[:3])
                sections.append(f"- **Additional Analysis Angles**: {top_angles}")
                failed_gates = [g for g in sec.gate_results if not g.passed]
                if failed_gates:
                    sections.append(
                        "- **Cross-Domain Gate Alerts**: "
                        + "; ".join(f"`{g.gate_id}`: {g.details}" for g in failed_gates)
                    )
        return "\n".join(sections)
