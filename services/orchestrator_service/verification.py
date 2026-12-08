"""Deterministic, conservative cross-checking of downstream agent report claims (A1.3).

Implements the ``POST /verify`` half of the machine-verifiable agent contract
(recommendation R1, docs/swarm/research/agent_harness_best_practices.md): the
orchestrator re-runs the deterministic harness on the submitted ``sample_rows``
and cross-checks the agent's claimed values against it.

Verification philosophy (locked by tests):
  * deterministic — no LLM, no randomness, same inputs -> same results;
  * conservative — a claim that cannot be checked is reported as ``unverifiable``,
    NEVER as ``verified``; only harness-recomputable facts can be verified/rejected;
  * evidence-first — every claim result carries the recomputed values / matched
    columns it was judged against.

/verify v2 (Round 7, P1.2) adds structured claims on the agent report — all
optional so v1 reports verify unchanged:
  * ``split_procedure`` — split unit / group column / fit-on-train-only
    declaration, cross-checked against the SAME entity-panel detection the
    core findings use (libs.harness_core.sota_stats.detect_entity_panel_columns);
  * ``analyses_attempted`` — forking-paths ledger; >1 analysis requires
    effect-size+CI in declared metrics, point values alone are rejected;
  * ``screen_size`` — multiplicity ledger reported as verify-output context;
  * ``DeclaredMetric.evidence_rows`` — the metric is recomputed on exactly the
    declared rows (indices into sample_rows or inline dicts) where possible.

An optional ``execution_evidence`` request field verifies saved training split
and fitted imputation artifacts against the full, ordered source rows. It
checks reproducibility, including the fit on the recorded training partition.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.fitted_imputation import FittedImputation, verify_fitted_imputation
from libs.harness_core.models import AgentHarnessPayload, IndustryType
from libs.harness_core.profiler import _is_null, parse_dirty_numeric
from libs.harness_core.sota_stats import detect_entity_panel_columns
from libs.harness_core.training_split import SplitManifest, verify_split_manifest

# Values counted as the positive class for `positive_class_count:<column>` claims.
_POSITIVE_CLASS_TOKENS = {"1", "true", "yes", "y", "default", "fraud", "churned", "attrited"}


class DeclaredMetric(BaseModel):
    """One quantitative claim in the agent's final report."""

    model_config = ConfigDict(extra="allow")

    name: str
    value: Any = None
    computation: str | None = None
    # P1.2 (Round 7) /verify v2: optional evidence rows backing this metric —
    # row indices into the submitted sample_rows, or inline row dicts. When
    # present, the verifier recomputes the metric on exactly those rows instead
    # of the full sample (see check_agent_report_claims).
    evidence_rows: list[Any] | None = None


class SplitProcedureClaim(BaseModel):
    """Structured split-procedure declaration (P1.2, /verify v2).

    Kapoor & Narayanan found NONE of the civil-war leakage errors catchable from
    prose but ALL catchable from a structured info sheet — so the split procedure
    is claimed as data, not narrative. Fields:
      * ``split_unit`` — what a split atom is: a row, an entity (group), or time;
      * ``group_column`` — the entity key for split_unit="entity";
      * ``fit_on_train_only`` — whether transforms/feature selection were fitted
        on the training split only (False = admitted full-data fit);
      * ``feature_provenance`` — free-text provenance of the features used
        (recorded for audit, not machine-verifiable).
    """

    model_config = ConfigDict(extra="allow")

    split_unit: Literal["row", "entity", "time"]
    group_column: str | None = None
    fit_on_train_only: bool = True
    feature_provenance: str | None = None


class ChecklistSatisfactionClaim(BaseModel):
    """The agent's satisfaction claim for one harness checklist item."""

    model_config = ConfigDict(extra="allow")

    item_id: str
    satisfied: bool


class AgentReport(BaseModel):
    """Downstream agent's final report, conforming to GET /contract/{industry}."""

    model_config = ConfigDict(extra="allow")

    declared_metrics: list[DeclaredMetric] = Field(default_factory=list)
    gates_acknowledged: list[str] = Field(default_factory=list)
    checklist_item_ids: list[ChecklistSatisfactionClaim] = Field(default_factory=list)
    assumptions_made: list[str] = Field(default_factory=list)
    leakage_columns_avoided: list[str] = Field(default_factory=list)
    # P1.2 (Round 7) /verify v2 — all additive/optional, so pre-v2 reports
    # produce byte-identical claim lists:
    #   * structured split-procedure claim (see SplitProcedureClaim);
    #   * analyses_attempted — how many analysis paths the agent tried
    #     (forking-paths ledger; L05 F18: selective reporting is invisible to
    #     review, 78-86% of AI analyses passed human/AI review);
    #   * screen_size — multiplicity ledger: how many comparisons/features the
    #     agent screened (Gelman & Loken forking paths; L15 F3).
    split_procedure: SplitProcedureClaim | None = None
    analyses_attempted: int | None = None
    screen_size: int | None = None


class ExecutionEvidence(BaseModel):
    """Artifacts supplied with the verification request, outside the report."""

    model_config = ConfigDict(extra="forbid")

    split_manifest: dict[str, Any] | None = None
    fitted_imputation: dict[str, Any] | None = None
    verify_imputation: bool = False


class ClaimResult(BaseModel):
    """Per-claim verification outcome with backing evidence."""

    model_config = ConfigDict(extra="allow")

    claim_type: str
    claim_summary: str
    status: Literal["verified", "rejected", "unverifiable"]
    evidence: dict[str, Any] = Field(default_factory=dict)


class VerifyAgentReportRequest(BaseModel):
    """POST /verify request: re-run the harness and cross-check the agent's claims."""

    model_config = ConfigDict(extra="allow")

    industry: IndustryType
    dataset_name: str = "unnamed_dataset"
    sample_rows: list[dict[str, Any]] | None = None
    agent_report: AgentReport
    execution_evidence: ExecutionEvidence | None = Field(
        default=None,
        description=(
            "Optional split manifest and imputation artifact. When supplied, "
            "sample_rows must contain the complete source dataset in its original order."
        ),
    )


class VerifyAgentReportResponse(BaseModel):
    """POST /verify response: per-claim results plus a status summary."""

    model_config = ConfigDict(extra="allow")

    dataset_name: str
    industry: IndustryType
    claims: list[ClaimResult] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)


def check_training_execution_evidence(
    evidence: ExecutionEvidence,
    *,
    dataset_name: str | None,
    rows: list[dict[str, Any]] | None,
    version: int | None = None,
    declared_split: SplitProcedureClaim | None = None,
) -> ClaimResult:
    """Reproduce a saved partition and optionally refit imputation on its training rows."""
    check_fit = evidence.verify_imputation or evidence.fitted_imputation is not None
    context: dict[str, Any] = {
        "scope": "partition_and_imputation" if check_fit else "partition"
    }

    def result(
        status: Literal["verified", "rejected", "unverifiable"], message: str
    ) -> ClaimResult:
        return ClaimResult(
            claim_type="training_execution",
            claim_summary=message,
            status=status,
            evidence=context,
        )

    if evidence.split_manifest is None:
        return result("unverifiable", "A split manifest is required to reproduce the partition")
    try:
        manifest = SplitManifest.model_validate(evidence.split_manifest)
    except ValueError:
        return result("rejected", "The submitted split manifest is malformed")

    if not rows:
        return result("unverifiable", "The complete source rows are required to check the split")
    try:
        verify_split_manifest(manifest, rows, dataset=dataset_name, version=version)
    except ValueError:
        return result("rejected", "The split manifest cannot be reproduced from the supplied dataset")

    context.update(
        {
            "dataset_version": manifest.version,
            "manifest_hash": manifest.manifest_hash,
            "train_rows": len(manifest.train_indices),
            "test_rows": len(manifest.test_indices),
            "excluded_rows": len(manifest.excluded),
        }
    )
    if declared_split is not None:
        split_units = set()
        if manifest.group_column is not None:
            split_units.add("entity")
        if manifest.time_column is not None:
            split_units.add("time")
        if not split_units:
            split_units.add("row")
        if declared_split.split_unit not in split_units or (
            declared_split.group_column is not None
            and declared_split.group_column != manifest.group_column
        ):
            return result("rejected", "The manifest contradicts the declared split procedure")
        if check_fit and not declared_split.fit_on_train_only:
            return result("rejected", "The report declares that fitting used rows outside training")

    if not check_fit:
        return result("verified", "The split manifest matches the partition recomputed from the source rows")
    if evidence.fitted_imputation is None:
        return result("unverifiable", "The split was reproduced and the imputation artifact is missing")
    try:
        fitted = FittedImputation.model_validate(evidence.fitted_imputation)
        verify_fitted_imputation(rows, manifest, fitted)
    except ValueError:
        return result("rejected", "The imputation artifact cannot be reproduced from the training partition")
    return result("verified", "The split and fitted imputation match the recomputed artifacts")


def _is_positive_class(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in _POSITIVE_CLASS_TOKENS
    return False


def _values_match(reported: Any, expected: Any) -> bool:
    """Tolerance-aware equality: exact for non-floats, ~0.01% relative tolerance for floats."""
    if isinstance(reported, bool) or isinstance(expected, bool):
        return reported == expected
    if isinstance(reported, (int, float)) and isinstance(expected, (int, float)):
        return abs(reported - expected) <= max(1e-6, 1e-4 * abs(expected))
    return reported == expected


def _expected_metric_value(
    metric_name: str, payload: AgentHarnessPayload, rows: list[dict[str, Any]]
) -> tuple[bool, Any]:
    """Recompute a declared metric deterministically.

    Returns ``(computable, expected_value)``. ``computable`` is False for metric names
    outside the deterministic registry or for columns absent from the profile — those
    claims can never be verified (conservative by construction).
    """
    profile = payload.dataset_profile
    if metric_name == "row_count":
        return True, len(rows)
    if metric_name == "column_count":
        return True, len(profile.columns)
    if metric_name.startswith(("mean:", "null_ratio:", "positive_class_count:", "class_distribution:")):
        kind, _, column = metric_name.partition(":")
        if profile.get_column(column) is None:
            return False, None
        if kind == "null_ratio":
            return True, profile.get_column(column).null_ratio
        if kind == "mean":
            values = [
                v
                for v in (parse_dirty_numeric(r.get(column)) for r in rows if isinstance(r, dict))
                if v is not None
            ]
            if not values:
                return False, None
            return True, sum(values) / len(values)
        if kind == "positive_class_count":
            return True, sum(
                1
                for r in rows
                if isinstance(r, dict) and _is_positive_class(r.get(column))
            )
        # class_distribution
        counter: Counter[str] = Counter()
        for r in rows:
            if not isinstance(r, dict):
                continue
            raw = r.get(column)
            counter["null" if raw is None else str(raw)] += 1
        return True, dict(sorted(counter.items()))
    return False, None


# P1.2 (Round 7): names/computations that declare an interval/effect-spread
# estimate (CI bounds, bootstrap, percentiles, dispersion) rather than a bare
# point value. Used to enforce the effect-size+CI requirement when
# analyses_attempted > 1 (forking paths).
_INTERVAL_EVIDENCE_RE = re.compile(
    r"confidence|credible|bootstrap|interval|percentile|quartile|lower|upper|"
    r"stderr|standard_error|_ci\b|_lo\b|_hi\b|_sd\b|_se\b|"
    r"(?:^|[_:\s])(?:ci|sd|se|iqr)(?:$|[_:\s])",
    re.IGNORECASE,
)

_FORKING_PATHS_NOTE = (
    "forking paths: data-dependent analysis choices create a multiple-comparisons "
    "problem even for a single reported test (Gelman & Loken 2013); identical "
    "data admitted many defensible analyses (Silberzahn 2018: 29 teams, OR "
    "0.89-2.93; Breznau 2022: 73 teams, 1,253 converged models), and 86% of "
    "selectively-explored AI analyses still passed AI review (arXiv 2607.01507). "
    "The count of analyses tried cannot be recomputed from rows."
)


def _declares_interval_evidence(metrics: list[DeclaredMetric]) -> bool:
    """True when any declared metric name/computation carries an interval estimate."""
    for metric in metrics:
        if metric.name and _INTERVAL_EVIDENCE_RE.search(metric.name):
            return True
        if metric.computation and _INTERVAL_EVIDENCE_RE.search(metric.computation):
            return True
    return False


def _evidence_row_subset(
    evidence_rows: list[Any], rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int, int]:
    """Resolve declared evidence rows into a recomputable row subset (P1.2).

    Accepts row indices into the submitted sample_rows (ints or numeric strings)
    and inline row dicts. Out-of-range/junk entries are skipped (they are recorded
    in the declared count, never fabricated). Returns
    ``(subset, declared_count, usable_count)``.
    """
    subset: list[dict[str, Any]] = []
    declared = 0
    for item in evidence_rows:
        if isinstance(item, dict) and item:
            declared += 1
            subset.append(item)
            continue
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            declared += 1
            if 0 <= item < len(rows):
                subset.append(rows[item])
            continue
        if isinstance(item, float) and item.is_integer():
            declared += 1
            idx = int(item)
            if 0 <= idx < len(rows):
                subset.append(rows[idx])
            continue
        if isinstance(item, str):
            declared += 1
            try:
                idx = int(item.strip())
            except ValueError:
                continue
            if 0 <= idx < len(rows):
                subset.append(rows[idx])
    return subset, declared, len(subset)


def _subset_null_ratio(rows: list[dict[str, Any]], column: str) -> float | None:
    """Recompute null_ratio on an evidence-row subset (rows, not the profile)."""
    values = [r.get(column) for r in rows if isinstance(r, dict)]
    if not values:
        return None
    return sum(1 for v in values if _is_null(v)) / len(values)


def _group_column_entity_stats(
    rows: list[dict[str, Any]], column: str
) -> dict[str, Any] | None:
    """Recompute rows-per-entity for a declared group column on the given rows.

    Returns None when the column has no usable values in the sample.
    """
    values: list[Any] = []
    for r in rows:
        v = r.get(column)
        if v is None:
            continue
        if isinstance(v, float) and v != v:  # NaN guard
            continue
        values.append(v)
    if not values:
        return None
    counts: Counter[Any] = Counter()
    for v in values:
        try:
            counts[v] += 1
        except TypeError:  # unhashable cell values fall back to repr keys
            counts[repr(v)] += 1
    n = len(values)
    n_distinct = len(counts)
    return {
        "rows": n,
        "entities": n_distinct,
        "rows_per_entity": round(n / n_distinct, 4),
        "duplicate_entity_overlap_share": round((n - n_distinct) / n, 4),
    }


def _check_split_procedure_claim(
    claim: SplitProcedureClaim,
    payload: AgentHarnessPayload,
    rows: list[dict[str, Any]],
    has_rows: bool,
) -> ClaimResult:
    """Deterministic split-procedure claim check (P1.2, /verify v2).

    Conservative doctrine — only harness-recomputable facts verify/reject:
      * ``fit_on_train_only=False`` is an admitted full-data fit -> REJECTED;
      * ``split_unit='row'`` + a repeated entity column detected -> REJECTED
        with the entity evidence (a row-level split puts the same entity on
        both sides of train/test);
      * ``split_unit='row'`` without detected entity repeats -> UNVERIFIABLE
        (the split itself cannot be observed from rows; the no-risk context
        is recorded as evidence);
      * ``split_unit='entity'`` -> recomputed from the submitted rows: the
        declared group column must exist and genuinely repeat
        (rows-per-entity > 1) -> VERIFIED; a row-unique or absent group
        column -> REJECTED (an entity split on a unique key IS a row split);
        an undeclared group column -> UNVERIFIABLE;
      * ``split_unit='time'`` -> UNVERIFIABLE (temporal split boundaries are
        not recomputable from a row sample); detected temporal columns are
        recorded as context.
    """
    entity_records = detect_entity_panel_columns(payload.dataset_profile, rows) if has_rows else []
    base_evidence: dict[str, Any] = {
        "split_unit": claim.split_unit,
        "group_column": claim.group_column,
        "fit_on_train_only": claim.fit_on_train_only,
        "feature_provenance": claim.feature_provenance,
        "entity_panel_columns": [
            {
                "column": rec["column"],
                "rows_per_entity": rec["rows_per_entity"],
                "duplicate_entity_overlap_share": rec["duplicate_entity_overlap_share"],
            }
            for rec in entity_records[:5]
        ],
    }

    if claim.fit_on_train_only is False:
        return ClaimResult(
            claim_type="split_procedure",
            claim_summary="split_procedure: preprocessing fitted on the full dataset",
            status="rejected",
            evidence={
                **base_evidence,
                "reason": (
                    "fit_on_train_only=False: transforms/feature selection were fitted on "
                    "train+test before splitting (Kapoor & Narayanan leakage taxonomy) — "
                    "target encoding +2.42pp AUC, supervised feature selection +1.93pp, "
                    "duplicates +1.52pp (arXiv 2611.18598 preprint). Refit on the training "
                    "split only and re-declare."
                ),
            },
        )

    if not has_rows:
        return ClaimResult(
            claim_type="split_procedure",
            claim_summary=f"split_procedure: split_unit={claim.split_unit} without sample_rows",
            status="unverifiable",
            evidence={
                **base_evidence,
                "reason": "no sample_rows; entity overlap cannot be recomputed",
            },
        )

    if claim.split_unit == "row":
        if entity_records:
            worst = entity_records[0]
            return ClaimResult(
                claim_type="split_procedure",
                claim_summary=(
                    f"split_procedure: row-level split while entity column "
                    f"'{worst['column']}' repeats"
                ),
                status="rejected",
                evidence={
                    **base_evidence,
                    "reason": (
                        f"row-level split declared but entity column '{worst['column']}' "
                        f"repeats across rows (~{worst['rows_per_entity']:.2f} rows per "
                        f"entity, {worst['duplicate_entity_overlap_share']:.1%} "
                        f"duplicate-entity overlap share): the same entity would span "
                        f"train/test under row-level splits — split by '{worst['column']}' "
                        f"(GroupKFold/group split); entity overlap inflates AUROC (EEG "
                        f"99.8% -> 53% subject-heldout; doi:10.3389/fnins.2024.1373515)"
                    ),
                },
            )
        return ClaimResult(
            claim_type="split_procedure",
            claim_summary="split_procedure: row-level split, no repeated entity columns",
            status="unverifiable",
            evidence={
                **base_evidence,
                "reason": (
                    "no entity-like column with rows-per-entity > 1 detected, so no "
                    "entity-overlap contradiction exists; the split itself cannot be "
                    "recomputed from rows"
                ),
            },
        )

    if claim.split_unit == "entity":
        group = claim.group_column
        if not group:
            return ClaimResult(
                claim_type="split_procedure",
                claim_summary="split_procedure: entity split without a declared group column",
                status="unverifiable",
                evidence={
                    **base_evidence,
                    "reason": (
                        "split_unit='entity' declared without group_column; the grouping "
                        "cannot be recomputed — declare the entity key"
                    ),
                },
            )
        if payload.dataset_profile.get_column(group) is None:
            return ClaimResult(
                claim_type="split_procedure",
                claim_summary=f"split_procedure: group column '{group}' not in the dataset",
                status="rejected",
                evidence={
                    **base_evidence,
                    "reason": (
                        f"declared group column '{group}' is not present in the dataset "
                        f"profile; the entity split cannot have been performed on it"
                    ),
                },
            )
        stats = _group_column_entity_stats(rows, group)
        if stats is None:
            return ClaimResult(
                claim_type="split_procedure",
                claim_summary=f"split_procedure: group column '{group}' has no values in the sample",
                status="unverifiable",
                evidence={
                    **base_evidence,
                    "reason": "declared group column is empty in the submitted rows",
                },
            )
        merged_evidence = {**base_evidence, **stats, "group_column": group}
        if stats["entities"] < 2:
            return ClaimResult(
                claim_type="split_procedure",
                claim_summary=f"split_procedure: group column '{group}' is constant",
                status="unverifiable",
                evidence={
                    **merged_evidence,
                    "reason": (
                        "declared group column is constant in the sample — the grouping is "
                        "degenerate and cannot produce disjoint train/test entity sets"
                    ),
                },
            )
        if stats["rows_per_entity"] > 1.0:
            return ClaimResult(
                claim_type="split_procedure",
                claim_summary=(
                    f"split_procedure: entity split on '{group}' "
                    f"(~{stats['rows_per_entity']:.2f} rows/entity recomputed)"
                ),
                status="verified",
                evidence={
                    **merged_evidence,
                    "reason": (
                        f"group column '{group}' genuinely repeats across rows "
                        f"(rows-per-entity {stats['rows_per_entity']:.2f} recomputed from the "
                        f"submitted rows), so a group split on it keeps every entity on one "
                        f"side of train/test"
                    ),
                },
            )
        return ClaimResult(
            claim_type="split_procedure",
            claim_summary=f"split_procedure: entity split on row-unique column '{group}'",
            status="rejected",
            evidence={
                **merged_evidence,
                "reason": (
                    f"declared group column '{group}' is unique per row (rows-per-entity "
                    f"{stats['rows_per_entity']:.2f} recomputed from the submitted rows): "
                    f"splitting on it IS a row-level split, not an entity split"
                ),
            },
        )

    # split_unit == "time": temporal split boundaries are not recomputable from
    # a row sample (P1.6 scope); detected temporal columns are context only.
    temporal_columns = [
        col.name
        for col in payload.dataset_profile.columns
        if col.dtype == "datetime" or "temporal" in col.semantic_tags
    ]
    return ClaimResult(
        claim_type="split_procedure",
        claim_summary="split_procedure: temporal split claim",
        status="unverifiable",
        evidence={
            **base_evidence,
            "temporal_columns": temporal_columns[:5],
            "reason": (
                "temporal split boundaries (chronological cut, embargo/purge windows) "
                "cannot be recomputed from a row sample; declare the time column and the "
                "windowing rule in feature_provenance"
            ),
        },
    )


def check_agent_report_claims(
    payload: AgentHarnessPayload,
    sample_rows: list[dict[str, Any]] | None,
    report: AgentReport,
) -> list[ClaimResult]:
    """Cross-check every claim in ``report`` against the freshly re-run harness ``payload``.

    ``payload`` must come from a deterministic re-run on the SAME rows the agent
    analyzed (the orchestrator builds it via ``force_industry``); without rows the
    re-run cannot reflect the agent's dataset and all data-dependent claims are
    unverifiable.
    """
    claims: list[ClaimResult] = []
    rows = [r for r in (sample_rows or []) if isinstance(r, dict)]
    has_rows = bool(rows)

    # --- Claim: leakage_columns_avoided -----------------------------------------------
    harness_matched = sorted(
        {column for fg in payload.what_to_ignore for column in fg.matched_columns}
    )
    claimed_avoided = sorted(set(report.leakage_columns_avoided or []))
    if not has_rows:
        claims.append(
            ClaimResult(
                claim_type="leakage_columns_avoided",
                claim_summary=f"claimed {len(claimed_avoided)} avoided column(s) without sample_rows",
                status="unverifiable",
                evidence={
                    "reason": "no sample_rows provided; what_to_ignore matching requires data",
                    "claimed_columns": claimed_avoided,
                },
            )
        )
    elif not harness_matched:
        claims.append(
            ClaimResult(
                claim_type="leakage_columns_avoided",
                claim_summary=(
                    f"claimed {len(claimed_avoided)} avoided column(s); harness matched none"
                ),
                status="verified",
                evidence={
                    "harness_matched_columns": [],
                    "claimed_columns": claimed_avoided,
                    "note": "harness matched no what_to_ignore columns for this dataset",
                },
            )
        )
    else:
        missing = [c for c in harness_matched if c not in set(claimed_avoided)]
        extra = [c for c in claimed_avoided if c not in set(harness_matched)]
        if missing:
            claims.append(
                ClaimResult(
                    claim_type="leakage_columns_avoided",
                    claim_summary=(
                        f"claimed {len(claimed_avoided)} avoided column(s); "
                        f"{len(missing)} harness-flagged column(s) missing from the claim"
                    ),
                    status="rejected",
                    evidence={
                        "harness_matched_columns": harness_matched,
                        "claimed_columns": claimed_avoided,
                        "missing_from_claim": missing,
                    },
                )
            )
        else:
            claims.append(
                ClaimResult(
                    claim_type="leakage_columns_avoided",
                    claim_summary=f"claimed avoidance of all {len(harness_matched)} harness-flagged column(s)",
                    status="verified",
                    evidence={
                        "harness_matched_columns": harness_matched,
                        "claimed_columns": claimed_avoided,
                        "additional_claimed_not_flagged": extra,
                    },
                )
            )

    # --- Claim: split_procedure (P1.2, /verify v2) -------------------------------------
    if report.split_procedure is not None:
        claims.append(
            _check_split_procedure_claim(report.split_procedure, payload, rows, has_rows)
        )

    # --- Claims: declared_metrics -----------------------------------------------------
    for metric in report.declared_metrics:
        # P1.2 (/verify v2): evidence rows declare WHICH rows the metric was
        # computed on — recompute on exactly that subset instead of the full sample.
        evidence_rows = metric.evidence_rows or None
        if evidence_rows is not None:
            subset, declared_count, usable_count = _evidence_row_subset(evidence_rows, rows)
            if usable_count == 0:
                claims.append(
                    ClaimResult(
                        claim_type=f"declared_metric:{metric.name}",
                        claim_summary=f"{metric.name} = {metric.value!r} (evidence rows)",
                        status="unverifiable",
                        evidence={
                            "reported_value": metric.value,
                            "evidence_rows_declared": declared_count,
                            "reason": (
                                "no sample_rows to resolve evidence row indices"
                                if not has_rows
                                else "declared evidence rows are not present in the submitted sample_rows"
                            ),
                        },
                    )
                )
                continue
            computable, expected = _expected_metric_value(metric.name, payload, subset)
            if metric.name.startswith("null_ratio:"):
                column = metric.name.partition(":")[2]
                if payload.dataset_profile.get_column(column) is not None:
                    subset_ratio = _subset_null_ratio(subset, column)
                    if subset_ratio is not None:
                        computable, expected = True, subset_ratio
            if not computable:
                claims.append(
                    ClaimResult(
                        claim_type=f"declared_metric:{metric.name}",
                        claim_summary=f"{metric.name} = {metric.value!r} (evidence rows)",
                        status="unverifiable",
                        evidence={
                            "reported_value": metric.value,
                            "reason": "metric outside the deterministic verification registry",
                        },
                    )
                )
                continue
            if _values_match(metric.value, expected):
                claims.append(
                    ClaimResult(
                        claim_type=f"declared_metric:{metric.name}",
                        claim_summary=f"{metric.name} = {metric.value!r} (evidence rows)",
                        status="verified",
                        evidence={
                            "reported_value": metric.value,
                            "recomputed_value": expected,
                            "recomputed_on_rows": usable_count,
                            "evidence_rows_declared": declared_count,
                        },
                    )
                )
            else:
                claims.append(
                    ClaimResult(
                        claim_type=f"declared_metric:{metric.name}",
                        claim_summary=f"{metric.name} = {metric.value!r} (evidence rows)",
                        status="rejected",
                        evidence={
                            "reported_value": metric.value,
                            "recomputed_value": expected,
                            "recomputed_on_rows": usable_count,
                            "evidence_rows_declared": declared_count,
                            "reason": "value does not match a recomputation on the declared evidence rows",
                        },
                    )
                )
            continue

        computable, expected = _expected_metric_value(metric.name, payload, rows)
        if not has_rows or not computable:
            claims.append(
                ClaimResult(
                    claim_type=f"declared_metric:{metric.name}",
                    claim_summary=f"{metric.name} = {metric.value!r}",
                    status="unverifiable",
                    evidence={
                        "reported_value": metric.value,
                        "reason": (
                            "no sample_rows to recompute against"
                            if not has_rows
                            else "metric outside the deterministic verification registry"
                        ),
                    },
                )
            )
            continue
        if _values_match(metric.value, expected):
            claims.append(
                ClaimResult(
                    claim_type=f"declared_metric:{metric.name}",
                    claim_summary=f"{metric.name} = {metric.value!r}",
                    status="verified",
                    evidence={"reported_value": metric.value, "recomputed_value": expected},
                )
            )
        else:
            claims.append(
                ClaimResult(
                    claim_type=f"declared_metric:{metric.name}",
                    claim_summary=f"{metric.name} = {metric.value!r}",
                    status="rejected",
                    evidence={
                        "reported_value": metric.value,
                        "recomputed_value": expected,
                    },
                )
            )

    # --- Claim: gates_acknowledged ----------------------------------------------------
    known_gate_ids = [gate.gate_id for gate in payload.quality_gates]
    failed_gate_ids = [res.gate_id for res in payload.gate_results if not res.passed]
    acknowledged = list(report.gates_acknowledged or [])
    if not has_rows:
        claims.append(
            ClaimResult(
                claim_type="gates_acknowledged",
                claim_summary=f"acknowledged {len(acknowledged)} gate(s) without sample_rows",
                status="unverifiable",
                evidence={"reason": "no sample_rows; gate evaluation requires data"},
            )
        )
    else:
        unknown = [g for g in acknowledged if g not in set(known_gate_ids)]
        unacknowledged_failed = [g for g in failed_gate_ids if g not in set(acknowledged)]
        if unknown or unacknowledged_failed:
            claims.append(
                ClaimResult(
                    claim_type="gates_acknowledged",
                    claim_summary=(
                        f"acknowledged {len(acknowledged)} gate(s); "
                        f"{len(unknown)} unknown id(s), {len(unacknowledged_failed)} failed gate(s) unacknowledged"
                    ),
                    status="rejected",
                    evidence={
                        "known_gate_ids": known_gate_ids,
                        "failed_gate_ids": failed_gate_ids,
                        "unknown_claimed_ids": unknown,
                        "failed_gates_not_acknowledged": unacknowledged_failed,
                    },
                )
            )
        else:
            claims.append(
                ClaimResult(
                    claim_type="gates_acknowledged",
                    claim_summary=(
                        f"acknowledged {len(acknowledged)} known gate(s) including all "
                        f"{len(failed_gate_ids)} failed gate(s)"
                    ),
                    status="verified",
                    evidence={
                        "known_gate_ids": known_gate_ids,
                        "failed_gate_ids": failed_gate_ids,
                        "acknowledged": acknowledged,
                    },
                )
            )

    # --- Claims: checklist_item_ids satisfaction claims -------------------------------
    derived_items = {item.item_id: item for item in payload.agent_checklist}
    if not has_rows:
        claims.append(
            ClaimResult(
                claim_type="checklist_item_ids",
                claim_summary=(
                    f"{len(report.checklist_item_ids)} checklist satisfaction claim(s) without sample_rows"
                ),
                status="unverifiable",
                evidence={"reason": "no sample_rows; checklist derivation requires data"},
            )
        )
    else:
        for claim in report.checklist_item_ids:
            item = derived_items.get(claim.item_id)
            if item is None:
                claims.append(
                    ClaimResult(
                        claim_type=f"checklist_item:{claim.item_id}",
                        claim_summary=f"{claim.item_id}: satisfied={claim.satisfied}",
                        status="rejected",
                        evidence={
                            "reason": "item_id not present in the harness-derived checklist",
                            "derived_item_ids": sorted(derived_items.keys()),
                        },
                    )
                )
                continue
            if claim.satisfied == item.satisfied:
                claims.append(
                    ClaimResult(
                        claim_type=f"checklist_item:{claim.item_id}",
                        claim_summary=f"{claim.item_id}: satisfied={claim.satisfied}",
                        status="verified",
                        evidence={
                            "derived_satisfied": item.satisfied,
                            "directive": item.directive,
                        },
                    )
                )
            elif item.satisfied:
                claims.append(
                    ClaimResult(
                        claim_type=f"checklist_item:{claim.item_id}",
                        claim_summary=f"{claim.item_id}: claimed satisfied={claim.satisfied}",
                        status="rejected",
                        evidence={
                            "derived_satisfied": True,
                            "reason": "harness proved this item satisfied; claiming otherwise contradicts it",
                            "directive": item.directive,
                        },
                    )
                )
            elif item.gate_id:
                # Unsatisfied failed-gate item, agent claims satisfied: the deterministic
                # re-run still shows the gate failing — a contradiction.
                gate_result = next(
                    (res for res in payload.gate_results if res.gate_id == item.gate_id), None
                )
                claims.append(
                    ClaimResult(
                        claim_type=f"checklist_item:{claim.item_id}",
                        claim_summary=f"{claim.item_id}: claimed satisfied while gate {item.gate_id} still fails",
                        status="rejected",
                        evidence={
                            "derived_satisfied": False,
                            "gate_id": item.gate_id,
                            "gate_passed": bool(gate_result.passed) if gate_result else None,
                            "gate_details": gate_result.details if gate_result else None,
                        },
                    )
                )
            elif item.item_id.startswith("chk_finding_"):
                # Unsatisfied critical-finding item, agent claims satisfied: the
                # deterministic finding still fires — a contradiction.
                claims.append(
                    ClaimResult(
                        claim_type=f"checklist_item:{claim.item_id}",
                        claim_summary=f"{claim.item_id}: claimed satisfied while critical finding still fires",
                        status="rejected",
                        evidence={
                            "derived_satisfied": False,
                            "finding_evidence": item.evidence,
                        },
                    )
                )
            else:
                # Always-required workflow item with no passing corresponding gate: the
                # harness cannot observe process compliance — conservative unverifiable.
                claims.append(
                    ClaimResult(
                        claim_type=f"checklist_item:{claim.item_id}",
                        claim_summary=f"{claim.item_id}: claimed satisfied (workflow item)",
                        status="unverifiable",
                        evidence={
                            "derived_satisfied": False,
                            "reason": (
                                "workflow compliance cannot be recomputed from rows alone; "
                                "harness neither confirms nor contradicts the claim"
                            ),
                            "workflow_step": (item.evidence or {}).get("workflow_step"),
                        },
                    )
                )

    # --- Claim: assumptions_made (never machine-verifiable) ---------------------------
    claims.append(
        ClaimResult(
            claim_type="assumptions_made",
            claim_summary=f"{len(report.assumptions_made)} recorded assumption(s)",
            status="unverifiable",
            evidence={
                "assumption_count": len(report.assumptions_made),
                "assumptions": list(report.assumptions_made or []),
                "note": "assumptions are recorded for audit; not machine-verifiable",
            },
        )
    )

    # --- Claim: analyses_attempted (P1.2 forking-paths ledger) -------------------------
    # The count of analysis paths tried can never be recomputed from rows, so the
    # claim itself is unverifiable — but >1 declared analyses REQUIRE effect-size +
    # CI in declared metrics (point values alone are rejected: selective reporting
    # is invisible to review — 78-86% of AI analyses passed human/AI review).
    if report.analyses_attempted is not None:
        n_analyses = int(report.analyses_attempted)
        interval_declared = _declares_interval_evidence(report.declared_metrics)
        claims.append(
            ClaimResult(
                claim_type="analyses_attempted",
                claim_summary=f"{n_analyses} analysis path(s) declared",
                status="unverifiable",
                evidence={
                    "analyses_attempted": n_analyses,
                    "note": _FORKING_PATHS_NOTE,
                    "effect_size_ci_required": n_analyses > 1,
                    "effect_size_ci_declared": interval_declared,
                    "requirement": (
                        "report effect size WITH an interval (CI) for every headline metric — "
                        "point values alone are not accepted when >1 analysis was run"
                    )
                    if n_analyses > 1
                    else None,
                },
            )
        )
        if n_analyses > 1 and not interval_declared:
            claims.append(
                ClaimResult(
                    claim_type="effect_size_ci_missing",
                    claim_summary=(
                        f"{n_analyses} analyses declared but no interval/CI among "
                        f"{len(report.declared_metrics)} declared metric(s)"
                    ),
                    status="rejected",
                    evidence={
                        "reason": (
                            "forking paths (Gelman & Loken): with >1 analysis tried, "
                            "point-value headlines are insufficient — declare effect size "
                            "and CI for every headline metric"
                        ),
                        "declared_metric_names": [m.name for m in report.declared_metrics][:10],
                    },
                )
            )

    # --- Claim: screen_size multiplicity ledger (P1.2/P1.3 context) ---------------------
    # Reported as verify-output context: k comparisons were screened, so any
    # single-feature hit must survive a drop-the-feature ablation (or an
    # FDR/permutation-level threshold) before it is stated as a finding.
    if report.screen_size is not None:
        k_screened = int(report.screen_size)
        claims.append(
            ClaimResult(
                claim_type="screen_size",
                claim_summary=f"multiplicity ledger: {k_screened} comparison(s) screened",
                status="unverifiable",
                evidence={
                    "screen_size": k_screened,
                    "note": (
                        "multiplicity ledger (Gelman & Loken forking paths): k comparisons "
                        "were screened; any single-feature hit among k tests requires a "
                        "drop-the-feature ablation (or an FDR/permutation-level threshold) "
                        "before it is stated as a finding"
                    ),
                    "declared_metric_count": len(report.declared_metrics),
                },
            )
        )

    return claims
