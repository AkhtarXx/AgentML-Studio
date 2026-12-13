"""Versioned schema references and deterministic drift reports."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterable, Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.models import (
    AgentHarnessPayload,
    DatasetProfile,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from libs.harness_core.profiler import parse_dirty_numeric, profile_tabular_data
from studio.datalake import DataLake
from studio.exporters import export_odcs, export_openlineage_assertions
from studio.lineage import StreamingContentHash


class ColumnPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    aliases: list[str] = Field(default_factory=list)
    role: Literal["feature", "target", "entity", "time", "ignore"] | None = None
    unit: str | None = None
    required: bool = True


class DriftPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    columns: dict[str, ColumnPolicy] = Field(default_factory=dict)
    missing_delta: float = Field(default=0.15, ge=0, le=1)
    distribution_distance: float = Field(default=0.25, ge=0, le=1)


def _role(profile, column) -> str | None:
    if profile.metadata.get("resolved_target") == column.name:
        return "target"
    if "temporal" in column.semantic_tags or column.dtype == "datetime":
        return "time"
    if "identifier" in column.semantic_tags or column.dtype == "identifier":
        return "entity"
    return None


def _cdf_at(numbers, anchors):
    if not numbers:
        return []
    return [sum(value <= point for value in numbers) / len(numbers) for point in anchors]


def pk_duplicate_findings(
    profile: DatasetProfile, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """PK continuity (Wave 1): duplicated values in identifier/entity-role columns.

    The profiler tags entity columns (``dtype == "identifier"`` or the
    ``identifier`` semantic tag); a primary-key value appearing more than once
    in ONE version breaks the row identity that joins, splits and
    later-version reconciliation rely on. Before this check no uniqueness gate
    existed anywhere in the platform (expert review R5: "no PK-continuity check
    exists anywhere"; only prose advice in ecommerce/orchestrator checklists).

    Returns one record per affected column, sorted by column name:
    ``{"kind": "pk_uniqueness", "column": ..., "severity": "warning",
    "duplicate_values": <distinct duplicated values>, "affected_rows": <rows
    sharing a duplicated value>}`` — a finding names the column and the
    duplicate count. ``warning`` severity, never a blocker: a repeating entity
    key is legitimate in panel data (rows per entity > 1 is exactly what
    ``detect_entity_panel_columns`` looks for), so the finding is recorded as
    a fact for the reviewer, not an enforced constraint.

    KC12b second wall: this one-shot form materializes whatever it is given
    (the v1 save-receipt pass called it with ``get_snapshot_rows`` — the
    FULL version as dicts, ~3.9 KB/row, 45.84M rows ≈ 178 GB, which
    OOM-killed the Colab run at exit 137 after write/scan/harness/run-card
    had all completed; the 10M rung passed only because 39 GB fit in the
    51 GB VM). It is now a thin wrapper over the streamed form below — one
    code path, so the two cannot diverge.
    """
    return pk_duplicate_findings_streamed(profile, lambda: [rows])


def pk_duplicate_findings_streamed(
    profile: DatasetProfile,
    snapshot_chunk_source: Callable[[], Iterable[list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Streaming form of :func:`pk_duplicate_findings` (KC12b second wall).

    ``snapshot_chunk_source`` is a zero-arg callable returning a FRESH
    iterator of the version's snapshot-row chunks
    (``DataLake._iter_snapshot_row_chunks`` — the raw-snapshot sibling of
    FIX-10's ``_iter_version_row_chunks``; empty cell -> None, same
    skip rules). It is invoked once PER identifier column: each column's
    duplicate Counter is built transiently and released before the next
    column streams again. That is deliberate — a one-pass fold over all
    identifier columns would hold every column's distinct-value Counter at
    once, which at the pinned wall (Criteo 45.84M rows, ~26 profiler-tagged
    identifier columns) is the same class of blow-up this fix removes. The
    Counter is the check's own distinct-bounded state; the rows never
    materialize.

    Byte-identical to the one-shot by construction: each column folds the
    same rows in the same order into the same Counter, chunk boundaries
    never enter the counts, and findings are still emitted in sorted-column
    order with the same evidence.
    """
    findings: list[dict[str, Any]] = []
    for column in sorted(profile.columns, key=lambda item: item.name):
        if column.dtype != "identifier" and "identifier" not in column.semantic_tags:
            continue
        counts: Counter[Any] = Counter()
        for chunk in snapshot_chunk_source():
            for row in chunk:
                value = row.get(column.name)
                if value is None or value == "":
                    continue
                counts[value] += 1
        duplicated = {value: count for value, count in counts.items() if count > 1}
        if duplicated:
            findings.append(
                {
                    "kind": "pk_uniqueness",
                    "column": column.name,
                    "severity": "warning",
                    "duplicate_values": len(duplicated),
                    "affected_rows": sum(duplicated.values()),
                }
            )
    return findings


def compare_versions(
    lake: DataLake, dataset: str, *, reference_version: int, candidate_version: int,
    policy: DriftPolicy, candidate_policy: DriftPolicy | None = None,
) -> dict:
    """Replay a comparison from versioned data and an explicit reference policy.

    KC12b second wall — the v2+ half FIX-10 disclosed as its known
    remaining wall (wave 7): this engine materialized BOTH versions via
    ``lake.get_snapshot_rows`` — at the pinned Colab wall that is two full
    read-backs of 45.84M rows as Python dicts (~3.9 KB/row ≈ 2 × 178 GB),
    an OOM the save path's try/except can never catch (KC12b v2 measured
    the sibling v1 PK pass dying at exit 137 only AFTER write, scan,
    harness and run card had all completed; the 10M rung had passed because
    39 GB happened to FIT in the 51 GB VM, not because the pass was flat).
    Both versions now STREAM through ``_iter_snapshot_row_chunks``
    (FIX-10's 10k-row chunking, raw-snapshot semantics): counts stay
    registry-sourced, and each column's checks re-stream the versions once,
    holding only that column's own accumulators — the same Counter/parsed-
    value state the checks consumed when the rows were materialized, so
    every finding is byte-identical (pinned by tests at several chunk
    sizes).

    Honest bound, disclosed: the per-version PROFILES come from the lake's
    bounded strided analysis sample (``_snapshot_analysis_sample`` — the
    same input ``_store_version`` itself profiles a version from; the
    profiler's contract is a row list, so the bounded input is the
    platform's own analysis-sample discipline). Within
    ``ANALYSIS_SAMPLE_ROWS`` the sample IS the full snapshot, so profiles
    — and every finding derived from them — are byte-identical to the
    full-read path; above it, dtype/null_ratio/role findings are
    sample-based like every other profile the platform keeps. The
    full-fidelity flip of this arithmetic to DuckDB/Snowflake is P3's
    move, deliberately out of scope here.
    """

    def stream(version: int) -> Iterator[dict[str, Any]]:
        for chunk in lake._iter_snapshot_row_chunks(dataset, version):
            yield from chunk

    def validated_count(version: int) -> int:
        version = lake._require_stored_version(dataset, version)
        row_count, _ = lake._version_row_counts(dataset, version)
        return row_count

    # Same validation precedence as the old loads: the dataset first, then
    # each version, then the empty-snapshot refusal.
    lake.latest_version(dataset)
    reference_count = validated_count(reference_version)
    candidate_count = validated_count(candidate_version)
    if not reference_count or not candidate_count:
        raise ValueError("drift comparison requires two nonempty snapshots")
    reference_profile = profile_tabular_data(
        dataset, lake._snapshot_analysis_sample(dataset, reference_version)
    )
    candidate_profile = profile_tabular_data(
        dataset, lake._snapshot_analysis_sample(dataset, candidate_version)
    )
    candidate_columns = {column.name: column for column in candidate_profile.columns}
    if unknown := set(policy.columns).difference(reference_profile.column_names):
        raise ValueError(f"policy refers to unknown reference columns: {sorted(unknown)}")
    all_aliases = [alias for item in policy.columns.values() for alias in item.aliases]
    if len(set(all_aliases)) != len(all_aliases) or set(all_aliases).intersection(reference_profile.column_names):
        raise ValueError("aliases must map to exactly one reference column")
    if candidate_policy and (unknown := set(candidate_policy.columns).difference(candidate_columns)):
        raise ValueError(f"candidate policy refers to unknown columns: {sorted(unknown)}")
    gates, results, dictionary = [], [], []

    def check(column, kind, passed, severity, evidence):
        gate_id = f"reference_{kind}_{len(gates)}"
        gates.append(QualityGate(
            gate_id=gate_id, name=kind, severity=severity, check_description="Compare against saved reference",
            validation_logic=kind, remediation="Review the versioned schema and reference evidence.",
        ))
        results.append(GateCheckResult(
            gate_id=gate_id, passed=passed, severity=severity, details=kind,
            affected_columns=[column], evidence=evidence,
        ))

    def column_state(
        version: int, column: str, *, numeric: bool, categorical: bool
    ) -> tuple[Counter, Counter, list]:
        """One streamed pass over one version building ONE column's accumulators.

        The exact state the checks below consumed when both versions were
        materialized: the join/non-empty Counter, the categorical Counter
        (None skipped, ``""`` kept) and the parsed numeric values in row
        order. Fusing the per-check scans means each version's CSV is
        re-parsed once per column, not once per check; the accumulators are
        released when the column's checks are done.
        """
        keys: Counter[Any] = Counter()
        values: Counter[Any] = Counter()
        numbers: list[float] = []
        for row in stream(version):
            value = row.get(column)
            if value is None:
                continue
            if categorical:
                values[value] += 1
            if numeric and (parsed := parse_dirty_numeric(value)) is not None:
                numbers.append(parsed)
            if value != "":
                keys[value] += 1
        return keys, values, numbers

    matched = set()
    for base in reference_profile.columns:
        spec = policy.columns.get(base.name) or ColumnPolicy()
        names = [name for name in (base.name, *spec.aliases) if name in candidate_columns]
        role = spec.role or _role(reference_profile, base)
        dictionary.append({
            "column": base.name, "role": role, "unit": spec.unit, "dtype": base.dtype,
            "role_source": "operator" if spec.role else "profiler" if role else "unresolved",
            "candidate_columns": names, "semantic_tags": base.semantic_tags,
        })
        matched.update(names)
        if len(names) != 1:
            if names or spec.required:
                check(base.name, "ambiguous_alias" if names else "missing_column", False, "blocker", {"matches": names})
            continue
        name = names[0]
        other = candidate_columns[name]
        if base.dtype != other.dtype:
            check(name, "type", False, "blocker", {"reference": base.dtype, "candidate": other.dtype})
        other_spec = candidate_policy.columns.get(name) if candidate_policy else None
        for field in ("role", "unit"):
            declared = getattr(spec, field)
            observed = getattr(other_spec, field) if other_spec else None
            if declared and observed and declared != observed:
                check(name, field, False, "blocker", {"reference": declared, "candidate": observed})
        if role == "target" and other_spec is None:
            other_role = _role(candidate_profile, other)
            if other_role and other_role != role:
                check(name, "role", False, "blocker", {"reference": role, "candidate": other_role})
        delta = other.null_ratio - base.null_ratio
        check(name, "missingness", abs(delta) <= policy.missing_delta, "warning", {
            "delta": delta, "threshold": policy.missing_delta,
            "reference_count": reference_count, "candidate_count": candidate_count,
        })
        numeric_pair = base.dtype == other.dtype == "numeric"
        categorical_pair = (
            base.dtype == other.dtype
            and base.dtype in {"categorical", "boolean"}
            and role not in {"entity", "ignore"}
        )
        reference_keys, before_values, before_numbers = column_state(
            reference_version, base.name, numeric=numeric_pair, categorical=categorical_pair
        )
        candidate_keys, after_values, after_numbers = column_state(
            candidate_version, name, numeric=numeric_pair, categorical=categorical_pair
        )
        if numeric_pair:
            before = sorted(before_numbers)
            after = after_numbers
            if before and after:
                anchors = sorted({before[round((len(before) - 1) * q)] for q in (0, .1, .25, .5, .75, .9, 1)})
                distance = max(abs(a - b) for a, b in zip(_cdf_at(before, anchors), _cdf_at(after, anchors)))
                check(name, "reference_quantile_cdf", distance <= policy.distribution_distance, "warning", {
                    "distance": distance, "threshold": policy.distribution_distance,
                    "reference_count": len(before), "candidate_count": len(after),
                })
        elif categorical_pair:
            before, after = before_values, after_values
            total_before, total_after = before.total(), after.total()
            if total_before and total_after:
                distance = sum(abs(before[key]/total_before - after[key]/total_after) for key in before.keys() | after.keys()) / 2
                check(name, "category_distribution", distance <= policy.distribution_distance, "warning", {
                    "distance": distance, "threshold": policy.distribution_distance,
                    "reference_count": total_before, "candidate_count": total_after,
                    "new_category_count": len(after.keys() - before.keys()),
                })
        # Join cardinality (Wave 2, R5 item 7): a column UNIQUE in the reference
        # version but DUPLICATED in the candidate is VIOLATED observed uniqueness
        # — the join/groupby key fans out and re-joining the candidate multiplies
        # rows (the r/SQL perennial; ~5% engine-level row inflation). A key that
        # was ALREADY duplicated in the reference is ordinary 1:N fan-out: it
        # stays advisory (the executor's reshape row-count notes own that), and
        # declared-contract uniqueness is deliberately NOT a policy field — the
        # evidence rejected that form; only violated OBSERVED uniqueness fires.
        duplicated = {value: count for value, count in candidate_keys.items() if count > 1}
        if reference_keys and max(reference_keys.values()) == 1 and duplicated:
            check(name, "join_cardinality", False, "warning", {
                "reference_rows": reference_count,
                "reference_distinct": len(reference_keys),
                "candidate_rows": candidate_count,
                "candidate_distinct": len(candidate_keys),
                "duplicated_groups": len(duplicated),
                "affected_rows": sum(duplicated.values()),
                "max_group_size": max(duplicated.values()),
                "fan_out_ratio": round(candidate_count / len(candidate_keys), 4),
            })
    for name in sorted(candidate_columns.keys() - matched):
        check(name, "new_column", False, "info", {})

    # PK continuity (Wave 1): identifier-tagged (entity-role) columns of the
    # CANDIDATE version must stay unique per value; duplicated keys are
    # recorded at warning severity (panel data legitimately repeats entity
    # keys — see pk_duplicate_findings).
    for finding in pk_duplicate_findings_streamed(
        candidate_profile, lambda: lake._iter_snapshot_row_chunks(dataset, candidate_version)
    ):
        check(
            finding["column"],
            "pk_uniqueness",
            False,
            "warning",
            {
                "duplicate_values": finding["duplicate_values"],
                "affected_rows": finding["affected_rows"],
            },
        )

    payload = AgentHarnessPayload(
        industry=IndustryType.GENERAL, sub_domain="reference_drift", dataset_profile=candidate_profile,
        quality_gates=gates, gate_results=results, system_prompt_directive="Review versioned reference drift.",
    )

    def streamed_hash(columns: list[str], version: int) -> str:
        """The one-shot content_hash, fed chunk by chunk (wave-7 primitive)."""
        hasher = StreamingContentHash(columns)
        for chunk in lake._iter_snapshot_row_chunks(dataset, version):
            hasher.update_rows(chunk)
        return hasher.hexdigest()

    return {
        "dataset": dataset, "reference_version": reference_version, "candidate_version": candidate_version,
        "reference_hash": streamed_hash(reference_profile.column_names, reference_version),
        "candidate_hash": streamed_hash(candidate_profile.column_names, candidate_version),
        "threshold_source": "reference policy", "reference_policy": policy.model_dump(mode="json"),
        "candidate_policy": candidate_policy.model_dump(mode="json") if candidate_policy else None,
        "dictionary": dictionary, "checks": [item.model_dump() for item in results],
        "odcs": export_odcs(payload), "openlineage": export_openlineage_assertions(payload),
    }
