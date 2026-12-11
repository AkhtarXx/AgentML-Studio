"""studio/explain.py — why did the number change: cross-version explanations.

Expert panel consensus item #3: every ingredient existed in isolation (the
shift/drift engines, per-column drift evidence, the lineage gate/findings
diffs, the per-version cached harness runs) but nothing composed them into a
cross-version explanation. ``explain(name, from_version, to_version)``
composes the stored facts of two versions into one deterministic record:

* row/column deltas (registry counts of both versions),
* schema deltas (renamed-away/dropped/new columns, type changes) and
  per-column drift distances (``compare_versions`` failing checks with the
  DEFAULT policy — the same engine ``save_version`` auto-runs),
* flipped gates and added/removed findings (``lineage.gate_diff`` /
  ``lineage.findings_diff`` of the two versions' sqlite-cached harness runs).

DETERMINISTIC FACTS ONLY — NEVER CAUSAL LANGUAGE. The report states WHAT
changed and what the recomputed distances/findings are; it never says WHY
("because", "due to", "caused"). Causal attribution from a diff is narrative,
not evidence, and this output is meant to be diffed and archived:
``render_markdown`` is byte-identical for the same stored state (sorted
iteration, no timestamps), like the run cards.

Honest scope, documented per section:

* ``drift`` excludes the ``pk_uniqueness`` state check: it reports the
  candidate version's own key health, not a delta between the two versions
  (a panel-style entity key that repeats in BOTH versions is not a change).
* gates/findings come from the per-(dataset, version) ``runs`` cache rows;
  when one is missing or stale (engine fingerprint changed), the report says
  so in ``notes`` and the section stays empty — an explanation never
  fabricates a comparison.
* ``--from``/``--to`` may name the SAME version; that pair yields an empty
  explanation (nothing changed between a version and itself).

stdlib + existing platform deps only; no new dependencies.
"""
from __future__ import annotations

from typing import Any

from studio import lineage
from studio.data_quality import DriftPolicy, compare_versions

__all__ = ["explain", "render_markdown"]

#: Drift check kinds that describe version STATE (not a delta between the two
#: versions) and are therefore excluded from the explanation's drift section.
_STATE_CHECK_KINDS = frozenset({"pk_uniqueness"})


def _resolve_version(lake: Any, name: str, version: Any) -> int:
    try:
        version = int(version)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"version must be an int or None, got {version!r}") from exc
    if version < 1 or not lake._version_exists(name, version):
        raise ValueError(
            f"dataset {name!r} has no version {version} "
            f"(available: {lake._available_versions(name)})"
        )
    return version


def _schema_delta(failed_checks: list[dict[str, Any]]) -> dict[str, Any]:
    """Schema facts from the failing contract checks: dropped/new columns + type changes."""
    removed: list[str] = []
    added: list[str] = []
    type_changes: list[dict[str, Any]] = []
    for check in failed_checks:
        kind = check.get("details")
        columns = [str(column) for column in check.get("affected_columns") or []]
        evidence = check.get("evidence") or {}
        if kind in {"missing_column", "ambiguous_alias"}:
            removed.extend(columns)
        elif kind == "new_column":
            added.extend(columns)
        elif kind == "type":
            type_changes.append(
                {
                    "column": columns[0] if columns else "",
                    "from_dtype": evidence.get("reference"),
                    "to_dtype": evidence.get("candidate"),
                }
            )
    return {
        "columns_removed": sorted(set(removed)),
        "columns_added": sorted(set(added)),
        "type_changes": sorted(type_changes, key=lambda item: item["column"]),
    }


def explain(lake: Any, name: str, from_version: int, to_version: int) -> dict[str, Any]:
    """Compose the deterministic what-changed record of two stored versions.

    ``from_version`` is the reference (earlier) version, ``to_version`` the
    candidate (later) one; ``from_version`` must not exceed ``to_version``.
    Raises the lake's own ValueError for unknown datasets/versions.
    """
    name = lake._validate_name(name)
    lake._require_dataset(name)
    from_version = _resolve_version(lake, name, from_version)
    to_version = _resolve_version(lake, name, to_version)
    if from_version > to_version:
        raise ValueError(
            f"from_version {from_version} must not be later than to_version {to_version}"
        )

    from_rows, from_columns = lake._version_row_counts(name, from_version)
    to_rows, to_columns = lake._version_row_counts(name, to_version)

    notes: list[str] = []
    drift: list[dict[str, Any]] = []
    schema = {"columns_removed": [], "columns_added": [], "type_changes": []}
    try:
        report = compare_versions(
            lake, name, reference_version=from_version, candidate_version=to_version,
            policy=DriftPolicy(),
        )
        failed = [check for check in report.get("checks") or [] if not check.get("passed")]
        schema = _schema_delta(failed)
        drift = [
            {
                "column": (check.get("affected_columns") or [""])[0],
                "kind": check.get("details"),
                "severity": check.get("severity"),
                "evidence": dict(check.get("evidence") or {}),
            }
            for check in failed
            if check.get("details") not in _STATE_CHECK_KINDS
        ]
    except ValueError as exc:
        notes.append(f"drift comparison unavailable: {exc}")

    gates: list[dict[str, Any]] = []
    findings: dict[str, list[dict[str, Any]]] = {"added": [], "removed": []}
    run_from = lake._load_run(name, from_version, "all")
    run_to = lake._load_run(name, to_version, "all")
    if run_from is None or run_to is None:
        missing = from_version if run_from is None else to_version
        notes.append(
            f"no cached harness run for version {missing} (never stored, or the engine "
            "fingerprint changed since) — gates/findings sections are empty"
        )
    else:
        gates = lineage.gate_diff(run_from, run_to)
        for change in lineage.findings_diff(run_from, run_to):
            bucket = "added" if change.get("change") == "added" else "removed"
            findings[bucket].append(change)

    return {
        "dataset": name,
        "from_version": from_version,
        "to_version": to_version,
        "rows": {"from": from_rows, "to": to_rows, "delta": to_rows - from_rows},
        "columns": {"from": from_columns, "to": to_columns, "delta": to_columns - from_columns},
        "schema": schema,
        "drift": drift,
        "gates": gates,
        "findings": findings,
        "notes": notes,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render an explanation as deterministic markdown (facts only, no causal language).

    Same stored report -> same bytes: fixed section order, sorted lists, one
    trailing newline. Empty sections are omitted, so a no-change pair renders
    as a header plus a single "no recorded differences" line.
    """
    lines: list[str] = []
    add = lines.append

    add(f"# Explain - {report['dataset']} v{report['from_version']} -> v{report['to_version']}")
    add("")
    rows = report.get("rows") or {}
    columns = report.get("columns") or {}
    schema = report.get("schema") or {}
    findings = report.get("findings") or {}
    schema_changed = bool(
        schema.get("columns_removed") or schema.get("columns_added") or schema.get("type_changes")
    )
    changed = bool(
        rows.get("delta")
        or columns.get("delta")
        or schema_changed
        or report.get("drift")
        or report.get("gates")
        or findings.get("added")
        or findings.get("removed")
    )
    add(f"- rows: {rows.get('from')} -> {rows.get('to')} (delta {rows.get('delta', 0):+d})")
    add(f"- columns: {columns.get('from')} -> {columns.get('to')} (delta {columns.get('delta', 0):+d})")
    if not changed:
        add("")
        add("no recorded differences between the two versions")
        add("")
        return "\n".join(lines) + "\n"

    if schema_changed:
        add("")
        add("## Schema")
        if schema.get("columns_removed"):
            add(f"- columns only in v{report['from_version']}: {', '.join(schema['columns_removed'])}")
        if schema.get("columns_added"):
            add(f"- columns only in v{report['to_version']}: {', '.join(schema['columns_added'])}")
        for item in schema.get("type_changes") or []:
            add(
                f"- {item['column']}: dtype {item['from_dtype']} -> {item['to_dtype']}"
            )

    if report.get("drift"):
        add("")
        add("## Per-column drift (failing checks)")
        for item in report["drift"]:
            evidence = item.get("evidence") or {}
            distance = evidence.get("distance")
            if distance is not None:
                add(
                    f"- {item['column']}: {item['kind']} distance {distance} "
                    f"(threshold {evidence.get('threshold')}) [{item['severity']}]"
                )
            else:
                details = ", ".join(
                    f"{key}={value}" for key, value in sorted(evidence.items())
                )
                add(f"- {item['column']}: {item['kind']} [{item['severity']}] {details}")

    if report.get("gates"):
        add("")
        add(f"## Gates flipped ({len(report['gates'])})")
        for item in report["gates"]:
            add(
                f"- {item.get('gate_id')}: {item.get('before_passed')} -> "
                f"{item.get('after_passed')} [{item.get('severity')}]"
            )

    if findings.get("added") or findings.get("removed"):
        add("")
        add("## Findings")
        for item in findings.get("added") or []:
            add(f"- added: {item.get('finding_id')} [{item.get('severity')}]")
        for item in findings.get("removed") or []:
            add(f"- removed: {item.get('finding_id')} [{item.get('severity')}]")

    if report.get("notes"):
        add("")
        add("## Notes")
        for note in report["notes"]:
            add(f"- {note}")

    add("")
    return "\n".join(lines) + "\n"
