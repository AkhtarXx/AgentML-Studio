"""studio/receipts.py — answer receipts: per-response provenance envelopes.

The review panel's #1 consensus (R2 #7, R4 #1; Report 09 F25/F27): every number
the platform hands an agent must carry its receipt — which tool produced it, on
which dataset/version, under which content hash and engine fingerprint, with
which gate state. Every ingredient already existed (``lineage.content_hash``,
version pinning, ``datalake._engine_fingerprint``, the sqlite-cached harness
run, ``verify_report``); this module is the missing uniform envelope plus the
auditor-facing bundle export (R4 #6) built on top of it.

Envelope (ONE per tool response, never per row)::

    {tool, dataset, version, content_hash (prefix), engine_fingerprint
     (prefix), gate_summary (counts by severity), ran_at}

DETERMINISM RULE (locked by tests)
----------------------------------
Stored/replayed artifacts are timestamp-free: ``ran_at`` appears ONLY in the
live MCP response envelope (``include_ran_at=True``). The audit bundle and
every receipt embedded in it are built with ``include_ran_at=False`` and
regenerate byte-identically from the same stored state (the run-card contract,
applied to receipts).

Honest scope
------------
* The envelope describes ONE (dataset, version) — the version the tool
  operated on (explicit ``version`` argument, else the response's version,
  else the latest). Lake-wide inventory tools (``ping``, ``list_datasets``,
  ``list_actions``) carry no envelope: there is no single dataset to describe.
* ``gate_summary`` is counts by severity, NOT gate lists (R4's token-bloat
  mitigation); the failing ids stay available via ``run_harness``.
* ``content_hash`` is recomputed over the version's READ-BACK rows with the
  lineage canonical encoder — the hash of what is STORED. It equals the
  producing entry's ``content_hash_out`` whenever the CSV roundtrip is
  lossless (the documented ``verify_data_integrity`` caveat applies).
* ``verify_receipt`` recomputes receipt fields against stored state and
  reports mismatches as ``rejected`` with problems — the ``verify_report``
  backstop stays authoritative for the NUMBERS themselves; a matching
  receipt proves provenance, not truth.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any

from studio import lineage

__all__ = [
    "BUNDLE_DISCLAIMER",
    "RECEIPT_TOOLS",
    "attach_receipt",
    "build_audit_bundle",
    "build_receipt",
    "export_audit_bundle",
    "full_content_hash",
    "gate_summary",
    "render_bundle_markdown",
    "verify_receipt",
]

#: Envelope field order (informational; JSON object key order is preserved).
RECEIPT_FIELDS = (
    "tool",
    "dataset",
    "version",
    "content_hash",
    "engine_fingerprint",
    "gate_summary",
    "ran_at",
)

#: Hex chars kept for the compact envelope (full values stay in stored artifacts).
_PREFIX = 12

#: Minimum prefix length a CLAIMED hash/fingerprint must have to be checkable.
_MIN_CLAIMED_PREFIX = 8

#: Tools whose responses carry the envelope: every dataset-scoped tool. The
#: lake-wide inventory/liveness tools (ping, list_datasets, list_actions) are
#: deliberately exempt — one envelope describes ONE dataset.
RECEIPT_TOOLS = frozenset(
    {
        "ingest_file",
        "ingest_url",
        "explore_dataset",
        "compare_versions",
        "split_dataset",
        "train_model",
        "query_dataset",
        "get_dictionary",
        "run_harness",
        "suggest_actions",
        "apply_action",
        "get_lineage",
        "make_chart",
        "verify_report",
        "sync_warehouse",
        "ml_test_score",
        "audit_bundle",
        # Wave 2 evals batch: certification pins + certified-answer replay
        "certify_answer",
        "answer_delta",
    }
)

#: Honest positioning (R4 #6): an evidence artifact for auditors, NEVER "audited".
BUNDLE_DISCLAIMER = (
    "Evidence artifact for auditors, assembled by deterministic replay of stored "
    "state. This is NOT an audit opinion and the dataset is NOT 'audited'."
)

# Per-process content-hash memo: (resolved lake root, dataset, version) -> full
# hash. Versions are immutable once stored, so the memo can never go stale; it
# keeps the envelope off the O(dataset) row-read path on every tool call.
_content_hash_memo: dict[tuple[str, str, int], str] = {}


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _engine_fingerprint() -> str:
    from studio.datalake import _engine_fingerprint

    return _engine_fingerprint()


def _resolve_version(lake: Any, dataset: str, version: Any) -> int:
    """Validate/resolve the receipt's version the way run_harness does."""
    if version is None:
        return lake.latest_version(dataset)
    try:
        version = int(version)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"version must be an int or None, got {version!r}") from exc
    if version < 1 or not lake._version_exists(dataset, version):
        raise ValueError(
            f"dataset {dataset!r} has no version {version} "
            f"(available: {lake._available_versions(dataset)})"
        )
    return version


def full_content_hash(lake: Any, dataset: str, version: int) -> str:
    """Full lineage-canonical content hash of a stored version's read-back rows."""
    key = (str(Path(lake.root).resolve()), str(dataset), int(version))
    cached = _content_hash_memo.get(key)
    if cached is not None:
        return cached
    rows = lake.get_rows(dataset, version)
    columns = list(rows[0]) if rows else []
    digest = lineage.content_hash(rows, columns)
    _content_hash_memo[key] = digest
    return digest


def gate_summary(lake: Any, dataset: str, version: int) -> dict[str, Any]:
    """Gate counts by severity from the sqlite-cached harness run (no recompute).

    A missing/stale runs row is REPORTED, never fabricated.
    """
    run = lake._load_run(dataset, version, "all")
    if run is None:
        return {
            "passed": None,
            "failed_by_severity": {},
            "note": "no cached harness run for this version; call run_harness",
        }
    gates = [gate for gate in run.get("gates") or [] if isinstance(gate, dict)]
    failed: dict[str, int] = {}
    for gate in gates:
        if not gate.get("passed"):
            severity = str(gate.get("severity") or "unspecified")
            failed[severity] = failed.get(severity, 0) + 1
    return {
        "passed": sum(1 for gate in gates if gate.get("passed")),
        "failed_by_severity": dict(sorted(failed.items())),
    }


def build_receipt(
    lake: Any,
    tool: str,
    dataset: str,
    version: Any = None,
    *,
    include_ran_at: bool = True,
) -> dict[str, Any]:
    """The provenance envelope for one (tool, dataset, version).

    ``include_ran_at=False`` for every STORED artifact (audit bundle); the
    live MCP envelope is the only place ``ran_at`` may appear.
    """
    dataset = lake._validate_name(dataset)
    lake._require_dataset(dataset)
    version = _resolve_version(lake, dataset, version)
    receipt: dict[str, Any] = {
        "tool": str(tool),
        "dataset": dataset,
        "version": version,
        "content_hash": full_content_hash(lake, dataset, version)[:_PREFIX],
        "engine_fingerprint": _engine_fingerprint()[:_PREFIX],
        "gate_summary": gate_summary(lake, dataset, version),
    }
    if include_ran_at:
        receipt["ran_at"] = _utc_now_iso()
    return receipt


def attach_receipt(lake: Any, tool: str, arguments: dict[str, Any], result: Any) -> Any:
    """Attach ONE receipt envelope to a dataset-scoped tool response.

    Single choke point for the MCP ``tools/call`` boundary: dict results gain a
    ``receipt`` first key (first so response truncation can never cut it off);
    list results from dataset-scoped tools (``get_lineage``,
    ``suggest_actions``) are wrapped as ``{"receipt": ..., "items": [...]}`` —
    one envelope per response, never per row. Inventory/liveness tools and
    non-dataset results pass through untouched. A receipt computation failure
    degrades to a note instead of failing the tool.
    """
    if tool not in RECEIPT_TOOLS:
        return result
    dataset = arguments.get("name")
    if not isinstance(dataset, str) or not dataset.strip():
        if isinstance(result, dict):
            dataset = result.get("dataset") or result.get("name")
        if not isinstance(dataset, str) or not dataset.strip():
            return result
    version = arguments.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        version = None
    if version is None and isinstance(result, dict):
        for key in ("version", "latest_version"):
            value = result.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                version = value
                break
    try:
        receipt = build_receipt(lake, tool, dataset, version)
    except Exception as exc:  # noqa: BLE001 — an envelope bug must not kill the tool
        receipt = {"tool": str(tool), "note": f"receipt unavailable: {type(exc).__name__}: {exc}"}
    if isinstance(result, dict):
        if "receipt" in result:  # never clobber a tool's own receipt
            return result
        return {"receipt": receipt, **result}
    if isinstance(result, list):
        return {"receipt": receipt, "items": result}
    return result


def _prefix_matches(claimed: Any, actual: str) -> bool:
    """A claimed hash/fingerprint verifies when it is a prefix of the actual."""
    return (
        isinstance(claimed, str)
        and len(claimed.strip()) >= _MIN_CLAIMED_PREFIX
        and actual.lower().startswith(claimed.strip().lower())
    )


def verify_receipt(lake: Any, receipt: Any) -> dict[str, Any]:
    """Recompute a receipt against stored state: ``verified`` or ``rejected``.

    A fabricated or mismatched receipt (wrong dataset, unknown version, stale
    hash, foreign engine fingerprint, drifted gate summary) is rejected with
    per-field problems and the recomputed truth. ``ran_at`` is ignored: it is
    live-response metadata a stored receipt never carries. Provenance only —
    the numbers themselves remain ``verify_report``'s jurisdiction.
    """
    problems: list[str] = []
    recomputed: dict[str, Any] = {}
    if not isinstance(receipt, dict):
        return {
            "status": "rejected",
            "problems": [f"receipt must be an object, got {type(receipt).__name__}"],
            "recomputed": recomputed,
        }
    dataset = receipt.get("dataset")
    if not isinstance(dataset, str) or not dataset.strip():
        problems.append("receipt.dataset is missing or not a string")
    else:
        try:
            dataset = lake._validate_name(dataset)
            lake._require_dataset(dataset)
        except ValueError as exc:
            problems.append(f"dataset: {exc}")
        else:
            try:
                version = _resolve_version(lake, dataset, receipt.get("version"))
            except ValueError as exc:
                problems.append(f"version: {exc}")
            else:
                recomputed["dataset"] = dataset
                recomputed["version"] = version
                actual_hash = full_content_hash(lake, dataset, version)
                recomputed["content_hash"] = actual_hash[:_PREFIX]
                recomputed["engine_fingerprint"] = _engine_fingerprint()[:_PREFIX]
                recomputed["gate_summary"] = gate_summary(lake, dataset, version)
                if not _prefix_matches(receipt.get("content_hash"), actual_hash):
                    problems.append(
                        f"content_hash: claimed {receipt.get('content_hash')!r} does not "
                        f"match the stored version's hash {actual_hash[:_PREFIX]!r}"
                    )
                if not _prefix_matches(receipt.get("engine_fingerprint"), _engine_fingerprint()):
                    problems.append(
                        f"engine_fingerprint: claimed {receipt.get('engine_fingerprint')!r} does "
                        f"not match this engine's fingerprint "
                        f"{_engine_fingerprint()[:_PREFIX]!r}"
                    )
                claimed_gates = receipt.get("gate_summary")
                if isinstance(claimed_gates, dict) and "passed" in claimed_gates:
                    if claimed_gates.get("passed") != recomputed["gate_summary"].get("passed"):
                        problems.append(
                            f"gate_summary: claimed passed={claimed_gates.get('passed')!r}, "
                            f"stored run says {recomputed['gate_summary'].get('passed')!r}"
                        )
    return {
        "status": "rejected" if problems else "verified",
        "problems": problems,
        "recomputed": recomputed,
    }


# ---------------------------------------------------------------------------
# Finance auditor bundle export (R4 #6): one replayable evidence artifact
# ---------------------------------------------------------------------------


def _bundle_receipt(lake: Any, dataset: str, version: int) -> dict[str, Any]:
    """Stored-artifact receipt (timestamp-free) for the bundle's provenance."""
    return build_receipt(lake, "audit_bundle", dataset, version, include_ran_at=False)


def _dumps(value: Any) -> str:
    """Deterministic JSON text (the run-card serialization contract)."""
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n"


def _failing_gates(lake: Any, dataset: str, version: int) -> list[dict[str, Any]]:
    run = lake._load_run(dataset, version, "all") or {}
    failures = []
    for gate in run.get("gates") or []:
        if isinstance(gate, dict) and gate.get("passed") is False:
            failures.append(
                {
                    "gate_id": gate.get("gate_id"),
                    "severity": gate.get("severity"),
                    "details": str(gate.get("details") or "")[:300],
                    "affected_columns": list(gate.get("affected_columns") or [])[:12],
                    "evidence": gate.get("evidence") or {},
                }
            )
    failures.sort(key=lambda item: str(item.get("gate_id")))
    return failures


def _bundle_findings(lake: Any, dataset: str, version: int) -> list[dict[str, Any]]:
    run = lake._load_run(dataset, version, "all") or {}
    rank = {"critical": 0, "warning": 1, "insight": 2, "info": 3}
    findings = [
        {
            "finding_id": finding.get("finding_id"),
            "severity": finding.get("severity"),
            "title": finding.get("title"),
            "metric_name": finding.get("metric_name"),
            "metric_value": finding.get("metric_value"),
        }
        for finding in run.get("findings") or []
        if isinstance(finding, dict)
    ]
    findings.sort(key=lambda item: (rank.get(item.get("severity"), 99), str(item.get("finding_id"))))
    return findings


def _bundle_verify(lake: Any, dataset: str, version: int, row_count: int, column_count: int) -> dict[str, Any]:
    """Recompute the bundle's headline numbers through the /verify machinery.

    Every number the bundle states is re-derived by the same deterministic
    cross-check ``verify_report`` uses, so the auditor can replay the claims.
    """
    from services.orchestrator_service.orchestrator import HarnessOrchestrator
    from services.orchestrator_service.verification import (
        AgentReport,
        DeclaredMetric,
        VerifyAgentReportRequest,
    )

    industry = (lake._load_run(dataset, version, "all") or {}).get("industry") or "general"
    request = VerifyAgentReportRequest(
        industry=str(industry),
        dataset_name=dataset,
        sample_rows=lake.get_rows(dataset, version),
        agent_report=AgentReport(
            declared_metrics=[
                DeclaredMetric(name="row_count", value=row_count),
                DeclaredMetric(name="column_count", value=column_count),
            ]
        ),
    )
    response = HarnessOrchestrator().verify_agent_report(request).model_dump(mode="json")
    return {
        "claims": [
            {
                "claim_type": claim.get("claim_type"),
                "claim_summary": claim.get("claim_summary"),
                "status": claim.get("status"),
                "evidence": claim.get("evidence") or {},
            }
            for claim in response.get("claims") or []
        ],
        "summary": response.get("summary") or {},
    }


def _lineage_reference(lake: Any, dataset: str) -> dict[str, Any]:
    integrity = lake.verify_data_integrity(dataset)
    entries = []
    for entry in lake.get_lineage(dataset):
        record = entry.model_dump()
        entries.append(
            {
                "entry_id": record.get("entry_id"),
                "action_id": record.get("action_id"),
                "blocked": record.get("blocked"),
                "rows_before": record.get("rows_before"),
                "rows_after": record.get("rows_after"),
                "content_hash_out": record.get("content_hash_out"),
            }
        )
    return {"integrity": integrity, "entries": entries}


def build_audit_bundle(lake: Any, name: str, version: Any = None) -> dict[str, Any]:
    """Assemble the auditor bundle from stored state (pure function, no writes).

    Deterministic: sorted keys, no timestamps, receipts without ``ran_at``;
    the same stored state regenerates byte-identical JSON and markdown.
    """
    name = lake._validate_name(name)
    registry = lake._require_dataset(name)
    version = _resolve_version(lake, name, version)
    row_count, column_count = lake._version_row_counts(name, version)
    receipt = _bundle_receipt(lake, name, version)

    def section_receipt() -> dict[str, Any]:
        return dict(receipt)  # one shared provenance envelope per section

    return {
        "artifact_type": "audit_bundle",
        "disclaimer": BUNDLE_DISCLAIMER,
        "dataset": name,
        "version": version,
        "industry": (lake._load_run(name, version, "all") or {}).get("industry")
        or registry.get("industry"),
        "receipt": section_receipt(),
        "data_identity": {
            "receipt": section_receipt(),
            "row_count": row_count,
            "column_count": column_count,
            "content_hash": full_content_hash(lake, name, version),
            "engine_fingerprint": _engine_fingerprint(),
        },
        "flagged_exceptions": {
            "receipt": section_receipt(),
            "gate_failures": _failing_gates(lake, name, version),
        },
        "findings": {
            "receipt": section_receipt(),
            "records": _bundle_findings(lake, name, version),
        },
        "verified_numbers": {
            "receipt": section_receipt(),
            "verify": _bundle_verify(lake, name, version, row_count, column_count),
        },
        "lineage": {
            "receipt": section_receipt(),
            "reference": _lineage_reference(lake, name),
        },
    }


def render_bundle_markdown(bundle: dict[str, Any]) -> str:
    """Render the bundle as deterministic markdown (ends with one newline)."""
    lines: list[str] = []
    add = lines.append
    receipt = bundle.get("receipt") or {}

    add(f"# Audit bundle - {bundle['dataset']} v{bundle['version']}")
    add("")
    add(f"_{bundle['disclaimer']}_")
    add("")
    add("## Provenance receipt")
    add(f"- dataset: `{receipt.get('dataset')}` v{receipt.get('version')}")
    add(f"- content hash: `{receipt.get('content_hash')}` | engine: `{receipt.get('engine_fingerprint')}`")
    gates = receipt.get("gate_summary") or {}
    add(f"- gate summary: passed {gates.get('passed')}, failed by severity {gates.get('failed_by_severity')}")
    add("")

    identity = bundle.get("data_identity") or {}
    add("## Data identity")
    add(f"- rows: {identity.get('row_count')} | columns: {identity.get('column_count')}")
    add(f"- content hash: `{identity.get('content_hash')}`")
    add(f"- engine fingerprint: `{identity.get('engine_fingerprint')}`")
    add("")

    add("## Flagged exceptions (gate failures)")
    failures = (bundle.get("flagged_exceptions") or {}).get("gate_failures") or []
    if failures:
        for failure in failures:
            columns = ", ".join(failure.get("affected_columns") or []) or "-"
            add(
                f"- [{failure.get('severity')}] {failure.get('gate_id')}: "
                f"{failure.get('details')} (columns: {columns})"
            )
    else:
        add("- none")
    add("")

    add("## Findings (severity-ranked)")
    records = (bundle.get("findings") or {}).get("records") or []
    if records:
        for finding in records:
            add(
                f"- [{finding.get('severity')}] {finding.get('title')} "
                f"({finding.get('metric_name')}={finding.get('metric_value')})"
            )
    else:
        add("- none")
    add("")

    add("## Verified numbers (deterministic recomputation)")
    verify = (bundle.get("verified_numbers") or {}).get("verify") or {}
    claims = verify.get("claims") or []
    if claims:
        for claim in claims:
            add(f"- {claim.get('claim_summary')}: {claim.get('status')}")
    else:
        add("- none")
    summary = verify.get("summary") or {}
    if summary:
        add(f"- summary: {json.dumps(summary, sort_keys=True)}")
    add("")

    add("## Lineage chain")
    reference = (bundle.get("lineage") or {}).get("reference") or {}
    integrity = reference.get("integrity") or {}
    add(
        f"- integrity: checked {integrity.get('checked_versions')} version(s), "
        f"data_valid={bool(integrity.get('data_valid'))}"
    )
    problems = integrity.get("problems") or []
    if problems:
        for problem in problems:
            add(f"  - problem: {json.dumps(problem, sort_keys=True, default=str)}")
    entries = reference.get("entries") or []
    if entries:
        for entry in entries:
            flag = " [blocked]" if entry.get("blocked") else ""
            add(
                f"- {entry.get('entry_id')}{flag}: {entry.get('action_id')}, rows "
                f"{entry.get('rows_before')} -> {entry.get('rows_after')}, "
                f"hash `{str(entry.get('content_hash_out') or '')[:_PREFIX]}`"
            )
    else:
        add("- no lineage entries (ingest snapshot only)")
    add("")
    return "\n".join(lines) + "\n"


def export_audit_bundle(
    lake: Any, name: str, version: Any = None, *, write: bool = True
) -> dict[str, Any]:
    """Build the bundle and (by default) write its sidecars next to the data.

    Returns the bundle, the deterministic JSON/markdown texts, the sha256 of
    the JSON bytes and the sidecar paths — everything an auditor needs to
    replay, and everything the MCP ``audit_bundle`` tool returns.
    """
    import hashlib

    bundle = build_audit_bundle(lake, name, version)
    json_text = _dumps(bundle)
    markdown = render_bundle_markdown(bundle)
    digest = hashlib.sha256(json_text.encode("utf-8")).hexdigest()
    dataset_dir = Path(lake._dataset_dir(bundle["dataset"]))
    json_path = dataset_dir / f"audit_bundle_v{bundle['version']}.json"
    markdown_path = dataset_dir / f"audit_bundle_v{bundle['version']}.md"
    if write:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        # newline="" keeps the bytes LF-only on every platform: regeneration
        # is byte-identical regardless of OS text-mode translation
        json_path.write_text(json_text, encoding="utf-8", newline="")
        markdown_path.write_text(markdown, encoding="utf-8", newline="")
    return {
        "dataset": bundle["dataset"],
        "version": bundle["version"],
        "sha256": digest,
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "bundle": bundle,
    }
