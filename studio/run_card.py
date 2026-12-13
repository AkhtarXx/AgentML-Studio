"""studio/run_card.py — run cards: documentation generated as a byproduct of runs.

A run card is the per-version evidence sheet the platform already produces
but scatters: the auto data dictionary's domain notes, the lineage chain's
action records, the sqlite-cached harness run's gates/findings, the saved
split manifests, the ODCS/OpenLineage export surface. The review panel's
measurement: standalone documentation CATALOGS get zero usage — the only
adopted documentation pattern is the one generated as a BYPRODUCT of runs.
So the lake assembles the card where the evidence is produced:

* ``DataLake._store_version`` writes ``runcard_v<N>.json`` + ``runcard_v<N>.md``
  sidecars next to ``data_v<N>.csv`` after every stored version (the lake's
  existing sidecar convention: profile.json, harness_snapshot.json,
  ingest_scan.json, lineage_chain.json). ``DataLake.append_lineage`` then
  rewrites the LATEST version's card when an allowed entry lands — the
  guarded executor appends the entry AFTER the save, and the card needs the
  lineage it documents;
* ``studio runcard NAME [--version N]`` re-prints the markdown from the same
  stored state.

DETERMINISM CONTRACT (locked by tests)
-------------------------------------
Cards are pure functions of stored state: sorted iteration everywhere, NO
timestamps (the runs cache's ``ran_at`` / registry ``created_at`` are
deliberately NOT copied), and content hashes recomputed with the exact same
canonicalization ``verify_data_integrity`` uses. Regenerating a card from
the same stored data is BYTE-IDENTICAL — including regenerating an old
version's card after the lake has moved on (actions/drift are scoped to the
lineage entry that produced THAT version).

Honest scope, documented per section:

* ``gates`` / ``findings`` come from the sqlite ``runs`` cache row for
  ``(dataset, version, 'all')`` — the run the save seeded (engine-fingerprint
  checked on load). When that row is missing or stale (engine fingerprint
  changed), the card says so in ``notes`` instead of recomputing: a card is
  documentation, not a runner.
* ``content_hash`` is computed over the version's READ-BACK rows with the
  lineage canonical encoder — the hash of what is actually STORED (the CSV
  is the single source of truth). It equals the producing entry's
  ``content_hash_out`` whenever the CSV roundtrip is lossless, but an
  action's in-memory rows and the stored version can differ by the
  documented CSV-roundtrip lossiness (see ``verify_data_integrity``'s
  caveat), so the card never presents them as one verified value.
  KC12 fix: the hash is computed STREAMING — the stored CSV is iterated in
  bounded chunks fed to ``lineage.StreamingContentHash`` (byte-identical to
  ``content_hash`` over the full read-back by construction) — because the
  full materialization was THE ingest wall (py-spy-pinned: ~3.9 KB/row,
  ~178 GB extrapolated at Criteo's 45.8M rows). Row/column counts come
  from the sqlite registry; the column list from the producing lineage
  entry (first row fallback for direct saves) — never from re-loading all
  rows.
* ``actions`` / ``drift_vs_previous`` come from the tamper-evident lineage
  chain (verified on load). Version N's producing entry is the (N-1)-th
  non-blocked entry with a content hash — the same mapping
  ``verify_data_integrity`` uses (version 1 is the ingest snapshot).
  Versions saved DIRECTLY (``save_version`` without an action) have no
  producing entry; their cards carry the registry facts and say so.
* ``drift_vs_previous`` is the recorded harness diff (gate_diff /
  findings_diff) of the producing lineage entry — the only stored
  compare/diff result the lake keeps. The lake stores no data-level drift
  artifact; ``compare_versions`` computes those on demand and does not
  persist, so a card never fabricates one.
* ``split`` lists the saved split manifests for this (dataset, version).

stdlib only; no new dependencies.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from studio import lineage

__all__ = ["build_run_card", "render_markdown", "sidecar_paths"]

#: Finding severity rank (mirrors the dictionary()'s ranking order).
_SEVERITY_RANK = {"critical": 0, "warning": 1, "insight": 2, "info": 3}

#: Finding fields kept on the card (the full records stay in the cached run).
_FINDING_FIELDS = ("finding_id", "severity", "title", "metric_name", "metric_value")


def sidecar_paths(lake: Any, name: str, version: int) -> tuple[Path, Path]:
    """(.json, .md) sidecar paths for one dataset version, per the lake's sidecar convention."""
    base = Path(lake._dataset_dir(name)) / f"runcard_v{version}"
    return base.with_suffix(".json"), base.with_suffix(".md")


def _split_lineage(lake: Any, name: str, version: int) -> list[dict[str, Any]]:
    """Saved split manifests for this (dataset, version), sorted by manifest id."""
    manifests_dir = Path(lake._dataset_dir(name)) / "manifests"
    records: list[dict[str, Any]] = []
    if not manifests_dir.is_dir():
        return records
    for path in sorted(manifests_dir.glob("*.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue  # an unreadable manifest file is skipped, never fatal to the card
        if not isinstance(manifest, dict) or manifest.get("dataset") != name:
            continue
        if manifest.get("version") != version:
            continue
        records.append(
            {
                "manifest_id": str(manifest.get("manifest_hash") or "")[:16],
                "target": manifest.get("target"),
                "train_rows": len(manifest.get("train_indices") or []),
                "test_rows": len(manifest.get("test_indices") or []),
            }
        )
    records.sort(key=lambda record: str(record["manifest_id"]))
    return records


def build_run_card(lake: Any, name: str, version: int | None = None) -> dict[str, Any]:
    """Assemble one dataset version's run card from stored state (no recompute).

    ``version`` defaults to the latest. Raises the lake's own ValueError for
    unknown datasets/versions (validated the same way ``run_harness`` does).
    Every derived value is deterministic — see the module docstring.
    """
    name = lake._validate_name(name)
    registry = lake._require_dataset(name)
    if version is None:
        version = int(registry["latest_version"])
    else:
        try:
            version = int(version)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"version must be an int or None, got {version!r}") from exc
        if version < 1 or not lake._version_exists(name, version):
            raise ValueError(
                f"dataset {name!r} has no version {version} "
                f"(available: {lake._available_versions(name)})"
            )
    row_count, column_count = lake._version_row_counts(name, version)

    notes: list[str] = []

    # ---- gates + findings: the sqlite-cached harness run for THIS version
    run = lake._load_run(name, version, "all")
    industry: Any = registry.get("industry")
    sub_domain: Any = registry.get("sub_domain")
    gates = {"passed": [], "failed": []}
    findings: list[dict[str, Any]] = []
    if run is None:
        notes.append(
            "no cached harness run for this version (never stored, or the engine "
            "fingerprint changed since) — gates/findings sections are empty; "
            "`run_harness` refreshes the cache and the card regenerates"
        )
    else:
        industry = run.get("industry") or industry
        sub_domain = run.get("sub_domain") or sub_domain
        for gate in run.get("gates") or []:
            gate_id = str(gate.get("gate_id"))
            (gates["passed"] if gate.get("passed") else gates["failed"]).append(gate_id)
        ranked = sorted(
            enumerate(run.get("findings") or []),
            key=lambda pair: (_SEVERITY_RANK.get(pair[1].get("severity"), 99), pair[0]),
        )
        findings = [{field: finding.get(field) for field in _FINDING_FIELDS} for _, finding in ranked]
    gates["passed"] = sorted(gates["passed"])
    gates["failed"] = sorted(gates["failed"])

    # ---- lineage: the producing entry for THIS version + the action history
    entries = lake.get_lineage(name)  # verifies the hash chain; never returns a tampered one
    producing_index: int | None = None
    allowed_seen = 0
    for index, entry in enumerate(entries):
        if not entry.blocked and entry.content_hash_out:
            allowed_seen += 1
            if allowed_seen == version - 1:
                producing_index = index
                break
    producing = entries[producing_index] if producing_index is not None else None

    # ---- data identity: content hash of the stored version as it reads back.
    # Same canonicalization as the lineage chain (content_hash), computed
    # STREAMING (KC12): the card iterates the stored version CSV in bounded
    # chunks (``lake._iter_version_row_chunks`` — the streaming form of
    # ``get_rows``, identical typing semantics) and feeds each chunk to the
    # incremental hasher, so hashing a version never materializes it (the
    # full read-back was py-spy-pinned as THE ingest wall: ~3.9 KB/row,
    # ~178 GB extrapolated at 45.8M rows). Row/column counts stay
    # registry-sourced (``_version_row_counts`` above); the column list
    # comes from the producing lineage entry, or the version's first row
    # when no entry produced it (the exact keys the full read-back used).
    # Honest caveat (pre-existing, documented on verify_data_integrity): the
    # lake stores canonical-string CSVs, so a hash over read-back rows can
    # differ from the producing entry's content_hash_out by CSV-roundtrip
    # lossiness (e.g. an action's in-memory string column reads back typed)
    # — the card hashes what is STORED (the single source of truth), and
    # never claims to re-verify the in-memory rows the executor hashed.
    chunks = lake._iter_version_row_chunks(name, version)
    first_chunk = next(chunks, [])
    columns = (
        list(producing.columns_after)
        if producing is not None
        else (list(first_chunk[0]) if first_chunk else [])
    )
    hasher = lineage.StreamingContentHash(columns)
    hasher.update_rows(first_chunk)
    for chunk in chunks:
        hasher.update_rows(chunk)
    content_hash = hasher.hexdigest()

    actions: list[dict[str, Any]] = []
    if producing is not None:
        actions = [
            {
                "action_id": entry.action_id,
                "params": dict(entry.params or {}),
                "rows_in": entry.rows_before,
                "rows_out": entry.rows_after,
                "blocked": bool(entry.blocked),
            }
            for entry in entries[: producing_index + 1]
        ]
    elif version >= 2:
        notes.append(
            f"version {version} has no lineage entry that produced it (saved directly?) "
            "— actions/drift sections are empty"
        )

    drift: dict[str, Any] | None = None
    if producing is not None:
        drift = {
            "source_entry": producing.entry_id,
            "action_id": producing.action_id,
            "rows_in": producing.rows_before,
            "rows_out": producing.rows_after,
            "gate_diff": list(producing.gate_diff or []),
            "findings_diff": list(producing.findings_diff or []),
        }

    return {
        "dataset": name,
        "version": version,
        "row_count": row_count,
        "column_count": column_count,
        "content_hash": content_hash,
        "industry": industry,
        "sub_domain": sub_domain,
        "gates": gates,
        "findings": findings,
        "actions": actions,
        "split": _split_lineage(lake, name, version),
        "drift_vs_previous": drift,
        "notes": notes,
    }


def render_markdown(card: dict[str, Any]) -> str:
    """Render a run card as deterministic markdown (ends with exactly one newline).

    Same stored card -> same bytes: fixed section order, sorted lists,
    params serialized with the lineage canonical encoder.
    """
    lines: list[str] = []
    add = lines.append

    add(f"# Run card - {card['dataset']} v{card['version']}")
    add("")
    add("## Data identity")
    add(f"- dataset: `{card['dataset']}`")
    add(f"- version: {card['version']}")
    add(f"- content hash: `{card['content_hash']}`")
    add(f"- rows: {card['row_count']} | columns: {card['column_count']}")
    industry = card.get("industry")
    sub_domain = card.get("sub_domain")
    routed = f"{industry or 'unrouted'}" + (f" / {sub_domain}" if sub_domain else "")
    add(f"- routed industry: {routed}")
    add("")

    gates = card.get("gates") or {}
    passed = list(gates.get("passed") or [])
    failed = list(gates.get("failed") or [])
    add("## Gates (sqlite-cached harness run)")
    add(f"- passed ({len(passed)}): {', '.join(passed) or '-'}")
    add(f"- failed ({len(failed)}): {', '.join(failed) or '-'}")
    add("")

    add("## Findings (severity-ranked)")
    findings = list(card.get("findings") or [])
    if findings:
        for finding in findings:
            add(
                f"- [{finding.get('severity')}] {finding.get('title')} "
                f"({finding.get('metric_name')}={finding.get('metric_value')})"
            )
    else:
        add("- none")
    add("")

    add("## Actions (lineage)")
    actions = list(card.get("actions") or [])
    if actions:
        for action in actions:
            params = lineage.canonical_json(action.get("params") or {})
            flag = " [blocked]" if action.get("blocked") else ""
            add(
                f"- {action.get('action_id')}{flag}: rows {action.get('rows_in')} -> "
                f"{action.get('rows_out')}, params {params}"
            )
    else:
        add("- none (ingest snapshot, or no lineage entry produced this version)")
    add("")

    add("## Split lineage")
    splits = list(card.get("split") or [])
    if splits:
        for split in splits:
            add(
                f"- manifest `{split.get('manifest_id')}`: target {split.get('target')}, "
                f"train {split.get('train_rows')} / test {split.get('test_rows')}"
            )
    else:
        add("- none")
    add("")

    add("## Drift vs previous version")
    drift = card.get("drift_vs_previous")
    if drift:
        add(
            f"- produced by `{drift.get('action_id')}` (entry {drift.get('source_entry')}): "
            f"rows {drift.get('rows_in')} -> {drift.get('rows_out')}"
        )
        gate_diff = list(drift.get("gate_diff") or [])
        if gate_diff:
            add(f"- gate diff ({len(gate_diff)} changed):")
            for record in gate_diff:
                add(
                    f"  - {record.get('gate_id')}: {record.get('before_passed')} -> "
                    f"{record.get('after_passed')} [{record.get('severity')}]"
                )
        else:
            add("- gate diff: no changed gates")
        findings_diff = list(drift.get("findings_diff") or [])
        if findings_diff:
            add(f"- findings diff ({len(findings_diff)}):")
            for record in findings_diff:
                add(f"  - {record.get('finding_id')} [{record.get('severity')}]: {record.get('change')}")
        else:
            add("- findings diff: none")
    else:
        add("- none (version 1 has no previous; direct saves have no producing entry)")
    add("")

    notes = list(card.get("notes") or [])
    if notes:
        add("## Notes")
        for note in notes:
            add(f"- {note}")
        add("")

    return "\n".join(lines) + "\n"
