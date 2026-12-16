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

WAVE-12 B2 WIRING (Panel-3 blocker #3 — charts bolted on, not wired in)
---------------------------------------------------------------------
``build_run_card`` now also WIRES the chart layer in, at the exact place
the evidence is produced (the lake calls it from ``_store_version``, so
ingest and every save emit; ``studio runcard`` re-prints regenerate the
same bytes):

* the ``profile_dashboard`` HTML is AUTO-EMITTED as a per-version sidecar
  (``charts_v<N>.html``, next to the runcard sidecars, deterministic
  filename; the sidecar contract's storage discipline — the wave-11
  artifact-slim convention). Rendering rides the charts layer's bounded
  ANALYSIS-SAMPLE path (the same <=50k strided sample the harness uses —
  KC12b: ``get_rows`` materializing 45.8M rows was the ~178GB wall), and
  the card's ``charts`` section records the file, its sha256, the chart
  count and the row basis. Regenerating a card regenerates the sidecar
  BYTE-IDENTICALLY (same stored state -> same spec -> same HTML) — the
  same determinism contract the card itself is held to.
* every harness finding's ``affected_columns`` carries chart links on the
  card (``"see chart: histogram/ps_car_03_cat"`` — one line per finding,
  kind picked by the version's profile dtype), so the screens' findings
  and the see-layer point at the same evidence. A link is only emitted
  for a column present in that version (links never dangle).

The byproduct discipline is unchanged: a chart emission failure never
fails the save (the missing sidecar/section is the symptom), and every
added card field is a deterministic function of stored state.

stdlib only; no new dependencies.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from studio import lineage

__all__ = [
    "build_run_card",
    "chart_sidecar_path",
    "emit_chart_sidecars",
    "render_markdown",
    "sidecar_paths",
]

#: Finding severity rank (mirrors the dictionary()'s ranking order).
_SEVERITY_RANK = {"critical": 0, "warning": 1, "insight": 2, "info": 3}

#: Finding fields kept on the card (the full records stay in the cached run).
#: Wave 12 (B2): ``affected_columns`` joins the kept set — the chart links
#: are computed FROM it, so a finding's linked evidence travels with the
#: finding, not only in the cached harness run.
_FINDING_FIELDS = ("finding_id", "severity", "title", "metric_name", "metric_value",
                   "affected_columns")


def sidecar_paths(lake: Any, name: str, version: int) -> tuple[Path, Path]:
    """(.json, .md) sidecar paths for one dataset version, per the lake's sidecar convention."""
    base = Path(lake._dataset_dir(name)) / f"runcard_v{version}"
    return base.with_suffix(".json"), base.with_suffix(".md")


def chart_sidecar_path(lake: Any, name: str, version: int) -> Path:
    """The auto-emitted profile-dashboard HTML sidecar for one version (Wave 12 B2)."""
    return Path(lake._dataset_dir(name)) / f"charts_v{version}.html"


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
        # Wave 12 (B2, Panel-3 blocker #3): every finding's affected_columns
        # get a chart-link line — the screens' findings and the see-layer
        # point at the same evidence. Links are computed on the version's
        # own profile via the charts layer's bounded sample path, and only
        # for columns present in the version (links never dangle).
        affected_union = list(dict.fromkeys(
            column
            for finding in findings
            for column in (finding.get("affected_columns") or [])
        ))
        links_map: dict[str, str] = {}
        if affected_union:
            try:
                from studio.charts import column_chart_links

                links_map = column_chart_links(lake, name, affected_union, version)
            except Exception:
                links_map = {}
        for finding in findings:
            links = [links_map[column] for column in (finding.get("affected_columns") or [])
                     if column in links_map]
            if links:
                finding["chart_links"] = links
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

    card = {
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
    # Wave 12 (B2, blocker #3): the auto-emit hook — the profile dashboard
    # HTML sidecar is written wherever the card is built (the lake's save
    # path AND `studio runcard` re-prints; regeneration is byte-identical)
    # and recorded on the card. Failure degrades to the pre-wave card (the
    # byproduct discipline: never fail the save; the missing sidecar is
    # the symptom).
    emit_chart_sidecars(lake, name, version, card=card)
    return card


def emit_chart_sidecars(lake: Any, name: str, version: int | None = None,
                       card: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Auto-emit the profile-dashboard HTML sidecar for one version (Wave 12 B2).

    Writes ``charts_v<N>.html`` next to the run-card sidecars (deterministic
    filename) and returns the card's ``charts`` section — or ``None`` when
    the emission cannot run (the byproduct discipline: never fail the save;
    the missing sidecar is the symptom). Passing ``card`` attaches the
    section in place. The dashboard renders on the charts layer's bounded
    analysis-sample path; the returned record carries the file's sha256 so
    the sidecar is integrity-checked like any wave-11 side file.
    """
    try:
        from studio.charts import make_chart, render_html

        name = lake._validate_name(name)
        registry = lake._require_dataset(name)
        if version is None:
            version = int(registry["latest_version"])
        spec = make_chart(lake, name, "profile_dashboard", version=version)
        out_path = chart_sidecar_path(lake, name, version)
        render_html([spec], f"{name} v{version} — profile dashboard", out_path)
        section = {
            "dashboard": {
                "file": out_path.name,
                "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
                "chart_count": len(spec.get("concat") or []),
                "version_rows": lake._version_row_counts(name, version)[0],
                "basis": "analysis_sample",
            },
        }
        if card is not None:
            card["charts"] = section
        return section
    except Exception:
        return None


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
            # Wave 12 (B2, blocker #3): every finding's affected columns point
            # at the chart that shows them ("see chart: bar/credit_score") —
            # the screens and the see-layer share one evidence trail.
            for link in finding.get("chart_links") or []:
                add(f"  - see chart: {link}")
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

    charts = card.get("charts") or {}
    dashboard = charts.get("dashboard") if isinstance(charts, dict) else None
    if dashboard:
        # Wave 12 (B2, blocker #3): the auto-emitted profile-dashboard sidecar —
        # deterministic filename, sha256-checked, rendered on the bounded
        # analysis sample (never a full get_rows read).
        add("## Charts (auto-emitted sidecars)")
        add(
            f"- profile dashboard: `{dashboard.get('file')}` "
            f"(sha256 {str(dashboard.get('sha256'))[:16]}…, {dashboard.get('chart_count')} chart(s), "
            f"rendered on the <=50,000-row strided analysis sample of "
            f"{dashboard.get('version_rows'):,} rows)"
        )
        add("")

    notes = list(card.get("notes") or [])
    if notes:
        add("## Notes")
        for note in notes:
            add(f"- {note}")
        add("")

    return "\n".join(lines) + "\n"
