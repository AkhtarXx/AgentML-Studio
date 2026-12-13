"""Lineage primitives for the platform data lake.

Every preprocessing step applied through the guarded executor is recorded as
one :class:`~platform.types.LineageEntry` (JSONL: one JSON record per line)
so the full transformation history of a dataset stays auditable — what was
applied, with which params, how the harness gates/findings moved, and what
reviewable code was emitted.

The diff helpers turn two harness results — the dicts returned by
``DataLake.run_harness()`` (or a plain ``AgentHarnessPayload.model_dump()``
dict) — into structured, comparable records:

* ``gate_diff(before, after)``     -> ``[{gate_id, before_passed, after_passed, severity}]``
  for every gate whose pass/fail outcome or severity CHANGED between the two
  runs (gates only present on one side are included with the missing side as
  ``None``; unchanged gates are omitted — it is a diff).
* ``findings_diff(before, after)`` -> ``[{finding_id, severity, change: "added"|"removed"}]``

JSONL helpers (``append_jsonl`` / ``load_jsonl``) are shared with the lake so
every lineage record is written and read through exactly one code path.

TAMPER-EVIDENT HASH CHAIN (Round 7, P0.5)
------------------------------------------
``datasets/<name>/lineage.jsonl`` is a per-dataset hash chain; every entry
written through ``DataLake.append_lineage`` (-> ``append_chained``) carries:

* ``content_hash_in`` / ``content_hash_out`` — ``content_hash(rows, columns)``:
  sha256 over the canonical JSON of ``{"columns": [...], "rows": [...]}``.
* ``entry_hash`` — sha256 over the canonical JSON of the entry's FULL record
  minus ``entry_hash`` itself (so it binds entry_id, dataset, action_id,
  params, rows/columns, gate/findings diffs, blocked state, actor,
  content hashes, created_at AND ``prev_hash``).
* ``prev_hash`` — the previous SAME-DATASET entry's ``entry_hash`` (``""``
  for the chain's first entry). Chains are independent per dataset.

Canonicalization (STABLE CONTRACT — changing it invalidates every stored
hash): ``canonical_json(value)`` = ``json.dumps`` with ``sort_keys=True``,
compact separators ``(",", ":")``, ``ensure_ascii=False``, ``default=str``,
encoded UTF-8. For ``content_hash`` the payload is
``{"columns": [names in order], "rows": [row objects with str keys, in
order]}`` — column order and row order are significant; keys within each row
object are sorted by the encoder.

Verification (``verify_chain`` / ``verify_lineage_file``) recomputes every
hash on load and reports ``{"chain_valid": bool, "broken_index": int|None,
"reason": str|None, ...}``. ``DataLake.get_lineage`` raises
``LineageChainError`` (carrying that report) on a broken chain — never
silent. A broken chain is also never extended: ``append_chained`` verifies
first and raises. Entries recorded before Round 7 have no hashes: they load
fine, are excluded from chain checks, and are marked ``legacy: unhashed``
(``legacy_entries`` / ``legacy_indices`` in the report).

The ``datasets/<name>/lineage_chain.json`` sidecar is a redundant tamper
WITNESS written (atomically) on every append: ``{"head_hash", "chain_entries",
"legacy_entries", "updated_at"}``. When present, its ``head_hash`` must equal
the head recomputed from the JSONL; a mismatch means entries were added,
removed, or rewritten outside ``append_lineage``. Honest scope: this is
tamper-EVIDENCE against after-the-fact edits, not a cryptographically
anchored append-only log — an attacker who rewrites the JSONL with a fully
consistent new chain must also forge the sidecar, but cannot be caught
without an independent copy of the head hash.

Executor integration (content hashes, ``actor="model"``) is a separate
workstream; this module exposes the primitives: ``content_hash``,
``build_entry_hash``, ``attach_chain``.

ROW-FATE PROVENANCE INDEX (Wave 2)
----------------------------------
Verified fact behind it (R2 item 10): "why was row X filtered in v3" was
REPLAYABLE (re-run the recorded params) but not QUERYABLE — no row-fate
index existed, so 31/41 data scientists lost work reconstructing row
history by hand and 7 stopped trusting their own results.
``build_row_fate_index`` turns the lineage chain + the stored versions into
a per-dataset index (``datasets/<name>/row_fate.json``): row key ->
ordered fate events (one per transition: added / removed / count change),
each naming the version, the producing lineage entry (entry_id, action_id,
params) or the honest fallback labels ``ingest`` / ``save_version``.

Row identity is ZERO-CONFIG: the profiler-detected identifier column when
one exists (``identifier_column_of`` — the same predicate
``pk_duplicate_findings`` uses); otherwise content identity — the row's
content hash, addressed from the CLI by its 0-based content-order
position — and the output LABELS that mode explicitly (never force users
to declare a PK).

The index is a PURE function of lineage.jsonl + the stored version files
(the lake's two sources of truth) — never independent state: deleting the
sidecar and rebuilding reproduces it byte-identically (locked by test).
Version -> entry attribution follows the platform convention of
``DataLake.verify_data_integrity`` (the (N-1)-th allowed+hashed entry
produces version N); when allowed+hashed entries do not cover every
version (a direct ``save_version`` landed between applies), attribution
degrades honestly to ``save_version`` with a note instead of guessing.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel

from studio.types import LineageEntry

__all__ = [
    "LineageChainError",
    "new_entry",
    "canonical_json",
    "StreamingContentHash",
    "content_hash",
    "build_entry_hash",
    "attach_chain",
    "verify_chain",
    "verify_lineage_file",
    "append_chained",
    "chain_sidecar_path",
    "read_chain_sidecar",
    "write_chain_sidecar",
    "gate_diff",
    "findings_diff",
    "row_content_hash",
    "identifier_column_of",
    "build_row_fate_index",
    "append_jsonl",
    "load_jsonl",
]


def new_entry(
    dataset: str,
    action_id: str,
    params: dict[str, Any] | None = None,
    rows_before: int = 0,
    rows_after: int = 0,
    columns_before: list[str] | None = None,
    columns_after: list[str] | None = None,
    emitted_code: str = "",
    gate_diff: list[dict[str, Any]] | None = None,
    findings_diff: list[dict[str, Any]] | None = None,
    blocked: bool = False,
    blocked_reason: str | None = None,
    entry_id: str | None = None,
    created_at: str | None = None,
    actor: str = "operator",
    content_hash_in: str = "",
    content_hash_out: str = "",
) -> LineageEntry:
    """Build a fully-populated LineageEntry (uuid id + UTC timestamp by default).

    ``entry_id`` defaults to a ``uuid4().hex`` so the emitted code file the
    executor writes (``root/code/<entry_id>.py``) has a unique, filesystem-safe
    name for every step.

    Round 7 tamper evidence: ``content_hash_in``/``content_hash_out`` should
    carry ``content_hash(rows, columns)`` of the step's input/output (the
    executor computes them — this builder does not see the rows), and
    ``actor`` records who applied the step (``"operator"`` default;
    ``"model"`` for MCP-driven applies). The chain fields
    (``prev_hash``/``entry_hash``) are attached on persistence by
    ``DataLake.append_lineage`` / ``append_chained``, not here.
    """
    return LineageEntry(
        entry_id=entry_id or uuid.uuid4().hex,
        dataset=dataset,
        action_id=action_id,
        params=dict(params or {}),
        rows_before=rows_before,
        rows_after=rows_after,
        columns_before=list(columns_before or []),
        columns_after=list(columns_after or []),
        emitted_code=emitted_code,
        gate_diff=list(gate_diff or []),
        findings_diff=list(findings_diff or []),
        blocked=bool(blocked),
        blocked_reason=blocked_reason,
        created_at=created_at or datetime.now(timezone.utc).isoformat(),
        actor=actor or "operator",
        content_hash_in=content_hash_in or "",
        content_hash_out=content_hash_out or "",
    )


# ---------------------------------------------------------------------- hash chain


class LineageChainError(ValueError):
    """A lineage hash chain failed verification (tamper evidence, P0.5).

    Subclasses :class:`ValueError` so existing fail-loud handlers keep
    working. ``report`` carries the full verification marker:
    ``{"chain_valid": False, "broken_index": int | None, "reason": str,
    ...}`` (see :func:`verify_chain` / :func:`verify_lineage_file`).
    """

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = dict(report)
        message = (
            f"lineage chain invalid (chain_valid=false, "
            f"broken_index={report.get('broken_index')}): "
            f"{report.get('reason') or 'hash chain is broken'}"
        )
        super().__init__(message)


def canonical_json(value: Any) -> str:
    """Stable canonical JSON encoding used by EVERY hash in this module.

    Contract (DO NOT change — it would invalidate every stored hash):

    * ``json.dumps`` with ``sort_keys=True`` (object keys sorted
      lexicographically; key order inside rows/params never matters),
    * compact separators ``(",", ":")`` — no insignificant whitespace,
    * ``ensure_ascii=False``, then UTF-8 encoded bytes,
    * ``default=str`` for values json cannot serialize natively.

    Python's json float formatting is deterministic for a given interpreter
    build, so in-memory floats, their JSON persistence, and their reload
    produce identical bytes. NaN/Infinity encode as the (Python-specific but
    self-consistent) tokens ``NaN`` / ``Infinity``.
    """
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )


class StreamingContentHash:
    """Incremental sha256 over the SAME canonical payload as :func:`content_hash`.

    ``canonical_json`` emits the whole-payload document as
    ``{"columns":<encoded columns>,"rows":[<encoded row>,<encoded row>,…]}``
    and JSON serialization is context-free per nested value, so feeding the
    sha256 the document in exactly that byte order — the encoded column list
    first, then each row's canonical form in order, comma-separated — yields
    the identical digest while holding only the rows handed to
    :meth:`update_rows` (one chunk), never the whole dataset. That is the
    KC12 fix: the run card hashed every stored version by materializing all
    of it as Python dicts (~3.9 KB/row — ~178 GB extrapolated at Criteo's
    45.8M rows; py-spy-pinned ``build_run_card → get_rows``), which made the
    run-card byproduct THE ingest wall. Hashers stay interchangeable: what
    this class produces over the full row list, :func:`content_hash`
    produces in one call (that function is implemented on top of this
    class, so the two can never drift apart).
    """

    def __init__(self, columns: list[str] | None) -> None:
        self._digest = hashlib.sha256()
        self._digest.update(b'{"columns":')
        self._digest.update(
            canonical_json([str(column) for column in (columns or [])]).encode("utf-8")
        )
        self._digest.update(b',"rows":[')
        self._rows_seen = 0
        self._final: str | None = None

    def update_rows(self, rows: Iterable[dict[str, Any]] | None) -> None:
        """Feed one bounded chunk of rows into the hash (order-preserving).

        Chunks may be any size; the bytes emitted per row do not depend on
        the chunking, only on the row's canonical form and its position in
        the overall sequence. Non-dict rows pass through unnormalized, the
        same as :func:`content_hash`.
        """
        for row in rows or []:
            if self._rows_seen:
                self._digest.update(b",")
            self._rows_seen += 1
            payload = (
                {str(key): value for key, value in row.items()}
                if isinstance(row, dict)
                else row
            )
            self._digest.update(canonical_json(payload).encode("utf-8"))

    def hexdigest(self) -> str:
        """Close the ``"rows"`` array + document and return the sha256 hex.

        Idempotent; calling it before all rows are fed would hash a shorter
        payload (the caller owns the chunk loop).
        """
        if self._final is None:
            tail = self._digest.copy()
            tail.update(b"]}")
            self._final = tail.hexdigest()
        return self._final


def content_hash(
    rows: list[dict[str, Any]] | None, columns: list[str] | None
) -> str:
    """sha256 over the canonical form of a dataset version's rows + columns.

    Payload (canonical_json of)::

        {"columns": [<column names, in order>],
         "rows": [<row objects, keys as str, in order>]}

    Column order and row order are SIGNIFICANT (they are the data); keys
    inside each row object are sorted by the encoder. Use for
    ``LineageEntry.content_hash_in`` (the step's input rows + columns) and
    ``content_hash_out`` (its output). The hash describes the DATA; the
    entry's row/column count fields are additionally bound by
    ``entry_hash`` itself.

    Implemented through :class:`StreamingContentHash` so the one-shot and
    the chunked forms of the hash are one code path — a chunked consumer
    (the run card's streamed hash) is byte-identical to this function by
    construction, not by test-only convention.
    """
    hasher = StreamingContentHash(columns)
    hasher.update_rows(rows or [])
    return hasher.hexdigest()


def build_entry_hash(entry: LineageEntry | dict[str, Any]) -> str:
    """sha256 over the canonical form of the entry's FULL record minus ``entry_hash``.

    Every persisted field is bound: entry_id, dataset, action_id, params,
    rows_before/rows_after, columns_before/after, emitted_code, gate_diff,
    findings_diff, blocked, blocked_reason, created_at, content_hash_in,
    content_hash_out, actor, prev_hash. Flipping ANY recorded field (e.g. a
    row count) therefore breaks the hash. ``prev_hash`` embeds the chain.
    Dict input is normalized through the model first so an entry hashes the
    same before persistence and after a JSONL round-trip.
    """
    model = entry if isinstance(entry, LineageEntry) else LineageEntry.model_validate(entry)
    record = model.model_dump(mode="json")
    record.pop("entry_hash", None)
    return hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()


def attach_chain(
    entry: LineageEntry,
    previous: LineageEntry | dict[str, Any] | str | None,
) -> LineageEntry:
    """Chain ``entry`` onto the previous entry of the SAME dataset (in place).

    Sets ``entry.prev_hash`` to the previous entry's ``entry_hash`` — ``""``
    when ``previous`` is ``None`` (genesis of the hashed chain), a legacy
    entry without a hash, or a raw hash string that is empty — then computes
    ``entry.entry_hash``. ``previous`` may be a :class:`LineageEntry`, a raw
    record dict, or the previous ``entry_hash`` string itself. Returns the
    same entry. Recomputing on an already-chained entry is idempotent.
    """
    if previous is None:
        prev_hash = ""
    elif isinstance(previous, LineageEntry):
        prev_hash = previous.entry_hash or ""
    elif isinstance(previous, dict):
        prev_hash = str(previous.get("entry_hash") or "")
    elif isinstance(previous, str):
        prev_hash = previous
    else:
        raise ValueError(
            "attach_chain: previous must be a LineageEntry, a record dict, an "
            f"entry_hash string, or None; got {type(previous).__name__}"
        )
    entry.prev_hash = prev_hash
    entry.entry_hash = build_entry_hash(entry)
    return entry


def verify_chain(entries: list[LineageEntry]) -> dict[str, Any]:
    """Verify one dataset's hash chain by RECOMPUTING every entry hash.

    Returns a report (marker) dict — always present, never an exception:

    * ``chain_valid``: False as soon as a hashed entry fails,
    * ``broken_index``: list index of the first failing entry (None when
      valid),
    * ``reason``: human explanation (None when valid),
    * ``checked``: number of hashed entries that verified,
    * ``head_hash``: ``entry_hash`` of the last verified entry ("" when none),
    * ``legacy_entries`` / ``legacy_indices``: pre-Round-7 entries with no
      ``entry_hash`` — they load fine but carry no tamper evidence; they are
      skipped by chain checks and marked ``legacy: unhashed`` here.

    Two failure modes are distinguished: a stored ``prev_hash`` that does
    not match the previous verified entry (an entry was removed, reordered,
    or relinked) and a recomputed ``entry_hash`` that does not match the
    stored one (the record's fields were modified after it was written).
    """
    report: dict[str, Any] = {
        "chain_valid": True,
        "broken_index": None,
        "reason": None,
        "checked": 0,
        "head_hash": "",
        "legacy_entries": 0,
        "legacy_indices": [],
    }
    expected_prev = ""
    for index, entry in enumerate(entries):
        if not entry.entry_hash:
            report["legacy_entries"] += 1
            report["legacy_indices"].append(index)
            continue
        if entry.prev_hash != expected_prev:
            report["chain_valid"] = False
            report["broken_index"] = index
            report["reason"] = (
                f"prev_hash mismatch at entry {index}: stored {entry.prev_hash!r}, "
                f"expected {expected_prev!r} (an entry was removed, reordered, or relinked)"
            )
            return report
        recomputed = build_entry_hash(entry)
        if recomputed != entry.entry_hash:
            report["chain_valid"] = False
            report["broken_index"] = index
            report["reason"] = (
                f"entry_hash mismatch at entry {index}: stored {entry.entry_hash[:16]}, "
                f"recomputed {recomputed[:16]} (record fields were modified after it was written)"
            )
            return report
        expected_prev = entry.entry_hash
        report["checked"] += 1
        report["head_hash"] = entry.entry_hash
    return report


def chain_sidecar_path(lineage_path: str | Path) -> Path:
    """Witness sidecar for one dataset's chain: ``datasets/<name>/lineage_chain.json``."""
    path = Path(lineage_path)
    return path.with_name(path.stem + "_chain.json")


def read_chain_sidecar(lineage_path: str | Path) -> dict[str, Any] | None:
    """Load the chain sidecar (None when the dataset has none yet).

    Machine-written file: corrupt JSON raises a clear ValueError instead of
    being ignored — a damaged witness needs a human, never a silent pass.
    The message documents the recovery (the JSONL chain stays verifiable;
    the sidecar is redundant and regenerates on the next append).
    """
    path = chain_sidecar_path(lineage_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"corrupt lineage chain sidecar ({path}): {exc}. The lineage.jsonl chain "
            "itself may still verify via verify_chain(); the sidecar is a redundant "
            f"witness — delete {path.name} to regenerate it on the next append."
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"corrupt lineage chain sidecar ({path}): expected a JSON object, "
            f"got {type(data).__name__}"
        )
    return data


def write_chain_sidecar(
    lineage_path: str | Path, head_hash: str, chain_entries: int, legacy_entries: int
) -> str:
    """(Re)write the chain sidecar atomically (temp file + os.replace). Returns the path."""
    path = chain_sidecar_path(lineage_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = {
        "dataset": path.parent.name,
        "head_hash": head_hash,
        "chain_entries": int(chain_entries),
        "legacy_entries": int(legacy_entries),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    fd, tmp_name = tempfile.mkstemp(suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(sidecar, indent=2, ensure_ascii=False))
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return str(path)


def verify_lineage_file(
    lineage_path: str | Path, *, entries: list[LineageEntry] | None = None
) -> dict[str, Any]:
    """Load + verify one dataset's lineage file: JSONL chain + sidecar witness.

    1. The JSONL chain is authoritative: ``verify_chain`` recomputes every
       entry hash and link (entries are loaded from the file unless passed
       via ``entries`` to avoid a double read).
    2. The ``lineage_chain.json`` sidecar is a tamper witness written on
       every append: when present and readable, its ``head_hash`` must equal
       the recomputed head. A mismatch means entries were added, removed, or
       rewritten outside ``append_lineage`` (or a process died mid-append —
       the reason names the recovery). An absent sidecar (pre-Round-7
       datasets, or no hashed entries yet) skips the witness check.

    Never raises for a broken chain — the report carries ``chain_valid:
    False`` + ``broken_index`` + ``reason`` and the caller decides
    (``DataLake.get_lineage`` raises :class:`LineageChainError`). Corrupt
    JSONL lines raise via ``load_jsonl`` (machine-written: fail loud), and
    an unreadable sidecar is reported as an invalid chain with its reason.

    The report additionally carries ``legacy_entries`` / ``legacy_indices``
    (pre-Round-7 entries marked ``legacy: unhashed``) and ``lineage_path``.
    """
    path = Path(lineage_path)
    if entries is None:
        entries = [LineageEntry.model_validate(record) for record in load_jsonl(path)]
    report = verify_chain(entries)
    report["lineage_path"] = str(path)
    if not report["chain_valid"]:
        return report
    try:
        sidecar = read_chain_sidecar(path)
    except ValueError as exc:
        report["chain_valid"] = False
        report["reason"] = str(exc)
        return report
    if sidecar is not None:
        expected_head = str(sidecar.get("head_hash") or "")
        if expected_head and expected_head != report["head_hash"]:
            report["chain_valid"] = False
            last_hashed = max(
                (index for index, entry in enumerate(entries) if entry.entry_hash),
                default=None,
            )
            report["broken_index"] = last_hashed
            report["reason"] = (
                f"chain sidecar head mismatch: sidecar holds {expected_head[:16]}, "
                f"lineage.jsonl head is {report['head_hash'][:16] or '(none)'} — entries "
                "were added, removed, or rewritten outside append_lineage. If this "
                "followed a crash mid-append, delete the sidecar "
                f"({chain_sidecar_path(path).name}) to regenerate the witness; the "
                "JSONL chain itself still verifies via verify_chain()."
            )
    return report


def append_chained(lineage_path: str | Path, entry: LineageEntry) -> LineageEntry:
    """Append one entry to a dataset's lineage file, extending its hash chain.

    The chain-aware write path behind ``DataLake.append_lineage``:

    1. Load + VERIFY the existing chain and sidecar witness — a broken or
       tampered chain is never silently extended (raises
       :class:`LineageChainError` with the report).
    2. ``attach_chain`` onto the last HASHED entry (``""`` when the file is
       empty or legacy-only). ``entry_hash`` is (re)computed here even if the
       caller preset it — the file is the single source of chain truth, and
       the hash must reflect the entry exactly as persisted (e.g. after the
       executor flips ``blocked``).
    3. Append the record (``append_jsonl``), then rewrite the sidecar
       witness atomically. A crash between the two leaves the JSONL chain
       valid with a stale sidecar, which the next load/append flags loudly.

    Returns the same ``entry``, now carrying ``prev_hash`` + ``entry_hash``.
    """
    path = Path(lineage_path)
    entries = [LineageEntry.model_validate(record) for record in load_jsonl(path)]
    report = verify_lineage_file(path, entries=entries)
    if not report["chain_valid"]:
        raise LineageChainError(report)
    previous = next((item for item in reversed(entries) if item.entry_hash), None)
    attach_chain(entry, previous)
    append_jsonl(path, entry)
    write_chain_sidecar(
        path,
        head_hash=entry.entry_hash,
        chain_entries=report["checked"] + 1,
        legacy_entries=report["legacy_entries"],
    )
    return entry



def _as_plain_dict(harness: Any, param_name: str) -> dict[str, Any]:
    """Accept a DataLake.run_harness() dict or any pydantic harness model."""
    if isinstance(harness, BaseModel):
        return harness.model_dump(mode="json")
    if isinstance(harness, dict):
        return harness
    raise ValueError(
        f"{param_name} must be a harness dict (DataLake.run_harness output) or a "
        f"pydantic harness model, got {type(harness).__name__}"
    )


def _gate_results_of(harness: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve the gate RESULTS list from either dict shape we support."""
    primary = harness.get("primary_harness") or {}
    if isinstance(primary, dict) is False:
        primary = {}
    for candidate in (
        harness.get("gates"),            # DataLake.run_harness convenience key
        harness.get("gate_results"),      # AgentHarnessPayload dump
        primary.get("gate_results"),      # nested payload
    ):
        if isinstance(candidate, list) and candidate:
            return [g for g in candidate if isinstance(g, dict) and "gate_id" in g]
    return []


def _findings_of(harness: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve the real-data findings list from either dict shape we support."""
    primary = harness.get("primary_harness") or {}
    if isinstance(primary, dict) is False:
        primary = {}
    for candidate in (
        harness.get("findings"),               # DataLake.run_harness convenience key
        harness.get("real_data_findings"),      # AgentHarnessPayload dump
        primary.get("real_data_findings"),     # nested payload
    ):
        if isinstance(candidate, list) and candidate:
            return [f for f in candidate if isinstance(f, dict) and "finding_id" in f]
    return []


def gate_diff(
    before_harness_dict: Any,
    after_harness_dict: Any,
) -> list[dict[str, Any]]:
    """Diff harness gate results: one record per gate whose outcome changed.

    Each record is ``{gate_id, before_passed, after_passed, severity}`` where a
    missing side is ``None`` (the gate did not exist in that run) and
    ``severity`` is taken from the surviving run (after preferred). Gates that
    neither changed pass/fail nor severity are omitted.
    """
    before = _as_plain_dict(before_harness_dict, "before_harness_dict")
    after = _as_plain_dict(after_harness_dict, "after_harness_dict")
    before_gates = {g["gate_id"]: g for g in _gate_results_of(before)}
    after_gates = {g["gate_id"]: g for g in _gate_results_of(after)}

    order = list(before_gates) + [gid for gid in after_gates if gid not in before_gates]
    diffs: list[dict[str, Any]] = []
    for gate_id in order:
        b = before_gates.get(gate_id)
        a = after_gates.get(gate_id)
        before_passed = bool(b["passed"]) if b else None
        after_passed = bool(a["passed"]) if a else None
        before_severity = b.get("severity") if b else None
        after_severity = a.get("severity") if a else None
        if before_passed != after_passed or before_severity != after_severity:
            diffs.append(
                {
                    "gate_id": gate_id,
                    "before_passed": before_passed,
                    "after_passed": after_passed,
                    "severity": after_severity if after_severity is not None else before_severity,
                }
            )
    return diffs


def findings_diff(before: Any, after: Any) -> list[dict[str, Any]]:
    """Diff harness findings by presence: ``{finding_id, severity, change}``.

    ``change`` is ``"removed"`` for findings that vanished (before order
    first) and ``"added"`` for new ones (after order). Findings whose id
    survives are not reported — the finding catalog is id-stable per harness.
    """
    before_plain = _as_plain_dict(before, "before")
    after_plain = _as_plain_dict(after, "after")
    before_findings = {f["finding_id"]: f for f in _findings_of(before_plain)}
    after_findings = {f["finding_id"]: f for f in _findings_of(after_plain)}

    diffs: list[dict[str, Any]] = []
    for finding_id in before_findings:
        if finding_id not in after_findings:
            diffs.append(
                {
                    "finding_id": finding_id,
                    "severity": before_findings[finding_id].get("severity"),
                    "change": "removed",
                }
            )
    for finding_id in after_findings:
        if finding_id not in before_findings:
            diffs.append(
                {
                    "finding_id": finding_id,
                    "severity": after_findings[finding_id].get("severity"),
                    "change": "added",
                }
            )
    return diffs


# ---------------------------------------------------------------------- row fate


def row_content_hash(row: dict[str, Any]) -> str:
    """sha256 of one row's canonical JSON — the content-mode row-fate key.

    Pure content identity: keys inside the row object are sorted by the
    canonical encoder, so the hash is insensitive to key order but sensitive
    to every cell value. A changed cell is therefore a DIFFERENT row — the
    index honestly reports that as a removal + addition pair, never a
    silent "same row, new value".
    """
    return hashlib.sha256(canonical_json(row).encode("utf-8")).hexdigest()


def identifier_column_of(profile: Any) -> str | None:
    """The profiler-detected identifier/PK column used as the row-fate key.

    Zero-config row identity: the profiler already tags entity columns
    (``dtype == "identifier"`` or the ``identifier`` semantic tag — the
    same predicate :func:`studio.data_quality.pk_duplicate_findings`
    keys on). When several exist, the first by column name wins
    (deterministic; composite keys are explicit future work). ``None``
    means the index must fall back to content-mode identity.
    """
    candidates = sorted(
        column.name
        for column in profile.columns
        if column.dtype == "identifier" or "identifier" in column.semantic_tags
    )
    return candidates[0] if candidates else None


def _row_fate_key(row: dict[str, Any], key_column: str | None) -> str:
    """One row's fate key: the identifier value, or its content hash."""
    if key_column is None:
        return row_content_hash(row)
    value = row.get(key_column)
    return "" if value is None else str(value)


def _fate_attribution(
    entries: list[LineageEntry], latest_version: int
) -> tuple[dict[int, tuple[LineageEntry | None, str]], list[str]]:
    """Map version -> (producing lineage entry | None, action label).

    Same convention as ``DataLake.verify_data_integrity`` /
    ``_annotate_receipt_with_action``: version 1 is the ingest snapshot
    (no entry); the (N-1)-th allowed+hashed entry produces version N.
    When allowed+hashed entries do NOT cover every version (a direct
    ``save_version`` landed between executor applies), positional
    attribution is ambiguous — every version >= 2 is then labeled
    ``save_version`` and a note says why. No fabricated attribution.
    """
    allowed = [item for item in entries if not item.blocked and item.content_hash_out]
    exact = len(allowed) == latest_version - 1
    attribution: dict[int, tuple[LineageEntry | None, str]] = {1: (None, "ingest")}
    notes: list[str] = []
    if latest_version > 1 and not exact:
        notes.append(
            f"lineage entries do not cover every stored version ({len(allowed)} "
            f"allowed+hashed entries vs {latest_version - 1} versions after v1 — a direct "
            "save_version landed between applies): transitions in this index are "
            "attributed to 'save_version', not to a lineage entry"
        )
    for version in range(2, latest_version + 1):
        if exact:
            producer = allowed[version - 2]
            attribution[version] = (producer, producer.action_id)
        else:
            attribution[version] = (None, "save_version")
    return attribution, notes


def build_row_fate_index(
    dataset: str,
    entries: list[LineageEntry],
    version_rows: dict[int, list[dict[str, Any]]],
    *,
    key_column: str | None,
    latest_version: int,
) -> dict[str, Any]:
    """Build the per-dataset row-fate index (pure; Wave 2, R2 item 10).

    Inputs are the lake's two sources of truth — the (already verified)
    lineage entries and every stored version's snapshot rows — so the same
    inputs always produce the same index: deleting the sidecar and
    rebuilding reproduces the stored file byte-identically.

    * ``versions`` — one record per version: row count + the producing
      lineage entry (entry_id, action_id) or the honest fallback labels
      ``ingest`` (v1) / ``save_version`` (direct saves, see
      ``_fate_attribution``).
    * ``fates`` — row key -> ordered fate events. One event per
      TRANSITION (count change between consecutive versions; the v1
      presence is the first event), carrying the version, presence,
      count, and the entry_id/action_id/params responsible. A row whose
      count never changes after v1 has exactly one event.

    Row keys come from ``_row_fate_key``: the identifier column's stored
    value (duplicates share a key and their count tracks multiplicity —
    honest for duplicated PKs, which ``pk_duplicate_findings`` flags
    separately), or the row's content hash when no identifier column is
    detected. No timestamps anywhere: the JSON dump is deterministic.
    """
    attribution, notes = _fate_attribution(entries, latest_version)
    chain = verify_chain(entries)
    versions: list[dict[str, Any]] = []
    fates: dict[str, list[dict[str, Any]]] = {}
    previous: dict[str, int] = {}
    for version in sorted(version_rows):
        entry, action = attribution.get(version, (None, "save_version"))
        rows = version_rows[version]
        versions.append(
            {
                "version": version,
                "rows": len(rows),
                "entry_id": entry.entry_id if entry is not None else None,
                "action_id": action,
            }
        )
        counts: Counter[str] = Counter(_row_fate_key(row, key_column) for row in rows)
        for key in sorted(set(previous) | set(counts)):
            before = previous.get(key, 0)
            after = counts.get(key, 0)
            if before == after:
                continue
            fates.setdefault(key, []).append(
                {
                    "version": version,
                    "present": after > 0,
                    "count": after,
                    "entry_id": entry.entry_id if entry is not None else None,
                    "action_id": action,
                    "params": dict(entry.params) if entry is not None else None,
                }
            )
        previous = dict(counts)
    return {
        "dataset": dataset,
        "key_mode": "content" if key_column is None else "identifier",
        "key_column": key_column,
        "latest_version": latest_version,
        "lineage_head": chain["head_hash"],
        "notes": notes,
        "versions": versions,
        "fates": fates,
    }


def append_jsonl(path: str | Path, record: Any) -> str:
    """Append one JSON record as a single line (creates parent dirs). Returns the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(record, BaseModel):
        record = record.model_dump(mode="json")
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return str(target)


def load_jsonl(path: str | Path) -> list[Any]:
    """Load a JSONL file as a list of records ([] when the file is missing).

    Blank lines are skipped; a malformed line raises a clear ValueError that
    names the file and line number (lineage is machine-written: fail loud).
    """
    target = Path(path)
    if not target.exists():
        return []
    records: list[Any] = []
    with open(target, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{target}: line {line_number} is not valid JSON ({exc})"
                ) from exc
    return records
