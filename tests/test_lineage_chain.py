"""Round 7 P0.5 — tamper-evident lineage hash chain (agent: r7-lineage-hardening).

Covers the studio/lineage.py chain primitives and their DataLake integration:

* content_hash / build_entry_hash canonicalization + determinism,
* attach_chain: genesis ("" prev), linking, legacy predecessors, idempotence,
* append_chained / DataLake.append_lineage: chain attaches on persistence,
  per-dataset independence, witness sidecar (lineage_chain.json),
* DataLake.get_lineage: verifies on load; a tampered chain raises
  LineageChainError carrying the {chain_valid: false, broken_index, reason}
  report — flipping ANY recorded field (e.g. a row count) is caught,
* backward compat: pre-Round-7 entries without hashes load fine (marked
  legacy: unhashed in the verify report) and the hashed chain continues
  after them.

No pandas, no network; tmp_path lake roots (registration runs the real
orchestrator once per dataset, exactly like the other studio suites).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio import lineage
from studio.datalake import DataLake
from studio.types import LineageEntry


def _rows(n: int = 4) -> list[dict]:
    return [{"id": i, "value": str(i % 3), "amount": 10.5 * i} for i in range(n)]


def _entry(dataset: str, action_id: str = "drop_columns", **overrides) -> LineageEntry:
    rows = _rows()
    kwargs = dict(
        params={"columns": ["value"]},
        rows_before=len(rows),
        rows_after=len(rows),
        columns_before=["id", "value", "amount"],
        columns_after=["id", "amount"],
        content_hash_in=lineage.content_hash(rows, ["id", "value", "amount"]),
        content_hash_out=lineage.content_hash(rows, ["id", "amount"]),
    )
    kwargs.update(overrides)
    return lineage.new_entry(dataset=dataset, action_id=action_id, **kwargs)


def _rewrite(path: Path, records: list[dict]) -> None:
    """Rewrite a JSONL file exactly the way a tamperer would (stale hashes)."""
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, default=str) + "\n" for record in records),
        encoding="utf-8",
    )


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


@pytest.fixture()
def chainy(lake: DataLake) -> str:
    lake.register_rows("chainy", _rows())
    return "chainy"


@pytest.fixture()
def lineage_path(lake: DataLake, chainy: str) -> Path:
    return lake.datasets_dir / chainy / "lineage.jsonl"


# ---------------------------------------------------------------------------
# canonicalization + hash primitives (pure)
# ---------------------------------------------------------------------------


def test_content_hash_is_deterministic_and_order_sensitive() -> None:
    rows, columns = _rows(), ["id", "value", "amount"]
    first = lineage.content_hash(rows, columns)
    assert first == lineage.content_hash(list(rows), list(columns))  # stable
    assert len(first) == 64 and first != lineage.content_hash([], columns)

    # row-dict key order is irrelevant (canonical JSON sorts keys)
    shuffled = [dict(reversed(list(row.items()))) for row in rows]
    assert lineage.content_hash(shuffled, columns) == first

    # row order, column order, and cell values are all significant
    assert lineage.content_hash(list(reversed(rows)), columns) != first
    assert lineage.content_hash(rows, list(reversed(columns))) != first
    mutated = [dict(row) for row in rows]
    mutated[1]["amount"] = 99.0
    assert lineage.content_hash(mutated, columns) != first

    # None and "" are distinct content; a column-list change alone is caught
    assert lineage.content_hash([{"a": None}], ["a"]) != lineage.content_hash([{"a": ""}], ["a"])
    assert lineage.content_hash(rows, columns + ["extra"]) != first


def test_build_entry_hash_binds_every_recorded_field() -> None:
    entry = _entry("chainy")
    base = lineage.build_entry_hash(entry)
    assert base == lineage.build_entry_hash(entry.model_dump(mode="json"))
    assert base == lineage.build_entry_hash(entry)  # deterministic

    def rehash(**changes) -> str:
        record = entry.model_dump(mode="json")
        record.update(changes)
        return lineage.build_entry_hash(record)

    # tampering with ANY recorded field changes the digest — including the
    # mission-named case: flipping a row count in the persisted JSON
    assert rehash(rows_after=entry.rows_after + 1) != base
    assert rehash(rows_before=entry.rows_before + 1) != base
    assert rehash(action_id="drop_leakage_columns") != base
    assert rehash(params={"columns": ["amount"]}) != base
    assert rehash(created_at="2020-01-01T00:00:00+00:00") != base
    assert rehash(actor="model") != base
    assert rehash(blocked=True) != base
    assert rehash(blocked_reason="overridden by force: B1") != base
    assert rehash(content_hash_out="deadbeef") != base
    assert rehash(gate_diff=[{"gate_id": "G1", "after_passed": True}]) != base
    assert rehash(prev_hash="feedface") != base  # the chain link is bound too

    # entry_hash itself is the one field excluded from its own digest
    assert rehash(entry_hash="not-part-of-the-record") == base


def test_attach_chain_genesis_linking_and_idempotence() -> None:
    first = _entry("chainy")
    lineage.attach_chain(first, None)
    assert first.prev_hash == ""  # genesis
    assert first.entry_hash == lineage.build_entry_hash(first)

    second = _entry("chainy", "trim_strings")
    lineage.attach_chain(second, first)
    assert second.prev_hash == first.entry_hash
    assert second.entry_hash != first.entry_hash

    # a legacy predecessor (no hash) restarts the hashed chain at genesis
    legacy = LineageEntry(entry_id="old", dataset="chainy", action_id="drop_columns")
    third = _entry("chainy", "dedupe_rows")
    lineage.attach_chain(third, legacy)
    assert third.prev_hash == ""

    # raw-hash and record-dict forms behave like the entry form
    fourth = _entry("chainy", "fill_nulls")
    lineage.attach_chain(fourth, second.entry_hash)
    assert fourth.prev_hash == second.entry_hash
    fifth = _entry("chainy", "sort_rows")
    lineage.attach_chain(fifth, second.model_dump(mode="json"))
    assert fifth.prev_hash == second.entry_hash

    # re-attaching the same entry is idempotent
    before = (second.prev_hash, second.entry_hash)
    lineage.attach_chain(second, first)
    assert (second.prev_hash, second.entry_hash) == before

    with pytest.raises(ValueError):
        lineage.attach_chain(_entry("chainy"), 12345)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# append_chained: the chain forms on persistence
# ---------------------------------------------------------------------------


def test_append_chained_builds_verifying_chain_and_sidecar(tmp_path: Path) -> None:
    path = tmp_path / "lineage.jsonl"
    entries = [_entry("chainy"), _entry("chainy", "trim_strings"), _entry("chainy", "dedupe_rows")]
    for entry in entries:
        lineage.append_chained(path, entry)

    assert entries[0].prev_hash == ""  # genesis
    assert entries[1].prev_hash == entries[0].entry_hash
    assert entries[2].prev_hash == entries[1].entry_hash
    assert all(entry.entry_hash for entry in entries)

    report = lineage.verify_lineage_file(path)
    assert report["chain_valid"] is True
    assert report["checked"] == 3
    assert report["legacy_entries"] == 0
    assert report["head_hash"] == entries[2].entry_hash
    assert report["broken_index"] is None and report["reason"] is None

    sidecar = json.loads(lineage.chain_sidecar_path(path).read_text(encoding="utf-8"))
    assert sidecar["head_hash"] == entries[2].entry_hash
    assert sidecar["chain_entries"] == 3

    # the hash computed in memory equals the hash recomputed from the
    # persisted record (canonicalization survives the JSONL round-trip)
    persisted = lineage.load_jsonl(path)
    assert lineage.build_entry_hash(persisted[2]) == entries[2].entry_hash


# ---------------------------------------------------------------------------
# DataLake integration: append_lineage chains, get_lineage verifies
# ---------------------------------------------------------------------------


def test_lake_append_chains_and_get_verifies(lake: DataLake, chainy: str) -> None:
    first = _entry(chainy, actor="model")
    second = _entry(chainy, "trim_strings")
    lake.append_lineage(first)
    lake.append_lineage(second)

    got = lake.get_lineage(chainy)
    assert [entry.entry_id for entry in got] == [first.entry_id, second.entry_id]
    assert got[0].prev_hash == ""
    assert got[1].prev_hash == got[0].entry_hash
    assert got[0].actor == "model"  # additive field round-trips
    rows = _rows()
    assert got[0].content_hash_in == lineage.content_hash(rows, ["id", "value", "amount"])
    assert got[0].content_hash_out == lineage.content_hash(rows, ["id", "amount"])
    assert lineage.new_entry(dataset=chainy, action_id="x").actor == "operator"  # default

    report = lineage.verify_lineage_file(
        lake.datasets_dir / chainy / "lineage.jsonl"
    )
    assert report["chain_valid"] is True and report["checked"] == 2


# ---------------------------------------------------------------------------
# tampering: any recorded field flip -> chain_valid false with the index
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("rows_after", 99),  # the mission-named case: flip a row count in the JSONL
        ("rows_before", 0),
        ("action_id", "drop_leakage_columns"),
        ("params", {"columns": ["amount"]}),
        ("created_at", "2020-01-01T00:00:00+00:00"),
        ("actor", "model"),
        ("blocked", True),
        ("emitted_code", "df = df.drop(columns=['value'])"),
        ("content_hash_in", "deadbeef"),
    ],
)
def test_tampering_any_field_flags_broken_index(
    lake: DataLake, chainy: str, lineage_path: Path, field: str, value: object
) -> None:
    lake.append_lineage(_entry(chainy))
    lake.append_lineage(_entry(chainy, "trim_strings"))

    records = lineage.load_jsonl(lineage_path)
    records[1][field] = value  # attacker edits the persisted record, hash goes stale
    _rewrite(lineage_path, records)

    with pytest.raises(lineage.LineageChainError) as exc_info:
        lake.get_lineage(chainy)
    report = exc_info.value.report
    assert report["chain_valid"] is False
    assert report["broken_index"] == 1
    assert "entry_hash mismatch" in str(report["reason"])
    # LineageChainError is a ValueError: existing fail-loud handlers still catch it
    assert isinstance(exc_info.value, ValueError)
    # the pure verifier reports the same marker without raising
    same = lineage.verify_lineage_file(lineage_path)
    assert same["chain_valid"] is False and same["broken_index"] == 1


def test_tampering_the_first_entry_flags_index_zero(
    lake: DataLake, chainy: str, lineage_path: Path
) -> None:
    lake.append_lineage(_entry(chainy))
    lake.append_lineage(_entry(chainy, "trim_strings"))

    records = lineage.load_jsonl(lineage_path)
    records[0]["rows_after"] = 55
    _rewrite(lineage_path, records)

    with pytest.raises(lineage.LineageChainError) as exc_info:
        lake.get_lineage(chainy)
    assert exc_info.value.report["broken_index"] == 0


def test_entry_removal_and_reorder_break_the_links(
    lake: DataLake, chainy: str, lineage_path: Path
) -> None:
    for action in ("drop_columns", "trim_strings", "dedupe_rows"):
        lake.append_lineage(_entry(chainy, action))

    records = lineage.load_jsonl(lineage_path)

    # removing the middle entry: the survivor's prev_hash no longer links
    _rewrite(lineage_path, [records[0], records[2]])
    with pytest.raises(lineage.LineageChainError) as middle:
        lake.get_lineage(chainy)
    assert middle.value.report["broken_index"] == 1
    assert "prev_hash mismatch" in str(middle.value.report["reason"])

    # swapping two entries breaks the chain at index 0
    _rewrite(lineage_path, [records[1], records[0], records[2]])
    with pytest.raises(lineage.LineageChainError) as swapped:
        lake.get_lineage(chainy)
    assert swapped.value.report["broken_index"] == 0


def test_deleting_the_last_entry_is_caught_by_the_sidecar_witness(
    lake: DataLake, chainy: str, lineage_path: Path
) -> None:
    lake.append_lineage(_entry(chainy))
    lake.append_lineage(_entry(chainy, "trim_strings"))

    records = lineage.load_jsonl(lineage_path)
    _rewrite(lineage_path, records[:1])  # internally consistent, but the witness disagrees

    with pytest.raises(lineage.LineageChainError) as exc_info:
        lake.get_lineage(chainy)
    report = exc_info.value.report
    assert report["chain_valid"] is False
    assert report["broken_index"] == 0  # last hashed entry left in the file
    assert "sidecar head mismatch" in str(report["reason"])


def test_corrupt_sidecar_flags_chain_and_recovers(
    lake: DataLake, chainy: str, lineage_path: Path
) -> None:
    lake.append_lineage(_entry(chainy))
    sidecar = lineage.chain_sidecar_path(lineage_path)
    sidecar.write_text("{not json", encoding="utf-8")

    with pytest.raises(lineage.LineageChainError) as exc_info:
        lake.get_lineage(chainy)
    report = exc_info.value.report
    assert report["chain_valid"] is False
    assert "corrupt lineage chain sidecar" in str(report["reason"])

    # documented recovery: the JSONL chain stays valid; deleting the redundant
    # witness regenerates it on the next append
    sidecar.unlink()
    assert lake.get_lineage(chainy)[0].action_id == "drop_columns"
    lake.append_lineage(_entry(chainy, "trim_strings"))
    assert sidecar.is_file()
    assert lake.get_lineage(chainy)[1].action_id == "trim_strings"


# ---------------------------------------------------------------------------
# never extend a broken chain
# ---------------------------------------------------------------------------


def test_append_refuses_to_extend_a_broken_chain(
    lake: DataLake, chainy: str, lineage_path: Path
) -> None:
    lake.append_lineage(_entry(chainy))
    lake.append_lineage(_entry(chainy, "trim_strings"))

    records = lineage.load_jsonl(lineage_path)
    records[0]["rows_after"] = 77
    _rewrite(lineage_path, records)

    with pytest.raises(lineage.LineageChainError):
        lake.append_lineage(_entry(chainy, "dedupe_rows"))
    assert len(lineage.load_jsonl(lineage_path)) == 2  # nothing was written


# ---------------------------------------------------------------------------
# backward compatibility: legacy (unhashed) entries
# ---------------------------------------------------------------------------


def _legacy_records(dataset: str, count: int = 2) -> list[dict]:
    """Pre-Round-7 LineageEntry shape: none of the new chain fields exist."""
    return [
        {
            "entry_id": f"legacy-{i}",
            "dataset": dataset,
            "action_id": "trim_strings",
            "params": {"columns": ["value"]},
            "rows_before": 4,
            "rows_after": 4,
            "columns_before": ["id", "value", "amount"],
            "columns_after": ["id", "value", "amount"],
            "emitted_code": "df['value'] = df['value'].str.strip()",
            "gate_diff": [],
            "findings_diff": [],
            "blocked": False,
            "blocked_reason": None,
            "created_at": "2025-12-31T00:00:00+00:00",
        }
        for i in range(count)
    ]


def test_legacy_entries_load_fine_marked_unhashed(
    lake: DataLake, chainy: str, lineage_path: Path
) -> None:
    for record in _legacy_records(chainy):
        lineage.append_jsonl(lineage_path, record)

    entries = lake.get_lineage(chainy)  # loads fine, no exception
    assert [entry.entry_id for entry in entries] == ["legacy-0", "legacy-1"]
    assert all(entry.entry_hash == "" for entry in entries)
    assert all(entry.actor == "operator" for entry in entries)  # additive defaults

    report = lineage.verify_lineage_file(lineage_path)
    assert report["chain_valid"] is True  # nothing to verify, but nothing broken
    assert report["checked"] == 0
    assert report["legacy_entries"] == 2
    assert report["legacy_indices"] == [0, 1]  # the legacy: unhashed marker

    # the hashed chain starts at the first post-legacy entry (genesis prev "")
    lake.append_lineage(_entry(chainy, "dedupe_rows"))
    entries = lake.get_lineage(chainy)
    assert len(entries) == 3
    assert entries[2].prev_hash == ""
    assert entries[2].entry_hash
    report = lineage.verify_lineage_file(lineage_path)
    assert report["chain_valid"] is True
    assert report["checked"] == 1
    assert report["legacy_entries"] == 2

    # HONEST LIMIT (documented): pre-Round-7 records carry no hashes, so a
    # legacy entry edit cannot be detected — it stays flagged as unhashed.
    records = lineage.load_jsonl(lineage_path)
    records[0]["rows_after"] = 999
    _rewrite(lineage_path, records)
    report = lineage.verify_lineage_file(lineage_path)
    assert report["chain_valid"] is True and report["legacy_entries"] == 2


# ---------------------------------------------------------------------------
# one chain per dataset
# ---------------------------------------------------------------------------


def test_two_datasets_have_independent_chains(lake: DataLake, chainy: str) -> None:
    lake.register_rows("other", _rows())
    lake.append_lineage(_entry(chainy))
    lake.append_lineage(_entry(chainy, "trim_strings"))
    lake.append_lineage(_entry("other", "fill_nulls"))
    lake.append_lineage(_entry("other", "sort_rows"))

    first = lake.get_lineage(chainy)
    second = lake.get_lineage("other")
    # both chains start at genesis: "other" never links to "chainy"
    assert first[0].prev_hash == "" and second[0].prev_hash == ""
    assert second[1].prev_hash == second[0].entry_hash
    assert first[1].entry_hash != second[0].entry_hash

    # tampering one dataset's chain leaves the other readable
    path = lake.datasets_dir / chainy / "lineage.jsonl"
    records = lineage.load_jsonl(path)
    records[0]["rows_after"] = 1
    _rewrite(path, records)
    with pytest.raises(lineage.LineageChainError):
        lake.get_lineage(chainy)
    assert [entry.action_id for entry in lake.get_lineage("other")] == [
        "fill_nulls",
        "sort_rows",
    ]

    # each dataset dir owns its witness sidecar
    assert lineage.chain_sidecar_path(lake.datasets_dir / chainy / "lineage.jsonl").is_file()
    assert lineage.chain_sidecar_path(lake.datasets_dir / "other" / "lineage.jsonl").is_file()
