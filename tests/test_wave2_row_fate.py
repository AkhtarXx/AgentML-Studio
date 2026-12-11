"""Wave 2 lake batch — Item 1: row-fate provenance index (``studio why --row``).

Verified fact (R2 item 10): "why was row X filtered in v3" was REPLAYABLE
(re-run the recorded params) but NOT QUERYABLE — no row-fate index existed;
31/41 data scientists lost work reconstructing row history and 7 stopped
trusting their own results. ``DataLake.append_lineage`` now maintains
``datasets/<name>/row_fate.json`` (``lineage.build_row_fate_index``): row
key -> ordered fate events, one per transition, each attributed to the
producing lineage entry (entry_id / action_id / params) or the honest
``ingest`` / ``save_version`` labels.

Locked here:

* a ``filter_rows`` removal is NAMED: version + entry_id + action + params;
* the lineage hash chain still verifies after index construction (the
  index never touches lineage.jsonl) and data integrity still holds;
* DELETING the index and rebuilding from lineage.jsonl reproduces it
  BYTE-IDENTICALLY — the index is a pure function of lineage.jsonl + the
  stored version files, never independent state — and it carries NO
  timestamps;
* PK-less datasets fall back to content-order position + content-hash row
  identity and SAY so (zero-config: never a declared PK);
* direct ``save_version`` versions are attributed ``save_version`` with an
  index note (never a fabricated entry attribution);
* determinism: same stored state -> same index bytes (the uuid entry ids
  are the one documented per-run exception, same discipline as the Wave 1
  receipts' ``lineage_record``).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio import lineage
from studio.cli import main as cli_main
from studio.datalake import DataLake
from studio.prep_session import PrepSession


# --------------------------------------------------------------------------- fixtures


def _pk_rows() -> list[dict]:
    """12 rows with a profiler-detectable identifier column (customer_id)."""
    return [
        {"customer_id": f"CUST-{i:03d}", "amount": 10.0 + i, "kind": "a" if i % 2 else "b"}
        for i in range(12)
    ]


def _no_id_rows() -> list[dict]:
    """6 rows with NO identifier column (repeating categorical + numeric) —
    content mode. (Careful: unique single-word values with digits — n0, n1,
    ... — are identifier-tagged by the profiler, so the text column repeats.)"""
    return [{"value": i, "label": "x" if i % 2 else "y"} for i in range(6)]


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


def _time_keys(value, prefix: str = "") -> list[str]:
    """Every dict key ending in ``_at`` (timestamp) anywhere in a nested structure."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.endswith("_at"):
                found.append(f"{prefix}{key}")
            found.extend(_time_keys(item, f"{prefix}{key}."))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_time_keys(item, f"{prefix}{index}."))
    return found


# ---------------------------------------------------------------------------
# Item 1 acceptance: the filter removal is NAMED (version/entry/action/params)
# ---------------------------------------------------------------------------


def test_filter_removal_named_with_version_entry_action_params(lake: DataLake) -> None:
    lake.register_rows("ds", _pk_rows())
    result = PrepSession(lake).apply(
        "ds", "filter_rows", {"column": "kind", "op": "eq", "value": "a"}
    )
    assert result.new_version == 2

    # CUST-000 (kind "b") was dropped by the filter
    fate = lake.row_fate("ds", "CUST-000")
    assert fate["key"] == "CUST-000"
    assert fate["key_mode"] == "identifier"
    assert fate["key_column"] == "customer_id"
    ingest, removal = fate["events"]
    assert ingest == {
        "version": 1, "present": True, "count": 1,
        "entry_id": None, "action_id": "ingest", "params": None,
    }
    assert removal["version"] == 2
    assert removal["present"] is False and removal["count"] == 0
    assert removal["entry_id"] == result.lineage_id
    assert removal["action_id"] == "filter_rows"
    assert removal["params"] == {"column": "kind", "op": "eq", "value": "a"}
    assert fate["state_at_version"] == {"version": 2, "present": False, "count": 0}
    # the state at v1 (before the filter) is still retrievable
    assert lake.row_fate("ds", "CUST-000", version=1)["state_at_version"] == {
        "version": 1, "present": True, "count": 1,
    }


def test_row_fate_index_is_written_at_append_lineage_time(lake: DataLake) -> None:
    lake.register_rows("ds", _pk_rows())
    assert not lake.row_fate_index_path("ds").exists()  # register alone writes nothing
    PrepSession(lake).apply("ds", "filter_rows", {"column": "kind", "op": "eq", "value": "a"})
    path = lake.row_fate_index_path("ds")
    assert path.is_file()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored == lake._build_row_fate_index("ds")  # the stored file IS the rebuild


# ---------------------------------------------------------------------------
# Item 1 acceptance: chain still verifies + delete-and-rebuild is byte-identical
# ---------------------------------------------------------------------------


def test_lineage_chain_still_verifies_after_index_construction(lake: DataLake) -> None:
    lake.register_rows("ds", _pk_rows())
    session = PrepSession(lake)
    session.apply("ds", "filter_rows", {"column": "kind", "op": "eq", "value": "a"})
    session.apply("ds", "sort_rows", {"column": "amount", "ascending": False})
    assert lake.row_fate_index_path("ds").is_file()

    entries = lake.get_lineage("ds")  # raises LineageChainError on a broken chain
    report = lineage.verify_lineage_file(
        lake._dataset_dir("ds") / "lineage.jsonl", entries=entries
    )
    assert report["chain_valid"] is True
    assert report["checked"] == 2
    integrity = lake.verify_data_integrity("ds")
    assert integrity["data_valid"] is True and integrity["problems"] == []


def test_delete_and_rebuild_reproduces_the_index_byte_identically(lake: DataLake) -> None:
    """The core determinism acceptance: delete the sidecar, rebuild from
    lineage.jsonl (+ the stored versions) — the bytes come back identical,
    and the index carries no timestamps anywhere."""
    lake.register_rows("ds", _pk_rows())
    session = PrepSession(lake)
    session.apply("ds", "filter_rows", {"column": "kind", "op": "eq", "value": "a"})
    session.apply("ds", "dedupe_rows", {"keep": "first"})
    path = lake.row_fate_index_path("ds")
    first = path.read_bytes()

    path.unlink()
    lake.row_fate("ds", "CUST-001")  # the lazy path rebuilds from lineage.jsonl
    second = path.read_bytes()
    assert first == second
    # and a second explicit rebuild is stable too
    lake._write_row_fate_index("ds")
    assert path.read_bytes() == first

    index = json.loads(first.decode("utf-8"))
    assert _time_keys(index) == []  # no created_at/updated_at anywhere
    assert index["dataset"] == "ds"
    assert index["latest_version"] == 3
    assert [v["version"] for v in index["versions"]] == [1, 2, 3]
    assert [v["action_id"] for v in index["versions"]] == ["ingest", "filter_rows", "dedupe_rows"]


def test_row_fate_index_deterministic_across_replay_modulo_entry_uuids(tmp_path: Path) -> None:
    """Replaying the same sequence in a fresh lake reproduces the same index
    modulo the per-run uuid entry ids (the documented Wave 1 receipts
    exception discipline — everything else is byte-equal)."""
    def build(lake_root: Path) -> dict:
        lake = DataLake(root=lake_root)
        lake.register_rows("ds", _pk_rows())
        PrepSession(lake).apply("ds", "filter_rows", {"column": "kind", "op": "eq", "value": "a"})
        index = json.loads(lake.row_fate_index_path("ds").read_text(encoding="utf-8"))
        # the two per-run fields: the uuid entry ids, and the chain head hash
        # (an entry hash binds the entry's uuid). Everything else is content.
        index["lineage_head"] = "<head>"
        for events in index["fates"].values():
            for event in events:
                if event["entry_id"] is not None:
                    event["entry_id"] = "<uuid>"
        for version in index["versions"]:
            if version["entry_id"] is not None:
                version["entry_id"] = "<uuid>"
        return index

    assert build(tmp_path / "a") == build(tmp_path / "b")


# ---------------------------------------------------------------------------
# Item 1 acceptance: PK-less datasets use position + content hash AND SAY SO
# ---------------------------------------------------------------------------


def test_content_mode_position_and_hash_identity_works_and_says_so(lake: DataLake) -> None:
    lake.register_rows("noid", _no_id_rows())
    PrepSession(lake).apply("noid", "filter_rows", {"column": "value", "op": "gt", "value": 2})

    # position lookup: row 1 of v1 is {"value": 1, "note": "n1"} — removed at v2
    fate = lake.row_fate("noid", "1", version=1)
    assert fate["key_mode"] == "content"
    assert fate["key_column"] is None
    assert "content-order position + row content hash" in fate["identity"]
    assert "no identifier column detected" in fate["identity"]
    assert fate["resolved_from"] == {"position": 1, "version": 1}
    removal = fate["events"][1]
    assert removal["present"] is False
    assert removal["action_id"] == "filter_rows"
    assert removal["params"] == {"column": "value", "op": "gt", "value": 2}

    # the same row is addressable by its content-hash key directly
    by_hash = lake.row_fate("noid", fate["key"])
    assert by_hash["events"] == fate["events"]
    assert by_hash["resolved_from"] is None

    # the state at the QUERIED version is v1 (the position anchor) -> still
    # present; queried at v2 through the hash key -> absent
    assert fate["state_at_version"] == {"version": 1, "present": True, "count": 1}
    assert lake.row_fate("noid", fate["key"], version=2)["state_at_version"] == {
        "version": 2, "present": False, "count": 0,
    }

    # a survivor queried at the latest version: position 0 of v2
    survivor = lake.row_fate("noid", "0")
    assert survivor["events"][0]["present"] is True
    assert len(survivor["events"]) == 1  # never transitioned


def test_cli_why_prints_the_chain_and_the_identity_label(lake: DataLake, capsys) -> None:
    lake.register_rows("ds", _pk_rows())
    PrepSession(lake).apply("ds", "filter_rows", {"column": "kind", "op": "eq", "value": "a"})
    lake.register_rows("noid", _no_id_rows())

    code = cli_main(["why", "ds", "--row", "CUST-000", "--root", str(lake.root)])
    assert code == 0
    out = capsys.readouterr().out
    assert "identity: identifier column 'customer_id' (profiler-detected)" in out
    assert "v1  present" in out
    assert "v2  absent" in out
    assert "by filter_rows" in out
    assert '"value": "a"' in out  # the params that removed the row
    assert "state at v2: absent (count 0)" in out

    code = cli_main(["why", "noid", "--row", "2", "--version", "1", "--root", str(lake.root)])
    assert code == 0
    out = capsys.readouterr().out
    assert "content-order position + row content hash" in out
    assert "position 2 (0-based) of v1" in out

    code = cli_main(
        ["why", "ds", "--row", "CUST-000", "--json", "--root", str(lake.root)]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["key"] == "CUST-000"
    assert payload["events"][1]["action_id"] == "filter_rows"


# ---------------------------------------------------------------------------
# honest edges: unknown rows, bad positions, direct saves
# ---------------------------------------------------------------------------


def test_unknown_row_key_and_bad_position_raise(lake: DataLake) -> None:
    lake.register_rows("ds", _pk_rows())
    lake.register_rows("noid", _no_id_rows())
    with pytest.raises(ValueError, match="no recorded fate for row 'NOPE-999'"):
        lake.row_fate("ds", "NOPE-999")
    with pytest.raises(ValueError, match="has 6 rows"):
        lake.row_fate("noid", "99", version=1)
    with pytest.raises(ValueError, match="has no version 9"):
        lake.row_fate("ds", "CUST-000", version=9)


def test_direct_save_versions_are_attributed_honestly(lake: DataLake) -> None:
    """A plain save_version creates a version with NO lineage entry: its
    transitions are labeled ``save_version`` and the index note says the
    entries do not cover every version — no fabricated attribution."""
    lake.register_rows("plain", [{"id": f"p{i}", "v": i} for i in range(4)])
    lake.save_version("plain", [{"id": f"p{i}", "v": i} for i in range(3)])

    fate = lake.row_fate("plain", "p3")
    assert [event["action_id"] for event in fate["events"]] == ["ingest", "save_version"]
    assert fate["events"][1]["entry_id"] is None and fate["events"][1]["params"] is None
    assert fate["state_at_version"]["present"] is False

    index = json.loads(lake.row_fate_index_path("plain").read_text(encoding="utf-8"))
    assert index["versions"][1] == {
        "version": 2, "rows": 3, "entry_id": None, "action_id": "save_version",
    }
    assert len(index["notes"]) == 1
    assert "a direct save_version landed between applies" in index["notes"][0]
