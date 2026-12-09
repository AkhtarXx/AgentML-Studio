"""Tests for the platform DataLake + lineage primitives (agent: platform-lake).

Small synthetic rows (12-row flawed banking dataset with a leakage column and
sentinel strings), tmp_path lake roots, NO network (register_url is tested by
monkeypatching tabular_io.download / load_rows plumbing).
"""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest

from libs.harness_core import tabular_io
from studio import lineage
from studio.datalake import DataLake, check_public_url
from studio.types import DataDictionary, DatasetHandle, LineageEntry


def _flawed_rows() -> list[dict]:
    """12 banking-flavored rows: identifier + leakage column + '?' sentinels + target."""
    rows = []
    for i in range(12):
        rows.append(
            {
                "customer_id": f"CUST-{i:03d}",
                "loan_amnt": 5000 + 250 * i,
                "int_rate": 5.1 + 0.7 * i,
                "credit_score": "?" if i % 4 == 3 else 600 + 10 * i,
                "recovery_amount": 1200.50 if i % 3 == 0 else 0.0,
                "default": 1 if i % 3 == 0 else 0,
            }
        )
    return rows


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


@pytest.fixture()
def flawed(lake: DataLake) -> DatasetHandle:
    return lake.register_rows("flawed", _flawed_rows())


def _sqlite_counts(lake: DataLake) -> dict[str, int]:
    conn = sqlite3.connect(str(lake.db_path))
    try:
        return {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("datasets", "versions", "runs")
        }
    finally:
        conn.close()


# --------------------------------------------------------------------- registration


def test_register_rows_handle_files_and_sqlite(lake: DataLake, flawed: DatasetHandle) -> None:
    assert flawed.name == "flawed"
    assert flawed.row_count == 12
    assert flawed.column_count == 6
    assert flawed.latest_version == 1
    assert flawed.industry  # routed industry (deterministic; 'banking' for this data)
    assert flawed.sub_domain
    assert flawed.registered_at
    assert Path(flawed.storage_path).is_dir()

    dataset_dir = lake.datasets_dir / "flawed"
    for fname in ("data_v1.csv", "profile.json", "harness_snapshot.json"):
        assert (dataset_dir / fname).is_file(), fname
    assert lake.code_dir.is_dir()  # executor writes root/code/<entry_id>.py there

    counts = _sqlite_counts(lake)
    assert counts["datasets"] == 1
    assert counts["versions"] == 1
    assert counts["runs"] >= 1  # registration seeds the per-version harness cache

    profile = lake.get_profile("flawed")
    assert profile.row_count == 12
    assert {col.name for col in profile.columns} == set(_flawed_rows()[0])


def test_duplicate_name_refused_and_replace_resets(lake: DataLake, flawed: DatasetHandle) -> None:
    with pytest.raises(ValueError, match="already registered"):
        lake.register_rows("flawed", [{"a": 1}, {"a": 2}])

    smaller = [
        {"customer_id": f"C-{i}", "loan_amnt": 100 * i, "default": i % 2} for i in range(4)
    ]
    handle = lake.register_rows("flawed", smaller, replace=True)
    assert handle.row_count == 4
    assert handle.latest_version == 1  # replace is a full reset, versions restart at 1
    assert len(lake.get_rows("flawed")) == 4
    counts = _sqlite_counts(lake)
    assert counts["datasets"] == 1
    assert counts["versions"] == 1


def test_name_validation_and_unknown_dataset_errors(lake: DataLake) -> None:
    for bad in ("", ".", "..", "a b", "a/b", "trailing.", "x" * 65):
        with pytest.raises(ValueError):
            lake.register_rows(bad, [{"a": 1}])
    for bad_rows in ("nope", 42, [1, 2, 3]):
        with pytest.raises(ValueError):
            lake.register_rows("ok_name", bad_rows)
    with pytest.raises(ValueError, match="zero rows"):
        lake.register_rows("empty", [])
    with pytest.raises(ValueError, match="not registered"):
        lake.get_rows("ghost")
    with pytest.raises(ValueError, match="not registered"):
        lake.latest_version("ghost")
    with pytest.raises(ValueError, match="not registered"):
        lake.get_lineage("ghost")


# --------------------------------------------------------------------- get_rows roundtrip


def test_get_rows_roundtrip_count_columns_and_types(lake: DataLake, flawed: DatasetHandle) -> None:
    original = _flawed_rows()
    rows = lake.get_rows("flawed")
    assert len(rows) == 12  # count roundtrips exactly
    assert list(rows[0].keys()) == list(original[0].keys())  # columns + order preserved
    assert set(rows[11].keys()) == set(original[11].keys())

    # best-effort typed read-back: numeric columns -> int/float, identifiers -> str
    assert rows[0]["customer_id"] == "CUST-000"
    assert rows[0]["loan_amnt"] == 5000 and isinstance(rows[0]["loan_amnt"], int)
    assert rows[0]["int_rate"] == pytest.approx(5.1)
    assert rows[0]["recovery_amount"] == pytest.approx(1200.50)
    assert rows[10]["recovery_amount"] == 0.0
    # sentinel survives (mixed numeric/string column reads back as strings)
    assert rows[3]["credit_score"] == "?"


# --------------------------------------------------------------------- run_harness + dictionary


def test_run_harness_result_and_cache(lake: DataLake, flawed: DatasetHandle) -> None:
    # registration already ran + cached the full harness for v1
    seeded = lake.run_harness("flawed")
    assert seeded["cached"] is True
    assert seeded["version"] == 1

    fresh = lake.run_harness("flawed", refresh=True)
    assert fresh["cached"] is False
    assert isinstance(fresh, dict)
    assert fresh["industry"]  # routed industry string
    assert fresh["sub_domain"]
    assert fresh["confidence"] >= 0.0
    # full orchestrator result is carried through
    assert "routing_decision" in fresh and "primary_harness" in fresh
    assert "combined_system_prompt" in fresh
    gates = fresh["gates"]
    assert isinstance(gates, list) and gates
    assert all({"gate_id", "passed", "severity"} <= set(g) for g in gates)
    assert fresh["primary_harness"]["gate_results"] == gates
    assert isinstance(fresh["findings"], list)

    # second (default) call hits the cache and matches the fresh run
    cached_again = lake.run_harness("flawed")
    assert cached_again["cached"] is True
    assert cached_again["industry"] == fresh["industry"]
    assert [g["gate_id"] for g in cached_again["gates"]] == [g["gate_id"] for g in gates]

    # a DIFFERENT sample_rows param ALWAYS re-runs (never served from the "all" cache)
    limited = lake.run_harness("flawed", sample_rows=5)
    assert limited["cached"] is False
    assert limited["sample_rows_key"] == "limit:5"
    limited_again = lake.run_harness("flawed", sample_rows=5)
    assert limited_again["cached"] is True

    # unknown versions are refused with a clear message
    with pytest.raises(ValueError, match="no version 99"):
        lake.run_harness("flawed", version=99)


def test_dictionary_domain_notes_on_matched_leakage_column(lake: DataLake, flawed: DatasetHandle) -> None:
    dictionary = lake.dictionary("flawed")
    assert isinstance(dictionary, DataDictionary)
    assert dictionary.dataset == "flawed"
    assert dictionary.industry and dictionary.sub_domain
    assert dictionary.generated_at

    entries = {entry.name: entry for entry in dictionary.columns}
    assert set(entries) == set(_flawed_rows()[0])
    # every entry carries its profile stats
    assert entries["loan_amnt"].dtype == "numeric"
    assert entries["customer_id"].semantic_tags  # identifier-tagged

    # the harness's what_to_ignore matched the leakage column -> domain note in place
    assert entries["recovery_amount"].domain_note
    assert entries["customer_id"].domain_note  # matched by identifier guidance


# --------------------------------------------------------------------- register_file / register_url


def test_register_file_with_header_csv(lake: DataLake, tmp_path: Path) -> None:
    src = tmp_path / "cities.csv"
    with open(src, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["city", "population", "country"])
        writer.writerow(["Paris", 2148000, "France"])
        writer.writerow(["Tokyo", 13960000, "Japan"])

    handle = lake.register_file("cities", str(src), has_header=True)
    assert handle.name == "cities"
    assert handle.row_count == 2
    assert handle.column_count == 3
    rows = lake.get_rows("cities")
    assert len(rows) == 2
    assert rows[0]["city"] == "Paris"
    assert rows[1]["population"] == 13960000  # numeric coercion
    assert lake.latest_version("cities") == 1


@pytest.mark.parametrize("content", ["", "\n \t\n"])
def test_register_file_rejects_blank_content(lake: DataLake, tmp_path: Path, content: str) -> None:
    path = tmp_path / "empty.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="no rows loaded"):
        lake.register_file("empty", path)


def test_register_url_uses_tabular_io_helpers(lake: DataLake, tmp_path: Path, monkeypatch) -> None:
    """register_url must reuse tabular_io.download + tabular_io.load_rows (plumbing test, no network)."""
    payload = tmp_path / "payload.csv"
    payload.write_text("sku,units\nA-1,10\nB-2,7\n", encoding="utf-8")
    seen: dict[str, str] = {}

    def fake_download(url: str, local_path: str, timeout: int = 300, **guards) -> str:
        seen["guards"] = guards
        seen["url"] = url
        Path(local_path).write_bytes(payload.read_bytes())
        return local_path

    monkeypatch.setattr(tabular_io, "download", fake_download)
    handle = lake.register_url("skus", "https://example.test/skus.csv", has_header=True)

    assert seen["url"] == "https://example.test/skus.csv"
    assert seen["guards"]["check_url"] is check_public_url  # SSRF guard wired in
    assert seen["guards"]["max_bytes"] > 0
    assert handle.row_count == 2
    assert any(lake.downloads_dir.iterdir())  # download cache written under root/downloads
    rows = lake.get_rows("skus")
    assert rows[0]["sku"] == "A-1"
    assert rows[0]["units"] == 10
    assert rows[1]["units"] == 7


# --------------------------------------------------------------------- save_version


def test_save_version_bumps(lake: DataLake, flawed: DatasetHandle) -> None:
    rows = lake.get_rows("flawed")
    trimmed = [row for row in rows if row["default"] == 0]
    assert len(trimmed) == 8

    v2 = lake.save_version("flawed", trimmed)
    assert v2 == 2
    assert lake.latest_version("flawed") == 2
    assert (lake.datasets_dir / "flawed" / "data_v2.csv").is_file()

    assert len(lake.get_rows("flawed")) == 8  # latest reads v2
    assert len(lake.get_rows("flawed", version=1)) == 12  # old version still readable

    # save_version seeded the v2 harness cache: plain run_harness is a fast hit
    run = lake.run_harness("flawed")
    assert run["cached"] is True
    assert run["version"] == 2

    # the dictionary follows the latest version's profile
    entries = {entry.name: entry for entry in lake.dictionary("flawed").columns}
    assert set(entries) == set(_flawed_rows()[0])


# --------------------------------------------------------------------- lineage


def test_lineage_append_and_get_via_lake(lake: DataLake, flawed: DatasetHandle) -> None:
    assert lake.get_lineage("flawed") == []

    entry = lineage.new_entry(
        dataset="flawed",
        action_id="drop_leakage_columns",
        params={"columns": ["recovery_amount"]},
        rows_before=12,
        rows_after=12,
        columns_before=list(_flawed_rows()[0]),
        columns_after=[c for c in _flawed_rows()[0] if c != "recovery_amount"],
        gate_diff=[
            {"gate_id": "BNK-GATE-01", "before_passed": False, "after_passed": True, "severity": "blocker"}
        ],
        findings_diff=[{"finding_id": "f_leak", "severity": "warning", "change": "removed"}],
        emitted_code="df = df.drop(columns=['recovery_amount'])",
    )
    assert isinstance(entry, LineageEntry)
    assert entry.entry_id and entry.created_at and not entry.blocked

    lake.append_lineage(entry)
    lineage_path = lake.datasets_dir / "flawed" / "lineage.jsonl"
    assert lineage_path.is_file()
    assert lake.code_path(entry.entry_id) == lake.code_dir / f"{entry.entry_id}.py"

    got = lake.get_lineage("flawed")
    assert len(got) == 1
    assert isinstance(got[0], LineageEntry)
    assert got[0].entry_id == entry.entry_id
    assert got[0].action_id == "drop_leakage_columns"
    assert got[0].gate_diff[0]["after_passed"] is True
    assert got[0].findings_diff[0]["change"] == "removed"
    assert got[0].emitted_code.startswith("df =")

    with pytest.raises(ValueError):
        lake.append_lineage("not an entry")  # type: ignore[arg-type]


def test_gate_diff_and_findings_diff_shapes() -> None:
    before = {
        "gates": [
            {"gate_id": "G1", "passed": True, "severity": "warning"},
            {"gate_id": "G2", "passed": False, "severity": "blocker"},
        ],
        "findings": [{"finding_id": "F1", "severity": "warning"}],
    }
    after = {
        "gates": [
            {"gate_id": "G1", "passed": False, "severity": "warning"},
            {"gate_id": "G2", "passed": True, "severity": "blocker"},
            {"gate_id": "G3", "passed": False, "severity": "info"},
        ],
        "findings": [{"finding_id": "F2", "severity": "critical"}],
    }
    assert lineage.gate_diff(before, after) == [
        {"gate_id": "G1", "before_passed": True, "after_passed": False, "severity": "warning"},
        {"gate_id": "G2", "before_passed": False, "after_passed": True, "severity": "blocker"},
        {"gate_id": "G3", "before_passed": None, "after_passed": False, "severity": "info"},
    ]
    assert lineage.findings_diff(before, after) == [
        {"finding_id": "F1", "severity": "warning", "change": "removed"},
        {"finding_id": "F2", "severity": "critical", "change": "added"},
    ]
    # nested payload dicts (AgentHarnessPayload dumps) resolve too
    nested = {"primary_harness": {"gate_results": after["gates"], "real_data_findings": after["findings"]}}
    assert lineage.gate_diff(before, nested)[0]["gate_id"] == "G1"
    # unchanged state produces empty diffs
    assert lineage.gate_diff(before, before) == []
    assert lineage.findings_diff(before, before) == []


# --------------------------------------------------------------------- list_datasets


def test_list_datasets_sorted_by_name(lake: DataLake) -> None:
    tiny = [{"a": 1}, {"a": 2}]
    for name in ("zeta", "alpha", "mid"):
        lake.register_rows(name, tiny)
    handles = lake.list_datasets()
    assert [h.name for h in handles] == ["alpha", "mid", "zeta"]
    assert all(isinstance(h, DatasetHandle) for h in handles)
    assert all(h.row_count == 2 and h.latest_version == 1 for h in handles)


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "http://127.0.0.1/x.csv", "http://169.254.169.254/latest/", "ftp://example.com/a"],
)
def test_check_public_url_refuses_local_and_non_http(url: str) -> None:
    with pytest.raises(ValueError):
        check_public_url(url)
