"""Wave 1, Item 1 — answer receipts: the envelope on every MCP tool response.

The panel's #1 consensus (R2 #7, R4 #1): every dataset-scoped MCP tool
response carries ONE provenance envelope {tool, dataset, version,
content_hash, engine_fingerprint, gate_summary, ran_at} — built at the single
choke point (``StudioMCP._tools_call``), never per row. Determinism rule:
``ran_at`` lives ONLY in the live envelope; stored artifacts stay
timestamp-free. ``verify_report`` authenticates receipts against stored state
(genuine -> verified, fabricated/mismatched -> rejected), and the
"churn = 4.2%" acceptance chain: an answer's number, its receipt, and
``verify_report`` recomputation all agree on the same stored version.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio.datalake import DataLake
from studio.mcp_server import StudioMCP, ToolArgumentError
from studio.receipts import RECEIPT_TOOLS, build_receipt, verify_receipt

# The same 42-row flawed BANKING fixture as tests/test_studio_mcp_cli.py
# (group key + '?' sentinels + leakage column + binary target + duplicates).


def _flawed_rows() -> list[dict]:
    rows: list[dict] = []
    for i in range(40):
        rows.append(
            {
                "group_id": f"G{i % 5 + 1}",
                "loan_amnt": 5000 + 250 * i,
                "int_rate": 5.1 + 0.7 * i,
                "credit_score": "?" if i % 5 in (2, 3) else 600 + 12 * i,
                "recoveries": (900 + 40 * i) if i % 4 == 0 else 0.0,
                "default": 1 if i % 4 == 0 else 0,
            }
        )
    rows.append(dict(rows[2]))
    rows.append(dict(rows[3]))
    return rows


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("flawed", _flawed_rows(), target="default")
    return lake


@pytest.fixture()
def mcp(lake: DataLake, tmp_path: Path) -> StudioMCP:
    return StudioMCP(lake=lake, ingest_root=tmp_path)


def _call(mcp: StudioMCP, name: str, arguments: dict) -> dict:
    return json.loads(
        mcp._tools_call({"name": name, "arguments": arguments})["content"][0]["text"]
    )


def _write_csv(tmp_path: Path) -> Path:
    import csv

    path = tmp_path / "flawed2.csv"
    fields = ["group_id", "loan_amnt", "int_rate", "credit_score", "recoveries", "default"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_flawed_rows())
    return path


# ---------------------------------------------------------------------------
# the envelope on every dataset-scoped tool
# ---------------------------------------------------------------------------

ENVELOPE_FIELDS = {"tool", "dataset", "version", "content_hash", "engine_fingerprint",
                   "gate_summary", "ran_at"}


def _assert_envelope(receipt: dict, tool: str, dataset: str = "flawed",
                     version: int | None = None) -> None:
    assert set(receipt) == ENVELOPE_FIELDS, f"{tool}: {sorted(receipt)}"
    assert receipt["tool"] == tool
    assert receipt["dataset"] == dataset
    assert isinstance(receipt["version"], int) and receipt["version"] >= 1
    if version is not None:
        assert receipt["version"] == version
    # 12-hex prefixes of the stored hash / engine fingerprint
    assert len(receipt["content_hash"]) == 12 and int(receipt["content_hash"], 16) >= 0
    assert len(receipt["engine_fingerprint"]) == 12
    summary = receipt["gate_summary"]
    assert isinstance(summary["passed"], int)
    assert isinstance(summary["failed_by_severity"], dict)
    assert "ran_at" in receipt and "T" in receipt["ran_at"]


def test_every_dataset_scoped_tool_response_carries_the_envelope(
    mcp: StudioMCP, lake: DataLake, tmp_path: Path, monkeypatch
) -> None:
    """One envelope per response on sample data: every dataset-scoped tool."""
    # ingest_file (a real file under the ingest root)
    ingested = _call(mcp, "ingest_file", {"name": "flawed2", "path": str(_write_csv(tmp_path))})
    _assert_envelope(ingested["receipt"], "ingest_file", "flawed2", version=1)

    # ingest_url offline: the tool path is exercised with the lake's offline
    # in-memory registration (no network in tests); the envelope is attached
    # at the boundary regardless of the transport.
    monkeypatch.setattr(
        mcp.tools, "ingest_url",
        lambda name, url, replace=False, load_kwargs=None, target=None:
            lake.register_rows(name, _flawed_rows(), replace=replace, target=target).model_dump(),
    )
    from_url = _call(mcp, "ingest_url", {"name": "flawed3", "url": "file://offline.csv"})
    _assert_envelope(from_url["receipt"], "ingest_url", "flawed3", version=1)

    for tool, arguments, version in (
        ("explore_dataset", {"name": "flawed"}, None),
        ("get_dictionary", {"name": "flawed"}, None),
        ("run_harness", {"name": "flawed"}, 1),
        ("query_dataset", {"name": "flawed", "sql": "SELECT COUNT(*) AS n FROM data"}, 1),
        ("make_chart", {"name": "flawed", "kind": "histogram", "columns": ["loan_amnt"]}, 1),
        ("verify_report", {"name": "flawed", "claims": [{"name": "row_count", "value": 42}]}, 1),
        ("ml_test_score", {"name": "flawed"}, 1),
        ("audit_bundle", {"name": "flawed"}, 1),
    ):
        result = _call(mcp, tool, arguments)
        assert isinstance(result, dict) and "receipt" in result, tool
        _assert_envelope(result["receipt"], tool, version=version)

    # list results are wrapped: one envelope + items, never per row
    suggestions = _call(mcp, "suggest_actions", {"name": "flawed"})
    _assert_envelope(suggestions["receipt"], "suggest_actions")
    assert suggestions["items"] and all("action_id" in item for item in suggestions["items"])

    lineage = _call(mcp, "get_lineage", {"name": "flawed"})
    _assert_envelope(lineage["receipt"], "get_lineage")
    assert lineage["items"] == []  # ingest snapshot: no entries yet

    # split + train carry the envelope too (train pins the TRAINED version)
    split = _call(mcp, "split_dataset", {"name": "flawed", "target": "default"})
    _assert_envelope(split["receipt"], "split_dataset", version=1)
    trained = _call(mcp, "train_model", {
        "name": "flawed", "manifest_id": split["manifest_id"],
        "config": {"task": "classification", "features": ["loan_amnt", "int_rate"]},
    })
    _assert_envelope(trained["receipt"], "train_model", version=1)

    # compare_versions: two stored versions
    lake.save_version("flawed", _flawed_rows()[:10])
    compared = _call(mcp, "compare_versions", {"name": "flawed", "reference_version": 1})
    _assert_envelope(compared["receipt"], "compare_versions")


def test_inventory_tools_carry_no_envelope(mcp: StudioMCP) -> None:
    """ping/list_datasets/list_actions are lake-wide: one envelope describes
    ONE dataset, so these stay envelope-free (documented exemption)."""
    assert _call(mcp, "ping", {}) == {"pong": True}
    listed = _call(mcp, "list_datasets", {})
    assert listed and all("receipt" not in item for item in listed)
    assert all("receipt" not in item for item in _call(mcp, "list_actions", {}))


def test_envelope_receipt_matches_stored_state(mcp: StudioMCP, lake: DataLake) -> None:
    """The envelope's hash/fingerprint/gate counts are the recomputed truth."""
    summary = _call(mcp, "run_harness", {"name": "flawed"})
    receipt = summary["receipt"]
    stored = build_receipt(lake, "run_harness", "flawed", include_ran_at=False)
    assert receipt["content_hash"] == stored["content_hash"]
    assert receipt["engine_fingerprint"] == stored["engine_fingerprint"]
    assert receipt["gate_summary"] == stored["gate_summary"]
    # gate counts match the cached run the tool summarized
    run = lake._load_run("flawed", 1, "all")
    gates = run["gates"]
    assert receipt["gate_summary"]["passed"] == sum(1 for gate in gates if gate["passed"])
    assert sum(receipt["gate_summary"]["failed_by_severity"].values()) == \
        sum(1 for gate in gates if not gate["passed"])
    # the harness summary itself already carries run-level fields besides the receipt
    assert summary["gates_total"] == len(gates)


def test_ran_at_is_live_only_and_stored_artifacts_stay_timestamp_free(
    mcp: StudioMCP, lake: DataLake
) -> None:
    """Determinism rule: ran_at appears ONLY in the live response envelope."""
    import studio.receipts as receipts_module

    first = _call(mcp, "run_harness", {"name": "flawed"})["receipt"]["ran_at"]
    second = _call(mcp, "run_harness", {"name": "flawed"})["receipt"]["ran_at"]
    assert first and second  # live envelopes always carry it
    # stored/replayed artifacts never do
    stored = build_receipt(lake, "run_harness", "flawed", include_ran_at=False)
    assert "ran_at" not in stored
    bundle = _call(mcp, "audit_bundle", {"name": "flawed"})["bundle"]
    assert "ran_at" not in json.dumps(bundle)
    # the memoized content hash is stable across calls
    assert receipts_module.full_content_hash(lake, "flawed", 1) == \
        receipts_module.full_content_hash(lake, "flawed", 1)


# ---------------------------------------------------------------------------
# verify_report receipt authentication (the enforcement backstop)
# ---------------------------------------------------------------------------

def test_verify_report_authenticates_receipts(mcp: StudioMCP) -> None:
    summary = _call(mcp, "run_harness", {"name": "flawed"})
    genuine = summary["receipt"]

    fabricated_hash = {**genuine, "content_hash": "deadbeef1234"}
    fabricated_version = {**genuine, "version": 99}
    foreign_engine = {**genuine, "engine_fingerprint": "000000000000"}
    drifted_gates = {**genuine, "gate_summary": {**genuine["gate_summary"], "passed": 99999}}

    response = _call(mcp, "verify_report", {
        "name": "flawed",
        "claims": [{"name": "row_count", "value": 42}],
        "receipts": [genuine, fabricated_hash, fabricated_version,
                     foreign_engine, drifted_gates],
    })
    checks = response["receipt_checks"]["checks"]
    assert [check["status"] for check in checks] == \
        ["verified", "rejected", "rejected", "rejected", "rejected"]
    assert response["receipt_checks"]["summary"] == {"verified": 1, "rejected": 4}
    assert checks[1]["problems"] == [
        "content_hash: claimed 'deadbeef1234' does not match the stored version's hash "
        f"'{genuine['content_hash']}'"
    ]
    assert any("has no version 99" in problem for problem in checks[2]["problems"])
    assert any("engine's fingerprint" in problem for problem in checks[3]["problems"])
    assert any("gate_summary" in problem for problem in checks[4]["problems"])
    # each rejected check carries the recomputed truth
    assert checks[1]["recomputed"]["dataset"] == "flawed"

    with pytest.raises(ToolArgumentError):
        mcp._tool_verify_report({"name": "flawed", "claims": [], "receipts": "not-a-list"})


def test_verify_receipt_rejects_non_object_and_unknown_dataset(mcp: StudioMCP) -> None:
    assert verify_receipt(mcp.tools.lake, "not-a-receipt")["status"] == "rejected"
    ghost = verify_receipt(mcp.tools.lake, {"dataset": "ghost", "version": 1})
    assert ghost["status"] == "rejected"
    assert any("dataset" in problem for problem in ghost["problems"])


# ---------------------------------------------------------------------------
# the "churn = 4.2%" acceptance chain: answer number -> receipt -> recomputation
# ---------------------------------------------------------------------------

def test_cited_number_receipt_chain_reproduces_via_verify_report(mcp: StudioMCP) -> None:
    """An agent answer citing a dataset number carries a receipt whose
    recomputation via verify_report reproduces the number — and a fabricated
    receipt for that same number is rejected."""
    # the agent's tool call produces the number AND the receipt
    explored = _call(mcp, "get_dictionary", {"name": "flawed"})
    receipt = explored["receipt"]
    row_count = next(handle["row_count"] for handle in _call(mcp, "list_datasets", {})
                     if handle["name"] == "flawed")
    assert row_count == 42

    # verify_report recomputes the cited number on the receipt's pinned version
    response = _call(mcp, "verify_report", {
        "name": receipt["dataset"],
        "version": receipt["version"],
        "claims": [{"name": "row_count", "value": row_count}],
        "receipts": [receipt],
    })
    claim = next(claim for claim in response["claims"]
                 if claim["claim_type"] == "declared_metric:row_count")
    assert claim["status"] == "verified"  # the number reproduces
    assert response["receipt_checks"]["summary"]["verified"] == 1  # the receipt is genuine

    # the same number with a FABRICATED receipt: the number may verify, the
    # receipt never does — it cannot enter the deck "verified"
    fabricated = {**receipt, "content_hash": "0ff1ce000000"}
    response2 = _call(mcp, "verify_report", {
        "name": "flawed", "version": receipt["version"],
        "claims": [{"name": "row_count", "value": row_count}],
        "receipts": [fabricated],
    })
    claim2 = next(claim for claim in response2["claims"]
                  if claim["claim_type"] == "declared_metric:row_count")
    assert claim2["status"] == "verified"
    assert response2["receipt_checks"]["summary"] == {"verified": 0, "rejected": 1}


def test_receipt_tools_registry_matches_tool_specs(mcp: StudioMCP) -> None:
    """Every advertised tool is either envelope-bearing or explicitly exempt."""
    advertised = {spec["name"] for spec in mcp._specs}
    exempt = advertised - RECEIPT_TOOLS
    assert exempt == {"ping", "list_datasets", "list_actions"}  # documented exemption
    assert RECEIPT_TOOLS - {"sync_warehouse"} <= advertised  # sync_warehouse is config-gated
