"""Wave 1, Item 4 — finance auditor bundle export (R4 #6).

One replayable evidence artifact per (dataset, version): receipts for every
included number, gate failures as the flagged exceptions, deterministic
/verify recomputation of the headline numbers, and the lineage chain
reference. Byte-identical regeneration; stored artifacts timestamp-free;
positioned as an evidence artifact FOR auditors, never "audited" (Brex's
unlabeled "99.7%" is the anti-pattern). The planted-overbilling replay: one
VCH-702-style price-variance line shows as the flagged exception rather than
being coded.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio.datalake import DataLake
from studio.mcp_server import StudioMCP
from studio.receipts import BUNDLE_DISCLAIMER, build_audit_bundle, export_audit_bundle


def _p2p_rows() -> list[dict]:
    """10 PO-backed invoice lines with ONE planted overbilling line
    (VCH-702: 5,120.00 billed against a 4,200.00 PO, +21.9% > 10% tolerance)
    — the same planting as the swarm suite's R3-20 fixture."""
    seed = [(f"VCH-70{i}", f"PO-91{i}", f"GR-55{i}", f"INV-44{i}", f"VEND-62{i}", 2350.75 * i)
            for i in range(5, 11)]
    rows = [
        {"voucher_id": "VCH-701", "po_number": "PO-9101", "grn_number": "GR-5501",
         "invoice_number": "INV-44101", "vendor_id": "VEND-6101", "invoice_date": "2026-04-02",
         "po_amount": 18500.00, "grn_amount": 18500.00, "invoice_amount": 18500.00,
         "payment_status": "Paid"},
        {"voucher_id": "VCH-702", "po_number": "PO-9102", "grn_number": "GR-5502",
         "invoice_number": "INV-44102", "vendor_id": "VEND-6101", "invoice_date": "2026-04-03",
         "po_amount": 4200.00, "grn_amount": 4200.00, "invoice_amount": 5120.00,
         "payment_status": "Paid"},
        {"voucher_id": "VCH-703", "po_number": "PO-9103", "grn_number": "GR-5503",
         "invoice_number": "INV-44103", "vendor_id": "VEND-6102", "invoice_date": "2026-04-06",
         "po_amount": 9800.00, "grn_amount": 9800.00, "invoice_amount": 9800.00,
         "payment_status": "Paid"},
        {"voucher_id": "VCH-704", "po_number": "PO-9104", "grn_number": "GR-5504",
         "invoice_number": "INV-44104", "vendor_id": "VEND-6102", "invoice_date": "2026-04-07",
         "po_amount": 6400.00, "grn_amount": 6400.00, "invoice_amount": 6400.00,
         "payment_status": "Paid"},
    ]
    rows += [
        {"voucher_id": vch, "po_number": po, "grn_number": grn, "invoice_number": inv,
         "vendor_id": vend, "invoice_date": "2026-04-10", "po_amount": amount,
         "grn_amount": amount, "invoice_amount": amount, "payment_status": "Paid"}
        for vch, po, grn, inv, vend, amount in seed
    ]
    return rows


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("p2p", _p2p_rows())
    return lake


def _time_keys(value, prefix: str = "") -> list[str]:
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
# byte-identical regeneration, timestamp-free storage
# ---------------------------------------------------------------------------


def test_bundle_regenerates_byte_identically(lake: DataLake, tmp_path: Path) -> None:
    first = export_audit_bundle(lake, "p2p")
    first_json = Path(first["json_path"]).read_bytes()
    first_md = Path(first["markdown_path"]).read_bytes()

    second = export_audit_bundle(lake, "p2p")
    assert Path(second["json_path"]).read_bytes() == first_json
    assert Path(second["markdown_path"]).read_bytes() == first_md
    assert second["sha256"] == first["sha256"]

    # the lake advances past v1 — v1's bundle must not change
    lake.save_version("p2p", _p2p_rows()[:5])
    stale = export_audit_bundle(lake, "p2p", 1)
    assert Path(stale["json_path"]).read_bytes() == first_json
    assert Path(stale["markdown_path"]).read_bytes() == first_md

    # delete + regenerate from stored state alone
    Path(first["json_path"]).unlink()
    Path(first["markdown_path"]).unlink()
    rebuilt = export_audit_bundle(lake, "p2p", 1)
    assert Path(rebuilt["json_path"]).read_bytes() == first_json

    # in-process build equals the stored bytes (sorted keys, deterministic)
    bundle = build_audit_bundle(lake, "p2p", 1)
    assert json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n" \
        == first_json.decode("utf-8")


def test_bundle_is_timestamp_free(lake: DataLake) -> None:
    bundle = build_audit_bundle(lake, "p2p")
    assert _time_keys(bundle) == [], f"timestamp keys leaked into the bundle: {_time_keys(bundle)}"
    text = json.dumps(bundle)
    assert "ran_at" not in text and "created_at" not in text


# ---------------------------------------------------------------------------
# receipts for every included number; the flagged exception
# ---------------------------------------------------------------------------


def test_planted_overbilling_line_is_the_flagged_exception(lake: DataLake) -> None:
    bundle = build_audit_bundle(lake, "p2p")

    failures = bundle["flagged_exceptions"]["gate_failures"]
    assert len(failures) == 1
    overbilling = failures[0]
    assert overbilling["gate_id"] == "three_way_match_bypass"
    assert "overbilling=$920.00" in overbilling["details"]
    assert "invoice_amount=5,120.00 > po_amount=4,200.00" in overbilling["details"]
    assert set(overbilling["affected_columns"]) >= {"po_amount", "invoice_amount"}
    assert overbilling["evidence"]["price_variance_count"] == 1

    # every section that states numbers carries the provenance receipt
    receipt_fields = {"tool", "dataset", "version", "content_hash", "engine_fingerprint",
                     "gate_summary"}
    for section in ("data_identity", "flagged_exceptions", "verified_numbers", "lineage"):
        receipt = bundle[section]["receipt"]
        assert set(receipt) == receipt_fields, section  # no ran_at in stored receipts
        assert receipt["dataset"] == "p2p" and receipt["version"] == 1

    # the bundle's numbers are the recomputed truth
    identity = bundle["data_identity"]
    assert identity["row_count"] == 10 and identity["column_count"] == 10
    assert len(identity["content_hash"]) == 64  # full hash in the stored artifact


def test_bundle_verify_recomputes_the_headline_numbers(lake: DataLake) -> None:
    bundle = build_audit_bundle(lake, "p2p")
    verify = bundle["verified_numbers"]["verify"]
    statuses = {
        claim["claim_type"]: claim["status"]
        for claim in verify["claims"]
        if str(claim["claim_type"]).startswith("declared_metric")
    }
    assert statuses == {"declared_metric:row_count": "verified",
                        "declared_metric:column_count": "verified"}
    assert verify["summary"]["verified"] >= 2


def test_bundle_carries_the_lineage_chain_reference(lake: DataLake) -> None:
    bundle = build_audit_bundle(lake, "p2p", 1)
    reference = bundle["lineage"]["reference"]
    assert reference["integrity"]["data_valid"] is True
    # v1 is the ingest snapshot: no producing entries, nothing to re-verify
    assert reference["integrity"]["checked_versions"] == 0
    assert reference["entries"] == []

    # one allowed action -> a real chain entry the bundle references and re-verifies
    from studio.prep_session import PrepSession

    PrepSession(lake).apply("p2p", "dedupe_rows", {})
    bundle_v2 = build_audit_bundle(lake, "p2p", 2)
    reference_v2 = bundle_v2["lineage"]["reference"]
    assert reference_v2["integrity"]["checked_versions"] == 1
    assert reference_v2["integrity"]["data_valid"] is True
    assert len(reference_v2["entries"]) == 1
    entry = reference_v2["entries"][0]
    assert entry["action_id"] == "dedupe_rows" and entry["content_hash_out"]

    # a tampered lineage chain breaks the bundle build loudly (never silent)
    chain = Path(lake._dataset_dir("p2p")) / "lineage.jsonl"
    lines = chain.read_text(encoding="utf-8").splitlines()
    assert lines, "the dedupe apply must have appended a lineage entry"
    entry = json.loads(lines[-1])
    entry["action_id"] = "tampered"  # invalidates the entry hash -> chain broken
    chain.write_text("\n".join([*lines[:-1], json.dumps(entry)]) + "\n", encoding="utf-8")
    with pytest.raises(Exception, match="[Ll]ineage"):
        build_audit_bundle(lake, "p2p")


# ---------------------------------------------------------------------------
# honest positioning: evidence artifact, never "audited"
# ---------------------------------------------------------------------------


def test_disclaimer_positions_the_bundle_honestly(lake: DataLake) -> None:
    bundle = build_audit_bundle(lake, "p2p")
    assert bundle["disclaimer"] == BUNDLE_DISCLAIMER
    assert "Evidence artifact for auditors" in bundle["disclaimer"]
    assert "NOT an audit opinion" in bundle["disclaimer"]
    assert "NOT 'audited'" in bundle["disclaimer"]

    # the markdown says it once, in the disclaimer — nowhere else
    export = export_audit_bundle(lake, "p2p")
    markdown = Path(export["markdown_path"]).read_text(encoding="utf-8")
    assert markdown.count("audited") == 1 and "NOT 'audited'" in markdown
    assert markdown.startswith("# Audit bundle - p2p v1")


# ---------------------------------------------------------------------------
# MCP exposure
# ---------------------------------------------------------------------------


def test_audit_bundle_is_an_mcp_tool(lake: DataLake, tmp_path: Path) -> None:
    mcp = StudioMCP(lake=lake, ingest_root=tmp_path)

    spec = next(item for item in mcp._specs if item["name"] == "audit_bundle")
    assert spec["annotations"] == {"readOnlyHint": False, "destructiveHint": False}
    assert "never" in spec["description"] and "'audited'" in spec["description"]

    result = json.loads(mcp._tools_call({"name": "audit_bundle", "arguments": {"name": "p2p"}})
                         ["content"][0]["text"])
    assert result["sha256"] and result["bundle"]["dataset"] == "p2p"
    # the live response envelope rides along (with ran_at; the FILES carry the
    # timestamp-free receipts)
    assert result["receipt"]["tool"] == "audit_bundle"
    assert "ran_at" in result["receipt"]
    assert "ran_at" not in json.dumps(result["bundle"])

    with pytest.raises(Exception, match="no version 9"):
        mcp._tool_audit_bundle({"name": "p2p", "version": 9})
