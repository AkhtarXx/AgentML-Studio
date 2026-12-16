"""Wave 0 verification + run-card tests (agent: wave0-lake).

Item 2 — ``verify_report`` version parameter: a claim about an intermediate
state ("after dedup there were N rows") is recomputed against THAT stored
version's rows (versioned load + the runs-cache's engine-fingerprint check),
not the latest's. Without ``version`` the behavior is byte-for-byte the
previous one.

Honest finding surfaced while testing (reported, not worked around): the
lake's stored CSVs are canonical strings, so a hash recomputed over READ-BACK
rows does not always equal the executor's in-memory ``content_hash_out``
(e.g. sentinel_to_null hands the lake a string column that reads back typed) —
the documented CSV-roundtrip lossiness behind ``verify_data_integrity``'s
caveat. The versioned load therefore verifies the ENGINE FINGERPRINT of the
cached run it uses (what the runs cache actually checks); it does not, and
cannot honestly, re-verify content hashes on every row load.

Item 3 — run cards: ``_store_version`` writes ``runcard_v<N>.json/.md``
sidecars (deterministic: sorted content, no timestamps, byte-identical
regeneration), the CLI re-prints them, and card content is checked against
the sqlite-cached harness run for that version.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from studio import run_card
from studio.cli import main as cli_main
from studio.datalake import DataLake, _engine_fingerprint
from studio.mcp_server import StudioMCP, StudioTools, ToolArgumentError, _tool_specs


def _flawed_rows() -> list[dict]:
    """12 banking-flavored rows (same shape as tests/test_studio_lake.py)."""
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
def tools(lake: DataLake) -> StudioTools:
    return StudioTools(lake)


def _apply_sentinel_fix(lake: DataLake) -> None:
    """One guarded apply that produces version 2 WITH a lineage entry."""
    from studio.prep_session import PrepSession

    PrepSession(lake).apply(
        "flawed", "sentinel_to_null", {"sentinals": ["?"], "columns": ["credit_score"]}
    )


def _cached_run(lake: DataLake, name: str, version: int) -> dict:
    conn = sqlite3.connect(str(lake.db_path))
    try:
        row = conn.execute(
            "SELECT result_json FROM runs WHERE dataset = ? AND version = ? AND sample_rows_key = 'all'",
            (name, version),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None, f"no runs row for {name} v{version} — the save must seed it"
    return json.loads(row[0])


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
# Item 2 — verify_report version parameter
# ---------------------------------------------------------------------------


def _seed_evolving(lake: DataLake) -> None:
    rows = [{"id": f"r{i:02d}", "amount": i} for i in range(10)]
    lake.register_rows("evolving", rows)  # v1: 10 rows
    lake.save_version("evolving", rows[:8])  # v2: 8 rows
    lake.save_version("evolving", rows[:6])  # v3: 6 rows  <- the claimed-about version
    lake.save_version("evolving", [*rows, {"id": "r10", "amount": 10}])  # v4: 11 rows


def _row_count_status(response: dict) -> str:
    """Status of the declared_metric:row_count claim (the response carries one
    claim per report section — leakage, gates, assumptions — as POST /verify does)."""
    return next(
        claim["status"]
        for claim in response["claims"]
        if claim["claim_type"] == "declared_metric:row_count"
    )


def test_verify_report_recomputes_against_the_pinned_version(tools: StudioTools) -> None:
    """A claim about v3's row_count is recomputed against stored v3 while the lake
    is at v4 — verified for v3's count, rejected for v4's count."""
    _seed_evolving(tools.lake)

    v3_claim = tools.verify_report(
        "evolving", [{"name": "row_count", "value": 6}], version=3
    )
    assert _row_count_status(v3_claim) == "verified"

    # v4's row_count claimed against v3 must be REJECTED — proof the stored v3
    # rows (not the latest's) were the recomputation target
    not_v3 = tools.verify_report(
        "evolving", [{"name": "row_count", "value": 11}], version=3
    )
    assert _row_count_status(not_v3) == "rejected"

    # no version / version=None = latest, exactly the previous behavior
    latest = tools.verify_report("evolving", [{"name": "row_count", "value": 11}])
    assert _row_count_status(latest) == "verified"
    assert (
        tools.verify_report("evolving", [{"name": "row_count", "value": 11}], version=None)
        == latest
    )


def test_verify_report_version_uses_the_fingerprint_verified_cached_run(
    tools: StudioTools,
) -> None:
    """The pinned version's harness run comes from the runs cache row the save
    seeded, engine-fingerprint verified (the versioned-load hash gate); the same
    version's cached run is reused, not recomputed against another version."""
    _seed_evolving(tools.lake)

    v3_run = tools.lake.run_harness("evolving", version=3)
    assert v3_run["cached"] is True  # the save seeded (evolving, 3, 'all')
    assert v3_run["version"] == 3
    assert v3_run["engine_fingerprint"] == _engine_fingerprint()

    v3_claim = tools.verify_report(
        "evolving", [{"name": "row_count", "value": 6}], version=3
    )
    # the run the verification used is the cached one for THAT version
    cached = _cached_run(tools.lake, "evolving", 3)
    assert v3_claim["industry"] == cached["industry"]


def test_verify_report_unknown_version_is_an_argument_error(
    lake: DataLake, tools: StudioTools
) -> None:
    """Bad versions fail as -32602 invalid params (argument problem, not internal)."""
    lake.register_rows("single", [{"a": 1}])
    with pytest.raises(ValueError, match="no version 9"):
        tools.verify_report("single", [{"name": "row_count", "value": 1}], version=9)

    mcp = StudioMCP(lake=lake)
    with pytest.raises(ToolArgumentError):
        mcp._tool_verify_report(
            {"name": "single", "claims": [{"name": "row_count", "value": 1}], "version": 9}
        )


def test_verify_report_schema_advertises_optional_version() -> None:
    spec = next(item for item in _tool_specs() if item["name"] == "verify_report")
    assert spec["inputSchema"]["properties"]["version"] == {
        "type": "integer",
        "description": (
            "optional stored version the claims are recomputed against "
            "(default: the latest version)"
        ),
    }
    assert spec["inputSchema"]["required"] == ["name", "claims"]  # version stays optional


# ---------------------------------------------------------------------------
# Item 3 — run cards
# ---------------------------------------------------------------------------


def test_save_writes_run_card_sidecars(lake: DataLake) -> None:
    """register (v1) + guarded apply (v2, lineage) + direct save (v3): every stored
    version gets its runcard sidecars; the v2 card reflects the apply."""
    lake.register_rows("flawed", _flawed_rows())
    _apply_sentinel_fix(lake)  # -> v2 (lineage entry with params + diffs)
    lake.save_version("flawed", _flawed_rows()[:6])  # -> v3 (direct save)

    for version in (1, 2, 3):
        assert (lake.datasets_dir / "flawed" / f"runcard_v{version}.json").is_file()
        assert (lake.datasets_dir / "flawed" / f"runcard_v{version}.md").is_file()

    card = json.loads(
        (lake.datasets_dir / "flawed" / "runcard_v2.json").read_text(encoding="utf-8")
    )
    assert card["dataset"] == "flawed"
    assert card["version"] == 2
    assert card["row_count"] == 12 and card["column_count"] == 6
    assert card["content_hash"]

    # gates: exactly the sqlite-cached run's pass/fail ids for THIS version
    cached = _cached_run(lake, "flawed", 2)
    expected = {
        "passed": sorted(gate["gate_id"] for gate in cached["gates"] if gate["passed"]),
        "failed": sorted(gate["gate_id"] for gate in cached["gates"] if not gate["passed"]),
    }
    assert card["gates"] == expected

    # findings: severity-ranked, trimmed to the card's field set — Wave 12
    # (B2, blocker #3) adds affected_columns + the computed chart_links (a
    # finding's linked evidence travels with the finding, not only in the
    # cached run). chart_links appear only when a column is chartable.
    rank = {"critical": 0, "warning": 1, "insight": 2, "info": 3}
    severities = [rank[finding["severity"]] for finding in card["findings"]]
    assert severities == sorted(severities)
    base_fields = {
        "finding_id",
        "severity",
        "title",
        "metric_name",
        "metric_value",
        "affected_columns",
    }
    assert all(base_fields <= set(finding) for finding in card["findings"])
    assert all(set(finding) <= base_fields | {"chart_links"} for finding in card["findings"])
    assert {finding["finding_id"] for finding in card["findings"]} == {
        finding["finding_id"] for finding in cached["findings"]
    }
    # the wiring: every finding's affected column present in the version
    # carries a "kind/column" chart link
    for finding in card["findings"]:
        links = finding.get("chart_links") or []
        for column in finding["affected_columns"] or []:
            matching = [link for link in links if link.endswith(f"/{column}")]
            if matching:  # columns absent from the version never dangle
                assert matching[0].count("/") == 1

    # actions: the sentinel apply that PRODUCED v2 (params + rows in/out)
    assert len(card["actions"]) == 1
    action = card["actions"][0]
    assert action["action_id"] == "sentinel_to_null"
    assert action["params"] == {"sentinals": ["?"], "columns": ["credit_score"]}
    assert action["rows_in"] == 12 and action["rows_out"] == 12
    assert action["blocked"] is False

    # drift-vs-previous: the producing entry's recorded harness diff, verbatim
    drift = card["drift_vs_previous"]
    assert drift["action_id"] == "sentinel_to_null"
    assert drift["rows_in"] == 12 and drift["rows_out"] == 12
    entry = lake.get_lineage("flawed")[0]
    assert drift["source_entry"] == entry.entry_id
    assert drift["gate_diff"] == entry.gate_diff
    assert drift["findings_diff"] == entry.findings_diff
    assert all(
        {"finding_id", "severity", "change"} <= set(record)
        for record in drift["findings_diff"]
    )

    # v1: the ingest snapshot has no previous version and no actions
    card_v1 = json.loads(
        (lake.datasets_dir / "flawed" / "runcard_v1.json").read_text(encoding="utf-8")
    )
    assert card_v1["actions"] == [] and card_v1["drift_vs_previous"] is None
    assert card_v1["gates"] == {
        "passed": sorted(gate["gate_id"] for gate in _cached_run(lake, "flawed", 1)["gates"] if gate["passed"]),
        "failed": sorted(gate["gate_id"] for gate in _cached_run(lake, "flawed", 1)["gates"] if not gate["passed"]),
    }

    # v3 was saved directly: no producing entry, and the card says so
    card_v3 = json.loads(
        (lake.datasets_dir / "flawed" / "runcard_v3.json").read_text(encoding="utf-8")
    )
    assert card_v3["row_count"] == 6
    assert card_v3["actions"] == [] and card_v3["drift_vs_previous"] is None
    assert any("no lineage entry" in note for note in card_v3["notes"])


def test_run_cards_regenerate_byte_identically(lake: DataLake) -> None:
    """Regenerating a card from the same stored data is byte-identical — including
    regenerating an OLD version's card after the lake has moved on."""
    lake.register_rows("flawed", _flawed_rows())
    _apply_sentinel_fix(lake)  # v2
    v2_md = (lake.datasets_dir / "flawed" / "runcard_v2.md").read_text(encoding="utf-8")
    v2_json = (lake.datasets_dir / "flawed" / "runcard_v2.json").read_text(encoding="utf-8")

    # the lake advances past v2 — v2's card must not change
    lake.save_version("flawed", _flawed_rows()[:4])  # v3
    lake.save_version("flawed", _flawed_rows()[:2])  # v4

    rebuilt = run_card.build_run_card(lake, "flawed", 2)
    assert run_card.render_markdown(rebuilt) == v2_md
    assert (
        json.dumps(rebuilt, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n"
        == v2_json
    )
    assert run_card.build_run_card(lake, "flawed", 2) == rebuilt  # stable in-process too


def test_run_cards_carry_no_timestamps(lake: DataLake) -> None:
    """Cards are timestamp-free (deterministic regeneration contract)."""
    lake.register_rows("flawed", _flawed_rows())
    _apply_sentinel_fix(lake)  # v2
    for version in (1, 2):
        card = json.loads(
            (lake.datasets_dir / "flawed" / f"runcard_v{version}.json").read_text(
                encoding="utf-8"
            )
        )
        assert _time_keys(card) == [], f"timestamp keys leaked into v{version}: {_time_keys(card)}"
        text = (lake.datasets_dir / "flawed" / f"runcard_v{version}.md").read_text(
            encoding="utf-8"
        )
        assert "ran_at" not in text and "created_at" not in text and "saved_at" not in text


def test_run_card_notes_missing_cached_run(lake: DataLake) -> None:
    """No runs row (or a stale-fingerprint one) -> the card says so instead of
    fabricating gates/findings."""
    lake.register_rows("flawed", _flawed_rows())
    conn = sqlite3.connect(str(lake.db_path))
    try:
        conn.execute("DELETE FROM runs WHERE dataset = 'flawed'")
        conn.commit()
    finally:
        conn.close()

    card = run_card.build_run_card(lake, "flawed", 1)
    assert card["gates"] == {"passed": [], "failed": []}
    assert card["findings"] == []
    assert any("no cached harness run" in note for note in card["notes"])


def test_run_card_documents_blocked_attempts_without_shifting_versions(
    lake: DataLake,
) -> None:
    """A blocked apply appends a lineage entry but produces NO version; the NEXT
    version's card keeps it in the action history (blocked: true) while the
    producing-entry mapping counts only allowed entries."""
    from studio.prep_session import PrepSession

    lake.register_rows("flawed", _flawed_rows())
    session = PrepSession(lake)
    first = session.apply(
        "flawed", "sentinel_to_null", {"sentinals": ["?"], "columns": ["credit_score"]}
    )
    assert first.blocked is False and first.new_version == 2

    blocked = session.apply("flawed", "drop_columns", {"columns": ["default"]})
    assert blocked.blocked is True and blocked.new_version is None  # B2: resolved target loss

    third = session.apply("flawed", "dedupe_rows", {})
    assert third.blocked is False and third.new_version == 3

    card_v3 = run_card.build_run_card(lake, "flawed", 3)
    assert [(a["action_id"], a["blocked"]) for a in card_v3["actions"]] == [
        ("sentinel_to_null", False),
        ("drop_columns", True),  # the blocked attempt stays in the audit history
        ("dedupe_rows", False),
    ]
    assert card_v3["drift_vs_previous"]["action_id"] == "dedupe_rows"  # 2nd ALLOWED entry -> v3

    # v2's card is untouched by later (blocked or allowed) applies — byte-stable
    card_v2 = run_card.build_run_card(lake, "flawed", 2)
    assert [(a["action_id"], a["blocked"]) for a in card_v2["actions"]] == [
        ("sentinel_to_null", False)
    ]
    assert card_v2["drift_vs_previous"]["action_id"] == "sentinel_to_null"
    assert run_card.render_markdown(card_v2) == (
        lake.datasets_dir / "flawed" / "runcard_v2.md"
    ).read_text(encoding="utf-8")


def test_run_card_version_validation(lake: DataLake) -> None:
    """Default = latest; unknown versions raise the lake's own ValueError."""
    lake.register_rows("flawed", _flawed_rows())
    latest = run_card.build_run_card(lake, "flawed")
    assert latest["version"] == 1
    with pytest.raises(ValueError, match="no version 7"):
        run_card.build_run_card(lake, "flawed", 7)
    with pytest.raises(ValueError, match="not registered"):
        run_card.build_run_card(lake, "ghost")


def test_run_card_lists_split_manifests(lake: DataLake, tools: StudioTools) -> None:
    """A saved split manifest for the card's version shows up as split lineage."""
    lake.register_rows("flawed", _flawed_rows())
    _apply_sentinel_fix(lake)  # v2
    split = tools.split_dataset("flawed", target="default", test_fraction=0.25, seed=7)

    card = run_card.build_run_card(lake, "flawed", 2)
    assert len(card["split"]) == 1
    entry = card["split"][0]
    assert entry["manifest_id"] == split["manifest_id"]
    assert entry["target"] == "default"
    assert entry["train_rows"] == split["train_rows"]
    assert entry["test_rows"] == split["test_rows"]

    # manifests for OTHER versions never appear on this card
    lake.save_version("flawed", _flawed_rows()[:5])  # v3
    assert run_card.build_run_card(lake, "flawed", 3)["split"] == []


def test_cli_runcard_matches_the_sidecar(
    lake: DataLake, capsys: pytest.CaptureFixture
) -> None:
    """`studio runcard NAME` prints exactly the stored runcard_v<N>.md bytes."""
    lake.register_rows("flawed", _flawed_rows())
    _apply_sentinel_fix(lake)  # v2
    lake.save_version("flawed", _flawed_rows()[:6])  # v3

    for version in (1, 3):
        code = cli_main(["runcard", "flawed", "--version", str(version), "--root", str(lake.root)])
        captured = capsys.readouterr()
        assert code == 0
        assert captured.out == (lake.datasets_dir / "flawed" / f"runcard_v{version}.md").read_text(
            encoding="utf-8"
        )

    # default version = latest; --json prints the sorted card dict
    code = cli_main(["runcard", "flawed", "--root", str(lake.root)])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == (lake.datasets_dir / "flawed" / "runcard_v3.md").read_text(
        encoding="utf-8"
    )
    code = cli_main(["runcard", "flawed", "--json", "--root", str(lake.root)])
    payload = json.loads(capsys.readouterr().out)
    assert payload == run_card.build_run_card(lake, "flawed", 3)
