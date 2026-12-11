"""Wave 2 evals batch, Item 3 — dbt-eval SQL assertion grammar (R4 #8).

``query_dataset`` is a read-only single-SELECT sandbox, but ``/verify``'s
metric registry is fixed-name-only (``verification.py``), so the dbt-evals
pattern (assertions on agent SQL — dbt shipped evals Dec 2026, Report 18
F6) could not be expressed. A stored eval claim may now carry
``{sql (the assertion's ground-truth definition), expected: {row_count /
cell values / tolerance}}``; grading re-executes the ground truth through
the SAME sandbox on the target version and compares the agent's SQL result
against it — order-insensitively, with float tolerance — so grading on a
HELD-OUT LATER version defeats literal-paste gaming while correct SQL keeps
passing (the versioned lake's advantage over dbt Wizard, R4 #8's risk).

Acceptance chains locked here:

* the is_demo failure (Report 09 F30: an agent SQL ignoring the demo flag
  mis-counted active users): the stored assertion PASSES the agent's SQL on
  the vet version and REJECTS it on the held-out version, deterministically;
* an agent that hardcodes the literal expected table passes on the vet
  version and fails on the later one, while the correct query passes both;
* order-insensitivity + float tolerance; clean SQL passes;
* malformed SQL is unverifiable, never a crash; assertion SQL runs under
  the exact same resource caps as query_dataset (same DataLake.query call);
* the save-path re-verification keeps a computable assertion verified
  across data movement (grading recomputes the truth per version) and
  flips it to unverifiable only when the SQL breaks on the new version.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio import eval_sets
from studio.datalake import DataLake
from studio.mcp_server import StudioMCP, ToolArgumentError

# ---------------------------------------------------------------------------
# fixtures: the users lake — v3 has no demo rows; v4 (the held-out save) adds
# 2 active demo users and 1 active real user; v5 drops the is_demo column.
# ---------------------------------------------------------------------------

TRUTH_SQL = "SELECT COUNT(*) AS active_users FROM data WHERE active = 1 AND is_demo = 0"
DEMO_IGNORING_SQL = "SELECT COUNT(*) AS active_users FROM data WHERE active = 1"
LITERAL_PASTE_SQL = "SELECT 8 AS active_users"


def _users_v3() -> list[dict]:
    # 10 users, 8 active, none flagged demo: ignoring is_demo is HARMLESS here
    return [
        {"user_id": i, "active": 1 if i < 8 else 0, "is_demo": 0}
        for i in range(10)
    ]


def _users_v4() -> list[dict]:
    rows = _users_v3()
    rows += [
        {"user_id": 10, "active": 1, "is_demo": 1},  # a demo user
        {"user_id": 11, "active": 1, "is_demo": 1},  # a demo user
        {"user_id": 12, "active": 1, "is_demo": 0},  # a real user
    ]
    return rows


def _users_v5() -> list[dict]:
    # schema change: the is_demo column is gone — the stored assertion breaks
    return [{"user_id": i, "active": 1} for i in range(5)]


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("users", _users_v3())  # v1
    lake.save_version("users", _users_v3())   # v2
    lake.save_version("users", _users_v3())   # v3 — the vet version
    return lake


@pytest.fixture()
def mcp(lake: DataLake, tmp_path: Path) -> StudioMCP:
    return StudioMCP(lake=lake, ingest_root=tmp_path)


def _call(mcp: StudioMCP, name: str, arguments: dict) -> dict:
    return json.loads(
        mcp._tools_call({"name": name, "arguments": arguments})["content"][0]["text"]
    )


def _add_default_assertion(lake: DataLake) -> dict:
    return eval_sets.add_sql_claim(lake, "users", sql=TRUTH_SQL)


# ---------------------------------------------------------------------------
# add_sql_claim — vet-time behavior, idempotence, refusal of the unstoreable
# ---------------------------------------------------------------------------


def test_add_sql_claim_captures_the_expected_snapshot_and_vets_it(lake: DataLake) -> None:
    claim = _add_default_assertion(lake)
    assert claim["kind"] == "sql"
    assert claim["status"] == "verified"
    assert claim["vetted_on_version"] == 3
    # the auto-captured expected table IS the vet-version truth (the visible
    # bait table; grading never reads it — it recomputes the truth per version)
    assert claim["expected"] == {"row_count": 1, "values": [[8]]}
    stored = eval_sets.list_claims(lake, "users")
    assert [stored_claim["claim_id"] for stored_claim in stored] == [claim["claim_id"]]
    # idempotent re-add: same assertion -> same claim_id, one stored record
    again = eval_sets.add_sql_claim(lake, "users", sql=TRUTH_SQL)
    assert again["claim_id"] == claim["claim_id"]
    assert len(eval_sets.list_claims(lake, "users")) == 1


def test_add_sql_claim_vets_a_supplied_expected_table(lake: DataLake) -> None:
    claim = eval_sets.add_sql_claim(
        lake, "users", sql=TRUTH_SQL, expected={"values": [[8]], "tolerance": 0.01}
    )
    assert claim["status"] == "verified"
    # a mismatching supplied expected is stored as rejected — the vetter sees
    # the mismatch at add time (the add_claim doctrine: the record carries
    # the status, the snapshot stays; the distinct message surfaces at
    # re-verification)
    mismatch = eval_sets.add_sql_claim(
        lake, "users", sql=TRUTH_SQL, expected={"values": [[99]]}
    )
    assert mismatch["status"] == "rejected"
    assert mismatch["expected"] == {"values": [[99]]}
    assert len(eval_sets.list_claims(lake, "users")) == 2  # different expected -> different claim


def test_add_sql_claim_refuses_the_never_recomputable(lake: DataLake) -> None:
    """A malformed assertion cannot ever be graded, so it is REFUSED at add
    time — the same rule as out-of-registry metric claims."""
    with pytest.raises(ValueError, match="refused at add time"):
        eval_sets.add_sql_claim(lake, "users", sql="SELECT FROM WHERE")
    with pytest.raises(ValueError, match="refused at add time"):
        eval_sets.add_sql_claim(lake, "users", sql="DELETE FROM data")
    with pytest.raises(ValueError, match="must specify row_count and/or values"):
        eval_sets.add_sql_claim(lake, "users", sql=TRUTH_SQL, expected={})
    with pytest.raises(ValueError, match="tolerance"):
        eval_sets.add_sql_claim(
            lake, "users", sql=TRUTH_SQL, expected={"row_count": 1, "tolerance": -1}
        )
    assert eval_sets.list_claims(lake, "users") == []


def test_sql_claim_ids_and_files_are_deterministic_across_replay(tmp_path: Path) -> None:
    first, second = DataLake(root=tmp_path / "a"), DataLake(root=tmp_path / "b")
    for lake in (first, second):
        lake.register_rows("users", _users_v3())
        eval_sets.add_sql_claim(lake, "users", sql=TRUTH_SQL, expected={"values": [[8]]})
        lake.save_version("users", _users_v4())
    left = (first._dataset_dir("users") / "eval_claims.json").read_bytes()
    right = (second._dataset_dir("users") / "eval_claims.json").read_bytes()
    assert left == right
    text = left.decode("utf-8")
    assert "ran_at" not in text and "created_at" not in text


# ---------------------------------------------------------------------------
# THE acceptance — grading on the held-out version
# ---------------------------------------------------------------------------


def test_is_demo_ignoring_sql_rejected_on_the_held_out_version(lake: DataLake) -> None:
    """Report 09 F30: the agent SQL ignores is_demo. On the vet version
    (no demo rows) it is indistinguishable from the truth; the held-out
    version is where the stored assertion catches it — deterministically."""
    claim = _add_default_assertion(lake)
    on_vet = eval_sets.grade_agent_sql(
        lake, "users", DEMO_IGNORING_SQL, claim["claim_id"], version=3
    )
    assert on_vet["status"] == "verified"  # harmless while there are no demo rows

    lake.save_version("users", _users_v4())  # the held-out version lands (v4)
    held_out = eval_sets.grade_agent_sql(
        lake, "users", DEMO_IGNORING_SQL, claim["claim_id"], version=4
    )
    assert held_out["status"] == "rejected"
    assert held_out["evidence"]["agent_row_count"] == 1
    assert held_out["evidence"]["truth_row_count"] == 1
    assert held_out["evidence"]["problems"] == [
        "1 unmatched actual row(s), 1 unmatched expected row(s)",
        "actual row not in expected: [11]",
        "expected row not produced: [9]",
    ]
    # default target version = the latest = the held-out one
    assert eval_sets.grade_agent_sql(
        lake, "users", DEMO_IGNORING_SQL, claim["claim_id"]
    )["status"] == "rejected"


def test_literal_paste_fails_on_the_later_version_while_the_correct_query_passes(
    lake: DataLake,
) -> None:
    """The dbt-Wizard gaming case: an agent that hardcodes the stored
    expected table passes on the vet version and FAILS once the held-out
    version lands; the correct query keeps passing everywhere."""
    claim = _add_default_assertion(lake)
    assert eval_sets.grade_agent_sql(
        lake, "users", LITERAL_PASTE_SQL, claim["claim_id"], version=3
    )["status"] == "verified"

    lake.save_version("users", _users_v4())
    assert eval_sets.grade_agent_sql(
        lake, "users", LITERAL_PASTE_SQL, claim["claim_id"], version=4
    )["status"] == "rejected"  # 8 pasted vs the recomputed truth 9
    assert eval_sets.grade_agent_sql(
        lake, "users", TRUTH_SQL, claim["claim_id"], version=4
    )["status"] == "verified"  # the correct query recomputes: passes


def test_clean_sql_passes_and_grading_is_byte_identical_on_repeat(lake: DataLake) -> None:
    claim = _add_default_assertion(lake)
    lake.save_version("users", _users_v4())
    first = eval_sets.grade_agent_sql(lake, "users", TRUTH_SQL, claim["claim_id"])
    second = eval_sets.grade_agent_sql(lake, "users", TRUTH_SQL, claim["claim_id"])
    assert first["status"] == "verified"
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_unknown_assertion_or_version_is_an_argument_error(lake: DataLake) -> None:
    claim = _add_default_assertion(lake)
    with pytest.raises(ValueError, match="no stored sql assertion"):
        eval_sets.grade_agent_sql(lake, "users", TRUTH_SQL, "deadbeefdeadbeef")
    with pytest.raises(ValueError, match="has no version 99"):
        eval_sets.grade_agent_sql(lake, "users", TRUTH_SQL, claim["claim_id"], version=99)


# ---------------------------------------------------------------------------
# comparison semantics — order-insensitivity, row_count scope, float tolerance
# ---------------------------------------------------------------------------


def test_order_insensitive_row_set_comparison(lake: DataLake) -> None:
    claim = eval_sets.add_sql_claim(
        lake, "users",
        sql="SELECT active, COUNT(*) AS n FROM data GROUP BY active ORDER BY active",
    )
    # same rows, no ORDER BY at all
    assert eval_sets.grade_agent_sql(
        lake, "users",
        "SELECT active, COUNT(*) AS n FROM data GROUP BY active",
        claim["claim_id"],
    )["status"] == "verified"
    # same rows, reversed order
    assert eval_sets.grade_agent_sql(
        lake, "users",
        "SELECT active, COUNT(*) AS n FROM data GROUP BY active ORDER BY active DESC",
        claim["claim_id"],
    )["status"] == "verified"
    # different content: rejected
    assert eval_sets.grade_agent_sql(
        lake, "users",
        "SELECT active, COUNT(*) AS n FROM data GROUP BY active UNION ALL SELECT 7, 7",
        claim["claim_id"],
    )["status"] == "rejected"


def test_row_count_scoped_assertion(lake: DataLake) -> None:
    claim = eval_sets.add_sql_claim(
        lake, "users",
        sql="SELECT user_id FROM data WHERE active = 1",
        expected={"row_count": 8},
    )
    assert claim["status"] == "verified"  # the vet-version truth has 8 rows
    assert eval_sets.grade_agent_sql(
        lake, "users",
        "SELECT user_id FROM data WHERE active = 1 AND is_demo = 0",
        claim["claim_id"], version=3,
    )["status"] == "verified"
    assert eval_sets.grade_agent_sql(
        lake, "users", "SELECT user_id FROM data", claim["claim_id"], version=3
    )["status"] == "rejected"  # 10 rows vs the truth's 8


def test_float_tolerance_default_and_explicit(lake: DataLake) -> None:
    # default: the verifier's ~0.01% relative tolerance doctrine
    default = eval_sets.add_sql_claim(
        lake, "users",
        sql="SELECT AVG(user_id) AS mean_id FROM data",
        expected={"values": [[4.5]]},
    )
    assert default["status"] == "verified"
    assert eval_sets.grade_agent_sql(
        lake, "users",
        "SELECT AVG(user_id) + 0.0000001 AS mean_id FROM data",
        default["claim_id"],
    )["status"] == "verified"  # within the default tolerance
    assert eval_sets.grade_agent_sql(
        lake, "users",
        "SELECT AVG(user_id) + 0.01 AS mean_id FROM data",
        default["claim_id"],
    )["status"] == "rejected"  # beyond it
    # explicit tolerance loosens the comparison
    loose = eval_sets.add_sql_claim(
        lake, "users",
        sql="SELECT AVG(user_id) AS mean_id FROM data",
        expected={"values": [[4.5]], "tolerance": 0.01},
    )
    assert eval_sets.grade_agent_sql(
        lake, "users",
        "SELECT AVG(user_id) + 0.01 AS mean_id FROM data",
        loose["claim_id"],
    )["status"] == "verified"  # |diff| <= 0.01 * 4.5
    assert eval_sets.grade_agent_sql(
        lake, "users",
        "SELECT AVG(user_id) + 5 AS mean_id FROM data",
        loose["claim_id"],
    )["status"] == "rejected"


# ---------------------------------------------------------------------------
# fail-safe + sandbox parity — same DataLake.query policy, never a crash
# ---------------------------------------------------------------------------


def test_malformed_or_hostile_sql_is_unverifiable_never_a_crash(lake: DataLake) -> None:
    claim = _add_default_assertion(lake)
    malformed = eval_sets.grade_agent_sql(
        lake, "users", "SELECT FROM WHERE", claim["claim_id"]
    )
    assert malformed["status"] == "unverifiable"
    assert "not computable" in malformed["message"]
    # the read-only single-SELECT sandbox policy refuses writes and introspection
    write = eval_sets.grade_agent_sql(
        lake, "users", "DELETE FROM data", claim["claim_id"]
    )
    assert write["status"] == "unverifiable"
    assert "only a single read-only SELECT" in write["message"]
    introspection = eval_sets.grade_agent_sql(
        lake, "users", "SELECT duckdb_settings() AS s", claim["claim_id"]
    )
    assert introspection["status"] == "unverifiable"
    assert "introspection" in introspection["message"]


def test_assertion_sql_runs_through_the_exact_query_dataset_machinery(
    lake: DataLake, monkeypatch
) -> None:
    """Both sides of a grade go through DataLake.query with the same row cap:
    the DuckDB policy (pinned paths, external access off, memory/thread/
    timeout caps, single-SELECT-only) is imported and reused, never
    re-implemented."""
    claim = _add_default_assertion(lake)
    calls: list[tuple[str, str, Any, int]] = []
    original = DataLake.query

    def spy(self, name, sql, version=None, max_rows=1000):
        calls.append((name, sql, version, max_rows))
        return original(self, name, sql, version=version, max_rows=max_rows)

    monkeypatch.setattr(DataLake, "query", spy)
    eval_sets.grade_agent_sql(lake, "users", DEMO_IGNORING_SQL, claim["claim_id"])
    assert [sql for _, sql, _, _ in calls] == [TRUTH_SQL, DEMO_IGNORING_SQL]
    assert {version for _, _, version, _ in calls} == {3}
    assert {cap for _, _, _, cap in calls} == {eval_sets.ASSERTION_MAX_ROWS}


# ---------------------------------------------------------------------------
# save-path re-verification — computability, not value stability
# ---------------------------------------------------------------------------


def test_data_movement_keeps_a_computable_assertion_verified(lake: DataLake) -> None:
    """The assertion's ground truth legitimately tracks the data (grading
    recomputes it per version), so a data-changing save is NOT a flip."""
    _add_default_assertion(lake)
    lake.save_version("users", _users_v4())  # data movement
    receipt = lake.save_receipt("users", 4)
    (result,) = receipt["eval_claims"]["results"]
    assert result["kind"] == "sql"
    assert result["status"] == "verified"
    assert result["truth_row_count"] == 1
    assert receipt["eval_claims"]["flips"] == []


def test_broken_assertion_flips_to_unverifiable_never_crashing_the_save(
    lake: DataLake,
) -> None:
    claim = _add_default_assertion(lake)
    lake.save_version("users", _users_v5())  # is_demo column dropped (v4)
    receipt = lake.save_receipt("users", 4)
    (flip,) = receipt["eval_claims"]["flips"]
    assert flip["claim_id"] == claim["claim_id"]
    assert flip["from"] == "verified" and flip["to"] == "unverifiable"
    assert "sql assertion not computable on v4" in flip["message"]
    stored = eval_sets.list_claims(lake, "users")
    assert stored[0]["status"] == "unverifiable"
    assert stored[0]["last_checked_version"] == 4
    # grading against a broken assertion is unverifiable too, never a crash
    broken = eval_sets.grade_agent_sql(lake, "users", TRUTH_SQL, claim["claim_id"])
    assert broken["status"] == "unverifiable"
    assert "not computable" in broken["message"]


def test_mixed_metric_and_sql_claims_reverify_together(lake: DataLake) -> None:
    """The two claim kinds coexist in one eval set: metric claims flip on data
    movement, sql assertions do not (they re-derive the truth per version)."""
    _add_default_assertion(lake)
    eval_sets.add_claim(lake, "users", metric="row_count", expected_value=10)
    lake.save_version("users", _users_v4())  # 13 rows now
    receipt = lake.save_receipt("users", 4)
    flips = {flip["claim_id"]: flip for flip in receipt["eval_claims"]["flips"]}
    metric_claim = next(
        claim for claim in eval_sets.list_claims(lake, "users")
        if claim.get("kind") != "sql"
    )
    assert flips[metric_claim["claim_id"]]["to"] == "rejected"  # 10 -> 13
    assert len(receipt["eval_claims"]["results"]) == 2
    statuses = {result["claim_id"]: result["status"]
                for result in receipt["eval_claims"]["results"]}
    sql_claim = next(
        claim for claim in eval_sets.list_claims(lake, "users")
        if claim.get("kind") == "sql"
    )
    assert statuses[sql_claim["claim_id"]] == "verified"


# ---------------------------------------------------------------------------
# MCP surface — verify_report grades sql_eval claims on the pinned version
# ---------------------------------------------------------------------------


def test_verify_report_grades_sql_eval_claims_against_stored_assertions(
    mcp: StudioMCP,
) -> None:
    lake = mcp.tools.lake
    claim = _add_default_assertion(lake)
    lake.save_version("users", _users_v4())

    response = _call(mcp, "verify_report", {
        "name": "users",
        "version": 4,
        "claims": [
            {"name": "row_count", "value": 13},  # a regular metric claim
            {"claim_type": "sql_eval", "claim_id": claim["claim_id"],
             "sql": DEMO_IGNORING_SQL},
            {"claim_type": "sql_eval", "assertion_id": claim["claim_id"],
             "sql": TRUTH_SQL},
        ],
    })
    sql_results = [
        item for item in response["claims"]
        if item["claim_type"] == f"sql_eval:{claim['claim_id']}"
    ]
    assert [item["status"] for item in sql_results] == ["rejected", "verified"]
    assert sql_results[0]["evidence"]["compared_on_version"] == 4
    assert sql_results[0]["evidence"]["vetted_on_version"] == 3
    metric = next(
        item for item in response["claims"]
        if item["claim_type"] == "declared_metric:row_count"
    )
    assert metric["status"] == "verified"  # the regular claim still verifies
    # the summary counts the graded sql_eval claims too
    assert response["summary"]["verified"] >= 2 and response["summary"]["rejected"] >= 1
    # the response carries the receipt envelope as every dataset-scoped tool does
    assert response["receipt"]["tool"] == "verify_report"


def test_verify_report_sql_eval_argument_errors(mcp: StudioMCP) -> None:
    lake = mcp.tools.lake
    claim = _add_default_assertion(lake)
    with pytest.raises(ToolArgumentError, match="sql must be a non-empty string"):
        mcp._tool_verify_report({
            "name": "users",
            "claims": [{"claim_type": "sql_eval", "claim_id": claim["claim_id"]}],
        })
    with pytest.raises(ToolArgumentError, match="claim_id"):
        mcp._tool_verify_report({
            "name": "users",
            "claims": [{"claim_type": "sql_eval", "sql": TRUTH_SQL}],
        })
    with pytest.raises(ToolArgumentError, match="no stored sql assertion"):
        mcp._tool_verify_report({
            "name": "users",
            "claims": [{"claim_type": "sql_eval", "claim_id": "n0pe",
                        "sql": TRUTH_SQL}],
        })
