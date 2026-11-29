"""Tests for studio/executor.py + studio/prep_session.py (agent: platform-executor).

A small flawed BANKING dataset (42 rows: 40 base + 2 exact duplicates) drives
the block-rule proofs — it carries every flaw the harness screens for:

  * ``group_id``      identifier / group key (group-split suggestion),
  * ``loan_amnt``     principal (blocker gate BNK-GATE-02 input),
  * ``int_rate``      rate feature,
  * ``credit_score``  '?'-sentinel strings (>20% share -> core sentinel finding),
  * ``recoveries``    PERFECT predictor of the target (rank-AUROC = 1.0 ->
                      core_stat_target_leakage_auroc finding) and a banking
                      leakage token (blocker gate BNK-GATE-01 fails while it
                      exists),
  * ``default``       binary target (the profiler's resolved_target).

Proven here per studio/CONTRACTS.md:
  B1  a transform that newly fails a blocker gate is blocked,
  B2  dropping the resolved target is blocked (version NOT saved),
  B3  a filter that empties the dataset is blocked,
  force=True overrides and saves, run_recipe chains + stops on blockers,
  sentinel_to_null / dedupe_rows clear their findings, dropping the leakage
  column resolves the blocker gate, suggest() cites finding/gate ids and its
  top leakage suggestion reproduces the manual result, and every apply emits
  a reviewable pandas code file at lake.code_path(entry_id).

Smaller fixtures cover the remaining suggest() paths: a healthcare fixture
(failing HIPAA PHI gate -> quarantine_pii), a messy fixture (string-dated
temporal + currency-string numerics -> parse_dates / parse_dirty_numeric), and
an imbalanced fixture (minority class < 5% -> note-only suggestion).

All offline (tmp_path lakes), no network, small rows.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from studio.datalake import DataLake
from studio.executor import PreprocessExecutor
from studio.prep_session import PrepSession
from studio.types import ActionResult


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _flawed_rows() -> list[dict]:
    """42 banking rows: group key + principal + rate + '?' sentinels + a
    perfect-predictor leakage column + binary target + 2 exact duplicates."""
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
    rows.append(dict(rows[2]))  # exact duplicate row -> duplicate-row finding
    rows.append(dict(rows[3]))
    return rows


def _messy_rows() -> list[dict]:
    """30 banking rows with a currency-string monetary column and a
    string-dated (non-ISO) temporal column."""
    payments = ["$1,200.50", "(350.00)", "45.0%"]
    dates = ["Mar 15, 2020", "Apr 01, 2021", "Feb 20, 2019"]
    return [
        {
            "group_id": f"G{i % 6 + 1}",
            "loan_amnt": 1000 + 10 * i,
            "int_rate": 5.0 + 0.5 * (i % 8),
            "monthly_payment": payments[i % 3],
            "signup_date": dates[i % 3],
            "default": i % 2,
        }
        for i in range(30)
    ]


def _imbalanced_rows() -> list[dict]:
    """41 banking rows with a 2/41 minority class (<5% -> imbalance finding)."""
    return [
        {
            "group_id": f"G{i % 4 + 1}",
            "loan_amnt": 1000 + 100 * i,
            "int_rate": 5.0 + 0.3 * (i % 10),
            "default": 1 if i in (7, 23) else 0,
        }
        for i in range(41)
    ]


def _phi_rows() -> list[dict]:
    """12 healthcare rows with an unmasked PHI column (patient_name) -> the
    hipaa_phi_unmasked_identifier blocker gate fails."""
    names = ["John Smith", "Maria Garcia", "Wei Chen", "Aisha Khan", "Peter Novak", "Emma Wilson"]
    return [
        {
            "patient_name": names[i % 6] + ("" if i < 6 else " Jr"),
            "age": 40 + 3 * i,
            "heart_rate": 62 + (i % 7),
            "spo2": 95 + (i % 4),
            "admission_type": ["urgent", "elective", "emergency"][i % 3],
            "readmitted_30d": 1 if i % 3 == 0 else 0,
        }
        for i in range(12)
    ]


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


@pytest.fixture()
def session(lake: DataLake) -> PrepSession:
    return PrepSession(lake)


@pytest.fixture()
def flawed(lake: DataLake) -> str:
    """Fresh 'flawed' dataset (routed to banking, version 1)."""
    handle = lake.register_rows("flawed", _flawed_rows())
    assert handle.industry == "banking"  # deterministic routing for the fixture
    return "flawed"


def _by_action(suggestions: list[dict], action_id: str) -> dict:
    matches = [s for s in suggestions if s.get("action_id") == action_id]
    assert len(matches) == 1, f"expected exactly one {action_id!r} suggestion, got {len(matches)}"
    return matches[0]


# ---------------------------------------------------------------------------
# B2 — dropping the resolved target is BLOCKED
# ---------------------------------------------------------------------------


def test_apply_drop_resolved_target_is_blocked_b2(session: PrepSession, flawed: str) -> None:
    profile = session.lake.get_profile(flawed)
    assert profile.metadata.get("resolved_target") == "default"

    result = session.apply(flawed, "drop_columns", {"columns": ["default"]})

    assert isinstance(result, ActionResult)
    assert result.blocked is True
    assert result.blocked_reason is not None and "B2" in result.blocked_reason
    assert "default" in result.blocked_reason
    assert result.new_version is None
    assert result.rows_before == 42 and result.rows_after == 42
    assert result.params == {"columns": ["default"]}

    # version NOT saved, lineage recorded with blocked=True
    assert session.lake.latest_version(flawed) == 1
    lineage = session.lake.get_lineage(flawed)
    assert len(lineage) == 1
    assert lineage[0].blocked is True
    assert lineage[0].blocked_reason == result.blocked_reason
    assert lineage[0].action_id == "drop_columns"
    assert lineage[0].params == {"columns": ["default"]}
    assert lineage[0].rows_before == 42 and lineage[0].rows_after == 42
    # the blocked apply still emits its reviewable code file (audit trail)
    assert session.lake.code_path(result.lineage_id).is_file()
    # and the target column is untouched in the stored version
    assert "default" in session.lake.get_rows(flawed)[0]


# ---------------------------------------------------------------------------
# leakage drop: allowed; the blocker gate RESOLVES; the finding is removed
# ---------------------------------------------------------------------------


def test_apply_drop_leakage_resolves_blocker_gate_and_finding(
    session: PrepSession, flawed: str
) -> None:
    before_gates = {g["gate_id"]: g for g in session.lake.run_harness(flawed)["gates"]}
    assert before_gates["BNK-GATE-01"]["passed"] is False  # leakage blocker failing

    result = session.apply(flawed, "drop_leakage_columns", {"columns": ["recoveries"]})

    assert result.blocked is False
    assert result.blocked_reason is None
    assert result.new_version == 2
    assert session.lake.latest_version(flawed) == 2

    # gate_diff shows the blocker RESOLVING (False -> True at blocker severity)
    assert {
        "gate_id": "BNK-GATE-01",
        "before_passed": False,
        "after_passed": True,
        "severity": "blocker",
    } in result.gate_diff
    assert any("resolved gate(s): BNK-GATE-01" in note for note in result.notes)

    # findings_diff shows the AUROC leakage finding removed
    assert {
        "finding_id": "core_stat_target_leakage_auroc",
        "severity": "critical",
        "change": "removed",
    } in result.findings_diff

    # stored v2 really lost the leakage column but kept the target
    rows = session.lake.get_rows(flawed, version=2)
    assert all("recoveries" not in row for row in rows)
    assert all("default" in row for row in rows)
    # and the harness now passes the leakage blocker
    after_gates = {g["gate_id"]: g for g in session.lake.run_harness(flawed)["gates"]}
    assert after_gates["BNK-GATE-01"]["passed"] is True

    # lineage recorded the allowed step with its diffs
    lineage = session.lake.get_lineage(flawed)
    assert len(lineage) == 1
    assert lineage[0].blocked is False
    assert lineage[0].gate_diff == result.gate_diff
    assert lineage[0].findings_diff == result.findings_diff


# ---------------------------------------------------------------------------
# sentinel + duplicates: the harness-suggested cleanups clear their findings
# ---------------------------------------------------------------------------


def test_sentinel_to_null_clears_sentinel_finding(session: PrepSession, flawed: str) -> None:
    result = session.apply(
        flawed, "sentinel_to_null", {"sentinals": ["?"], "columns": ["credit_score"]}
    )

    assert result.blocked is False
    assert result.new_version == 2
    assert result.rows_before == 42 and result.rows_after == 42
    assert {
        "finding_id": "core_stat_sentinel_string_columns",
        "severity": "warning",
        "change": "removed",
    } in result.findings_diff

    rows = session.lake.get_rows(flawed, version=2)
    assert not any(row["credit_score"] == "?" for row in rows)
    assert sum(1 for row in rows if row["credit_score"] is None) == 18


def test_dedupe_rows_removes_duplicate_rows_and_finding(
    session: PrepSession, flawed: str
) -> None:
    result = session.apply(flawed, "dedupe_rows", {"keep": "first"})

    assert result.blocked is False
    assert result.new_version == 2
    assert result.rows_before == 42 and result.rows_after == 40
    assert {
        "finding_id": "core_stat_duplicate_rows",
        "severity": "warning",
        "change": "removed",
    } in result.findings_diff
    assert len(session.lake.get_rows(flawed, version=2)) == 40


# ---------------------------------------------------------------------------
# B3 — a filter that empties the dataset is BLOCKED
# ---------------------------------------------------------------------------


def test_filter_emptying_dataset_is_blocked_b3(session: PrepSession, flawed: str) -> None:
    result = session.apply(
        flawed, "filter_rows", {"column": "loan_amnt", "op": "gt", "value": 10**9}
    )

    assert result.blocked is True
    assert result.blocked_reason is not None and "B3" in result.blocked_reason
    assert result.rows_after == 0
    assert result.new_version is None
    assert session.lake.latest_version(flawed) == 1

    lineage = session.lake.get_lineage(flawed)
    assert len(lineage) == 1
    assert lineage[0].blocked is True
    assert lineage[0].rows_after == 0
    assert len(session.lake.get_rows(flawed)) == 42  # v1 untouched


# ---------------------------------------------------------------------------
# B1 — an action introducing a NEW blocker gate failure is BLOCKED
# ---------------------------------------------------------------------------


def test_new_blocker_gate_failure_is_blocked_b1(session: PrepSession, flawed: str) -> None:
    # BNK-GATE-02 (non-negative principal, blocker) passes before; negating every
    # loan_amnt makes it newly fail at blocker severity.
    before_gates = {g["gate_id"]: g for g in session.lake.run_harness(flawed)["gates"]}
    assert before_gates["BNK-GATE-02"]["passed"] is True

    result = session.apply(
        flawed, "standardize_units", {"column": "loan_amnt", "factor": -1.0}
    )

    assert result.blocked is True
    assert result.blocked_reason is not None
    assert "B1" in result.blocked_reason
    assert "BNK-GATE-02" in result.blocked_reason
    assert result.new_version is None
    assert session.lake.latest_version(flawed) == 1

    # the diff proves the flip the guard reacted to
    assert {
        "gate_id": "BNK-GATE-02",
        "before_passed": True,
        "after_passed": False,
        "severity": "blocker",
    } in result.gate_diff
    lineage = session.lake.get_lineage(flawed)
    assert len(lineage) == 1 and lineage[0].blocked is True


# ---------------------------------------------------------------------------
# force=True overrides a block and saves
# ---------------------------------------------------------------------------


def test_force_overrides_block_and_saves(session: PrepSession, flawed: str) -> None:
    blocked = session.apply(flawed, "standardize_units", {"column": "loan_amnt", "factor": -1.0})
    assert blocked.blocked is True

    forced = session.apply(
        flawed, "standardize_units", {"column": "loan_amnt", "factor": -1.0}, force=True
    )

    assert forced.blocked is False
    assert forced.blocked_reason is None
    assert forced.new_version == 2
    assert any("forced" in note for note in forced.notes)
    assert session.lake.latest_version(flawed) == 2

    rows = session.lake.get_rows(flawed, version=2)
    assert all(row["loan_amnt"] < 0 for row in rows)

    # the override stays auditable in lineage
    lineage = session.lake.get_lineage(flawed)
    assert [(e.action_id, e.blocked) for e in lineage] == [
        ("standardize_units", True),
        ("standardize_units", False),
    ]
    assert lineage[1].blocked_reason is not None
    assert lineage[1].blocked_reason.startswith("overridden by force:")
    assert "B1" in lineage[1].blocked_reason


# ---------------------------------------------------------------------------
# run_recipe: chains 2+ actions and stops on a blocker
# ---------------------------------------------------------------------------


def _recipe_steps() -> list[dict]:
    return [
        {"action_id": "sentinel_to_null", "params": {"sentinals": ["?"], "columns": ["credit_score"]}},
        {"action_id": "dedupe_rows", "params": {}},
        {"action_id": "drop_columns", "params": {"columns": ["default"]}},  # B2 blocker
        {"action_id": "drop_leakage_columns", "params": {"columns": ["recoveries"]}},
    ]


def test_run_recipe_chains_and_stops_on_blocker(lake: DataLake, session: PrepSession) -> None:
    lake.register_rows("flawed", _flawed_rows())
    results = session.run_recipe("flawed", _recipe_steps(), stop_on_blocker=True)

    assert [r.action_id for r in results] == [
        "sentinel_to_null",
        "dedupe_rows",
        "drop_columns",
    ]
    assert [r.blocked for r in results] == [False, False, True]
    assert [r.new_version for r in results] == [2, 3, None]
    assert "B2" in (results[-1].blocked_reason or "")
    # the recipe stopped: step 4 never ran
    assert lake.latest_version("flawed") == 3
    assert len(lake.get_rows("flawed")) == 40  # sentinel kept 42 rows, dedupe removed 2
    lineage = lake.get_lineage("flawed")
    assert [(e.action_id, e.blocked) for e in lineage] == [
        ("sentinel_to_null", False),
        ("dedupe_rows", False),
        ("drop_columns", True),
    ]


def test_run_recipe_continues_without_stop_on_blocker(
    lake: DataLake, session: PrepSession
) -> None:
    lake.register_rows("flawed", _flawed_rows())
    results = session.run_recipe("flawed", _recipe_steps(), stop_on_blocker=False)

    assert [r.action_id for r in results] == [
        "sentinel_to_null",
        "dedupe_rows",
        "drop_columns",
        "drop_leakage_columns",
    ]
    # the blocked step saved nothing; the following step still applied on v3
    assert results[2].blocked is True and results[2].new_version is None
    assert results[3].blocked is False and results[3].new_version == 4
    assert lake.latest_version("flawed") == 4


# ---------------------------------------------------------------------------
# suggest(): harness-driven suggestions citing finding/gate ids
# ---------------------------------------------------------------------------


def test_suggest_cites_findings_and_leakage_suggestion_reproduces_manual_result(
    session: PrepSession, flawed: str
) -> None:
    suggestions = session.suggest(flawed)
    assert 0 < len(suggestions) <= 10
    assert all({"action_id", "params", "reason"} <= set(s) for s in suggestions)

    sentinel = _by_action(suggestions, "sentinel_to_null")
    assert sentinel["params"] == {"sentinals": ["?"], "columns": ["credit_score"]}
    assert "core_stat_sentinel_string_columns" in sentinel["reason"]

    leakage = _by_action(suggestions, "drop_leakage_columns")
    assert leakage["params"] == {"columns": ["recoveries"]}
    assert "core_stat_target_leakage_auroc" in leakage["reason"]

    dedupe = _by_action(suggestions, "dedupe_rows")
    assert dedupe["params"] == {"keep": "first"}
    assert "core_stat_duplicate_rows" in dedupe["reason"]

    split = _by_action(suggestions, "split_train_test")
    assert split["params"]["group_column"] == "group_id"

    # applying the top leakage suggestion reproduces the manual drop result
    result = session.apply(flawed, leakage["action_id"], leakage["params"])
    assert result.blocked is False
    assert result.new_version == 2
    assert {
        "gate_id": "BNK-GATE-01",
        "before_passed": False,
        "after_passed": True,
        "severity": "blocker",
    } in result.gate_diff
    assert {
        "finding_id": "core_stat_target_leakage_auroc",
        "severity": "critical",
        "change": "removed",
    } in result.findings_diff
    assert all("recoveries" not in row for row in session.lake.get_rows(flawed, version=2))


def test_suggest_phi_gate_yields_quarantine_pii(lake: DataLake, session: PrepSession) -> None:
    handle = lake.register_rows("phi", _phi_rows())
    assert handle.industry == "healthcare"

    suggestions = session.suggest("phi")
    quarantine = _by_action(suggestions, "quarantine_pii")
    assert quarantine["params"] == {"columns": ["patient_name"], "method": "mask"}
    assert "hipaa_phi_unmasked_identifier" in quarantine["reason"]


def test_suggest_parse_dates_dirty_numeric_and_group_split(
    lake: DataLake, session: PrepSession
) -> None:
    lake.register_rows("messy", _messy_rows())
    suggestions = session.suggest("messy")

    dates = _by_action(suggestions, "parse_dates")
    assert dates["params"] == {"columns": ["signup_date"]}
    assert "temporal" in dates["reason"]

    dirty = _by_action(suggestions, "parse_dirty_numeric")
    assert dirty["params"] == {"columns": ["monthly_payment"]}
    assert "monetary" in dirty["reason"]

    split = _by_action(suggestions, "split_train_test")
    assert split["params"]["group_column"] == "group_id"


def test_suggest_imbalance_is_note_only(lake: DataLake, session: PrepSession) -> None:
    lake.register_rows("imbalanced", _imbalanced_rows())
    suggestions = session.suggest("imbalanced")

    notes = [s for s in suggestions if s["action_id"] is None]
    assert len(notes) == 1
    assert "core_stat_class_imbalance" in notes[0]["reason"]
    assert "advice only" in notes[0]["reason"]
    # every other suggestion is a real, registered action
    for suggestion in suggestions:
        if suggestion is notes[0]:
            continue
        assert isinstance(suggestion["action_id"], str)


# ---------------------------------------------------------------------------
# emitted code files: reviewable pandas snippets at lake.code_path(entry_id)
# ---------------------------------------------------------------------------


def test_emitted_code_file_written_with_pandas_snippet(
    session: PrepSession, flawed: str
) -> None:
    allowed = session.apply(flawed, "drop_leakage_columns", {"columns": ["recoveries"]})
    code_path = session.lake.code_path(allowed.lineage_id)
    assert code_path.is_file()
    content = code_path.read_text(encoding="utf-8")

    assert "auto-generated by agentml platform (action: drop_leakage_columns)" in content
    assert "pandas equivalent" in content
    assert "df = df.drop(columns=['recoveries'])" in content
    assert f"# dataset       : {flawed}" in content

    # the blocked B2 apply ALSO leaves its reviewable code file behind
    blocked = session.apply(flawed, "drop_columns", {"columns": ["default"]})
    blocked_path = session.lake.code_path(blocked.lineage_id)
    assert blocked_path.is_file()
    assert "df = df.drop(columns=['default'])" in blocked_path.read_text(encoding="utf-8")

    # lineage carries the same emitted snippet
    lineage = session.lake.get_lineage(flawed)
    assert "df = df.drop(columns=['recoveries'])" in lineage[0].emitted_code
    assert "df = df.drop(columns=['default'])" in lineage[1].emitted_code


# ---------------------------------------------------------------------------
# executor/guard separation + input validation
# ---------------------------------------------------------------------------


def test_guard_is_prep_session_policy_not_executor_transport(
    lake: DataLake, flawed: str
) -> None:
    # a guard-less executor has NO block logic: the target drop goes through
    bare = PreprocessExecutor(lake)
    result = bare.apply(flawed, "drop_columns", {"columns": ["default"]})
    assert result.blocked is False
    assert result.new_version == 2
    assert lake.latest_version(flawed) == 2
    assert "default" not in lake.get_rows(flawed, version=2)[0]


def test_apply_and_recipe_input_validation(session: PrepSession, lake: DataLake) -> None:
    lake.register_rows("tiny", [{"a": 1, "b": 2}] * 3)

    with pytest.raises(KeyError, match="unknown action_id"):
        session.apply("tiny", "no_such_action", {})
    with pytest.raises(ValueError, match="params must be a dict"):
        session.apply("tiny", "drop_columns", ["a"])
    with pytest.raises(ValueError, match="not registered"):
        session.apply("ghost", "drop_columns", {"columns": ["a"]})
    with pytest.raises(ValueError, match="steps must be a list"):
        session.run_recipe("tiny", "drop_columns")
    with pytest.raises(ValueError, match="steps\\[1\\]"):
        session.run_recipe("tiny", [{"action_id": "dedupe_rows"}, {"params": {}}])
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        session.suggest("tiny", limit=0)
