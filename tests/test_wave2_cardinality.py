"""Wave 2 lake batch — Item 2: join-cardinality violated-uniqueness check.

Verified fact (R5 item 7): a groupby/relate key UNIQUE in the reference
version that fans out in the candidate is a real defect signal — the
r/SQL perennial behind ~5% engine-level row inflation. The evidence
REJECTED the declared-contract YAML form: only VIOLATED observed uniqueness
is recorded (warning severity, group-count-vs-row-count evidence);
never-unique keys fanning out stay ADVISORY — the executor's reshape
row-count notes (pinned in tests/test_studio_gates_r7.py) own that path
and are deliberately untouched.

Covered:

* ``compare_versions``: a reference-unique column duplicated in the
  candidate fires one ``join_cardinality`` check with the counts (2x
  fan-out accepted); a never-unique column fanning out records NOTHING;
  the check is deterministic and violation-only (a unique column staying
  unique adds no check);
* ``studio/relational.py`` (additive): a plan's DECLARED key set unique in
  one stored version but duplicated in another is a warning finding with
  per-version evidence; unique-everywhere and duplicated-everywhere key
  sets stay silent (ordinary 1:N stays advisory);
* the existing groupby fan-out ADVISORY is unchanged end-to-end: the same
  never-unique fan-out that earns an ActionResult note earns NO gating
  check.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from studio.data_quality import DriftPolicy, compare_versions
from studio.datalake import DataLake
from studio.prep_session import PrepSession
from studio.relational import (
    FeatureSource,
    RelationalPlan,
    Snapshot,
    declared_key_uniqueness,
)


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


def _cardinality_checks(report: dict) -> list[dict]:
    return [c for c in report["checks"] if c["details"] == "join_cardinality"]


# ---------------------------------------------------------------------------
# compare_versions: violated observed uniqueness fires with the counts
# ---------------------------------------------------------------------------


def test_reference_unique_key_fanning_out_2x_is_a_cardinality_finding(lake: DataLake) -> None:
    """The acceptance: txn_id is unique in v1 (T00..T05) and every value
    appears twice in v2 — one warning check with group-count-vs-row-count
    evidence; the never-unique `category` column fans out in v2 too but was
    ALREADY duplicated in v1, so it records nothing (advisory territory)."""
    v1 = [
        {"txn_id": f"T{i:02d}", "amount": 10.0 + i, "category": f"c{i % 3}"}
        for i in range(6)
    ]
    # v2: every txn_id appears twice (2x fan-out); amounts stay DISTINCT so
    # only txn_id violates uniqueness; category was already duplicated in v1.
    v2 = [
        {"txn_id": f"T{i % 6:02d}", "amount": 100.0 + i, "category": f"c{i % 2}"}
        for i in range(12)
    ]
    lake.register_rows("tx", v1)
    lake.save_version("tx", v2)

    report = compare_versions(
        lake, "tx", reference_version=1, candidate_version=2, policy=DriftPolicy()
    )
    (check,) = _cardinality_checks(report)
    assert check["passed"] is False
    assert check["severity"] == "warning"
    assert check["affected_columns"] == ["txn_id"]
    assert check["evidence"] == {
        "reference_rows": 6,
        "reference_distinct": 6,
        "candidate_rows": 12,
        "candidate_distinct": 6,
        "duplicated_groups": 6,
        "affected_rows": 12,
        "max_group_size": 2,
        "fan_out_ratio": 2.0,
    }
    # never-unique `category` (c0..c2 repeat in v1) fans out 2x in v2 — no check
    assert not [c for c in _cardinality_checks(report) if c["affected_columns"] == ["category"]]
    # deterministic replay
    assert report == compare_versions(
        lake, "tx", reference_version=1, candidate_version=2, policy=DriftPolicy()
    )


def test_unique_key_staying_unique_records_no_cardinality_check(lake: DataLake) -> None:
    """Violation-only discipline: append-only saves (unique keys stay unique)
    add no cardinality check — the engine ran, everything else is unchanged."""
    rows = [{"txn_id": f"T{i:02d}", "amount": 10.0 + i} for i in range(6)]
    lake.register_rows("tx", rows)
    lake.save_version("tx", [*rows, {"txn_id": "T99", "amount": 99.0}])
    report = compare_versions(
        lake, "tx", reference_version=1, candidate_version=2, policy=DriftPolicy()
    )
    assert _cardinality_checks(report) == []
    assert all(check["passed"] for check in report["checks"])


def test_all_null_candidate_key_is_not_a_violated_uniqueness(lake: DataLake) -> None:
    """A reference-unique column whose candidate values are ALL empty is not
    observed duplication (no non-null keys to duplicate) — no check."""
    rows = [{"txn_id": f"T{i:02d}", "amount": 10.0 + i} for i in range(4)]
    lake.register_rows("tx", rows)
    lake.save_version("tx", [{"txn_id": "", "amount": 10.0 + i} for i in range(4)])
    report = compare_versions(
        lake, "tx", reference_version=1, candidate_version=2, policy=DriftPolicy()
    )
    assert _cardinality_checks(report) == []


# ---------------------------------------------------------------------------
# the existing advisory stays advisory (never-unique fan-out end-to-end)
# ---------------------------------------------------------------------------


def test_never_unique_and_unviolated_fanouts_stay_advisory_not_checks(lake: DataLake) -> None:
    """The acceptance's control, both ways:

    * ADVISORY side (reshape, untouched): aggregating a NEAR-UNIQUE key fires
      the executor's fan-out note — and the saved version records NO gating
      cardinality check, because the groupby output keeps the key unique
      (uniqueness was never violated; inferred fan-out is never a gate);
    * compare_versions side: a NEVER-unique account key whose multiplicity
      increases between versions is inferred 1:N fan-out — advisory
      territory, no check either.
    """
    # (a) near-unique groupby: 20 rows -> 20 groups (the ktx fan-out pattern)
    rows = [{"key": f"K{i:02d}", "amount": 10.0 + i} for i in range(20)]
    lake.register_rows("agg", rows)
    result = PrepSession(lake).apply(
        "agg", "groupby_aggregate", {"group_by": "key", "aggs": {"amount": ["sum"]}}
    )
    assert result.blocked is False and result.new_version == 2
    assert any("fan-out" in note for note in result.notes)  # the advisory fired
    report = compare_versions(
        lake, "agg", reference_version=1, candidate_version=2, policy=DriftPolicy()
    )
    assert _cardinality_checks(report) == []  # key stayed unique: no violation

    # (b) never-unique key with growing multiplicity: inferred 1:N fan-out
    v1 = [{"account": f"A{i % 5}", "amount": 10.0 + i} for i in range(10)]
    v2 = [{"account": f"A{i % 5}", "amount": 10.0 + i} for i in range(20)]
    lake.register_rows("panel", v1)
    lake.save_version("panel", v2)
    report = compare_versions(
        lake, "panel", reference_version=1, candidate_version=2, policy=DriftPolicy()
    )
    assert _cardinality_checks(report) == []


# ---------------------------------------------------------------------------
# relational.py (additive): declared key sets across stored versions
# ---------------------------------------------------------------------------


def _plan(lake: DataLake) -> RelationalPlan:
    return RelationalPlan(
        anchor=Snapshot(dataset="anchor_ds", version=1),
        keys=["account_id"],
        prediction_time="t",
        sources=[
            FeatureSource(
                dataset="src_ds", version=1, keys=["account_id"], event_time="et",
                available_time="at", fields={"x": "feat_x"},
            )
        ],
    )


def _seed_relational(lake: DataLake) -> None:
    lake.register_rows(
        "anchor_ds",
        [{"account_id": f"A{i}", "t": "2026-01-01", "v": i} for i in range(4)],
    )
    lake.register_rows(
        "src_ds",
        [
            {"account_id": f"A{i}", "et": "2026-01-01", "at": "2026-01-01", "x": i}
            for i in range(4)
        ],
    )


def test_declared_key_uniqueness_flags_a_key_set_violated_across_versions(lake: DataLake) -> None:
    """The anchor's declared key set is unique in v1 but duplicated in v2 —
    the point-in-time join the plan pins at v1 would fan out at v2: one
    warning finding with per-version group-count-vs-row-count evidence."""
    _seed_relational(lake)
    lake.save_version(
        "anchor_ds",
        [
            {"account_id": "A0", "t": "2026-01-01", "v": 1},
            {"account_id": "A0", "t": "2026-01-02", "v": 2},
            {"account_id": "A1", "t": "2026-01-01", "v": 3},
        ],
    )

    (finding,) = declared_key_uniqueness(lake, _plan(lake))
    assert finding["kind"] == "join_cardinality"
    assert finding["dataset"] == "anchor_ds"
    assert finding["keys"] == ["account_id"]
    assert finding["severity"] == "warning"
    assert finding["unique_versions"] == [1]
    assert finding["duplicated_versions"] == [2]
    assert finding["evidence"] == [
        {"version": 1, "rows": 4, "keyed_rows": 4, "distinct_groups": 4,
         "duplicated_groups": 0, "affected_rows": 0},
        {"version": 2, "rows": 3, "keyed_rows": 3, "distinct_groups": 2,
         "duplicated_groups": 1, "affected_rows": 2},
    ]
    # deterministic replay
    assert declared_key_uniqueness(lake, _plan(lake)) == [finding]


def test_declared_key_uniqueness_silent_when_never_or_always_unique(lake: DataLake) -> None:
    """Ordinary 1:N (duplicated in EVERY version) and clean keys (unique in
    every version) both stay silent — only violated uniqueness across
    versions is a finding."""
    _seed_relational(lake)
    # keys unique in every version: nothing to report
    assert declared_key_uniqueness(lake, _plan(lake)) == []

    # keys duplicated in EVERY version (a genuine panel/revision source):
    # still advisory, never a finding
    lake.register_rows(
        "panel",
        [{"account_id": f"A{i % 2}", "et": "2026-01-01", "at": "2026-01-01", "x": i}
         for i in range(6)],
    )
    lake.save_version(
        "panel",
        [{"account_id": f"A{i % 2}", "et": "2026-01-02", "at": "2026-01-02", "x": i}
         for i in range(6)],
    )
    plan = RelationalPlan(
        anchor=Snapshot(dataset="panel", version=1),
        keys=["account_id"], prediction_time="et",
        sources=[FeatureSource(
            dataset="panel", version=1, keys=["account_id"], event_time="et",
            available_time="at", fields={"x": "feat_x"},
        )],
    )
    assert declared_key_uniqueness(lake, plan) == []


def test_declared_key_uniqueness_skips_rows_with_incomplete_keys(lake: DataLake) -> None:
    """Rows with a MISSING key value cannot join and do not break key
    uniqueness (mirror of ``relational._keys``) — the finding counts only
    complete-key rows."""
    lake.register_rows(
        "anchor_ds",
        [
            {"account_id": "A0", "t": "2026-01-01", "v": 1},
            {"account_id": "", "t": "2026-01-01", "v": 2},
            {"account_id": None, "t": "2026-01-01", "v": 3},
        ],
    )
    lake.register_rows(
        "src_ds",
        [{"account_id": f"A{i}", "et": "2026-01-01", "at": "2026-01-01", "x": i}
         for i in range(2)],
    )
    assert declared_key_uniqueness(lake, _plan(lake)) == []
