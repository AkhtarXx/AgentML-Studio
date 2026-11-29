"""Round 7 studio gates (agent: r7-studio-gates) — P1.4 + P1.12.

Pins the three Round 7 additions to the studio's guarded surfaces:

  * P1.4 fan-out / join-cardinality (ktx four-failure list, L03 F15):
    - groupby_aggregate on a near-unique key still APPLIES but the
      ActionResult carries the "fan-out: X groups from N rows" note;
    - a clean collapse (10 groups from 100 rows) carries NO fan-out note;
    - pivot_long melt expansion carries a row-count delta note;
    - sort_rows / sample_rows / filter_rows pass silently;
    - the groupby emitted-code comment carries the fan-out warning;
    - the pure helper ``row_count_before_after`` is pinned exactly.
  * P1.4 coverage + metric-ambiguity suggest() advisories:
    - the Round 5 low-evidence fixture (anonymous col_1..col_3 rows, the
      UCI-Adult-like schema that routes GENERAL at < 0.20 affinity) gets
      the final "outside the playbook's coverage" advisory;
    - a dual-metric fixture (revenue + gmv) gets the "clarify which metric
      definition" advisory; single-metric and high-evidence fixtures get
      neither.
  * P1.12 small-cell suppression in charts (L14 F22):
    - bar chart: a category with 3 rows is suppressed + the description
      carries "cells < 5 suppressed (disclosure control)";
    - ``min_cell=0`` disables suppression (no footnote);
    - when EVERY cell is below the threshold the waiver is explicit
      (all cells shown + "nothing suppressible" note) — never a blank chart;
    - target_rate group cells are suppressed the same way;
    - correlation / missingness (aggregate statistics) are exempt.

All offline (tmp_path lakes), no network, tiny synthetic rows.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from studio.actions import get_action, row_count_before_after
from studio.charts import make_chart
from studio.datalake import DataLake
from studio.prep_session import PrepSession
from studio.types import ActionResult

_FANOUT_NOTE = (
    "fan-out: 90 groups from 100 rows — join/cardinality warning "
    "(revenue double-counting pattern, ktx failure list)"
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _txn_rows(n: int = 100) -> list[dict]:
    """n transaction rows whose 'account' key is near-unique (90 distinct
    values for 100 rows) — the ktx fan-out shape: aggregating by it barely
    collapses anything and re-joining multiplies rows."""
    return [
        {
            "txn_id": f"T{i:04d}",
            "account": f"A{i % 90:03d}",
            "region": f"R{i % 10}",
            "amount": 100.0 + i,
        }
        for i in range(n)
    ]


def _pivot_rows(n: int = 10) -> list[dict]:
    """n wide rows with 3 melt-able measure columns -> 3n rows after pivot."""
    return [
        {"entity": f"E{i}", "q1": i, "q2": i + 1, "q3": i + 2} for i in range(n)
    ]


def _skew_rows() -> list[dict]:
    """25 rows: one big category (12), one mid (10) and one SMALL cell (3
    rows) — the disclosure-control fixture for bar / target_rate charts.
    A second numeric column keeps correlation buildable (exempt-path test)."""
    rows: list[dict] = []
    index = 0
    for label, count in (("big", 12), ("mid", 10), ("tiny", 3)):
        for _ in range(count):
            rows.append({"group": label, "default": index % 2, "spend": 50.0 + index})
            index += 1
    return rows


def _all_small_rows() -> list[dict]:
    """8 rows in 4 categories of 2 — every cell below the threshold."""
    return [{"group": f"g{i % 4}", "default": i % 2} for i in range(8)]


def _anonymous_rows() -> list[dict]:
    """The Round 5 low-evidence fixture (test_swarm_core.
    test_core_r5_low_evidence_directive): anonymous schema, 0.0 affinity
    everywhere -> GENERAL + chk_core_low_evidence_directive."""
    return [{"col_1": i, "col_2": i * 2.0, "col_3": f"cat{i % 4}"} for i in range(10)]


def _dual_metric_rows() -> list[dict]:
    """Two competing monetary metric definitions (revenue + gmv) — the
    metric-ambiguity fixture (ktx mismatched-attribution failure)."""
    return [
        {"order_id": f"O{i:03d}", "revenue": 90.0 + i, "gmv": 100.0 + i}
        for i in range(30)
    ]


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


@pytest.fixture()
def session(lake: DataLake) -> PrepSession:
    return PrepSession(lake)


def _notes_text(result: ActionResult) -> str:
    return "\n".join(result.notes)


# ---------------------------------------------------------------------------
# P1.4 — fan-out / join-cardinality notes (pure helper, pinned exactly)
# ---------------------------------------------------------------------------


def test_row_count_before_after_helper_contract() -> None:
    """Exact per-action policy of the pure helper (P1.4)."""
    # near-unique groupby key -> the ktx fan-out warning, verbatim
    assert row_count_before_after(100, 90, "groupby_aggregate") == [_FANOUT_NOTE]
    assert row_count_before_after(100, 100, "groupby_aggregate") == [
        "fan-out: 100 groups from 100 rows — join/cardinality warning "
        "(revenue double-counting pattern, ktx failure list)"
    ]
    # clean collapse -> a plain delta note, NEVER the fan-out warning
    note, = row_count_before_after(100, 10, "groupby_aggregate")
    assert "fan-out" not in note
    assert "rows: 100 -> 10" in note and "groupby_aggregate" in note
    # pivot melt expansion -> expansion delta note
    note, = row_count_before_after(10, 30, "pivot_long")
    assert "rows: 10 -> 30" in note and "pivot_long" in note
    assert "multiplies rows" in note
    # silent actions: the row delta IS the declared contract
    assert row_count_before_after(100, 100, "sort_rows") == []
    assert row_count_before_after(100, 5, "sample_rows") == []
    assert row_count_before_after(100, 40, "filter_rows") == []
    # other categories + degenerate shapes never note
    assert row_count_before_after(100, 40, "drop_columns") == []
    assert row_count_before_after(0, 0, "groupby_aggregate") == []
    assert row_count_before_after(5, 5, "groupby_aggregate") == []  # < FANOUT_MIN_ROWS


# ---------------------------------------------------------------------------
# P1.4 — end-to-end through the guarded session
# ---------------------------------------------------------------------------


def test_groupby_fanout_note_on_near_unique_key(lake: DataLake, session: PrepSession) -> None:
    """100 rows -> 90 groups: the action APPLIES and the ActionResult gains
    the fan-out note (ktx failure list) — advisory, never blocking."""
    lake.register_rows("txns", _txn_rows())

    result = session.apply(
        "txns", "groupby_aggregate", {"group_by": "account", "aggs": {"amount": ["sum"]}}
    )

    assert isinstance(result, ActionResult)
    assert result.blocked is False
    assert result.new_version == 2
    assert result.rows_before == 100 and result.rows_after == 90
    assert _FANOUT_NOTE in result.notes
    assert len(lake.get_rows("txns", version=2)) == 90  # the apply really happened


def test_groupby_clean_collapse_has_no_fanout_note(
    lake: DataLake, session: PrepSession
) -> None:
    """100 rows -> 10 groups: healthy collapse — the fan-out note is ABSENT
    (a plain row-count delta note is fine)."""
    lake.register_rows("txns", _txn_rows())

    result = session.apply(
        "txns", "groupby_aggregate", {"group_by": "region", "aggs": {"amount": ["sum"]}}
    )

    assert result.blocked is False
    assert result.rows_after == 10
    assert not any("fan-out" in note for note in result.notes)
    assert any("rows: 100 -> 10" in note for note in result.notes)


def test_pivot_long_delta_note_on_expansion(
    lake: DataLake, session: PrepSession
) -> None:
    """Melt 10 rows x 3 measure columns -> 30 rows: the ActionResult carries
    the expansion delta note (re-joining a long form multiplies rows)."""
    lake.register_rows("wide", _pivot_rows())

    result = session.apply(
        "wide",
        "pivot_long",
        {"columns": ["q1", "q2", "q3"], "into": {"variable": "quarter", "value": "value"}},
    )

    assert result.blocked is False
    assert result.rows_before == 10 and result.rows_after == 30
    assert any(
        "rows: 10 -> 30" in note and "pivot_long" in note for note in result.notes
    )


def test_sort_and_sample_pass_silently(lake: DataLake, session: PrepSession) -> None:
    """sort/sample never emit row-count notes (their delta is the declared
    contract); tolerated: unrelated gate-diff advisory notes may appear."""
    lake.register_rows("txns", _txn_rows())

    sorted_result = session.apply("txns", "sort_rows", {"column": "amount", "ascending": True})
    assert sorted_result.blocked is False
    assert not any("fan-out" in note or "rows:" in note for note in sorted_result.notes)

    sampled = session.apply(
        "txns", "sample_rows", {"n": 25, "method": "strided"}
    )
    assert sampled.blocked is False
    assert not any("fan-out" in note or "rows:" in note for note in sampled.notes)


def test_groupby_emitted_code_comment_carries_fanout_warning() -> None:
    """The pandas equivalent ships the same cardinality caution as a comment
    (the studio's ActionResult note carries the live numbers; the emitted
    snippet gets the reviewable static warning)."""
    _, _, code_fn = get_action("groupby_aggregate")
    code = code_fn({"group_by": "account", "aggs": {"amount": ["sum"]}}, {"dataset": "txns"})
    ast.parse(code)  # comment lines can never break the snippet
    assert "fan-out" in code
    assert "revenue double-counting" in code
    assert "len(df)" in code


# ---------------------------------------------------------------------------
# P1.4 — suggest() coverage + metric-ambiguity advisories
# ---------------------------------------------------------------------------


def test_suggest_low_evidence_advisory_on_round5_fixture(
    lake: DataLake, session: PrepSession
) -> None:
    """The Round 5 low-evidence fixture (anonymous schema -> GENERAL at
    < 0.20 affinity) gains the final coverage advisory with the required
    wording — read-only consumption of the snapshot markers."""
    lake.register_rows("anonymous", _anonymous_rows())
    suggestions = session.suggest("anonymous")

    advisories = [s for s in suggestions if s["action_id"] is None]
    assert advisories, "expected at least the low-evidence advisory"
    final = advisories[-1]  # the coverage advisory is the FINAL entry
    assert (
        "question may be outside the playbook's coverage — ask for a data "
        "dictionary or confirm the metric definition" in final["reason"]
    )
    assert "chk_core_low_evidence_directive" in final["reason"]
    assert final["params"] == {}


def test_suggest_metric_ambiguity_advisory_on_dual_metric_fixture(
    lake: DataLake, session: PrepSession
) -> None:
    """revenue + gmv = two competing monetary metric definitions -> the
    clarify-which-metric advisory (ktx/LinkedIn evidence)."""
    lake.register_rows("orders", _dual_metric_rows())
    suggestions = session.suggest("orders")

    advisory = [
        s
        for s in suggestions
        if s["action_id"] is None
        and "clarify which metric definition" in s["reason"]
    ]
    assert len(advisory) == 1
    assert (
        "ambiguous metric definitions are a top text-to-SQL failure "
        "(ktx/LinkedIn evidence)" in advisory[0]["reason"]
    )
    assert "revenue" in advisory[0]["reason"] and "gmv" in advisory[0]["reason"]

    # a high-evidence routed dataset gets NO coverage advisory
    assert not any(
        "outside the playbook's coverage" in s["reason"] for s in suggestions
    )


def test_suggest_advisories_absent_on_unambiguous_high_evidence_data(
    lake: DataLake, session: PrepSession
) -> None:
    """Single monetary metric + semantic banking schema: neither advisory fires."""
    rows = [
        {
            "group_id": f"G{i % 4}",
            "loan_amnt": 1000 + 100 * i,
            "int_rate": 5.0 + 0.3 * i,
            "default": i % 2,
        }
        for i in range(20)
    ]
    lake.register_rows("clean_bank", rows)
    suggestions = session.suggest("clean_bank")

    assert not any("clarify which metric definition" in s["reason"] for s in suggestions)
    assert not any("outside the playbook's coverage" in s["reason"] for s in suggestions)


# ---------------------------------------------------------------------------
# P1.12 — small-cell suppression in charts
# ---------------------------------------------------------------------------


def test_bar_chart_suppresses_small_cells_with_footnote(lake: DataLake) -> None:
    """A category with 3 rows is suppressed from the value-count bars and the
    description carries the disclosure-control footnote."""
    lake.register_rows("skew", _skew_rows())

    spec = make_chart(lake, "skew", "bar", columns=["group"])
    labels = [v["value"] for v in spec["data"]["values"]]
    assert labels == ["big", "mid"]  # 'tiny' (3 rows) suppressed
    assert sum(v["count"] for v in spec["data"]["values"]) == 22
    assert "cells < 5 suppressed (disclosure control)" in spec["description"]
    assert "1 category label(s) hidden" in spec["description"]


def test_bar_chart_min_cell_zero_disables_suppression(lake: DataLake) -> None:
    lake.register_rows("skew", _skew_rows())

    spec = make_chart(lake, "skew", "bar", columns=["group"], min_cell=0)
    labels = [v["value"] for v in spec["data"]["values"]]
    assert labels == ["big", "mid", "tiny"]
    assert "suppressed" not in spec["description"]


def test_bar_chart_all_cells_below_threshold_waives_explicitly(lake: DataLake) -> None:
    """When EVERY cell is below the threshold the chart would be empty — the
    waiver is explicit instead: all cells shown, nothing hidden silently."""
    lake.register_rows("tiny_cells", _all_small_rows())

    spec = make_chart(lake, "tiny_cells", "bar", columns=["group"])
    assert len(spec["data"]["values"]) == 4  # never a blank chart
    assert "nothing suppressible" in spec["description"]
    assert "suppression waived" in spec["description"]
    assert "cells < 5 suppressed" not in spec["description"]


def test_target_rate_small_cells_suppressed(lake: DataLake) -> None:
    """The dashboard's target-rate group-mean bars suppress <5-row groups the
    same way (the mean of a 3-row group is still a disclosable small cell)."""
    lake.register_rows("skew", _skew_rows())

    spec = make_chart(lake, "skew", "profile_dashboard")
    target_rate = next(
        child
        for child in spec["concat"]
        if child["description"].startswith("agentml studio: skew target_rate")
    )
    labels = [v["value"] for v in target_rate["data"]["values"]]
    assert "tiny" not in labels
    assert "cells < 5 suppressed (disclosure control)" in target_rate["description"]


def test_correlation_and_missingness_are_exempt(lake: DataLake) -> None:
    """Aggregate statistics over columns (Pearson r, null ratios) are exempt
    from category-cell suppression."""
    lake.register_rows("skew", _skew_rows())

    correlation = make_chart(lake, "skew", "correlation")
    assert "suppressed" not in correlation["description"]
    missingness = make_chart(lake, "skew", "missingness")
    assert "suppressed" not in missingness["description"]
