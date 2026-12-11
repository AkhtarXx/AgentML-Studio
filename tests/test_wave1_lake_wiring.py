"""Wave 1 lake-wiring tests (agent: impl-w1-lake) — auto-drift on save_version,
version_diff sidecar, PK continuity, explain, persistent eval sets.

Item 1 — auto-drift + PK continuity: ``_store_version`` auto-runs the
drift/contract engine (``compare_versions`` of the new version against the
previous one, DEFAULT policy — zero operator flags) and writes the findings
into the ``save_receipt_v<N>.json`` sidecar, together with the new
``pk_uniqueness`` check on profiler-tagged identifier columns
(``data_quality.pk_duplicate_findings``). Severity policy: the auto path caps
findings at WARNING (alert-fatigue discipline); BLOCKER severity only on raw
refreshes (saves carrying materialization provenance — warehouse-sync);
executor action-produced versions get their schema changes downgraded to INFO
with the producing lineage entry once it lands (``append_lineage``).

Item 2 — golden version_diff sidecar: every save diffs the new harness result
against the previous version's sqlite-cached run (``lineage.gate_diff`` /
``findings_diff``) and persists ``version_diff_v<N>.json`` plus the summary
("N gates flipped, M findings added/removed, rows ±X") on the receipt.
DESCRIPTIVE ONLY — never a gate on save.

Item 3 — ``studio explain --from vN --to vM`` (studio/explain.py): composes
row/column deltas, schema deltas, per-column drift distances, flipped gates
and added/removed findings into a deterministic markdown report with NO
causal language ("because" is banned — facts only).

Item 4 — persistent eval sets (studio/eval_sets.py, the dbt-eval pattern):
human-vetted claims stored per dataset are re-verified on every save; a claim
invalidated by a data change flips verified -> rejected IN THE SAVE RECEIPT
with the distinct "claim invalidated by data change" messaging (never "agent
error"), and the flip persists into ``eval_claims.json``.

Determinism (locked here): receipts, version-diff sidecars and claims files
carry no timestamps; replaying the same save sequence in a fresh lake
reproduces byte-identical artifacts (the one exception mirrors lineage.jsonl:
an executor-produced receipt cites its lineage entry_id, which is a uuid per
run — the same discipline the run cards' ``drift_vs_previous.source_entry``
follows).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from studio import eval_sets, explain
from studio.cli import main as cli_main
from studio.data_quality import DriftPolicy, compare_versions, pk_duplicate_findings
from studio.datalake import DataLake


# --------------------------------------------------------------------------- fixtures

def _flawed_rows() -> list[dict]:
    """12 banking-flavored rows (same shape as tests/test_studio_lake.py)."""
    return [
        {
            "customer_id": f"CUST-{i:03d}",
            "loan_amnt": 5000 + 250 * i,
            "int_rate": 5.1 + 0.7 * i,
            "credit_score": "?" if i % 4 == 3 else 600 + 10 * i,
            "recovery_amount": 1200.50 if i % 3 == 0 else 0.0,
            "default": 1 if i % 3 == 0 else 0,
        }
        for i in range(12)
    ]


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


def _finding_kinds(receipt: dict) -> dict[str, dict]:
    """Receipt drift findings keyed by check kind."""
    return {finding["kind"]: finding for finding in receipt["drift"]["findings"]}


# ---------------------------------------------------------------------------
# Item 1 — auto-run the drift/contract engine on every save_version + PK continuity
# ---------------------------------------------------------------------------


def test_save_version_receipt_carries_renamed_typechange_and_pk_findings(lake: DataLake) -> None:
    """The Item 1 acceptance trio: a v2 with a renamed identifier column, a
    type change and a duplicated PK value lands all three findings on the
    receipt — from a PLAIN save_version call (zero drift flags passed), with
    the auto path capping severities at warning/info, never blocker."""
    rows = [
        {"customer_id": f"u{i}", "amount": 10.0 + i, "kind": "a" if i % 2 else "b"}
        for i in range(10)
    ]
    lake.register_rows("ds", rows)
    v2 = [
        {
            "customer_key": "u5" if i == 9 else f"u{i}",  # renamed + duplicated PK value
            "amount": "high" if i % 2 else "low",        # numeric -> text type change
            "kind": "a" if i % 2 else "b",
        }
        for i in range(10)
    ]
    version = lake.save_version("ds", v2)  # no policy, no flags
    assert version == 2

    receipt = lake.save_receipt("ds", 2)
    findings = _finding_kinds(receipt)
    assert {"missing_column", "type", "pk_uniqueness"} <= set(findings)
    # the renamed-away column, the type change and the duplicated key are all named
    assert findings["missing_column"]["columns"] == ["customer_id"]
    assert findings["type"]["columns"] == ["amount"]
    assert findings["type"]["evidence"] == {"reference": "numeric", "candidate": "categorical"}
    assert findings["pk_uniqueness"]["columns"] == ["customer_key"]
    assert findings["pk_uniqueness"]["evidence"] == {"duplicate_values": 1, "affected_rows": 2}
    # alert-fatigue discipline: the auto path never records a blocker
    assert all(f["severity"] in {"warning", "info"} for f in receipt["drift"]["findings"])
    assert findings["missing_column"]["severity"] == "warning"
    assert findings["type"]["severity"] == "warning"
    assert findings["pk_uniqueness"]["severity"] == "warning"
    assert receipt["drift"]["mode"] == "auto"
    assert receipt["drift"]["checks_total"] > 0  # the engine ran; everything else passed


def test_row_append_only_save_is_silent(lake: DataLake) -> None:
    """A row-append-only v2 (same schema, same value patterns, unique keys)
    records zero drift findings — the engine ran (checks_total > 0) and passed
    everything, so the receipt stays silent."""
    rows = [
        {"customer_id": f"u{i:02d}", "amount": 10.0 + i, "kind": "a" if i % 2 else "b"}
        for i in range(10)
    ]
    lake.register_rows("ds", rows)
    lake.save_version("ds", [*rows, {"customer_id": "u99", "amount": 42.0, "kind": "a"}])

    receipt = lake.save_receipt("ds", 2)
    assert receipt["drift"]["findings"] == []
    assert receipt["drift"]["notes"] == []
    assert receipt["drift"]["checks_total"] > 0


def test_action_save_schema_change_recorded_as_info_never_blocked(lake: DataLake) -> None:
    """An executor apply (drop_columns) legitimately changes schema: the save
    receipt's contract findings are downgraded to info and annotated with the
    producing lineage entry once append_lineage lands it — never blockers."""
    from studio.prep_session import PrepSession

    lake.register_rows("flawed", _flawed_rows())
    result = PrepSession(lake).apply("flawed", "drop_columns", {"columns": ["recovery_amount"]})
    assert result.new_version == 2

    receipt = lake.save_receipt("flawed", 2)
    findings = _finding_kinds(receipt)
    assert set(findings) == {"missing_column"}  # the dropped column, nothing else
    assert findings["missing_column"]["severity"] == "info"
    record = findings["missing_column"]["lineage_record"]
    assert record["action_id"] == "drop_columns"
    assert record["entry_id"] == result.lineage_id
    assert receipt["drift"]["produced_by_action"]["entry_id"] == result.lineage_id
    assert all(f["severity"] != "blocker" for f in receipt["drift"]["findings"])


def test_raw_refresh_keeps_blocker_severity(lake: DataLake) -> None:
    """A save carrying materialization provenance (the warehouse-sync shape:
    provenance dict -> lake_materialization metadata) is a RAW REFRESH — its
    schema findings keep the natural blocker severity the drift engine assigns."""
    lake.register_rows("flawed", _flawed_rows())
    refreshed = [
        {"customer_id": row["customer_id"], "loan_amnt": row["loan_amnt"]} for row in _flawed_rows()
    ]
    lake.save_version(
        "flawed", refreshed,
        provenance={"source": "warehouse", "warehouse_job": "daily", "provider": "duckdb",
                    "query_sha256": "abc"},
    )
    receipt = lake.save_receipt("flawed", 2)
    assert receipt["drift"]["mode"] == "raw_refresh"
    missing = [f for f in receipt["drift"]["findings"] if f["kind"] == "missing_column"]
    assert {tuple(f["columns"]) for f in missing} == {
        ("int_rate",), ("credit_score",), ("recovery_amount",), ("default",),
    }
    assert all(f["severity"] == "blocker" for f in missing)


def test_v1_receipt_reports_pk_continuity_only(lake: DataLake) -> None:
    """The ingest receipt (version 1) has no previous version to compare, but
    PK continuity still applies: duplicated identifier values at ingest are a
    warning finding naming the column and the count."""
    rows = [
        {"customer_id": "c0" if i in (0, 3) else f"c{i}", "amount": 1.0 + i}
        for i in range(6)
    ]
    lake.register_rows("ing", rows)
    receipt = lake.save_receipt("ing", 1)
    assert receipt["drift"]["notes"] == ["version 1 has no previous version to compare"]
    assert receipt["version_diff"] is None
    (finding,) = receipt["drift"]["findings"]
    assert finding["kind"] == "pk_uniqueness"
    assert finding["columns"] == ["customer_id"]
    assert finding["severity"] == "warning"
    assert finding["evidence"] == {"duplicate_values": 1, "affected_rows": 2}


def test_zero_row_save_skips_drift_with_a_note(lake: DataLake) -> None:
    """Zero-row saves are legal (the guarded executor blocks them, a forced
    save must not crash): the drift engine refuses empty snapshots, so the
    receipt records the skip honestly instead of fabricating checks."""
    lake.register_rows("ds", [{"customer_id": "u0", "amount": 1.0}])
    lake.save_version("ds", [])
    receipt = lake.save_receipt("ds", 2)
    assert receipt["drift"]["findings"] == []
    assert receipt["drift"]["notes"] == [
        "auto-drift skipped: drift comparison requires two nonempty snapshots"
    ]


def test_compare_versions_reports_pk_uniqueness(lake: DataLake) -> None:
    """The manual ``studio drift`` engine reports the same PK continuity check
    (warning severity, duplicate counts as evidence) for a duplicated
    identifier column in the candidate version."""
    lake.register_rows("ds", [
        {"customer_id": f"u{i}", "amount": 1.0 + i} for i in range(5)
    ])
    lake.save_version("ds", [
        {"customer_id": "u0" if i % 2 else f"u{i}", "amount": 1.0 + i} for i in range(5)
    ])
    report = compare_versions(
        lake, "ds", reference_version=1, candidate_version=2, policy=DriftPolicy()
    )
    pk = [c for c in report["checks"] if c["details"] == "pk_uniqueness"]
    assert pk and not pk[0]["passed"]
    assert pk[0]["severity"] == "warning"
    assert pk[0]["affected_columns"] == ["customer_id"]
    assert pk[0]["evidence"] == {"duplicate_values": 1, "affected_rows": 3}


def test_pk_duplicate_findings_keys_on_profiler_identifier_tags() -> None:
    """pk_duplicate_findings reports ONLY identifier-tagged (entity-role)
    columns — a duplicated non-identifier column is not a PK finding."""
    from libs.harness_core.profiler import profile_tabular_data

    rows = [{"customer_id": "a", "note": "same"}, {"customer_id": "a", "note": "same"}]
    profile = profile_tabular_data("t", rows)
    (finding,) = pk_duplicate_findings(profile, rows)
    assert finding == {
        "kind": "pk_uniqueness",
        "column": "customer_id",
        "severity": "warning",
        "duplicate_values": 1,
        "affected_rows": 2,
    }


def test_save_receipt_reader_validates_like_the_lake(lake: DataLake) -> None:
    """The receipt reader raises the lake's own ValueError for unknown
    datasets/versions and for versions stored before Wave 1 receipts existed
    (a missing sidecar is the documented symptom, never a crash on save)."""
    rows = [{"customer_id": "u0", "amount": 1.0}]
    lake.register_rows("ds", rows)
    with pytest.raises(ValueError, match="is not registered"):
        lake.save_receipt("ghost", 1)
    with pytest.raises(ValueError, match="has no version 9"):
        lake.save_receipt("ds", 9)
    receipt = lake.save_receipt("ds")  # version defaults to latest
    assert receipt["version"] == 1
    # simulate a pre-Wave-1 version: delete the sidecar, the read says so
    (lake._dataset_dir("ds") / "save_receipt_v1.json").unlink()
    with pytest.raises(ValueError, match="no save receipt sidecar"):
        lake.save_receipt("ds", 1)


def test_receipts_are_byte_identical_for_identical_save_sequences(tmp_path: Path) -> None:
    """Determinism contract: replaying the same register + save sequence in a
    fresh lake reproduces byte-identical receipt + version-diff sidecars
    (sorted keys, no timestamps)."""
    rows = [
        {"customer_id": f"u{i}", "amount": 10.0 + i, "kind": "a" if i % 2 else "b"}
        for i in range(10)
    ]
    v2 = [{"customer_id": f"u{i}", "amount": 40.0 + i, "kind": "a" if i % 2 else "b"}
          for i in range(10)]

    first, second = DataLake(root=tmp_path / "a"), DataLake(root=tmp_path / "b")
    for lake in (first, second):
        lake.register_rows("ds", rows)
        lake.save_version("ds", v2)
    for sidecar in ("save_receipt_v2.json", "version_diff_v2.json", "save_receipt_v1.json"):
        left = (first._dataset_dir("ds") / sidecar).read_bytes()
        right = (second._dataset_dir("ds") / sidecar).read_bytes()
        assert left == right, sidecar


# ---------------------------------------------------------------------------
# Item 2 — golden version_diff sidecar
# ---------------------------------------------------------------------------


def _seed_sentinel_pair(lake: DataLake) -> None:
    """v1: 30 clean rows; v2: the 'reading' column 60% sentinel-inflated
    ('NA' tokens) — planted imbalance: a missingness gate flips and two new
    findings fire (Wave 0's sentinel-string screen included)."""
    clean = [{"id": f"r{i:02d}", "reading": 100.0 + i, "score": 50.0 + i} for i in range(30)]
    lake.register_rows("probe", clean)
    inflated = [
        {
            "id": f"r{i:02d}",
            "reading": "NA" if i % 5 < 3 else 200.0 + i,  # 18/30 = 60% sentinel
            "score": 50.0 + i,
        }
        for i in range(30)
    ]
    lake.save_version("probe", inflated)


def test_version_diff_sidecar_records_flips_and_row_delta(lake: DataLake) -> None:
    """The planted imbalance lands on the version_diff sidecar with exactly
    the flipped gates, added/removed findings and the row delta — and the
    receipt surfaces the same counts as a summary."""
    _seed_sentinel_pair(lake)
    diff = lake.version_diff("probe", 2)
    assert diff["reference_version"] == 1
    assert diff["rows"] == {"before": 30, "after": 30, "delta": 0}
    assert diff["gates_flipped"] == 1
    assert [flip["gate_id"] for flip in diff["gate_diff"]] == ["gen_gate_high_missingness"]
    assert diff["gate_diff"][0]["before_passed"] is True
    assert diff["gate_diff"][0]["after_passed"] is False
    assert {item["finding_id"] for item in diff["findings_diff"]} == {
        "core_stat_missing_value_columns", "core_stat_sentinel_string_columns",
    }
    assert diff["findings_added"] == 2 and diff["findings_removed"] == 0
    # the diff equals a direct recomputation against the two cached runs
    before, after = lake._load_run("probe", 1, "all"), lake._load_run("probe", 2, "all")
    from studio import lineage
    assert diff["gate_diff"] == lineage.gate_diff(before, after)
    assert diff["findings_diff"] == lineage.findings_diff(before, after)
    # ...and the receipt carries the summary
    receipt = lake.save_receipt("probe", 2)
    assert receipt["version_diff"] == {
        "reference_version": 1,
        "rows": {"before": 30, "after": 30, "delta": 0},
        "gates_flipped": 1,
        "findings_added": 2,
        "findings_removed": 0,
    }


def test_noop_save_produces_empty_version_diff(lake: DataLake) -> None:
    """A no-op change (identical rows re-saved) yields an empty diff: no
    flipped gates, no findings changes, zero row delta."""
    rows = [{"customer_id": f"u{i}", "amount": 10.0 + i} for i in range(8)]
    lake.register_rows("ds", rows)
    lake.save_version("ds", [dict(row) for row in rows])
    diff = lake.version_diff("ds", 2)
    assert diff["gates_flipped"] == 0
    assert diff["gate_diff"] == []
    assert diff["findings_diff"] == []
    assert diff["findings_added"] == 0 and diff["findings_removed"] == 0
    assert diff["rows"]["delta"] == 0


def test_version_one_has_no_version_diff(lake: DataLake) -> None:
    """Version 1 has no previous version: no sidecar, and the reader is
    explicit about it instead of fabricating an empty diff."""
    lake.register_rows("ds", [{"customer_id": "u0", "amount": 1.0}])
    assert lake.version_diff("ds", 1) is None
    assert not (lake._dataset_dir("ds") / "version_diff_v1.json").exists()


# ---------------------------------------------------------------------------
# Item 3 — studio explain --from vN --to vM
# ---------------------------------------------------------------------------


def test_explain_names_column_distance_new_finding_gate_flips_and_row_delta(lake: DataLake) -> None:
    """The Item 3 acceptance: for the sentinel-inflated column between two
    versions, explain names the column, its drift distance, the new finding,
    the gate flips and the row delta — facts only, no causal language."""
    _seed_sentinel_pair(lake)
    report = explain.explain(lake, "probe", 1, 2)

    assert report["rows"] == {"from": 30, "to": 30, "delta": 0}
    drift = {(item["column"], item["kind"]): item for item in report["drift"]}
    assert ("reading", "reference_quantile_cdf") in drift
    assert drift[("reading", "reference_quantile_cdf")]["evidence"]["distance"] == 1.0
    assert ("reading", "missingness") in drift
    assert report["gates"] == [
        {"gate_id": "gen_gate_high_missingness", "before_passed": True,
         "after_passed": False, "severity": "warning"},
    ]
    assert {item["finding_id"] for item in report["findings"]["added"]} == {
        "core_stat_missing_value_columns", "core_stat_sentinel_string_columns",
    }
    assert report["notes"] == []

    markdown = explain.render_markdown(report)
    assert "reading: reference_quantile_cdf distance 1.0 (threshold 0.25)" in markdown
    assert "gen_gate_high_missingness: True -> False" in markdown
    assert "added: core_stat_sentinel_string_columns" in markdown
    assert "rows: 30 -> 30 (delta +0)" in markdown
    # deterministic facts only — NEVER causal language
    lowered = markdown.lower()
    assert not any(word in lowered for word in ("because", "due to", "caused", "cause of"))


def test_explain_no_change_pair_is_empty(lake: DataLake) -> None:
    """A no-change pair (a version against itself, or two identical saves)
    yields an empty explanation: every diff section is empty."""
    rows = [{"customer_id": f"u{i}", "amount": 10.0 + i} for i in range(8)]
    lake.register_rows("ds", rows)
    lake.save_version("ds", [dict(row) for row in rows])

    for pair in ((1, 1), (1, 2)):
        report = explain.explain(lake, "ds", *pair)
        assert report["schema"] == {"columns_removed": [], "columns_added": [], "type_changes": []}
        assert report["drift"] == [] and report["gates"] == []
        assert report["findings"] == {"added": [], "removed": []}
        markdown = explain.render_markdown(report)
        assert "no recorded differences between the two versions" in markdown
        assert "## " not in markdown  # no section renders for an empty explanation


def test_explain_is_byte_identical_on_regeneration(tmp_path: Path) -> None:
    """Same stored state -> same bytes: regenerating the explanation of the
    same versions (and replaying the whole sequence in a fresh lake) produces
    identical markdown."""
    first, second = DataLake(root=tmp_path / "a"), DataLake(root=tmp_path / "b")
    for lake in (first, second):
        _seed_sentinel_pair(lake)
    left = explain.render_markdown(explain.explain(first, "probe", 1, 2))
    right = explain.render_markdown(explain.explain(second, "probe", 1, 2))
    assert left == right
    assert left == explain.render_markdown(explain.explain(first, "probe", 1, 2))


def test_explain_reports_schema_deltas(lake: DataLake) -> None:
    """Renamed/dropped/new columns and type changes are schema facts of the
    explanation (deterministic, not causal)."""
    lake.register_rows("ds", [
        {"customer_id": "u0", "amount": 1.5, "kind": "a"},
        {"customer_id": "u1", "amount": 2.5, "kind": "b"},
    ])
    lake.save_version("ds", [
        {"customer_key": "u0", "amount": "high", "kind": "a"},
        {"customer_key": "u1", "amount": "low", "kind": "b"},
    ])
    report = explain.explain(lake, "ds", 1, 2)
    assert report["schema"]["columns_removed"] == ["customer_id"]
    assert report["schema"]["columns_added"] == ["customer_key"]
    assert report["schema"]["type_changes"] == [
        {"column": "amount", "from_dtype": "numeric", "to_dtype": "categorical"}
    ]


def test_explain_notes_missing_cached_runs_instead_of_fabricating(lake: DataLake) -> None:
    """When a version's cached harness run is gone (deleted / stale engine
    fingerprint), the gates/findings sections stay empty and the notes say so
    — an explanation never invents a comparison."""
    _seed_sentinel_pair(lake)
    with sqlite3.connect(str(lake.db_path)) as conn:
        conn.execute("DELETE FROM runs WHERE dataset = 'probe' AND version = 1")
        conn.commit()
    report = explain.explain(lake, "probe", 1, 2)
    assert report["gates"] == [] and report["findings"] == {"added": [], "removed": []}
    assert any("no cached harness run for version 1" in note for note in report["notes"])
    # drift evidence comes from the stored rows, not the runs cache — it stays
    assert ("reading", "reference_quantile_cdf") in {
        (item["column"], item["kind"]) for item in report["drift"]
    }


def test_explain_validates_versions(lake: DataLake) -> None:
    lake.register_rows("ds", [{"customer_id": "u0", "amount": 1.0}])
    lake.save_version("ds", [{"customer_id": "u0", "amount": 2.0}])
    with pytest.raises(ValueError, match="has no version 3"):
        explain.explain(lake, "ds", 1, 3)
    with pytest.raises(ValueError, match="must not be later than"):
        explain.explain(lake, "ds", 2, 1)


# ---------------------------------------------------------------------------
# Item 4 — persistent eval sets (the dbt-eval pattern)
# ---------------------------------------------------------------------------


def _seed_claim_dataset(lake: DataLake) -> None:
    """v1: x ~ 1..7 (mean 4); v2: appended row keeps the mean at 4; the
    stored claim mean:x = 4 is vetted on v2 (the acceptance's v3 stand-in)."""
    rows = [{"x": i, "y": 10.0 + i} for i in range(1, 8)]
    lake.register_rows("evals", rows)
    lake.save_version("evals", [*rows, {"x": 4, "y": 14.0}])


def test_claim_invalidated_by_data_change_flips_in_the_save_receipt(lake: DataLake) -> None:
    """The dbt-eval acceptance: a claim vetted on the current version
    (mean:x = 4) flips verified -> rejected in the save receipt the moment a
    save changes the data — with evidence and the DISTINCT data-change
    messaging (never 'agent error')."""
    _seed_claim_dataset(lake)
    claim = eval_sets.add_claim(lake, "evals", metric="mean:x", expected_value=4,
                                note="finance's number")
    assert claim["status"] == "verified"
    assert claim["vetted_on_version"] == 2

    lake.save_version("evals", [{"x": 8 * i, "y": 10.0 + i} for i in range(1, 8)])
    receipt = lake.save_receipt("evals", 3)
    (flip,) = receipt["eval_claims"]["flips"]
    assert flip["claim_id"] == claim["claim_id"]
    assert flip["from"] == "verified" and flip["to"] == "rejected"
    assert "claim invalidated by data change" in flip["message"]
    assert "mean:x recomputed as 32.0 on v3" in flip["message"]
    assert "agent" not in flip["message"].lower()

    stored = eval_sets.list_claims(lake, "evals")
    assert stored[0]["status"] == "rejected"
    assert stored[0]["last_checked_version"] == 3
    assert stored[0]["vetted_on_version"] == 2  # the vetting provenance survives


def test_unchanged_claim_stays_verified(lake: DataLake) -> None:
    """A claim about data the save did not touch stays verified — no flip."""
    _seed_claim_dataset(lake)
    eval_sets.add_claim(lake, "evals", metric="mean:x", expected_value=4)
    eval_sets.add_claim(lake, "evals", metric="mean:y", expected_value=14.0)

    lake.save_version("evals", [{"x": i, "y": 50.0 + i} for i in range(1, 8)])
    receipt = lake.save_receipt("evals", 3)
    flips = {flip["metric"]: flip for flip in receipt["eval_claims"]["flips"]}
    assert set(flips) == {"mean:y"}  # only the touched claim flipped
    results = {item["metric"]: item for item in receipt["eval_claims"]["results"]}
    assert results["mean:x"]["status"] == "verified"
    assert results["mean:y"]["status"] == "rejected"


def test_claim_on_a_dropped_column_becomes_unverifiable(lake: DataLake) -> None:
    """When the save drops the claimed-about column, the claim is not
    rejected-as-wrong — it is no longer computable: verified -> unverifiable
    with the honest message."""
    _seed_claim_dataset(lake)
    eval_sets.add_claim(lake, "evals", metric="mean:x", expected_value=4)
    lake.save_version("evals", [{"y": 10.0 + i} for i in range(1, 8)])
    receipt = lake.save_receipt("evals", 3)
    (flip,) = receipt["eval_claims"]["flips"]
    assert flip["to"] == "unverifiable"
    assert "not computable on v3" in flip["message"]
    assert eval_sets.list_claims(lake, "evals")[0]["status"] == "unverifiable"


def test_add_claim_rejects_metrics_outside_the_registry(lake: DataLake) -> None:
    """Claims are restricted to the deterministic verification registry — a
    metric nothing can recompute is refused at add time, not stored as a
    permanently unverifiable claim."""
    _seed_claim_dataset(lake)
    with pytest.raises(ValueError, match="outside the deterministic verification registry"):
        eval_sets.add_claim(lake, "evals", metric="median:x", expected_value=4)


def test_add_claim_records_a_mismatching_vetting_honestly(lake: DataLake) -> None:
    """A claim whose expected value already disagrees with the stored data is
    recorded as rejected at vetting time — the vetter sees the mismatch
    immediately; nothing silently waits for a save to surface it."""
    _seed_claim_dataset(lake)
    claim = eval_sets.add_claim(lake, "evals", metric="row_count", expected_value=999)
    assert claim["status"] == "rejected"
    assert eval_sets.list_claims(lake, "evals")[0]["claim_id"] == claim["claim_id"]


def test_eval_claims_are_deterministic_across_replay(tmp_path: Path) -> None:
    """Replaying the same vet + save sequence in a fresh lake reproduces
    byte-identical claims files and receipts (claim ids are content hashes,
    no timestamps)."""
    first, second = DataLake(root=tmp_path / "a"), DataLake(root=tmp_path / "b")
    for lake in (first, second):
        _seed_claim_dataset(lake)
        eval_sets.add_claim(lake, "evals", metric="mean:x", expected_value=4)
        lake.save_version("evals", [{"x": 8 * i, "y": 10.0 + i} for i in range(1, 8)])
    left = (first._dataset_dir("evals") / "eval_claims.json").read_bytes()
    right = (second._dataset_dir("evals") / "eval_claims.json").read_bytes()
    assert left == right
    assert (first._dataset_dir("evals") / "save_receipt_v3.json").read_bytes() == \
           (second._dataset_dir("evals") / "save_receipt_v3.json").read_bytes()


# ---------------------------------------------------------------------------
# CLI surface — studio explain / studio eval-claims
# ---------------------------------------------------------------------------


def test_cli_explain_prints_markdown_and_json(lake: DataLake, capsys) -> None:
    _seed_sentinel_pair(lake)
    code = cli_main(["explain", "probe", "--from", "1", "--to", "2", "--root", str(lake.root)])
    assert code == 0
    out = capsys.readouterr().out
    assert out.startswith("# Explain - probe v1 -> v2")
    assert "reading: reference_quantile_cdf distance 1.0" in out

    code = cli_main(["explain", "probe", "--from", "1", "--to", "2",
                     "--json", "--root", str(lake.root)])
    assert code == 0
    import json as _json
    payload = _json.loads(capsys.readouterr().out)
    assert payload["dataset"] == "probe" and payload["from_version"] == 1


def test_cli_eval_claims_add_and_list(lake: DataLake, capsys) -> None:
    _seed_claim_dataset(lake)
    code = cli_main(["eval-claims", "evals", "--add",
                     '{"metric": "mean:x", "expected_value": 4}', "--root", str(lake.root)])
    assert code == 0
    assert "[VERIFIED] mean:x = 4" in capsys.readouterr().out

    lake.save_version("evals", [{"x": 8 * i, "y": 10.0 + i} for i in range(1, 8)])
    code = cli_main(["eval-claims", "evals", "--list", "--root", str(lake.root)])
    assert code == 0
    table = capsys.readouterr().out
    assert "mean:x" in table and "rejected" in table

    code = cli_main(["eval-claims", "evals", "--add", '{"metric": "median:x"}',
                     "--root", str(lake.root)])
    assert code == 1  # handled CLI error for a non-registry metric
    assert "outside the deterministic verification registry" in capsys.readouterr().err
