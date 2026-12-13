"""Fix Wave 9 — the KC12b SECOND-WALL hotfix: stream the save-receipt path.

The measurement (KC12b v2, Colab 51 GB VM, full Criteo 45,840,617 x 40):
the write (11.19 GB CSV, 45,840,618 lines exact), the ingest scan, the
harness, the profile and the run card ALL completed — then the process
died at exit 137 (OOM SIGKILL, t=8954s) inside
``_write_save_receipt -> _build_auto_drift``'s v1 branch, whose
``pk_duplicate_findings(get_snapshot_rows(...))`` full-materialized every
stored row as Python dicts (~3.9 KB/row). The 10M-row rung had PASSED —
not because the pass was flat, but because 39 GB happened to FIT in the
51 GB VM; 45.84M rows = ~178 GB did not. FIX-10 (wave 7) had already
disclosed the v2+ half as its known remaining wall
(``_build_auto_drift -> compare_versions -> get_snapshot_rows`` still
materializes both versions); the v1 PK branch went unmeasured until
KC12b. No try/except around a byproduct can catch a SIGKILL — the OOM
had to die, not be caught.

This batch streams every full-materialization consumer in the save-receipt
path over the wave-7 chunked-iterator pattern (``_iter_snapshot_row_chunks``
— the raw-snapshot sibling of FIX-10's ``_iter_version_row_chunks``):

1. **v1 PK continuity** — ``pk_duplicate_findings_streamed`` consumes the
   version in chunks, one identifier column per pass (its Counter is the
   check's own distinct-bounded state); findings are byte-identical to the
   pre-fix formula (pinned against a verbatim oracle below).
2. **v2+ drift** — ``compare_versions`` streams both versions; the profiles
   come from the lake's bounded strided analysis sample (the profiler's
   contract is a list — the platform's everywhere-else discipline; within
   ``ANALYSIS_SAMPLE_ROWS`` the sample IS the full snapshot, so every
   finding is byte-identical, pinned against a verbatim oracle). The
   DuckDB-side flip of the drift arithmetic stays P3's, out of scope.
3. **Row-fate index** (the ``append_lineage`` save-path consumer) and the
   **eval-claim recompute** stream too; the no-claims save path is pinned
   to never read a single row.
4. **Memory acceptance** — fresh subprocesses re-writing the save receipt
   (the exact pinned function) of a 1M-row v1 and a 1M-row v2 append peak
   under 200 MB RSS (the old path materialized ~3.9 GB of dicts at this
   size; 45.84M extrapolated to the 178 GB wall).
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from libs.harness_core.profiler import profile_tabular_data
from services.orchestrator_service.verification import _expected_metric_value
from studio import eval_sets, lineage
from studio.data_quality import DriftPolicy, compare_versions, pk_duplicate_findings, pk_duplicate_findings_streamed
from studio.datalake import DataLake

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


# ---------------------------------------------------------------------------
# The pre-fix formulas, verbatim — the byte-oracles (the wave-7 discipline:
# the streamed production path is compared against the ORIGINAL one-shot
# body transcribed here, never against itself)
# ---------------------------------------------------------------------------


def _reference_pk_duplicate_findings(profile, rows):
    """The PRE-wave-9 ``pk_duplicate_findings`` body, verbatim."""
    findings: list[dict] = []
    for column in sorted(profile.columns, key=lambda item: item.name):
        if column.dtype != "identifier" and "identifier" not in column.semantic_tags:
            continue
        counts: Counter = Counter()
        for row in rows:
            value = row.get(column.name)
            if value is None or value == "":
                continue
            counts[value] += 1
        duplicated = {value: count for value, count in counts.items() if count > 1}
        if duplicated:
            findings.append(
                {
                    "kind": "pk_uniqueness",
                    "column": column.name,
                    "severity": "warning",
                    "duplicate_values": len(duplicated),
                    "affected_rows": sum(duplicated.values()),
                }
            )
    return findings


def _reference_full_read_compare_versions(lake, dataset, *, reference_version, candidate_version, policy):
    """The PRE-wave-9 ``compare_versions`` body, verbatim (the full-materialization form).

    Both versions load whole via ``get_snapshot_rows``, both profiles come
    from the FULL row lists, and every check scans the materialized rows —
    exactly the code the KC12b second wall pinned at 45.84M rows
    (2 x ~178 GB of dicts). It imports the drift engine's own unchanged
    helpers, so any divergence the streamed engine develops shows up as a
    diff against what this full-read formula returns.
    """
    from studio.data_quality import ColumnPolicy, _cdf_at, _role
    from studio.exporters import export_odcs, export_openlineage_assertions
    from libs.harness_core.models import (
        AgentHarnessPayload,
        GateCheckResult,
        IndustryType,
        QualityGate,
    )
    from libs.harness_core.profiler import parse_dirty_numeric
    from studio.lineage import content_hash

    reference = lake.get_snapshot_rows(dataset, reference_version)
    candidate = lake.get_snapshot_rows(dataset, candidate_version)
    if not reference or not candidate:
        raise ValueError("drift comparison requires two nonempty snapshots")
    reference_profile = profile_tabular_data(dataset, reference)
    candidate_profile = profile_tabular_data(dataset, candidate)
    candidate_columns = {column.name: column for column in candidate_profile.columns}
    if unknown := set(policy.columns).difference(reference_profile.column_names):
        raise ValueError(f"policy refers to unknown reference columns: {sorted(unknown)}")
    gates, results, dictionary = [], [], []

    def check(column, kind, passed, severity, evidence):
        gate_id = f"reference_{kind}_{len(gates)}"
        gates.append(QualityGate(
            gate_id=gate_id, name=kind, severity=severity, check_description="Compare against saved reference",
            validation_logic=kind, remediation="Review the versioned schema and reference evidence.",
        ))
        results.append(GateCheckResult(
            gate_id=gate_id, passed=passed, severity=severity, details=kind,
            affected_columns=[column], evidence=evidence,
        ))

    matched = set()
    for base in reference_profile.columns:
        spec = policy.columns.get(base.name) or ColumnPolicy()
        names = [name for name in (base.name, *spec.aliases) if name in candidate_columns]
        role = spec.role or _role(reference_profile, base)
        dictionary.append({
            "column": base.name, "role": role, "unit": spec.unit, "dtype": base.dtype,
            "role_source": "operator" if spec.role else "profiler" if role else "unresolved",
            "candidate_columns": names, "semantic_tags": base.semantic_tags,
        })
        matched.update(names)
        if len(names) != 1:
            if names or spec.required:
                check(base.name, "ambiguous_alias" if names else "missing_column", False, "blocker", {"matches": names})
            continue
        name = names[0]
        other = candidate_columns[name]
        if base.dtype != other.dtype:
            check(name, "type", False, "blocker", {"reference": base.dtype, "candidate": other.dtype})
        delta = other.null_ratio - base.null_ratio
        check(name, "missingness", abs(delta) <= policy.missing_delta, "warning", {
            "delta": delta, "threshold": policy.missing_delta,
            "reference_count": len(reference), "candidate_count": len(candidate),
        })
        if base.dtype == other.dtype == "numeric":
            before = sorted(num for row in reference if (num := parse_dirty_numeric(row.get(base.name))) is not None)
            after = [num for row in candidate if (num := parse_dirty_numeric(row.get(name))) is not None]
            if before and after:
                anchors = sorted({before[round((len(before) - 1) * q)] for q in (0, .1, .25, .5, .75, .9, 1)})
                distance = max(abs(a - b) for a, b in zip(_cdf_at(before, anchors), _cdf_at(after, anchors)))
                check(name, "reference_quantile_cdf", distance <= policy.distribution_distance, "warning", {
                    "distance": distance, "threshold": policy.distribution_distance,
                    "reference_count": len(before), "candidate_count": len(after),
                })
        elif base.dtype == other.dtype and base.dtype in {"categorical", "boolean"} and role not in {"entity", "ignore"}:
            before = Counter(row.get(base.name) for row in reference if row.get(base.name) is not None)
            after = Counter(row.get(name) for row in candidate if row.get(name) is not None)
            total_before, total_after = before.total(), after.total()
            if total_before and total_after:
                distance = sum(abs(before[key]/total_before - after[key]/total_after) for key in before.keys() | after.keys()) / 2
                check(name, "category_distribution", distance <= policy.distribution_distance, "warning", {
                    "distance": distance, "threshold": policy.distribution_distance,
                    "reference_count": total_before, "candidate_count": total_after,
                    "new_category_count": len(after.keys() - before.keys()),
                })
        reference_keys = Counter(
            value
            for row in reference
            if (value := row.get(base.name)) is not None and value != ""
        )
        candidate_keys = Counter(
            value
            for row in candidate
            if (value := row.get(name)) is not None and value != ""
        )
        duplicated = {value: count for value, count in candidate_keys.items() if count > 1}
        if reference_keys and max(reference_keys.values()) == 1 and duplicated:
            check(name, "join_cardinality", False, "warning", {
                "reference_rows": len(reference),
                "reference_distinct": len(reference_keys),
                "candidate_rows": len(candidate),
                "candidate_distinct": len(candidate_keys),
                "duplicated_groups": len(duplicated),
                "affected_rows": sum(duplicated.values()),
                "max_group_size": max(duplicated.values()),
                "fan_out_ratio": round(len(candidate) / len(candidate_keys), 4),
            })
    for name in sorted(candidate_columns.keys() - matched):
        check(name, "new_column", False, "info", {})
    for finding in _reference_pk_duplicate_findings(candidate_profile, candidate):
        check(
            finding["column"],
            "pk_uniqueness",
            False,
            "warning",
            {
                "duplicate_values": finding["duplicate_values"],
                "affected_rows": finding["affected_rows"],
            },
        )
    payload = AgentHarnessPayload(
        industry=IndustryType.GENERAL, sub_domain="reference_drift", dataset_profile=candidate_profile,
        quality_gates=gates, gate_results=results, system_prompt_directive="Review versioned reference drift.",
    )
    return {
        "dataset": dataset, "reference_version": reference_version, "candidate_version": candidate_version,
        "reference_hash": content_hash(reference, reference_profile.column_names),
        "candidate_hash": content_hash(candidate, candidate_profile.column_names),
        "threshold_source": "reference policy", "reference_policy": policy.model_dump(mode="json"),
        "candidate_policy": None,
        "dictionary": dictionary, "checks": [item.model_dump() for item in results],
        "odcs": export_odcs(payload), "openlineage": export_openlineage_assertions(payload),
    }


# ---------------------------------------------------------------------------
# 1. the streaming snapshot primitive (get_snapshot_rows semantics, chunked)
# ---------------------------------------------------------------------------


def test_snapshot_row_chunks_match_get_snapshot_rows_at_every_chunk_size(lake: DataLake) -> None:
    """``_iter_snapshot_row_chunks`` is the streaming form of
    ``get_snapshot_rows``: same rows (raw strings, empty cell -> None), same
    order, at any chunk size — chunk boundaries never leak — and the lazy
    sequence (``_lazy_snapshot_rows``) answers ``len()`` from the registry
    and iterates the identical rows. Validation errors keep the old
    precedence and messages."""
    rows = [
        {"customer_id": f"u{i}", "amount": str(i), "note": "" if i % 2 else f"n{i}"}
        for i in range(25)
    ]
    lake.register_rows("ds", rows)
    expected = lake.get_snapshot_rows("ds", 1)
    assert expected[0] == {"customer_id": "u0", "amount": "0", "note": "n0"}
    assert expected[1]["note"] is None  # "" -> None, no typing anywhere in the snapshot read

    for chunk_rows in (1, 2, 7, 999, 10_000):
        assert [
            row for chunk in lake._iter_snapshot_row_chunks("ds", 1, chunk_rows=chunk_rows) for row in chunk
        ] == expected, chunk_rows

    lazy = lake._lazy_snapshot_rows("ds", 1)
    assert len(lazy) == 25
    assert list(lazy) == expected

    # a zero-row version streams to zero chunks and materializes to []
    lake.save_version("ds", [])
    assert lake.get_snapshot_rows("ds", 2) == []
    assert [row for chunk in lake._iter_snapshot_row_chunks("ds", 2) for row in chunk] == []
    assert len(lake._lazy_snapshot_rows("ds", 2)) == 0

    with pytest.raises(ValueError, match="has no version 9"):
        lake._iter_snapshot_row_chunks("ds", 9)
    with pytest.raises(ValueError, match="has no version 9"):
        lake._lazy_snapshot_rows("ds", 9)
    with pytest.raises(ValueError, match="is not registered"):
        lake._lazy_snapshot_rows("ghost", 1)
    with pytest.raises(ValueError, match="chunk_rows must be >= 1"):
        lake._iter_snapshot_row_chunks("ds", 1, chunk_rows=0)


# ---------------------------------------------------------------------------
# 2. the v1 PK-continuity pass (the pinned KC12b crash site)
# ---------------------------------------------------------------------------


def test_streamed_pk_findings_are_byte_identical_to_the_pre_fix_formula(lake: DataLake) -> None:
    """The streamed PK pass returns the PRE-fix formula's exact findings on a
    duplicate-PK fixture — multiple identifier columns, duplicated
    non-identifier columns, None and empty cells — at every chunk size, and
    the production one-shot (now a wrapper over the streamed form) agrees."""
    rows = [
        {
            "customer_id": "a" if i % 3 == 0 else f"c{i}",  # duplicated identifier
            "txn_id": f"t{i % 7}",                          # duplicated identifier
            "amount": 1.0 + i,                             # duplicated numeric (NOT a PK finding)
            "note": "same",                                # duplicated categorical (NOT a PK finding)
            "memo": None if i % 4 else "",                  # null/empty cells must be skipped, not counted
        }
        for i in range(12)
    ]
    profile = profile_tabular_data("t", rows)
    oracle = _reference_pk_duplicate_findings(profile, rows)
    assert oracle  # the fixture really carries duplicate PKs

    for chunk_rows in (1, 2, 7, 10_000):
        streamed = pk_duplicate_findings_streamed(
            profile,
            lambda chunk_rows=chunk_rows: iter(
                [rows[i : i + chunk_rows] for i in range(0, len(rows), chunk_rows)]
            ),
        )
        assert streamed == oracle, chunk_rows
    assert pk_duplicate_findings(profile, rows) == oracle  # the one-shot production form

    # and through the LAKE's own chunked iterator on a stored version
    lake.register_rows("pk", rows)
    stored = lake.get_snapshot_rows("pk", 1)
    assert pk_duplicate_findings_streamed(
        profile, lambda: lake._iter_snapshot_row_chunks("pk", 1)
    ) == _reference_pk_duplicate_findings(profile, stored)


def test_v1_receipt_pk_pass_is_byte_identical(lake: DataLake) -> None:
    """The save-receipt drift of a v1 ingest — the exact KC12b crash site —
    carries the same PK findings the pre-fix full-read pass produced."""
    rows = [
        {"customer_id": "c0" if i in (0, 3, 7) else f"c{i}", "amount": 1.0 + i}
        for i in range(9)
    ]
    lake.register_rows("ing", rows)
    receipt = lake.save_receipt("ing", 1)
    oracle = _reference_pk_duplicate_findings(lake.get_profile("ing"), lake.get_snapshot_rows("ing", 1))
    (finding,) = oracle
    assert finding["duplicate_values"] == 1 and finding["affected_rows"] == 3
    assert receipt["drift"]["findings"] == [
        {
            "kind": "pk_uniqueness",
            "columns": ["customer_id"],
            "severity": "warning",
            "evidence": {"duplicate_values": 1, "affected_rows": 3},
        }
    ]
    assert receipt["drift"]["checks_total"] == len(oracle)


# ---------------------------------------------------------------------------
# 3. the v2+ drift engine (the wall FIX-10 disclosed)
# ---------------------------------------------------------------------------


def _drift_rows_v1() -> list[dict]:
    return [
        {
            "customer_id": f"C-{i:03d}",
            "txn_id": f"T-{i:03d}",
            "amount": 100 + 1.5 * i,
            "rate": 0.1 + 0.01 * i,
            "region": f"r{i:02d}",
            "note": "ok" if i % 2 else "good",
            "dropped_col": "x",
        }
        for i in range(30)
    ]


def _drift_rows_v2() -> list[dict]:
    return [
        {
            "customer_id": "C-000" if i % 3 == 0 else f"C-{i:03d}",  # PK duplicated
            "txn_id": f"T-{i % 20:03d}",                            # join fan-out (was unique)
            "amount": 200 + 3 * i,                                  # quantile CDF moves
            "rate": "high" if i % 2 else "low",                     # type change
            "region": f"r{i % 5:02d}",                              # was unique -> fan-out
            "note": "" if i % 3 else "ok",                          # missingness delta + category shift
            "extra_col": "new",                                      # new column
        }
        for i in range(30)
    ]


def test_streamed_compare_versions_is_byte_identical_to_the_full_read_formula(lake: DataLake, monkeypatch) -> None:
    """The streamed drift engine returns the PRE-fix full-read formula's
    EXACT report — every check kind the fixture fires (type, missing_column,
    new_column, missingness, reference_quantile_cdf, category_distribution,
    join_cardinality, pk_uniqueness), the same hashes, the same dictionary
    and exports — and chunk boundaries never enter (chunk_rows=1 and 3 via
    the lake iterator)."""
    lake.register_rows("drifts", _drift_rows_v1())
    lake.save_version("drifts", _drift_rows_v2())

    policy = DriftPolicy()
    oracle = _reference_full_read_compare_versions(
        lake, "drifts", reference_version=1, candidate_version=2, policy=policy
    )
    fired = {check["details"] for check in oracle["checks"] if not check["passed"]}
    assert {"type", "missing_column", "new_column", "missingness",
            "reference_quantile_cdf", "category_distribution", "join_cardinality"} <= fired
    assert "pk_uniqueness" in fired

    report = compare_versions(lake, "drifts", reference_version=1, candidate_version=2, policy=policy)
    assert report == oracle
    assert json.dumps(report, sort_keys=True) == json.dumps(oracle, sort_keys=True)

    # chunk invariance: the lake's iterator re-chunked to pathological sizes
    # changes nothing (chunk boundaries never enter any counter or digest)
    original = DataLake._iter_snapshot_row_chunks
    for chunk_rows in (1, 3):
        def rechunked(self, name, version=None, *, chunk_rows=None, _rows=chunk_rows, _orig=original):
            return _orig(self, name, version, chunk_rows=_rows)

        monkeypatch.setattr(DataLake, "_iter_snapshot_row_chunks", rechunked)
        chunked = compare_versions(
            lake, "drifts", reference_version=1, candidate_version=2, policy=policy
        )
        monkeypatch.undo()
        assert chunked == oracle, chunk_rows

    # determinism: a second run is identical
    assert compare_versions(lake, "drifts", reference_version=1, candidate_version=2, policy=policy) == oracle


def test_v2_receipt_drift_is_byte_identical_to_the_full_read_formula(lake: DataLake) -> None:
    """The save receipt's drift section (the auto path, blocker capped at
    warning) equals the full-read oracle's failed checks mapped through the
    receipt's own record() shape — byte-identical, on the same v1->v2 pair."""
    lake.register_rows("drifts", _drift_rows_v1())
    lake.save_version("drifts", _drift_rows_v2())
    receipt = lake.save_receipt("drifts", 2)

    oracle = _reference_full_read_compare_versions(
        lake, "drifts", reference_version=1, candidate_version=2, policy=DriftPolicy()
    )
    expected_findings = [
        {
            "kind": str(check.get("details") or ""),
            "columns": [str(column) for column in (check.get("affected_columns") or [])],
            "severity": "warning" if check.get("severity") == "blocker" else str(check.get("severity")),
            "evidence": dict(check.get("evidence") or {}),
        }
        for check in oracle["checks"]
        if not check["passed"]
    ]
    assert receipt["drift"]["mode"] == "auto"
    assert receipt["drift"]["checks_total"] == len(oracle["checks"])
    assert receipt["drift"]["findings"] == expected_findings


# ---------------------------------------------------------------------------
# 4. the row-fate index build (the append_lineage save-path consumer)
# ---------------------------------------------------------------------------


def test_row_fate_index_builds_identically_from_lazy_streamed_rows(lake: DataLake) -> None:
    """``_build_row_fate_index`` now feeds the pure lineage builder lazy
    streamed sequences instead of materializing EVERY version at once; the
    index it produces equals the one built the OLD way — the same pure
    function handed materialized lists (the wave-2 byte-identity contract
    holds). Both key modes are pinned: identifier and content-hash."""
    rows_v1 = [{"customer_id": f"CUST-{i:03d}", "amount": 10.0 + i} for i in range(6)]
    rows_v2 = [row for row in rows_v1 if row["customer_id"] != "CUST-002"] + [
        {"customer_id": f"CUST-{i:03d}", "amount": 99.0 + i} for i in range(6, 9)
    ]
    lake.register_rows("ds", rows_v1)
    lake.save_version("ds", rows_v2)

    lazy_index = lake._build_row_fate_index("ds")
    materialized = {
        version: lake.get_snapshot_rows("ds", version) for version in (1, 2)
    }
    materialized_index = lineage.build_row_fate_index(
        "ds", lake.get_lineage("ds"), materialized,
        key_column=lineage.identifier_column_of(lake.get_profile("ds")), latest_version=2,
    )
    assert lazy_index == materialized_index

    # content-key mode (no identifier column): row_content_hash per streamed row
    plain_v1 = [{"amount": 10.0 + i} for i in range(5)]
    plain_v2 = [{"amount": 10.0 + i} for i in range(3)]
    lake.register_rows("plain", plain_v1)
    lake.save_version("plain", plain_v2)
    lazy_plain = lake._build_row_fate_index("plain")
    materialized_plain = {
        version: lake.get_snapshot_rows("plain", version) for version in (1, 2)
    }
    materialized_plain_index = lineage.build_row_fate_index(
        "plain", lake.get_lineage("plain"), materialized_plain,
        key_column=lineage.identifier_column_of(lake.get_profile("plain")), latest_version=2,
    )
    assert lazy_plain == materialized_plain_index
    assert lazy_plain["key_mode"] == "content"


# ---------------------------------------------------------------------------
# 5. the eval-claim recompute (audit: no-claims free, claims streamed)
# ---------------------------------------------------------------------------


def test_reverify_with_no_claims_never_reads_a_row(lake: DataLake, monkeypatch) -> None:
    """The common save path (NO stored claims) is FREE: reverify returns
    before a single row is read — pinned by making every row reader raise."""
    lake.register_rows("evals", [{"u": f"u{i}", "amount": 1.0 + i} for i in range(4)])

    def explode(*args, **kwargs):
        raise AssertionError("the no-claims reverify path must not read rows")

    monkeypatch.setattr(DataLake, "get_snapshot_rows", explode)
    monkeypatch.setattr(DataLake, "_iter_snapshot_row_chunks", explode)
    monkeypatch.setattr(DataLake, "_lazy_snapshot_rows", explode)
    assert eval_sets.reverify_saved_claims(lake, "evals", 1) == {
        "checked": 0, "results": [], "flips": []
    }


def test_claim_recompute_is_byte_identical_to_the_full_read_path(lake: DataLake) -> None:
    """With claims present, the streamed recompute returns the PRE-fix
    full-read results exactly: every registry metric kind (row_count, mean,
    null_ratio, positive_class_count, class_distribution) recomputed the OLD
    way — full ``get_snapshot_rows`` materialization + full-row profile —
    equals ``evaluate_claim``'s streamed answer, and the save-receipt flip
    keeps its data-change message."""
    rows_v1 = [
        {"customer_id": f"u{i:04d}", "amount": 10.0 + i, "flag": 1 if i % 3 == 0 else 0}
        for i in range(2_000)
    ]
    rows_v2 = [
        {"customer_id": f"u{i:04d}", "amount": 40.0 + i, "flag": 1 if i % 4 == 0 else 0}
        for i in range(2_000)
    ]
    lake.register_rows("evals", rows_v1)

    # vet one claim of every registry metric kind on v1, at the value the
    # data itself reports (the operator's vetting flow)
    metrics = ("row_count", "mean:amount", "null_ratio:amount", "positive_class_count:flag",
               "class_distribution:flag")
    for metric in metrics:
        probe = eval_sets.evaluate_claim(lake, "evals", 1, {"metric": metric, "expected_value": None})
        assert probe["recomputed_value"] is not None, metric
        eval_sets.add_claim(lake, "evals", metric=metric, expected_value=probe["recomputed_value"])

    lake.save_version("evals", rows_v2)
    receipt = lake.save_receipt("evals", 2)

    # streamed evaluate_claim == the pre-fix full-read computation, per metric
    claims = eval_sets.list_claims(lake, "evals")
    assert len(claims) == 5
    # row_count and null_ratio:amount are unchanged by the v2 data -> verified;
    # mean/positive_class_count/class_distribution moved -> rejected (the flip)
    expected_status = {
        "row_count": "verified", "null_ratio:amount": "verified",
        "mean:amount": "rejected", "positive_class_count:flag": "rejected",
        "class_distribution:flag": "rejected",
    }
    for claim in claims:
        full_rows = lake.get_snapshot_rows("evals", 2)  # the old basis
        full_profile = profile_tabular_data("evals", full_rows)
        _, old_value = _expected_metric_value(claim["metric"], eval_sets._claim_payload(full_profile), full_rows)
        streamed = eval_sets.evaluate_claim(lake, "evals", 2, claim)
        assert streamed["recomputed_value"] == old_value, claim["metric"]
        assert streamed["status"] == expected_status[claim["metric"]], claim["metric"]

    (mean_flip,) = [flip for flip in receipt["eval_claims"]["flips"] if flip["metric"] == "mean:amount"]
    assert mean_flip["from"] == "verified" and mean_flip["to"] == "rejected"
    assert "claim invalidated by data change" in mean_flip["message"]


# ---------------------------------------------------------------------------
# 6. memory acceptance (the wave-7 pattern: fresh subprocess, OS peak RSS)
# ---------------------------------------------------------------------------

#: The measurement child: re-writes the save receipt of one stored version —
#: THE pinned KC12b crash function — in a FRESH process and reports its own
#: lifetime peak RSS (OS-tracked peak working set on Windows, ru_maxrss on
#: POSIX). The receipt pass covers the whole second wall: the v1 PK pass and
#: the v2+ streamed drift, plus the claims/diff byproducts around them.
_MEASURE_CHILD = '''
import json
import sys

sys.path.insert(0, sys.argv[1])


def peak_rss_bytes():
    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32]
        query.restype = ctypes.c_int
        if not query(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            raise SystemExit("GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) * (1 if sys.platform == "darwin" else 1024)


from studio.datalake import DataLake

lake = DataLake(root=sys.argv[2])
name, version = sys.argv[3], int(sys.argv[4])
lake._write_save_receipt(name, version, lake._load_run(name, version, "all"), "auto")
receipt = lake.save_receipt(name, version)
print(
    json.dumps(
        {
            "version": receipt["version"],
            "row_count": receipt["row_count"],
            "drift_notes": receipt["drift"]["notes"],
            "drift_findings": receipt["drift"]["findings"],
            "checks_total": receipt["drift"]["checks_total"],
            "peak_rss_bytes": peak_rss_bytes(),
        }
    )
)
'''


def _stream_fixture_rows(row_count: int, amount_shift: float):
    """A Criteo-shaped 3-column fixture with BOUNDED distinct values: the
    per-check accumulators stay small (997 ids / 97 amounts / 3 regions), so
    the memory test measures the streaming, not the checks' own state."""
    for i in range(row_count):
        yield {
            "order_id": f"ORD-{i % 997:04d}",
            "amount": round((i % 97) * 0.25 + amount_shift, 2),
            "region": ("eu", "us", "ap")[i % 3],
        }


@pytest.fixture(scope="module")
def million_row_lake(tmp_path_factory):
    """v1 = 1M rows; v2 = a second 1M-row file APPENDED (the drift pass runs
    at save time inside the append). Both saves ran the (now streamed)
    receipt path in-process; the acceptance children below re-run the
    receipt in fresh subprocesses to measure it in isolation."""
    root = tmp_path_factory.mktemp("w9_million")
    csv_v1 = root / "criteo_v1.csv"
    csv_v2 = root / "criteo_v2.csv"
    DataLake._write_csv(csv_v1, _stream_fixture_rows(1_000_000, 0.0), ["order_id", "amount", "region"])
    # shift > 0.25 x the 24-wide uniform range, or the quantile-CDF finding
    # correctly stays under the distribution threshold (5.0 measured 0.206 < 0.25)
    DataLake._write_csv(csv_v2, _stream_fixture_rows(1_000_000, 10.0), ["order_id", "amount", "region"])
    lake = DataLake(root=root / "lake")
    lake.register_file("criteo_shape", str(csv_v1))
    lake.register_file("criteo_shape", str(csv_v2), append=True)
    return lake


def _measure_receipt(lake: DataLake, version: int, tmp_path: Path) -> tuple[dict, str, str]:
    sidecar = lake._dataset_dir("criteo_shape") / f"save_receipt_v{version}.json"
    before = sidecar.read_text(encoding="utf-8")
    child = tmp_path / "measure_child.py"
    child.write_text(_MEASURE_CHILD, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(child), str(REPO_ROOT), str(lake.root), "criteo_shape", str(version)],
        capture_output=True, text=True, timeout=1800,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])
    after = sidecar.read_text(encoding="utf-8")
    return report, before, after


def test_v1_save_receipt_memory_stays_flat_on_1m_rows(million_row_lake, tmp_path: Path) -> None:
    """Acceptance: the v1 save-receipt PK pass (KC12b's pinned crash site)
    at 1M rows peaks under 200 MB in a fresh child process — the old
    full-materialization read ~1M dicts here (the KC12 1M ingest rung
    measured 3,934 MB dominated by exactly this class of read-back), and
    45.84M rows extrapolated to the 178 GB wall. The re-written receipt is
    byte-identical to the sidecar the save produced (replay determinism),
    and the duplicate-PK finding actually fires on the streamed pass."""
    report, before, after = _measure_receipt(million_row_lake, 1, tmp_path)
    assert report["version"] == 1 and report["row_count"] == 1_000_000
    assert report["drift_notes"] == ["version 1 has no previous version to compare"]
    (finding,) = report["drift_findings"]
    assert finding["kind"] == "pk_uniqueness" and finding["columns"] == ["order_id"]
    assert finding["evidence"] == {"duplicate_values": 997, "affected_rows": 1_000_000}
    assert after == before  # the replay re-wrote the receipt byte-identically
    peak_mb = report["peak_rss_bytes"] / 1e6
    print(f"[w9-acceptance] v1 save-receipt PK pass, 1M rows: peak RSS {peak_mb:.0f} MB (budget 200 MB)")
    assert peak_mb < 200, f"peak RSS during the v1 receipt pass was {peak_mb:.0f} MB (budget: 200 MB)"


def test_v2_append_receipt_drift_memory_stays_flat_on_1m_rows(million_row_lake, tmp_path: Path) -> None:
    """Acceptance: the v2+ save-receipt drift pass (the half FIX-10
    disclosed) on a 1M-row appended version — both versions streamed, the
    quantile-CDF finding firing — peaks under 200 MB in a fresh child
    process. The old engine materialized BOTH versions here (2 x the ~1M
    dicts); at the pinned wall that is 2 x 178 GB. Byte-identical replay
    again."""
    report, before, after = _measure_receipt(million_row_lake, 2, tmp_path)
    assert report["version"] == 2 and report["row_count"] == 1_000_000
    findings = {finding["kind"]: finding for finding in report["drift_findings"]}
    assert findings["reference_quantile_cdf"]["columns"] == ["amount"]  # the number moved
    assert all(f["severity"] in {"warning", "info"} for f in report["drift_findings"])
    assert findings["pk_uniqueness"]["evidence"] == {"duplicate_values": 997, "affected_rows": 1_000_000}
    assert after == before
    peak_mb = report["peak_rss_bytes"] / 1e6
    print(f"[w9-acceptance] v2 append drift pass, 1M rows x2: peak RSS {peak_mb:.0f} MB (budget 200 MB)")
    assert peak_mb < 200, f"peak RSS during the v2 receipt drift pass was {peak_mb:.0f} MB (budget: 200 MB)"
