"""studio/eval_sets.py — persistent eval sets: vetted claims re-verified on every save.

The dbt-eval pattern (expert panel consensus item #5): ``/verify`` is one-shot
per request — a claim is checked when the agent reports and never again. The
motivating failure mode is the silent regression nobody re-checked: "a change
made the agent start answering 4. Nobody noticed until finance did." Stored
claims close that gap: a HUMAN-VETTED claim about a dataset (``{"metric":
"mean:x", "expected_value": 4}``) is persisted per dataset and RE-VERIFIED on
every ``save_version`` — a data change that invalidates a once-true claim is
flagged in the save receipt the moment the new version lands, not months later.

Wave 2 — dbt-eval SQL assertions (R4 #8): ``query_dataset`` is already a
read-only single-SELECT sandbox, but ``/verify``'s metric registry is
fixed-name-only (``verification.py``), so the dbt-evals pattern (assertions on
agent SQL — dbt shipped evals Dec 2026 as an experimental flag, Report 18 F6)
could not be expressed. A stored claim may now carry ``{sql, expected: {row_count
/ cell values / tolerance}}``: ``sql`` is the assertion's GROUND-TRUTH
definition (a single read-only SELECT over ``data``), ``expected`` is the
vet-time snapshot of its result. Grading (``grade_agent_sql``) re-executes the
ground truth on the target version and compares the AGENT's SQL result against
it — order-insensitively, with float tolerance — so an assertion graded on a
HELD-OUT LATER version catches both the ``is_demo`` failure (Report 09 F30:
an agent SQL ignoring the demo flag mis-counted active users) and the
gaming case dbt Wizard shares (R4 #8's risk): an agent that hardcodes the
literal expected table passes on the vet version and FAILS on the later one,
while the correct query keeps passing. The stored ``expected`` snapshot is
the bait, never the grading target — grading always recomputes the truth per
version.

Determinism contract (locked by tests)
-------------------------------------
The claims file (``<dataset_dir>/eval_claims.json``) and every re-verification
result are pure functions of stored state: claims sorted by ``claim_id``,
``claim_id`` = sha256 of the canonical claim spec, NO timestamps, recomputation
on the stored version's snapshot rows. Replaying the same save sequence in a
fresh lake reproduces byte-identical artifacts.

Distinct messaging (R4's alert-fatigue caution)
-----------------------------------------------
A REJECTED claim here is NOT an agent error — the /verify semantics ("the
agent misreported a value") do not apply. The claim was true when a human
vetted it; the DATA moved underneath it. Rejected results therefore say
"claim invalidated by data change" with the recomputed evidence, and never
frame the flip as an agent fault. A REJECTED SQL-ASSERTION GRADE is the one
place where "the submitted SQL is wrong" IS the finding — that is the product
(dbt-eval grades agent SQL) — and only the grade says so; the save-path
re-verification of the assertion itself never frames data movement as a fault.

Honest scope, documented per field:

* Metrics are restricted to the deterministic verification registry
  (``services/orchestrator_service/verification.py`` — ``row_count``,
  ``column_count``, ``mean:``/``null_ratio:``/``positive_class_count:``/
  ``class_distribution:<column>``): recomputed on the FULL stored snapshot
  rows of the version under check, with ``_values_match`` tolerance for
  floats. A metric outside the registry is REFUSED at add time (a claim that
  can never be recomputed must not be stored) and reported unverifiable if
  its column vanishes from a later version.
* SQL assertions reuse the ``query_dataset`` sandbox VERBATIM by calling
  ``DataLake.query`` (pinned parquet path, external access off, memory /
  thread / timeout caps, single-SELECT-only, introspection blocked) — no
  DuckDB policy is re-implemented here. Results larger than
  ``ASSERTION_MAX_ROWS`` are UNVERIFIABLE rather than partially compared.
  A malformed assertion SQL is REFUSED at add time (the same
  never-recomputable-claim rule as out-of-registry metrics); a SQL that ran
  at vet time but breaks on a later version flips verified ->
  unverifiable in the save receipt, never crashing the save.
* The save-path re-verification of a SQL assertion checks COMPUTABILITY,
  not value stability: the assertion's ground truth legitimately tracks
  the data (that is the feature — grading recomputes it per version), so a
  data change is NOT a flip. Only the assertion breaking (dropped column,
  schema change) flips it to unverifiable.
* Claims are added ONLY through ``add_claim`` / ``add_sql_claim`` (APIs for
  the human vetter); nothing in the platform auto-generates them.
* Re-ingest (``register_rows(replace=True)``) drops the whole dataset
  directory — claims die with the dataset identity they described. The
  continuity guarantee applies across ``save_version`` / warehouse-sync
  saves, which is where the dbt-eval regression lives.

stdlib + existing platform deps only; no new dependencies.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from libs.harness_core.models import AgentHarnessPayload, DatasetProfile, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.orchestrator_service.verification import (
    _expected_metric_value,
    _values_match,
)
from studio.lineage import canonical_json

__all__ = [
    "ASSERTION_MAX_ROWS",
    "ClaimSpec",
    "SqlClaimSpec",
    "add_claim",
    "add_sql_claim",
    "claims_path",
    "evaluate_claim",
    "evaluate_sql_claim",
    "grade_agent_sql",
    "list_claims",
    "reverify_saved_claims",
]

#: The deterministic metric forms ``verification._expected_metric_value``
#: recomputes (the single source of truth — this mirror exists only to fail
#: fast at add time with a helpful message). ``<column>`` is the column name.
_METRIC_RE = re.compile(
    r"^(?:row_count|column_count|mean:[^:]+|null_ratio:[^:]+"
    r"|positive_class_count:[^:]+|class_distribution:[^:]+)$"
)

_VERIFIED_MESSAGE = "claim holds on v{version}: {metric} recomputed as {value!r}"

#: The stored claim kind of a dbt-eval SQL assertion (metric claims carry no
#: ``kind`` key — their shape is frozen by the Wave 1 tests).
SQL_CLAIM_KIND = "sql"

#: Hard cap on rows compared for one SQL assertion (both the ground truth and
#: the graded agent result): larger result sets are UNVERIFIABLE rather than
#: partially compared, and the cap bounds the order-insensitive matcher.
ASSERTION_MAX_ROWS = 1_000

#: Cap on the expected-table snapshot auto-captured at add time (the visible
#: bait table; grading recomputes the truth per version and never reads it).
_CAPTURED_TABLE_CAP = 50


class ClaimSpec(BaseModel):
    """One human-vetted claim as submitted to ``add_claim`` (strict shape)."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    expected_value: Any = None
    note: str | None = None


class SqlClaimSpec(BaseModel):
    """One dbt-eval SQL assertion as submitted to ``add_sql_claim`` (strict shape).

    ``sql`` is the assertion's GROUND-TRUTH definition (a single read-only
    SELECT over ``data`` — the query_dataset grammar). ``expected`` is the
    vet-time snapshot: ``{"row_count"?: int, "values"?: [[cell, ...], ...],
    "tolerance"?: number}``; omitted -> auto-captured from the ground truth's
    own result at add time.
    """

    model_config = ConfigDict(extra="forbid")

    sql: str
    expected: dict[str, Any] | None = None
    note: str | None = None


def claims_path(lake: Any, name: str) -> Path:
    """The per-dataset claims sidecar path (``<dataset_dir>/eval_claims.json``)."""
    return Path(lake._dataset_dir(name)) / "eval_claims.json"


def list_claims(lake: Any, name: str) -> list[dict[str, Any]]:
    """Stored claims for a dataset, sorted by claim_id ([] when none yet)."""
    path = claims_path(lake, name)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []  # an unreadable claims file is reported as no claims, never fatal
    claims = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(claims, list):
        return []
    return sorted(
        (claim for claim in claims if isinstance(claim, dict)),
        key=lambda claim: str(claim.get("claim_id")),
    )


def _write_claims(lake: Any, name: str, claims: list[dict[str, Any]]) -> None:
    """Persist the claims file: sorted by claim_id, sorted keys, no timestamps."""
    path = claims_path(lake, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(claims, key=lambda claim: str(claim.get("claim_id")))
    path.write_text(
        json.dumps(
            {"dataset": name, "claims": ordered},
            indent=2, sort_keys=True, ensure_ascii=False, default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def _claim_id(spec: ClaimSpec) -> str:
    """Deterministic identity of a claim spec (sha256 of its canonical form)."""
    digest = hashlib.sha256(
        canonical_json(
            {"metric": spec.metric, "expected_value": spec.expected_value}
        ).encode("utf-8")
    ).hexdigest()
    return digest[:16]


def _vetted_metric_profile(name: str, rows: list[dict[str, Any]]) -> DatasetProfile:
    """Profile the rows a claim is recomputed on (the claim basis).

    KC12b second wall: this used to receive the FULL materialized snapshot
    (``get_snapshot_rows`` — ~3.9 KB/row as dicts, 45.84M rows ≈ 178 GB).
    The claim recompute now feeds it the lake's bounded analysis sample
    (``_snapshot_analysis_sample`` — the profiler's contract is a row
    list, so the bounded input is the platform's own analysis-sample
    discipline); within ``ANALYSIS_SAMPLE_ROWS`` the sample IS the full
    snapshot, so vetted results are byte-identical there.
    """
    return profile_tabular_data(name, rows)


def _claim_payload(profile: DatasetProfile) -> AgentHarnessPayload:
    """Minimal harness payload so claims reuse the ONE metric registry."""
    return AgentHarnessPayload(
        industry=IndustryType.GENERAL,
        sub_domain="eval_sets",
        dataset_profile=profile,
        quality_gates=[],
        gate_results=[],
        system_prompt_directive="Persistent eval-set claim verification.",
    )


def evaluate_claim(
    lake: Any, name: str, version: int, claim: dict[str, Any]
) -> dict[str, Any]:
    """Recompute ONE stored claim against a stored version's rows.

    Returns ``{"claim_id", "metric", "expected_value", "status",
    "recomputed_value", "checked_version", "message"}`` — statuses are the
    verifier's ``verified`` / ``rejected`` / ``unverifiable`` with the
    distinct eval-set messaging (a data-change rejection is never framed as
    an agent error).

    KC12b second wall audit: the common save-path case — NO stored claims —
    is free (``reverify_saved_claims`` returns before any row is read);
    with claims, this recompute used to full-materialize the version per
    claim via ``get_snapshot_rows``. It now streams: the claim basis
    profile comes from the bounded analysis sample (see
    ``_vetted_metric_profile``) and the version's rows enter the metric
    registry as a lazy snapshot sequence (``_lazy_snapshot_rows`` —
    ``len()`` registry-sourced, the metric folds walk the CSV in bounded
    chunks), so every fold metric (row_count, mean, positive_class_count,
    class_distribution) is byte-identical at any size; only the
    profile-backed fields (null_ratio, column existence/count) are
    sample-based above ``ANALYSIS_SAMPLE_ROWS``, like every other profile
    the platform keeps.
    """
    metric = str(claim.get("metric") or "")
    expected = claim.get("expected_value")
    rows = lake._lazy_snapshot_rows(name, version)
    if not rows:
        return {
            "claim_id": claim.get("claim_id"),
            "metric": metric,
            "expected_value": expected,
            "status": "unverifiable",
            "recomputed_value": None,
            "checked_version": version,
            "message": f"claim not computable on v{version}: the version has no rows",
        }
    profile = _vetted_metric_profile(name, lake._snapshot_analysis_sample(name, version))
    computable, recomputed = _expected_metric_value(
        metric, _claim_payload(profile), rows
    )
    if not computable:
        return {
            "claim_id": claim.get("claim_id"),
            "metric": metric,
            "expected_value": expected,
            "status": "unverifiable",
            "recomputed_value": None,
            "checked_version": version,
            "message": (
                f"claim not computable on v{version}: metric or column outside the "
                "deterministic verification registry on this version"
            ),
        }
    if _values_match(expected, recomputed):
        status: Literal["verified", "rejected", "unverifiable"] = "verified"
        message = _VERIFIED_MESSAGE.format(version=version, metric=metric, value=recomputed)
    else:
        status = "rejected"
        message = (
            f"claim invalidated by data change: {metric} recomputed as {recomputed!r} "
            f"on v{version} (vetted {expected!r} on v{claim.get('vetted_on_version')})"
        )
    return {
        "claim_id": claim.get("claim_id"),
        "metric": metric,
        "expected_value": expected,
        "status": status,
        "recomputed_value": recomputed,
        "checked_version": version,
        "message": message,
    }


def add_claim(
    lake: Any,
    name: str,
    *,
    metric: str,
    expected_value: Any,
    note: str | None = None,
) -> dict[str, Any]:
    """Vet and store ONE human-submitted claim for a dataset's latest version.

    The claim is vetted IMMEDIATELY against the latest version's stored rows:
    its recorded status is what the data says today (a claim whose expected
    value already disagrees with the stored data is kept as ``rejected`` —
    the vetter sees the mismatch at add time, the receipt carries it on every
    save). Re-adding an identical claim (same metric + expected value) is
    idempotent: it re-vets and updates the note. Returns the stored record.
    """
    spec = ClaimSpec(metric=metric, expected_value=expected_value, note=note)
    name = lake._validate_name(name)
    lake._require_dataset(name)
    if not _METRIC_RE.match(spec.metric):
        raise ValueError(
            f"metric {spec.metric!r} is outside the deterministic verification "
            "registry; supported forms: row_count, column_count, mean:<column>, "
            "null_ratio:<column>, positive_class_count:<column>, "
            "class_distribution:<column>"
        )
    version = lake.latest_version(name)
    claim_id = _claim_id(spec)
    record: dict[str, Any] = {
        "claim_id": claim_id,
        "metric": spec.metric,
        "expected_value": spec.expected_value,
        "note": spec.note,
        "vetted_on_version": version,
        "status": "verified",
        "last_checked_version": version,
    }
    result = evaluate_claim(lake, name, version, record)
    record["status"] = result["status"]
    claims = [claim for claim in list_claims(lake, name) if claim.get("claim_id") != claim_id]
    claims.append(record)
    _write_claims(lake, name, claims)
    return record


# ---------------------------------------------------------------------------
# dbt-eval SQL assertions (R4 #8): {sql (ground truth), expected: snapshot}
# ---------------------------------------------------------------------------


def _sql_claim_id(spec: SqlClaimSpec, expected: dict[str, Any]) -> str:
    """Deterministic identity of a SQL assertion (sha256 of its canonical form)."""
    digest = hashlib.sha256(
        canonical_json(
            {"kind": SQL_CLAIM_KIND, "sql": spec.sql, "expected": expected}
        ).encode("utf-8")
    ).hexdigest()
    return digest[:16]


def _normalize_expected(expected: Any) -> dict[str, Any]:
    """Validate + normalize the expected spec ``{row_count? / values? / tolerance?}``."""
    if expected is None:
        return {}
    if not isinstance(expected, dict):
        raise ValueError(
            f"expected must be an object {{row_count?, values?, tolerance?}}, got {expected!r}"
        )
    normalized: dict[str, Any] = {}
    if "row_count" in expected:
        row_count = expected["row_count"]
        if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0:
            raise ValueError(f"expected.row_count must be a non-negative int, got {row_count!r}")
        normalized["row_count"] = row_count
    if "values" in expected:
        values = expected["values"]
        if not isinstance(values, list) or not all(
            isinstance(row, list) for row in values
        ):
            raise ValueError(
                "expected.values must be a list of rows (lists of cells), got "
                f"{values!r}"
            )
        normalized["values"] = values
    if "tolerance" in expected:
        tolerance = expected["tolerance"]
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance < 0:
            raise ValueError(
                f"expected.tolerance must be a non-negative number, got {tolerance!r}"
            )
        normalized["tolerance"] = tolerance
    if "row_count" not in normalized and "values" not in normalized:
        raise ValueError(
            "expected must specify row_count and/or values (a claim that asserts "
            "nothing cannot be vetted)"
        )
    return normalized


def _cell_matches(actual: Any, expected: Any, tolerance: Any) -> bool:
    """Tolerance-aware cell equality (the ``_values_match`` doctrine by default)."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual == expected
    if tolerance is not None:
        if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            return abs(actual - expected) <= max(float(tolerance) * abs(expected), 1e-9)
        return actual == expected
    return _values_match(actual, expected)


def _row_matches(actual: list[Any], expected: list[Any], tolerance: Any) -> bool:
    if len(actual) != len(expected):
        return False
    return all(_cell_matches(a, e, tolerance) for a, e in zip(actual, expected))


def _compare_row_sets(
    actual_rows: list[list[Any]], expected_rows: list[list[Any]], tolerance: Any
) -> tuple[bool, list[str]]:
    """ORDER-INSENSITIVE row-set comparison with float tolerance.

    Greedy multiset matching in stored order (deterministic; bounded by
    ``ASSERTION_MAX_ROWS``): every actual row pairs with the first unused
    expected row that matches cell-wise, so row order and duplicate order
    never matter. Returns ``(ok, problems)``; problems name counts first,
    then up to three sample unmatched rows per side.
    """
    problems: list[str] = []
    if len(actual_rows) != len(expected_rows):
        problems.append(
            f"row count: {len(actual_rows)} actual vs {len(expected_rows)} expected"
        )
    used = [False] * len(expected_rows)
    unmatched_actual: list[list[Any]] = []
    for actual in actual_rows:
        match_index = next(
            (
                index
                for index, expected in enumerate(expected_rows)
                if not used[index] and _row_matches(actual, expected, tolerance)
            ),
            None,
        )
        if match_index is None:
            unmatched_actual.append(actual)
        else:
            used[match_index] = True
    unmatched_expected = [row for index, row in enumerate(expected_rows) if not used[index]]
    if unmatched_actual or unmatched_expected:
        problems.append(
            f"{len(unmatched_actual)} unmatched actual row(s), "
            f"{len(unmatched_expected)} unmatched expected row(s)"
        )
        for row in unmatched_actual[:3]:
            problems.append(f"actual row not in expected: {canonical_json(row)}")
        for row in unmatched_expected[:3]:
            problems.append(f"expected row not produced: {canonical_json(row)}")
    return (not problems), problems


def _run_assertion_sql(lake: Any, name: str, version: int, sql: str) -> dict[str, Any]:
    """Execute assertion SQL through the SAME read-only sandbox as query_dataset.

    ``DataLake.query`` IS the policy (allowed_paths pinned to the version's
    parquet, external access off, memory/thread/timeout caps, single-SELECT
    extraction, introspection blocked) — imported and called, never
    re-implemented here. One hardening wrapper: DuckDB raises its own
    exception type (not ValueError) for statements that fail to PARSE, and
    the fail-safe contract (malformed SQL -> unverifiable, never a crash)
    requires this module to surface every execution failure as ValueError.
    """
    try:
        return lake.query(name, sql, version=version, max_rows=ASSERTION_MAX_ROWS)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 — duckdb parse/connection errors escape as native types
        raise ValueError(f"query failed: {_first_line(exc)}") from None


def _first_line(exc: BaseException) -> str:
    return str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__


def evaluate_sql_claim(
    lake: Any, name: str, version: int, claim: dict[str, Any]
) -> dict[str, Any]:
    """Re-run one stored SQL assertion's ground truth against a stored version.

    Save-path semantics (the dbt-eval regression check): the assertion stays
    ``verified`` while its ground truth COMPUTES on the version — the truth
    legitimately tracks the data, so value movement is never a flip (grading
    recomputes the truth per version); the assertion flips to
    ``unverifiable`` only when the SQL no longer runs there (dropped column,
    schema change). A malformed/blocked SQL is a status, never a crash.
    """
    try:
        result = _run_assertion_sql(lake, name, version, str(claim.get("sql") or ""))
    except ValueError as exc:
        return {
            "claim_id": claim.get("claim_id"),
            "kind": SQL_CLAIM_KIND,
            "status": "unverifiable",
            "checked_version": version,
            "message": (
                f"sql assertion not computable on v{version}: {_first_line(exc)}"
            ),
        }
    if result.get("truncated"):
        return {
            "claim_id": claim.get("claim_id"),
            "kind": SQL_CLAIM_KIND,
            "status": "unverifiable",
            "checked_version": version,
            "message": (
                f"sql assertion not computable on v{version}: result exceeds the "
                f"comparison cap of {ASSERTION_MAX_ROWS} rows"
            ),
        }
    rows = result.get("rows") or []
    return {
        "claim_id": claim.get("claim_id"),
        "kind": SQL_CLAIM_KIND,
        "status": "verified",
        "checked_version": version,
        "truth_row_count": len(rows),
        "message": (
            f"sql assertion computable on v{version}: ground truth recomputed as "
            f"{len(rows)} row(s) (grading recomputes the truth per version)"
        ),
    }


def add_sql_claim(
    lake: Any,
    name: str,
    *,
    sql: str,
    expected: dict[str, Any] | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Vet and store ONE dbt-eval SQL assertion for a dataset's latest version.

    ``sql`` is the assertion's GROUND-TRUTH definition (single read-only
    SELECT over ``data``); ``expected`` is the vet-time snapshot of its
    result — ``{"row_count"?, "values"?, "tolerance"?}``, auto-captured from
    the ground truth's own result when omitted. The claim is vetted
    IMMEDIATELY: the ground truth must run on the latest version (a
    malformed assertion is REFUSED at add time — the same
    never-recomputable-claim rule as out-of-registry metrics) and a supplied
    ``expected`` must match the recomputed truth (a mismatch is stored as
    ``rejected`` so the vetter sees it at add time, mirroring ``add_claim``).
    Re-adding an identical assertion is idempotent. Returns the stored record.
    """
    spec = SqlClaimSpec(sql=sql, expected=expected, note=note)
    name = lake._validate_name(name)
    lake._require_dataset(name)
    version = lake.latest_version(name)
    try:
        result = _run_assertion_sql(lake, name, version, spec.sql)
    except ValueError as exc:
        raise ValueError(
            f"sql assertion refused at add time: it does not run on v{version} "
            f"({_first_line(exc)})"
        ) from None
    if result.get("truncated"):
        raise ValueError(
            f"sql assertion refused at add time: it returns more than "
            f"{ASSERTION_MAX_ROWS} rows on v{version}"
        )
    rows = [list(row) for row in result.get("rows") or []]
    normalized = _normalize_expected(spec.expected)
    if spec.expected is None:
        normalized = {
            "row_count": len(rows),
            "values": rows[:_CAPTURED_TABLE_CAP],
        }
        status: Literal["verified", "rejected", "unverifiable"] = "verified"
        message = (
            f"expected table captured from the assertion's own result on "
            f"v{version}: {len(rows)} row(s)"
        )
    else:
        if "values" in normalized:
            ok, problems = _compare_row_sets(
                rows, normalized["values"], normalized.get("tolerance")
            )
            scope = "row-set"
        else:
            ok = len(rows) == normalized["row_count"]
            problems = [] if ok else [f"row count: {len(rows)} vs {normalized['row_count']}"]
            scope = "row-count"
        status = "verified" if ok else "rejected"
        message = (
            f"sql assertion {'holds' if ok else 'invalidated'} on v{version}: the "
            f"ground truth's {scope} {'matches' if ok else 'does not match'} the "
            f"vetted expected snapshot"
            + (f" ({problems[0]})" if problems else "")
        )
    claim_id = _sql_claim_id(spec, normalized)
    record: dict[str, Any] = {
        "claim_id": claim_id,
        "kind": SQL_CLAIM_KIND,
        "sql": spec.sql,
        "expected": normalized,
        "note": spec.note,
        "vetted_on_version": version,
        "status": status,
        "last_checked_version": version,
    }
    claims = [claim for claim in list_claims(lake, name) if claim.get("claim_id") != claim_id]
    claims.append(record)
    _write_claims(lake, name, claims)
    return record


def grade_agent_sql(
    lake: Any,
    name: str,
    sql: str,
    claim_id: str,
    version: Any = None,
) -> dict[str, Any]:
    """Grade an agent's SQL against a stored assertion on a data version.

    The dbt-eval core (R4 #8): the assertion's ground-truth SQL and the
    agent's SQL are BOTH executed through the ``query_dataset`` sandbox on
    the SAME version (default: the latest — the HELD-OUT version once a new
    one lands, which is what defeats literal-paste gaming), and the agent's
    row-set is compared against the recomputed truth — order-insensitively,
    with float tolerance (``expected.tolerance`` when set, the verifier's
    ``_values_match`` doctrine otherwise). A claim carrying ``values`` grades
    the full row-set; a row_count-only claim grades counts. Malformed or
    blocked SQL on either side is ``unverifiable``, never a crash.
    """
    name = lake._validate_name(name)
    lake._require_dataset(name)
    claims = list_claims(lake, name)
    claim = next(
        (
            claim
            for claim in claims
            if claim.get("claim_id") == claim_id and claim.get("kind") == SQL_CLAIM_KIND
        ),
        None,
    )
    if claim is None:
        raise ValueError(
            f"dataset {name!r} has no stored sql assertion {claim_id!r}; add one "
            "with eval_sets.add_sql_claim"
        )
    version = lake.latest_version(name) if version is None else version
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"version must be an int or None, got {version!r}")
    if version < 1 or not lake._version_exists(name, version):
        raise ValueError(
            f"dataset {name!r} has no version {version} "
            f"(available: {lake._available_versions(name)})"
        )
    try:
        truth = _run_assertion_sql(lake, name, version, str(claim.get("sql") or ""))
        agent = _run_assertion_sql(lake, name, version, sql)
    except ValueError as exc:
        return {
            "claim_id": claim_id,
            "status": "unverifiable",
            "checked_version": version,
            "message": f"not computable on v{version}: {_first_line(exc)}",
            "evidence": {"claim_id": claim_id, "compared_on_version": version},
        }
    if truth.get("truncated") or agent.get("truncated"):
        return {
            "claim_id": claim_id,
            "status": "unverifiable",
            "checked_version": version,
            "message": (
                f"not computable on v{version}: a result exceeds the comparison "
                f"cap of {ASSERTION_MAX_ROWS} rows"
            ),
            "evidence": {"claim_id": claim_id, "compared_on_version": version},
        }
    expected = claim.get("expected") or {}
    tolerance = expected.get("tolerance")
    truth_rows = [list(row) for row in truth.get("rows") or []]
    agent_rows = [list(row) for row in agent.get("rows") or []]
    if "values" in expected:
        ok, problems = _compare_row_sets(agent_rows, truth_rows, tolerance)
        scope = "row-set"
    else:
        ok = len(agent_rows) == len(truth_rows)
        problems = (
            []
            if ok
            else [f"row count: agent {len(agent_rows)} vs truth {len(truth_rows)}"]
        )
        scope = "row-count"
    status: Literal["verified", "rejected", "unverifiable"] = "verified" if ok else "rejected"
    message = (
        f"agent SQL {'matches' if ok else 'does not match'} the stored assertion's "
        f"recomputed ground truth on v{version} ({scope} comparison"
        + (f", tolerance {tolerance}" if tolerance is not None else "")
        + ")"
    )
    return {
        "claim_id": claim_id,
        "status": status,
        "checked_version": version,
        "message": message,
        "evidence": {
            "claim_id": claim_id,
            "compared_on_version": version,
            "vetted_on_version": claim.get("vetted_on_version"),
            "scope": scope,
            "tolerance": tolerance,
            "agent_row_count": len(agent_rows),
            "truth_row_count": len(truth_rows),
            "problems": problems,
        },
    }


def reverify_saved_claims(lake: Any, name: str, version: int) -> dict[str, Any]:
    """Re-verify every stored claim of a dataset against one stored version.

    Called from the save path (``DataLake._store_version``) AFTER the harness
    runs: each claim is recomputed on the new version's rows; a status CHANGE
    (verified -> rejected, or -> unverifiable when the metric's column left
    the version) is a FLIP recorded with the distinct data-change messaging
    and carried on the save receipt. SQL assertions (Wave 2) re-run their
    ground truth instead: they stay verified while it computes and flip to
    unverifiable only when the SQL breaks on the new version (value movement
    is the assertion's job to track, never a fault). Flips persist into the
    claims file (status + last_checked_version) so the eval set tracks the
    data it describes. Deterministic: same stored state -> same results.

    KC12b second wall audit, disclosed: the NO-claims case (the common one)
    is FREE — this returns before a single row is read; with claims, each
    recompute streams the version (see ``evaluate_claim``) instead of
    materializing it.
    """
    claims = list_claims(lake, name)
    results: list[dict[str, Any]] = []
    flips: list[dict[str, Any]] = []
    if not claims:
        return {"checked": 0, "results": results, "flips": flips}
    updated: list[dict[str, Any]] = []
    for claim in claims:  # already sorted by claim_id
        if claim.get("kind") == SQL_CLAIM_KIND:
            result = evaluate_sql_claim(lake, name, version, claim)
        else:
            result = evaluate_claim(lake, name, version, claim)
        results.append(result)
        before = str(claim.get("status"))
        if result["status"] != before:
            flips.append(
                {
                    "claim_id": claim.get("claim_id"),
                    "metric": claim.get("metric"),
                    "from": before,
                    "to": result["status"],
                    "message": result["message"],
                }
            )
        record = dict(claim)
        record["status"] = result["status"]
        record["last_checked_version"] = version
        updated.append(record)
    _write_claims(lake, name, updated)
    return {"checked": len(results), "results": results, "flips": flips}
