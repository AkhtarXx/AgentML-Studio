"""studio/eval_sets.py — persistent eval sets: vetted claims re-verified on every save.

The dbt-eval pattern (expert panel consensus item #5): ``/verify`` is one-shot
per request — a claim is checked when the agent reports and never again. The
motivating failure mode is the silent regression nobody re-checked: "a change
made the agent start answering 4. Nobody noticed until finance did." Stored
claims close that gap: a HUMAN-VETTED claim about a dataset (``{"metric":
"mean:x", "expected_value": 4}``) is persisted per dataset and RE-VERIFIED on
every ``save_version`` — a data change that invalidates a once-true claim is
flagged in the save receipt the moment the new version lands, not months later.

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
frame the flip as an agent fault.

Honest scope, documented per field:

* Metrics are restricted to the deterministic verification registry
  (``services/orchestrator_service/verification.py`` — ``row_count``,
  ``column_count``, ``mean:``/``null_ratio:``/``positive_class_count:``/
  ``class_distribution:<column>``): recomputed on the FULL stored snapshot
  rows of the version under check, with ``_values_match`` tolerance for
  floats. A metric outside the registry is REFUSED at add time (a claim that
  can never be recomputed must not be stored) and reported unverifiable if
  its column vanishes from a later version.
* Claims are added ONLY through ``add_claim`` (an API for the human vetter);
  nothing in the platform auto-generates them.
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
    "ClaimSpec",
    "add_claim",
    "claims_path",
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


class ClaimSpec(BaseModel):
    """One human-vetted claim as submitted to ``add_claim`` (strict shape)."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    expected_value: Any = None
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
    """Profile the full snapshot rows a claim is recomputed on (the claim basis)."""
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
    """
    metric = str(claim.get("metric") or "")
    expected = claim.get("expected_value")
    rows = lake.get_snapshot_rows(name, version)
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
    profile = _vetted_metric_profile(name, rows)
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


def reverify_saved_claims(lake: Any, name: str, version: int) -> dict[str, Any]:
    """Re-verify every stored claim of a dataset against one stored version.

    Called from the save path (``DataLake._store_version``) AFTER the harness
    runs: each claim is recomputed on the new version's rows; a status CHANGE
    (verified -> rejected, or -> unverifiable when the metric's column left
    the version) is a FLIP recorded with the distinct data-change messaging
    and carried on the save receipt. Flips persist into the claims file
    (status + last_checked_version) so the eval set tracks the data it
    describes. Deterministic: same stored state -> same results.
    """
    claims = list_claims(lake, name)
    results: list[dict[str, Any]] = []
    flips: list[dict[str, Any]] = []
    if not claims:
        return {"checked": 0, "results": results, "flips": flips}
    updated: list[dict[str, Any]] = []
    for claim in claims:  # already sorted by claim_id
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
