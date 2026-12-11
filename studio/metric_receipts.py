"""studio/metric_receipts.py — run-pinned metric receipts: the zero-registry metric pin.

R5 #2 (the "net sales ×6" case): "net sales defined six different ways"
(Report 03 F1), three meetings to agree one revenue number, YoY comparisons
silently mixing definition eras (Report 03 F3). The declarative fix — a
YAML/SQL metric registry with owners — is the documented failure mode:
"defining metrics in SQL and YAML… is not a scalable approach" (03 F1),
config burden is what killed GE adoption (07 F17/F16), and the registry
nobody populates is the catalog graveyard ("In all cases, it got zero
usage"; Collibra "a complete failure", 03 F25). So there is NO registry
file: every certified answer PINS what it actually computed —
``{metric_id, definition_hash, as_of (the data version — NOT a wall-clock),
data_hash}`` — and the pin is a BYPRODUCT of certifying (R5 #2's zero-config
version), never upfront config.

The era-mixing detector (the YoY case): when the metric receipts of one
answer window — a certificate spanning versions, or a re-run against a
stored certificate — carry DIFFERENT definition hashes for the same
``metric_id``, a deterministic flag "two definition eras in one window"
names both hashes and both versions. The same definition across versions:
silent.

R5 #11 / R2 #13 (explained metric movement, the ad-hoc-request killer):
``answer_delta`` re-runs a certified answer on a new as-of and composes
(a) the new receipts, (b) the per-metric value delta vs the old receipts,
(c) the deterministic data-version diff via Wave 1's ``explain()``
composition. Every sentence traces to a stored artifact — never LLM, never
causal language (explain.py's contract: the report states WHAT changed).

Determinism contract (the run-card/receipt rule, locked by tests)
------------------------------------------------------------------
Certificates are stored timestamp-free with sorted keys; every receipt
field is a pure function of stored state (the definition text, the stored
version, the stored content hash). Replaying the same certify sequence in
a fresh lake reproduces byte-identical ``answer_certificates.json`` files;
repeated ``answer_delta`` calls on unchanged state emit byte-identical
reports.

Honest scope, documented per piece:

* A certified metric's definition is a single read-only SELECT over table
  ``data`` (the ``query_dataset`` grammar): the certified VALUE is
  recomputed through the SAME lake sandbox (``DataLake.query`` — the
  pinned-path, memory/thread/timeout-capped, single-SELECT DuckDB policy),
  so a certificate replays deterministically and a declared number that
  does not reproduce is REFUSED at certify time (fail fast, the /verify
  doctrine). A prose definition cannot be re-run and therefore cannot be
  certified with a value; ``pin_metric`` still hashes any definition text
  for callers building their own pins.
* ``as_of`` is the DATA VERSION the metric was computed on — never a
  wall-clock. Version identity, not time, is the only comparison axis the
  lake can verify.
* The era check groups receipts by ``metric_id`` — the business concept
  ("net sales"). A concept whose metric_id itself is renamed severs the
  era link: the pin records what was computed, it cannot guess identity
  (that guessing is exactly the registry-nobody-uses failure mode above).
* ``certify_answer`` REPLACES the stored certificate of the same
  ``answer_id`` (the certificate of record moves to the new as-of). The
  era check spans the new receipts and the immediately-previous
  certificate's receipts — the re-run window — not the full history.
* ``answer_delta`` is a pure read: historical legs pinned to versions
  BELOW the certificate's as-of (YoY prior-year legs) stay on their
  pinned versions; only the certificate's own as-of moves to the new
  version. A definition that no longer runs on the new version (the
  column-rename case) pins its receipt with a not-runnable note instead
  of failing — the un-runnable definition IS movement evidence.
* Re-ingest (``register_rows(replace=True)``) drops the dataset
  directory — certificates die with the dataset identity they described
  (the documented eval-claims behavior).

stdlib + existing platform deps only; no new dependencies.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from services.orchestrator_service.verification import _values_match
from studio.explain import explain
from studio.lineage import canonical_json
from studio.receipts import _resolve_version, full_content_hash

__all__ = [
    "answer_delta",
    "certificates_path",
    "certify_answer",
    "definition_hash",
    "detect_era_mixes",
    "get_certificate",
    "list_certificates",
    "pin_metric",
]

#: The era-mix flag phrase (R5 #2's acceptance wording, verbatim).
ERA_MIX_PHRASE = "definition eras in one window"

#: Maximum rows taken from a metric definition query (a metric is a scalar:
#: the first row's first cell; the cap only bounds pathological queries).
_METRIC_QUERY_MAX_ROWS = 1000


# ---------------------------------------------------------------------------
# the four-field pin (pure functions — no lake access)
# ---------------------------------------------------------------------------


def definition_hash(definition_text: str) -> str:
    """sha256 of the definition/query text — the era identity of a metric.

    The text is hashed EXACTLY as given (no whitespace normalization): a
    definition whose text changed is a different definition era, and even a
    reformat is honestly a new hash rather than a silent alias.
    """
    return hashlib.sha256(definition_text.encode("utf-8")).hexdigest()


def pin_metric(metric_id: str, definition_text: str, version: int, data_hash: str) -> dict[str, Any]:
    """The run-pinned metric receipt: what was actually computed, where.

    ``{metric_id, definition_hash, as_of = version (the data version, NOT a
    wall-clock), data_hash}`` — R5 #2's zero-config registry row. Pure
    function of its arguments; no timestamps, no lake access, so callers can
    pin any definition text (the certify path below additionally requires a
    runnable definition so the certified value replays).
    """
    if not isinstance(metric_id, str) or not metric_id.strip():
        raise ValueError(f"metric_id must be a non-empty string, got {metric_id!r}")
    if not isinstance(definition_text, str) or not definition_text.strip():
        raise ValueError(f"definition_text must be a non-empty string, got {definition_text!r}")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"version must be an int, got {version!r}")
    return {
        "metric_id": metric_id,
        "definition_hash": definition_hash(definition_text),
        "as_of": version,
        "data_hash": str(data_hash),
    }


#: How era counts are named in the flag message (the spec phrase is "two");
#: larger windows stay numeric.
_ERA_COUNT_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


def detect_era_mixes(receipts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag metrics whose receipts in one window span definition eras.

    Groups receipts by ``metric_id``; more than one distinct
    ``definition_hash`` for the same metric in one window is a deterministic
    era-mix flag naming every hash and the versions it was pinned at — the
    YoY answer that silently compared two definition eras (Report 03 F3).
    The same definition across versions stays silent. Pure function; sorted
    output (metric_id, then definition_hash).
    """
    eras: dict[str, dict[str, list[int]]] = {}
    for receipt in receipts:
        metric_id = str(receipt.get("metric_id") or "")
        digest = str(receipt.get("definition_hash") or "")
        as_of = receipt.get("as_of")
        versions = eras.setdefault(metric_id, {}).setdefault(digest, [])
        if isinstance(as_of, int) and as_of not in versions:
            versions.append(as_of)
    flags: list[dict[str, Any]] = []
    for metric_id in sorted(eras):
        hashes = eras[metric_id]
        if len(hashes) < 2:
            continue
        era_records = [
            {"definition_hash": digest, "versions": sorted(versions)}
            for digest, versions in sorted(hashes.items())
        ]
        count = len(era_records)
        word = _ERA_COUNT_WORDS.get(count, str(count))
        spans = " vs ".join(
            "v" + ", v".join(str(version) for version in era["versions"])
            + " definition " + era["definition_hash"][:12]
            for era in era_records
        )
        flags.append(
            {
                "metric_id": metric_id,
                "message": f"{metric_id}: {word} {ERA_MIX_PHRASE} — {spans}",
                "eras": era_records,
            }
        )
    return flags


# ---------------------------------------------------------------------------
# certificate storage (the per-dataset answer_certificates.json sidecar)
# ---------------------------------------------------------------------------


def certificates_path(lake: Any, dataset: str) -> Path:
    """The per-dataset certificate sidecar path (``answer_certificates.json``)."""
    return Path(lake._dataset_dir(dataset)) / "answer_certificates.json"


def list_certificates(lake: Any, dataset: str) -> list[dict[str, Any]]:
    """Stored certificates of a dataset, sorted by answer_id ([] when none yet)."""
    path = certificates_path(lake, dataset)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []  # an unreadable file is reported as no certificates, never fatal
    certificates = data.get("certificates") if isinstance(data, dict) else None
    if not isinstance(certificates, list):
        return []
    return sorted(
        (certificate for certificate in certificates if isinstance(certificate, dict)),
        key=lambda certificate: str(certificate.get("answer_id")),
    )


def get_certificate(lake: Any, dataset: str, answer_id: str) -> dict[str, Any] | None:
    """The stored certificate of one answer (None when the answer was never certified)."""
    for certificate in list_certificates(lake, dataset):
        if certificate.get("answer_id") == answer_id:
            return certificate
    return None


def _write_certificates(lake: Any, dataset: str, certificates: list[dict[str, Any]]) -> None:
    """Persist the certificates file: sorted by answer_id, sorted keys, no timestamps."""
    path = certificates_path(lake, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(certificates, key=lambda certificate: str(certificate.get("answer_id")))
    path.write_text(
        json.dumps(
            {"dataset": dataset, "certificates": ordered},
            indent=2, sort_keys=True, ensure_ascii=False, default=str,
        )
        + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# certify: pin every metric an answer used (the pin as a byproduct)
# ---------------------------------------------------------------------------


def _execute_metric(lake: Any, dataset: str, definition: str, version: int) -> Any:
    """Recompute one metric through the SAME read-only sandbox as query_dataset.

    A metric definition is a single SELECT over ``data``; its value is the
    first row's first cell (None when the query returns no rows). The
    ``DataLake.query`` policy — pinned parquet path, external access off,
    memory/thread/timeout caps, single-SELECT-only — is reused verbatim by
    import; this module re-implements none of it. One hardening wrapper:
    DuckDB raises its own exception type (not ValueError) for statements
    that fail to PARSE, and this module surfaces every execution failure as
    ValueError (certify fails fast with a clean message; the re-run path
    converts it to a not-runnable note).
    """
    try:
        result = lake.query(
            dataset, definition, version=version, max_rows=_METRIC_QUERY_MAX_ROWS
        )
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 — duckdb parse errors escape as native types
        raise ValueError(
            f"query failed: {str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__}"
        ) from None
    rows = result.get("rows") or []
    if not rows or not rows[0]:
        return None
    return rows[0][0]


def _metric_entry(
    lake: Any,
    dataset: str,
    metric: dict[str, Any],
    default_version: int,
) -> dict[str, Any]:
    """Validate one metric spec, recompute its value, build its pinned receipt."""
    metric_id = metric.get("metric_id")
    definition = metric.get("definition")
    if not isinstance(metric_id, str) or not metric_id.strip():
        raise ValueError(f"metric_id must be a non-empty string, got {metric_id!r}")
    if not isinstance(definition, str) or not definition.strip():
        raise ValueError(f"metric {metric_id!r}: definition must be a non-empty string")
    version = metric.get("version")
    if version is None:
        version = default_version
    elif isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"metric {metric_id!r}: version must be an int or null, got {version!r}")
    if version > default_version:
        raise ValueError(
            f"metric {metric_id!r}: pinned version {version} is later than the "
            f"certified version {default_version}"
        )
    version = _resolve_version(lake, dataset, version)
    declared = metric.get("value")
    try:
        value = _execute_metric(lake, dataset, definition, version)
    except ValueError as exc:
        raise ValueError(
            f"metric {metric_id!r}: definition is not runnable on v{version}: "
            f"{str(exc).splitlines()[0][:200]}"
        ) from None
    if declared is not None and not _values_match(declared, value):
        raise ValueError(
            f"metric {metric_id!r}: declared value {declared!r} does not match the "
            f"recomputed value {value!r} on v{version} — an answer whose number does "
            "not reproduce cannot be certified"
        )
    entry: dict[str, Any] = {
        "metric_id": metric_id,
        "definition": definition,
        "value": value,
        "receipt": pin_metric(metric_id, definition, version, full_content_hash(lake, dataset, version)),
    }
    if declared is not None:
        entry["declared_value"] = declared
    return entry


def certify_answer(
    lake: Any,
    dataset: str,
    answer_id: str,
    metrics: list[dict[str, Any]],
    version: Any = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Certify an answer: pin every metric it used as a byproduct (no registry).

    ``metrics`` is a list of ``{metric_id, definition (single read-only
    SELECT over ``data``), version? (pin one leg to another stored version —
    a YoY prior-year leg), value? (the answer's declared number, re-checked
    against the sandbox recomputation — a mismatch refuses the
    certification)}``. The certificate is stored in the dataset's
    ``answer_certificates.json`` (timestamp-free, sorted keys), REPLACING
    any previous certificate of the same answer_id; the era check spans the
    new receipts and the previous certificate's receipts — the re-run
    window. Returns the stored certificate.
    """
    dataset = lake._validate_name(dataset)
    lake._require_dataset(dataset)
    if not isinstance(answer_id, str) or not answer_id.strip():
        raise ValueError(f"answer_id must be a non-empty string, got {answer_id!r}")
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("metrics must be a non-empty list of {metric_id, definition} objects")
    version = _resolve_version(lake, dataset, version)

    pinned: dict[tuple[str, int], str] = {}
    entries: list[dict[str, Any]] = []
    for metric in metrics:
        if not isinstance(metric, dict):
            raise ValueError(f"each metric must be an object, got {metric!r}")
        entry = _metric_entry(lake, dataset, metric, version)
        key = (entry["metric_id"], entry["receipt"]["as_of"])
        if key in pinned:
            raise ValueError(
                f"metric {entry['metric_id']!r} is pinned twice at v{key[1]}; "
                "a metric may appear once per version in one answer"
            )
        pinned[key] = entry["receipt"]["definition_hash"]
        entries.append(entry)
    entries.sort(key=lambda entry: (entry["metric_id"], entry["receipt"]["as_of"]))

    previous = get_certificate(lake, dataset, answer_id)
    window = [entry["receipt"] for entry in entries]
    if previous is not None:
        window = window + [
            metric["receipt"] for metric in previous.get("metrics") or []
            if isinstance(metric, dict) and isinstance(metric.get("receipt"), dict)
        ]
    certificate: dict[str, Any] = {
        "answer_id": answer_id,
        "dataset": dataset,
        "version": version,
        "note": note,
        "metrics": entries,
        "era_mixes": detect_era_mixes(window),
    }
    certificates = [
        stored for stored in list_certificates(lake, dataset)
        if stored.get("answer_id") != answer_id
    ]
    certificates.append(certificate)
    _write_certificates(lake, dataset, certificates)
    return certificate


# ---------------------------------------------------------------------------
# answer_delta: replay a certified answer on a new as-of (explained movement)
# ---------------------------------------------------------------------------


def answer_delta(
    lake: Any,
    dataset: str,
    answer_id: str,
    to_version: Any = None,
    metric_definitions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Re-run a certified answer on a new as-of; emit the receipt delta + explain diff.

    Composes (R5 #11 / R2 #13, both acceptances):

    * per metric — the NEW receipt (recomputed through the same sandbox on
      ``to_version``), the value delta vs the old receipt, and the
      data-version movement (``as_of``/``data_hash`` from -> to). Legs
      pinned to versions below the certificate's as-of (YoY prior-year
      legs) stay pinned; the certificate's own as-of moves. A definition
      that no longer runs on the new version pins its receipt with a
      not-runnable note — the un-runnable definition is the movement
      evidence, never a failure;
    * ``era_mixes`` — the item-1 detector over the old + new receipts
      (definition overrides may be passed via ``metric_definitions`` as
      ``[{metric_id, definition}]`` — the renamed-definition re-run);
    * ``explain`` — Wave 1's deterministic cross-version composition
      (rows/columns deltas, schema deltas, per-column drift, flipped gates,
      added/removed findings) for the certified -> new version pair.

    Pure read: nothing is stored; repeated calls on unchanged state are
    byte-identical. Raises ValueError for unknown datasets/answers or a
    ``to_version`` earlier than the certified version.
    """
    dataset = lake._validate_name(dataset)
    lake._require_dataset(dataset)
    certificate = get_certificate(lake, dataset, answer_id)
    if certificate is None:
        raise ValueError(
            f"dataset {dataset!r} has no certified answer {answer_id!r}; "
            "certify_answer must run first"
        )
    from_version = int(certificate["version"])
    to_version = _resolve_version(lake, dataset, to_version)
    if to_version < from_version:
        raise ValueError(
            f"to_version {to_version} must not be earlier than the certified "
            f"version {from_version}"
        )
    overrides: dict[str, str] = {}
    for override in metric_definitions or []:
        if not isinstance(override, dict):
            raise ValueError(f"each metric override must be an object, got {override!r}")
        metric_id = override.get("metric_id")
        definition = override.get("definition")
        if not isinstance(metric_id, str) or not metric_id.strip():
            raise ValueError(f"override metric_id must be a non-empty string, got {metric_id!r}")
        if not isinstance(definition, str) or not definition.strip():
            raise ValueError(f"override for {metric_id!r}: definition must be a non-empty string")
        overrides[metric_id] = definition
    known_ids = {entry["metric_id"] for entry in certificate["metrics"]}
    unknown = sorted(set(overrides) - known_ids)
    if unknown:
        raise ValueError(
            f"metric override {unknown[0]!r} is not part of certified answer "
            f"{answer_id!r} (certified metrics: {sorted(known_ids)})"
        )

    entries: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    for entry in certificate["metrics"]:
        old_receipt = entry["receipt"]
        old_value = entry.get("value")
        if int(old_receipt["as_of"]) < from_version:
            # a pinned historical leg (YoY prior year): stays on its version
            new_receipt, new_value, note = dict(old_receipt), old_value, None
        else:
            definition = overrides.get(entry["metric_id"], entry["definition"])
            new_receipt = pin_metric(
                entry["metric_id"], definition, to_version,
                full_content_hash(lake, dataset, to_version),
            )
            try:
                new_value = _execute_metric(lake, dataset, definition, to_version)
                note = None
            except ValueError as exc:
                new_value = None
                note = (
                    f"definition not runnable on v{to_version}: "
                    f"{str(exc).splitlines()[0][:200]}"
                )
        both_numeric = isinstance(old_value, (int, float)) and isinstance(new_value, (int, float))
        delta_entry: dict[str, Any] = {
            "metric_id": entry["metric_id"],
            "from": {
                "as_of": old_receipt["as_of"],
                "value": old_value,
                "definition_hash": old_receipt["definition_hash"],
                "data_hash": old_receipt["data_hash"],
            },
            "to": {
                "as_of": new_receipt["as_of"],
                "value": new_value,
                "definition_hash": new_receipt["definition_hash"],
                "data_hash": new_receipt["data_hash"],
            },
            "value_delta": (new_value - old_value) if both_numeric else None,
            "value_changed": not _values_match(old_value, new_value),
        }
        if note is not None:
            delta_entry["note"] = note
        entries.append(delta_entry)
        receipts.extend([old_receipt, new_receipt])
    entries.sort(key=lambda entry: entry["metric_id"])

    return {
        "dataset": dataset,
        "answer_id": answer_id,
        "version": to_version,
        "from_version": from_version,
        "to_version": to_version,
        "metrics": entries,
        "era_mixes": detect_era_mixes(receipts),
        "explain": explain(lake, dataset, from_version, to_version),
    }
