"""studio/exporters.py — Round 7 interop exporters (agent: r7-exporters, P2.1).

Exports the compiled industry harness (gates + live gate results) to the two
open, file-based standards from lane 13 — no new gate DSL, no hosted vendor:

  * ODCS v3.x ``quality`` entries      (Bitol / Linux Foundation data contract)
  * OpenLineage ``dataQualityAssertions`` facet  (results, schema 1-1-0)

Both functions take an :class:`AgentHarnessPayload` (the exact object the
orchestrator compiles and the studio lake caches) and return plain dicts —
stdlib only, no pyyaml, no openlineage client, no network.

ODCS mapping (verified against the published v3.2.0 docs, 2026-11-27:
docs/data-quality.md, docs/schema.md, docs/fundamentals.md,
docs/custom-other-properties.md)
--------------------------------------------------------------------------------
One ``quality`` entry per gate (catalog gates ∪ orphan gate results). Each
entry lives under a schema element — dataset-wide gates attach to
``schema[0]`` (the object/table), column-scoped gates attach to the first
affected column property (all affected columns preserved in
``customProperties.affectedColumns``). There is NO root-level ``quality``:
ODCS issue #344 (closed 2026-11-13) confirms v3 has no contract-level quality
block, so a strict validator rejects it.

Entry shape per the published standard:

  * ``id``             = gate_id (stable, refactor-safe reference)
  * ``name``           = gate.name
  * ``description``    = gate.check_description (+ validation_logic prose when
                         the gate has no typed check — the fallback P2.2 form)
  * ``type``           = ``library`` ONLY when the check is one of the five
                         ODCS library metrics at its documented level
                         (``rowCount`` on an object; ``nullValues`` /
                         ``missingValues`` / ``invalidValues`` /
                         ``duplicateValues`` on a single property). Everything
                         else is ``custom`` — lane 13 F2: nobody has
                         standardised computed statistical gates.
  * ``metric``/``arguments`` = from the typed check (P2.2) or the seed below
  * operator           = THE ODCS OPERATOR IS THE KEY with the threshold as
                         its value (``mustBe: 0``, ``mustBeBetween: [0, 100]``)
                         — resolved ambiguity: the task brief sketched an
                         ``operator`` field, but the published standard
                         (definitions table, ``quality[].<operator>``) has no
                         such field, so the spec form wins.
  * ``unit``           = ``rows`` | ``percent`` when the metric honestly has
                         that unit; OMITTED for unitless metrics (ratios,
                         p-values, PSI) — the standard says "popular values
                         are rows or percent", it is not a closed enum, and a
                         wrong unit is worse than none.
  * ``dimension``      = one of accuracy/completeness/conformity/consistency/
                         coverage/timeliness/uniqueness. Seeded per gate where
                         known, keyword-heuristic otherwise, documented
                         default ``consistency`` for unclassified harness gates
                         (they overwhelmingly enforce that analyses stay
                         consistent with the data's structure).
  * ``severity``       = the harness vocabulary VERBATIM (``blocker`` /
                         ``warning`` / ``info``). Resolved ambiguity: ODCS
                         severity is free-form (lane 13 F1; the published
                         definitions table declares no enum), so instead of a
                         lossy ``blocker -> critical`` rename we keep our own
                         words and mirror them in
                         ``customProperties.harnessSeverity``.
  * ``engine`` + ``implementation`` (required for ``custom``) =
                         ``engine: agentml`` and a DQX-style parsed
                         mapping ``{gate_id, params, version}`` (the official
                         DQX example in the standard passes ``implementation``
                         as a mapping, not an opaque string).
  * ``customProperties`` = the standard's ARRAY-of-``{property, value}`` block
                         (NOT a free-form object — that is the published
                         custom-properties structure): ``remediation``,
                         ``harnessSeverity``, ``lastValidated``, ``owner``,
                         plus runtime evidence ``lastResult`` /
                         ``affectedColumns`` when a live result exists.

Statistical gates (PSI / WoE-IV / SRM / Benford / Fisher-DIR / ADF / HIPAA
screen — lane 13 F2) are always ``type: custom`` with the full
engine/implementation reference, AND when the whole check is a scalar
threshold the equivalent ``mustBe*`` operator form is ALSO emitted so generic
ODCS readers see the threshold without understanding our engine.

OpenLineage mapping (verified against the published facet JSON schema 1-1-0)
--------------------------------------------------------------------------------
One assertion per gate RESULT (some harnesses emit several results for one
gate_id). Published shape per assertion (required: ``assertion``, ``success``):

  * ``assertion``  = the test classification, e.g. ``row_count`` / ``not_null``
                     / ``unique`` / ``valid_values`` / ``custom`` — resolved
                     ambiguity: the task brief sketched ``assertionId``, but the
                     published facet has no such field; the gate identifier goes
                     in ``name`` (the facet's identifier field).
  * ``success``    = result.passed (independent of severity — the published
                     spec explicitly preserves ``success: false`` +
                     ``severity: warn``).
  * ``column``     = the single affected column when column-scoped; omitted for
                     table-level assertions (all columns preserved in
                     ``params.affectedColumns``).
  * ``severity``   = ``error`` (blocker) | ``warn`` (warning/info) — lane 13
                     F19: ``info`` has no OpenLineage counterpart, it maps to
                     ``warn`` and stays distinguishable via
                     ``params.harnessSeverity``.
  * ``expected`` / ``actual`` = typed threshold / observed evidence value,
                     both serialized as strings (spec requirement).
  * ``content`` + ``contentType: expression`` = the gate's validation_logic.
  * ``params``     = arbitrary key-value channel the facet sanctions:
                     ``failuresCount`` / ``successCount`` (assertion-level 0/1
                     counts for this run — the facet has no count fields at
                     the assertion level, so they live in ``params``),
                     ``affectedColumns``, ``harnessSeverity``, ``details``,
                     ``offenderCount`` and the typed ``check`` when present.

P2.2 typed checks (``QualityGate.check``)
--------------------------------------------------------------------------------
``export_odcs`` prefers ``gate.check`` (typed form
``{metric, arguments, operator, threshold, unit}``) when present and valid;
otherwise it falls back to the seed table below; otherwise the entry is
``custom`` with the prose in the description (nothing is parsed — the task
mandate: "falls back to parsing nothing").

The seed populates typed checks for the core + banking gate population (the
complete core/general set: 2 gates; the complete banking set: 7 gates) plus
the three statistical gates from other domains that exist as GATES today and
that the exporter must classify (ECM-GATE-03 SRM, HR-GATE-02 four-fifths
DIR/Fisher, hipaa_phi_unmasked_identifier Safe Harbor screen) — 12 entries in
all. PSI / WoE-IV / Benford / ADF are FINDINGS in this repo, not gates; when
they are promoted to gates their metrics are already recognised via
``_STATISTICAL_METRICS``. No domain file is edited: the seed lives here and is
applied at export time.
"""

from __future__ import annotations

import json
import re
from typing import Any

from libs.harness_core.models import (
    AgentHarnessPayload,
    GateCheckResult,
    QualityGate,
)

__all__ = [
    "ODCS_API_VERSION",
    "ODCS_DIMENSIONS",
    "ODCS_ENGINE",
    "ODCS_OPERATORS",
    "EXPORTER_VERSION",
    "dump_odcs_yaml",
    "export_odcs",
    "export_openlineage_assertions",
    "resolve_gate_check",
]

#: ODCS standard version this export targets (published default).
ODCS_API_VERSION = "v3.2.0"

#: Engine identifier for our custom checks (ODCS ``engine`` is free-form).
ODCS_ENGINE = "agentml"

#: Version carried in every custom ``implementation`` block.
EXPORTER_VERSION = "0.1.0"

#: The published ODCS comparison-operator whitelist (data-quality.md). The
#: operator is emitted as the ENTRY KEY with the threshold as its value.
ODCS_OPERATORS: tuple[str, ...] = (
    "mustBe",
    "mustNotBe",
    "mustBeGreaterThan",
    "mustBeGreaterOrEqualTo",
    "mustBeLessThan",
    "mustBeLessOrEqualTo",
    "mustBeBetween",
    "mustNotBeBetween",
)

#: Published ODCS data-quality dimensions (valid values, data-quality.md).
ODCS_DIMENSIONS: tuple[str, ...] = (
    "accuracy",
    "completeness",
    "conformity",
    "consistency",
    "coverage",
    "timeliness",
    "uniqueness",
)

#: The five ODCS library metrics (data-quality.md metrics table) — rowCount is
#: an OBJECT-level metric, the other four are PROPERTY-level.
ODCS_LIBRARY_METRICS: frozenset[str] = frozenset(
    {"nullValues", "missingValues", "invalidValues", "duplicateValues", "rowCount"}
)
_OBJECT_LIBRARY_METRICS: frozenset[str] = frozenset({"rowCount"})
_PROPERTY_LIBRARY_METRICS: frozenset[str] = ODCS_LIBRARY_METRICS - _OBJECT_LIBRARY_METRICS

#: Metrics of computed statistical gates with no standard ODCS representation
#: (lane 13 F2: PSI, WoE/IV, SRM, Benford, Fisher/DIR, ADF/KPSS, the HIPAA
#: Safe Harbor screen). A gate whose typed metric is in this set is exported
#: as ``type: custom`` with the engine/implementation reference — and also
#: carries the scalar ``mustBe*`` threshold when the whole check is one.
_STATISTICAL_METRICS: frozenset[str] = frozenset(
    {
        "psi",
        "population_stability_index",
        "woe_iv",
        "information_value",
        "srm_chi_square_p_value",
        "srm_p_value",
        "benford_mad",
        "benford_chi_square_p_value",
        "adverse_impact_ratio",
        "disparate_impact_ratio",
        "fisher_dir_p_value",
        "adf_t_statistic",
        "kpss_statistic",
        "unmasked_phi_identifier_count",
    }
)

#: Dimension heuristic for unseeded gates: first keyword hit (lowercased gate
#: id+name+description) wins. Documented default for no-hit: "consistency".
_DIMENSION_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("null", "completeness"),
    ("missing", "completeness"),
    ("completeness", "completeness"),
    ("thin-file", "completeness"),
    ("duplicate", "uniqueness"),
    ("unique", "uniqueness"),
    ("primary key", "uniqueness"),
    ("voucher_sequence", "uniqueness"),
    ("timestamp", "timeliness"),
    ("temporal", "timeliness"),
    ("backdated", "timeliness"),
    ("chronolog", "timeliness"),
    ("stale", "timeliness"),
    ("fresh", "timeliness"),
    ("posting_anomaly", "timeliness"),
    ("row count", "coverage"),
    ("row_count", "coverage"),
    ("sample ratio", "coverage"),
    ("coverage", "coverage"),
    ("class imbalance", "coverage"),
    ("balance", "consistency"),
    ("unbalanced", "consistency"),
    ("reconcil", "consistency"),
    ("tie-out", "consistency"),
    ("tie out", "consistency"),
    ("coherence", "consistency"),
    ("benford", "accuracy"),
    ("drift", "accuracy"),
    ("distribution", "accuracy"),
    ("stationar", "accuracy"),
    ("impossible", "conformity"),
    ("invalid", "conformity"),
    ("bounds", "conformity"),
    ("negative", "conformity"),
    ("sign_convention", "conformity"),
    ("currency", "conformity"),
    ("uom", "conformity"),
    ("pattern", "conformity"),
    ("leakage", "consistency"),
    ("split", "consistency"),
    ("group_kfold", "consistency"),
    ("groupkfold", "consistency"),
    ("entity", "consistency"),
    ("censor", "consistency"),
    ("calibration", "accuracy"),
    ("disparate_impact", "consistency"),
    ("adverse_impact", "consistency"),
    ("protected", "consistency"),
    ("fair", "consistency"),
    ("srm", "consistency"),
    ("phi", "conformity"),
    ("hipaa", "conformity"),
    ("identifier", "conformity"),
)

#: Profiler dtype -> ODCS logicalType (schema.md: string, date, timestamp,
#: time, number, integer, object, array, boolean, map, vector).
_LOGICAL_TYPE_MAP: dict[str, str] = {
    "numeric": "number",
    "categorical": "string",
    "boolean": "boolean",
    "datetime": "timestamp",
    "identifier": "string",
    "text": "string",
}

#: OpenLineage producer URI (no fabricated domain: a URN names the studio).
_OL_PRODUCER = "urn:agentml:studio:" + EXPORTER_VERSION
#: Published facet schema (1-1-0 adds the classification/content fields).
_OL_SCHEMA_URL = "https://openlineage.io/spec/facets/1-1-0/DataQualityAssertionsDatasetFacet.json"

#: Typed-check metric -> OpenLineage assertion classification (the facet's
#: ``assertion`` is a CLASSIFICATION, not an identifier: published examples
#: are 'not_null', 'unique', 'row_count', 'freshness', 'custom_sql').
_OL_ASSERTION_CLASS: dict[str, str] = {
    "rowCount": "row_count",
    "nullValues": "not_null",
    "missingValues": "not_null",
    "invalidValues": "valid_values",
    "duplicateValues": "unique",
}


# ---------------------------------------------------------------------------
# P2.2/P2.3/P2.4 seed — typed checks for the core + banking gate population
# (applied at export time; no domain-file edits). "statistical" gates carry
# their parameters for the ODCS implementation block.
# ---------------------------------------------------------------------------

_TYPED_CHECK_SEED: dict[str, dict[str, Any]] = {
    # ---- core / general fallback harness (complete set: 2 of 2) ----
    "gen_gate_empty_or_constant": {
        "check": {
            "metric": "rowCount",
            "arguments": {},
            "operator": "mustBeGreaterThan",
            "threshold": 0,
            "unit": "rows",
        },
        "dimension": "coverage",
        # The constant-column half of the gate has no honest scalar metric;
        # it stays prose (description) — the typed core is the row-count blocker.
        "note": "rowCount is the ODCS object-level library metric; the constant-column screen stays prose.",
        "params": {},
    },
    "gen_gate_high_missingness": {
        "check": {
            "metric": "nullValues",
            "arguments": {"maxNullRatio": 0.50},
            "operator": "mustBeLessThan",
            "threshold": 50.0,
            "unit": "percent",
        },
        "dimension": "completeness",
        # ODCS nullValues is a PROPERTY-level metric; this gate spans every
        # column, so it exports as custom (engine runs it), metric nullValues.
        "note": "dataset-wide missingness screen; percent unit so 0.50 ratio -> 50",
        "params": {"max_null_ratio": 0.50},
    },
    # ---- banking harness (complete set: 7 of 7) ----
    "BNK-GATE-01": {
        "check": {
            "metric": "postEventColumnCount",
            "arguments": {
                "columnPattern": "recover|collection|charge_off|write_off|"
                "foreclosure|settlement|next_payment|fraud_confirmed"
            },
            "operator": "mustBe",
            "threshold": 0,
            "unit": "",
        },
        "dimension": "consistency",
        "note": "counts offending COLUMNS, so no rows/percent unit is emitted",
        "params": {},
    },
    "BNK-GATE-02": {
        "check": {
            "metric": "negativePrincipalValueCount",
            "arguments": {
                "columnPattern": "principal|credit_limit|loan_amount|limit|ead|disbursed",
                "minimum": 0,
            },
            "operator": "mustBe",
            "threshold": 0,
            "unit": "rows",
        },
        "dimension": "conformity",
        "params": {"minimum": 0},
    },
    "BNK-GATE-03": {
        "check": {
            "metric": "outOfBoundsInterestRateValueCount",
            "arguments": {
                "columnPattern": "interest_rate|apr|coupon|rate",
                "minimum": 0,
                "maximum": 100,
            },
            "operator": "mustBe",
            "threshold": 0,
            "unit": "rows",
        },
        "dimension": "conformity",
        "params": {"minimum": 0, "maximum": 100},
    },
    "BNK-GATE-04": {
        "check": {
            "metric": "nullValues",
            "arguments": {
                "columnPattern": "dpd|utilization|balance|credit_score|bureau|amount",
                "maxNullRatio": 0.50,
            },
            "operator": "mustBeLessThan",
            "threshold": 50.0,
            "unit": "percent",
        },
        "dimension": "completeness",
        "params": {"max_null_ratio": 0.50},
    },
    "BNK-GATE-05": {
        "check": {
            "metric": "minorityClassEventRate",
            "arguments": {
                "targetColumnPattern": "default|fraud|target|delinq",
                "minEventRate": 0.05,
                "maxEventRate": 0.95,
            },
            "operator": "mustBeBetween",
            "threshold": [5.0, 95.0],
            "unit": "percent",
        },
        "dimension": "coverage",
        "params": {"min_event_rate": 0.05, "max_event_rate": 0.95},
    },
    "BNK-GATE-06": {
        # presence/methodology mandate: no honest scalar — stays prose-only
        "check": None,
        "dimension": "consistency",
        "note": "entity-key/temporal presence mandate; no scalar threshold exists",
        "params": {},
    },
    "BNK-GATE-07": {
        "check": {
            "metric": "adverseImpactRatio",
            "arguments": {
                "protectedClassPatterns": "race|sex|gender|marital|religion|national_origin",
                "fourFifthsThreshold": 0.80,
            },
            "operator": "mustBeGreaterOrEqualTo",
            "threshold": 0.80,
            "unit": "",
        },
        "dimension": "consistency",
        "statistical": True,  # Fisher/DIR family (four-fifths screen)
        "note": "AIR is a unitless ratio: no rows/percent unit is emitted",
        "params": {"four_fifths_threshold": 0.80},
    },
    # ---- statistical gates that exist as gates in other domains today ----
    "ECM-GATE-03": {
        "check": {
            "metric": "srm_chi_square_p_value",
            "arguments": {
                "armColumnPattern": "variant|treatment|ab_group",
                "srmPThreshold": 0.001,
            },
            "operator": "mustBeGreaterOrEqualTo",
            "threshold": 0.001,
            "unit": "",
        },
        "dimension": "consistency",
        "statistical": True,  # SRM chi-square (Kohavi/Statsig convention)
        "note": "p-value is unitless: no rows/percent unit is emitted",
        "params": {"srm_p_threshold": 0.001},
    },
    "HR-GATE-02": {
        "check": {
            "metric": "disparateImpactRatio",
            "arguments": {
                "protectedAttributes": [
                    "gender", "sex", "race", "ethnicity", "age", "disability", "veteran_status",
                ],
                "fourFifthsThreshold": 0.80,
            },
            "operator": "mustBeGreaterOrEqualTo",
            "threshold": 0.80,
            "unit": "",
        },
        "dimension": "consistency",
        "statistical": True,  # EEOC four-fifths DIR (Fisher's exact companion)
        "params": {"four_fifths_threshold": 0.80},
    },
    "hipaa_phi_unmasked_identifier": {
        "check": {
            "metric": "unmasked_phi_identifier_count",
            "arguments": {"safeHarborCategories": 18, "ageThreshold": 89},
            "operator": "mustBe",
            "threshold": 0,
            "unit": "",
        },
        "dimension": "conformity",
        "statistical": True,  # HIPAA Safe Harbor screen (45 CFR 164.514(b)(2))
        "note": "counts offending columns AND value-level pattern hits",
        "params": {"safe_harbor_categories": 18, "age_threshold": 89},
    },
}


# ---------------------------------------------------------------------------
# typed-check resolution (gate.check first, then the seed, then nothing)
# ---------------------------------------------------------------------------


def _valid_typed_check(check: Any) -> dict[str, Any] | None:
    """Return the typed check when it has the mandated P2.2 shape, else None.

    Shape: ``{metric: str, arguments: dict, operator: str, threshold: number |
    [number, number], unit: str}`` with ``operator`` from the published ODCS
    whitelist. Anything malformed is ignored (never guessed, never crashed on).
    """
    if not isinstance(check, dict):
        return None
    metric = check.get("metric")
    operator = check.get("operator")
    threshold = check.get("threshold")
    if not isinstance(metric, str) or not metric.strip():
        return None
    if operator not in ODCS_OPERATORS:
        return None
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, list)):
        return None
    if isinstance(threshold, list) and (
        len(threshold) != 2
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in threshold)
    ):
        return None
    arguments = check.get("arguments")
    if not isinstance(arguments, dict):
        arguments = {}
    unit = check.get("unit")
    if not isinstance(unit, str):
        unit = ""
    return {
        "metric": metric.strip(),
        "arguments": dict(arguments),
        "operator": operator,
        "threshold": threshold,
        "unit": unit,
    }


def _seed_check(gate_id: str) -> dict[str, Any] | None:
    """Typed check from the seed table (P2.2 fallback), else None."""
    seed = _TYPED_CHECK_SEED.get(gate_id)
    if seed is None:
        return None
    return _valid_typed_check(seed.get("check"))


def resolve_gate_check(gate: QualityGate) -> dict[str, Any] | None:
    """Resolve the typed check for a gate: ``gate.check`` first (P2.2), then
    the seed mapping in this module, else None (prose-only export)."""
    resolved = _valid_typed_check(getattr(gate, "check", None))
    if resolved is not None:
        return resolved
    return _seed_check(gate.gate_id)


def _gate_dimension(gate: QualityGate, check: dict[str, Any] | None) -> str:
    """ODCS dimension for a gate: seed > keyword heuristic > default."""
    seed = _TYPED_CHECK_SEED.get(gate.gate_id)
    if seed is not None and isinstance(seed.get("dimension"), str):
        return seed["dimension"]
    haystack = " ".join(
        [gate.gate_id, gate.name, gate.check_description, gate.validation_logic]
    ).lower()
    for keyword, dimension in _DIMENSION_KEYWORDS:
        if keyword in haystack:
            return dimension
    return "consistency"  # documented default for unclassified harness gates


def _gate_is_statistical(gate: QualityGate, check: dict[str, Any] | None) -> bool:
    """True when the gate computes one of the no-standard-representation
    statistical screens (lane 13 F2) — seeded flag or metric-name match."""
    seed = _TYPED_CHECK_SEED.get(gate.gate_id)
    if seed is not None and seed.get("statistical"):
        return True
    if check is None:
        return False
    metric = str(check.get("metric", ""))
    return metric.lower() in _STATISTICAL_METRICS


def _implementation_params(gate: QualityGate) -> dict[str, Any]:
    """Parameters for the ODCS custom ``implementation`` block (seeded)."""
    params = _TYPED_CHECK_SEED.get(gate.gate_id, {}).get("params")
    return dict(params) if isinstance(params, dict) else {}


# ---------------------------------------------------------------------------
# internal gate/result pairing
# ---------------------------------------------------------------------------


def _gate_pairs(payload: AgentHarnessPayload) -> list[tuple[QualityGate, GateCheckResult | None]]:
    """(gate, first matching result) per catalog gate, then orphan results."""
    results_by_gate: dict[str, GateCheckResult] = {}
    for result in payload.gate_results:
        results_by_gate.setdefault(result.gate_id, result)
    pairs: list[tuple[QualityGate, GateCheckResult | None]] = [
        (gate, results_by_gate.get(gate.gate_id)) for gate in payload.quality_gates
    ]
    known_ids = {gate.gate_id for gate in payload.quality_gates}
    orphans = [r for r in payload.gate_results if r.gate_id not in known_ids]
    if orphans:  # defensive: a result without a catalog entry still exports
        pairs.extend((QualityGate(
            gate_id=result.gate_id,
            name=result.gate_id,
            severity=result.severity,  # type: ignore[arg-type]
            check_description=result.details,
            validation_logic=result.details,
            remediation="",
        ), result) for result in orphans)
    return pairs


def _camel_to_snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


# ---------------------------------------------------------------------------
# ODCS export
# ---------------------------------------------------------------------------


def _odcs_custom_properties(
    gate: QualityGate, result: GateCheckResult | None
) -> list[dict[str, Any]]:
    """Published custom-properties block: array of ``{property, value}``."""
    props: list[dict[str, Any]] = [
        {"property": "remediation", "value": gate.remediation},
        {"property": "harnessSeverity", "value": gate.severity},
        {"property": "lastValidated", "value": gate.last_validated},
    ]
    owner = gate.owner
    if owner:
        props.append({"property": "owner", "value": owner})
    if result is not None:
        props.append({"property": "lastResult", "value": "passed" if result.passed else "failed"})
        if result.affected_columns:
            props.append(
                {"property": "affectedColumns", "value": list(result.affected_columns)}
            )
    return props


def _odcs_entry(
    gate: QualityGate, result: GateCheckResult | None, *, property_scoped: bool
) -> dict[str, Any]:
    """One ODCS quality entry for one gate (+ its live result, when present).

    ``property_scoped`` tells the entry which schema element it will hang off,
    which decides the library type: ODCS library metrics are level-bound
    (``rowCount`` is the object-level metric; ``nullValues`` & co. are
    property-level), so a multi-column gate exporting at the object can never
    be a single library ``nullValues`` entry — it stays custom.
    """
    check = resolve_gate_check(gate)
    statistical = _gate_is_statistical(gate, check)
    description = gate.check_description
    if check is None:
        # P2.2 fallback: no typed form -> prose in the description, type custom.
        description = f"{description} (harness validation logic: {gate.validation_logic})"
        entry_type = "custom"
    elif (
        check["metric"] in _OBJECT_LIBRARY_METRICS
        and not property_scoped
        and not statistical
    ):
        entry_type = "library"
    elif (
        check["metric"] in _PROPERTY_LIBRARY_METRICS
        and property_scoped
        and not statistical
    ):
        entry_type = "library"
    else:
        entry_type = "custom"

    entry: dict[str, Any] = {
        "id": gate.gate_id,
        "name": gate.name,
        "description": description,
    }
    if entry_type == "custom":
        entry["type"] = "custom"
        entry["engine"] = ODCS_ENGINE
        entry["implementation"] = {
            "gate_id": gate.gate_id,
            "params": _implementation_params(gate),
            "version": EXPORTER_VERSION,
        }
    else:
        entry["type"] = "library"
    if check is not None:
        entry["metric"] = check["metric"]
        if check["arguments"]:
            entry["arguments"] = check["arguments"]
        # Published ODCS form: the operator IS the key, the threshold its value.
        # Statistical gates keep it too, so generic readers see the threshold
        # even though only our engine can compute the metric (lane 13 F2).
        entry[check["operator"]] = check["threshold"]
        if check["unit"]:
            entry["unit"] = check["unit"]
    entry["dimension"] = _gate_dimension(gate, check)
    entry["severity"] = gate.severity
    entry["customProperties"] = _odcs_custom_properties(gate, result)
    return entry


def export_odcs(
    payload: AgentHarnessPayload, contract_name: str | None = None
) -> dict:
    """Export a compiled harness payload as an ODCS v3.x data contract dict.

    Dataset-wide gates attach at ``schema[0]`` (ODCS #344: no contract-level
    quality); column-scoped gates attach at the first affected column property.
    The contract carries the dataset's properties (name + logicalType) so the
    quality entries hang off real schema elements.
    """
    profile = payload.dataset_profile
    object_name = profile.dataset_name or "dataset"
    contract_name = contract_name or f"{object_name} data quality contract"

    column_names = {column.name for column in profile.columns}
    schema_quality: list[dict[str, Any]] = []
    property_quality: dict[str, list[dict[str, Any]]] = {}
    for gate, result in _gate_pairs(payload):
        affected = list(result.affected_columns) if result is not None else []
        # Column-scoped only when the affected column is a real property.
        target_column = next((c for c in affected if c in column_names), None)
        entry = _odcs_entry(gate, result, property_scoped=target_column is not None)
        if target_column is not None:
            property_quality.setdefault(target_column, []).append(entry)
        else:
            schema_quality.append(entry)

    properties: list[dict[str, Any]] = []
    for column in profile.columns:
        prop: dict[str, Any] = {
            "name": column.name,
            "logicalType": _LOGICAL_TYPE_MAP.get(column.dtype, "string"),
        }
        if column.name in property_quality:
            prop["quality"] = property_quality[column.name]
        properties.append(prop)

    schema_object: dict[str, Any] = {
        "name": object_name,
        "logicalType": "object",
        "physicalType": "table",
        "properties": properties,
    }
    if schema_quality:
        schema_object["quality"] = schema_quality

    slug = re.sub(r"[^a-z0-9]+", "-", contract_name.lower()).strip("-")
    return {
        "apiVersion": ODCS_API_VERSION,
        "kind": "DataContract",
        "id": slug or "agentml-contract",
        "name": contract_name,
        "version": EXPORTER_VERSION,
        "description": {
            "purpose": (
                "Data contract exported from the agentml industry harness: "
                f"industry={getattr(payload.industry, 'value', payload.industry)}, "
                f"sub_domain={payload.sub_domain}; quality entries mirror the "
                "harness quality gates (custom entries run on the agentml engine)."
            ),
        },
        "schema": [schema_object],
    }


# ---------------------------------------------------------------------------
# OpenLineage export
# ---------------------------------------------------------------------------


def _ol_severity(severity: str) -> str:
    """harness severity -> facet severity (blocker=error; warning/info=warn).

    Lane 13 F19: ``info`` has no OpenLineage counterpart — it maps to ``warn``
    and stays distinguishable via ``params.harnessSeverity``.
    """
    return "error" if str(severity).lower() == "blocker" else "warn"


def _ol_actual(check: dict[str, Any] | None, evidence: dict[str, Any] | None) -> str | None:
    """Observed value for ``actual``: the evidence entry matching the typed
    metric (exact, then snake_case), then generic evidence keys. Strings only
    (the facet serializes expected/actual as strings)."""
    if not isinstance(evidence, dict) or check is None:
        return None
    metric = str(check.get("metric", ""))
    candidates = [metric, _camel_to_snake(metric), "metric_value", "offender_count"]
    for key in candidates:
        value = evidence.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return json.dumps(value)
        if isinstance(value, str) and value:
            return json.dumps(value)
    return None


def _ol_assertion(gate: QualityGate | None, result: GateCheckResult) -> dict[str, Any]:
    """One published-shape assertion entry for one gate result."""
    check = resolve_gate_check(gate) if gate is not None else None
    assertion: dict[str, Any] = {
        # classification (published field); the gate identifier goes in `name`
        "assertion": (
            _OL_ASSERTION_CLASS.get(check["metric"], "custom")
            if check is not None
            else "custom"
        ),
        "success": bool(result.passed),
        "name": result.gate_id,
        "severity": _ol_severity(result.severity),
    }
    affected = list(result.affected_columns)
    if len(affected) == 1:
        assertion["column"] = affected[0]
    if gate is not None:
        assertion["description"] = gate.check_description
        assertion["content"] = gate.validation_logic
    else:
        assertion["description"] = result.details
        assertion["content"] = result.details
    assertion["contentType"] = "expression"
    if check is not None:
        assertion["expected"] = json.dumps(check["threshold"])
        actual = _ol_actual(check, result.evidence)
        if actual is not None:
            assertion["actual"] = actual
    params: dict[str, Any] = {
        # assertion-level counts for this run (the facet keeps counts here:
        # params is its sanctioned arbitrary key-value channel)
        "failuresCount": 0 if result.passed else 1,
        "successCount": 1 if result.passed else 0,
        "harnessSeverity": result.severity,
        "details": result.details,
    }
    if affected:
        params["affectedColumns"] = affected
    evidence = result.evidence if isinstance(result.evidence, dict) else {}
    if "offender_count" in evidence:
        params["offenderCount"] = evidence["offender_count"]
    if check is not None:
        params["check"] = check
    assertion["params"] = params
    return assertion


def export_openlineage_assertions(payload: AgentHarnessPayload) -> dict:
    """Export gate RESULTS as an OpenLineage ``dataQualityAssertions`` facet.

    One assertion per gate result (a harness may emit several results for one
    gate_id). Shape per the published facet schema 1-1-0: required
    ``assertion`` + ``success``; column-scoped results carry ``column``;
    severity maps blocker -> ``error``, warning/info -> ``warn``.
    """
    catalog = {gate.gate_id: gate for gate in payload.quality_gates}
    assertions = [
        _ol_assertion(catalog.get(result.gate_id), result)
        for result in payload.gate_results
    ]
    return {
        "_producer": _OL_PRODUCER,
        "_schemaURL": _OL_SCHEMA_URL,
        "assertions": assertions,
    }


# ---------------------------------------------------------------------------
# JSON-compatible YAML writer (stdlib only; no pyyaml)
# ---------------------------------------------------------------------------


def _yaml_scalar(value: Any) -> str:
    """Encode a leaf as a JSON-compatible YAML scalar (stdlib json does the
    string escaping — quotes, backslashes, unicode — which is the only risky
    part of hand-rolling a YAML emitter)."""
    return json.dumps(value, ensure_ascii=True, default=str)


def _render_yaml_lines(node: Any) -> list[str]:
    """Render ``node`` as indented JSON-flow lines (JSON is a YAML 1.2 subset).

    ``lines[0]`` always carries the node's opening brace/bracket (or the bare
    scalar) so the caller can prefix a mapping key onto it; sibling entries
    are comma-separated — mandatory in both JSON and YAML flow style.
    """
    if isinstance(node, dict):
        if not node:
            return ["{}"]
        lines = ["{"]
        entries = list(node.items())
        for index, (key, value) in enumerate(entries):
            child = _render_yaml_lines(value)
            child[0] = f"{_yaml_scalar(key)}: {child[0]}"
            if index < len(entries) - 1:
                child[-1] += ","
            lines.extend("  " + line for line in child)
        lines.append("}")
        return lines
    if isinstance(node, list):
        if not node:
            return ["[]"]
        lines = ["["]
        for index, item in enumerate(node):
            child = _render_yaml_lines(item)
            if index < len(node) - 1:
                child[-1] += ","
            lines.extend("  " + line for line in child)
        lines.append("]")
        return lines
    return [_yaml_scalar(node)]


def dump_odcs_yaml(contract: dict[str, Any]) -> str:
    """Serialize the ODCS contract dict to JSON-compatible YAML.

    JSON is a proper subset of YAML 1.2 (the ODCS tooling chain — e.g.
    datacontract-cli — loads it with any standard YAML parser), and staying
    JSON-exact keeps the artifact machine-parseable with stdlib ``json``.
    Hand-rolled indent writer: mappings/sequences nest with two-space indents,
    every leaf (keys included) JSON-quoted, siblings comma-separated.
    """
    return "\n".join(_render_yaml_lines(contract)) + "\n"
