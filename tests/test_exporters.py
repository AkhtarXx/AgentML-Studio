"""Round 7 exporters (agent: r7-exporters) — P2.1 ODCS + OpenLineage.

Pins the interop exporters in ``studio/exporters.py`` against the published
standards' rules (lane 13 F1-F3, F19-F20), using REAL harness payloads:

  * a 42-row flawed BANKING dataset (same fixture as
    tests/test_studio_mcp_cli.py: group key + '?' sentinels + a
    perfect-predictor leakage column + binary target + 2 exact duplicates)
    routed through the full orchestrator — 7 quality gates, 7 gate results;
  * the Round 5 anonymous fixture (GENERAL routing at < 0.20 affinity) for
    the ODCS ``library`` path (``rowCount`` is the object-level library
    metric — the one place our gates export as ``type: library``).

Covered:
  * ``export_odcs`` — entry count == gate count, dataset-wide gates at
    ``schema[0]`` (ODCS #344: NO root-level quality), column-scoped gates at
    the affected column property, operators from the published whitelist,
    statistical gates as ``type: custom`` + ``engine: agentml`` +
    ``implementation {gate_id, params, version}`` AND the equivalent
    ``mustBe*`` threshold form, harness-severity vocabulary preserved;
  * a HAND-CODED validator of the published ODCS JSON-schema rules (required
    keys per type, operator whitelist, library-metric vocabulary, dimension
    enum, customProperties as the array-of-{property, value} block, no
    root-level quality) — applied to both real exports plus planted
    violations (a validator that cannot fail proves nothing);
  * ``export_openlineage_assertions`` — published facet shape 1-1-0: one
    assertion per gate RESULT, required ``assertion``/``success``,
    blocker->``error`` / warning+info->``warn`` (an info-severity FAILED gate
    keeps ``success: false`` + ``severity: warn`` — the spec's documented
    independence), affected-column evidence, counts in ``params``;
  * P2.2/P2.3/P2.4 typed-field round-trips (``check`` / ``last_validated`` /
    ``owner``) and the exporter's precedence (gate.check > seed > prose);
  * the JSON-compatible YAML writer (stdlib only — ``json.loads`` parses the
    ``.yaml`` output);
  * the CLI ``export`` subcommand end to end (both files written, exit 0).

All offline (tmp_path lakes), no network, no pyyaml.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from libs.harness_core.models import (
    AgentHarnessPayload,
    ColumnSchema,
    DatasetProfile,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from studio import cli
from studio.datalake import DataLake
from studio.exporters import (
    ODCS_DIMENSIONS,
    ODCS_OPERATORS,
    dump_odcs_yaml,
    export_odcs,
    export_openlineage_assertions,
)


# ---------------------------------------------------------------------------
# fixtures (flawed banking rows mirror tests/test_studio_mcp_cli.py)
# ---------------------------------------------------------------------------


def _flawed_rows() -> list[dict]:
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
    rows.append(dict(rows[2]))  # exact duplicate rows -> duplicate-row finding
    rows.append(dict(rows[3]))
    return rows


def _anonymous_rows() -> list[dict]:
    """Anonymous schema -> GENERAL routing at < 0.20 affinity (Round 5 fixture)."""
    return [{"col_1": i, "col_2": i * 2.0, "col_3": f"cat{i % 4}"} for i in range(10)]


def _real_payload(tmp_path: Path, name: str, rows: list[dict]) -> AgentHarnessPayload:
    """Register rows in a tmp lake, run the FULL orchestrator, rebuild the payload."""
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows(name, rows)
    result = lake.run_harness(name)
    return AgentHarnessPayload.model_validate(result["primary_harness"])


@pytest.fixture()
def banking_payload(tmp_path: Path) -> AgentHarnessPayload:
    return _real_payload(tmp_path, "flawed_loans", _flawed_rows())


@pytest.fixture()
def general_payload(tmp_path: Path) -> AgentHarnessPayload:
    return _real_payload(tmp_path, "anonymous", _anonymous_rows())


def _entries(contract: dict) -> list[dict]:
    """All ODCS quality entries (schema object level + property level)."""
    schema_obj = contract["schema"][0]
    entries = list(schema_obj.get("quality") or [])
    for prop in schema_obj.get("properties") or []:
        entries.extend(prop.get("quality") or [])
    return entries


# ---------------------------------------------------------------------------
# hand-coded ODCS JSON-schema rule validator (lane 13 F1/F3 — no downloads)
# ---------------------------------------------------------------------------

_ODCS_LIBRARY_METRICS = {
    "nullValues",
    "missingValues",
    "invalidValues",
    "duplicateValues",
    "rowCount",
}
_ODCS_TYPES = {"library", "text", "sql", "custom"}
_ENTRY_REQUIRED_KEYS = ("id", "name", "description", "type", "dimension", "severity", "customProperties")


def _validate_odcs_entry(entry: dict, where: str) -> list[str]:
    errors: list[str] = []
    where = f"{where}!{entry.get('id')}"

    for key in _ENTRY_REQUIRED_KEYS:
        if key not in entry:
            errors.append(f"{where}: missing required key {key!r}")

    entry_type = entry.get("type")
    if entry_type not in _ODCS_TYPES:
        errors.append(f"{where}: type {entry_type!r} not in {sorted(_ODCS_TYPES)}")

    # operator keys: at most one per entry, from the published whitelist
    operator_keys = [k for k in entry if k in ODCS_OPERATORS]
    if len(operator_keys) > 1:
        errors.append(f"{where}: multiple operator keys {operator_keys}")
    for key in operator_keys:
        value = entry[key]
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        ok = ok or (
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
        )
        if not ok:
            errors.append(f"{where}: operator {key} has non-numeric threshold {value!r}")
    # any operator-LOOKING key must be in the whitelist (mustBe* family)
    for key in entry:
        if re.match(r"^must[A-Z]", key) and key not in ODCS_OPERATORS:
            errors.append(f"{where}: unknown operator key {key!r} (whitelist {list(ODCS_OPERATORS)})")

    if entry_type == "library":
        metric = entry.get("metric")
        if metric not in _ODCS_LIBRARY_METRICS:
            errors.append(f"{where}: library metric {metric!r} not in the five ODCS library metrics")
        if not operator_keys:
            errors.append(f"{where}: library entry has no operator key")
    if entry_type == "custom":
        if entry.get("engine") != "agentml":
            errors.append(f"{where}: custom entry must carry engine 'agentml'")
        implementation = entry.get("implementation")
        if not isinstance(implementation, dict):
            errors.append(f"{where}: custom entry must carry an implementation block")
        else:
            for key in ("gate_id", "params", "version"):
                if key not in implementation:
                    errors.append(f"{where}: implementation missing {key!r}")

    if "unit" in entry and entry["unit"] not in ("rows", "percent"):
        errors.append(f"{where}: unit {entry['unit']!r} not rows|percent")

    if entry.get("dimension") not in ODCS_DIMENSIONS:
        errors.append(f"{where}: dimension {entry.get('dimension')!r} not a published ODCS dimension")

    if not isinstance(entry.get("severity"), str) or not entry["severity"]:
        errors.append(f"{where}: severity must be a non-empty string (ODCS severity is free-form)")

    custom_properties = entry.get("customProperties")
    if not isinstance(custom_properties, list) or not all(
        isinstance(item, dict) and "property" in item and "value" in item
        for item in custom_properties
    ):
        errors.append(f"{where}: customProperties must be the array-of-{{property, value}} block")
    return errors


def validate_odcs_contract(contract: dict) -> tuple[list[str], int]:
    """Validate against the published ODCS v3.x rules. Returns (errors, entry_count)."""
    errors: list[str] = []
    # ODCS #344: NO contract-level quality in v3 — a strict validator rejects it.
    if "quality" in contract:
        errors.append("contract root carries a 'quality' key (forbidden: ODCS #344)")
    for key in ("apiVersion", "kind", "id", "name", "version", "schema"):
        if key not in contract:
            errors.append(f"contract missing required key {key!r}")
    schema = contract.get("schema")
    if not isinstance(schema, list) or not schema:
        errors.append("contract.schema must be a non-empty array of objects")
        return errors, 0

    total = 0
    for obj in schema:
        for entry in obj.get("quality") or []:
            total += 1
            errors.extend(_validate_odcs_entry(entry, f"schema[{obj.get('name')}]"))
        for prop in obj.get("properties") or []:
            for entry in prop.get("quality") or []:
                total += 1
                errors.extend(_validate_odcs_entry(entry, f"property[{prop.get('name')}]"))
    return errors, total


# ---------------------------------------------------------------------------
# ODCS — real flawed banking payload
# ---------------------------------------------------------------------------


def test_odcs_entry_count_matches_gate_count(banking_payload: AgentHarnessPayload) -> None:
    contract = export_odcs(banking_payload, contract_name="flawed loans contract")

    assert contract["apiVersion"].startswith("v3.")
    assert contract["kind"] == "DataContract"
    assert contract["id"] == "flawed-loans-contract"
    gate_ids = {gate.gate_id for gate in banking_payload.quality_gates}
    assert len(banking_payload.quality_gates) == 7  # the full banking gate set
    assert gate_ids == {f"BNK-GATE-0{i}" for i in range(1, 8)}

    entries = _entries(contract)
    assert len(entries) == len(banking_payload.quality_gates) == 7
    assert {entry["id"] for entry in entries} == gate_ids  # one entry per gate, no dupes
    assert "quality" not in contract  # ODCS #344: no root-level quality


def test_odcs_dataset_wide_gates_at_schema_level(banking_payload: AgentHarnessPayload) -> None:
    """Gates whose result carries no affected columns attach at schema[0]
    (the object level); column-scoped gates attach at the affected property."""
    contract = export_odcs(banking_payload)
    schema_obj = contract["schema"][0]

    results = {r.gate_id: r for r in banking_payload.gate_results}
    expected_schema_level = {
        gate.gate_id for gate in banking_payload.quality_gates if not results[gate.gate_id].affected_columns
    }
    expected_column_level = set(results) - expected_schema_level
    assert expected_column_level  # the fixture has column-scoped gates (leakage, target)

    schema_level_ids = {entry["id"] for entry in schema_obj.get("quality") or []}
    assert schema_level_ids == expected_schema_level

    property_ids: dict[str, set[str]] = {}
    for prop in schema_obj["properties"]:
        if prop.get("quality"):
            property_ids[prop["name"]] = {entry["id"] for entry in prop["quality"]}
    assert "BNK-GATE-01" in property_ids.get("recoveries", set())  # the leakage offender
    assert "BNK-GATE-05" in property_ids.get("default", set())  # the event-rate target
    # every property entry cites ALL affected columns in customProperties
    gate7 = next(
        e for e in schema_obj.get("quality") or [] if e["id"] == "BNK-GATE-07"
    )
    props = {item["property"]: item["value"] for item in gate7["customProperties"]}
    assert props["lastResult"] == "passed"


def test_odcs_statistical_gate_is_custom_with_implementation_and_threshold(
    banking_payload: AgentHarnessPayload,
) -> None:
    """BNK-GATE-07 (AIR / four-fifths, Fisher family) is a statistical gate:
    type custom, engine agentml, implementation {gate_id, params,
    version}, AND the scalar mustBe* threshold so generic readers see it."""
    contract = export_odcs(banking_payload)
    entry = next(e for e in _entries(contract) if e["id"] == "BNK-GATE-07")

    assert entry["type"] == "custom"
    assert entry["engine"] == "agentml"
    assert entry["implementation"]["gate_id"] == "BNK-GATE-07"
    assert entry["implementation"]["params"] == {"four_fifths_threshold": 0.8}
    assert entry["implementation"]["version"]
    assert entry["metric"] == "adverseImpactRatio"
    assert entry["mustBeGreaterOrEqualTo"] == 0.8  # the equivalent scalar form
    assert "unit" not in entry  # AIR is a unitless ratio — no rows/percent lie
    assert entry["dimension"] == "consistency"
    assert entry["severity"] == "warning"  # harness vocabulary verbatim (free-form in ODCS)


def test_odcs_typed_entries_use_operator_whitelist(banking_payload: AgentHarnessPayload) -> None:
    contract = export_odcs(banking_payload)
    typed_entries = [e for e in _entries(contract) if "metric" in e]
    assert typed_entries, "the seed types every banking gate except BNK-GATE-06"
    for entry in typed_entries:
        operators = [key for key in entry if key in ODCS_OPERATORS]
        assert len(operators) == 1
        assert entry[operators[0]] is not None
    # spot-check the seeded operators
    by_id = {e["id"]: e for e in typed_entries}
    assert by_id["BNK-GATE-01"]["mustBe"] == 0
    assert by_id["BNK-GATE-02"]["mustBe"] == 0 and by_id["BNK-GATE-02"]["unit"] == "rows"
    assert by_id["BNK-GATE-03"]["mustBe"] == 0
    assert by_id["BNK-GATE-04"]["mustBeLessThan"] == 50.0 and by_id["BNK-GATE-04"]["unit"] == "percent"
    assert by_id["BNK-GATE-05"]["mustBeBetween"] == [5.0, 95.0]
    # BNK-GATE-06 has no honest scalar -> prose-only custom entry, no metric/operator
    gate6 = next(e for e in _entries(contract) if e["id"] == "BNK-GATE-06")
    assert "metric" not in gate6 and not [k for k in gate6 if k in ODCS_OPERATORS]
    assert "harness validation logic" in gate6["description"]  # the P2.2 prose fallback


# ---------------------------------------------------------------------------
# ODCS — the library path on the GENERAL payload
# ---------------------------------------------------------------------------


def test_odcs_library_metric_on_general_payload(general_payload: AgentHarnessPayload) -> None:
    """rowCount is the ODCS OBJECT-level library metric: gen_gate_empty_or_constant
    exports as type library at schema[0]; the dataset-wide missingness gate stays
    custom (nullValues is a property-level metric — no object-level form)."""
    assert general_payload.industry.value == "general"
    contract = export_odcs(general_payload)
    entries = {e["id"]: e for e in _entries(contract)}

    assert set(entries) == {"gen_gate_empty_or_constant", "gen_gate_high_missingness"}
    row_count = entries["gen_gate_empty_or_constant"]
    assert row_count["type"] == "library"
    assert row_count["metric"] == "rowCount"
    assert row_count["mustBeGreaterThan"] == 0
    assert row_count["unit"] == "rows"
    assert "engine" not in row_count and "implementation" not in row_count

    missingness = entries["gen_gate_high_missingness"]
    assert missingness["type"] == "custom"
    assert missingness["metric"] == "nullValues"
    assert missingness["mustBeLessThan"] == 50.0
    assert missingness["unit"] == "percent"
    assert missingness["engine"] == "agentml"


# ---------------------------------------------------------------------------
# ODCS — the published-schema validator, real exports + planted violations
# ---------------------------------------------------------------------------


def test_odcs_validator_passes_on_real_exports(
    banking_payload: AgentHarnessPayload, general_payload: AgentHarnessPayload
) -> None:
    for payload in (banking_payload, general_payload):
        errors, total = validate_odcs_contract(export_odcs(payload))
        assert errors == [], f"ODCS rule violations: {errors}"
        assert total == len(payload.quality_gates)


def test_odcs_validator_catches_planted_violations() -> None:
    """Negative controls: every rule the validator claims to enforce must fire."""
    good_entry = {
        "id": "x",
        "name": "x",
        "description": "x",
        "type": "library",
        "metric": "rowCount",
        "mustBeGreaterThan": 0,
        "unit": "rows",
        "dimension": "coverage",
        "severity": "blocker",
        "customProperties": [{"property": "remediation", "value": "fix"}],
    }

    def _contract(**overrides) -> dict:
        base = {
            "apiVersion": "v3.2.0",
            "kind": "DataContract",
            "id": "c",
            "name": "c",
            "version": "0.1.0",
            "schema": [
                {"name": "t", "logicalType": "object", "properties": [], "quality": [dict(good_entry)]}
            ],
        }
        base.update(overrides)
        return base

    assert validate_odcs_contract(_contract())[1] == 1

    # root-level quality (ODCS #344)
    errors, _ = validate_odcs_contract(_contract(quality=[good_entry]))
    assert any("root" in e for e in errors)
    # unknown operator key
    bad = _contract()
    bad["schema"][0]["quality"][0]["mustBeExactly"] = 1
    errors, _ = validate_odcs_contract(bad)
    assert any("unknown operator key" in e for e in errors)
    # two operator keys on one entry
    bad = _contract()
    bad["schema"][0]["quality"][0]["mustBe"] = 0
    errors, _ = validate_odcs_contract(bad)
    assert any("multiple operator" in e for e in errors)
    # non-numeric threshold
    bad = _contract()
    bad["schema"][0]["quality"][0]["mustBeGreaterThan"] = "0"
    errors, _ = validate_odcs_contract(bad)
    assert any("non-numeric" in e for e in errors)
    # library entry without a library metric
    bad = _contract()
    bad["schema"][0]["quality"][0]["metric"] = "psi"
    errors, _ = validate_odcs_contract(bad)
    assert any("five ODCS library metrics" in e for e in errors)
    # custom entry without engine/implementation
    bad = _contract()
    bad["schema"][0]["quality"][0].update({"type": "custom"})
    del bad["schema"][0]["quality"][0]["metric"]
    errors, _ = validate_odcs_contract(bad)
    assert any("engine" in e for e in errors) and any("implementation" in e for e in errors)
    # invalid dimension + bad unit + missing severity
    bad = _contract()
    bad["schema"][0]["quality"][0]["dimension"] = "validity"
    bad["schema"][0]["quality"][0]["unit"] = "kilograms"
    del bad["schema"][0]["quality"][0]["severity"]
    errors, _ = validate_odcs_contract(bad)
    assert any("dimension" in e for e in errors)
    assert any("unit" in e for e in errors)
    assert any("severity" in e for e in errors)
    # customProperties as a free-form object (NOT the published array block)
    bad = _contract()
    bad["schema"][0]["quality"][0]["customProperties"] = {"remediation": "fix"}
    errors, _ = validate_odcs_contract(bad)
    assert any("customProperties" in e for e in errors)


# ---------------------------------------------------------------------------
# OpenLineage — published facet shape on the real flawed payload
# ---------------------------------------------------------------------------


def test_openlineage_facet_structure(banking_payload: AgentHarnessPayload) -> None:
    facet = export_openlineage_assertions(banking_payload)

    assert facet["_schemaURL"] == (
        "https://openlineage.io/spec/facets/1-1-0/DataQualityAssertionsDatasetFacet.json"
    )
    assert facet["_producer"].startswith("urn:agentml:studio:")
    assertions = facet["assertions"]
    assert len(assertions) == len(banking_payload.gate_results) == 7  # one per gate RESULT

    by_gate = {a["name"]: a for a in assertions}
    for assertion in assertions:
        # published required fields only — no fabricated assertionId key
        assert isinstance(assertion["assertion"], str) and assertion["assertion"]
        assert isinstance(assertion["success"], bool)
        assert assertion["severity"] in ("error", "warn")
        assert "assertionId" not in assertion
        params = assertion["params"]
        assert params["failuresCount"] + params["successCount"] == 1
        assert params["details"]
        assert set(params) >= {
            "failuresCount",
            "successCount",
            "harnessSeverity",
            "details",
        }

    # severity map: blocker -> error, warning/info -> warn (F19: info has no counterpart)
    assert by_gate["BNK-GATE-01"]["severity"] == "error"
    assert by_gate["BNK-GATE-03"]["severity"] == "warn"

    # the leakage failure: failed blocker with affected-column evidence
    leak = by_gate["BNK-GATE-01"]
    assert leak["success"] is False
    assert leak["assertion"] == "custom"
    assert leak["column"] == "recoveries"
    assert leak["params"]["affectedColumns"] == ["recoveries"]
    assert leak["params"]["failuresCount"] == 1 and leak["params"]["successCount"] == 0
    assert leak["params"]["harnessSeverity"] == "blocker"
    assert leak["contentType"] == "expression" and "tokens" in leak["content"]
    assert leak["expected"] == "0"  # serialized as a string (spec requirement)

    # an info-severity FAILED gate keeps success=False + severity=warn
    # (the published spec's success/severity independence)
    gate6 = by_gate["BNK-GATE-06"]
    assert gate6["success"] is False and gate6["severity"] == "warn"
    assert gate6["params"]["harnessSeverity"] == "info"

    # typed evidence: threshold expected + observed value serialized as strings
    gate5 = by_gate["BNK-GATE-05"]
    assert gate5["expected"] == "[5.0, 95.0]"
    assert gate5["params"]["check"]["metric"] == "minorityClassEventRate"


def test_openlineage_actual_from_evidence() -> None:
    """A gate result carrying evidence exposes the observed value as ``actual``."""
    payload = AgentHarnessPayload.model_construct(
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        quality_gates=[
            QualityGate(
                gate_id="BNK-GATE-07",
                name="AIR gate",
                severity="warning",
                check_description="four-fifths screen",
                validation_logic="AIR >= 0.80",
                remediation="test",
            )
        ],
        gate_results=[
            GateCheckResult(
                gate_id="BNK-GATE-07",
                passed=False,
                severity="warning",
                details="AIR below convention",
                affected_columns=["gender"],
                evidence={"adverse_impact_ratio": 0.61},
            )
        ],
    )
    assertion = export_openlineage_assertions(payload)["assertions"][0]
    assert assertion["expected"] == "0.8"
    assert assertion["actual"] == "0.61"
    assert assertion["column"] == "gender"


# ---------------------------------------------------------------------------
# P2.2/P2.3/P2.4 — typed fields, precedence, round-trips
# ---------------------------------------------------------------------------


def test_quality_gate_typed_fields_round_trip() -> None:
    check = {
        "metric": "psi",
        "arguments": {"bands": "conventional triage (Lewis 1994)"},
        "operator": "mustBeLessThan",
        "threshold": 0.25,
        "unit": "",
    }
    gate = QualityGate(
        gate_id="psi_gate",
        name="PSI drift gate",
        severity="warning",
        check_description="chronological drift screen",
        validation_logic="PSI < 0.25",
        remediation="re-score",
        check=check,
        last_validated="2026-11-27",
        owner="credit-risk",
    )
    dumped = gate.model_dump(mode="json")
    assert dumped["check"] == check
    assert dumped["last_validated"] == "2026-11-27"
    assert dumped["owner"] == "credit-risk"
    rebuilt = QualityGate.model_validate(dumped)
    assert rebuilt.check == check and rebuilt.owner == "credit-risk"
    # defaults keep every pre-Round-7 constructor byte-compatible
    legacy = QualityGate(
        gate_id="g", name="g", severity="info",
        check_description="d", validation_logic="v", remediation="r",
    )
    assert legacy.check is None and legacy.last_validated == "" and legacy.owner is None


def test_exporter_prefers_gate_check_over_seed() -> None:
    """gate.check (P2.2) wins; the seed only fills untyped gates; unknown gates
    fall back to prose-only custom entries — nothing is ever parsed."""
    payload = AgentHarnessPayload.model_construct(
        industry=IndustryType.BANKING,
        sub_domain="credit_risk_and_default",
        dataset_profile=DatasetProfile(dataset_name="d", columns=[]),
        quality_gates=[
            QualityGate(
                gate_id="BNK-GATE-02",
                name="override",
                severity="blocker",
                check_description="d",
                validation_logic="v",
                remediation="r",
                check={  # overrides the seed's mustBe 0
                    "metric": "negativePrincipalValueCount",
                    "arguments": {},
                    "operator": "mustBeLessThan",
                    "threshold": 3,
                    "unit": "rows",
                },
            ),
            QualityGate(
                gate_id="unheard-of-gate",
                name="mystery",
                severity="info",
                check_description="prose only",
                validation_logic="do the right thing",
                remediation="r",
            ),
            QualityGate(
                gate_id="bad-check-gate",
                name="malformed",
                severity="info",
                check_description="d",
                validation_logic="v",
                remediation="r",
                check={"metric": "x", "operator": "notAnOperator", "threshold": None},
            ),
        ],
        gate_results=[],
    )
    contract = export_odcs(payload)
    entries = {e["id"]: e for e in _entries(contract)}

    assert entries["BNK-GATE-02"]["mustBeLessThan"] == 3  # gate.check beat the seed
    unknown = entries["unheard-of-gate"]
    assert unknown["type"] == "custom" and unknown["engine"] == "agentml"
    assert "metric" not in unknown and not [k for k in unknown if k in ODCS_OPERATORS]
    assert "do the right thing" in unknown["description"]  # prose fallback
    assert unknown["dimension"]  # heuristic dimension always emitted
    # a malformed check is ignored, never crashed on
    assert "metric" not in entries["bad-check-gate"]


def test_seed_covers_core_and_banking_plus_statistical_gates() -> None:
    from studio.exporters import _TYPED_CHECK_SEED

    # the complete core (2) + banking (7) gate population + the three
    # statistical gates that exist as gates in other domains today
    assert {"gen_gate_empty_or_constant", "gen_gate_high_missingness"} <= set(_TYPED_CHECK_SEED)
    assert {f"BNK-GATE-0{i}" for i in range(1, 8)} <= set(_TYPED_CHECK_SEED)
    assert {"ECM-GATE-03", "HR-GATE-02", "hipaa_phi_unmasked_identifier"} <= set(_TYPED_CHECK_SEED)
    statistical = {gid for gid, seed in _TYPED_CHECK_SEED.items() if seed.get("statistical")}
    assert statistical == {"BNK-GATE-07", "ECM-GATE-03", "HR-GATE-02", "hipaa_phi_unmasked_identifier"}
    # every seeded check uses a published operator
    for seed in _TYPED_CHECK_SEED.values():
        check = seed.get("check")
        if check:
            assert check["operator"] in ODCS_OPERATORS


def test_statistical_seed_metrics_export_as_custom() -> None:
    """The three cross-domain statistical seeds (SRM, HR DIR, HIPAA screen)
    export as custom + engine + implementation + the scalar threshold."""
    profile = DatasetProfile(
        dataset_name="d", columns=[ColumnSchema(name="c", dtype="numeric")]
    )
    payload = AgentHarnessPayload.model_construct(
        industry=IndustryType.ECOMMERCE,
        sub_domain="ab_testing",
        dataset_profile=profile,
        quality_gates=[
            QualityGate(
                gate_id=gate_id,
                name=f"statistical {gate_id}",
                severity="blocker",
                check_description="d",
                validation_logic="v",
                remediation="r",
            )
            for gate_id in ("ECM-GATE-03", "HR-GATE-02", "hipaa_phi_unmasked_identifier")
        ],
        gate_results=[],
    )
    contract = export_odcs(payload)
    entries = {e["id"]: e for e in _entries(contract)}
    srm = entries["ECM-GATE-03"]
    assert srm["metric"] == "srm_chi_square_p_value" and srm["mustBeGreaterOrEqualTo"] == 0.001
    assert srm["type"] == "custom" and srm["engine"] == "agentml"
    assert srm["implementation"]["params"] == {"srm_p_threshold": 0.001}
    hipaa = entries["hipaa_phi_unmasked_identifier"]
    assert hipaa["mustBe"] == 0 and hipaa["implementation"]["params"]["safe_harbor_categories"] == 18
    assert entries["HR-GATE-02"]["mustBeGreaterOrEqualTo"] == 0.8


# ---------------------------------------------------------------------------
# YAML writer (JSON-compatible; stdlib only)
# ---------------------------------------------------------------------------


def test_yaml_writer_is_json_compatible(banking_payload: AgentHarnessPayload) -> None:
    contract = export_odcs(banking_payload)
    text = dump_odcs_yaml(contract)

    assert json.loads(text) == contract  # JSON is a YAML 1.2 subset
    assert text.startswith('{\n  "apiVersion"')
    # nasty strings (quotes, backticks, newlines, unicode) survive the writer
    nasty = {"remediation": 'drop `cols`; "quotes" \\ backslash\nnewline', "x": ["é", 1.5, None, True]}
    assert json.loads(dump_odcs_yaml(nasty)) == nasty
    assert dump_odcs_yaml({}) == "{}\n"
    assert dump_odcs_yaml({"a": [], "b": {}}) == '{\n  "a": [],\n  "b": {}\n}\n'


# ---------------------------------------------------------------------------
# CLI — export subcommand end to end
# ---------------------------------------------------------------------------


def test_cli_export_writes_both_files(tmp_path: Path, capsys) -> None:
    root = tmp_path / "lake"
    odcs_path = tmp_path / "out" / "contract.yaml"
    ol_path = tmp_path / "out" / "assertions.json"

    rc = cli.main(["ingest", "--name", "flawed", "--rows-json", _rows_json(tmp_path), "--root", str(root)])
    assert rc == 0
    capsys.readouterr()

    rc = cli.main(
        ["export", "flawed", "--odcs", str(odcs_path), "--openlineage", str(ol_path), "--root", str(root)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "exported" in out and "7 quality entries" in out and "7 assertions" in out

    assert odcs_path.is_file() and ol_path.is_file()
    contract = json.loads(odcs_path.read_text(encoding="utf-8"))  # the .yaml is JSON-compatible
    errors, total = validate_odcs_contract(contract)
    assert errors == [] and total == 7
    facet = json.loads(ol_path.read_text(encoding="utf-8"))
    assert len(facet["assertions"]) == 7

    # --json mode prints the machine summary
    rc = cli.main(["export", "flawed", "--odcs", str(tmp_path / "c2.yaml"), "--json", "--root", str(root)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["gates"] == 7 and summary["odcs"]["quality_entries"] == 7


def test_cli_export_requires_a_target(tmp_path: Path, capsys) -> None:
    root = tmp_path / "lake"
    rc = cli.main(["ingest", "--name", "flawed", "--rows-json", _rows_json(tmp_path), "--root", str(root)])
    assert rc == 0
    capsys.readouterr()

    rc = cli.main(["export", "flawed", "--root", str(root)])
    assert rc == 1
    assert "--odcs" in capsys.readouterr().err


def _rows_json(tmp_path: Path) -> str:
    path = tmp_path / "flawed_rows.json"
    path.write_text(json.dumps(_flawed_rows()), encoding="utf-8")
    return str(path)
