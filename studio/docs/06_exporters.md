# Exporters (`studio/exporters.py`)

Round 7 interop (P2.1, lane 13): the compiled harness exports to the two
open, file-based standards — **no new gate DSL, no hosted vendor** (GX Cloud
was shut down 2026-06-01; Soda Core v4 moved to the Elastic License 2.0 —
targeting them first means targeting corpses).

| target | what | format |
|-------|------|--------|
| ODCS v3.x `quality` entries | the harness quality GATES as data-contract checks | JSON-compatible YAML (JSON is a YAML 1.2 subset), stdlib writer |
| OpenLineage `dataQualityAssertions` facet | the live gate RESULTS | JSON (facet schema 1-1-0) |

Both exporters take an `AgentHarnessPayload` — the exact object the
orchestrator compiles and the studio lake caches (`run_harness` →
`primary_harness`) — and return plain dicts. Stdlib only: no pyyaml, no
openlineage client, no network, no downloads.

```python
from libs.harness_core.models import AgentHarnessPayload
from studio.datalake import DataLake
from studio.exporters import dump_odcs_yaml, export_odcs, export_openlineage_assertions

lake = DataLake(root="datalake")
payload = AgentHarnessPayload.model_validate(lake.run_harness("demo_loans")["primary_harness"])
contract = export_odcs(payload, contract_name="demo loans contract")   # ODCS v3.2.0 dict
facet = export_openlineage_assertions(payload)                         # OpenLineage facet dict
open("contract.yaml", "w", encoding="utf-8").write(dump_odcs_yaml(contract))
```

## CLI

`python -m studio.cli export NAME [--odcs OUT.yaml] [--openlineage OUT.json]`
(read-only; reuses the lake's cached harness run — at least one target
required):

```powershell
python -m studio.cli export demo_loans --odcs dq_contract.yaml --openlineage dq_assertions.json --root datalake
# exported 'demo_loans' (industry=banking): 7 quality gate(s), 7 gate result(s)
#   ODCS v3 contract 'demo-loans-contract': 7 quality entries -> dq_contract.yaml
#   OpenLineage dataQualityAssertions facet: 7 assertions -> dq_assertions.json
```

## ODCS mapping (one `quality` entry per gate)

Verified against the published v3.2.0 docs (data-quality.md, schema.md,
fundamentals.md, custom-other-properties.md) and issue #344.

| ODCS key | from |
|----------|------|
| `id` / `name` | `gate_id` / gate name |
| `description` | `check_description` (+ `validation_logic` prose when the gate has no typed check — nothing is parsed) |
| `type` | `library` only when the check is one of the five ODCS library metrics at its documented level (`rowCount` at the object; `nullValues`/`missingValues`/`invalidValues`/`duplicateValues` at a property). Everything else — every statistical/domain gate — is `custom` (lane 13 F2) |
| `metric` / `arguments` | the typed check (P2.2 `QualityGate.check`, seeded for the core + banking gates) |
| operator | **the operator IS the key**: `mustBe: 0`, `mustBeLessThan: 50`, `mustBeBetween: [5, 95]` — the published form (`quality[].<operator>`); there is no `operator` field in the standard |
| `unit` | `rows` / `percent` when the metric honestly has that unit; **omitted** for unitless metrics (ratios, p-values, PSI) |
| `dimension` | accuracy / completeness / conformity / consistency / coverage / timeliness / uniqueness — seeded per gate, keyword heuristic otherwise, default `consistency` for unclassified harness gates |
| `severity` | the harness vocabulary **verbatim** (`blocker` / `warning` / `info`) — ODCS severity is free-form (no enum in the standard), so no lossy `blocker -> critical` rename; mirrored in `customProperties.harnessSeverity` |
| `engine` + `implementation` | required for `custom`: `engine: agentml`, `implementation: {gate_id, params, version}` (DQX-style parsed mapping — the official DQX example does the same) |
| `customProperties` | the standard's array-of-`{property, value}` block: `remediation`, `harnessSeverity`, `lastValidated`, `owner`, plus runtime evidence `lastResult` / `affectedColumns` when a live result exists |

**Attachment** (ODCS #344: v3 has NO contract-level `quality`; a strict
validator rejects it): dataset-wide gates attach at `schema[0]` (the
object); column-scoped gates attach at the first affected column property,
with all affected columns preserved in `customProperties.affectedColumns`.
Entry count == gate count.

**Statistical gates** (PSI, WoE/IV, SRM, Benford, Fisher/DIR, ADF/KPSS, the
HIPAA Safe Harbor screen — no standard representation exists, lane 13 F2)
are always `type: custom` with the full `engine`/`implementation` reference,
and when the whole check is a scalar threshold the equivalent `mustBe*`
operator is ALSO emitted so generic ODCS readers see the threshold:

```yaml
- id: BNK-GATE-07
  type: custom
  engine: agentml
  implementation: {gate_id: BNK-GATE-07, params: {four_fifths_threshold: 0.8}, version: 0.1.0}
  metric: adverseImpactRatio
  mustBeGreaterOrEqualTo: 0.8
  dimension: consistency
  severity: warning
  customProperties:
    - {property: remediation, value: "Never feed prohibited-basis columns ..."}
    - {property: harnessSeverity, value: warning}
    - {property: lastValidated, value: ""}
```

## OpenLineage mapping (one assertion per gate RESULT)

Shape per the published facet JSON schema 1-1-0 (required: `assertion`,
`success`). Note `success` and `severity` are independent — an info-severity
FAILED gate keeps `success: false` + `severity: warn`, exactly the documented
"advisory check that detected a violation" case.

| facet field | from |
|------------|------|
| `assertion` | the test CLASSIFICATION (`row_count`, `not_null`, `unique`, `valid_values`, `custom`) — the published field; there is no `assertionId` key |
| `name` | `gate_id` (the facet's identifier field) |
| `success` | `result.passed` |
| `column` | the single affected column when column-scoped; omitted for table-level (all columns in `params.affectedColumns`) |
| `severity` | `error` (blocker) / `warn` (warning, info — `info` has no OpenLineage counterpart, lane 13 F19; it stays distinguishable via `params.harnessSeverity`) |
| `description` / `content` + `contentType: expression` | `check_description` / `validation_logic` |
| `expected` / `actual` | typed threshold / observed evidence value, both serialized as strings (spec requirement) |
| `params` | `failuresCount`/`successCount` (0/1 per run — the facet has no count fields, so they live in its sanctioned key-value channel), `affectedColumns`, `harnessSeverity`, `details`, `offenderCount`, `check` |

## Typed checks (P2.2/P2.3/P2.4)

`QualityGate` gained three additive fields (nothing removed —
`validation_logic` prose stays, prompts need it):

* `check: dict | None` — `{metric, arguments, operator, threshold, unit}` with
  `operator` from the ODCS whitelist; the exporters prefer it, then a seed
  table in `exporters.py` (the complete core/general gate set: 2 gates; the
  complete banking set: 7 gates; plus the three statistical gates that exist
  as gates today: ECM-GATE-03 SRM, HR-GATE-02 four-fifths DIR,
  `hipaa_phi_unmasked_identifier`), then prose-only export.
* `last_validated: str` — ISO date for the staleness/drift control (lane 13
  F13: semantic layers die of staleness). Emitted as
  `customProperties.lastValidated`; empty until the P2.3 staleness pass
  populates it.
* `owner: str | None` — accountable owner (lane 6 F10: ~50% cite ambiguous
  ownership). Emitted as `customProperties.owner` when set.

## Resolved ambiguities (documented decisions)

1. **Operator form** — the task brief sketched an `operator` field; the
   published standard has `quality[].<operator>` (operator as key, threshold
   as value). The spec form wins.
2. **`customProperties`** — the standard defines an array of
   `{property, value}` objects, not a free-form object.
3. **`assertionId`** — the published facet has no such field; the gate id
   goes in `name`, the classification in `assertion`, counts in `params`.
4. **Severity** — ODCS severity is free-form, so the harness vocabulary is
   kept verbatim (documented here instead of an invented map).
5. **`unit`** — "rows | percent" are the popular values, not an enum; for
   unitless metrics (AIR, p-values, PSI) the unit is omitted rather than lied
   about.

**Not claimed**: ODCS export is a *specification* of the checks, not their
enforcement (lane 13 F20) — enforcement is the harness/`/verify` runtime.
`custom` entries are not portable: only the agentml engine can run
them (that is the documented gap we occupy).

## Tests

`tests/test_exporters.py` exports real orchestrator payloads (a 42-row
flawed banking dataset; the anonymous GENERAL-routing fixture), asserts
entry counts, placement, the operator whitelist and a hand-coded validator
of the published ODCS rules (with planted violations as negative controls),
the facet structure, typed-field round-trips, the YAML writer
(`json.loads` parses the `.yaml` output), and the CLI command end to end.
