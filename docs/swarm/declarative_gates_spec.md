# Declarative Gate Engine — Design Spec (A2-lite, Round 3)

**Author:** arch-agent-r3 · **Date:** 2026-11-25 · **Status:** design adopted, core plumbing landed, domains NOT yet migrated
**Implements:** Gap-analysis item A2 / research recommendation R2 (docs/swarm/research/agent_harness_best_practices.md §5), upgraded P3→P1 by convergent industry evidence.
**Hard constraint:** this is a *design + safe core plumbing* deliverable. No domain harness was touched; every `gate_id` stays stable so `benchmark/run_benchmark.py --check` and all swarm suites stay green throughout the migration.

---

## 1. Why (evidence, not opinion)

Every industrial data-validation tool converged on the same shape — *checks declared as data, scoped to columns, evaluated by one engine, with failing-row evidence*:

| System | Declarative check | Column scope | Failing-row evidence |
|---|---|---|---|
| Great Expectations | `Expectation` objects (not_null, regex, between…) | column name per expectation | `expectation_suite` result objects |
| Amazon deequ | DQDL rules (`Completeness`, `ColumnCorrelation`, `IsPrimaryKey`…) | column selectors | `processRows()` row-level outcomes |
| pandera | `DataFrameSchema` + `Check` constraints | typed columns | per-row failure lists |
| dbt tests | generic tests (`unique`, `not_null`, `accepted_values`) in YAML | column ref | `--store-failures` persisted rows |
| Soda | checks.yaml (missing %, duplicate %, freshness) | column expressions | Diagnostics Warehouse (failed-rows store) |

Our current state: `QualityGate.validation_logic` is **descriptive prose**; evaluation is hand-coded per gate inside each domain harness's `evaluate_quality_gates`. That duplicates engine logic 7×, makes threshold audits require reading code, and leaves `GateCheckResult.evidence` sparsely populated.

What none of those tools have (our differentiator to keep): post-outcome **target-leakage** token gates, domain-impossible values, entity-grouped split mandates. The declarative engine must express these too — hence `leakage_token_scan` and `entity_split_ready` check kinds below, which no GX/deequ/pandera taxonomy contains.

---

## 2. GateSpec schema (landed in `libs/harness_core/gate_spec.py`)

A gate is **data**, validated by the `GateSpec` pydantic model:

| Field | Type | Meaning | Example |
|---|---|---|---|
| `gate_id` | str | **Stable identity** — must equal the existing hand-coded gate's id (benchmark/swarm tests key on it) | `"BNK-GATE-02"` |
| `name` | str | human label | `"Non-Negative Principal Gate"` |
| `check_kind` | `CheckKind` Literal | engine operation (§3) | `"numeric_range"` |
| `column_regex` | str | **column-pattern scope**, case-insensitive regex on column *names*; `".*"` = all columns | `"(principal|credit_limit|loan_amnt|ead)$"` |
| `params` | dict | kind-specific arguments | `{"min": 0.0, "max": null}` |
| `threshold` | float \| None | max allowed **ratio of failing rows** in scope; `None` = hard fail on any violation (schema-style) | `0.0` |
| `severity` | `blocker \| warning \| info` | mapped straight to `GateCheckResult.severity` | `"blocker"` |
| `remediation_template` | str | `str.format(affected_columns=…, …)` template for `GateCheckResult.details`/remediation | `"Quarantine negative values in {affected_columns}."` |
| `description` | str | fills `QualityGate.check_description` | — |
| `redact_evidence` | bool (default True) | PHI/PII redaction switch for captured rows | `True` for healthcare, `False` acceptable for e.g. public Kaggle-style data |
| `max_evidence_rows` | int (default 5, 1–20) | cap on captured offender rows | `5` |

Scope resolution is fail-safe: `resolve_spec_columns(spec, profile)` returns `[]` on an invalid regex rather than raising — a malformed pattern must never crash gate evaluation.

### Example spec (banking BNK-GATE-02 as data)

```python
GateSpec(
    gate_id="BNK-GATE-02",
    name="Non-Negative Principal, Credit Limit & Loan Amount Gate",
    check_kind="numeric_range",
    column_regex=r"(principal|credit_limit|loan_amnt|loan_amount|ead|disbursed)",
    params={"min": 0.0},
    threshold=0.0,                       # any negative value fails
    severity="blocker",
    remediation_template=(
        "Quarantine or correct records with negative values in {affected_columns}; "
        "verify sign conventions for reversals/refunds before computing utilization."
    ),
)
```

---

## 3. Engine semantics (the one core evaluator, future work Phase 2)

Check kinds the engine will implement (v1 registry, `CheckKind` Literal is already landed):

| `check_kind` | `params` | Pass rule (per column in scope) |
|---|---|---|
| `column_present` | `names: list[str]` | every name matches ≥1 column in scope |
| `not_null` | `max_null_ratio: float` | null_ratio ≤ max_null_ratio |
| `unique` | `max_duplicate_ratio: float` | duplicate value ratio ≤ threshold |
| `value_in_set` | `allowed: list``/`min_share: float` | share of values in `allowed` ≥ min_share |
| `numeric_range` | `min`, `max` (either optional) | all parsed values within [min, max] |
| `regex_match` | `pattern: str`, `min_share: float` | share of values matching ≥ min_share |
| `row_count_between` | `min`, `max` | profile.row_count in range |
| `leakage_token_scan` | `tokens: list[str]` (harness leakage libraries) | **no** in-scope column name matches any token |
| `entity_split_ready` | `entity_tokens`, `temporal_tokens` | entity key and/or temporal index present (enables GroupKFold/OOT mandate text) |

Evaluation contract (deterministic, mirroring today's hand-coded behavior):

1. `columns = resolve_spec_columns(spec, profile)` — pattern scope.
2. Evaluate the kind over `columns` using profile + sample_rows (numbers via `parse_dirty_numeric`, nulls via the profiler's `_is_null` semantics).
3. `failing_rows` = rows with ≥1 violating value in scope; `failure_ratio = len(failing_rows)/row_count` (0 when row_count = 0).
4. **Pass** iff `failure_ratio <= threshold` (with `threshold=0.0`, any violation fails — current behavior for blocker gates).
5. Emit `GateCheckResult(gate_id=spec.gate_id, passed=…, severity=spec.severity, details=…, affected_columns=…, evidence=…)` — **identical `gate_id`, `severity` and pass/fail polarity to the hand-coded gate it replaces** (that equivalence is the migration's acceptance test).
6. `remediation` text = `spec.remediation_template.format(affected_columns=…, failure_ratio=…, threshold=…)`.

## 4. Evidence-row capture into `GateCheckResult.evidence` (LANDED core plumbing)

`GateCheckResult.evidence` (models.py, optional `dict[str, Any]`) gets a standardized block, built by **`build_gate_evidence(rows, affected_columns, offender_count=None, redact=True, max_rows=5)`** (landed in `libs/harness_core/gate_spec.py`):

```python
{
  "offender_rows": [                        # capture_evidence_rows(...) output
    {"row_index": 3, "values": {"loan_amnt": -450.0, "credit_limit": "[REDACTED]"}},
    ...
  ],
  "offender_count": 12,                     # full count (rows above are a sample)
  "columns": ["loan_amnt", "credit_limit"],
  "redacted": True
}
```

`row_index` is the position in the submitted rows list (non-dict rows skipped without index shifts — matches the profiler's tolerance for junk rows). Values are coerced JSON-safe: non-finite floats → `"nan"/"inf"` strings, datetimes → ISO, long strings truncated to 80 chars (payload-size safety).

### Redaction rules (PHI/PII) — applied by `redact_value` when `redact=True`

1. **Column-name rule** — any column matching the HIPAA-Safe-Harbor-inspired token list (`ssn`, `social_security`, `patient_name`, `first_name`, `last_name`, `full_name`, `patient_id`, `subject_id`, `member_id`, `medical_record`, `mrn`, `beneficiary`, `dob`, `date_of_birth`, `birth_date`, `email`, `phone`, `fax`, `address`, `license`, `passport`, `account_number`, `credit_card`, `card_number`, `ip_address`, `device_id`, `vehicle`, `biometric`, `photo`, `url`) is fully redacted — substring match, deliberately over-inclusive: **over-redaction is safe; under-redaction is a compliance incident.**
2. **Age rule** — numeric values > 89 in word-anchored `*age*` columns (e.g. `patient_age`, `age_years` — but NOT `mortgage_amount`) become `"[AGE_90+]"` (Safe Harbor aggregation).
3. **Value rule** — string values that *look like* direct identifiers are redacted in ANY column (identifiers routinely leak through innocuous names like `contact`): SSN `123-45-6789`, emails, phone numbers, IPv4, 13–19-digit card-like runs → `"[REDACTED]"`.

Clinical/monetary values (heart rate, amounts) are **not** redacted — the auditor needs them; only identity-bearing data is. `redact=False` is available for provably public data but defaults to True everywhere in core wiring.

## 5. Migration order plan (phased, benchmark-gated)

**Invariants for every phase:** (a) `gate_id`s never change; (b) per-gate acceptance test = same `passed`/`severity` as the hand-coded implementation on the 145-dataset benchmark + the domain swarm fixtures; (c) one domain at a time, `--check` green between steps; (d) domain service directories are edited only by their owning domain agents (swarm rule).

| Phase | Scope | Owner | Content |
|---|---|---|---|
| **0 (done, Round 3)** | `libs/harness_core/gate_spec.py` | core | `GateSpec` model, `resolve_spec_columns`, `redact_value`, `capture_evidence_rows`, `build_gate_evidence` + tests. Nothing consumes it yet. |
| **1** | core engine evaluator (§3 v1 kinds) + unit tests on synthetic fixtures | core | `evaluate_gate_spec(spec, profile, sample_rows) -> GateCheckResult` in `gate_spec.py`; dual-run helper `compare_spec_vs_legacy(spec, harness, profile, rows)` for acceptance testing. |
| **2 (pilot)** | **accounting + healthcare** (highest gate counts; healthcare proves the redaction rules) | domain agents | Convert the 3–4 highest-value gates per domain (healthcare: PHI/Safe-Harbor + physiological-bounds gates, all with `redact_evidence=True`; accounting: non-negative/bounds/sequence gates) to `GateSpec` data files (`services/<domain>_harness/gate_specs.py`), evaluated through the shared engine inside their existing `evaluate_quality_gates`. Legacy path stays as fallback behind a flag. |
| **3** | banking (leakage blocker BNK-GATE-01 → `leakage_token_scan` proves the ML-validity kinds), then supply_chain, hr, ecommerce, timeseries | domain agents | 2–3 gates each per cycle; each conversion lands with a flaw-injected fixture proving identical detection. |
| **4** | engine v2: `and`/`or` composition, cross-column kinds (three-way match, funnel monotonicity), per-sub_domain spec sets | core + domains | DQDL-style composite rules; specs selectable per sub-domain like playbooks. |
| **5 (optional)** | metrics repository: persist per-gate `failure_ratio` runs, z-score drift findings | core | Closes the deequ/Soda statefulness gap (research R4) — the spec format makes cross-run metrics trivial to key on `gate_id + dataset fingerprint`. |

**Rollback:** each migrated gate keeps its legacy implementation in the same PR/diff until the benchmark gate proves equivalence; any regression reverts the single gate, never the engine.

## 6. What is intentionally NOT in this spec

- No SQL/warehouse backends (dbt/Soda-style `--store-failures` warehouses) — evidence rows live in the in-memory payload; persistence is Phase 5.
- No LLM-based column-semantic resolution (pandera's "decisions" direction) — deterministic token/regex scope only; typo-tolerant scope stays on the roadmap (Levenshtein fallback).
- No change to `QualityGate` (the catalog object agents read) during migration — it is *derived from* the spec plus template at Phase 2+ so prompts stay byte-identical except for evidence enrichment.
