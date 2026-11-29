# Core Domain Report — Shared Foundation Robustness Benchmark (Rounds 1 + 2 + 3 + 5)

**Agent**: core-agent (Round 5: core-agent-r5) | **Domain**: `core` (libs/harness_core, router_service, orchestrator_service)
**Test file**: `tests/test_swarm_core.py` — **84 tests / 456 assertions, all passing.** *(assertions = `assert` statements, regex-counted.)*
**Scoped suite**: `python -m pytest -p no:cacheprovider -q tests/test_swarm_core.py services/router_service services/orchestrator_service` → **97 passed** (84 core + 7 router + 3 orchestrator), zero failures, zero xfails.
**Frozen sota routing files**: `tests/test_sota_timeseries_supply_chain_30.py` + `tests/test_sota_accounting_healthcare_30.py` → **62 passed** (verified after the router hijack-guard change).

## Scope

Round 1 attacked the shared foundation with 28 hostile edge datasets (profile → route ×2 → full orchestrator payload). Round 2 implements the swarm's consolidated change requests: the Mann-Whitney AUROC leakage screen, four universal statistical findings, profiler token fixes, EU/ISO currency parsing, router keyword additions, and orchestrator hardening — each locked by new tests (12 new probe datasets).

**Round 3 implements the architecture P1 items from the meta research report** (docs/swarm/research/agent_harness_best_practices.md, recommendations R1 + design half of R2): the machine-verifiable agent contract (A1) and the declarative gate engine design + safe core plumbing (A2-lite). No domain harness was touched; the public API gained optional fields only.

**Round 5 is the real-data fix round** (core ownership): every fix traces to a measured defect in `benchmark/real_data/REAL_DATA_VALIDATION.md` — target disambiguation, fail-loud gate inputs, strided sampling, sentinel-string hygiene, a shared canonical tokenizer, temporal parsing, the low-evidence directive, and the shipment-hijack router guard. No domain service file was touched; all exports are additive (metadata keys, new helper functions, one new finding id).

## Round 3 — implemented architecture items

| # | Item | Where | Status |
|---|---|---|---|
| A1.1 | `AgentChecklistItem` model (`item_id`, `directive`, `satisfied`, `severity`, optional `gate_id` + `evidence`) and `AgentHarnessPayload.agent_checklist` (default `[]`), auto-derived in `BaseIndustryHarness.build_harness_payload`: one `satisfied=false` item per failed gate, one per blocker-quality (critical) finding, plus a fixed set of always-required per-domain workflow items — pre-satisfied ONLY when the corresponding gate(s) passed (curated workflow→gate topic map) | `libs/harness_core/models.py`, `libs/harness_core/base_harness.py` | **Implemented** (backward-compatible: old payloads without the field validate to `[]`) |
| A1.1b | "## Agent Compliance Checklist" section rendered in `_compile_system_prompt` (signature unchanged — no domain override exists or breaks), mirroring the JSON checklist with `[x]`/`[ ]` boxes + the contract/verify pointers | `libs/harness_core/base_harness.py` | **Implemented** |
| A1.2 | `GET /contract/{industry}` — per-industry strict JSON Schema for the downstream agent's final report: required `declared_metrics` (with `$defs.declared_metric`), `gates_acknowledged`, `checklist_item_ids` (with `$defs.checklist_satisfaction_claim`), `assumptions_made`, `leakage_columns_avoided`; `additionalProperties:false`; enriched with the gate catalog; unknown industry → 422; `OrchestrationResponse.report_json_schema` (new optional field) embeds the per-dataset contract | `services/orchestrator_service/contract.py`, `app.py`, `orchestrator.py` | **Implemented** |
| A1.3 | `POST /verify` — accepts `{industry, dataset_name, sample_rows (optional), agent_report}`; re-runs the deterministic harness (forced industry) and cross-checks every claim: leakage-avoidance vs. `what_to_ignore` matched columns, metric recomputation (row_count, column_count, mean/null_ratio/positive_class_count/class_distribution per column), gate acknowledgements vs. catalog + live failures, checklist satisfaction claims vs. the derived checklist. Per-claim `verified/rejected/unverifiable` + evidence; **claims that cannot be verified deterministically are `unverifiable`, never `verified`** | `services/orchestrator_service/verification.py`, `orchestrator.py::HarnessOrchestrator.verify_agent_report`, `app.py` | **Implemented** |
| A2-lite | Declarative gate engine **design**: spec schema (column_regex, params, threshold, severity, remediation_template), evidence-row capture into `GateCheckResult.evidence` with PHI/PII redaction rules, phased migration order plan (accounting + healthcare pilots first), engine semantics for 9 check kinds incl. our leakage/entity-split differentiators | `docs/swarm/declarative_gates_spec.md` | **Written** |
| A2-lite | Safe core plumbing: `GateSpec` pydantic model + `resolve_spec_columns` (fail-safe on bad regex) + `redact_value` (name-based PHI tokens, HIPAA age>89 aggregation, value-pattern identifiers) + `capture_evidence_rows` / `build_gate_evidence` — landed in core, **deliberately unwired** from domain harnesses | `libs/harness_core/gate_spec.py` | **Implemented** |

**Reverted items: none.** Two transient red runs during Round 3 were caused by the accounting domain agent's in-flight Benford edit (`_leading_two_digits` not yet defined), reached through `compute_real_data_findings` before any Round-3 code executes; it greened on the accounting agent's next save without any intervention from this side. One real Round-3 bug was fixed before landing: `_jsonable` in `gate_spec.py` initially let strings bypass the 80-char evidence truncation.

## Round 5 — REAL-DATA FIXES (core ownership)

Every item below traces to a systematic finding in `benchmark/real_data/REAL_DATA_VALIDATION.md` (28 real public datasets). The accounting voucher-span OOM (P0-1) was fixed by the integrator and is not repeated here. Backward compatibility rules applied throughout: the legacy name-only `target` semantic tag, all existing finding ids, the metadata truncation keys, and every public API signature are unchanged — new metadata/exports are additive only.

| # | Real-data finding | Fix | Where | Status |
|---|---|---|---|---|
| P0-4 | Target hijack: banking `default` (feature) and HR `'Hit target'` poisoned 3+ engines (IV 13.18 nonsense, degenerate imbalance findings) | Target resolution combines **name tokens + VALUE evidence** (binary / low-cardinality categorical / sparse-count outcomes pass; predominantly non-sparse numeric-like features are rejected). Multiple candidates ranked: explicit outcome-ish names (`y`/`target`/`label`/`class`/`status`/`attrition`) and binary-valued columns beat feature-named ones. Publishes `resolved_target` + `target_candidates` + `target_resolution` in `DatasetProfile.metadata`; explicit caller `target_column`/`target` metadata always wins. sota_stats screens consume the resolved target via `_select_target_columns` — the name-only tag path carries a **deprecation note** and stays only as a hand-built-profile fallback | `libs/harness_core/profiler.py`, `libs/harness_core/sota_stats.py`, `services/orchestrator_service/orchestrator.py` (GeneralFallbackHarness guidance) | **Implemented** (Bank-Marketing-like → `y`; HR-like → `'Absenteeism time in hours'`, `'Hit target'` rejected) |
| P0-3 | CKD: `?` strings coerced `age` to string → age>89 PHI screen silently skipped with a 90-year-old patient | `coerce_numeric_values(values) -> (numeric_list, unparsable_count)` helper (nulls neither parsed nor counted unparsable) + **fail-loud policy** documented in `BaseIndustryHarness`: majority-unparseable gate input must FAIL ("input column unparseable — cannot certify compliance"), never skip. Healthcare agent wires the actual gate | `libs/harness_core/profiler.py`, `libs/harness_core/base_harness.py` | **Implemented** (helper + policy test; CKD-style age probe: 6/9 unparsable detected) |
| P1-5 | Bank Marketing: head-10k slice of a chronological file → 3.34% event rate vs true 11.27% | `MAX_FINDING_ROWS` guard now does **systematic strided selection** (every Nth row across the full range, deterministic from index 0); metadata records `sampling_method='sampled_strided'` + `sampling_stride` + `sample_rows_used` alongside the legacy keys | `services/orchestrator_service/orchestrator.py` | **Implemented** (30k-row chronological probe: stride 3, the 2% tail minority is actually sampled and the imbalance screen fires — head slice saw zero positives) |
| P1-6 | `?` missingness invisible (96.9% of Diabetes-130 `weight`); BOM/leading-space tokens absorbed | New universal `core_stat_sentinel_string_columns` finding: per-column sentinel ratio (`?`, `NA`, `N/A`, `none`, `null`, `-`, compared **stripped** so `' ?'` normalizes) > 20% → warning, n≥25 guard, **'? count per column'** reported. Profiler strips a leading BOM from column names once (rows + metadata paths); whitespace normalization policy documented | `libs/harness_core/sota_stats.py`, `libs/harness_core/profiler.py` | **Implemented** (`?` deliberately stays a non-null value: dtype/null_ratio semantics unchanged — documented as a separate missingness channel) |
| P1-7 | Router tokenized `pm2.5`→`pm2_5`-adjacent tokens, harness regex expects `pm25` → Beijing finding audited the WRONG column | **ONE canonical rule** for dotted numerics in harness_core: `canonical_token(name)` (pm2.5/PM2_5/Pm25 → `pm25`) + `dotted_numeric_aliases(name)`, consumed by BOTH the profiler's and the router's tokenizers; aliases fire only for digit-separator-digit names (no `yearsatcompany` from `years_at_company`). Consistency test: router token, profiler token, and a domain-style regex agree on all variants | `libs/harness_core/profiler.py`, `services/router_service/classifier.py` | **Implemented** (timeseries agent consumes `canonical_token`) |
| P1-8 | `YYYY-MM` sunspot strings unparseable; Beijing year/month/day/hour split collapsed to one column | Explicit `YYYY-MM` (and unpadded `YYYY-M`) recognition in `_is_datetime_value`; **composite date-part axis detection**: coexisting `year`+`month`+`day`(+`hour`)(+`minute`) columns recorded in `metadata['composite_temporal_axis']` (exact canonical names — `DayOfWeek` ≠ `day`) | `libs/harness_core/profiler.py` | **Implemented** (timeseries agent consumes the axis metadata) |
| P2 | UCI Adult: all 7 industry scores 0.0 → `general`, silent | **Low-evidence directive**: max affinity < 0.20 → prominent "LOW DOMAIN EVIDENCE — READ FIRST" section with the exact wording *"Insufficient domain evidence — provide a data dictionary or semantic column names; analysis will be generic"* + a `chk_core_low_evidence_directive` checklist item (satisfied=false, mirrored in the prompt checklist). Computed pre-`force_industry` (honest signal, not a new industry) | `services/orchestrator_service/orchestrator.py` | **Implemented** |
| P2 | USAID SCMS shipment data routed ACCOUNTING 0.60 vs supply_chain 0.38 on bare `vendor` tokens | **Shipment-logistics context boost**: ≥2 of (shipment/freight/carrier/delivery/scheduled_delivery/shipment_mode) across ≥2 columns → `combo:shipment_logistics_context` +0.30 for supply_chain; in cross-domain disambiguation, accounting evidence with NO double-entry/GL structure (bare vendor-family matches, score ≥ 0.20) is dampened below the boosted supply-chain score. Structural GL evidence is never dampened; Olist-style e-commerce freight/carrier/delivery data stays ECOMMERCE | `services/router_service/classifier.py` | **Implemented** (frozen accounting/healthcare + timeseries/supply-chain sota files verified green after the change) |

### Round 5 verification protocol

1. Scoped suite: **97 passed** — `tests/test_swarm_core.py` (84: 71 existing + 13 new Round-5 tests) + `services/router_service` (7) + `services/orchestrator_service` (3). Zero regressions in the existing 71.
2. Frozen sota routing files: **62 passed** (`test_sota_timeseries_supply_chain_30.py` + `test_sota_accounting_healthcare_30.py`).
3. Extra regression sweep beyond the mandate (all green at time of writing): `test_end_to_end.py`, `test_real_world_behavior_matrix.py`, `test_sota_banking_ecommerce_30.py`, `test_sota_hr_15.py`, and all 7 domain swarm suites (`test_swarm_{banking,hr,timeseries,accounting,supply_chain,ecommerce,healthcare}.py`) — no core-owned regression surfaced in any domain test.
4. `benchmark/results/core.json` updated: datasets 47 → **60** (13 new real-data-fix probes), assertions 366 → **456**, passed 71 → **84**, xfail 0; `bugs_fixed` +10 Round-5 entries; honest new gaps documented.

### What domain agents should consume (Round 5 exports)

- **`profile.metadata['resolved_target']` / `['target_candidates']` / `['target_resolution']`** — the disambiguated target (explicit metadata wins; per-candidate kind/outcome-name/event-rate evidence included). Prefer this over the name-only `target` semantic tag (deprecated for target selection — see `sota_stats._select_target_columns`).
- **`coerce_numeric_values(values)`** (libs/harness_core, re-exported in `__init__`) + the fail-loud policy in `BaseIndustryHarness` — for every gate that reads a numeric input column (healthcare age>89 first).
- **`canonical_token(name)`** (libs/harness_core, re-exported) — the one shared dotted-numeric token rule; match domain regexes against it.
- **`metadata['composite_temporal_axis']`** — year/month/day(+hour) column sets for timeseries timestamp assembly.
- **`core_stat_sentinel_string_columns`** finding — '? count per column' in `metric_value['question_mark_counts']`; treat sentinel-coded missingness as data, not noise.
- **Sampling metadata** — `sampling_method='sampled_strided'`, `sampling_stride`, `sample_rows_used` (plus the legacy `sample_rows_truncated_to`/`sample_rows_original_count`) now tell consumers exactly how the findings input was drawn.

## Edge-case matrix (60 datasets; all detected)

Round 1 (28): empty rows · single row (generic + banking) · single column · all-null columns · case-duplicate columns · camelCase keywords · unicode names · mixed int/str/None · constant columns · 60-column width · unique-value high-cardinality ID · 5+ datetime formats · string sentinels vs None · boolean encodings · 4 cross-domain ambiguous schemas · near-miss spellings · 2000-char strings · negative values · ±1e300 magnitudes · metadata-only schema · ragged rows · integer dict keys · 2000-row perf (~1s vs 10s budget) — plus the invariants: exactly one industry, deterministic re-route, well-formed payloads, stable tie-breaks.

Round 2 (12): AUROC leakage fire/clean + end-to-end payload reach · class imbalance · zero-inflation · missing-value (info/warning tiers) · duplicate rows · 15-column profiler token probe (loan_amnt monetary, target-not-temporal, hour/minute, quarterly, new identifier + target tokens) · EU/ISO/R$ numeric battery · new-keyword routing probes (HR/EC/ACCT/TS) · condition-monitoring disambiguation · famous TS name markers · plain-timestamp boost lock · orchestrator metadata preservation · 10k findings cap.

Round 3 (5 capability probes, `modeled_after="agent_contract"`/`"declarative_gates"`): agent-checklist derivation (failed gate → `satisfied=false` item, critical finding → item, workflow items track corresponding gates) · report-contract export (`/contract/{industry}` + embedded `report_json_schema`) · `/verify` truthful report (0 rejected) · `/verify` lying report (leakage lie rejected with evidence; no-rows → all unverifiable) · evidence capture redacting PHI-like values (+ GateSpec scope resolution). Checklist structural invariants (unique ids, failed-gate coverage, prompt-section mirroring) are additionally asserted on **every** payload of all 27 edge datasets via `assert_payload_sane`.

Round 5 (13 real-data-fix probes, `modeled_after="real_data_fix"`): Bank-Marketing target disambiguation (`y` over feature-named `default`) · Absenteeism `'Hit target'` rejection (skew-hours outcome resolved) · resolved-target end-to-end flow + explicit-metadata override · sota screens consuming the resolved target (+ deprecated tag fallback for hand-built profiles) · `coerce_numeric_values` + fail-loud policy on CKD-style ages · 30k-row chronological strided-sampling probe (head slice saw zero positives; strided sample fires the true 2% imbalance) · Diabetes-130-style sentinel screen with `' ?'` normalization + n<25 guard · BOM column-name hygiene · pm2.5/PM2_5/Pm25 canonical-token consistency across router/profiler/domain regex · sunspots `YYYY-MM` + Beijing composite date-part axis · low-evidence directive on an Adult-like anonymous schema (and its absence on high-evidence data) · USAID-SCMS shipment hijack guard (weak-SC dampen unit test, structural-GL immunity, Olist-style e-commerce non-regression).

**Routing accuracy 1.0 · edge-condition/flaw recall 1.0** (60/60 verified; sub-domain figure reflects well-formedness — see gaps). *(Round 2 reported "40 datasets" while its own list held 42 entries; the ledger now reports the actual list length.)*

## Verification protocol results

1. Scoped suite (domain agents mid-edit, full suite forbidden): **97 passed** — `tests/test_swarm_core.py` (84: 71 pre-existing + 13 Round-5) + `services/router_service` (7) + `services/orchestrator_service` (3). Zero regressions in the pre-existing 71.
2. New Round 5 tests: **13 passed** (~90 new assertions).
3. Frozen sota routing files re-run after the router change: `test_sota_timeseries_supply_chain_30.py` + `test_sota_accounting_healthcare_30.py` → **62 passed**.
4. `benchmark/results/core.json` totals updated: datasets 60 · assertions 456 · passed 84 · xfail 0; `python benchmark\run_benchmark.py` (aggregation only — the `--check` gate is the aggregator's to re-run when the swarm is quiet).
5. Spec: `docs/swarm/declarative_gates_spec.md` (A2 migration plan, phases 0–5).

## Remaining gaps

- Sub-domain accuracy is not meaningful for degenerate inputs (GENERAL → `general_tabular_eda` by design); reported 1.0 = well-formedness.
- Lone-comma EU values (`42,50`) still parse as thousands to remain consistent with banking's parser; only both-separator strings use last-separator-wins.
- Dropped non-dict rows stay silent (roadmap); the 10k findings cap is noted in metadata but non-dict drops are not counted.
- Extreme-magnitude correlations are suppressed (None) rather than computed with scaled algorithms.
- `'y'/'n'/'t'/'f'` strings classify as categorical (backward-compatible choice).
- AUROC/imbalance screens are row-guarded; small-sample callers cannot yet opt into stricter screening (see recommendations).
- **`/verify` recomputes only a small deterministic metric registry** (row/class counts, means, null ratios, distributions); model-class metrics (AUC, Brier, …) are honestly `unverifiable` until the sandboxed execution-verification service exists (research R3).
- **`/verify` trusts the submitted sample_rows** — no dataset-fingerprint binding yet between an orchestration and the report verified against it.
- **Checklist pre-satisfaction uses a heuristic workflow→gate topic regex map**; domain edits to workflow/gate wording can change which items are pre-satisfied (structural invariants are test-locked; satisfaction values intentionally are not).
- **Evidence rows are landed but unwired**: no domain gate populates `GateCheckResult.evidence` with offender rows yet (A2 phases 2–3).
- **Round 5 — resolved_target is a heuristic**: `status`/`class` candidate-name tokens can resolve feature-ish status columns when no stronger candidate exists; it is advisory metadata (the full ranked candidate list with per-candidate evidence is published alongside). Sparse-count evidence admits count outcomes like `'Absenteeism time in hours'` but cannot semantically distinguish every count feature from a count target by values alone.
- **Round 5 — `?` deliberately stays a non-null string value** (dtype/null_ratio semantics unchanged for backward compatibility), so the new sentinel screen is the only core signal for `?`-coded missingness, and it only sees submitted sample rows (profile-only calls without rows cannot detect sentinels).
- **Round 5 — strided sampling is a ceiling, not a target**: datasets barely over the cap yield a ceil-stride subsample (10,050 rows → 5,025 rows at stride 2), trading sample size for full-range coverage.
- **Round 5 — BOM-stripped display names are invisible to raw `row.get(col.name)` consumers** when the caller's rows still carry the BOM'd key (same pre-existing limitation as non-string dict keys).

## SOTA recommendations

- Expose the CORE_* screen guards via orchestrator metadata so callers can request stricter small-sample screening.
- Promote the AUROC leakage finding to a typed blocker `GateCheckResult` with structured evidence once domains consume gates uniformly.
- Wire `capture_evidence_rows` into the 3–4 highest-value gates per domain per the A2 phase-2 pilot (accounting + healthcare first, `redact_evidence=True` throughout healthcare).
- Bind a dataset fingerprint (name + column-set hash) into orchestration responses and `/verify` requests so reports reference the exact payload they were compiled from.
- Expose `agent_checklist` + `/verify` outcomes to the benchmark aggregator so downstream-agent compliance becomes a regression-gated artifact.
- Randomized fuzz smoke tests in CI; per-column tokenizer caching across the 7 scorers; per-archetype router-score regression fixtures.
- **Round 5**: re-run the 28 real-data validation datasets — Bank Marketing should now measure ≈11.3% imbalance via strided sampling, Diabetes-130 `weight` should fire the sentinel screen, Beijing PM2.5 columns should be audited under their canonical token, USAID SCMS should route supply_chain, and the CKD age>89 screen should fire once healthcare wires `coerce_numeric_values`.

## Round 1+2+5 ledger

### Round 2 — implemented change requests

| # | Request | Where | Status |
|---|---|---|---|
| P0-1 | Single-feature rank AUROC leakage screen (Mann-Whitney U, tie-aware): fires **critical** `core_stat_target_leakage_auroc` only at n≥30, both classes ≥5, ≥3 distinct values, \|AUROC−0.5\|>0.45 | `sota_stats.py` | **Implemented** (200-row leaky fires at AUROC 1.0; clean + 20-row stay silent) |
| P0-2 | Universal findings: class imbalance (<5% minority, n≥40), zero-inflation (>60% zeros, n≥25), missing-value (>20% nulls, n≥25, info/warning tiered at 50%), exact duplicates (>2%, n≥25, all-constant exempt) — distinct `core_stat_*` ids | `sota_stats.py` | **Implemented** (guards keep 4–20-row domain fixtures untouched) |
| P0-3 | Target tokens: certification_passed, course_completed, DEATH_EVENT, censored_flag, attrition_label | `profiler.py` | **Implemented** |
| P0-4 | Router keywords (word-boundary anchored): HR gig/contractor/hourly_rate/layoff/worker_id; TS m5/rossmann/favorita/pjm/airline_passengers/sunspots/pm25/wikipedia/exchange_rate; EC churn/cohort/nps/user_agent; ACCT sox/icfr/mus/sampling_interval/journal_entry_id; SC bearing/vibration/rpm/dwell/reefer/demurrage | `classifier.py` | **Implemented** |
| P0-5 | Profiler: hour/minute temporal tokens; quarterly "2024Q1" strings temporal (test-locked); journal_entry_id/control_id/sample_item_id/close_task_id identifier tokens; **loan_amnt monetary fix**; **target columns never also temporal** | `profiler.py` | **Implemented** |
| P0-6 | parse_dirty_numeric: **R$** prefix/suffix, ISO currency codes (whitelisted), EU decimal-comma via last-separator-wins; US behavior unchanged | `profiler.py` | **Implemented** |
| P0-7 | DomainFinding.severity Literal + `"info"` | `models.py` | **Implemented** |
| P0-8 | GateCheckResult optional typed `evidence: dict[str, Any] \| None` | `models.py` | **Implemented** |
| P0-9 | Orchestrator preserves request `metadata` when a pre-built profile is passed (merged, profile wins conflicts) | `orchestrator.py` | **Implemented** |
| P2-10 | `MAX_FINDING_ROWS = 10_000` cap on rows consumed by findings/gates; truncation noted in profile metadata; `row_count` stays truthful | `orchestrator.py` | **Implemented** |
| P2-11 | Condition-monitoring columns count as supply-chain ops evidence; plain `timestamp` alone never triggers the dedicated-TS boost | `classifier.py` | **Implemented** (regression-locked) |
| P3 | Roadmap of deferred per-domain work | `docs/swarm/SOTA_ROADMAP.md` | **Written** |

### Bug-fix history

Round 1 (9 bug fixes): non-string dict-key crash; numpy/Decimal scalar parsing; ±1e300 OverflowError in `_pearson_corr`/skew; acronym-substring combo false positives (`oee`⊂`emploee_id` etc.); bare-`oee` rate tag; `sample_rows` alias ignored; junk sample-row crash; alias-aware 400 guard; null-metadata 422s.

Round 2 (9 more): all P0/P2 items in the table above.

Round 3: no pre-existing bugs fixed (capability additions only); one self-introduced bug fixed before landing (`_jsonable` string truncation bypass in `gate_spec.py`).

Round 5 (10 real-data bugs): target hijack (resolver + metadata, P0-4); silent gate-skip on dirty inputs (helper + fail-loud policy, P0-3); head-slice sampling bias (strided selection, P1-5); sentinel-string blindness (universal screen, P1-6); BOM column-name pollution (P1-6); cross-layer token disagreement (shared canonical tokenizer, P1-7); YYYY-M(M)/composite-date-part temporal gaps (P1-8); silent zero-signal fallback (low-evidence directive, P2); accounting vendor-token hijack of shipment data (router guard, P2). The accounting voucher-span OOM (P0-1) was fixed by the integrator.

Full machine-readable ledger: `benchmark/results/core.json` → `bugs_fixed` (27 entries across Rounds 1/2/5).
