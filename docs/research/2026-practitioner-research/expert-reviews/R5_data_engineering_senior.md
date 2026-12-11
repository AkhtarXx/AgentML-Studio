# VERDICT SHEET — EXPERT 5: Data Engineering Senior
**Persona:** Senior data engineer (8 years), built and maintained pipelines at a retailer with 500+ dbt models. Lives in the "you can only write tests for problems you already know about" reality. Champions zero-config determinism over Yet Another YAML Framework.
**Session:** ses_d9b4359a2ffegP2AW2YYTI7Hjm · **Date:** 2026-12-11
**Inputs reviewed:** Reports 03, 02, 07, 05; code verified: `studio/datalake.py` (`_store_version` L958, `run_harness` L879, `verify_data_integrity` L1511, `ingest_scan` L790, `save_version` L1346), `lineage.py` (full hash chain + sidecar witness + `gate_diff`/`findings_diff`), `executor.py` (apply → before/after harness → diffs → guard → lineage), `prep_session.py` (B1/B2/B3 + `suggest()`'s 10 signal→action mappings), `data_quality.py` (`compare_versions` + `DriftPolicy`), all 30 actions in `actions/`, the CLI's 35 subcommands, `monitor.py`, `shift.py`, `relational.py`, `warehouse_catalog.py`, and the 7 domain harnesses (54 literal gate IDs; accounting harness's `_layered_duplicate_scan`).

**Structural fact that shapes most verdicts:** `_store_version` already runs the FULL harness + ingest scan on every new version and caches it — but `compare_versions` (the drift/contract engine) is **never auto-run on ingest/save**. It's a manual `studio drift --reference-version N` invocation. Most "gaps" below are wiring, not engines.

---

## 1. Schema/contract gates on ingestion (the "30% of monthly partner files" case)

- **VERDICT:** ALREADY HAVE (engine) — IMPLEMENT NOW (wiring delta)
- **WHY:** `studio/data_quality.py::compare_versions` already implements column presence (`missing_column`, blocker), type stability (`type`, blocker), rename aliases (`ambiguous_alias`, blocker), role/unit drift, missingness delta, quantile-CDF and category-distribution drift — and it runs zero-config (`_cmd_drift` CLI L575 defaults `DriftPolicy.model_validate({})` = all reference columns required, thresholds 0.15/0.25). What's missing for F16's "30% of the time something small is different": it never fires automatically — `_store_version`/`save_version` run the harness but not the version-to-version contract, and `warehouse-sync --watch` (the recurring-refresh path) doesn't either (verified: no `compare_versions` reference in `warehouse*`). Also missing: PK continuity — no uniqueness gate exists anywhere (grep for pk/unique gates: only prose advice in ecommerce/orchestrator checklists).
- **DELTA:** call `compare_versions(v_prev → v_new)` inside `save_version`'s `_store_version` path with default policy; add a `pk_uniqueness` check keyed on identifier-tagged/entity-role columns (profiler already tags `identifier`; `core_stat_entity_panel_split_risk` already finds entity columns); surface as findings on the ingest receipt.
- **EFFORT:** S (wiring) / M (with PK check)
- **RISK:** Real. A renamed partner column with no declared alias fires `missing_column` blocker on ~every third delivery (F16's exact rate) — auto-blocking would be alert fatigue of the F24 kind. Default to warning severity on the auto path; blocker only when the operator pinned a policy.
- **ACCEPTANCE TEST:** Ingest `partner_v1`; register `partner_v2` with one renamed column, one type change, and a duplicated PK value. The ingest receipt lists all three with evidence, no policy file passed. Negative: `v2` with only an added column → `new_column` info (already the behavior in `compare_versions` L135), nothing blocks.

## 2. Metric/definition registry with versioned owners (the "net sales ×6" case)

- **VERDICT:** IMPLEMENT NEXT — as run-pinned receipts, NOT a declarative registry
- **WHY:** Evidence is top-tier (03 F1 "net sales defined six different ways," F2's three correct revenues, F3's YoY definition-era mixing), and nothing exists (grep for `metric_registry|metric_id|definition_version|definition_fingerprint` across studio/services/libs returns nothing; the only trace is the note-only metric-ambiguity advisory in `prep_session._metric_candidate_columns`). But the same evidence warns the declarative form fails: 03 F1 quotes the community pushback "defining metrics in SQL and YAML… is not a scalable approach," and 07 F17/F16 document that config burden is what killed GE adoption. The zero-config version: every certified run *records* `{metric_id, definition_hash, as_of, data_hash}` (what was actually computed) rather than demanding upfront YAML — which `content_hash` and the verify-replay pattern already make cheap.
- **EFFORT:** M (receipt pinning) → L (full owner/versioned registry)
- **RISK:** Not alert fatigue — graveyard risk. 03 F25 ("In all cases, it got zero usage"; Collibra "a complete failure") is the failure mode of a registry nobody populates. Owner fields can't be derived; keep them nullable, generate the rest.
- **ACCEPTANCE TEST:** Certify a revenue report on v3 (receipt cites definition hash + data hash). When v4 renames `net_sales` → `net_sales_ex_returns`, re-running the YoY answer flags "two definition eras in one window" (mismatched definition hashes), deterministically, with no registry file.

## 3. Golden-run comparison primitive (replaces screenshot QA)

- **VERDICT:** IMPLEMENT NOW (generalize an existing, proven pattern)
- **WHY:** 03 F7 documents hand screenshot-diffing as the sanctioned QA at a multi-billion-dollar company, and F4 quantifies reconciliation at ">50% of my time for a month." The codebase already has the pattern three times: `relational.verify_relational_features` (rebuild + `canonical_json` byte-compare against the saved artifact), `json_projection.verify_projection`, and `monitor.monitor_model` (replays a fitted model on a later version, PSI + calibration delta + `compare_versions`). None is generalized to certified *analytic outputs* (aggregates/reports/charts), and none auto-triggers on data-version change — `monitor` requires an explicit `--candidate-version`.
- **EFFORT:** M
- **RISK:** Low fatigue if scoped to *certified* outputs only. A golden run on genuinely new data SHOULD differ — the diff is the deliverable, not a failure; frame as explained-diff. Don't auto-block on golden mismatch.
- **ACCEPTANCE TEST:** Register a certified aggregate as a golden output keyed to v3 (`output_hash` stored, mirroring `relational.py` L154). Save v4 with injected duplicate rows. Auto re-run on version change reports "row count doubled + `core_stat_duplicate_rows` newly present" without any manual comparison step — the anti-screenshot demo from F7.

## 4. Run-generated documentation as a first-class artifact

- **VERDICT:** IMPLEMENT NOW (S-effort assembly; ~70% of raw material exists)
- **WHY:** The catalogs-failed evidence (03 F25: zero usage, stale Excel dictionaries) plus 05 F9 ("Most streams aren't well documented" — the single most-quoted Microsoft pain) and 07 F19 (Datasheets' auto-generation implication) all point the same direction, and the lake already records everything a run card needs: `DataDictionary` per version (auto, with sentinel/ingest-scan domain notes), lineage entries with params + `gate_diff`/`findings_diff` + emitted code + content hashes, harness snapshots, and ODCS/OpenLineage exports (`exporters.py`, stdlib-only, "no pyyaml" — the no-config ethos is already in the code). The gap is assembly: these are scattered sidecar JSONs; there's no single per-version document artifact a human/agent reads.
- **EFFORT:** S–M
- **RISK:** None operationally (no gating). Only risk is hand-editing reintroducing staleness — keep it generate-only.
- **ACCEPTANCE TEST:** After any `save_version`, a run card (markdown + JSON) exists listing data hash, gates passed/failed, findings, actions applied with params, drift-vs-previous summary, split lineage — produced with zero operator input; exposed via `dict`/MCP `get_dictionary` surface that already exists.

## 5. Deterministic "why did the number change" reports

- **VERDICT:** IMPLEMENT NOW — highest leverage on the list
- **WHY:** 03 F21 names this literally ("constant questions about why dashboard numbers change day to day" drowning a solo analyst) and 05 F1/F12 (Kandel; analysts oscillating between exploration and wrangling) support it. Every ingredient is verified in code: `shift.compare` (schema deltas, per-feature drift, unseen categories, duplicate-with-conflicting-labels, adversarial AUC, verdict + notes — zero-config, already an MCP tool), `compare_versions` per-column evidence (CDF distance, category share deltas, counts), and lineage `gate_diff`/`findings_diff`. What doesn't exist is the assembly: nothing takes (v_a, v_b, metric) and emits a column-attributed movement explanation. The $1.2T-style case (03 F8) is caught by the CDF check *if* someone runs drift — which is exactly the manual step this deletes.
- **EFFORT:** M (composition, no new detection logic)
- **RISK:** Over-claiming causality. Keep it deterministic facts only — "these columns' distributions moved, these findings appeared" — never "because." F28 (AI "optimized for producing a convincing visualization") is the warning about narrating beyond evidence.
- **ACCEPTANCE TEST:** Two versions where one numeric column was sentinel-inflated between v3 and v4: `why-changed v3 v4` outputs the offending column, its CDF delta, the new sentinel finding, row-count delta, and gate flips — no LLM, no config, deterministic byte-identical output on re-run.

## 6. Excel-first ingestion as a market wedge

- **VERDICT:** IMPLEMENT NOW — the only candidate with literally zero existing coverage
- **WHY:** 03 F17 quantifies it precisely ("someone manually exports from SAP, pastes it into Excel… That is the entire stack"; "60 to 100 hours a month conservatively"), F18 (40-sheet workbook) and F19 (zero SQL stakeholders) confirm the persona, and this persona is invisible to dbt/GE vendors — no tooling competition at all. Code check: the loader (`libs/harness_core/tabular_io._open_maybe_zip`) accepts csv/tsv/txt/data plus nested zips; grep for `xlsx|openpyxl|read_excel` in `studio/` returns nothing (pandas `read_excel` exists only in `benchmark/kaggle/` scripts). Meanwhile the 30 actions are a suspiciously exact fit for spreadsheet chaos — `parse_dirty_numeric` handles `$1,200`/`(500)`/`50%`, `parse_dates` the mixed DD/MM case from 03 F10.
- **EFFORT:** M (xlsx = zip of XML; a stdlib `zipfile`+`ElementTree` reader is feasible but has real edge cases: date serials, merged cells, sheet→dataset naming)
- **RISK:** Not alert fatigue — engineering: stdlib purity (exporters.py's "no pyyaml" stance suggests the project cares), and multi-sheet→dataset mapping needs a naming convention. F18's 40-sheet workbook means ingest must handle sheet sprawl gracefully.
- **ACCEPTANCE TEST:** `studio ingest --file ledger.xlsx` → each sheet lands as a versioned dataset, harness runs automatically (already the `_store_version` behavior), and the dirty-numeric/duplicate suggestions fire on a currency-formatted column — end-to-end with no CSV conversion step.

## 7. Join-cardinality contracts

- **VERDICT:** IMPLEMENT NEXT (extend the existing advisory; reject the declarative contract form)
- **WHY:** The r/SQL perennial is real (03 F13, a decade of the same question; F11's "fields causing duplicate of a key column after a lot of joins"; F12's ~5% engine-level row inflation). Partial coverage exists: `reshape.groupby_aggregate` attaches a fan-out advisory when the group key is near-unique (≥90% of rows, `row_count_before_after`), and `core_stat_duplicate_rows` catches exact dupes every run. But there is no declared-cardinality gate: `RelationalPlan` has keys/event_time/max_age and no cardinality field; `compare_versions` has no row-ratio check; and there is no join/merge *action* at all in the 30 (joins happen via `relate`/`sql`). A "declare expected cardinality" contract is YAML-shaped — the GE evidence (03 F23: "Every team I've talked to ended up writing their own library") says don't.
- **EFFORT:** M
- **RISK:** False positives by design — fan-out is *legitimate* in most 1:N joins; that's what joins are. Only a *violated declared uniqueness* should gate; inferred fan-out stays advisory (the current, correct pattern).
- **ACCEPTANCE TEST:** A `relate`/groupby whose key was unique in the reference version but fans out 2× in the candidate fails a `cardinality` check with group-count-vs-row evidence; the same fan-out without a previously-unique key produces only the existing advisory note. No contract file anywhere.

## 8. Threshold-aware gate modes

- **VERDICT:** ALREADY HAVE (relative thresholds) — REJECT the per-client config-surface interpretation
- **WHY:** The complaint (03 F27: "absolute checks are unhelpful… the threshold might be slightly different per client") is already answered architecturally: `compare_versions` thresholds are deltas **relative to the reference version** (missing_delta 0.15, distribution_distance 0.25), not absolutes — the baseline is "last accepted version," which is the per-client threshold done zero-config. `monitor` likewise takes `drift_threshold`/`calibration_delta` per call. The "modes" ask as a *configuration surface* (per-client threshold tables) is precisely the GE/dbt config sprawl that 03 F23/F24 and 07 F17 ("the more alerts you have, the less action you will take") say kills adoption — reject per rule 3. The legitimate delta is magnitude-derived severity tiers (info/warning/blocker by drift distance) with zero inputs, folded into candidate #1's auto-drift.
- **EFFORT:** S (tiers only, if done without config)
- **RISK:** Config version = alert-fatigue treadmill (F24: "hundreds of alerts" on 2,900 models). Tier version: tuned too tight → noise; ship conservative defaults.
- **ACCEPTANCE TEST:** The same drift event fires warning at CDF distance 0.3 and blocker at 0.6 under tiering, with no flags or files; the run card records which tier and why.

## 9. Duplicate-payment layered scan as a PRE-INTEGRATION demo

- **VERDICT:** ALREADY HAVE (at `services/accounting_harness/harness.py::_layered_duplicate_scan`, gate `duplicate_invoice_or_payment`) + S-effort demo packaging
- **WHY:** The exact engine the candidate describes exists and is tested: exact layer on (vendor, abs(amount)); fuzzy layer = normalized-Levenshtein ≤1 on invoice number, ±3% amount, 30-day window; credit-memo reversal pairs correctly excluded (harness.py L1206ff, L1903ff), with `tests/test_swarm_accounting.py` test_16 proving the OCR-variant catch (INV-6612O vs INV-66120, $14,538 exposure) *and* the negative controls. The delta: it currently fires only through accounting-harness routing with `find_cols` vendor/amount detection — not runnable as a standalone pre-integration check on a raw AP extract. Note the *generic* fuzzy-entity case from F11 ("John Smith" vs "Jonathan Smith") is NOT covered: `dedupe_rows` is exact-only, and auto-applying fuzzy entity dedupe is dangerous.
- **EFFORT:** S (packaging/entry-point); generic fuzzy entity action = DEFER
- **RISK:** Fuzzy false positives destroy legitimate distinct rows — the existing negative controls are the right discipline; any generic fuzzy *action* must stay suggestion-only.
- **ACCEPTANCE TEST:** `studio check --dupes` (or a prep recipe) on a raw AP CSV with an INV-100/INV-100O pair flags one cluster with exposure — identical output to full harness routing; amount-only and date-window-only controls stay unmatched (mirroring the existing test).

## 10. Sentinel-value/range gates on ingestion (the $1.2T / 999.99 case)

- **VERDICT:** ALREADY HAVE (partial) + IMPLEMENT NOW delta
- **WHY:** 03 F8 is the single best horror story in the research (119-upvote comment: $1.2T revenue, "planning software defaulted missing prices to 999.99" — discovery via overnight forensics). Existing coverage is partial: `core_stat_sentinel_string_columns` runs at ingest via `_store_version→_orchestrate` but detects STRING sentinels only (`?, na, n/a, none, null, -` at >20% share, sota_stats L46/L982ff) — 999.99 is a float and sails through; `sentinel_to_null` handles numeric sentinels but requires an operator-supplied list; range gates are domain-routed only (healthcare vitals, supply-chain negative inventory, accounting sign conventions), so a generic CSV with a defaulted price column gets nothing at ingest.
- **DELTA:** (a) extend the sentinel screen to numeric dominant-value concentration (modal value share on numeric/monetary-tagged columns — the profiler already tags `monetary`); (b) spike-vs-reference magnitude check, which is free once #1's auto-drift runs (the CDF check catches $1.2T trivially).
- **EFFORT:** S
- **RISK:** Legitimate dominant values — a status-code column that's 90% "1" is fine. Constrain to numeric/monetary dtypes, exclude identifier/categorical, warning severity first.
- **ACCEPTANCE TEST:** Ingest a CSV whose `price` column is 40% `999.99` → numeric-sentinel finding appears on the ingest receipt (dominant-value rule); save a version where revenue max jumps 250× vs v_prev → spike finding on auto-drift. Negative: a categorical column with 90% single value is not flagged.

## 11. "Explained metric movement" as the ad-hoc-request killer

- **VERDICT:** IMPLEMENT NEXT (it's the productization composed of #5 + minimal #2 + #3)
- **WHY:** The demand is the most quantified in report 03 — F21 (drowning in ad-hoc; the why-did-it-change triage IS the category) and F20 (the same urgent request two weeks later → "answer once, replay forever"), plus 07 F29 ("business context does not live in a schema"). The deterministic diff engine is #5 (implement now); this candidate is the layer above: pin a certified answer's {definition, data version, receipt} (needs #2's minimal pinning), re-run on the new as-of, and emit the movement explanation + receipt delta. The replay primitive already exists in pattern form (`verify_relational_features`-style re-materialization; `verify --claims` already verifies claims against the harness, verified at CLI L1107/MCP L425). It can't ship before #5; it shouldn't wait for full #2.
- **EFFORT:** M (after #5)
- **RISK:** The narrative layer drifting into F28 territory — "plausible output, not verified calculation." Every sentence in the explanation must trace to a deterministic diff artifact; the moment the movement story is LLM-generated, the value inverts.
- **ACCEPTANCE TEST:** An analyst answers "why did churn drop in March?" on v3; when re-asked on v4, the certified answer re-runs in seconds, emits a new receipt plus a delta vs the old receipt (data-version diff + findings diff), and the YoY mixing check from #2 flags any definition-era mismatch.

---

# Top 3 picks (evidence × simplicity × data-team impact)

1. **#5 — Deterministic "why did the number change" report.** Strongest directly-quoted demand in all four reports (F21, F4, F1) × near-zero new detection logic (assembles `shift.compare` + `compare_versions` + lineage diffs, all verified in code) × kills the single largest ad-hoc category. It's also the natural user-facing face of everything else below.

2. **#1 + #10 bundled — Auto-run the drift/contract engine on every `save_version`, plus the numeric-sentinel screen.** Evidence: F16's "~30% of monthly files," F15's silent-for-months column drop, F8's $1.2T — all caught-or-cheaply-caught by an engine that already exists and already runs zero-config; the work is S-sized wiring plus one screen extension inside a code path (`_store_version`) that already runs the harness on every ingest. One caution: default the auto-path to warning severity or F24-style alert fatigue eats the value; PK continuity is the only genuinely new check.

3. **#6 — Excel-first ingestion.** Not the cheapest (M, and the stdlib-only xlsx reader has real edge cases), but it's the only candidate where the codebase has literally nothing (verified: csv/tsv/zip only) against the most quantified market evidence in the set — F17's 60–100 manual hours/month at a company whose "entire stack" is Excel, a persona GE/dbt never reach. It's the wedge that makes items 1–2 matter to a customer who will otherwise never see them.

**Cheapest honorable mention:** #4 (run cards) — S-effort assembly of data the lake already records, and the only catalog-style feature the evidence says survives (documentation-as-byproduct, 03 F25). Ship it alongside #5 since it's the same emission path.
