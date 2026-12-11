# VERDICT SHEET — EXPERT 2: MLOps Principal
**Persona:** Principal MLOps engineer who has run ML platforms at two Fortune-500 companies. Allergic to enterprise bloat; champions default-on, zero-config features.
**Session:** ses_d9b4359c8ffeQHCHuoBUCQtGqW · **Date:** 2026-12-11
**Inputs reviewed:** Reports 12, 13, 17, 05; code verified: `studio/datalake.py`, `studio/lineage.py`, `studio/monitor.py`, `studio/trainer.py`, `studio/workflow.py`, `studio/data_quality.py`, `studio/cli.py`, `studio/actions/domain.py`.

**Code reality-check summary** (verified, cited as `file:line`):
- **datalake.py**: versioned CSVs + sqlite registry (`datasets/versions/runs`), full harness auto-run + cache seed on every ingest/`save_version` with engine-fingerprint invalidation (`run_harness` :879–954, `_store_version` :958–1046), tamper-evident lineage chain with witness sidecar (`append_lineage` :1468, `verify_data_integrity` :1511), auto data dictionary (:1398–1464).
- **lineage.py**: sha256 hash chain (`content_hash` :199, `build_entry_hash` :228, `verify_chain` :276, `append_chained` :448) **plus ready-made `gate_diff`/`findings_diff`** (:527, :564).
- **monitor.py** (70 lines): PSI prediction drift + ECE calibration drift + outcome metrics + `compare_versions` data drift — but only reachable via explicit `studio monitor --manifest --training-run --version`.
- **trainer.py**: `verify_training_run` (:485) re-fits the model and asserts prediction hash, array equality, and exact score match — true bit-level replay. Model selection is validation-only; the outer test set is sealed.
- **data_quality.py**: `compare_versions` (:48) checks missing-column/type (blocker), missingness delta, quantile-CDF and category-distribution drift, with defaults (0.15/0.25) — but requires an explicit call and reference version.
- **workflow.py**: typed steps with `max_steps=8`/seconds budget, per-attempt hash chain, `grade_workflow` independent re-verification and `silent_failure` detection.
- **actions/domain.py**: `quarantine_pii` = mask or HMAC-SHA256 keyed by an operator-held secret (env/lake-file/explicit channel; model-supplied salts rejected, :48–65).
- **Gates**: 34 unique domain `gate_id`s across 7 harnesses, 112 literal gate definitions, ~6–9 per harness plus `core_stat` screens — the "~90" platform claim counts catalog multiplicity, not 90 distinct ids.
- **CLI surface**: ~38 subcommands; **MCP**: 18 tools incl. `verify_report`, `compare_versions`, `run_harness`.
- **No ML-Test-Score aggregation exists anywhere** (grep-verified), and `compare_versions`/`monitor_model` are **never auto-invoked** on version save.

---

## 1. Auto-computed "ML Test Score" from the ~90 gates

- **VERDICT:** IMPLEMENT NOW
- **WHY:** Breck et al. (Report 12, F4) is the industry-standard readiness rubric, and even at Google "none of these tests was implemented by more than 80% of teams"; Tecton (F20) found only 9.5% with a full MLOps stack. AgentML already auto-runs the gate catalog on every ingest and caches `gate_results` per (dataset, version) in sqlite (`datalake._store_version`, `runs` table) — the score is a **pure read-and-aggregate function over data the platform already produces**, with zero new infrastructure and zero config (gates run by default today).
- **EFFORT:** S (map gate ids → Breck's Data/Model/Infra/Monitoring categories; join with `verify_training_run` + `monitor_model` results for the Infra/Monitoring categories; one scoring function + CLI/MCP surface).
- **RISK:** Goodharting (teams optimize the score, not the gates); category-mapping disputes. Mitigate by publishing the mapping as a frozen data file and labeling it "ML-Test-Score-equivalent" honestly — the gates don't correspond 1:1 to Breck's 28 tests. Score must be deterministic from the stored run.
- **ACCEPTANCE TEST:** For a dataset with planted gate failures, the score drops and the report names the failing gates; same stored run → identical score across processes (determinism); a fully-passing mature dataset with verified replay + monitor results scores in the ">5 exceptional" band. Mapping table pinned in tests.

## 2. Default-on, zero-config drift monitoring

- **VERDICT:** IMPLEMENT NOW
- **WHY:** Kästner et al. (Report 12, F19, peer-reviewed IST 2025): "<40% of the models in production are being monitored," most common bucket <20%; Anaconda 2022 (F16): only 9% even list drift as a roadblock. The capability **already exists in full** — `monitor.py` (PSI + ECE + outcome metrics) and `data_quality.compare_versions` (schema/missingness/distribution with sane defaults 0.15/0.25) — but both are invoked **only** from explicit CLI/MCP calls; `save_version` re-runs the harness snapshot and stops there. The gap is wiring, not building.
- **EFFORT:** M — on every `save_version`, auto-run `compare_versions(prev → new)` with a default policy derived from the stored profile (no user config), attach the report as a sidecar, and surface flipped checks; where a training report is registered for the dataset, auto-run `monitor_model` against the new version.
- **RISK:** PSI/CDF false alarms on legitimate seasonality or growth → alert fatigue. The existing severity model (blocker/warning/insight/info) is the right containment: emit a *report per version*, not a notification. Do not let defaults become a settings surface — one policy, documented, overridable only by explicit `--policy` (which already exists in the CLI).
- **ACCEPTANCE TEST:** Ingest v1, then register a v2 with a column shifted ~30%: with zero flags or config, the v2 sidecar names that column, its CDF distance, and `data_drift` checks — deterministically (same versions → same report). A pure row-append with stable distributions produces no blocker/warning.

## 3. Calibrated metric/definition registry with restatement lineage

- **VERDICT:** DEFER
- **WHY:** The pain is real and documented (Report 03, F1: "net sales defined like six different ways," three meetings to agree; F3: YoY comparisons silently mixing definition eras), but a metric registry is a **semantic-layer product** (dbt/Cube/Unity territory) requiring a definition DSL, ownership model, and BI integration — none of which AgentML has, and authoring definitions can never be zero-config (rule 3). The closest existing primitive — `warehouse-sync` materializing a named query as a hash-stamped dataset version — already gives you "this number, from this data version" per Report 03's own framing ("SSOT per-metric and per-run," line 89) without inventing a registry.
- **EFFORT:** L (if ever built); S for the interim pattern: document "materialize metric outputs as lake versions" so every number inherits `content_hash` + version + lineage.
- **RISK:** Severe scope creep into a market with entrenched incumbents; a half-built registry becomes another catalog nobody uses (Report 03: "data catalog nobody uses" is a documented query theme).
- **ACCEPTANCE TEST (for the interim pattern):** A metric materialized as a dataset version answers "which definition, which data, when" from the registry tables + `content_hash` — verified via `verify_data_integrity` and the lineage chain with no new surfaces.

## 4. Golden-run comparison primitive (auto-diff certified outputs on every data version change)

- **VERDICT:** IMPLEMENT NOW — it is the *mechanism* for #2 and #13
- **WHY:** Sculley's CACE ("Changing Anything Changes Everything," Report 12, F2) and the Gap anecdote (a model broken 3.5 years, nobody noticed, F8) are exactly what a per-version diff catches. The primitives are **already written and tested** — `lineage.gate_diff`/`findings_diff` (:527/:564), per-version cached harness runs, `content_hash`, `verify_training_run` — but the diffs are computed **only inside the executor on action applies** (`executor.py:205–206`), never across data versions: `save_version` writes a fresh snapshot without diffing it against the previous one.
- **EFFORT:** S–M — in `_store_version`, diff the new harness result against the previous version's cached run (`gate_diff`/`findings_diff` already accept the run dicts), persist as a `version_diff` sidecar, and surface "N gates flipped, M findings added/removed, rows ±X" in the save result.
- **RISK:** Diff noise on legitimately-changed versions (a cleaning action *should* flip findings). Keep it descriptive (severity-ranked report attached to the version), never a gate on save. Memory: read the previous run from the sqlite `runs` cache — it's already there.
- **ACCEPTANCE TEST:** Save a v2 with a planted imbalance: the sidecar lists exactly the gates/findings that flipped between the two stored runs and nothing else; re-running the save reproduces byte-identical diff output; a no-op-change version yields an empty diff.

## 5. Run-generated documentation ("documentation as byproduct")

- **VERDICT:** ALREADY HAVE (at `datalake.py:1398 dictionary()`, `exporters.py:701 export_odcs` / `:845 export_openlineage_assertions`, `executor` emitted code)
- **WHY:** The platform already auto-generates per-column docs from profile + harness domain notes + severity-ranked findings + ingest-scan notes (the exact answer to Report 05 F9: "Most streams aren't well documented"), exports every harness run as an ODCS v3.x contract and OpenLineage dataQualityAssertions facet, and emits reviewable code per lineage entry. Report 03 (line 354) names "auto-generated run documentation" as the only pattern Redditors trust — that pattern is the platform's default output path.
- **DELTA (S):** One bundling view: a per-run doc assembling gates passed, findings, drift, split hashes, training scores, and monitor results into a single human-shareable artifact. Presentation only — every input already exists on disk/sqlite.
- **RISK:** Doc rot is impossible by construction (regenerated from stored runs); only risk is over-rendering (don't hand-maintain anything).
- **ACCEPTANCE TEST:** `studio dict <name>` and `studio export` on the same version agree with the stored snapshot; the bundled run doc regenerates identically from the same stored runs.

## 6. Holdout-access metering + test-set-consulted-N-times flag

- **VERDICT:** IMPLEMENT NOW
- **WHY:** The r/MachineLearning finding ("test set instantly becomes a glorified validation set," Report 02, F32) and Baidu's 200-submission scandal (Report 16, F8: "submission-limit = regularization on the test set") both say the same thing: uncounted test-set access corrupts the estimate. The trainer already structurally prevents *tuning* on test (selection on inner validation only, sealed outer partition, `trainer.py:345–459`), and `verify_training_run` consults the test set by design — but nothing **counts** consultations, and `monitor_model` re-scores outcomes on later versions. A counter is pure evidence, zero config.
- **EFFORT:** S — one sqlite table keyed by `manifest_hash` recording every test-partition scoring event (train final scoring, verify, monitor) with reason tags; surface `test_consultations: N` on every report that touches the sealed partition.
- **RISK:** Must distinguish *verification* consults (legitimate, replayable — Breck Infra-1 "Training is reproducible" wants these) from *selection* consults (the Baidu pathology). A naive count that shames verification would train users to skip `verify` — the exact wrong incentive. Tag reasons; only flag "selection-after-score" patterns.
- **ACCEPTANCE TEST:** Sequence train → verify → monitor → verify: the report shows 4 consults with correct reason tags; a config change followed by re-scoring on the same manifest increments the counter and is visible on the report; the count reproduces exactly on replay of the same sequence.

## 7. Answer receipts on every MCP-produced number

- **VERDICT:** IMPLEMENT NOW
- **WHY:** Report 09 F25 is the platform's defining horror story ("The number goes into the Monday board deck… nobody can reproduce the number or explain it"), F27 prescribes the fix verbatim ("make every number it does produce carry its receipt"), Report 17 F14 shows the verified trust collapse (33% trust / 46% distrust in 2025), and Report 10 F11 shows users "can't tell which number to trust" in incumbent AI-analytics tools. AgentML already has every receipt ingredient — `content_hash`, version pinning, `engine_fingerprint`, and a `verify_report` MCP tool that recomputes claims with tolerance-aware equality — but MCP tool responses don't carry a **uniform receipt envelope**, so an agent's narrated numbers can still float free of their runs.
- **EFFORT:** S–M — standardize `{tool, dataset, version, content_hash, engine_fingerprint, ran_at}` on every MCP response (once per response, not per row); require the `ask` agent to cite run receipts for any quantitative claim (the agent prompt already mandates reporting "test scores with their caveats," `studio/llm/agent.py:26`).
- **RISK:** Envelope bloat on row-heavy responses (cap at one receipt per response); agents parroting receipts without the numbers matching (mitigated — `verify_report` remains the enforcement backstop, and it's already exposed over MCP).
- **ACCEPTANCE TEST:** Every one of the 18 MCP tools returns the envelope on sample data; an `ask` answer citing "churn = 4.2%" carries a receipt whose recomputation via `verify_report` reproduces the number; a fabricated receipt is rejected by verification.

## 8. Attempt budgets for benchmark runs (Baidu rule)

- **VERDICT:** DEFER (subsumed by #6 user-side; benchmark-side cap is internal hygiene, not a product feature)
- **WHY:** Report 16 F8's implication is explicitly about AgentML's *own* 213-dataset benchmark suite, and the trainer's validation-only selection already prevents best-of-N-on-test inside the product. The user-facing value of the Baidu rule is delivered by #6's consultation counter; the remaining work is an attempts cap in `benchmark/kaggle/mle_*.py`, which protects the platform's "evidence-based MLOps" credibility but ships nothing to users.
- **EFFORT:** S (benchmark-side, when the suite is next touched).
- **RISK:** None user-facing. Internally: an overly strict cap could hide legitimate flakiness debugging — record attempts, don't silently forbid them.
- **ACCEPTANCE TEST (when done):** A benchmark run that exceeds the per-dataset attempt budget is marked "tuned-on-test" in its results record; the flag appears in the benchmark report.

## 9. Pipeline-order audit: flag fit-on-full-data statically

- **VERDICT:** ALREADY HAVE (structurally, at `trainer.py:327–342 _fit_model/_fit_encoder`, `verification.py:421–464 split_procedure` with `fit_on_train_only`, `executor` guarded pipeline)
- **WHY:** The exact failure from Report 06 F12 — scikit-learn's `SelectKBest` on full data inflating noise accuracy 0.50→0.76 — is prevented **by construction** in AgentML: imputers are fitted on manifest training rows only, the encoder fits on the inner-training partition (`trainer.py:329`), model selection is validation-only, and `/verify` explicitly rejects `fit_on_train_only: false` split-procedure claims. Report 06 itself concedes the value-based leakage screens catch the residue "deterministically" (single-feature AUROC screens catch the 0.76-vs-0.50 class).
- **DELTA / REJECT note:** A *static AST analyzer* for foreign user-written pipelines would be a linter project with high false-positive rates — and there is deliberately no free-form exec surface to analyze (fixed 30-action catalog). Don't build it; the replay + leakage screens are the platform's answer.
- **RISK:** Only if we strayed into static analysis: FP-prone, unbounded grammar coverage, and it would contradict the guarded-executor architecture.
- **ACCEPTANCE TEST (of what exists):** A `SelectKBest`-style single-predictive-noise-column dataset trips `core_stat_target_leakage_auroc` and is excluded by `leakage_exclusions`; a split-procedure claim without train-only fitting fails `/verify`.

## 10. Experiment provenance: searchable decision history ("why was row X filtered in v3")

- **VERDICT:** IMPLEMENT NEXT
- **WHY:** Kery et al. (Report 05, F11): practitioners "cannot reconstruct how they got a result"; 31/41 data scientists lost work, 7 stopped trusting their own results (Report 13, F7). AgentML's lineage chain records every decision (action_id + params + `content_hash_in/out`, hash-chained, `lineage.py:448`) — so "why was row X filtered in v3" is **replayable today** (re-run the recorded `filter_rows` params on v2) but **not queryable**: there is no row-fate index, and answering requires manual replay. The raw material is complete; the missing piece is a query layer.
- **EFFORT:** M — build a per-dataset row-fate index at `append_lineage` time (row key → present/absent per version + the entry_id and params responsible), keyed by a stable id column or content-order position.
- **RISK:** Row identity is the hard part — datasets without a PK make "row X" ambiguous; forcing users to declare one violates zero-config. Degrade gracefully: index by content-order position + hash when no id column is profiler-detected, and say so in the output. Don't build a UI; a `studio why` CLI/MCP query suffices.
- **ACCEPTANCE TEST:** Apply `filter_rows` dropping known rows; `studio why <dataset> --row <id>` names the version, entry_id, action, and params that removed it; the lineage chain still verifies after index construction; deleting and rebuilding the index from lineage.jsonl reproduces it exactly.

## 11. Label-maturity metadata + maturation windows per harness

- **VERDICT:** IMPLEMENT NEXT (upgrade the existing warning into enforcement)
- **WHY:** The fraud-chargeback case is the strongest measured leakage story in the corpus (Report 11, F8: labels mature at median 7-day delay, 15% never; naive training measured AUC-PR 0.158 vs 0.681→0.941 with 14-day-matured labels — 11.8 points of cost savings lost). The banking harness **already detects the pattern heuristically** — BNK-FIND-15 (`banking_harness/harness.py:3186–3225`) fires on origination-date + observation-window columns and explicitly names "fraud-style labels additionally arrive with chargeback/investigation delay" — but it's a token-matched warning, banking-only, with no `label_available_time` metadata and no enforcement in the trainer.
- **EFFORT:** M — add `label_available_time`/maturation-window handling to `TrainingConfig` + `SplitManifest`, a trainer-side check excluding/flagging rows whose labels cannot have matured as of the split cutoff, and per-harness default windows (fraud/credit first).
- **RISK:** Requires arrival-timestamp data most datasets don't carry — must degrade to the existing warning (like BNK-FIND-15) rather than false-positive blocking; per-harness window defaults must stay provisional-labeled (the codebase already uses the "provisional, confirm profile" pattern for OTIF — reuse it).
- **ACCEPTANCE TEST:** A chargeback-like fixture (labels arrive T+7, 15% never) trained naively flags/blocks; with the maturation window set, the trained baseline's scores match the matured-vintages-only baseline; existing `test_32_label_maturity_recent_vintages` stays green.

## 12. Schema/contract gates on ingestion (column presence, type stability, PK continuity)

- **VERDICT:** IMPLEMENT NOW
- **WHY:** Schema drift is a documented cascade trigger (Report 05, F2: 8/35 analysts hit schema drift; "one table had four conflicting, undocumented job-title columns"), and `compare_versions` **already implements the exact contract checks** — missing_column and type mismatches at blocker severity, alias resolution, missingness, new_column at info (`data_quality.py:93–136`) — but `save_version` performs **no continuity check** against the previous version (it accepts arbitrary rows, `allow_empty=True`). The previous version *is* the contract; enforcing it is default-on by definition.
- **EFFORT:** S–M — on `save_version`, auto-derive the policy from the stored profile and run `compare_versions(prev → new)`; **skip blocker escalation when the save carries action provenance** (executor saves at `executor.py:274` legitimately change schema — that's the product), enforce blockers on raw refreshes (re-ingest, warehouse-sync).
- **RISK:** Legitimate schema evolution (renames, planned column adds) will blocker-fail — that's correct behavior with the existing audited `--force` escape hatch, but the error must name the columns and dtypes. Don't auto-infer aliases to "help" — that silently weakens the contract.
- **ACCEPTANCE TEST:** Save a v2 missing a column → blocked with the named column and remediation; dtype change → blocked with before/after dtypes; identical schema → passes with no warnings; `prep apply drop_columns` → saves fine (provenance-tagged), schema diff recorded as info; all existing executor tests stay green.

## 13. Deterministic "explained metric movement" reports (data-version diff + drift = "why did it change")

- **VERDICT:** IMPLEMENT NEXT (it is the composed output of #2 + #4 + #12)
- **WHY:** The "why did it change" question is the Monte Carlo finding's cost driver (Report 12, F17: 13 hours average per data incident to *identify*) and the Reddit boardroom case ("two numbers didn't match and nobody could say why except 'different SQL'," Report 03, F1). Every input exists deterministically — per-version harness snapshots, `gate_diff`/`findings_diff`, `compare_versions` drift findings, `content_hash` — but no composition produces a single cross-version explanation artifact. Once #2/#4/#12 wire the per-version diffs, this is a rendering job over stored sidecars.
- **EFFORT:** M — a `studio explain --from vN --to vM` composition: row/column deltas, per-column drift distances, flipped gates/findings, and (if a training report is pinned) score movement with the data-side changes that accompanied it.
- **RISK:** Overpromising "explained": the output is diff-shaped attribution ("these columns moved, these gates flipped"), not causation — keep the language honest. Compose from stored reports only; never recompute heuristics inline, or determinism dies.
- **ACCEPTANCE TEST:** Plant a 30% shift in one column between v1/v2: the report names that column, its distance, the flipped gates, and the row delta — byte-identical when regenerated from the same stored sidecars; a version pair with no changes yields an empty explanation.

---

# Top 3 Picks (evidence × simplicity × production impact)

**1. Default-on, zero-config drift monitoring (#2 — absorbing #4 and #12 as its wiring).**
The strongest peer-reviewed evidence in the entire corpus (Kästner, IST 2025: <40% monitored, modal bucket <20%) targets a gap that is *pure wiring* in this codebase: `monitor.py` and `compare_versions` are finished, tested, default-parameterized — and unreachable without explicit flags. Making the previous version the implicit contract on every `save_version` (blockers on raw refreshes, recorded diffs on action saves, golden-run gate-diff as a sidecar) converts three recommendations into one workstream with no new infrastructure and no configuration surface. This is the platonic default-on feature: users get cascade detection (Report 12, F6–F7: 2–3-year delayed manifestations) whether or not they know they need it.

**2. Auto-computed ML Test Score (#1).**
Cheapest feature on the list (S), built entirely over data the platform already computes and caches on every ingest — and no competitor productizes the industry-standard readiness rubric that even Google teams failed at (>80% implementation on no single test). It converts the existing ~34-unique-id gate catalog from a stream of findings into a legible, citable, per-project number with a paydown roadmap, which is simultaneously a production tool (what do I fix next?) and the platform's "evidence-based MLOps" positioning made mechanical. Deterministic by construction; the only real work is the honest mapping table.

**3. Answer receipts on every MCP-produced number (#7).**
The 2025 trust inversion is primary-sourced (Report 17, F14: 33% trust, 46% distrust; top frustrations "almost right" 66% and "debugging AI code takes longer" 45%), and Report 09 F25's board-deck story is what an AI-agent data platform dies of. AgentML is uniquely positioned because the receipts already exist — `content_hash`, version pinning, `engine_fingerprint`, `verify_report` — and only lack a uniform envelope plus agent-side citation discipline. On the verified evidence that observability/evaluation is where budgets are moving (Cleanlab F18: 63% investing, <1/3 satisfied), this is the highest market-pull-per-line-of-code feature available.

**What I'd explicitly not do now:** the metric registry (#3) and the static pipeline-order analyzer (#9's extension) — both add configuration burden or FP-prone surface area the evidence doesn't justify, and the existing hash-stamped, replayable lake already delivers the defensible 80% of both.
