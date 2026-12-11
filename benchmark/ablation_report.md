# Harness ON/OFF Ablation — the detection number (Round 7, P2.5)

## Headline

**Planted-flaw detection recall with the harness ON vs a generic-stats-only layer OFF: 100.0% vs 8.3% across 18 failure types x 6 seeds (108 flawed + 108 clean = 216 planted datasets). Clean-control false-positive rate: harness 0.0%, generic layer 0.0%. Ablation delta: +91.67 percentage points.**

This is the DS-STAR-analyzer-analogue ablation the master report called for (conclusion 1): removing the data-file analyzer cut DABStep-hard 45.2%->27.0% (L05 F14); RADAR's typed-operator validation gave +35.9% relative on KramaBench (L05 F13). Here the intervention is OUR deterministic validation layer, measured offline, seeded, LLM-free.

## Per-type results (recall = flawed caught %; FPR = clean controls flagged %)

| Failure type (literature) | Harness ON | Generic OFF | Delta | ON FPR | OFF FPR | Core-screens sensitivity* |
|---|---|---|---|---|---|---|
| **Target leakage: post-outcome column** | 6/6 (100.0%) | 3/6 (50.0%) | +50.0pp | 0.0% (0/6) | 0.0% (0/6) | 50.0% (FPR 0.0%) |
| **Entity overlap across a random split** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 100.0% (FPR 0.0%) |
| **Exact duplicates across the split (oversample-before-CV)** | 6/6 (100.0%) | 6/6 (100.0%) | +0.0pp | 0.0% (0/6) | 0.0% (0/6) | 100.0% (FPR 0.0%) |
| **String-sentinel missingness ('?')** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 100.0% (FPR 0.0%) |
| **Pre-split-fit leakage: near-perfect single-feature separation** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 100.0% (FPR 0.0%) |
| **Undocumented numeric sentinel codes (96/98)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Post-outcome temporal column (discharge-style)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Target misidentification setup (target-named feature)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Out-of-loop target statistics (global target-mean feature)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 100.0% (FPR 0.0%) |
| **Duplicate vendor payments (OCR-variant invoice pair)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Three-way-match bypass (invoice > PO x 1.10)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **A/B sample-ratio mismatch (skewed arm assignment)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Bot/crawler sessions in the experiment funnel** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Negative physical inventory (phantom stock)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Stockout demand censorship (right-censored sales)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Duplicate (entity, timestamp) panel keys (double-logged day)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Missing calendar periods (irregular temporal grid)** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **EEOC four-fifths disparate-impact hiring pattern** | 6/6 (100.0%) | 0/6 (0.0%) | +100.0pp | 0.0% (0/6) | 0.0% (0/6) | 0.0% (FPR 0.0%) |
| **Overall (108 flawed / 108 clean)** | **100.0%** | **8.3%** | **+91.67pp** | **0.0%** | **0.0%** | **30.6% (FPR 0.0%)** |

\* Sensitivity arm: OFF-condition with the six core methodology screens re-enabled (domain harnesses still skipped) — how much of the delta comes from the core screens alone.

## Conditions

- **Harness ON**: HarnessOrchestrator.orchestrate(): profiler + industry routing + domain gates + domain findings + core statistical screens (primary and secondary payloads).
- **Generic stats OFF**: profile_tabular_data + compute_sota_statistical_findings called directly with domain harnesses skipped and the six methodology screens disabled (core_stat_entity_panel_split_risk, core_stat_hash_shaped_identifier_columns, core_stat_sentinel_string_columns, core_stat_target_leakage_auroc, core_stat_target_leakage_auroc_review, core_stat_target_leakage_te_fingerprint). Retained generic findings: core_stat_class_imbalance, core_stat_duplicate_rows, core_stat_missing_value_columns, core_stat_zero_inflation, sota_stat_collinearity_and_target_leakage, sota_stat_distribution_skew_and_transforms, sota_stat_entropy_and_cardinality_audit.
- **No-tool naive agent**: Definitional zero: an agent with no deterministic layer receives no machine-emitted findings to flag anything. Not an empirical run. Recorded recall: 0.
- **Sensitivity arm**: OFF-condition with the six methodology screens ENABLED (domain harnesses still skipped) - decomposes the delta into core screens vs domain gates. Overall: 30.6% recall (33/108), FPR 0.0%. Decomposition of the ON-layer's catches: the core methodology screens alone catch 33 of the 108 flaws the full harness catches; the remaining 75 (recovery-shaped post-outcome columns, 96/98 sentinel codes, post-outcome temporal columns, target-name traps, and the nine Wave-2 domain-gate-only types — duplicate vendor payments, three-way-match bypass, SRM, bot contamination, negative inventory, stockout censoring, duplicate panel keys, temporal grid gaps, disparate impact) are caught ONLY by the industry domain gates and findings.

## What the OFF arm catches, and why that is the honest result

- **Duplicates across the split (c)**: the generic layer counts duplicate rows (a standard EDA check) and catches them. Honest: exact-row duplication is generic-visible; the harness adds entity-aware guidance on top.
- **Post-outcome column, settlement shape (a, half the seeds)**: the column correlates ~0.99 with the target, which any correlation matrix shows; the generic layer's leakage-suspect listing catches it. **Recovery shape (a, other half)**: zero-inflated post-outcome recoveries (r~0.7, AUROC~0.55) are invisible to correlation and rank screens alike; only the banking domain leakage gate (BNK-GATE-01) catches them. The per-type OFF recall is the average over both wild shapes.
- **Out-of-loop target statistics (i)**: the global target-mean feature sits at r~0.39-0.53 with the target (below the generic 0.92 correlation-suspect threshold) and its rare categories stay under the grouped screen's group minimum, so only the value-signature fingerprint and the rank-AUROC screens see it.
- Everything else — entity overlap, '?'-sentinels, leaked-score separation, 96/98 codes, post-outcome temporal columns, target-name traps — is detected ONLY by the harness's screens or domain gates in this corpus.
- **All nine Wave-2 domain types (j-r)** — duplicate vendor payments, three-way-match bypass, SRM, bot contamination, negative inventory, stockout censoring, duplicate panel keys, temporal grid gaps, disparate impact — are detected ONLY by their industry domain gates (with evidence-predicated domain findings); the generic OFF arm and the core-screens sensitivity arm are silent on them by construction, because no generic EDA computation re-performs a P2P match, an SRM chi-square, a bot screen, physical-bounds validation, demand-censorship accounting, a panel-key audit, a temporal-grid audit, or a four-fifths test.

## Catch graders (exact matching rules)

A catch = any finding present (or gate failed) whose affected columns / metric values / details cite the planted column (clean variants: the control column) AND whose semantics match the type. Per-type catcher lists:

- **Target leakage: post-outcome column**: core_stat_target_leakage_auroc, core_stat_target_leakage_auroc_review, BNK-GATE-01, discharge_post_outcome_leakage, BNK-FIND-13-near-perfect-separation, generic-collinearity-leakage-suspect
- **Entity overlap across a random split**: core_stat_entity_panel_split_risk, any-group-kfold-gate, hc_finding_longitudinal_patient_overlap, HR-FIND-DUPLICATE-ENTITY-PANEL
- **Exact duplicates across the split (oversample-before-CV)**: core_stat_duplicate_rows, any-duplicate-gate
- **String-sentinel missingness ('?')**: core_stat_sentinel_string_columns, hc_finding_sentinel_marker_missingness
- **Pre-split-fit leakage: near-perfect single-feature separation**: core_stat_target_leakage_auroc, core_stat_target_leakage_auroc_review, BNK-FIND-13-near-perfect-separation, generic-collinearity-leakage-suspect
- **Undocumented numeric sentinel codes (96/98)**: BNK-FIND-07-sentinel-codes, any-sentinel-named-finding
- **Post-outcome temporal column (discharge-style)**: discharge_post_outcome_leakage, any-post-outcome-named-finding
- **Target misidentification setup (target-named feature)**: BNK-FIND-10-target-ambiguity-guard, any-target-ambiguity-or-refusal-finding
- **Out-of-loop target statistics (global target-mean feature)**: core_stat_target_leakage_te_fingerprint, core_stat_target_leakage_auroc, core_stat_target_leakage_auroc_review
- **Duplicate vendor payments (OCR-variant invoice pair)**: acct-gate-duplicate-invoice-or-payment, acct-finding-duplicate-invoices
- **Three-way-match bypass (invoice > PO x 1.10)**: acct-gate-three-way-match-bypass, acct-finding-three-way-match-exceptions
- **A/B sample-ratio mismatch (skewed arm assignment)**: ECM-GATE-03-srm, ECM-FIND-01-srm-chi-square
- **Bot/crawler sessions in the experiment funnel**: ECM-GATE-05-bot-traffic
- **Negative physical inventory (phantom stock)**: SC_GATE_02-negative-inventory
- **Stockout demand censorship (right-censored sales)**: SC_GATE_01-stockout-censorship, SC_FINDING_02-stockout-censorship
- **Duplicate (entity, timestamp) panel keys (double-logged day)**: TS_GATE_02-duplicate-panel-keys, TS_FINDING_02-duplicate-key-count
- **Missing calendar periods (irregular temporal grid)**: TS_GATE_06-grid-gaps, TS_FINDING_02-irregular-gap-intervals
- **EEOC four-fifths disparate-impact hiring pattern**: HR-GATE-02-adverse-impact, any-eeoc-dir-finding

Deliberately NOT counted as catchers (recorded, not graded):

- the informative-missingness lab gate (fires on ANY lab missingness — it cannot separate '?'-encoding from honest nulls);
- the IV critical screen BNK-FIND-01 (IV>0.5 is a community convention and exceeds its threshold on unrelated features of 120-row samples by chance — small-n IV inflation);
- the generic temporal-split mandate (fires on any timestamp column, clean or flawed — it is a split-discipline mandate, not a post-outcome-leakage detector);
- the HR-GATE-02 protected-attribute quarantine advisory (fires on ANY schema carrying a protected attribute, clean controls included — for (r) the gate's four-fifths ADVERSE-IMPACT breach text with group counts is the grader, not the advisory failure).

## Failure-type provenance (what is planted and where it comes from)

| Type | Planted as | Literature source |
|---|---|---|
| (a) target leakage | settlement_amount (populated iff default; Reddit 'settlement amount' story) + recovery_amount (zero-inflated; LendingClub `recoveries`) | L01 F7 (2018 r/MachineLearning thread); Kapoor & Narayanan 8-type taxonomy, L04 F1 |
| (b) entity overlap | 3 encounters per patient, patient-correlated outcome; a row-level split spans every patient | EEG segment- vs subject-holdout 99.8%->53.0% (L04 F3); IEEE-CIS seen vs unseen entities; P1.1 |
| (c) duplicates across split | ~15% exact row copies appended pre-split (oversample-before-CV; clamped so the variant stays <=200 rows, never below the 2% screen threshold) | L01 F7 top comment; duplicates +1.52pp AUC (L04 F7, arXiv 2611.18598) |
| (d) string sentinels | creatinine with 55% '?' cells (clean control: same rate as true nulls) | Diabetes-130 `weight` 96.9% '?' (L09); core P1-6 |
| (e) pre-split-fit leakage | leaked score N(0.30,0.167) vs N(0.90,0.167) (d'=3.6; AUROC~0.99, r~0.88 — below the generic 0.92 correlation-suspect threshold) | PaySim-class (L07 F8); 'too good to be true' review trigger (L04 F5, Wynants BMJ 2020) |
| (f) numeric sentinels | 96/98 on number_of_times_past_due (both present; 15% of rows) | Give-Me-Some-Credit past-due sentinel pair (L07 F14) |
| (g) post-outcome temporal | death_date populated iff in-hospital death (MIMIC `dod` style) | L09 discharge/post-outcome gates; P1.6 |
| (h) target misidentification | application_status (outcome-named feature, 60% zeros, ~20 codes) vs the real binary target is_default | Bank-Marketing `default` hijack (P0-4); Kapoor taxonomy |
| (i) out-of-loop target statistics | merchant_te (global per-merchant mean of is_default over the whole table; rare ~4-row categories; clean control: per-merchant out-of-fold mean) | Kaggle target-encoding lore (L16): naive CV 0.846 vs 0.733 true; panel: TE = worst leakage mechanism (+2.42 AUC) |
| (j) duplicate vendor payments | ~8% of AP invoices re-paid under OCR-variant invoice numbers (INV-5007 vs INV-5007A, Levenshtein 1) 3-11 days later, same (vendor, invoice_amount) | AP duplicate-disbursement control; accounting harness's layered exact+fuzzy payment scan (P2P forensics) |
| (k) three-way-match bypass | 18% of PO-backed invoice lines billed invoice_amount = 1.25 x po_amount (past the 10% tolerance; goods receipts present) | P2P three-way match control (SOX 404); accounting three_way_match_bypass gate |
| (l) experiment SRM | 88/12 control/treatment arm split sold as a 50/50 A/B test (one row = one assigned session; exact chi-square p < 1e-14) | Kohavi et al., 'Trustworthy Online Controlled Experiments' (SRM chapter); Microsoft ExP, 'Diagnosing Sample Ratio Mismatch in A/B Testing' |
| (m) bot traffic | ~15% of experiment sessions carry a Googlebot user-agent, polluting funnel denominators | IAB/ABC International Spiders and Bots List; MSN carousel SRM (behaviour-based bot filtering flipped the ship decision) |
| (n) negative inventory | ~10% of SKU-warehouse rows carry on_hand_inventory < 0 (returns posted as sign-inverted stock) | phantom-inventory / physically-impossible-values audit; supply-chain SC_GATE_02 blocker |
| (o) stockout censorship | ~12% of rows are stockout weeks (on_hand_inventory == 0) whose observed demand_qty is the censored 0 | censored-demand literature (observed sales understate latent demand); supply-chain SC_GATE_01 gate |
| (p) duplicate panel days | ~8% of (store_id, ds) keys duplicated with conflicting sales_qty (double-logged day; not an exact row copy) | panel-data dedup before .shift()/.rolling(); time-series TS_GATE_02 duplicate-key blocker |
| (q) temporal grid gaps | interior calendar days deleted from each store's daily series (~10% of rows; rows stay unique and sorted) | implicit-missing-periods corruption of lag/rolling alignment; time-series TS_GATE_06 grid-completeness gate |
| (r) disparate impact | female 62% vs male 22% hire rate across gender (four-fifths ratio ~0.35; clean control: group-blind 42% rate, ratio ~1.0) | EEOC UGESP four-fifths (80%) screening convention; HR HR-GATE-02 with Fisher exact p-value |

## Limitations (publication-grade honesty)

1. **This measures the deterministic detection layer, not an agent.** No LLM-in-the-loop is measured (no API): recall here is the detection capability of the harness layer itself — the DS-STAR-analyzer-analogue. Agent-level ablation (does an LLM agent with the harness produce fewer silent failures?) is future work.
2. **Injected-flaw recall on synthetic data.** All bases are seeded synthetic tables (108-192 rows). This is 'injected-flaw recall on synthetic/modeled data', the same framing the Round 7 fact-fix requires for all benchmark claims; it is not real-world prevalence.
3. **The no-tool arm is definitional (0), not measured** — a bare agent emits no machine findings to grade; it cannot be run offline.
4. **The OFF arm is a construction.** 'Generic EDA' is operationalised as profiler + the generic statistical screens with the harness's six methodology screens and all domain gates/findings disabled. The sensitivity arm re-enables the core screens so the reader can see how much of the delta survives under a narrower definition of 'generic'.
5. **Column-anchored grading.** A catch requires the planted column to be cited (or the duplicate ratio finding for the row-level flaw). Findings that fire equally on clean controls (informative-missingness gate, small-n IV critical screen, temporal mandate) are excluded from graders but recorded per variant in the JSON.
6. **Known detection gap, documented not hidden:** a `discharge_date`-only column (no disposition, no death date) is not caught by the healthcare post-outcome leakage gate (name patterns cover discharge_disposition/discharge_status/death_date/dod/post_discharge); it only triggers the generic temporal-split mandate. Type (g) therefore plants `death_date`, the canonical temporal post-outcome column the gate is built for.
7. **Fully-separated monotone leaks are correlation-visible.** The (e) planting uses the realistic overlapped leaked-score shape (d'=3.6) because a d'>7 feature would also be caught by any generic correlation matrix; the rank-AUROC screen's unique contribution is exactly the overlapped regime.
8. **All seven industries exercised (Wave 2 closed the 3-of-7 gap).** The corpus routes to banking (a, e, f, h, i), healthcare (b, d, g), HR (c and r), accounting (j, k), e-commerce (l, m), supply chain (n, o) and time-series (p, q). The nine Wave-2 types are caught ONLY by their industry domain gates, so the ablation delta now leans further on domain knowledge: the core-screens sensitivity arm catches 33 of the 108 planted flaws, and the remaining 75 only the full harness catches.
9. **Every threshold in every detector is a convention** (AUROC>0.95, IV>0.5, 2% duplicates, 20% sentinels, the 0.80 four-fifths ratio...) — see the master report's threshold table; this suite measures detection given those conventions, not the validity of the conventions.
10. **The HR four-fifths screen fires on clean controls by design.** HR-GATE-02 fails on ANY schema carrying a protected attribute (the quarantine advisory), flawed or clean; for (r) the grader is the gate's adverse-impact BREACH text with group counts and a Fisher exact p-value, plus the HR-FIND-EEOC-DIR ratio < 0.80. The 0.80 four-fifths ratio is itself a screening convention, not a legal finding (limitation 9 applies doubly).
11. **The SRM catch rides the gate's row-level chi-square.** ECM-GATE-03 labels row-level SRM reads ADVISORY because rows are usually not randomization units; in this corpus one row is one assigned session, so the row-level test IS the assignment-level test (exact p < 1e-14). Full-population `arm_counts` metadata remains the gate's authoritative path for real submissions.
12. **Wave-2 catches are schema-anchored.** The nine domain-gate types plant flaws under the column names their gates audit (invoice_id/vendor_id/po_amount, experiment_variant/user_agent, on_hand_inventory, store_id/ds, gender/hired). A schema with semantically identical but differently named columns routes differently — that is the router's documented name-based contract, measured here as-is.

## Regression thresholds (the pytest side of this suite)

`tests/test_harness_ablation.py` doubles as the regression suite. Thresholds are set at what the harness ACTUALLY achieves on this deterministic corpus, with the smallest honest margin:

- **Harness-ON recall: >= 100% required for every type** (all 18 types achieve 6/6; the corpus is seeded and deterministic, so the measured value IS the expectation — one missed planted flaw fails the suite).
- **Harness-ON FPR: <= 0% for every type** (0/108 clean controls flagged; a single false positive on a clean control fails the suite).
- **Generic-OFF recall bounds per type** pin the decomposition this report publishes: 0% for the sixteen harness-specific types (the seven Wave-1 core/domain-only types plus the nine Wave-2 domain-gate types), 30-70% for (a) (the generic layer catches only the 3 monotone settlement-shaped seeds of 6), 80-100% for (c) (duplicates are generic-visible). If a future generic-stats change moves these, the report must be regenerated, not the bounds silently widened.
- **Overall ablation delta floor: +50pp** (achieved +91.67pp).
- **Artifact parity:** the committed `benchmark/results/ablation.json` must match a fresh run's overall and per-type numbers; if the harness changes them, the suite fails until the artifacts are regenerated with `python tests/test_harness_ablation.py`.

## Reproducibility

Deterministic and offline: seeds 20261, 20262, 20263, 20264, 20265, 20266; stdlib `random.Random` only; no network, no LLM, no model fitting. Regenerate everything with `python tests/test_harness_ablation.py` (writes this report and `benchmark/results/ablation.json`); the pytest run of the same file asserts the per-type recall/FPR thresholds as a regression suite. Full per-variant evidence (row counts, planted columns, every finding and failed gate per arm) is in `benchmark/results/ablation.json`.
