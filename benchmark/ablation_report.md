# Harness ON/OFF Ablation — the detection number (Round 7, P2.5)

## Headline

**Planted-flaw detection recall with the harness ON vs a generic-stats-only layer OFF: 100.0% vs 16.7% across 9 failure types x 6 seeds (54 flawed + 54 clean = 108 planted datasets). Clean-control false-positive rate: harness 0.0%, generic layer 0.0%. Ablation delta: +83.33 percentage points.**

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
| **Overall (54 flawed / 54 clean)** | **100.0%** | **16.7%** | **+83.33pp** | **0.0%** | **0.0%** | **61.1% (FPR 0.0%)** |

\* Sensitivity arm: OFF-condition with the five core methodology screens re-enabled (domain harnesses still skipped) — how much of the delta comes from the core screens alone.

## Conditions

- **Harness ON**: HarnessOrchestrator.orchestrate(): profiler + industry routing + domain gates + domain findings + core statistical screens (primary and secondary payloads).
- **Generic stats OFF**: profile_tabular_data + compute_sota_statistical_findings called directly with domain harnesses skipped and the six methodology screens disabled (core_stat_entity_panel_split_risk, core_stat_hash_shaped_identifier_columns, core_stat_sentinel_string_columns, core_stat_target_leakage_auroc, core_stat_target_leakage_auroc_review, core_stat_target_leakage_te_fingerprint). Retained generic findings: core_stat_class_imbalance, core_stat_duplicate_rows, core_stat_missing_value_columns, core_stat_zero_inflation, sota_stat_collinearity_and_target_leakage, sota_stat_distribution_skew_and_transforms, sota_stat_entropy_and_cardinality_audit.
- **No-tool naive agent**: Definitional zero: an agent with no deterministic layer receives no machine-emitted findings to flag anything. Not an empirical run. Recorded recall: 0.
- **Sensitivity arm**: OFF-condition with the six methodology screens ENABLED (domain harnesses still skipped) - decomposes the delta into core screens vs domain gates. Overall: 61.1% recall (33/54), FPR 0.0%. Decomposition of the ON-layer's catches: the core methodology screens alone catch 33 of the 54 flaws the full harness catches; the remaining 21 (recovery-shaped post-outcome columns, 96/98 sentinel codes, post-outcome temporal columns, target-name traps) are caught ONLY by the industry domain gates and findings.

## What the OFF arm catches, and why that is the honest result

- **Duplicates across the split (c)**: the generic layer counts duplicate rows (a standard EDA check) and catches them. Honest: exact-row duplication is generic-visible; the harness adds entity-aware guidance on top.
- **Post-outcome column, settlement shape (a, half the seeds)**: the column correlates ~0.99 with the target, which any correlation matrix shows; the generic layer's leakage-suspect listing catches it. **Recovery shape (a, other half)**: zero-inflated post-outcome recoveries (r~0.7, AUROC~0.55) are invisible to correlation and rank screens alike; only the banking domain leakage gate (BNK-GATE-01) catches them. The per-type OFF recall is the average over both wild shapes.
- **Out-of-loop target statistics (i)**: the global target-mean feature sits at r~0.39-0.53 with the target (below the generic 0.92 correlation-suspect threshold) and its rare categories stay under the grouped screen's group minimum, so only the value-signature fingerprint and the rank-AUROC screens see it.
- Everything else — entity overlap, '?'-sentinels, leaked-score separation, 96/98 codes, post-outcome temporal columns, target-name traps — is detected ONLY by the harness's screens or domain gates in this corpus.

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

Deliberately NOT counted as catchers (recorded, not graded):

- the informative-missingness lab gate (fires on ANY lab missingness — it cannot separate '?'-encoding from honest nulls);
- the IV critical screen BNK-FIND-01 (IV>0.5 is a community convention and exceeds its threshold on unrelated features of 120-row samples by chance — small-n IV inflation);
- the generic temporal-split mandate (fires on any timestamp column, clean or flawed — it is a split-discipline mandate, not a post-outcome-leakage detector).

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

## Limitations (publication-grade honesty)

1. **This measures the deterministic detection layer, not an agent.** No LLM-in-the-loop is measured (no API): recall here is the detection capability of the harness layer itself — the DS-STAR-analyzer-analogue. Agent-level ablation (does an LLM agent with the harness produce fewer silent failures?) is future work.
2. **Injected-flaw recall on synthetic data.** All bases are seeded synthetic tables (108-192 rows). This is 'injected-flaw recall on synthetic/modeled data', the same framing the Round 7 fact-fix requires for all benchmark claims; it is not real-world prevalence.
3. **The no-tool arm is definitional (0), not measured** — a bare agent emits no machine findings to grade; it cannot be run offline.
4. **The OFF arm is a construction.** 'Generic EDA' is operationalised as profiler + the generic statistical screens with the harness's six methodology screens and all domain gates/findings disabled. The sensitivity arm re-enables the core screens so the reader can see how much of the delta survives under a narrower definition of 'generic'.
5. **Column-anchored grading.** A catch requires the planted column to be cited (or the duplicate ratio finding for the row-level flaw). Findings that fire equally on clean controls (informative-missingness gate, small-n IV critical screen, temporal mandate) are excluded from graders but recorded per variant in the JSON.
6. **Known detection gap, documented not hidden:** a `discharge_date`-only column (no disposition, no death date) is not caught by the healthcare post-outcome leakage gate (name patterns cover discharge_disposition/discharge_status/death_date/dod/post_discharge); it only triggers the generic temporal-split mandate. Type (g) therefore plants `death_date`, the canonical temporal post-outcome column the gate is built for.
7. **Fully-separated monotone leaks are correlation-visible.** The (e) planting uses the realistic overlapped leaked-score shape (d'=3.6) because a d'>7 feature would also be caught by any generic correlation matrix; the rank-AUROC screen's unique contribution is exactly the overlapped regime.
8. **Three industries exercised.** The corpus routes to banking (a, e, f, h, and i — the out-of-loop target statistics), healthcare (b, d, g) and HR (c); the other four industry harnesses are not exercised by planted flaws here.
9. **Every threshold in every detector is a convention** (AUROC>0.95, IV>0.5, 2% duplicates, 20% sentinels...) — see the master report's threshold table; this suite measures detection given those conventions, not the validity of the conventions.

## Regression thresholds (the pytest side of this suite)

`tests/test_harness_ablation.py` doubles as the regression suite. Thresholds are set at what the harness ACTUALLY achieves on this deterministic corpus, with the smallest honest margin:

- **Harness-ON recall: >= 100% required for every type** (all 9 types achieve 6/6; the corpus is seeded and deterministic, so the measured value IS the expectation — one missed planted flaw fails the suite).
- **Harness-ON FPR: <= 0% for every type** (0/54 clean controls flagged; a single false positive on a clean control fails the suite).
- **Generic-OFF recall bounds per type** pin the decomposition this report publishes: 0% for the seven harness-specific types, 30-70% for (a) (the generic layer catches only the 3 monotone settlement-shaped seeds of 6), 80-100% for (c) (duplicates are generic-visible). If a future generic-stats change moves these, the report must be regenerated, not the bounds silently widened.
- **Overall ablation delta floor: +50pp** (achieved +83.33pp).
- **Artifact parity:** the committed `benchmark/results/ablation.json` must match a fresh run's overall and per-type numbers; if the harness changes them, the suite fails until the artifacts are regenerated with `python tests/test_harness_ablation.py`.

## Reproducibility

Deterministic and offline: seeds 20261, 20262, 20263, 20264, 20265, 20266; stdlib `random.Random` only; no network, no LLM, no model fitting. Regenerate everything with `python tests/test_harness_ablation.py` (writes this report and `benchmark/results/ablation.json`); the pytest run of the same file asserts the per-type recall/FPR thresholds as a regression suite. Full per-variant evidence (row counts, planted columns, every finding and failed gate per arm) is in `benchmark/results/ablation.json`.
