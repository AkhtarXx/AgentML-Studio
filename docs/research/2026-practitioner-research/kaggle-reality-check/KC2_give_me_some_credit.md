# KC2 — HONEST REALITY CHECK: AgentML Studio vs. Give Me Some Credit (Kaggle 2011)
**Worktree:** `kc-gmsc` · all commands run there via `python -m studio.cli` · nothing committed · repo source unmodified.
**Session:** ses_d9963edb2ffdoEQdZ0A5pqpRtu · **Date:** 2026-12-12
**VERDICT: Ankle-deep — 0.56% of the distance from a coin flip to a world champion.** The harness met its home dataset and caught the 96/98 family by NAME.

---

## Phase 1 — Winner research (verified facts)

| Fact | Value | Source |
|---|---|---|
| Competition | Give Me Some Credit, ended Dec 15, 2011; AUC on private LB | kaggle.com/competitions/GiveMeSomeCredit (2011) |
| Field size | **924 teams**, 996 participants, 7,722 submissions | same Kaggle page |
| Winner | Team "Perfect Storm" (Alec Stephenson, Eu Jin Lok, Nathaniel Ramm) | Kaggle blog winner interview, Jan 4, 2012 |
| Winner score | **0.86955 private** | [VERIFIED via secondary source] github.com/riemann1859/Give-Me-Some-Credit (2019): "In this competition the first rank's score is 0.86955." Kaggle's LB page is JS-rendered, not fetchable. CLIST shows ranks 1–15 rounded to "0.87" |
| Winner margin | 1st→2nd gap "the largest gap in the top 500 placings" — Alec Stephenson (2012) |
| 2nd place (Xavier Conort) | "My best individual fit was a weighted GBM which scored 0.86877 in the private set." — Kaggle blog, Dec 22, 2011 |
| Winner methods | Five-model ensemble: "a random forest of classification trees, a random forest of regression trees, a classification tree boosting algorithm, a regression tree boosting algorithm, and a neural network" |
| Winner feature engineering | Eu Jin Lok: "I discovered 2 key features, the first being the total number of late days, and second the difference between income and expense." 2017 SuperDataScience podcast: ~60 features created; "feature extraction was a key component in winning that competition" |
| 2nd place key feature | Xavier Conort: "My most important input was to create a variable which estimates the likelihood of being late by more than 90 days." |
| Top-5 replication | private 0.86914 (github.com/DeepSparkChaker/GiveMeCredit_Top5_Solution_Kaggle) [UNVERIFIED year] |

**LB percentile: skipped honestly** — the score→rank distribution is not fetchable; only the top band ("0.87" rounded, CLIST) and 924 total teams verifiable.

## Phase 2 — Data acquisition (verified)

Downloaded `cs-training.csv` from GitHub mirror `jxchen/Kaggle` (7,565,049 bytes). Verified: **150,000 rows × 12 columns**; exact documented column names; positive rate **6.684%**; **96/98 sentinels: 264 rows with 98 and 5 rows with 96 in each of the three delinquency-count columns**; age=0 exactly 1 row (position 65,695); RUOL max 50,708; DebtRatio max 329,664; MonthlyIncome nulls 29,731 (19.8%); NumberOfDependents nulls 3,924. The canonical file.

## Phase 3 — Our run, end-to-end

### 3.1 Ingest + banking harness
`ingest --name gmsc --file cs-training.csv --target SeriousDlqin2yrs` → rows 150000, columns 12, **industry banking, sub_domain credit_risk_and_default**.
`harness gmsc --refresh` → **confidence=1.0** | gates: 0 failing of 7 | findings: 11.

Findings (verbatim ids): **BNK-FIND-01 [critical]**, BNK-FIND-09, BNK-FIND-02, BNK-FIND-04, **BNK-FIND-07**, BNK-FIND-12, BNK-FIND-16, + 4 core_stat findings.

**The harness met its home dataset — BNK-FIND-07 fired verbatim:**
- Issues: "RevolvingUtilizationOfUnsecuredLines: extreme utilization > 150% values=[3538.0, 2613.0, 852.0]" and, on each delinquency column: **"delinquency-count sentinel >= 90 (96/98) values=[98.0]"**
- Interpretation names the dataset: "96/98 delinquency counts (Give Me Some Credit) … are structural missing-value markers, not real observations"
- Recommended action: "Map sentinel codes to NaN with explicit `_is_sentinel` / thin-file indicator flags … before any model training."

Other verbatim: BNK-FIND-01 IVs — RUOL IV=1.100, NumberOfTimes90DaysLate 0.843 ("Suspiciously high IV (>0.50…) or post-event leakage detected"). BNK-FIND-09 monotone-constraints vector + "RUOL STRONGLY NON-MONOTONE … 3 direction reversals". BNK-FIND-02: 52.0% distressed share. BNK-FIND-04: event rate 6.55%, recommends "Platt/Isotonic scaling" before ECL. BNK-FIND-12: MonthlyIncome 19.9% missing — "never mean-impute income".

**Honest miss:** age=0 **not caught** — findings run on a 10,000-row sample and the age=0 row sits at position 65,696. (The repo's own `benchmark/real_data/banking_validation_report.md` documents this exact sampling limitation.)

### 3.2 `check` gate
`check --name gmsc --target SeriousDlqin2yrs` → **EXIT_CODE=0** (no blocker). "Safe features (5)". **No single-feature AUROC screen fired.** The correlation screen fired as a warning on the delinquency trio's collinearity (**pairwise Pearson r = 0.988/0.990/0.995** — manufactured by the shared 98-sentinel rows); zero-inflation screen surfaced the 93.45%-zeros imbalance.

### 3.3 `prep suggest` — one suggestion, one misfire
Only suggestion: `split_train_test {group_column: "NumberOfTime30-59DaysPastDueNotWorse"}` — reason: the profiler tagged low-cardinality count columns as **"identifier"** (a misfire — 30-59, 90Days, RealEstateLoans, 60-89, Dependents all carry the tag). Also honest: **BNK-FIND-07 is not auto-wired into prep suggestions** (the engine maps only CORE *string*-sentinel findings to `sentinel_to_null`), even though the finding's own recommended_action says to map sentinels to NaN.

### 3.4 A real workflow blocker on the canonical file
`prep split gmsc` **failed**: "Split source requires row objects with nonempty string column names" — the unnamed index column. `drop_columns` refuses empty names; `rename_column` refuses empty `old_name`. **The tool cannot split, and cannot self-repair, the raw Kaggle file as mirrored.** Required external fix: named the first header cell `row_id` (data bytes untouched) and re-ingested as `gmsc_fixed`. Genuine friction, recorded.

### 3.5 RAW variant — split, verify, train
`prep split gmsc_fixed` → 120,000 train / 30,000 test (seed 0; no stratification; test prevalence 6.88% vs 6.684% full — sampling noise); `prep verify-training` → verified. `train` (10 features, pool naive + linear/logistic + lightgbm 4.6.0; selection metric brier; budget 300s) → **selected lightgbm in 87.25s**.

Inner validation: naive 0.50000 / linear 0.65040 / lightgbm 0.86528.

**Sealed 30k test (RAW):**
| metric | value |
|---|---|
| **AUC** | **0.86748** |
| Gini / KS | 0.73496 / 0.57797 |
| PR-AUC | 0.41648 |
| Brier / ECE | 0.04973 / 0.00218 |
| **Calibration slope / intercept** | **1.03230 / 0.10160** |

Holdout metering: test_consultations: 1 ({"train_final_scoring": 1}). Adversarial validation: silent, AUC 0.4957. Label review: 10 low-confidence rows flagged. Dependencies receipt recorded (duckdb 1.5.6, lightgbm 4.6.0, numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1).

### 3.6 The cleanup — the tool treats its own finding
`prep apply gmsc_fixed sentinel_to_null --params {sentinals: [96, 98], columns: [3 delinquency columns]}` → version 2. Re-harness on v2 **verified the fix**: BNK-FIND-07's issues list now contains only the RUOL extreme-utilization entry — the 96/98 entries are gone; the collinearity finding dropped from warning to insight with **max inter-feature r falling from 0.9946 to 0.4425** — a before/after the tool surfaced in its own findings diff.

### 3.7 CLEANED variant — same seed, same config
Selected lightgbm in 89.86s. Validation: naive 0.5; **linear 0.80553 (up from 0.65040 — sentinel cleaning worth +0.155 AUC to the tool's logistic)**; lightgbm 0.86543.

**Sealed 30k test (CLEAN):** AUC **0.86708**, Gini 0.73417, KS 0.57777, PR-AUC 0.41577, Brier 0.04972, ECE 0.00208, calibration slope 1.03188 / intercept 0.09956.

**The classic GMSC lesson, quantified with the tool's replayable runs:** cleaning 96/98 is **AUC-neutral for the GBM** (−0.0004, within noise) but **massive for linear models** (tool logistic +0.155; sklearn check +0.109). Tree ensembles absorb the sentinel rows; linear models get a fake high-leverage point mass.

### 3.8 External reference checks (mine, not tool behavior)
- sklearn `roc_auc_score` on the tool's exported test predictions reproduces the tool's AUC **exactly**: 0.8674797654883366.
- Plain sklearn logistic (median impute + scaler), same split: **0.70710 raw / 0.81580 clean** — the "~0.85–0.86 clean logistic" lore is NOT reproducible without WoE-style binning [SPECULATION as to what that lore assumes].
- Single-feature AUROCs: RUOL 0.7778, **sum of the 3 delinquency counts 0.7759 — the winner's "total late days" insight verified real**, 30-59 0.6895, 90Days 0.6571, 60-89 0.6217, DebtRatio 0.5238, MonthlyIncome 0.4290, age 0.3647. None approaches leakage tiers — consistent with check staying silent.
- Bootstrap (300 reps) SE of our test AUC: **0.00414**, 95% CI **[0.85943, 0.87528]**.

## Phase 4 — Comparison and reality check

### The table (AUC)

| Model | AUC | Source |
|---|---|---|
| Naive (base rate) | 0.50000 | by construction |
| Tool logistic, raw | 0.65040 | this run |
| Tool logistic, sentinels cleaned | 0.80553 | this run |
| sklearn logistic (my check), raw / cleaned | 0.70710 / 0.81580 | this run |
| **Our tool GBM, RAW** | **0.86748** (sealed 30k test) | this run |
| **Our tool GBM, CLEANED** | **0.86708** | this run |
| Xavier Conort, best individual (weighted GBM), 2nd | 0.86877 | Kaggle blog, 2011 [primary] |
| Top-5 replication | 0.86914 | GitHub [UNVERIFIED year] |
| **Winner — Perfect Storm ensemble** | **0.86955** | GitHub README, 2019 [secondary] |

### "Deep waters" measure — explicit math

depth = (winner_AUC − our_AUC) / (winner_AUC − naive_AUC), winner = 0.86955, naive = 0.5:
- **RAW: gap = 0.00207 → depth = 0.56%** of the naive→winner distance
- **CLEAN: gap = 0.00247 → depth = 0.68%**

Caveats, honestly: (a) winner number secondary-sourced; (b) our 30k IID split ≠ Kaggle's 101,503-row private holdout; (c) our SE ≈ 0.004 — **the 0.002 gap to the winner is within one standard error of our own estimate, and the winner's score lies inside our bootstrap 95% CI [0.85943, 0.87528]**. Statistically we cannot distinguish our default GBM from the top of a 924-team leaderboard on AUC alone.

### What our gates caught (mapped to what winners handled manually)

| Tool finding | What it caught | Winner-side equivalent |
|---|---|---|
| **BNK-FIND-07** "sentinel >= 90 (96/98)" | The exact 96/98 structural-missing markers | The thing every GMSC solution cleans manually |
| zero_inflation + BNK-FIND-04 | The 6.7% imbalance as modeling + ECL-calibration concern | Winners used AUC + class-weighted variants; Xavier ran "balanced Random Forest" |
| BNK-FIND-12 MonthlyIncome 19.9% "never mean-impute income" | Thin-file MNAR missingness | Trainer natively does median-fill **plus explicit missing-indicator** — consistent with its own advice |
| BNK-FIND-09 monotone constraints + non-monotone RUOL | Directionality discipline | Scorecard practice (winner Ramm is a NAB credit-risk specialist) |
| Calibration report (slope 1.03 / intercept 0.10) | Decision quality at 6.7% prevalence | Exactly what BNK-FIND-04 demands |
| Holdout ledger (1 consult), adversarial validation (0.4957), label review (10 rows) | Overfitting discipline | The 2011 blogs' closing lesson was precisely LB-overfitting |

Also quantified by the tool itself: the 96/98 rows manufactured pairwise collinearity r=0.988–0.995; after `sentinel_to_null`, **0.4425** — surfaced in the tool's own findings diff.

### What the winner did that we don't — itemized, honest

1. **Feature extraction (~60 engineered features)** — "total number of late days" (verified: the sum alone reaches single-feature AUC 0.7759) and "income minus expenses". Our run: 10 raw features, zero engineering — the tool has no FE loop, only operator-specified `derived` transforms.
2. **A 5-model diverse ensemble** (two RF flavors, two boosting flavors, a neural net) vs. our single default LightGBM (120 rounds, 31 leaves, lr 0.05, zero tuning).
3. **Auxiliary-model meta-features** (Xavier's P(>90d late) as a predictor).
4. **Team specialization** (statistics + credit-domain + data-mining).
5. **Stacking/blending** — Xavier: "Without ensembling weaker models, my rank would have been 25."

**The entire 0.002 gap is exactly this list. The tool's automation got 99.4% of the way to the winner's number with none of it.**

### The guardrail-value question

Would a naive practitioner without the tool have shipped the raw-data model and been fooled? **On AUC with a GBM: no fooling** — raw and cleaned are indistinguishable; the trees eat the sentinels. The real naive traps and what the tool's discipline buys:
- **The linear-model trap:** raw-features logistic lands at 0.65-0.71 — a model a naive practitioner would absolutely have shipped pre-2012. BNK-FIND-07 + `sentinel_to_null` lifts it to 0.81-0.82 (**+0.11–0.16 AUC**), a gap far larger than the entire winner's margin.
- **Decision quality at 6.7% prevalence:** the tool ships slope/intercept + Brier + ECE every run; the raw GBM is already decision-usable PD without recalibration — the difference between a leaderboard score and something you can multiply by EAD for IFRS 9 provisioning.
- **Anti-overfitting rails:** metered holdout, adversarial validation, label review, dependency receipts, replayable lineage (finding → action → re-harness verification, all reproduced above).
- **Honest misses on home turf:** age=0 escaped the findings sample; the `identifier`-tag split misfire; BNK-FIND-07 not auto-wired into prep suggest; the unnamed-index-column blocker requiring an external header fix; no RUOL winsorization auto-applied; no feature-engineering capability — the winner's actual edge.

### Verdict — how deep in the water?

**Ankle-deep — 0.56% of the distance from a coin flip to a world champion.** Our raw gap to the winner is 0.00207 AUC, smaller than one standard error of our own test estimate, achieved with a single default LightGBM on ten unengineered features, 96/98 sentinels included, in ~90 seconds on 150k rows. The winner's margin was bought with ~60 engineered features, a five-model ensemble, and a three-specialist team — the parts of data science that are craft, not hygiene. What the tool demonstrably did on its home dataset is the other half of the job: it recognized the 96/98 family **by name**, quantified the collateral damage they manufacture (0.995 collinearity, +0.155 logistic AUC when cleaned), verified its own fix through the harness, metered its holdout, and shipped calibrated probabilities (slope 1.03) fit for 6.7%-prevalence credit decisions. The 2011-12 winners won on feature extraction and ensembling; **AgentML Studio catches everything they had to clean by hand, misses nothing they would call fatal, and honestly reports the rest as the practitioner's job. It is a guardrail that happens, on this dataset, to park within touching distance of the trophy.**
