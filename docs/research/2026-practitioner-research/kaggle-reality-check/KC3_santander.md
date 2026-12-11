# KC3 — HONEST REALITY CHECK: AgentML Studio vs. Santander Customer Satisfaction (Kaggle 2016)
**Worktree:** `kc-santander` · all tool numbers from commands actually run there · no repo source modified · nothing committed.
**Session:** ses_d9963edb2ffcSl3gOK0az3E8Nr · **Date:** 2026-12-12
**VERDICT: Ankle-deep — 0.8164 AUC (clean split) vs winner 0.829072 private = 96.2% of the winner's discriminability; the uniqueness artifact is ABSENT from this dataset by measurement; but the run surfaced 3 home-grown bugs (identifier name-token storm, duplicate screen blinded by ID, default budget starvation).**

---

## 0. The briefing itself fails fact-check — first finding of the reality check

The brief asked for "Santander Customer Satisfaction (2016)" but credited it with the **2019** *Santander Customer Transaction Prediction* winner story (fl2o/psilogram, YaG320 fake rows, "~0.94x top public"). These are two different competitions. Our own corpus (Report 16 F2) is precise — it labels the winner story "Santander Customer Transaction Prediction", 2019 — so the corpus survives this check; the briefing does not. The **2016** dataset (76,020×371) was run, and both competitions' facts verified separately.

## 1. Phase 1 — Winner research (verified)

### The dataset we ran: Santander Customer Satisfaction (Mar–May 2016, AUC, $60k, 5,123 teams)

| Fact | Value | Source |
|---|---|---|
| Winner | team "Shize & Nir" (medial & sushize) | clist.by standings mirror of the Kaggle private LB |
| Top public LB | **0.845325** | van den Elsen, VU thesis, 2017: "top public leaderboard score is 0.845325 and the top private leaderboard score is 0.829072" — vu-business-analytics.github.io |
| Top private LB | **0.829072** | same sentence |
| No-trick XGBoost | **0.824047 public, 2,188th/5,183** | 2016 team repo: "Our best prediction was 0.824047 and resulted in 2188-th place out of 5183 participants." github.com/ilya-kupchenko |
| Simple 12th-place model | 0.840336 public / 0.828114 private | writeup, May 8, 2016: "This simple model gets 0.840336 in the public leader-board…" |
| Data shapes | train 76,020×371; test 75,818×370; positives 3,008 (3.96%) | 2016 participant summary + Tschalzev et al. 2024 (arXiv 2407.02112) + own measurement |
| 2016 documented artifacts | var3 = −999999 sentinel; var38 mode 117310.97… (~imputed mortgage); 45 constant columns | same sources; all confirmed in our data |

**The brief's "~0.94x top public": [UNVERIFIED — and contradicted for both competitions]** (2016 top = 0.845325; 2019 top-30 teams were literally named after 0.92496-scale scores, winner ≈0.927).

### The "uniqueness magic" competition: Santander Customer Transaction Prediction (2019) — where the brief's winner story actually lives

| Fact | Quote (≤25 words) | Source |
|---|---|---|
| #1 Solution = fl2o & psilogram, 400 features, LGBM | "TLDR: made 400 features, LGBM, 600feats, that scores 0.92522 public / 0.92332 private" | "#1 Solution" writeup, 2019 |
| The magic | "The 'magic' is about count of values, especially the fact that some are unique." | same writeup |
| Winning blend | "blending them (2.1NN, 1LGBM) gave us our .927" | same |
| GM confession | "I fear that most of the work we have collectively done to move from 0.901 to 0.92x will be of little or no…" | psilogram, 2019, discussion 89003 |
| Fake-samples kernel | kernel title: "List of Fake Samples and Public/Private LB split" | YaG320, 2019 |
| No-trick baseline (same model) | "I just submitted my solution with fake data included and it scores LB 0.900." | "Public LB 0.922 magic notebook", 2019 |
| Magic delta | "remove the fake test rows when computing frequency. This moved me to 0.913 public LB" | same |

**Verified conclusion:** the uniqueness/fake-row artifact was worth roughly **+0.02–0.03 AUC** in 2019 (0.900 → 0.922 same model).

## 2. Phase 2 — Data acquisition

`train.csv` (59,362,806 bytes) and `test.csv` downloaded from the `poindextrose/Kaggle-Santander-Customer-Satisfaction` GitHub mirror (a different "official-looking" repo contained Titanic files — caught and discarded). Verified: train **76,020×371**, test **75,818×370**, TARGET positives **3,008 (3.957%)**, zero duplicate IDs — all match documented shapes. **Real data obtained; no synthetic fallback needed.**

## 3. Phase 3 — Our run, end-to-end

### 3.1 `ingest --name santander --file train.csv --target TARGET` → exit 0
Routed: `industry=general`, `sub_domain=general_tabular_eda`. **No banking harness fired** — anonymous `varNN` names give affinity <0.20, so the LOW_EVIDENCE directive applies ("provide a data dictionary or semantic column names; analysis will be generic") — honest, documented behavior.

### 3.2 `check --name santander --target TARGET` → **exit code 2: BLOCKED**

What fired (7 warnings + 156 blocks):
- **156 columns blocked** as "domain rule: High-cardinality surrogate identifiers memorize rows and cause severe overfitting": `ID` (true positive) **plus 155 `num_*` count columns** (see §5 — the biggest finding).
- `core_stat_class_imbalance` [TARGET] — correct (3.96%), with the evidence-based no-resampling advice ("intercept ≤ −4.5 at 1% prevalence; Elor 2022").
- `core_stat_sentinel_numeric_columns` [var3, var15] — **real catch**: var3's −999999 sentinel (116 rows), a documented 2016 artifact.
- `gen_gate_empty_or_constant` / entropy audit — 45 constant columns (documented for this dataset).
- zero-inflation [imp_*], skew (var3 skew −30.78), collinearity audits.

What did **not** fire — the absences are findings:
- **No single-feature AUROC tier.** Measured max single-feature AUROC = **0.6986 (var15)**; zero features in either band. Correctly silent.
- No TE-fingerprint, no hash-shaped-identifier screen, no entity-panel risk, **no duplicate-row finding** (see the miss below).

### 3.3 `prep suggest` → drop_leakage_columns for all 156 flagged columns; imbalance note; low-evidence directive. `prep split` (seeds 42/43) → manifests, exit 0.

### 3.4 Training — the honest sequence
1. **Full-feature config (all 370): exit 1, ValueError** listing all 156 policy-excluded columns — the trainer hard-refuses them.
2. **Sanctioned config (214 safe features), default pool, budget 600s: `linear` TIMED OUT** → trainer selected `naive` → **test AUC 0.5000**. Root cause: gate screens + pure-Python per-cell encoder run *inside* the training budget. `TrainingConfig` defaults to `budget_seconds=10` — at defaults this dataset would always degrade to the constant baseline.
3. **Budget raised to 1200s (documented operator choice), LightGBM pool** — runtime ~1008–1162s per run.

### 3.5 Scores (honest 80/20 split, 15,204-row sealed test partition)

| Run | AUC | PR-AUC | Brier | Cal. slope | Cal. intercept | KS |
|---|---|---|---|---|---|---|
| Clean run, seed 43, **1 test consult** | **0.8164** | 0.1667 | 0.0359 | 0.8741 | −0.2411 | 0.4837 |
| Seed 42 run | 0.8438 | 0.1813 | 0.0343 | 1.0131 | +0.0321 | 0.5461 — **our own holdout ledger flagged the 2nd consult** |
| Naive constant | 0.5000 | 0.0393 (= prevalence) | 0.0377 | — | — | — |

Calibration at 3.96% prevalence without resampling: **slope 0.87–1.01** — the no-resampling JAMIA guidance is followed by the trainer itself (ECE 0.0016–0.004).
**Internal adversarial validation: AUC 0.4982 → "silent"** — matching the corpus F15 claim (FastML's adversarial-validation origin used this exact dataset as the clean case, "LR AUC 49.82%"). **Beautiful consistency between corpus and tool.**

## 3.5b The uniqueness question, MEASURED on the actual data

- **Columns >90% unique: 0 of 369.** Columns >50% unique: 1 (`var38`, 72.2% unique — the mortgage amount). `var15` (age): 100 distinct values, 0% singleton share.
- **Uniqueness↔signal correlation (Spearman): +0.23 — weak.** The top signals are *low*-uniqueness columns: var15 (AUROC 0.6986), saldo_var30 (0.6908, 19.3% unique), num_meses_var5_ult3 (0.6886), num_var30 (0.6764). `var38`, the most unique column, is only AUROC 0.5826.
- **The 2019-style fake-row fingerprint on the 2016 test: ABSENT.** Rows with zero unique values: train 22.82% vs test 22.71% (identical); max single-column train-vs-test AUROC = **0.5024**; mean unique-hits-per-row 2.64 vs 2.65. **The 2016 test set does not contain the synthetic-row artifact — measured, not assumed.**
- **Duplicates our harness missed:** 4,940 duplicated rows excluding ID/TARGET (6.5% > the 2% threshold), including **133 groups (2,544 rows) with conflicting labels** — but `core_stat_duplicate_rows` hashes the full row *including ID*, so it stayed silent. In our clean split, **1,157 test rows (7.6%) have an exact train-side twin**; removing them drops AUC 0.8164 → 0.8123 (~0.4pp inflation).
- **Price of the 155 false identifier blocks:** replicated trainer with all 369 features: AUC **0.8188** vs 0.8164 (safe-214) — a **+0.24pp** cost — but the block costs the *entire project* an exit-2 until a human curates.
- **FP profile of the identifier rule:** the 155 blocked columns have **median 5 distinct values**; 79% have ≤20; max 172. Meanwhile 57,736-distinct `var38` passed as "safe". The screen keys on the name token `"num"` (Spanish *"número de"* = count semantics, read as English "number" = identifier semantics). Zero cardinality checks involved.

## 4. Phase 4 — Comparison and verdict

### Score table (all as-verified)

| Benchmark on the 2016 dataset we ran | AUC | Source |
|---|---|---|
| Naive constant | 0.500 | our run |
| Our trainer, sanctioned 214 features, honest split | **0.8164** (clean) / 0.8438 (2nd-consult run) | our runs |
| Our trainer, all 369 features (override block) | 0.8188 | our replication |
| Ordinary GBM, no tricks (2016 participants) | 0.824 public (2,188th) … 0.840 public (12th) | verified 2016 sources |
| **Winner 2016, private / public** | **0.829072 / 0.845325** | VU thesis 2017 |

### "Deep waters" math
- **Raw gap** = 0.829072 − 0.8164 = **0.0127 AUC** (1.27pp) to the 2016 private top.
- **Normalized-to-chance depth** = (0.8164 − 0.5)/(0.829072 − 0.5) = **96.2%** of the winner's discriminability.
- Our split-to-split spread (0.8164 vs 0.8438) is ±0.014–0.027 — **as large as the gap to the winner**.

### THE SPICY ANALYSIS — was the panel's rejection right?

**Side A — the panel was right (and this run is the proof):**
1. On this dataset the uniqueness phenomenon **does not exist** (0 columns >90% unique; test has no fake rows; train/test indistinguishable at 0.498–0.502). A uniqueness screen here would have found nothing real — exactly the "single Kaggle-specific artifact" the panel called it.
2. The panel's FP fear is not hypothetical — **this very run demonstrates the FP mechanism**: our *name-based* identifier heuristic misfired 155 times on legitimate count features with median 5 distinct values, blocked 15 of the top-30 signal features, and exit-2'd the whole dataset. That is the >50%-FP-profile nightmare the panel rejected, **arriving anyway through a different screen**.
3. The platform audience would never see a 2019-style artifact; screening for it by default is effort in the wrong place.

**Side B — a scoped screen would have earned its keep:**
1. The rejected screen's target pattern *did* win a real Santander competition — same sponsor, same genre, three years later: same-model 0.900 → 0.922.
2. My measurements give the scoping conditions: a **value-signature** screen (numeric dtype, >90% within-column singletons, not name tokens) would fire on **zero** columns of the 2016 dataset — the FP burden would come from name-based rules, not value-based ones. On 2019 CTP data it would fire on ~all 200 columns (78%+ singleton rates documented) [UNVERIFIED without running 2019 data].
3. The business value is not Kaggle ranking — it's psilogram's confession ("of little or no value to Santander"). A screen that says *"your signal is a data-preparation artifact; don't deploy it"* is precisely the platform's stated philosophy — and our current screens had **nothing to say** about value-uniqueness structure here.

**My verdict on the panel:** the rejection was **right in substance** (default-on screening would misfire; the artifact is single-case) **but the rationale's FP estimate was misattributed**: the measured 155-FP storm comes from name-token heuristics we already shipped, while the feared uniqueness screen, scoped to value signatures, is silent on the clean control. If the platform ever revisits #14, the kill test is now written: **Santander-2016 as the control (measured: passes), 2019 CTP as the positive.**

### What our gates caught vs. missed (itemized)

**Caught:** ID quarantined (TP); var3 −999999 sentinel (real 2016 artifact); imbalance with no-resampling guidance; 45 constant columns; zero-inflation & skew audits; trainer hard-refusal of flagged features; holdout-ledger multiple-consultation warning (flagged OUR OWN 2nd consult); adversarial validation silent at 0.498 (matching the corpus); calibration slope/intercept; label review clean.

**Missed/misfired (3 home-grown bugs — feed the next fix wave):**
1. **155 false identifier blocks via the `"num"` name token** — blocked the dataset (exit 2) for count features with median 5 distinct values, while 57,736-distinct `var38` passed.
2. **`core_stat_duplicate_rows` blinded by the ID column** — 4,940 dup rows (6.5%) undetected, 1,157 split-crossing twins inflating test AUC ~0.4pp, 133 conflicting-label groups invisible.
3. **Default `budget_seconds=10` guarantees naive fallback on wide data** — the budget-starvation path to "AUC 0.5 with no warning in the headline" is one default away.

### What the winner did that we don't
1. **Brute-force feature count**: 400→600 engineered features (we: 214 sanctioned, ≤12 derived + ≤4 discovered).
2. **Uniqueness fingerprints** (2019): per-variable count==1 features.
3. **Pseudo-labeling + test-time augmentation** — our trainer never touches test rows except sealed scoring.
4. **Ensembling** (2.1 NN + 1 LGBM) vs our single-model pool.
5. **LB gamesmanship** exploiting the fake-row/public-private knowledge — 2019-specific, impossible on the 2016 data (measured).

### How deep in the water — one honest paragraph

On the real 2016 Santander Customer Satisfaction data, our trainer — after one config rejection, one budget-starved naive fallback, and one holdout-ledger flag, all honestly recorded — lands at **0.8164 AUC (clean split) to 0.8438**, against a winning private score of **0.8291**: **ankle-deep water, 1.3pp from the top, inside the band of ordinary no-trick GBMs (0.824–0.840)**, with split-to-split variance as large as the remaining gap, calibration slope ≈1 without resampling, and PR-AUC 4.2× prevalence. The winner's "uniqueness magic" that motivated this reality check belongs to the 2019 sibling competition and is **absent from this dataset by measurement** — and our harness, which rejected screening for it, neither needed it here nor had anything to say about it. The real lessons are home-grown: a name-token identifier heuristic that false-blocks 155 Spanish count columns and exit-2s a clean banking dataset; a duplicate screen blinded by the very ID column it correctly quarantines; and a default budget that turns wide data into a constant predictor. **The screening philosophy survived contact with the famous counterexample better than the briefing did — but the panel's false-positive prophecy came true anyway, just through a different gate than the one it vetoed.**
