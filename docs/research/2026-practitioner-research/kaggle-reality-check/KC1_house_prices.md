# KC1 — HONEST REALITY CHECK: AgentML Studio vs. Kaggle House Prices (Ames)
**Worktree:** `kc-house` · all commands run as `python -m studio.cli …` from the worktree root · lake at `./datalake` (discarded) · no repo source modified, nothing committed.
**Session:** ses_d9963edb2ffeRXTpNXvediETSZ · **Date:** 2026-12-12

---

## Phase 1 — Winner research (fact-based, sources cited)

**Metric (verified).** Kaggle evaluation page (accessed 2026-12): *"Submissions are evaluated on Root-Mean-Squared-Error (RMSE) between the logarithm of the predicted value and the logarithm of the observed"* — https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview. Public LB = 50% of the 1,459 test rows. All scores below are **log-RMSE** (lower = better).

**The leakage story (verified, F13).** Mark McClure (UNC Asheville), accessed 2026-12: *"There are around 50 scores that are effectively zero. Those folks certainly all cheated by using the publicly available Ames data."* — https://marksmath.org/classes/Spring2026MML/AmesRegressionCheck/. Live leaderboard fetched: current top entries all show `0.00000`. **All 0.00000 scores excluded as cheating.**

**Documented human anchors:**

| Anchor | Score | Source (accessed 2026-12) |
|---|---|---|
| **Strong human workflow** — Serigne, "Stacked Regressions : Top 4%" (2017) | **0.11924** (public LB) | Kaggle shows "Best Score **0.11924 V1**" — https://www.kaggle.com/code/serigne/stacked-regressions-top-4-on-leaderboard |
| **Best documented public score** — Ikram-Saidane stacking repo (2026) | **0.11464** (self-reported, "Top 58 worldwide") | README: "Score: **0.11464 RMSLE** \| Top 58 worldwide (23 submissions)" — https://github.com/Ikram-Saidane/house-prices-kaggle |
| Folklore "best public ≈ 0.11444" | [UNVERIFIED] — LB login-gated | Consistency: "Top 58" at 0.11464 ⇒ ~57 above, ~50 McClure zeros ⇒ legit top ≈ 0.114–0.115 [SPECULATION] |
| Practitioner holdout reference (abvnithish, 2019, own split) | Baseline mean **0.4166**; LASSO **0.1109**; ensemble **0.1067** | https://github.com/abvnithish/Kaggle_HousingPricePrediction |

**What the winning approaches did** (cited): log1p target — *"Target distribution analysis + log1p transformation (skewness 1.88 → 0.12)"*; *"Missing values semantic imputation (absence of feature ≠ missing data)"*; *"Box-Cox on skewed numerical features"*; *"Aggregated features: TotalSF, Total_Bathrooms, Total_porch_sf"*; *"Outlier removal (5 identified data points)"*; stacking — *"Base learners: Ridge, Lasso, ElasticNet, SVR, GradientBoosting, XGBoost, LightGBM"* + XGBoost meta-learner; 10-fold CV (verbatim from Ikram-Saidane README). d2l.ai: *"By training our models to predict log y under squared error loss, we optimize the square of the competition metric directly."*

## Phase 2 — Data acquisition (verified)

Mirror: https://github.com/data-doctors/kaggle-house-prices-advanced-regression-techniques (`data/train.csv`, 1461 lines), via `Invoke-WebRequest`. Verification: **train 1460×81** (Id 1–1460, SalePrice present, mean $180,921, range $34,900–$755,000 — exactly documented; 460,676 B matches Kaggle's 460.68 kB); **test 1459×80**. Top missingness: PoolQC 1453/1460, MiscFeature 1406, Alley 1369, Fence 1179 — the famous NA="feature absent" columns.

## Phase 3 — Our run, the tool end-to-end (every command actually executed)

**1. Ingest** — `ingest --name ames --file train.csv --target SalePrice`: rows 1460 | columns 81 | version 1; **industry: accounting** (sub_domain accounts_receivable…), confidence 0.2.
**Honest finding #1: housing data routed to the ACCOUNTING harness.** No real-estate/housing route fired.

**2. Harness** — `harness ames`: confidence=0.2 | gates: 1 failing of 9 | findings: 9.
- **FAIL (blocker) `missing_gl_or_voucher_id`**: "Dataset lacks any recognizable GL Account code, Voucher/JE ID (BELNR), or Invoice identifier column." Nine accounting gates ran — semantics that don't exist in housing.
- `sota_stat_distribution_skew_and_transforms` (warning): recommends log1p/Box-Cox for **features** — LotArea (skew 12.20), LotFrontage 2.16, MasVnrArea 2.67… **SalePrice never listed** (measured: skew 1.8829 raw → 0.1213 after log). The tool's only `monetary`-tagged column is invisible to the transform audit.
- `core_stat_missing_value_columns` + `core_stat_sentinel_string_columns`: PoolQC 99.5% "na", Alley 93.8%, MiscFeature 96.3% — correctly detect something odd, **but treat absence-semantics as a data-quality defect**.
- `core_stat_class_imbalance` (warning): **misfired on the regression target** — "SalePrice, minority_share 0.0, positives 1460, negatives 0" (a binary screen on a continuous target).
- `core_stat_sentinel_numeric_columns` (warning): false positives — OverallCond=5 (56%), BedroomAbvGr=3 (55%) are ordinal modes, not sentinels.
- `sota_stat_collinearity_and_target_leakage`: OverallQual→SalePrice ρ=0.79/0.81, GarageCars↔GarageArea 0.88; **no leakage suspects (correct)**. Benford: correct applicability refusal. Entropy: `Id` correctly identified as unique key.

**3. `check --name ames --target SalePrice` → EXIT CODE 2 (BLOCKED).** Verbatim: "BLOCKED - ames: 1,460 rows, target='SalePrice', domain=accounting / BLOCKER missing_gl_or_voucher_id…". **Honest finding #2: the tool's own gate says this dataset "must not be modelled" — on a false domain-routing positive. A gate-obeying user stops here.** (Positive: `check` correctly excluded `Id` from safe features; zero false leakage positives.)

**4. `prep suggest ames`:** six × `sentinel_to_null` (Alley, MasVnrType, FireplaceQu, PoolQC, Fence, MiscFeature), two × `parse_dates`, one `split_train_test`. **Honest finding #3: the top prep suggestion is backwards for Ames** — winners turn "NA" into the category "None"; the tool recommends erasing it into null.

**5. Split** — `prep split ames --target SalePrice`: 1168 train / 292 test, seed 0, manifest hash `59fa43fd…`.

**6. Training:** features = the 79 safe columns; pool = naive + linear (default) and +LightGBM (`boosting: true`). Two target variants: **A = raw SalePrice**; **B = log(SalePrice) via the tool's own `prep apply log_transform`** → version 2, verified by `explain ames --from 1 --to 2` ("SalePrice: reference_quantile_cdf distance 0.999 [warning]").

**7. Verification:** `prep verify-training` → verified; `train --verify-run` → verified, byte-identical prediction replay; `runcard ames --version 1` full markdown evidence card. **The holdout ledger worked**: runs 2–4 on a manifest printed "the sealed test partition has now been scored N times… treat the first run's test estimate as the unbiased one."

**8. Scoring with the exact competition metric** (RMSE of log) from each report's sealed 292-row test predictions. Naive baselines: **train-median 0.42654**, train-mean 0.42497 (consistent with abvnithish's 0.4166).

## Phase 4 — The comparison

### Results table (competition metric = log-RMSE)

| Run | Config (all = the tool) | Selected | log-RMSE (292-row held-out) |
|---|---|---|---|
| Naive baseline | train median | — | **0.42654** |
| **A1** | default pool (naive+linear), **raw** target | linear | **0.26004** |
| A4 (Id probe) | A1 + Id included as feature (naive-user mistake) | linear | 0.25804 — **no flag from the trainer** |
| **A2** | + boosting, **raw** target | lightgbm | **0.14709** |
| **B1** | default pool, **log** target | **naive (fallback!)** | **0.42420** |
| **B2 — best tool run** | + boosting, **log** target | lightgbm | **0.14391** |
| B3 | B2 + tool's `discover` feature proposals | lightgbm | 0.14391 (no change) |
| Anchor (mine, not the tool) | sklearn `LassoCV` on log target, same split | — | 0.14847 |
| **Strong human workflow** | Serigne stacked ensemble (2017) | — | **0.11924** (public LB) |
| **Best documented public** | Ikram-Saidane stacking (2026) | — | **0.11464** (public LB) |

Caveat, honestly: our scores on OUR 292-row split; LB anchors on the 729-row public half — same scale, not identical eval sets.

### "Deep waters" measure

```
depth = (our_RMSE − best_public) / (naive − best_public) = (our_RMSE − 0.11464) / 0.31190
```

| Run | Raw gap | **Depth** |
|---|---|---|
| **B2 (best tool run)** | +0.02927 | **9.4%** (90.6% of naive→best-public distance covered) |
| A2 | +0.03245 | 10.4% |
| A1 (tool default) | +0.14540 | **46.6%** |
| B1 (default pool, log target) | +0.30956 | **99.2% — at naive level** |

Against Serigne (0.11924): B2 depth = **8.0%**; B2 ≈ 14.4% typical relative error vs winners' ~11.5–11.9%.

### What the gates caught — honest answer: for *score*, almost nothing; for *process*, real things

**Caught (real value):** sealed split + holdout ledger (policed my own repeat scorings), byte-exact replay verification, runcard evidence trail, `Id` correctly tagged by `check`/dict (but NOT enforced in the trainer — A4 probe: trainer happily used `Id`, no flag, exit 0). No false leakage positives on legitimate features.

**Not caught / wrong:**
- **The famous GrLivArea outliers (Ids 524, 1299 — verified in the data) were flagged by NOTHING.** No outlier screen exists; winners remove them (Ikram: "Outlier removal (5 identified data points)").
- The accounting misroute produced a false **blocker** that halts a compliant user (exit 2).
- The NA-semantics advice points opposite to winning treatment.
- The skew audit ignores the target — the one transform that defines this competition.

### Itemized gap: what the winners did that the tool doesn't

1. **Log-target convention**: no notion of it (native metric raw; target absent from the transform audit). Measured worth: 0.0032 with boosting — but see #2.
2. **A working linear model**: the fixed 160-iteration GD linear candidate **cannot fit the log target** — validation MAE 0.41279 vs naive 0.32268 → the tool correctly fell back to the constant (B1 = 0.4242). **The single most damning number in this report.**
3. **Semantic NA imputation** (NA→"None" category): winners keep absence; the tool suggests erasing it.
4. **Ordinal encoding of quality scales**: the tool one-hots top-16 categories (order lost); winners treat Ex/Gd/TA and OverallQual as ordinal.
5. **Feature engineering** (TotalSF etc.): the tool's deterministic `discover` added measurably nothing (B3 = B2 exactly).
6. **Outlier handling**: absent entirely (nothing fired).
7. **Stacking + hyperparameter tuning + 10-fold CV**: winners stack 7 base learners + meta-model and tune; the tool's pool is naive/linear/LightGBM with FIXED hyperparameters (LightGBM 120 rounds, lr 0.05, `regression_l1`) and one inner split. **This is where the last ~0.02–0.03 lives.**

### What would close the gap WITHIN the tool's philosophy

- **A working regularized linear candidate (e.g., LassoCV) in the default pool**: my 5-line anchor scored 0.14847 on the identical split — would take the DEFAULT pool from 0.4242 (B1) to ~0.148, **closing ~89% of the default-pool gap**, and beats the tool's boosted raw-target run. Cheapest, highest-leverage, fully deterministic. sklearn is already a stamped trainer dependency.
- **A "skewed-target transform" gate**: the skew audit already computes per-column moments — including the pinned `monetary` target and suggesting the already-registered `log_transform` action is nearly free. Measured effect on A2: 9.8% of its remaining gap (0.14709→0.14391) — **but only safe after fixing the linear candidate**, since with today's default pool the log target WORSENS the result catastrophically (0.26004→0.42420). A gate without the model to exploit it is a trap; this report measured both directions.
- An **outlier-review finding** (GrLivArea-class point screening) and **NA-as-category semantics** would match winner practice; isolated effects [UNVERIFIED] here.
- **Stacking/tuning** to close the final ~0.029: outside the current philosophy — honest framing: that last 9.4% of depth is where the tool's philosophy ends and Kaggle-craft begins.

### Verdict — how deep in the water are we?

The depth depends almost entirely on which door you enter through. The tool's **default** workflow is in serious water: misrouted to accounting, halted by a false blocker (exit 2), best no-extras config at 0.26 log-RMSE — 46.6% down from naive, barely halfway out of the shallow end. The **fully-loaded** tool (boosting extra, operator who knows the Ames log-target convention and applies the tool's own `log_transform`) reaches **0.14391** on an honest sealed split — ankle-deep, **9.4% depth**, ~0.029 raw log-RMSE (~2.9 points of typical relative error) behind the best documented public scores, while comfortably beating a quick tuned Lasso anchor. The gates that are the tool's identity mostly did not help the *score* here — no outlier screen for the famous Ames outliers, backwards NA advice, no target-skew guidance, one false domain blocker — but the evidence machinery (sealed splits, holdout ledger, byte-exact replay, runcards) worked flawlessly and is genuinely better than what most Kaggle notebooks do. **One-line summary: with its boosting extra and the right operator knowledge, AgentML Studio lands in the top-decile-of-effort band (~0.144 vs winners' 0.115–0.119), but its default configuration is at less than half the distance, and the two cheapest fixes — a real linear solver and a target-skew gate — would close most of the gap between those two states without betraying its deterministic philosophy.**
