# WAVE 8 PLAN — Real Model Families & Ensembling (the user-directed theme)
**Date:** 2026-12-13 · **Directive:** "real models training — XGBoost, Random Forest, time series models, ensemble learning, bagging and boosting etc — real challenge data, real predictions, until SOTA; 200 winners matched"
**Precondition:** Fix Wave 7 merged (1759 tests) · KC12b Colab ladder running (45.84M) · anti-cheat protocol v1 in force (every new capability = TOOL capability, agent never hand-holds a model)

## The measured case for each family (campaign evidence)

| Family | Where winners used it | Our measured gap |
|---|---|---|
| **XGBoost** | Allstate 1st (XGB fair(0.7) + transforms), Prudential 1st (7 cumulative XGBs), Otto/Santander stacks | Pool has LightGBM only; KC12: winner-side XGB variants we can't express |
| **Random Forest** | Santander CTP stack (RF arm), Allstate 2nd ("tuned linear matched XGB — no innate hierarchy") | No bagging-family arm at all |
| **Ensemble/stacking** | Porto 1st (6-model blend), Prudential 1st (median ensembling), Allstate 1st (81 models stacked), KC13b residual gap = "ensembling + feature vocabulary, exactly where the last percent lives" | Single-candidate selection (KC13 finding #5, KC14 finding, KC15 finding) |
| **Bagging (seed-averaging)** | Standard winner tooling (32-bag on Porto) | None |
| **Time-series classics** | Rossmann 1st/2nd (per-store rolling stats + trend extrapolation); KC15: our raw arms LOST to a per-store-mean lookup | Trainer TS path = LightGBM only; forecast cmd has baselines but trainer TS pool has no classical arms |

## The fixes (each = tool capability, priced by a KC number)

1. **XGBoost pool arm** (new optional extra `boosting-xgb`; deterministic: n_jobs=1, seed pinned, fixed versions; inner-selection competes with LightGBM/linear like any arm). Evidence: 20+ winner solutions across KC1-KC15.
2. **Random Forest pool arm** (sklearn — already a dep via `notebook` extra; n_jobs=1 + seed pinned for replay). Evidence: CTP stack, Allstate 2nd.
3. **Ensembling (3 tiers, all validation-only)**:
   - **bagging**: N seed-replicate refits of the selected arm, average (deterministic seed list)
   - **blend**: convex combination of pool arms, weights fit on inner-OOF predictions (logloss/metric-optimal, bounded simplex)
   - **stacking**: level-1 linear/logistic on inner-OOF arm predictions
   All inner-validation-fitted, recorded in artifacts, replay-verified. Evidence: KC13b residual 0.0042 = ensembling; Porto "2 single models would have been enough"; Allstate 81.
4. **Trainer TS classics**: seasonal-naive, per-entity mean/median, drift — as POOL ARMS in the timeseries trainer path (pure-Python, deterministic; no new deps). Evidence: KC15 gap ladder — per-store-mean 0.2916 vs our raw 0.4102 (these arms would have been selected over the GBM on raw features and are the base winners' features are built on).
5. **Convention-sentinel rework (value-centric)** — W4-B measured FAIL on real Porto: per-column >20% bar too strict (only 2/13 carriers clear it; ps_reg_03 misses at 18.1%). New rule: same out-of-band VALUE appearing as marker in ≥3 columns (share ≥ a LOW bar, e.g., 1-5%) = convention; per-column dominance no longer required. Unit fixture re-encoded from MEASURED Porto shares (69/45/18/...), not the invented 30-70%.
6. **Binary logloss selection** (KC12: the one comp whose metric is logloss couldn't select on it).
7. **String-categorical code maps** (KC12: 26 hex columns → top-16 one-hot 469-col matrices; code-mapping cuts matrix memory ~50× and unlocks interactions).
8. **Capacity knobs** (rounds/leaves/lr configurable; KC15 "fixed 120×31 single-thread").
9. **Metric-coupled arbitration documentation + auto-metric-suggest** (KC13b: logloss→one-hot, QWK→native; KC14 Porto: brier margin 0.00036 on a Gini comp).

## Execution plan
- **Batch A (trainer pool: XGB + RF + ensemble tiers)** — one agent, trainer.py + tests; heavy review (pool semantics, determinism, replay).
- **Batch B (TS classics + capacity knobs)** — one agent, trainer TS path + derive.
- **Batch C (screens/sentinel rework + logloss + code-maps)** — one agent, sota_stats + trainer encoder.
- Independent reviewer (R14) → merge → push → **Wave-4/5 re-runs measure each** (Prudential ensembling band, Porto blends, Rossmann TS arms, Allstate XGB, CTP RF).
- **Colab queue after KC12b:** Criteo trainer rungs at full scale (already in ladder), then registry T3 zero-cred big comps (Higgs 11M full, etc.) — 200-comp goal scoreboard tracking.

## Success metric
Campaign scoreboard: comps at winner-level (≥95% depth) goes 5 → 12+ after waves 7-8; every wave's fixes priced by a measured gap, re-measured by the tool, blind where new comps.
