# KC14 — Wave 3 Reality Check: FOUR T1-B Classics (Porto, Santander CTP, Allstate, Prudential)
**Worktree:** `kc4-mirrors` · All four registry "kaggle-api [U]" comps turned out zero-cred downloadable. All numbers measured this session.
**Session:** ses_d953bb7b6ffeCwab7bAZqCPK6Y · **Date:** 2026-12-13

## Deep-waters summary
| Comp | Metric | Naive | Tool (sealed) | + winner technique | Winner | Tool depth | Probe depth |
|---|---|---|---|---|---|---|---|
| **Porto** | norm. Gini | 0.0 | **0.29091** | 0.274–0.291 | 0.29698 | **98.0%** | 92–98% |
| **Santander CTP** | AUC | 0.5 | **0.85208** | 0.90551 | 0.92573 | **82.7%** | 95.2% |
| **Allstate** | MAE | 1809.20 | **1185.68** | 1149.20 | 1109.71 | **89.1%** | 94.4% |
| **Prudential** | QWK | 0.0 | **0.55245** | 0.65166 | 0.67938 | **81.3%** | 95.9% |

---

## Porto Seguro: 98.0% Depth — Winner Inside Our Bootstrap CI
- **Tool 0.29091, winner 0.29698, bootstrap CI [0.27468, 0.30768] — THE WINNER IS INSIDE OUR CI** (KC2 pattern again)
- **THE SENTINEL WHIFF:** the famous −1=missing convention (13 columns, 846,458 cells, one at 69.1%) — the sentinel screen flagged 2 columns (1 real cell + 1 zero-cell), MISSING 12/13 carriers. "KC1-style screens do NOT get real work here; the registry hypothesis is refuted by measurement."
- **native_categorical is a TRAP on this comp:** −0.0243 Gini vs one-hot (identical 5-fold) — the wave-3 default that helped Amazon hurts Porto. "Needs arbitration logic or per-comp probing, not a fixed default."
- **Adversarial silent 0.4956** — Jahrer's "leakage-free" claim verified by our own screen.

## Santander CTP: 82.7% Depth — The Fake-Row Artifact MEASURED
- **The fake block is REAL: 100,000/200,000 test rows (50.00%) have ZERO unique values; perfectly separable at AUROC 1.0000 by a row-level unique-hit count.** Max column-wise deviation: +0.0096 — invisible to every column-based screen.
- **KC3's kill test fully executed:** 2016 control = absent (KC3), 2019 positive = 50.00% present (this run). The panel's rejection was right about name-based FPs; a row-level value screen would have earned its keep.
- **Budget cap is a hard stop:** 200k×202 with prework 1197s + full pure-Python refit exceeded 3600s max → pool shipped the constant WITH the correct warning. "Structurally unrunnable at full size."
- **Magic's worth: +0.01236 AUC from count features alone** (raw 0.893 → +counts 0.906).

## Allstate: 89.1% Depth — The Log Trick Worth −36 MAE
- Tool 1185.68, winner 1109.71. **The log1p target transform alone: −36 MAE** (probe: 1149.20 at 94.4% depth). "The trainer flags the skew but has no target-transform op."
- Winner's edge: 81 L1 models stacked; best single = XGB fair(0.7) + (1+loss)^0.25 + interactions.
- No name-token storms on cat/cont names (the KC3 storm was num_*-specific).

## Prudential: 81.3% Depth — Decision Rule Worth +0.099 QWK
- Tool argmax QWK 0.55245. **QWK-optimal thresholds on the tool's own probabilities: 0.65166 = 95.9% depth.** "78% of our gap is argmax-vs-optimal-rounding, not model quality."
- **Wave-5 fixes verified on real data:** prior-ship warning fired (boosting unset → prior + 3 warnings); max_delta_step confirmed stable on real 8-class (no divergence); ledger flagged 2nd consult.
- **Sentinel FP:** flagged 3/13 (a legitimate normalized value) and proposed sentinel_to_null — would have destroyed real signal.

---

## CAMPAIGN-LEVEL FINDINGS (Fix Wave 7 backlog)
1. **`native_categorical=True` default is a per-dataset trap** (Porto: −0.024 Gini; Amazon: +0.016). Needs arbitration, not a fixed default.
2. **Budget cap makes 200k×202 structurally unrunnable** — prework 1197s + refit exceeds 3600s max. Budget-scaled refit params or encoder fast-path needed.
3. **Sentinel screen blind to convention-style sentinels** (−1 carriers on Porto: 12/13 missed incl. 69%−1 column).
4. **Metric-aware decision rules = the two cheapest large wins**: QWK threshold search (+0.099 κ on Prudential) + log-target (−36 MAE on Allstate). Both are post-processing stages.
5. **Selection-metric fragility on rank metrics**: Porto lightgbm won inner brier by 0.00036 — one fold from shipping the constant.
6. **Gate proportionality/inconsistency**: Id blocked differently across the 4 comps (Prudential exit-0, Porto/Allstate/CTP exit-2 — same artifact, different outcomes).
7. **Row-level synthetic-row detection missing and provably valuable**: CTP 50.00% fake, AUROC 1.0 separation, invisible to every shipped screen.
8. **Routing**: 3 of 4 insurance/claims comps missed their harnesses (Prudential→ecommerce-retention, Allstate→general, Porto→general; only CTP→banking).
9. **Wave-3/5 fixes verified on real data**: prior-ship warning, max_delta_step, ledger, prework, native-categorical stamping. String-label screens and sum-identity in force but not exercised (no string targets or count identities in these 4 — honest coverage note).
