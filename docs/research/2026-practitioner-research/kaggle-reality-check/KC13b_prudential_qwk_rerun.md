# KC13b — Prudential QWK Re-run (Wave-4 Field Test #1): 0.5734 → 0.6752 = 99.4% Depth
**Worktree:** `kc5-blind-a` (KC13's sealed split reused byte-identically: 47,505/11,876, manifest `0fb6785f…`)
**Code:** wave-7 @ `5b7232c` · same 2400s budget · boosting=true · knobs: `decision_rule` (trainer.py:183), `selection_metric="qwk"` (trainer.py:103) · thresholds by greedy coordinate search on INNER validation (`_fit_qwk_thresholds`, trainer.py:800, 129-candidate grid, 3 passes) · recorded in `artifact["decode"]` (:2572) + `decision_rule_report` (:2863) · replayed by verify (:3002-3004)

## THE LADDER (external scorer, sklearn parity <1e-12; trainer-recorded QWK matched ≤2.2e-16)

| Decode rule | Sealed QWK | Δ vs argmax | Depth vs winner 0.67939 |
|---|---|---|---|
| (a) argmax (baseline reproduction) | 0.574387 | — | 84.5% |
| (b) round_expected (zero-parameter!) | 0.617039 | **+0.0427** | 90.8% |
| (c) **qwk_optimal + selection_metric="qwk"** | **0.675227** | **+0.1008** | **99.4%** |
| KC13 BEFORE (wave-6, sealed) | 0.573370 | — | 84.4% |
| KC13 in-sample oracle (upper bound) | 0.677970 | +0.1046 | 99.8% |
| Winner (Gábor S) | 0.679390 | — | — |

**Total gain: +0.1019 QWK — closing 96.1% of the winner gap (residual 0.0042).** The honest thresholds (inner-validation fit) capture 97.4% of the in-sample oracle's delta. KC13's prediction ("99% of the gap is the decode") — DELIVERED, at the top of the predicted band.

## Verification — PASSED
- `--verify-run model_run_w7_qwk.json` → **verified**: refit + thresholds re-applied, prediction hash + array equality + every score (incl. QWK 0.675227) byte-identical
- **Bonus drift-proof:** KC13's original wave-6 artifact (`model_run_2400.json`) also replays **verified** under wave-7 — the only behavioral change is the identified arbitration flip

## Two wave-7 behaviors the docs must carry forward
1. **The arbitration is METRIC-COUPLED and it matters:** under logloss, one-hot won the inner (1.150980 vs native 1.151689 — KC13's run WAS the native arm); under `selection_metric="qwk"`, native won (inner QWK 0.546701 vs 0.544196). **Encoding arm and decode now move together** — this shifted the argmax baseline +0.001 vs KC13 (fully attributed via the byte-identical wave-6 replay).
2. **Search-resolution calibration:** the capped greedy search reaches 0.677027 in-sample vs KC13's finer oracle 0.677970 — **the determinism cap costs ≤ ~0.001 QWK** (priced honestly).

## Other findings
- **Accuracy/QWK dissociation made visible:** round(E) accuracy 0.2605 vs argmax 0.6039 while QWK rises +0.043 — the decode trades accuracy for ordinal agreement, the whole point of the metric.
- **No new screens fired:** the KC13/KC14 sentinel FP (Product_Info_4's 3/13 rational-fraction mode) is GONE this run; no synthetic-row findings; adversarial silent 0.4967.
- **Ledger: 8 consults** (5 train_final_scoring + 3 verify_replay — KC13's 3 + this re-validation's 5), every one flagged in every run's report.
- **Correction for the record:** KC14's "81.3% before" was a different-split fixture number; KC13's actual sealed-split before-depth was **84.4%** (0.55245 was KC14's separate mirror run).

## The remaining 0.0042
Ensembling (winner: 7 cumulative XGBs + median) and feature vocabulary (target-statistics features) — **exactly where KC13 said the last percent lives, and the honest measurement now puts a floor under that claim.**
