# KC13 — Prudential Life Insurance (BLIND Protocol): Tool 0.5734, Winner 0.6794, Oracle-decode 0.6780
**Worktree:** `kc5-blind-a` · Blind rules observed: NO winner material searched/read/used until Phase 3 commit.
**Session:** ses_d93a4f0adffe0LgM0JtLLMVnPW · **Date:** 2026-12-13

## THE RESULT (committed blind, then compared)
| | QWK |
|---|---|
| Tool blind (argmax decode) | **0.573370** |
| Same model + round(E) (zero-parameter ordinal decode) | 0.616485 (+0.043 for free!) |
| **Same model + oracle 7-threshold tuning** | **0.677970** (5th-8th place territory!) |
| Winner (Gábor S: cumulative binary + QWK cutoff optimization) | **0.67939** |

**~99% of the gap is the DECODE RULE, not the model.** The tool's single LightGBM with threshold optimization is 0.67797 — the winners' shared core trick is QWK-optimal threshold search, not better models.

## What the tool CAUGHT (all verified live, blind)
1. **Budget starvation at 600s**: pre-work ate the deadline pre-iteration; killed candidate; loud, correct prescription (the KC7 pattern)
2. **Multiclass pool degeneration**: the KC10 trap, disclosed with THREE named warnings instead of silently shipping QWK=0
3. **Holdout-ledger**: flagged the 2nd sealed-test consultation — "the same overfitting lesson the winners learned the hard way, enforced by default"
4. **Adversarial validation**: AUC 0.4967, silent — split integrity proven
5. **Byte-identical replay** (verify-run: verified)
6. **Honest modeling**: sealed logloss 1.1163 < inner 1.1517 (no inner-split overfit)

## What the tool MISSED (ranked)
1. **No QWK/ordinal metric anywhere** — selection_metric offers brier/auc/mae/rmse/logloss only
2. **Argmax decode costs ~0.04 QWK vs a fixed ordinal decode, ~0.10 vs tuned** — the single dominant miss
3. **No threshold optimization** — the one trick shared by 1st, 2nd, 4th places
4. **No ordinal formulations** (cumulative "Response>i" binary pool)
5. **No ensembling/stacking** — single-candidate selection vs 4-16 model blends
6. **No feature vocabulary** — keyword sums, NA counts, BMI×Age interactions
7. **No insurance domain** (routed to ecommerce CLV/RFM — harmless but no leverage)
8. **Minor FP**: sentinel screen flagged a legit rational-fraction mode (3/13)
9. **Deadline footgun**: `deadline = start + budget` with unbudgeted pre-work

## The single fix that closes the gap
Add `selection_metric: "qwk"` + a post-fit **ordinal decode step** (thresholds fit on inner-validation by greedy coordinate search, recorded in the artifact, replayed by verify-run). On the evidence: converts 0.5734 → ~0.66-0.678 — the winners' shared core trick — without touching the tool's no-leakage philosophy.
