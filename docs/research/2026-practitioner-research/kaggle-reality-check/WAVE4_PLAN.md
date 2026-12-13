# WAVE 4 PLAN — The Proving-Ground Re-Runs (post Fix Wave 7)

**Date:** 2026-12-13 · **Trigger:** Fix Wave 7 merged (QWK decode, metric alignment, grouped rolling, categorical arbitration, entity→categorical, budget-scaled refit, streaming run-card hash, `--append`, drift exit, convention sentinel, synthetic-row detection)
**Design:** Every wave-7 fix meets the exact measured gap that priced it. Each target has a BEFORE number (measured, committed) and a predicted AFTER (from the gap decomposition). Blind protocol where the prior run was blind.

## Targets (ranked by expected depth gain)

| # | Competition | Wave-7 fixes exercised | Before (measured) | Predicted after | Why |
|---|---|---|---|---|---|
| 1 | **Prudential (re-run)** | `decision_rule=qwk_optimal` + `selection_metric=qwk` | 0.57337 QWK (81.3%) | **~0.66–0.678 (96–99%)** | KC13: "99% of the gap is the decode" — oracle was 0.67797 |
| 2 | **Rossmann (re-run)** | grouped rolling + entity→categorical + metric alignment | 0.20614 RMSPE | **~0.15 band** | KC15: between-store std 0.137 dominates; winners' #1 family now expressible; shrink −0.0116 |
| 3 | **Criteo re-ingest @ 45.84M** | streaming run-card hash | ingest DIED at 17.4 GB commit (178 GB extrapolated) | **flat ingest at any size (disk-bounded)** | KC12: "one fix moves 45.8M from impossible to disk-bounded" — py-spy-pinned wall |
| 4 | **Porto (re-run)** | `categorical_strategy=auto` + convention sentinel | 0.29091 Gini (98%) but sentinel whiffed 12/13 + native −0.024 trap | depth holds; **sentinel catches the −1 family; auto avoids the trap** | KC14: "the most famous sentinel dataset in Kaggle history" missed 12/13 |
| 5 | **Santander CTP (re-run)** | budget-scaled refit + synthetic-row screen | 82.7% @100k (200k×202 structurally unrunnable); fake block invisible | **200k completes; screen names the 50% synthetic test** | KC14: hard stop + AUROC-1.0 artifact invisible to every column screen |
| 6 | **Allstate (re-run)** | metric_alignment | 1185.68 MAE (89.1%) | **~1149 (94.4%)** | KC14: log-target −36 MAE direction |
| 7 | **SF Crime full-size governed** | (wave-5 max_delta_step at full scale) | top-19% was an EXTERNAL probe; full-size governed [UNVERIFIED] | **full-size 878k governed number in the record** | P2 re-check: "I'd want one full-size governed re-run before trusting multiclass defaults" |

## Launch protocol
- One agent per target (worktrees, data never in main), full-size data — no cutting down.
- Blind integrity: agents get the plan row + BEFORE numbers only; winner material only after seal.
- Each agent reports: sealed AFTER, depth vs winner, which wave-7 fix moved which part of the gap, acceptance pass/fail per fix (this wave doubles as the wave-7 field test).
- Findings → Fix Wave 8 backlog. The loop continues until state-of-the-art.

## Also queued (not wave-7-dependent)
- **Amazon re-run** (21.2% depth — the weakest): needs HR vocabulary (still unshipped) + group split; arbitration may help. Run to measure wave-7 side-effects.
- **README badge** update after merge (stale 1,492 → post-merge count).
- Registry: next new comps after re-runs (registry `COMPETITION_REGISTRY.md`, T1-A/T2 queue).
