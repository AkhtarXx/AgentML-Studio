# KC15 — Rossmann Store Sales (BLIND Protocol): Tool 0.20614, Winner 0.10021
**Worktree:** `kc5-blind-b` · Blind protocol observed: no winner material until Phase 3 seal (one accidental repo-description exposure disclosed and quarantined).
**Session:** ses_d93a4f0a8ffeX6pwxSFRYB1X7t · **Date:** 2026-12-13

## THE RESULT
| Arm | Sealed RMSPE |
|---|---|
| RAW-L1 (no store join) | 0.42678 |
| LOG-L2 (no store join) | 0.41063 |
| LOG-TW (no store join) | 0.41016 |
| **STORE-TW (store.csv via `relate` + log1p + Tweedie)** | **0.20614** |

**The store-join arm HALVED the error** — the tool's relational path alone is −49.7%. Inner selection (TW < L2 < L1) matched sealed ordering: the tool's own recommendation was its best arm.

## Gap decomposition (measured on our own predictions)
| Rung | RMSPE | What it is |
|---|---|---|
| No store info | 0.41016 | The tool's non-joined best |
| **+ store attrs via relational** | **0.20614** | The tool's sealed number — relational join = −49.7% |
| + metric correction (shrink 0.935) | 0.19456 | −0.0116, RMSPE-optimal alignment |
| + perfect per-store calibration | ≈0.151 | Between-store std 0.1372 dominates |
| + capacity/masking (public-script floor) | ≈0.118 | 120 rounds vs high-capacity |
| **Winner (Gert Jacobusse)** | **0.10021** | Per-store rolling stats + 20-model ensemble |

## What the tool CAUGHT blind (all verified)
1. **The Customers trap** — TS_GATE_05 blocked it; check exit 2; prep suggested dropping it; trainer excluded it. "The famous trap settled from data, not from winners."
2. **The zero-inflation metric trap** — TS_GATE_04 recommended WAPE/MASE/RMSSE matching the RMSPE zero-exclusion convention
3. **Reverse-chronological storage** — TS_GATE_02 blocker, its own sort remedy, gate-resolution tracked
4. **The winning objective recommendation** — Syntetos-Boylan classification recommended "LightGBM with log1p or Tweedie" = exactly the winning arms
5. **Holdout ledger** — metered every consultation, warned on repeats
6. **Replay verified** — byte-identical

## What it MISSED (the measured gaps)
1. **Store (1,115 distinct) rides as plain numeric** — the per-entity signal that decides the comp is invisible to its typing rules (1000-cap + packed-int rule)
2. **No grouped rolling aggregates** — the winners' #1 feature family (per-store × dow × promo × window)
3. **No metric alignment** — shrink 0.9351 → −0.0116 free
4. **O(k²) cross-series audit crashed** (IndexError on unequal-length stores) — patched, but uncapped at 1,115 entities
5. **Suggest didn't wire TS findings** — no log1p proposal (skew 0.77 < 1.2 bar), no sort_rows, no year part
6. **No auto-applied Open==0 masking** — TS_FINDING_04 gave the advice but the tool didn't act on it

## Fix priorities from Rossmann (the winners' DNA in the tool's vocabulary)
1. Entity/group columns → native-categorical regardless of cardinality
2. **Grouped rolling aggregates** in the derived vocabulary (causal, by entity × features × windows)
3. Metric alignment (fit shrinkage on inner validation)
4. TS findings → prep suggest wiring + auto-apply masking
5. O(k²) audit cap by entity sampling + capacity raise
