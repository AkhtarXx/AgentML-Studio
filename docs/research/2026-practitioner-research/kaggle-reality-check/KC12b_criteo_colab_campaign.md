# KC12b — The Criteo Colab Campaign (v1-v4): 66% → 84% Depth via Two Dead Walls + One Capacity Unlock
**Machine:** Colab high-mem 50.99GB / 8 CPU / 226GB disk (user's compute units; CLI-driven via WSL, ADC headless) · **Code ladder:** 5b7232c → 87bd74a → 7257ded (wave-8/9 tree) · **Data:** authentic 45,840,617×40, MD5-verified vs the winners' README (`df9b1b37…`), re-verified on the VM · **Anti-cheat:** every number tool-produced, replay-recorded, ledger-metered

## The four passes, each a finding

**v1 (broken prep, 3 operator bugs — all mine, disclosed):** comma/CRLF header on a TAB body; ingest's **10M default row cap discovered** ("pass --max-rows N"); TrainingConfig requires task/features, forbids extras. The 10M ingest itself completed in 2068s on 51GB — the locally-fatal size, first wall-test pass.

**v2 (full 45.84M, clean TSV):** write 11.19GB / 45,840,618 lines EXACT ✓ → scan ✓ → harness ✓ → profile ✓ → **run card ✓ (FIX-10's streaming hash validated at full scale)** → 💀 exit 137 in the save-receipt PK pass. **The SECOND WALL, pinned: `datalake.py:1508 pk_duplicate_findings(get_snapshot_rows)`** — ~3.9KB/row × 45.84M = ~178GB; the 10M rung had passed because 39GB FIT in 51GB, not because the path was flat. The version commits first → **the full dataset stayed durable in the lake.** → Wave-9 hotfix (merged `cc4370f`): streamed save-receipt, **47MB @1M** vs ~3.9GB, byte-identical findings.

**v3 (pre-wave-8 tree, full-lake verify):** DuckDB on the full version — **45,840,617 rows / 11,745,438 clicks = KC12 parity EXACT.** Trainer rungs on 469-col one-hot matrices: 1M AUC 0.7174, 2M 0.7156 — **both at the 20/15 cell-tier refit: the tier-scaled capacity cost −0.036 AUC vs full** (KC12's 500k full-capacity 0.7536); 5M timed out → naive. Envelope moved: 500k local → 5M Colab.

**v4 (wave-8/9 tree, xgboost 3.4.1):** the code-maps live — 1M rung matrix **345.6M → 63.2M cells**; **time-aware refit (fix 8) kept 120/31 with estimate 677s** (2M: 126.4M cells, 1393s estimate, kept 120/31 — the Porto-regression fix field-validated on both rungs, decisions recorded + replayed).

## The sealed ladder (same splits as v3, ledger-metered)

| Model | logloss | Depth vs winner 0.44463 | Note |
|---|---|---|---|
| Naive constant | 0.569534 | 0% | KC12 anchor |
| KC12 local 500k (120/31) | 0.487018 | 66.1% | old wall era |
| Era LR+hashing @ 45.8M [V] | ≈0.46881 | 80.9% | full-scale linear anchor |
| **v4 Criteo 1M (120/31, 79-col)** | **0.467242** | **81.9%** | AUC **0.780** (was 0.754); beats the era's full-scale linear on 2.2% of the rows |
| **v4 Criteo 2M (120/31)** | **0.464185** | **84.3%** | AUC 0.780; brier 0.1505 |
| 3rd place (beile) [V] | 0.44610 | 98.9% | |
| 2nd (Jahrer/Lee) [V] | 0.44527 | — | |
| Winner "3 Idiots" FFM [V] | 0.44463 | 100% | |

**XGB arm probe @1M:** competed in the pool (xgboost 3.4.1, deterministic settings) — **lightgbm won inner selection** (identical final scores = the same selected model; the arm's honest loss on this shape). The 5M rung remains **budget-capped** (`budget_seconds` max 3600 binds before RAM or the tier at 5M×79) — the next wall is the BUDGET CAP, not memory.

## Scoreboard move: Criteo 66.1% → **84.3%** depth

The gap decomposition held: KC12 priced (1) hash-interaction capacity — the code-maps unlocked the native categorical path (469→79 cols); (2) scale — 500k→2M is worth −0.023 logloss measured; (3) the tier/capacity cost — the time-aware refit restored full capacity. Remaining to the winners: FFM full-cardinality interactions + 45.8M full-scale + ensembling (KC13b: "where the last percent lives").

## Operational lessons (product backlog)
1. **Colab sessions are ephemeral:** the recycled session wiped the 11.19GB lake + run JSONs (~25 min to rebuild: download ~3 min at Colab network + ingest 35 min + rungs). Results must be extracted before session release; a `colab download` of state files after each phase is the pattern (KC12b lost only the 10M probe to this).
2. **The budget cap (le=3600) is the next Criteo wall** — big-RAM machines want bigger budgets (wave-10 candidate: configurable cap with disclosure).
3. **10M default ingest row cap** — document/raise via --max-rows (already disclosed in v1).
4. The 10M trainer rung never completed (session died mid-ingest at restart) — future session can rerun via this script: `colab/kc12b_v4.py` (idempotent, reuses the state file).
