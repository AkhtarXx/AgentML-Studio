# KC14b — Porto Sentinel Re-run (Wave-4 Field Test #2): The Field Test That Caught the Fixture
**Worktree:** `kc4-mirrors` · **Code tested:** wave-7 @ `5b7232c` (the run) → wave-8-B @ `35ff135` (the fix validation, run by the operator post-merge)
**Dataset:** `porto_w4` v1 (raw) / v2 (−1→null), 595,212×59 · split byte-identical to KC14 (seed 42, 476,170/119,042 — the brief's "seed 0" corrected against KC14's stored manifest)

## Result 1 — THE FIELD FAIL (wave-7 code): fixture-passed ≠ real-data-passed
The wave-7 `core_stat_sentinel_convention` (≥3 columns @ >20% share) did NOT fire on real Porto. Measured root cause: **only 2 of 13 −1-carriers clear the >20% bar** (ps_car_03_cat 69.09%, ps_car_05_cat 44.78%; **ps_reg_03 misses at 18.10%**; 10 more below 7.2%). Total: 13 carriers, 846,458 cells — KC14's numbers confirmed exactly. The unit fixture's "8 carriers at 30-70% each" encoded a Porto that does not exist. **This is the campaign's clearest demonstration of why field tests exist (LAW 0).**

## Result 2 — THE FIX (wave-8 B, `6b97a09`/`35ff135`): FIELD-VALIDATED on real Porto
Post-merge validation by the operator on a FRESH raw ingest (`porto_conv_check`, v1):
- `core_stat_sentinel_convention` **FIRES** on real Porto ✓ (was silent on wave-7 code)
- `prep suggest` proposes **`sentinel_to_null {"sentinals": [-1], "columns": [ps_car_03_cat, ps_car_05_cat, ps_reg_03, ps_car_14, ps_car_07_cat, ps_ind_05_cat, ps_car_09_cat, ps_ind_02_cat, ps_car_01_cat, ps_ind_04_cat]}`** — value pre-filled, reason citing the cross-column convention with the KC14/W4-B evidence strings ✓ (was 0 carrier proposals)
- Sampling caveat, measured: the sampled harness names **10 of 13** carriers — the 3 omitted (ps_car_02_cat, ps_car_11, ps_car_12) carry **11 cells total** (5/5/1) and vanish in the strided sample. Immaterial for the repair (99.999% of affected cells covered); the full-scan path names all 13 (W8-B's fixture asserts it).
- The wave-8-B value-centric rule: ≥3 witnesses @ ≥1% + all out-of-band carriers join at any share — Porto's 5 real witnesses (69.09/44.78/18.10/7.16/1.93) all qualify

## Result 3 — THE REGRESSION wave-7 shipped: time-blind refit tiering (→ W8-A fix 8)
Sealed on v1: **0.28110** vs KC14's 0.29091 → **−0.00982** (depth 94.7% vs 98.0%; winner still inside bootstrap CI [0.26381, 0.29787], barely). Attribution (the only end-to-end diffs are wave-7 fields): **the budget-scaled refit's cell-tier downscaling** — 54.76M matrix cells > the 20M tier → refit ran **40/15 instead of 120/31** while the run left **1896s of budget unused** (KC14 proved 120/31 completes in 2379s total). "The tier is cell-count-based and time-blind." → **W8-A follow-up fix 8 dispatched: estimate full-capacity refit time from the inner fit; keep 120/31 when it demonstrably fits (Porto), downscale when it can't (CTP).** The decision stays artifact-recorded → replay determinism preserved.

## Result 4 — The arbitration verdict (forced engagement, documented deviation)
Naturally the arbitration **abstains** on Porto — the encoder types all 57 columns numeric (no code maps; the wave-3 native path keys on code maps) → the tool's Porto pipeline is structurally one-hot, and KC14's −0.024 "trap" existed only in manual probes that bypass the tool's typing. Forced via the wave-7 `entity_columns` field (14 `_cat` columns): **arbitration fired and ONE-HOT WON — inner AUC 0.63662 vs native 0.62467 (+0.0239 Gini, matching KC14's manual −0.0243 direction)**. All three unforced inner candidates byte-identical to KC14 (lightgbm inner AUC 0.6364986804549819 — parity proof). **Backlog: integer-coded-nominal typing so arbitration has a natural case** (name-token + shape heuristics, panel-disclosed).

## Result 5 — The winners' cleaning HURTS through this pipeline (honest LAW-0 note)
v2 probe (−1→null on all 13 carriers, the winners' move, applied manually since the screen never proposed it): sealed **0.27763, −0.00347 vs raw v1** (same seed/tier). One-hot keeps −1 as an informative level; the linear candidate collapsed (inner AUC 0.622→0.548). **"Clean the sentinel" is pipeline-dependent advice, not a universal** — the tool's prep must keep proposing (transparency) while the trainer's one-hot treatment makes cleaning optional, measured, per-comp.

## Result 6 — The ps_car_12 false positive (live, unchanged)
`prep suggest` still proposes `sentinel_to_null {"sentinals": [0.316227766], "columns": ["ps_car_12"]}` — 0.316 = √0.1, the column's legitimate modal value (the Prudential 3/13 FP pattern, on Porto). The wave-3 lint's small-set rule doesn't recognize "continuous-looking" modes (it suppressed ps_reg_01=0.9 correctly). **Backlog: dominant-value lint extension.** The convention proposal now sits alongside it, correctly separated.

## Ledger + verification
- `--verify-run` on the primary: **verified** (the 40/15 one-hot refit replays byte-identically)
- Ledger: 3rd manifest scoring warned; **the 0.28110 primary is the first (unbiased) estimate**; probe scorings disclosed as later consults
- Git: 9 KC14-leftover untracked JSONs disclosed (failed kaggle-api stubs, untouched); nothing committed/pushed by the agent

## Scoreboard impact
| | Gini | Depth |
|---|---|---|
| KC14 (wave-6 code, 120/31) | 0.29091 | 98.0% |
| W4-B (wave-7 code, 40/15 tier) | 0.28110 | 94.7% |
| **W4-B + fix 8 expected** | ~0.291 band | ~98% |

The Porto regression is priced and queued (W8-A fix 8); the sentinel gap is CLOSED and field-validated; the arbitration works and picks correctly. The comp itself stays winner-level inside the CI.
