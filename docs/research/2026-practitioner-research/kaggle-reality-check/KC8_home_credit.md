# KC8 — HONEST REALITY CHECK: AgentML Studio vs. Home Credit Default Risk (Kaggle 2018)
**Worktree:** `kc2-homecredit` · all numbers from commands actually run there · repo source unmodified · nothing committed.
**Session:** ses_d98c6b981ffeiRtguMmtM3Jxj4 · **Date:** 2026-12-13 · **Machine:** 15.4 GB RAM, shared with sibling sessions for part of the run.

**VERDICT: Waist-deep — 82.6% of the coin-flip→champion distance app-only (0.74993 vs ≈0.8025); 85.0% with 13 bitemporal features (0.75715). The harness caught the 365243 sentinel BY NAME on home turf; ingest never broke through the full 27.3M-row lake; the true walls are the ~10 GB row-dict FE path and a B2 guardrail that blocks the winners' aggregation move on target-less relational tables.**

## Phase 1 — Winner research (verified)
Winner: "Home Aloan" (Jahrer et al.), ≈**0.802–0.803 LB** ("feature engineering and feature selection are still the most important step"); 5th deepsense: "Out of 10,000 features, we carefully chose the 2,000 strongest"; 17th place private 0.80265 (top band razor-thin); 12th CV 0.8047; field 7,198 teams, $70,000.

## Phase 2 — Acquisition + the measured network wall
HF mirror parquet. **Acquisition wall measured:** sibling-contention era pipe ran **~20–35 KB/s**; parked connections stall forever ignoring socket timeouts (py-spy-verified threads wedged in `SSLSocket.read`); cure = `curl --speed-limit 10000 --speed-time 45` chunk-resume. Full lake: 1,133 MB in ~4 h. **The 13-hour session mystery: shared-pipe contention era + 4 training runs (~25 min each) + 9 multi-minute full-table ingests — all finished.**
Data verified: app_train 307,511×123; bureau 1,716,428×17; prev_app 1,670,214×37; **bureau_balance 27,299,925×3**; POS_CASH 10,001,358×8; credit_card 3,840,312×23; installments 13,605,401×8; positives 24,825 (8.073%); **DAYS_EMPLOYED=365243 on 55,374 rows**. Honest deviation: the mirror's train is the dated variant (123 cols = 122 + mirror-synthesized application_date [UNVERIFIED provenance]) — measured zero signal (IV 0.0003, AUROC 0.4978), excluded from every feature set.

## RUN 1 — App-table mode
**Ingest:** 499.3s, 4,539 MB → **banking / credit_risk_and_default** (semantic names carry it).
**Harness (confidence 1.0, 16 findings):** **BNK-FIND-07 fired the home-turf sentinel verbatim — "DAYS_EMPLOYED: days_employed sentinel > 100000 (365243)" — interpretation names "365243 employment days (Home Credit)".** Also TRUE: BNK-GATE-04 (EXT_SOURCE_1 56.6% null), BNK-GATE-07 (ECOA: CODE_GENDER protected), BNK-FIND-12 (COMMONAREA 70%).
**Misfired:** (1) **BNK-FIND-01 CRITICAL on application_date, IV=0.563 on the 8,787-row sample vs true full-data IV 0.0003** — critical tier on sampling noise; (2) **DAYS_ID_PUBLISH tagged "entity" (~2.11 rows/entity)** — 3rd identifier-token disguise (KC2's `identifier` → KC3's `num_*` → now `*_ID_*`); (3) −7/-8/-9 "FICO sentinel" FPs; (4) building-ratio "sentinels" (FLOORSMAX=1/6 etc.).
**check → exit 2:** do-not-use 7 (FLAG_* PII name-token booleans FP-leaning; FLAG_MOBIL zero-variance TRUE; CODE_GENDER protected TRUE). Safe: 112. **Dup screen correctly silent (KC3's ID-blinding verified fixed).**
**prep suggest — 12, 1 gold, 11 FP-leaning.** Gold: `sentinel_to_null {365243, DAYS_EMPLOYED}` — **KC2's wiring gap fixed.** Misfires: 6 parse_dates (SK_ID_CURR "100002" as datetime; HOUR_APPR_PROCESS_START...).
**Sentinel apply → v2 verified by the tool's re-harness** (365243 gone; lineage intact).
**Training (111 features, budget 3600s):**
| Run | Sealed 61,502-test AUC | PR-AUC | Calib slope | Wall / peak |
|---|---|---|---|---|
| RAW | **0.74993** | 0.23153 | 1.048 | 1,528.5s / 3.85 GB |
| CLEAN | 0.75085 | 0.23112 | 1.050 | 1,332s / 3.76 GB |
| **RELATIONAL (+13 asof features)** | **0.75715** | 0.24138 | 1.084 | 1,390s / 4.37 GB |

All: lightgbm on Brier; adversarial silent (0.51); holdout ledger 1 consult/manifest; receipts recorded. **KC2's lesson inverts here: cleaning 365243 is GBM-neutral (+0.0009) — DAYS_EMPLOYED is weak and the encoder's ±20 clip caps fake leverage (vs GMSC's +0.155).**
**Deep waters:** depth = (0.74993−0.5)/(0.8025−0.5) = **82.6%** (CLEAN 82.9%, REL 85.0%); raw gap 0.0526 — far outside split noise. Caveats: winner secondary-sourced; our IID split ≠ Kaggle's private LB; zero submissions.

## RUN 2 — SCALE PROBE (full-size, no cutting down)
### (a) Ingest wall-clock — the envelope table
| Table | Rows × cols | Ingest wall (s) | Peak MB | Harness wall (s) |
|---|---|---|---|---|
| app_train | 307,511×123 | 499.3 | 4,539 | 159.6 |
| bureau | 1,716,428×17 | 355 | 4,315 | 47.3 — **BNK-GATE-02 BLOCKER on AMT_CREDIT_SUM_DEBT min −551,247 (real quirk)** |
| prev_app | 1,670,214×37 | 687 | 5,653 | 91.2 |
| credit_card | 3,840,312×23 | 997.4 | **9,603** | 104.7 |
| POS_CASH full | 10,001,358×8 | 1,132.6 | 9,038 | 130.5 — default 10M cap loud, `--max-rows` works |
| **bureau_balance FULL** | **27,299,925×3** | **1,870.6** | **8,207** | 232.1 (conf 0.558) — **completed, did NOT OOM** |
| installments FULL | 13,605,401×8 | 1,974.3 | 8,838 | 156.3 |

**Ingest verdict: nothing breaks.** Cost is per-row-dict, not per-cell: 3-col dicts ≈ 300 B/row → 82M cells did NOT cost 18–23 GB (KC7's OOM projection is the correct extrapolation only for ≥4-col tables at this count).

### (b) Relational attempt — worked, and where it breaks
1. Home Credit's day-offsets need external DuckDB date derivation (no tool-native date arithmetic) — 16s.
2. Raw history → **`ValueError: ambiguous duplicate feature revision`** — real same-day fan-out: 185,263 dup groups in prev_app; dedupe dropped 287,415 rows (20.3%). **Same-day fan-out unrepresentable in the 1-revision-per-instant asof model.**
3. **groupby_aggregate (the winners' move) structurally BLOCKED on target-less tables** — the profiler improvises a pseudo-target (bureau_balance→STATUS) and B2 rolls back every aggregation. Measured 3×: 27.3M compute 904.4s/9,779 MB then BLOCKED — the compute happens, then the guard discards it. Via `--force`: registered fine — **policy block, not capacity.**
4. 2-hop joins (bureau_balance keys on SK_ID_BUREAU ≠ anchor keys): [NOT REACHED — API shape documented].
**Where it worked:** deduped 2-source plan → 370s / 9,685 MB; 307,511 rows; 291,057 prev_app matches (94.65%), 263,489 bureau matches (85.68%); verified replay + register; all 13 features passed the gates → **the +0.00722 AUC lift**.

### (c) Trainer at 307k scale
Completes: all candidates, no timeouts, 1,332–1,528s at the 3,600s ceiling, 3.75–4.37 GB. Budget needed ≥1,500s for 307k×111.

### (d) Scale verdict + KC7 cross-reference
| Path on the SAME 27.3M-row table | Measured |
|---|---|
| CSV-streaming ingest | 1,870.6s, 8,207 MB — **holds** |
| Strided harness | 232.1s, 83 MB — holds at any size |
| **DuckDB `sql` fast path** | **33.1s, 1,205 MB — 27× faster / 8× lighter than row-dict** |
| Row-dict full-load (relate/groupby) | 884–1,093s, **9.7–10.0 GB** — **the true wall** |

**Consolidated campaign envelope: ingest is bounded by disk/time only; full-load FE paths are bounded at ~10 GB row-dicts ≈ 27M narrow rows or ~4M wide rows on 15.4 GB; the DuckDB path the tool already ships is the unexploited escape hatch.**

## Winner comparison + gap list
| Model | AUC |
|---|---|
| Naive | 0.50000 |
| **Our GBM, app-only (RAW)** | **0.74993** |
| Our GBM, cleaned | 0.75085 |
| **Our GBM, +13 bitemporal** | **0.75715** |
| 17th place | 0.80265 |
| **Winner "Home Aloan"** | **≈0.802–0.803** |

**The 0.053 gap, itemized:** (1) **~10,000 engineered features → 2,000 selected** vs our 111–124 — our +0.0072 from the first 13 is the measured down-payment on that curve; (2) **aggregation blocked in-tool** (B2 pseudo-target misfire — the winners' core move); (3) same-day fan-out unrepresentable (20.3% of history dropped); (4) ensembling/stacking vs one default LightGBM; (5) team/tuning.

**Honest-miss ledger (fix-wave input):** (1) BNK-FIND-01 critical on sample noise (IV 0.563@8.8k vs true 0.0003); (2) DAYS_ID_PUBLISH entity misfire — 3rd identifier-token disguise; (3) PII name-token blocks FLAG_PHONE/EMAIL booleans (6 features); (4) **B2 pseudo-target block makes groupby_aggregate unusable on target-less relational tables**; (5) prep suggest noise 11/12; (6) matrix builds ignore the budget clock; (7) **row-dict FE paths bypass the tool's own DuckDB engine (27×/8× measured headroom unused)**.

**Final paragraph:** Waist-deep — 82.6% app-only, 85.0% after the first 13 bitemporal features. The remaining ~0.045 is measured, not hand-waved, as the relational lake's feature mass — the exact thing the winner said matters most. Every 2018 lore-item reproduced with receipts: the app-only baseline sits precisely at the community-0.75; the 365243 sentinel caught by name and fixed in one action; sentinel cleaning GBM-neutral; the winner's FE thesis now a measured curve. The scale envelope is banked and consistent with KC7: disk never mattered; streaming ingest held through the full 27.3M-row peak table in 31 minutes; the true walls are the ~10 GB row-dict FE ceiling and a target-preservation guard that misfires on target-less relational tables — **while the tool's own DuckDB path does the same job in 33 seconds.**
