# KAGGLE REALITY CHECK — Master Index
**Date:** 2026-12-12 · **Phase:** Real-competition validation of AgentML Studio
**Question:** Run our tool's full workflow (ingest → gates → EDA → prep → train → predict) on REAL ended-competition data, compare against the REAL winner, and measure honestly "how deep in the water we are."

## Design

Three parallel agents, each owning one real Kaggle competition in a dedicated worktree (`kc-house`, `kc-gmsc`, `kc-santander` — data + datalake live in the worktree, never in main). Every agent must:
1. Research the winner from sources (report 16 leads + webfetch; year + URL + verbatim ≤25 words)
2. Acquire the real dataset from public mirrors (row/column counts verified)
3. Run the tool end-to-end with REAL outputs captured (finding ids, exit codes, scores)
4. Score with the competition's exact metric
5. Compare: our score vs winner vs naive baseline — with defined math ("deep waters" measure)
6. Itemize: what our gates caught / what the winner did that we don't / the honest gap
7. NO fabrication — [UNVERIFIED]/[SPECULATION] discipline enforced

## The Competitions (and why each one)

| # | Competition | Metric | Why it was picked |
|---|---|---|---|
| KC1 | **House Prices (Ames, 2016-)** | log-RMSE | Fully public data; the classic full-cycle regression; tests the metric-fidelity trap (log-target convention our tool doesn't know); famous "50 perfect scores from public Ames" leakage angle (report 16 F13) |
| KC2 | **Give Me Some Credit (2012)** | AUC | The banking harness was BUILT knowing this dataset — the GMSC 96/98 sentinel family is a named screen (BNK-FIND-07). The harness meets its home dataset; 6.7% imbalance → calibration story applies |
| KC3 | **Santander Customer Satisfaction (2016)** | AUC | The SPICY one: the winner exploited the value-uniqueness/fake-rows artifact — exactly the screen our expert panel REJECTED (R1 #14). Tests both the trainer AND our screening philosophy against the thing that actually won |

## Status

| # | Agent | Status |
|---|---|---|
| KC1 | House Prices | ✅ **DONE** — best tool run 0.14391 log-RMSE = 9.4% depth (90.6% of naive→winner distance covered with boosting+log); DEFAULT config 46.6% depth; false accounting-domain blocker; linear candidate can't fit log targets; 2 cheap fixes identified (LassoCV pool + target-skew gate) |
| KC2 | Give Me Some Credit | ✅ **DONE** — 0.86748 AUC vs winner 0.86955 = **0.56% depth** (gap within 1 SE of our estimate; winner inside our bootstrap CI); BNK-FIND-07 caught the 96/98 family BY NAME; the entire gap = winner's ~60 features + 5-model ensemble |
| KC3 | Santander | ✅ **DONE** — 0.8164 AUC (clean) vs winner 0.829072 private = 96.2% discriminability (raw gap 1.27pp < split-to-split spread); uniqueness artifact ABSENT from 2016 data (measured); 3 new home-grown bugs found for fix wave 2 (155-FP num-token identifier storm, duplicate screen blinded by ID, budget starvation) |
| KC5 | Amazon Employee + Otto (W1-E) | ✅ **DONE** — Amazon: 0.83383 RAW / 0.69305 GROUP vs winner 0.92360 = **21.2%/54.4% depth (first decisive loss, ~7 SEs)**; HR harness scored 0.00 on its home comp; Otto: **MULTICLASS WALL — the governed trainer cannot fit >2 classes** (ValueError at trainer.py:243; a mirrored multiclass GBM would be 7.4% depth); fix-wave-3 list: multiclass support, categorical encoding, HR vocabulary, confirmed_features escape for domain rules, suggest-safety on all-categorical data |
| KC6 | Higgs + Titanic (W1-A) | ✅ **DONE** — Higgs: private-LB AMS 3.51994 vs Melis 3.80581 = **7.5% depth (above ATLAS's own tuned TMVA!); OOF threshold 15.45% ≈ Melis's 15.2%**. TWO gate bugs: **Weight label-oracle passed as "safe"** ('s'/'b' string labels silence ALL AUROC screens — one char of encoding = the whole difference) + PRI_jet_num false-blocked (escape-proof). Titanic: 0.80899 in-band; Name/Ticket/Cabin traps BLESSED (3rd instance of the string blind spot); dup fix silent on 193 untagged dups |
| W1-B | Home Credit + full 7-table lake (KC8) | ✅ **DONE** — app-only 0.74993 = **82.6% depth; +13 bitemporal features → 0.75715 (85%)**; 365243 sentinel caught BY NAME ("Home Credit"); **27.3M-row bureau_balance ingested FULL (1,870s/8.2GB — did NOT OOM)**; relational asof join WORKS (+0.0072 AUC); B2 blocks the winners' aggregation move on target-less tables; DuckDB path 27× faster unexploited; consolidated envelope: ingest disk-bounded, FE ~10GB row-dict ceiling |
| W2-C | Bike Sharing (KC9) | ✅ **DONE** — 0.44379 true-task (+31% vs winner 0.33756); **gap fully decomposed: year=41%, casual/registered=50%, blending=9%**; 2nd-place recipe replayed Δ0.0014; Kaggle benchmark bit-exact; **tweedie rec empirically right**; NEW screen gap: numeric sum-identity (count≡casual+registered leaked at 0.022, nothing caught it); raw-UCI routing artifact |
| W2-A | Otto re-run + Don't Overfit II (KC10) | ✅ **DONE** — **WALL DOWN ON REAL DATA: governed multiclass 0.50627, parity with external probe Δ1.4e-4, host NN beaten, per-class Brier shipped**; DOI: brier selection REJECTED a train-AUC-1.0 GBM (+0.083 AUC saved — the overfitting screen worked!); **NEW BUG: adversarial validation silently DEAD on >100-distinct continuous data (string-typing × identifier-skip — kills the screen on all anonymous-float data!)**; winner = LB-probing (correctly forbidden by the one-submission rule) |
| W2-B | SF Crime 878k multiclass (KC11) | ✅ **DONE** — Scale CLEAN PASS (878k in 99s; trainer 508s, 87% headroom). Multiclass: **"the wall became a floor"** — the path runs but LightGBM diverges (train loss RISES) → tool ships the class prior (2.68190; 84.8% of LB beats it); **ONE config line (`max_delta_step 0.9`) → 2.43354 = top-19%!**; 4th string-label instance (Descript+Resolution train-only oracles blessed); config.derived+multiclass HARD CRASH; discover triple-blocked (TREA 6-row unseen-label gate); routing: crime→timeseries (latitude as target!) |
| KC4 | Heritage Health + West Nile (W1-C) | ✅ **DONE** — HHP: 0.46532/0.46186 RMSLE vs best-human-ever 0.46119 = **7.0%/1.2% depth — POWERDOT inside our bootstrap CI; $3M threshold unbeaten by anyone (49.2%)**. WNV: 0.83679 vs winner 0.85991 = **6.4% depth — winner's edge was a test-set leak the tool's dup screen CAUGHT AND REFUSED**. New traps: log(x)-not-log1p destroys 84.5% of zero-inflated targets w/ check green; L1-objective GBM broken for RMSLE; brier-selection AUC-blind; routing missed public-health both ways |
| KC7 | Scale probes: Taxi 1.46M + Instacart 3.4M/32.4M (W1-D) | ✅ **DONE** — **THE ENVELOPE: reliable ~3.4M rows / 24M row-cells; breaks ~70–85M cells (180-230 bytes/cell row-dicts); harness FLAT at 106MB (sampled path scale-proof); trainer 30× slower than pandas (pure-Python encoder); budget gates only candidates (embedded screens unbudgeted)**. Taxi: 0.55616 RMSLE = 55.7% depth vs no-leak winner — **+0.112 of the gap = 2 missing derived features (haversine, hour-of-day)!** Instacart 32.4M rung: pipe-blocked first (13-35 KB/s), then ~20GB RAM. 5 new findings: dup-screen unstable BOTH ways (99.4% FP on ID-heavy), target-identity leak unscreened, budget semantics, entity-panel misreads, TS routing artifact |

## Round-2 Note
M5 Forecasting (the repo's flagship TS story — `benchmark/kaggle/m5_replay.py` with winner-validation asserts + two-tier evaluation already shipped) requires the Kaggle archive download, which needs Kaggle credentials/rules-acceptance. If the user provides `kaggle.json`, a fourth agent runs the full M5 replay against the real winner numbers.

## THE CAMPAIGN (Phase 2) — 175-competition registry built ✅

The full ranked queue lives in **`COMPETITION_REGISTRY.md`**: 12 zero-cred verified comps (T1-A), 24 one-pull classics (T1-B), 19 full-size scale probes (T3 — probe ladder 541k → 185M rows → 22GB), 11 time-series comps (T2), 22 documented-but-blocked (T4), + ~61 Playground episodes ≈ **175 ended competitions**, every entry with [V]/[U] evidence tags, winner anchors with sources, and a 5-wave execution plan.

**Campaign loop (institutionalized):** registry queue → wave (full-size, no cutting down) → per-comp deep-waters math → findings → FIX WAVE (3 agents live now: trainer+screens / routing / intake UX) → reviewer → merge → PUSH → next wave.
