# KC2w5 — Home Credit Default Risk FULL-STACK on Colab (Wave-5 BANK #2)
**Session:** `w5-homecredit` (high-mem, 8 CPU/54.8GB) · **Repo:** `b6a0af9` · **Ladder wall:** 5h07m, 9 rungs code-0 · **Artifacts:** banked at `Temp\opencode\kc2w5\` (run JSONs, verifies, manifests, runcards, 103-event state)

## LAW 0 — winner anchor VERIFIED (registry corrected)
1st **"Home Aloan"** (mjahrer/psilogram/rdizzl3/tunguz), **private AUC 0.80570** — Kaggle final LB (closed 2018-08-29, 7,198 teams, $70k); 2nd ikiri_DS 0.80561. Verbatim (Tunguz, discussion 64480): *"Our best submission had CV of 0.80657, public score of 0.80828, and private score of 0.80570."* **The registry's 0.79353 appears in no primary source** (closest: 644th place 0.795). Depths below use 0.80570.

## Data — two independent sources verified as one dataset
kagglehub anonymous (`megancrenshaw/home-credit-default-risk`, 2.68GB originals, app_train 166,133,370B) + the HF mirror (KC8's source) — **DuckDB cross-check: 0 mismatches across 122 shared columns × 307,511 rows**; positives 24,825 ✓, sentinel-365243 rows 55,374 ✓.

## Split: KC8 parity EXACT
Seed 0 / fraction 0.2 → regenerated manifests reproduce index digest `e3a36074…` (246,009/61,502) — the same sealed rows as KC8 on v1, v2 AND hc_app_rel.

## Phase-1 ladder (app-only, selection AUC, budget 3600)

| Rung | Sealed AUC | Note |
|---|---|---|
| (a) baseline repro | **0.749928** | KC8's 0.74993 EXACT to all digits |
| (c) +XGB | 0.749928 | XGB lost inner (0.75346 < 0.75592) |
| (d) +blend | 0.750027 | weights [lgbm .859, **xgb .141** — winner's family again] |
| (clean) v2 | **0.750849** | KC8's 0.75085 EXACT; sentinel neutrality +0.0009 again |
| (b) +RF | 0.749928 | **RF fitted IN budget** (inner 0.72973, honest 3rd) — KC14c's RF wall is shape-dependent |
| (e) combined-best | **0.750470** | weights [lgbm .734, RF .094, naive .094, xgb .078]; ECE .0024→.0088 (KC4 divergence) |

Every rung kept 120/31 via `time_headroom` (74.0M/87.3M cells). Ledger: RAW 1→5, rel 1→3, all flagged. `--verify-run`: **verified** on both anchors.

## Phase-2 relational — the flagship story re-validated EXACTLY
Chain parity KC8-exact (185,263 dup groups; 287,415+14,504 dropped); **REL sealed 0.757152 = KC8's 0.75715 to all digits** — the +0.00722 lift from 13 bitemporal features reproduced on a different machine, newer tree, authentic data.

**27.3M bureau_balance ingest: 843.6s @ 176MB peak vs KC8's 1,870.6s / 8,207MB — the KC8 row-dict ingest wall is GONE (47× lighter) on the W9-era tree.** DuckDB: 27,299,925 rows / 817,395 — KC8-exact.

## NEW WALL (wave-11 priced)
**Auto-drift receipt** (`compare_versions` full-CSV re-parse per column per version): the in-lake sentinel apply ran **>62 min unfinished** at 307k×123 (py-spy-pinned; data committed at min 7 — the receipt is the tail). Priced ~3h/apply. Second hit dodged by pre-cleaning externally per the tool's own action semantics. Joins the W9 "alive-but-slow" disclosure as the next drift-engine item (the DuckDB pushback remains P3's flip).

## Scoreboard
| Model | AUC | Depth vs 0.80570 |
|---|---|---|
| (a) app-only | 0.749928 | 81.75% |
| (e) combined-best | 0.750470 | 82.23% |
| **REL +13 bitemporal** | **0.757152** | **84.12%** |
| Winner "Home Aloan" [V] | 0.80570 | 100% |

Home-turf catches reproduced on authentic data: BNK-FIND-07 names "365243" verbatim; gold sentinel_to_null citing it; check exit-2 with KC8's exact 8-item list; the dated-mirror's application_date critical-FP gone (a mirror artifact).
