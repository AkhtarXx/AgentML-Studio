# KC17 — Web Traffic Time Series Forecasting (W5-TS): the TS stack vs the seq2seq winner
**Worktree:** `w5-ts` (fresh from main @ 0b9e913) · **VM:** Colab standard 12.7GB / 2 vCPU / 226GB disk, CLI-driven via WSL, ADC headless · **Code tree:** origin/main @ `0b9e913` pinned on the VM (contains the promoted TS-harness OOB fix `5979b78`); origin/main drifted to `dbdb4ac` mid-run (a parallel wave agent's KC16 merge — ancestor-verified, disclosed) · **Anti-cheat:** every number tool-produced, replay-verified, holdout-ledger metered; external references are LAW-5 fences, never scoreboard.

## The pick (STEP 1, parent's order verified)

| Candidate | Zero-cred data path | Winner anchors | Verdict |
|---|---|---|---|
| **Web Traffic TS Forecasting** (Kaggle/Google, 2017) | **Zenodo 4656080** (Monash TSF Repository, Godahewa/Bergmeir/Webb/Hyndman/Montero-Manso), CC-BY-4.0, 145.5MB zip, **publisher MD5 `144bd663c10656115b2bab14c017c6a4`** [V] — anonymous download, verified on the VM | 1st place open-source repo + final standings + same-shape self-measurements — the strongest anchor set in the T2 tier, all [V] | **PICKED** |
| Recruit Restaurant Visitor Forecasting (2017-18) | comp files kaggle-auth; small mirrors unverified this session | 1st "plantsgo" LGB public 0.471 / private 0.505 [V, writeup] — viable but weaker anchors (data path unverified) | fallback, not needed |
| Walmart Store Sales (2014) | kaggle-api; mirrors common [U] | 1st-place writeup [U] in registry — fails the no-[U]-anchors rule | rejected |
| Grupo Bimbo (2016) | 3.2GB, PROBE-AFTER-CREDS | winner [U] | rejected (both gates) |

### Provenance table (the comp + data, all [V] this session)

| Fact | Value | Source [V] |
|---|---|---|
| Competition | Web Traffic Time Series Forecasting, host Google; start Jul 13 2017, close Nov 15 2017; $25,000; 1,095 teams; metric SMAPE; ~145,000 series | Kaggle comp page (fetched) |
| Task | forecast daily Wikipedia page views; training phase Jan–Feb 2017; future phase "between September 13th and November 13th, 2017" (62 days, labels never released) | Tubbs review slides (fetched) |
| train_2.csv shape | 145,063 series × 803 days, 2015-07-01 → 2017-09-10 | Zenodo description + multiple independent writeups |
| Mirror file | `kaggle_web_traffic_dataset_with_missing_values.zip`, 145,485,324 bytes, MD5 **exact match on the VM** | Zenodo record 4656080 (publisher-documented MD5) |
| Value-level authenticity | T1 = `18,11,5,…` and T2 = `11,14,15,…` = the published train_1.csv rows 1–2 ("2NE1_zh…" / "2PM_zh…") verbatim | Tubbs slide 8 vs the parsed .tsf (measured) |
| Disclosed mirror caveat | the Monash mirror replaced page names with T1..T145063 IDs; row order + values preserved (the T1/T2 check proves it) | measured |

### Winner anchors (all [V], verbatim ≤25 words)

| Who | Score (SMAPE, %) | Verbatim anchor |
|---|---|---|
| **1st: Arthur Suilin ("Arturus")** | **35.48** (final private LB) | repo: "1st place solution" (github.com/Arturus/kaggle-web-traffic); method: "this is seq2seq model with some additions to utilize year-to-year and quarter-to-quarter seasonality in data" (how_it_works.md) |
| 1st, same-shape self-measure | ~35.2–35.5 | "Prediction quality (predict last 60 days) of my models on Stage 2 data was ~35.2-35.5 SMAPE" (Kaggle discussion 39367) |
| 2nd: CPMP (J.-F. Puget) | 36.78 | "Don't use RMSE. Approximate SMAPE with log1p transformed data" + "Use medians as features instead of raw values" (Tubbs slide 38, citing the 2nd-place writeup) |
| 11th: RoseKnights401 (Louis Yang) | 37.92 (37.919 per their repo) | "11th place out of 1095 teams (Gold medal, top 2%) on stage 2 private leaderboard with SMAPE score 37.919" (louis925 repo README) |
| Full final standings 1–129 | CLIST.by archived standings (1: 35.48, 2: 36.78, 3: 36.85, 4: 36.86, 5: 37.13, … 11: 37.92) | clist.by/standings/web-traffic-time-series-forecasting-internet-tabular-data-14820223 |
| Public benchmark context | 44.9 (stage-1 LB) | "has original scored 44.9 in the stage 1 Kaggle leaderboard" (louis925 repo, the Fibonacci-median public benchmark) [V(S)] |

## The honest protocol deviations (all disclosed up front)

1. **The full long-format panel is 116.5M row-cells** (145,063 × 803) — Favorita league (the registry's own Tier-3 #49 is 125M rows). Not runnable on a standard Colab session (KC7: reliable ~24M row-cells; 12.7GB RAM) nor inside the 3600s budget law — and the tool's own harness-pass cell wall (deviation log item 1: one fresh orchestration survives at ≤ ~7M cells) prices it far lower still. **Protocol: deterministic seeded page sample — 1,250 of 145,063 pages (seed 20170913) × the last 550 days (2016-03-10 → 2017-09-10), observed rows only (665,538 rows).** The sample's SMAPE offset vs the full panel is MEASURED on three external as-of references: −0.35 to −0.77 SMAPE points (full-panel 43.77–45.56, sample 43.00–44.88). (An initial 4,000-page panel was resized twice after the harness-pass wall — deviation log item 1.)
2. **Temporal holdout per the comp's own convention**: the last 62 days (2017-07-11 → 2017-09-10) — the future phase's own 62-day horizon, as a cutoff split (no group column: every page spans the cutoff, a grouped time split would exclude everything). Labels exist (unlike the real future phase).
3. **Selection metric**: the comp metric is SMAPE — not in the trainer's vocabulary (the KC12 logloss / KC15 RMSPE precedent). Pre-registered proxy: `selection_metric="rmspe"` (nearest relative-error metric; zero-exclusion caveat disclosed). Sealed SMAPE computed externally from the tool's recorded test predictions (scoring only).
4. **Evaluation convention**: the trainer's native strictly-past contract is one-step-ahead flavored on a multi-day holdout (holdout rows may read earlier holdout actuals); the comp's real task was 62-day-ahead. The as-of re-prediction (nulled test targets) bounds the convention gift; the as-of external references bracket it.
5. **Winner-adjacent rungs are pre-registered tool capabilities** (the KC15-measured winners' families, shipped as wave-8 fixes), fixed before any sealed score existed; the tool's own inner selection decides (LAW 2).
6. **The trainer's derived-spec path forbids the target as the rolling value** (`_validate_features`), so the winners' primary feature family (past-views rolling stats) is expressible only through the tool's `grouped_rolling_stats` prep action (which does allow it, strictly causal). Rung C uses the prep path; the two-policies split is itself a finding.

## Harness-gate outcomes (the TS gates on real data)

- Routing: **timeseries / demand_and_hierarchical_forecasting** (no misroute) — lake ingest + orchestrated payload both.
- **The entity-vocabulary gap (real finding):** `_ENTITY_COL_REGEX` does not know "page" — on this comp's natural schema the cross-series leakage audit (the 5979b78-fixed path) is a NO-OP (all rows collapse to `__univariate__`, gate 08 passes vacuously). The target "views" IS in `_TARGET_COL_REGEX`.
- **The promoted fix exercised on real data (disclosed rename page→series_id):** the audit ran live on 250 real series with unequal lengths (missing-value holes — the pre-fix IndexError shape): 250 entities, 34.3s wall, **zero leaked columns, zero lead-lag pairs, no crash** — the OOB guard + hoisted sorts hold on the crash shape (KC15's field test was 1,115 equal-length-ish stores; this is the first live run on genuinely holey series).
- Gates: TS_GATE_01 pass; TS_GATE_02 (chronological order + duplicates) **fails on the natural schema** (page-major storage) / **passes with entity detection live**; TS_GATE_04 (zero-inflation MAPE trap) fails (real: 1.56% zeros, CV² 27.87 — "Erratic"); TS_GATE_06 (grid completeness) **fails with entity detection live** (the real 6.03% missing-day holes); TS_GATE_03/05/07/08/09/10 pass.
- Syntetos-Boylan: **Erratic (ADI 1.0159, CV² 27.87, zero ratio 1.56%)** → the harness's own recommendation: "log1p or Tweedie(1.25)" — which pre-registered rung E's objective probe (Tweedie p=1.25), matching the winners' log1p family.

## The ladder (sealed SMAPE %, lower better — all six rungs replay-verified `verified: True`)

**Panel (final):** 1,250 seeded pages (seed 20170913) × last 550 days, 665,538 observed rows; temporal holdout = last 62 days (2017-07-11 → 2017-09-10), 75,980 scored pairs; split 589,558 train / 75,980 test; every rung a fresh process; budget 3600s (never bound — every rung finished in 65–364s); selection metric `rmspe` (the pre-registered SMAPE proxy).

| Rung | Config | Selected arm (inner rmspe) | Sealed SMAPE | As-of SMAPE | Depth vs 35.48* | Wall |
|---|---|---|---|---|---|---|
| A0 floor | default pool (naive, linear, linear_cv) | **naive** (348.52) | **150.204** | 150.204 | 100% (the floor) | 65s |
| A baseline | + boosting + calendar parts | **lightgbm** (16.55) | **64.955** | 64.955 | 25.7% remaining (74.3% covered) | 138s |
| B classics | + timeseries_classics | **ts_entity_median** (2.60) | **46.5703** | 46.5703 | **9.7% remaining (90.3% covered)** | 137s |
| C rolling | + grouped rolling (page w7/w28, page×dow w8) | **ts_entity_median** (2.60) | **46.5703** | 46.5703 | 9.7% | 271s |
| D capacity | C + annual w365 + 400 rounds × 63 leaves | **ts_entity_median** (2.60) | **46.5703** | 46.5703 | 9.7% | 364s |
| E probe | C + Tweedie(1.25) per the pre-seal SB rec | **ts_entity_median** (2.60) | **46.5703** | 46.5703 | 9.7% | 277s |

*depth = (sealed − winner) / (floor − winner), floor = the A0 naive arm's own sealed 150.204. Versus the 2nd place (36.78): 8.6% remaining; versus 11th (37.92): 7.7% remaining; versus Arturus' same-shape self-measure (~35.2–35.5): ~9.8% remaining.

**As-of == sealed for every rung, exactly** — the shipped arms (the constant, the per-page median) read no target values at predict time, so the sealed numbers ARE true 62-day-ahead numbers: the one-step-ahead convention concern is moot on this scoreboard, and the comparison to the winner's 62-day-ahead anchors is convention-clean.

### The inner-selection story (the tool's own decisions, LAW 2)

- **A0→A:** lightgbm wins the pool the moment it exists (inner rmspe 16.55 vs the naive's 348.52) — the calendar parts + page codes alone cut the sealed SMAPE from 150.20 to 64.96. The categorical arbitration ran on the inner split and **native won** (inner rmspe: native 16.55 vs one-hot 28.64 — the Amazon direction, not Porto's; verdict + KC14 evidence recorded in the report).
- **B:** the classics enter and the pool flips instantly: **ts_entity_median 2.60 / ts_seasonal_naive 4.34 / ts_entity_mean 21.49 / ts_drift 88.91 vs lightgbm 16.55** — KC15's "the classics would have been SELECTED and are the winners' base" replicated verbatim on a second comp: the per-entity median wins by 6.4× on the inner metric, −18.4 sealed SMAPE points.
- **C:** the grouped-rolling features cut lightgbm's inner rmspe 16.55 → **4.46 (−73%)** — the winner-family features work exactly as KC15 priced — but the median still wins (2.60), so the sealed number is unchanged: **the tool refuses to ship the worse arm.**
- **D:** capacity 400/63 made lightgbm slightly WORSE inner (4.90) — the capacity probe did not pay under rmspe selection; the median still wins.
- **E:** the SB-recommended Tweedie(1.25) made lightgbm worse still (6.84) — the pre-seal harness rec would not have shipped; inner selection correctly kept the classic.
- **Round+clip probe (LAW 5):** 46.5684 vs 46.5703 — the winners' integer-rounding trick is worth −0.002 SMAPE on the median arm (nothing; their edge was elsewhere).

### What the winner had that the tool lacks (the post-seal gap decomposition, ~11.1 SMAPE pts)

1. **The metric itself (priced ~2.4 pts, LAW-5 external estimate):** the sealed 46.57 is the MEDIAN's number, but the external as-of seasonal-naive reference on the same holdout scores **44.14** — the tool's own ts_seasonal_naive arm (inner rmspe 4.34, not selected under the rmspe proxy) would plausibly have sealed ~44. **SMAPE is not in the trainer's selection_metric/metric_alignment vocabulary** (the qwk/logloss/rmspe precedent) — the rmspe proxy's selection shipped the median over the seasonal-naive. Fix: add `smape` to the metric set (the zero-denominator convention is already handled in the TS gates).
2. **Per-page weekly seasonality + trend:** the winner's seq2seq reads recent levels AND week-shape; the median is a flat constant per page. The vocabulary HAS the pieces (seasonal-naive arm, grdow8 window) but no model blends the median level with the weekly pattern — the lightgbm that could got closest with the rolling features (inner 4.46) yet never beat the bare median under rmspe.
3. **Year-over-year/quarter-over-quarter autocorrelation features + lagged datapoints** (Arturus: "utilize year-to-year and quarter-to-quarter seasonality") — gr365 (the annual trailing mean) exists and rode rung D's matrix, but no selected arm uses it.
4. **30-checkpoint ASGD ensembling + variance reduction** — the trainer's ensemble tiers were not part of this pre-registered ladder (the median arm would not benefit; a GBM ensemble would).
5. The remaining ~2.5 pts to 35.5: RNN sequence modeling of decay/spike dynamics per page — outside the trainer's vocabulary by construction.

### Harness-gate outcomes (the TS gates on real data) — from STEP B/B2

- Routing: **timeseries / demand_and_hierarchical_forecasting** (no misroute — ingest, orchestrated payload, and every trainer prework agreed; prework 31–75s per rung).
- **The entity-vocabulary gap (real finding):** `_ENTITY_COL_REGEX` does not know "page" — on this comp's natural schema the cross-series leakage audit (the 5979b78-fixed path) is a NO-OP (all rows collapse to `__univariate__`, the audit returns None, gate 08 passes vacuously). The target "views" IS in `_TARGET_COL_REGEX`.
- **The promoted fix exercised on real data (disclosed rename page→series_id):** the audit ran live on 250 real series with unequal lengths (missing-value holes — the pre-fix IndexError shape): 250 entities, 34.3s wall, **zero leaked columns, zero lead-lag pairs, no crash** — the OOB guard + hoisted sorts hold on the crash shape (KC15's field test was 1,115 stores; this is the first live run on genuinely holey series).
- Gates: TS_GATE_01 pass; TS_GATE_02 (chronological order + duplicates) **fails on the natural schema** (page-major storage) / **passes with entity detection live**; TS_GATE_04 (zero-inflation MAPE trap) fails (real: 1.56% zeros, CV² 27.87 — "Erratic"); TS_GATE_06 (grid completeness) **fails with entity detection live** (the real 6.03% missing-day holes); TS_GATE_03/05/07/08/09/10 pass. All 10 gates evaluated on both the natural and renamed schemas.
- Syntetos-Boylan: **Erratic (ADI 1.0159, CV² 27.87, zero ratio 1.56%)** → the harness's own rec "log1p or Tweedie(1.25)" pre-registered rung E — and the run measured the rec's honesty (Tweedie worse under the selection metric; the harness's OTHER rec — log1p — remains outside the vocabulary, the KC14 log-target finding standing).

### Refit decisions / ledger counts

- **Refit:** `refit` blocks record only non-trivial plans; every rung's matrix sat far under the 20M-cell tier (rung D: ~589k × ~11 cols ≈ 6.5M cells), so all plans were trivial "full" — **the time-aware refit's decision paths (cell_tier / time_headroom / inner_fit_fallback) were NOT exercised at this panel size** (an honest negative: the promoted fix-8 logic needs a >20M-cell panel to trigger; D's 400/63 knobs applied directly with no scaling).
- **Holdout ledger:** 14 total consults across the six rungs (A0: 1, A: 3, B: 5, C: 1, D: 1, E: 3 — train_final_scoring + verify_replay per manifest). The shared v2 manifest (A0/A/B) accumulated repeat-consult warnings exactly as designed ("the sealed test partition has now been scored 5 times for this manifest… treat the first run's test estimate as the unbiased one") — the pre-registered ladder's first-sealed-number discipline holds; the raw ledger download was corrupt (the session died mid-tail) and the authoritative counts come from the rung reports' own `test_consultations` fields.
- **Replay:** every rung's artifact replayed byte-identically (`verify_training_run`, `verified: True` × 6); environment warnings: none (same-tree VM replay).

(References, external LAW-5 fences, non-scoreboard: full-panel as-of seasonal-naive 44.6554 / last-value 45.5558 / trailing-mean28 43.7686 on 145,063 pages; the 1,250-page sample: 44.1424 / 44.8848 / 42.9971 — the sampling offset −0.35..−0.77 pts. The public "Fibonacci median" benchmark scored 44.9 on the stage-1 LB [V(S)] — the tool's own seasonal-naive territory.)

## What the tool CAUGHT (measured this run)

1. **Routing** — timeseries/demand on the first try (ingest + payload + every prework agreed).
2. **The classics are the comp** — the wave-8 `timeseries_classics` arm won inner selection at its first entry and halved the baseline's error (64.96 → 46.57 sealed SMAPE); KC15's finding replicated on a second competition.
3. **Categorical arbitration** — ran per-dataset on the inner split, native beat one-hot (16.55 vs 28.64 inner rmspe), verdict + evidence recorded.
4. **The SB classification** — Erratic/CV²=27.87/tweedie-1.25 rec computed pre-seal from data; the probe then measured the rec's honest limits under the selection metric.
5. **The 5979b78 OOB fix held on the crash shape** — the cross-series audit ran on 250 genuinely unequal-length series with zero crashes.
6. **Ledger + replay** — 14 consults metered, repeat-consult warnings fired on the shared manifest, all six artifacts replayed byte-identically.
7. **The zero-inflation gate** — TS_GATE_04 correctly flags the MAPE-trap shape; TS_GATE_06 flagged the real 6% grid holes once the entity was visible.

## What the tool MISSED (the fix-wave list from this comp)

1. **SMAPE is not in the metric vocabulary** (selection_metric/metric_alignment) — priced at ~2.4 sealed SMAPE points on this comp (the seasonal-naive arm plausibly seals ~44.14 vs the median's shipped 46.57); joins qwk/logloss/rmspe in the precedent line.
2. **The entity-name vocabulary doesn't know "page"** — the cross-series audit is a no-op on this comp's natural schema (gate 08 vacuous); needs a semantic/behavioral entity detector, not a name regex.
3. **The rolling-stat target split** — the trainer's derived-spec path forbids the target as the rolling value while the prep action allows it: one vocabulary, two policies; the winners' primary feature family is only expressible through prep.
4. **The executor chain prices the standard-session envelope** — two full harness orchestrations per prep apply + full-row gate pass (only findings are capped at 10k) = a ~10.2–10.4GB absolute peak; four OOM kills before the panel fit 665k rows. Candidates: gates-on-strided-sample, per-apply harness cache, arena-aware executor.
5. **No log1p target transform** (the KC14 finding standing) — both 1st and 2nd place used log1p; the harness recommends it; the trainer can't express it.
6. **No seasonal-median/level+week-shape blending arm** — the gap between the tool's best (per-page median, 46.57) and the winners (~35.5) is per-page weekly seasonality + trend on top of the level; no arm or ensemble in the vocabulary combines them.

## Machine/session record

Standard Colab CPU, 12.7GB / 2 vCPU / 226GB disk; lived ~24h (06:28 Dec 15 → ~06:30 Dec 16 UTC), recycled AFTER all six rung JSONs were extracted (the watcher's per-rung downloads); session `w5-ts` gone on cleanup check (`colab stop`: "Session not found" — nothing left to stop). Ladder walls: 4 OOM kills (10.2–10.4GB RSS each, memcg-capped), 2 connection-flake interrupts, 1 colliding-apply recovery — all in the deviations log below.

## Honest deviations log (final)

1. **The harness-pass cell wall — pinned four times, measured into an envelope:** the prep-apply chain OOM-died at the `jupyter-children` memcg cap (~11.3GB incl. kernel) **four times** — gr28 at 2.12M rows (RSS 10.35GB, killed pre-save), gr28 at 1.33M rows (10.25GB, killed POST-save: v4 landed complete, verified causal), grdow8 at 1.33M rows in an ISOLATED process (killed post-save: v5 landed), and gr365 at 665k rows (10.23GB, killed post-save: v6 landed complete, verified causal) — even after per-phase process isolation removed the arena-inheritance factor, and even with the input version at just 5.3M cells. The empirical envelope is therefore not a clean cell-count line but a **~10.2–10.4GB absolute peak the executor chain reaches whenever its two full harness orchestrations (before+after) plus multiple full row-set copies run on the wide candidate**: the rolling core itself is innocent (local Windows repro of the identical chain at 1.33M rows: the raw grouped-rolling = **38.2s, +377MB**, full executor chain 788–2210s per apply, no accumulation on the Windows heap). At 665k rows the applies survive their own action but the kill lands post-save; the rung phase (one harness pass per rung, no executor chain) sits below the observed death zone. Fixes applied: the panel resized **4,000 → 2,500 → 1,250 pages** (665,538 rows; final v6 = 9 cols), per-phase process isolation, and the rung loop designed to continue past any single-rung casualty. Product finding for the fix wave: the executor's two-harness-runs-per-apply + full-row gate pass (only findings are capped at 10k, gates are not) prices the standard-session envelope; candidates: gates-on-strided-sample, per-apply harness cache, or an arena-aware executor. NOTE on rolling semantics measured on v6: `gr365_mean` is the mean of the trailing **up-to-365** observed values (`past[-window:]` when len(past) < window uses all past) — only each page's first row is null (0.19% of rows); strictly-past causality verified at day-366 (mean of exactly days 1–365 = 450.2329).
2. **Two lost connections, one interrupted ladder:** a WSL-side DNS flake ("Temporary failure in name resolution" to the Colab tunnel host, intermittent, ~30–50% during bad windows) dropped the STEP-C exec twice; the CLI's disconnect interrupted the kernel mid-ladder (the gr7 apply had completed — v3 verified causal — only its log line died). Fix: the ladder re-launched as a **detached nohup VM process** (immune to tunnel flakes), a local watcher auto-downloads each rung JSON the moment it lands, and all CLI calls pinned `--auth=adc` (unpinned calls intermittently fell back to an interactive oauth2 prompt and burned polls).
3. **The main-worktree drift:** origin/main advanced 0b9e913 → dbdb4ac mid-run (a parallel wave agent's KC16 merge, ancestor-verified). The VM pins the task's designated tree 0b9e913 exactly.
4. **Drive mount unavailable:** the `colab drivemount` attempt hung (never mounted); checkpoint insurance is the watcher's per-rung downloads instead (disclosed).
5. **The stale-probe watcher (operator error, disclosed):** for one watcher cycle the poll ran with a stale verification probe instead of the master-aware probe, so ~2.5h of polls reported a fixed v6-verification line while the rung phase ran — no data lost (the downloads keyed on files, not probe output), but the failure-alerting was blind during that window. The corrected probe ran for the final cycle, and the session recycle was detected within one poll of it appearing.
6. **Four synthetic state-log recovery records (all data-verified before patching):** the gr7/gr28 (run-2) and gr365 (run-4) applies completed their version saves but died before logging; each was verified by row count + strictly-past causality spot-checks on the saved version (gr7 day-8 = mean of days 1–7; gr28 day-29 median 18.5 / std 6.847; gr365 day-366 = 450.2329) before a synthetic success record unblocked the idempotency. The run-3 collision error (gr28 "columns already exist") is itself the proof the second OOM's save had landed.
7. **The raw ledger download is corrupt** (the session died mid-tail; 22 undecodable lines) — the authoritative consult counts come from the six rung reports' own `test_consultations`/`test_consultation_reasons` fields (14 total).
8. **The extraction beat the recycle:** the watcher downloaded all six rung JSONs by 04:22 UTC; the session recycled ~06:30 UTC. The ephemeral-disk law (KC12b's "results must be extracted before session release") held by ~2 hours.

## The scoreboard line

**Web Traffic Time Series Forecasting (2017): the tool's sealed best = 46.5703 SMAPE (per-entity median, selected by the tool's own inner arbitration at rung B and never surrendered) vs the winner's 35.48 — 90.3% of the floor→winner distance covered; 9.7% in the water.** The floor-to-best arc (150.20 → 64.96 → 46.57) is the wave-8 TS stack's ladder measured end-to-end on a real Google/Kaggle competition; the remaining 11.09 SMAPE points decompose into the missing SMAPE metric (~2.4), per-page weekly-seasonality/trend blending, yearly-seasonality features on a selected arm, ensembling, and RNN sequence modeling. The comp's full panel (116.5M cells) remains ~100× beyond the tool's standard-session envelope as measured — a Tier-3-class shape the registry had filed as a routine T2 entry.

