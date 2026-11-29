# REAL-DATA Validation Report — Time-Series Domain

**Agent:** `real-timeseries-agent` · **Date:** 2026-11-25 · **Mode:** MEASUREMENT ONLY (no harness/service/lib/test code modified)
**Runner:** `benchmark/real_data/runner.py` (`run_full` path: download → `load_rows` → `HarnessOrchestrator.orchestrate`), run from repo root, `max_rows=100000`.
**Raw artifacts:** `benchmark/real_data/timeseries/results_raw.json` (pipeline output), `diagnostics_raw.json` (routing scores, counterfactuals, ground truth), `run_timeseries.py` + `diagnose.py` (scripts), `data/` (downloads).

> **Round 5 appended below (2026-11-26):** `timeseries-agent-r5` fixed the P1 items this report exposed and re-ran the same four cached datasets. See **"Round 5 REVALIDATION"** at the bottom of this file and the `round5_revalidation` block in `timeseries_validation.json`. Sections above this note are the untouched Round-4 measurement record.

## Mission

Measure the harness's TRUE capability on real, full-size, publicly downloadable time-series datasets. Four targets: Box-Jenkins airline passengers, monthly sunspots, Beijing PM2.5, daily stock history. Misroutes and misses are the deliverable.

**Data-source reality (recorded honestly):**
- The mission's Beijing URL (`/static/public/501/...`) now 404s — UCI ID 501 was replaced by the 12-station 2013–2017 dataset. The original 43,824-row single-station PRSA file (exact mission schema: `No,year,month,day,hour,pm2.5,DEWP,TEMP,PRES,cbwd,Iws,Is,Ir`) lives at UCI ID **381**; that was used.
- **Stooq is blocked** (all hosts serve a JavaScript browser-verification challenge to non-browser clients); **WSJ returns HTTP 401**. Per mission fallback, a GitHub mirror of a daily stock history was used: `appl_1980_2014.csv` (AAPL daily, 1980-12-12→2014-07-08, 8,465 rows, `Date,Open,High,Low,Close,Volume,Adj Close`). Real-world wrinkle: the file is **reverse-chronological** — which became a valuable test.
- All four files have headers, so the headerless auto-named / synthetic-header dual-run does not apply. Name-dependence was measured directly instead: every dataset was run twice on identical rows — natural file-derived name and a neutral name (`uploaded_dataset`).

## Headline results

| Dataset | Rows | Routed | Expected | Correct? | Gates failed | Seconds |
|---|---|---|---|---|---|---|
| airline_passengers (Box-Jenkins) | 144 | **general** (conf 0.185) | timeseries | ❌ | 0/2 | 0.44 |
| monthly_sunspots | 2,820 | timeseries (conf 0.492) | timeseries | ✅ | 0/8 | 1.85 |
| beijing_pm25 (PRSA) | 43,824 | timeseries (conf 0.392) | timeseries | ✅ | 0/8 | 15.01 |
| appl_1980_2014 (AAPL daily) | 8,465 | timeseries (conf 1.0) | timeseries | ✅ | 3/8 (1 blocker) | 3.89 |

**Routing accuracy: 3/4 (75%). Behavior recall: 9 caught + 1 partial of 22 expected (~43%). Avg 5.3 s/dataset (natural runs).**

## Per-dataset verdicts

### 1. airline_passengers — the flagship miss ❌

The canonical time series — 144 monthly observations, complete 1949-01..1960-12 grid (ground truth verified: 0 missing months, 0 duplicates), trend + multiplicative seasonality — **routes to `general` and receives generic EDA** (mean 280.3, entropy, skewness). No grid audit, no seasonality, no stationarity.

- Router internals: `timeseries=0.1846`, every other industry `0.0`. The only signal that fired was the dataset-name keyword `airline_passengers` (0.32 × 0.4 ≈ 0.13). `Month`/`Passengers` carry no structural markers, so the score lands **below the 0.20 min-confidence floor → general fallback**. Same result under a neutral name: the misroute is schema-driven, not name-driven.
- **Counterfactual proof (the sharpest finding of the round):** invoking `TimeSeriesHarness` directly on the same 144 rows fires `TS_FINDING_03` with the full ADF/KPSS regime matrix, and it is *correct*: ADF t = 0.815 vs −2.86 critical (cannot reject unit root), KPSS η = 2.740 vs 0.463 critical (rejects stationarity) → **regime “Unit-root (first-difference the series)”**, ρ₁ = 0.960, mean shift +106.5%, variance ratio 3.28×. That is exactly the textbook Box-Jenkins diagnosis. **The flagship stationarity machinery works on real data; the router never lets it run.**
- A second latent defect is exposed by the counterfactual: even under correct routing the monthly grid would *still* not be verified — `"YYYY-MM"` strings (ISO 8601 reduced precision) fail `datetime.fromisoformat` in Python 3.11, so the grid audit computes zero deltas and reports `median_step_seconds=0.0`.

**Caught:** nothing on the 5 expected behaviors. **Missed:** routing, monthly grid, trend/seasonality guidance, ADF/KPSS, target recognition.

### 2. monthly_sunspots — routed right, verified wrong ⚠️

2,820 monthly rows spanning 1749-01..1983-12 (ground truth: complete, sorted, no duplicates). Routes to timeseries under both names (column keyword `Sunspots->sunspots` carries routing alone at 0.30).

- ✅ Routing, sub-domain fallback aside, correct.
- ❌ **Long-history grid NOT verified**: `TS_FINDING_02` reports `median_step_seconds=0.0 / 0 gaps / 0 missing` — the same `"YYYY-MM"` parse failure as airline. A 235-year grid is claimed complete without a single delta being computed. False assurance, severity "insight".
- ⚠️ `TS_FINDING_03` fires (warning, `non_stationary_flag=true`, ρ₁=0.922) — heuristic split-half only. **ADF/KPSS does not run: n=2,820 exceeds the hard-coded 40 ≤ n ≤ 2000 window.** The joint test skips the longest real series in the suite.
- Real-data nuances: 19 solar-maximum months flagged as MAD outliers (max z=5.03 — solar maxima are signal, not errors); Syntetos-Boylan classifies the series as "Erratic" demand (CV²=0.68, 2.4% zeros) with a Tweedie recommendation — demand machinery on a physical index. Target selection works only via the first-numeric-non-entity fallback (`sunspots` ≠ regex `sunspot_count`).

**Caught:** routing, stationarity finding fires, right target audited (by fallback). **Missed:** grid verification, ADF/KPSS, sensible sub-domain (defaults to `demand_and_hierarchical_forecasting`).

### 3. beijing_pm25 — routed right, analyzed the wrong columns ❌

43,824 hourly rows, 2010-01-01 00:00 → 2014-12-31 23:00. Ground truth: **perfect hourly grid** (43,824/43,824 steps, 0 missing) and **2,067 NA pm2.5 values (4.72%)** — 741 (7.41%) inside the 10k findings window. Routes to timeseries under both names (router tokenizes `pm2.5` → `pm2_5`; healthcare 0.2 runner-up). All 8 gates pass. And that is the problem:

- ❌ **TS_FINDING_05 target-gap missingness — the mission's target check — MISSED.** The harness audited **`No`, the row-index column**, as the target: `pm2.5` matches neither the harness `_TARGET_COL_REGEX` (literal `pm25`) nor the profiler `_TARGET_TOKENS`, and the fallback grabs the first numeric non-entity column. The 2,067 real NA gaps are invisible. (The missing-string logic *would* have counted `"NA"` correctly — the failure is purely target selection.)
- ❌ **Hourly grid never verified.** The temporal axis is the `year` column (first temporal-tagged column) — 5 distinct values over 43,824 rows; `"2010"` strings aren't epoch-parseable, so the audit reports `median_step_seconds=0.0 / 0 gaps`. No code path composes year/month/day/hour into a timestamp.
- ❌ **TS_GATE_02 passes vacuously**: `No` (identifier-tagged) doubles as the entity key, making every (entity, year) pair unique — on a year-only axis the rows would otherwise collide ~43,819 times.
- ❌ **TS_FINDING_03 runs stationarity on the row-index ramp** (`first_half_mean=2500.5`, `second_half_mean=7500.5` — literally the means of row numbers 1..5000 and 5001..10000, ρ₁=1.0).
- ❌ Weather covariates DEWP/TEMP/PRES/Iws unrecognized (regex knows `temperature`/`temp_c`/`dew_point`/`pressure` variants, not `TEMP`/`DEWP`/`PRES`) → `what_to_ignore` empty.
- ✅ Sub-domain `telemetry_iot_and_anomaly_detection` is apt; `core_stat_zero_inflation` correctly flags Is (98.8% zeros) / Ir (95.6%); log1p recommended for pm2.5 (skew 1.83) is genuinely right.
- Note: findings computed on the first 10,000 rows (22.8%) — truncation honestly recorded in metadata, but the measured NA rate (7.41%) differs from the file's true rate (4.72%).

**Caught:** routing, sub-domain. **Missed:** pm2.5 missingness (flagship), hourly grid, composite axis, covariate typing, and three degenerate passes/findings on the wrong columns.

### 4. appl_1980_2014 — best run, and the most instructive ⚠️✅

8,465 daily bars, 1980-12-12 → 2014-07-08, reverse-chronological. Routes to timeseries at **confidence 1.0 under both names** (OHLC structural override + `Adj Close` dedicated marker — fully schema-driven). Sub-domain `macro_and_financial_timeseries` ✓.

- ✅ **Genuine blocker catch**: `TS_GATE_02` flags the unsorted timestamps (846 out-of-order transitions) — correct on a real-world newest-first export.
- ✅ **OHLC semantics**: `TS_GATE_05` warns Open/High/Low/Volume are concurrent covariates needing `shift(H)` (lookahead guidance); `what_to_ignore` = Open/High/Low/Volume; Close correctly audited as target.
- ✅ **Weekend exemption verified against ground truth**: `TS_GATE_06` reports 288 gap intervals / 713 missing steps — these are **exactly** the 288 weekday NYSE holiday closures (ground-truth decomposition: 1,542 pure-weekend gaps all exempted; 288 weekday-holiday gaps; 713 steps exact match).
- ❌ **But the same payload contradicts itself**: `TS_FINDING_02` (which lacks the structural-exemption code) flags **all 1,830 gaps / 3,797 missing steps as “critical”** — including the 1,542 pure weekends. One response, two grid audits, two different answers.
- ⚠️ The gate's remedy ("reindex onto a complete regular frequency grid") is wrong for equity data — it would fabricate weekend/holiday bars; industry practice grids on the exchange calendar.
- ❌ ADF/KPSS skipped (n=8,465 > 2,000 cap); the heuristic split-half screen runs on time-**reversed** file halves (mean 161.5 → 35.6, variance ratio 177×) — direction-blind and misleading.
- Real-data nuances: 1,511 price-level MAD outliers (max z=24.55 — level drift ≠ return anomaly); Syntetos-Boylan “Erratic” on a zero-free price series with a Tweedie recommendation.

**Caught:** routing, sub-domain, gate-path weekend logic, OHLC/leakage guidance, unsorted-timestamp blocker. **Partial:** weekend non-flagging (gate yes, finding no). **Missed:** ADF/KPSS, level-vs-return outlier semantics.

## Cross-cutting findings (the deliverable)

1. **The router's confidence floor sinks the minimal canonical schema.** A 2-column monthly series — the *archetype* of univariate forecasting — scores 0.1846 < 0.20 because name keywords are the only signal. The keyword table even contains `airline_passengers` explicitly; it still isn't enough. Anything without OHLC/M5-style structure or a lucky column name (`sunspots`, `pm2_5`) is at risk. Airline is not an edge case; it is the center of the domain.
2. **Monthly `"YYYY-MM"` timestamps are unparseable end-to-end** (Python 3.11 `fromisoformat` rejects reduced-precision dates), silently degrading both monthly datasets' grid audits to `median_step_seconds=0.0` with a confident "complete grid" message. **Two of four datasets silently unverified.**
3. **Composite date-parts are never composed.** Beijing's year/month/day/hour collapse to the `year` column; the 43,824-step hourly grid goes unchecked; the row index `No` becomes both entity key (vacuous gate pass) and target (stationarity on 1..10000, missingness audit that finds nothing).
4. **Router and harness tokenize differently.** The router's `pm2_5` token is what *correctly routes* Beijing; the harness's literal `pm25` regex is what *misses the target*. The component that routes the data and the component that analyzes it cannot be reconciled.
5. **The ADF/KPSS regime matrix — the flagship T5 capability — fired for zero datasets in the live pipeline**: the only qualifying series (n=144) is misrouted before the harness runs; the two long series exceed the n ≤ 2,000 cap. The counterfactual proves it works and is *correct* on real data.
6. **Two grid-audit implementations disagree** (1,830 vs 288 gaps in one payload); the structural-weekend logic exists only in the gate path.
7. **Domain guards are absent**: Syntetos-Boylan intermittency fires on prices and solar indices (zero_ratio = 0.0 for both); MAD outliers on raw price levels; demand sub-domain for sunspots.
8. **Name-dependence is low** (3/4 route correctly under a neutral name — schema carries routing), **but the airline case shows the keyword table can't rescue a marker-less schema.** No dataset flipped verdict between natural and neutral names.
9. **Scale handling**: 43,824 rows profiled in full in 15 s (fine), findings computed on the first 10k (honestly recorded, but changes measured statistics — NA rate 7.41% window vs 4.72% truth).
10. **Data-source fragility**: stooq (JS challenge, all hosts) and WSJ (401) both refuse programmatic access; mirrors are the realistic path, and the first mirror found (reverse-chronological) immediately produced a genuine blocker catch.

## What genuinely works on real data

- OHLC structural recognition → industry `timeseries` + financial sub-domain at confidence 1.0, name-independent.
- `TS_GATE_02` unsorted-timestamp blocker on a real newest-first export.
- `TS_GATE_05` covariate/leakage guidance with correct `what_to_ignore` for OHLCV.
- Weekend-exemption arithmetic in the gate path — exact ground-truth match (1,542 weekends exempted; 288 holiday gaps / 713 steps identical to independent recomputation).
- The pure-Python ADF + KPSS implementation — textbook-correct on the 144-row airline series in counterfactual invocation.
- Honest truncation metadata; telemetry sub-domain for air quality; zero-inflation and skew/transform flags that are factually right.

## Reproduce

```
python -m benchmark.real_data.timeseries.run_timeseries all     # downloads + 2 harness runs per dataset -> results_raw.json
python -m benchmark.real_data.timeseries.diagnose               # routing scores/signals, counterfactuals, ground truth -> diagnostics_raw.json
```

Curated results: `benchmark/real_data/timeseries_validation.json`. Downloads cached in `benchmark/real_data/timeseries/data/`.

**Verdict:** routing 3/4, behavior recall ~43%. The harness's specialized time-series machinery (ADF/KPSS, structural weekend logic, OHLC semantics, unsorted-timestamp detection) is real and demonstrably correct on real data — but on four flagship public datasets, the live pipeline reached almost none of it: the canonical series misroutes, monthly timestamps silently don't parse, composite date-parts collapse, and the one decisive missingness pattern (Beijing pm2.5) is missed because the router's tokenizer sees a column the harness's target regex doesn't.

---

# Round 5 REVALIDATION — after timeseries-agent-r5 fixes

**Agent:** `timeseries-agent-r5` · **Date:** 2026-11-26 · **Mode:** FIX + RE-MEASURE (harness code changed; this section records the honest before/after on the same four cached datasets)
**Runner:** `python -m benchmark.real_data.timeseries.run_round5` (natural + neutral-name probe per dataset; structured evidence extraction; writes `round5_revalidation` into `timeseries_validation.json` and `benchmark/real_data/timeseries/results_round5_raw.json`).

## Fixes shipped (Round 5)

| # | Bug (Round-4 finding) | Fix | Code |
|---|---|---|---|
| P1-7 | pm2.5 mismatch: harness regex wanted literal `pm25`, router tokenizes `pm2.5`→`pm2_5`; `No` audited as target | Consume core's shared `canonical_token()` (guarded local replication as fallback) across ALL harness column regexes (target, entity, covariate, leakage, guidance templates, affinity/sub-domain tokens) | `services/timeseries_harness/harness.py` |
| P1-2 | `'YYYY-MM'` monthly stamps unparseable → grid audits computed zero deltas, claimed complete | Reduced-precision formats (`%Y-%m`, `%Y/%m`) parsed; epochs computed as tz-naive UTC seconds via pure datetime arithmetic (OS `mktime` raises OSError on Windows for the pre-1970 1749/1949 histories); monthly grid checks + inferred-frequency labels | `harness.py` (`_parse_sortable_timestamp`, `_infer_frequency_label`) |
| P1-8/P1-9 | Beijing's year/month/day/hour never composed; `No` (row index) = entity key → vacuous passes, stationarity on the 1..10000 ramp | Composite date-part axis: consume core's `metadata['composite_temporal_axis']` (guarded: profile field / `columns` / `parts` / plain list variants) with a local canonical-part fallback; rows get a composed-timestamp column before gates 02/06 + findings audit; dense 1..N identifier ramps excluded from entity keys | `harness.py` (`_resolve_timestamp_axis`, `_find_composite_date_part_columns`, `_looks_like_dense_row_index`) |
| P1-5 | ADF/KPSS hard cap 40≤n≤2000 skipped sunspots (2,820) and AAPL (8,465) | Cap raised to **5,000** with a **5s wall-clock budget** (`StationarityTimeBudgetExceeded` → heuristic fallback, explicitly noted in the finding); guarded numpy fast path for n≥600 (pure-Python AIC loop measured 17.8s on sunspots; small-n pure path bit-identical, pinned by exact-value tests) | `services/timeseries_harness/stationarity.py`, `harness.py` |
| P1-4 | One payload, two answers: finding flagged all 1,830 AAPL gaps "critical" while the gate exempted the 1,542 weekends | The structural non-trading-day classifier is module-level and shared: TS_FINDING_02 now consumes the SAME `_audit_temporal_grid_steps` stats as TS_GATE_06 (numbers also exposed as structured gate `evidence`); exchange-calendar remedy wording | `harness.py` (`_is_structural_non_trading_gap`) |
| P1-6 | Box-Jenkins airline (144, `Month`/`Passengers`) scored 0.1846 < 0.20 floor → generic EDA | Harness-side affinity floor: the minimal canonical series (exactly one parseable temporal column + one numeric measure, ≥12 rows) carries timeseries affinity ≥ 0.30, name-independently (router side is core's) | `harness.py` (`_is_minimal_canonical_series`) |

## Before / after on the same real data

| Question (mission) | Round 4 (before) | Round 5 (after) |
|---|---|---|
| **Airline routing now timeseries?** | ❌ `general`, conf 0.185 under BOTH natural and neutral names (below the 0.20 floor); no grid audit, no ADF/KPSS | ✅ `timeseries`, conf **0.30 under both names**; monthly grid **VERIFIED** (median step 2,678,400s, 0 gaps, "monthly"); **ADF/KPSS fires in the live pipeline with exactly the counterfactual values**: ADF t=0.8154 (5% crit −2.86, cannot reject unit root), KPSS η=2.7395 (5% crit 0.463, rejects stationarity) → regime **"Unit-root (first-difference the series)"** on `Passengers` |
| **pm2.5 gaps 4.72% now caught?** | ❌ TS_FINDING_05 audited `No`; the 2,067 NA readings invisible; hourly grid unverified (median_step 0.0); stationarity on the row-index ramp | ✅ target column **`pm2.5`**; missingness caught — findings sample (core's stride-5 systematic sample, 8,765 rows) measures **409 missing = 4.67%**, full-file profile null ratio **0.0472** (ground truth 2,067/43,824 = 4.72%); stationarity runs on pm2.5 levels (first-half mean 99.7, not 2,500.5); composite axis composed from year/month/day/hour; hourly grid verified as regular at stride×3,600s with 0 gaps / 0 unparseable rows |
| **Sunspots grid verified?** | ❌ median_step_seconds=0.0, zero deltas computed, "complete grid" claimed without checking; ADF/KPSS skipped (n>2,000 cap) | ✅ median step **2,678,400s**, 0 gaps, frequency **"monthly"**, gate 06 genuinely verified; **ADF/KPSS fires on the full 2,820-observation history**: ADF t=−9.5938 (rejects unit root), KPSS η=1.1672 (rejects level-stationarity) → regime **"Trend-stationary (detrend; do not difference)"**; `Sunspots` selected as target by regex, no longer by column-order luck |
| **Apple finding/gate consistent?** | ❌ finding: 1,830 gaps / 3,797 steps "critical" incl. 1,542 weekends; gate: 288 gaps / 713 steps with weekends exempted — one payload, two contradictory grid audits | ✅ finding and gate report **identical numbers** (288 flagged weekday-holiday intervals / 713 missing steps; **1,542 pure-weekend intervals exempted** — exact ground-truth match), enforced by a shared classifier and cross-checkable via the gate's structured `evidence`; gate remedy now says "grid on the trading (business-day) calendar" instead of fabricating calendar-day bars |

**Routing accuracy 4/4 (5/5 runs incl. the neutral-name probes). All four mission questions: TRUE** (`round5_revalidation.summary.all_four_questions` in `timeseries_validation.json`).

## Honestly recorded caveats

1. **Airline confidence is exactly 0.30** — the minimal-canonical-series floor, not a strong schema signal (the dataset genuinely has no structural markers). Core's router low-evidence directive applies at that score; the honest statement is "weak but sufficient time-series evidence", not high confidence.
2. **Beijing findings sample**: core-agent-r5's orchestrator now hands the harness a systematic **stride-5 sample** (8,765 of 43,824 rows) instead of a head-truncated 10k window — a real improvement for chronological bias, but it means single-hour gaps below the stride are invisible to findings. The harness consumes the declared `sampling_stride` metadata and reports the underlying 3,600s (hourly) cadence; the full-file hourly grid (43,824/43,824 steps) remains verified by the Round-4 independent diagnostic.
3. **ADF/KPSS remains capped at 5,000 observations**: beijing (n=8,356 non-null pm2.5 in the sample) and AAPL (n=8,465) still fall back to the heuristic split-half screen — now with an explicit `adf_kpss_note` in the finding instead of a silent skip.
4. **Sunspots regime is "Trend-stationary"** — the joint ADF/KPSS disagrees with the pure heuristic screen (ρ₁=0.922 "non-stationary"). Both are reported side by side; ADF rejects the unit root while KPSS rejects level-stationarity, which is the textbook diagnosis for a stationary-around-trend solar cycle and exactly why the joint matrix was worth wiring in.

## Remaining known gaps (out of Round-5 scope, recorded for the next round)

- Weather covariates `TEMP`/`DEWP`/`PRES`/`Iws` are still not in the historical-covariate regex (what_to_ignore stays empty on Beijing weather columns).
- `Sunspots` routes into the `demand_and_hierarchical_forecasting` sub-domain (no telemetry/astro tokens; default wins).
- Syntetos-Boylan intermittency machinery still fires on non-demand series (sunspot counts, equity prices) with no domain guard.
- The heuristic split-half screen is direction-blind on reverse-chronological files (AAPL: means 161.5 → 35.6 in file order); sorting the series before screening remains open.

## Reproduce (Round 5)

```
python -m benchmark.real_data.timeseries.run_round5          # cached downloads -> results_round5_raw.json + round5_revalidation block
python -m pytest -p no:cacheprovider -q tests/test_swarm_timeseries.py services/timeseries_harness   # regression suite
```
