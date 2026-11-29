# Time-Series & Forecasting Swarm Benchmark Report

**Agent**: `timeseries-agent-r3` (Round 3) · **Domain**: `timeseries` · **Date**: 2026-11-25 (Round 7 honesty update: 2026-11-27)
**Test file**: `tests/test_swarm_timeseries.py` (64 test items, 420 assert statements — all passing, 0 xfail)
**Command**: `python -m pytest -p no:cacheprovider -q tests/test_swarm_timeseries.py services/timeseries_harness` → **76 items green** (64 swarm + 12 domain suite)

## 1. Datasets (20 famous time-series sources)

| # | Dataset | Modeled After | Rows × Cols | Sub-domain | Injected Flaw | Detected |
|---|---------|---------------|-------------|------------|---------------|----------|
| 1 | `m5_walmart_demand` | Kaggle M5 Forecasting Accuracy (Walmart) | 8 × 14 | demand | Zero-inflation (85% zeros, wide `d_1..d_6` grid) | ✅ `TS_GATE_04` + SB Intermittent (ADI=6.86) + **new** `TS_FINDING_06` wide-grid audit (4 pre-launch series, 0 missing cells) |
| 2 | `rossman_store_sales` | Kaggle Rossmann Store Sales | 12 × 9 | demand | `Open==0` with `Sales=5230` + unlagged `Customers` | ✅ `TS_FINDING_04` critical + `Customers` in what_to_ignore + gate 5 |
| 3 | `favorita_grocery_sales` | Kaggle Corporación Favorita | 10 × 8 | demand | Negative `unit_sales` (returns, −2.5) + unlagged oil price | ✅ Gate 4 (non-positive) + gate 5 (`dcoilwtico`, `transactions`) |
| 4 | `m4_competition_quarterly` | M4 Forecasting Competition (Quarterly) | 12 × 8 | demand | `cv_strategy=random_kfold`, `shuffle=True` | ✅ `TS_GATE_03` blocker → walk-forward mandate + **new** corrective CV plan (H=8) + `TS_FINDING_07` |
| 5 | `pjm_energy_load` | PJM Hourly Energy Consumption | 10 × 8 | telemetry | Irregular grid: 3-hour gap (2 missing periods) | ✅ `TS_GATE_06` + `TS_FINDING_02` (1 gap, 2 steps) |
| 6 | `uci_household_electric_power` | UCI Individual Household Electric Power | 10 × 8 | telemetry | Duplicate timestamp (repeated meter minute) | ✅ Gate 2 duplicate blocker + critical grid finding |
| 7 | `airline_passengers_box_jenkins` | Box & Jenkins Airline Passengers 1949-1950 | 20 × 9 | demand | Non-stationarity (trend × multiplicative seasonality) | ✅ `TS_FINDING_03` non-stationary + ADF/KPSS/differencing guidance |
| 8 | `sunspots_monthly` | SILSO WDC Sunspot Number | 10 × 8 | demand | Unsorted rows (2 backward transitions) | ✅ Gate 2 unsorted blocker + critical grid finding |
| 9 | `beijing_pm25` | UCI Beijing PM2.5 (PRSA, Dongsi) | 12 × 8 | telemetry | Missing target values (2 PM2.5 dropouts, 16.7% null) | ✅ `TS_FINDING_05` — causal LOCF imputation guidance |
| 10 | `bitcoin_daily_prices` | Bitcoin daily OHLCV | 12 × 9 | macro | Lookahead `future_close_price` (t+1 realized close) | ✅ Gate 3 blocker + what_to_ignore leakage pattern |
| 11 | `stock_index_daily` | SPY & QQQ daily OHLCV | 12 × 8 | macro | Two unlabeled series mixed (no ticker column) | ✅ Gate 2 duplicates + unlabeled-series root-cause hint |
| 12 | `wikipedia_web_traffic` | Kaggle Web Traffic (Wikipedia views) | 12 × 8 | demand | None — clean baseline | ✅ All **8** gates PASS; Smooth regime; zero false positives |
| 13 | `intermittent_spare_parts_demand` | Croston/intermittent demand benchmarks | 12 × 8 | demand | `metric=mape` on 75%-zero lumpy demand | ✅ Gate 4 → WAPE/MASE/RMSSE/Croston + Intermittent (ADI=4.0) + **new** CV plan (H=4) |
| 14 | `iot_machine_telemetry` | NASA/IMS-style CNC vibration telemetry | 16 × 9 | telemetry | Sensor flatline (constant `coolant_flow_lpm`) | ✅ Constant-column ignore guidance + zero-entropy finding |
| 15 | `exchange_rate_daily` | ECB daily USD/JPY & USD/EUR rates | 12 × 8 | macro | None — clean baseline (weekend skip) | ✅ Gates 1/2/3/5/6 PASS; weekend ≠ missing; **new** gates 7/8 pass (negative control) |
| 16 | `m5_wide_grid_gaps` **(new)** | M5 wide `d_1..d_7` grid with ETL cell drops | 8 × 14 | demand | Missing `d_5` cell + pre-launch zero rows | ✅ **`TS_GATE_06` wide-grid failure on `d_5`** + `TS_FINDING_06` (1 missing cell, 2 pre-launch series, max streak 7) |
| 17 | `m5_aggregate_level_coherence` **(new)** | M5 aggregation levels (broadcast Total column) | 9 × 8 | demand | `total_sales=27 ≠ 11+9+5=25` on 2026-05-02 | ✅ **`TS_GATE_08` coherence failure** (`1 of 3` timestamps incoherent, MinT remediation) |
| 18 | `rossmann_lead_lag_leakage` **(new)** | Rossmann (ungrouped self-join bug) | 12 × 8 | demand | `peer_sales` = other store's same-day Sales; Store 2 = Store 1 lag-1 copy | ✅ **`TS_GATE_08` cross-series duplication + lead-lag leakage** naming `peer_sales` and the copied series |
| 19 | `m5_uncertainty_wspl` **(new)** | M5 Uncertainty track (9 quantiles/item) | 8 × 14 | demand | Quantile columns evaluated with `metric=rmse` | ✅ **`TS_GATE_07` pinball/WIS mandate** with the M5 9-level grid `0.005..0.995` |
| 20 | `gefcom2014_load_forecast` **(new)** | GEFCom2014 zonal load (ISO-NE) | 12 × 8 | telemetry | None — declares `forecast_horizon=24`, walk-forward CV | ✅ **Gate 3 passes AND emits the CV plan** (4 expanding origins, test/purge/embargo = 24) + `TS_FINDING_07_CV_PLAN` |

Flaw rotation now covers: irregular grids, lookahead leakage, random-split leakage, MAPE-on-zero-inflation, non-stationarity, duplicate timestamps, unsorted rows, mixed series without grouping, zero-inflation, negative demand, missing values, impossible values (closed-store sales), sensor flatlines — plus the four Round-3 flaw classes: **wide-grid cell drops, hierarchical incoherence, cross-series/lead-lag leakage, point-metric-on-quantiles**.

## 2. Results

| Metric | Score |
|--------|-------|
| Routing accuracy (orchestrator primary = TIMESERIES) | **20/20 = 1.00** |
| TS affinity ≥ 0.70 and top routing score | **20/20 = 1.00** |
| Sub-domain accuracy (3 sub-domains) | **20/20 = 1.00** |
| Flaw-detection recall (17 flawed datasets) | **17/17 = 1.00** |
| False positives on clean baselines (wikipedia, FX, GEFCom) | **0** |
| Total assertions (swarm file) | **518 passed, 0 xfail** |
| Quality gates per payload | **8 typed gates** (was 6) |

## 3. Round 3 implementation (T1–T5, all in `services/timeseries_harness/**`)

1. **T1 — Wide `d_1..d_k` day-grid audit (`harness.py`).** The flagship M5 schema previously bypassed gates 02/06 by explicit code (`_audit_temporal_grid_steps` → `None`). New `_audit_wide_day_grid()` parses day-cell columns as a per-entity integer calendar axis and detects: missing day cells (gate 06 failure, e.g. dropped `d_5`), duplicate day indices and non-contiguous day columns (gate 02 blocker, e.g. `d_3`/`D_3`, missing `d_4`), misaligned entity day ranges, and pre-launch leading-zero streaks (`TS_FINDING_06_WIDE_DAY_GRID_AUDIT` with the M5 rule: exclude pre-launch periods from RMSSE denominators). Fixtures: `m5_wide_grid_gaps` (fires) + `m5_walmart_demand` (clean negative control) + inline duplicate/gap unit cases.
2. **T2 — Hierarchical coherence + cross-series lead-lag leakage (`TS_GATE_08`).** Verifies `Total == Σ children` per timestamp (0.5% tolerance) for broadcast Total columns, `parent_id`-linked nodes, and Total-labelled entity rows — an incoherent hierarchy can no longer pass silently. Cross-series detection flags (a) feature columns mirroring another series' target at the same timestamp on ≥90% of evaluated rows (ungrouped merge bug) and (b) target series that are exact lag-k copies of another series; both use non-zero match guards so zero-inflated retail panels don't false-positive. Fixtures: `m5_aggregate_level_coherence` (Total ≠ Σ → fires), `rossmann_lead_lag_leakage` (both checks fire), coherent-total + clean-panel negative controls, parent_id unit case.
3. **T3 — Probabilistic evaluation gate (`TS_GATE_07`).** Detects quantile level columns (`q_0.005..q_0.995`, `p50`, `pred_q0.5`), interval bounds (`lower_95`/`upper_bound`), and uncertainty metadata; fails with the M5-Uncertainty 9-quantile grid, pinball/quantile-loss mandate, WIS/Winkler aggregation, coverage calibration, naive-quantile benchmark (pinball at p=0.5 = MAE), and the zero-inflated-sparse-quantile caveat whenever the declared metric is not quantile-aware. Fixture: `m5_uncertainty_wspl` (metric=rmse → fires); `metric=pinball` passes (negative control).
4. **T4 — `TS_GATE_03` → CV-plan emitter.** Reads H from `forecast_horizon`-style metadata or a `horizon` column and emits a concrete plan — 4 rolling origins, test window = H, purge = H, embargo ≥ H, boundary assertion `max(train_ts) + embargo ≤ min(val_ts)`, expanding vs sliding by sub-domain — on **both** the veto and pass branches, plus machine-readable `TS_FINDING_07_CV_PLAN`. Fixtures: `gefcom2014_load_forecast` (passes with plan), `m4_competition_quarterly` (fails with corrective plan, H=8), `intermittent_spare_parts_demand` (H=4).
5. **T5 (P2) — Pure-Python ADF + KPSS (`stationarity.py`).** ADF via OLS normal equations (Gauss-Jordan), AIC lag selection, hard-coded MacKinnon critical values (−3.43/−2.86/−2.57), Newey-West HAC t-stat reported alongside; KPSS with Newey-West long-run variance on demeaned levels and Kwiatkowski criticals (0.739/0.463/0.347); joint 2×2 regime matrix (Stationary / Unit-root / Trend-stationary / Inconclusive) wired into `TS_FINDING_03` for contiguous 40 ≤ n ≤ 2000 series — pooled wide-grid day cells are excluded (not one series) and short samples keep the heuristic screen. Proven by deterministic unit tests: random walk → `Unit-root (first-difference)`, stationary AR(1) → `Stationary`, differenced trend → `Stationary`; wired path proven on a 48-obs series; benchmark fixtures (≤20 rows) are honestly below the n ≥ 40 bar.

**Bonus bug fix:** `_find_temporal_columns` picked the first temporal-*tagged* column in file order, so Rossmann's `DayOfWeek` (tagged via the `day` profiler token) outranked the actual `Date` datetime column — gate 02 false-flagged the weekday `7→1` wraparound as "unsorted timestamps" on a perfectly sorted panel. Temporal columns are now prioritized: datetime dtype → semantic tag → name regex.

## 4. Regression status

- `tests/test_swarm_timeseries.py` + `services/timeseries_harness` (full owned scope): **76/76 green** (64 swarm items + 12 domain suite; 69 items before Round 7)
- Read-only verification of suites exercising this harness: `test_sota_timeseries_supply_chain_30.py -k sota_timeseries` (30/30), `test_end_to_end.py -k timeseries` (1/1), `test_real_world_behavior_matrix.py -k timeseries` (1/1) — all green; their gate assertions are `>=`-based so the 6→8 gate expansion is compatible.
- Gate count contract: `tests/test_swarm_timeseries.py` was the only suite pinning the timeseries gate count exactly (updated 6 → 8 per the Round-3 plan).

## 5. Core change requests (cannot be fixed within my ownership)

1. `libs/harness_core/models.py`: `GateCheckResult` has no structured `evidence` rows (failing entity/timestamp samples) — gate details are prose strings; A2 would make gates machine-verifiable.
2. `libs/harness_core/profiler.py`: quarterly period strings (`2024Q1`) get dtype `datetime` but domain `_parse_sortable_timestamp` cannot sort them, so grid audits skip quarterly panels (M4).
3. `services/router_service/classifier.py`: mirror the famous-dataset tokens (`pm25`, `sunspots`, `global_active_power`, `exchange_rate`, `sub_metering`) router-side so TS routing stays robust if the timeseries service is unavailable.

## 6. Top remaining gaps (honest)

1. **Cross-series lead-lag is exact-copy only (lags 1–2)**: scaled, rounded, or lag-7 weekly copies evade gate 8; a CCF significance-envelope audit needs longer panels than the 8–20-row fixture cap.
2. **ADF/KPSS never fires on benchmark fixtures**: the wired path needs ≥ 40 observations and all benchmark datasets are ≤ 20 rows (hygiene cap), so the real unit-root tests are proven by synthetic unit tests only.
3. **Bottom-level M5 grids can't be coherence-checked**: without Total/parent rows gate 8 passes with a "verify after aggregation" note; MinT enforcement remains advisory for the harness.
4. **Gate 7 mandates but never computes pinball/WIS**: the harness deliberately computes no forecasts; coverage calibration and naive-quantile baselines stay execution-pipeline responsibilities.
5. **Timezone/DST discontinuity detection** is still guidance text only — never tested numerically on timestamps.

## 7. Round 7 honesty updates (2026-11-27, P3 + P1.6-ts)

1. **sMAPE removed everywhere (L10 F5/F19).** FPP3 5.8 does not recommend sMAPE either; gate-04 details + library remediation, the TS_06 angle (title, methodology, key_metrics) and every other recommendation now point at WAPE/MASE/RMSSE with an explicit zero-scale caveat (MASE/RMSSE undefined when the in-sample naive scale is 0 — flag/skip; WAPE undefined only when every actual is zero). A grep test sweeps all playbook constants, all three sub-domain angle/gate/insight/workflow sets, and the full runtime payloads of all 20 fixtures for the banned token.
2. **Benchmark honesty (L10 F4/F17/F28).** "Beat seasonal naive" is now framed as a LOW bar — M5: only 7.5% of 2,666 teams beat the best statistical benchmark; ETS/ARIMA is the practical bar; report skill scores with bootstrap CIs over multiple horizons (fev-bench/GIFT-Eval practice) — in TS_GATE_07 details (both quantile branches), the gate-07 library remediation, the TS_06 angle, and TS_FINDING_07_CV_PLAN.
3. **Temporal-split mandate, ts version (P1.6 + L15 takeaway 8).** The gate-03 CV-plan emitter carries "train-vs-test AUC (adversarial validation) is the standard cheap shift detector — run it" on both the pass and veto branches, in the machine-readable plan dict, and in TS_FINDING_07_CV_PLAN. Agent report/CV-plan free-text metadata implying a random split (stratified / k-fold / train_test_split / shuffle) is now vetoed on timestamped panels; temporal-affirming reports ("walk-forward", "rolling origin", …) are exempt, and bare "random" (e.g. "random forest") never trips. Distinct from the healthcare sibling's `temporal_validation_mandate` gate — this one stays TS_GATE_03, forecasting context.
4. **FM/LLM caveat (L10 F24 + L04 F13).** New finding `ts_finding_fm_pretraining_overlap` (warning) fires when metadata declares or mentions Chronos/TimesFM/Moirai/LLMTime/TimeGPT/Lag-Llama/TinyTimeMixer/TiRex/Kairos/GPT-style forecasters: only 6% of 401 benchmark datasets never appeared in TSFM pretraining (arXiv 2510.13654 family), zero-shot "wins" need a temporal-barrier/pretraining-overlap caveat, and LLM backtests on historical data are not skill evidence (arXiv 2608.02985). The uncertainty gate (TS_GATE_07) library remediation carries the same doc-level caveat.
5. **MinT wording (L10 F23).** Wherever MinT was recommended (gate-08 fail + bottom-level branches, gate-08 library remediation, TS_07_HIERARCHICAL angle, TS_FINDING_06 wide-grid action, sub-domain description + workflow step 6): benchmark OLS/WLS/MinT against bottom-up (FPP3 examples: MinT best in one, OLS best in another) — do not assume MinT wins.
6. **Cross-series split note (L04 F12).** Multi-series panels with shared observation dates get "correlated series across splits = temporal overlap leakage (arXiv 2510.13654); split by time, not by series alone" in TS_GATE_08 details (all branches) and in TS_FINDING_07_CV_PLAN when a horizon is declared. Wide d_1..d_k grids qualify (all entity rows share the day columns); univariate panels and non-overlapping device windows stay clean.
7. **Tests.** +7 Round-7 tests (sMAPE-absence grep, LOW-bar wording, adversarial-validation line, agent-report random-split veto with exemptions, FM finding fires/silent, MinT benchmark wording, cross-series note) — 69 → **76 items green** with `services/timeseries_harness`.
