"""Deep Time-Series & Forecasting domain playbooks inspired by winning Kaggle solutions.

Covers:
1. demand_and_hierarchical_forecasting (M5 Forecasting Accuracy, Store Sales / Rossmann, Favorita, Web Traffic, Airline Pax, Call Center Arrivals)
2. telemetry_iot_and_anomaly_detection (ASHRAE Energy, ERCOT Load, Industrial IoT Bearing Vibration, Cloud CPU/Memory, Solar PV Irradiance)
3. macro_and_financial_timeseries (G-Research Crypto, Jane Street / Optiver Realized Volatility, FRED Macro Yield Curve & CPI, Commodity Futures)
"""

# --------------------------------------------------------------------------------------
# Round 7 changelog (P3 honesty pass: L10 F4/F5/F19/F23-F24, L04 F12/F13, L15 takeaway 8):
# - sMAPE removed from every recommendation (FPP3 5.8 does not recommend it either);
#   zero-scale guidance is now MASE/RMSSE/WAPE with an explicit zero-scale caveat
#   (MASE/RMSSE are undefined when the in-sample naive scale is 0).
# - "Beat seasonal naive" reframed as a LOW bar: M5 — only 7.5% of 2,666 teams beat the
#   best statistical benchmark, so ETS/ARIMA is the practical bar; report skill scores
#   with bootstrap CIs over multiple horizons (fev-bench / GIFT-Eval practice).
# - MinT advice softened to "benchmark OLS/WLS/MinT against bottom-up" (FPP3 examples:
#   MinT best in one, OLS best in another) — do not assume MinT wins.
# - Gate 03 remediation adds adversarial validation (train-vs-test AUC) as the standard
#   cheap shift detector (L15 takeaway 8).
# - Gate 07 remediation carries the foundation-model caveat: only 6% of 401 benchmark
#   datasets never appeared in TSFM pretraining (arXiv 2510.13654 family); LLM backtests
#   on historical data are not skill evidence (arXiv 2608.02985).
#
# Wave 0 (TS batch) changelog:
# - Gate 04 remediation adds MAAPE (Kim & Kim 2016: mean arctan(|y - y_hat| / |y|),
#   bounded [0, pi/2], zero-division-proof) to the zero-inflation metric vocabulary.
# - New TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF: an LLM/foundation-model forecaster
#   passes only with declared `baseline_skill` evidence (Tan et al., NeurIPS 2024:
#   removing the LLM component improved accuracy in 26 of 26 cases with ~12,000x fewer
#   parameters, ~1,400x faster training). Evidence is demanded, the family is never banned.
#
# Wave 1 (TS batch) changelog:
# - New TS_GATE_10_SKILL_VS_BASELINE_FAMILY: the universal 7.5% rule - ANY declared
#   forecast model (classical or FM), not just the FM family of gate 09, must carry
#   skill-vs-baseline evidence: declared `baseline_skill` metadata or computed skill
#   rows (a benchmark-family row in the cv_fold_scores report). M5 Accuracy: only 7.5%
#   of the 5,507 participating teams beat the bottom-level exponential-smoothing
#   benchmark ES_bu (92.5% did not), many on misleading validation; the required
#   baselines are seasonal_naive plus the ES_bu/Comb family (now actual benchmark
#   rows: studio/forecast.py ses/holt/damped/comb, benchmark/kaggle/m5_replay.py es_bu).
#   The same `baseline_skill` key satisfies gates 09 and 10 - an evidenced forecaster
#   is never failed twice.
#
# Wave 2 (TS batch) changelog:
# - New studio/reconciliation.py: the MinT machinery this playbook always advised
#   benchmarking (summing matrix S, OLS + structural-WLS projections, Ledoit-Wolf-
#   style shrinkage covariance, benchmark_reconciliation() running base vs bottom-up
#   vs OLS vs WLS vs MinT-shrink per level) - the benchmark-first pattern, honoring
#   "do not assume MinT wins". New advisory finding
#   ts_finding_mint_reconciliation_available fires whenever a hierarchy context exists;
#   TS_GATE_08 (the coherence CHECK) stays independent of the reconciliation FIX -
#   an incoherent hierarchy still trips gate 08, because reconciling garbage base
#   forecasts yields confidently coherent garbage.
# - benchmark/kaggle/m5_replay.py: two-tier public/private evaluation (the documented
#   first/second temporal half of the fixed 28-day window): wrmsse_public AND
#   wrmsse_private per method (+ WIS per tier), the submission-attempt counter as a
#   first-class output field (the Baidu lesson: a submission limit is regularization
#   on the test set), per-tier winner-validation asserts, and the shake-up detector -
#   the Mercedes -2,700-place lesson ("public LB was effectively useless"): never
#   tune on the public tier within a run.
# --------------------------------------------------------------------------------------

from __future__ import annotations

from typing import Any

from libs.harness_core.models import (
    AnalysisAngle,
    CompetitionInsight,
    CriticalityLevel,
    QualityGate,
)

SUB_DOMAINS: dict[str, dict[str, Any]] = {
    "demand_and_hierarchical_forecasting": {
        "name": "Demand & Hierarchical Panel Forecasting",
        "description": (
            "Multi-series panel data (entity_id + timestamp) with intermittent or zero-inflated "
            "demand (Croston/Tweedie), price elasticity & promotional calendars, holiday lead/lag "
            "windows, and hierarchical reconciliation chosen by benchmarking OLS/WLS/MinT against "
            "bottom-up (FPP3 examples: MinT best in one, OLS best in another - do not assume "
            "MinT wins)."
        ),
        "keywords": {
            "store",
            "store_id",
            "store_nbr",
            "item",
            "item_id",
            "item_nbr",
            "sku",
            "sku_id",
            "product",
            "product_id",
            "sales",
            "unit_sales",
            "demand",
            "demand_qty",
            "quantity",
            "units",
            "views",
            "pax_volume",
            "calls_offered",
            "aht_sec",
            "promo",
            "promotion",
            "discount",
            "price",
            "sell_price",
            "holiday",
            "is_holiday",
            "stateholiday",
            "schoolholiday",
            "snap",
            "snap_ca",
            "event_name",
            "department",
            "dept_id",
            "category",
            "cat_id",
            "state_id",
            "onpromotion",
            "seasonal_index",
            "route_series_id",
            "queue_series_id",
            "passengers",
            "visits",
        },
        "workflow": [
            "1. Enforce Panel Temporal Grid Integrity: Sort strictly by (entity_id, timestamp), verify sampling frequency (daily/weekly/hourly/15-min), and reindex explicit missing date gaps per series before computing any lags or rolling windows.",
            "2. Separate Covariate Causality Classes: Classify features into (a) Static Entity Metadata (store_type, cat_id), (b) Known-in-Advance Future Covariates (calendar, SNAP days, planned promotions, scheduled price), and (c) Historical Observed Covariates (foot traffic, weather actuals, oil price, jet fuel) which MUST be shifted by at least forecast horizon H.",
            "3. Profile Intermittency & Zero-Inflation: Compute zero-demand ratio, ADI (Average Demand Interval), and CV^2 per series to classify Smooth, Erratic, Intermittent, or Lumpy regimes; differentiate true zero demand from stockout/closed-store censorship.",
            "4. Multi-Seasonal & Calendar Decomposition: Apply STL / MSTL decomposition across intraday, day-of-week, day-of-month, paydays/SNAP cycles, and annual seasonality; construct pre/post holiday lead-lag window counters (-7 to +3 days).",
            "5. Horizon-Safe Feature Engineering: Build grouped lag features (t-H, t-H-7, t-H-14, t-H-28), multi-scale rolling aggregations (mean, std, skewness, decay-weighted EMA over 7/14/28/56/90 windows), and momentum ratios (rolling_mean_7 / rolling_mean_28) strictly shifted past the forecast cutoff.",
            "6. Scale-Free Loss & Hierarchical Reconciliation: Train with Tweedie (p=1.1-1.5) or Poisson objective for zero-inflated counts or log1p(y) for multiplicative retail sales; validate across multiple rolling walk-forward cutoffs using WAPE, RMSSE, or MASE (skip MASE/RMSSE on constant training windows where the naive scale is 0 - never feed inf/NaN into aggregates), and benchmark OLS/WLS/MinT reconciliation against bottom-up across store/category hierarchies (FPP3 examples: MinT best in one, OLS best in another - do not assume MinT wins; implemented in studio/reconciliation.py - Hierarchy + benchmark_reconciliation).",
        ],
    },
    "telemetry_iot_and_anomaly_detection": {
        "name": "Telemetry, IoT Sensor Streams & Anomaly Detection",
        "description": (
            "High-frequency sensor, energy grid, server, and operational metric streams focusing on "
            "sampling jitter, missing timestamp gaps, rolling z-score / IQR / isolation anomalies, "
            "regime shifts & change-point detection (CUSUM / Pettitt), and spectral Fourier periodicity."
        ),
        "keywords": {
            "sensor",
            "sensor_id",
            "host_sensor_id",
            "inverter_sensor_id",
            "device",
            "device_id",
            "telemetry",
            "meter",
            "meter_id",
            "meter_reading",
            "temperature",
            "air_temperature",
            "dew_temperature",
            "temp_c",
            "temp_f",
            "module_temp_c",
            "pressure",
            "vibration",
            "vibration_rms",
            "kurtosis_val",
            "spindle_rpm",
            "voltage",
            "current",
            "humidity",
            "cpu",
            "cpu_usage_pct",
            "mem_usage_pct",
            "disk_iops",
            "memory",
            "latency",
            "throughput",
            "anomaly",
            "rolling_zscore",
            "fault",
            "alarm",
            "signal",
            "frequency",
            "hz",
            "watt",
            "kwh",
            "load_mw",
            "wind_gen_mw",
            "ac_power_kw",
            "ghi_irradiance",
            "building_id",
            "site_id",
            "zone_id",
            "pm25",
            "pm10",
            "global_active_power",
            "sub_metering",
            "air_quality",
        },
        "workflow": [
            "1. Audit Sampling Jitter, Dropouts & Clock Drift: Inspect inter-arrival time deltas (dt = t_i - t_{i-1}), flag irregular sampling intervals, sensor freeze-ups (zero variance flatlines), and dropout bursts.",
            "2. Causal Gap Imputation: Resample to a regular temporal grid using forward-fill (LOCF) or Kalman/causal spline interpolation with explicit gap-duration indicators; NEVER use bidirectional linear interpolation across train/test boundaries.",
            "3. Spectral & Multi-Cycle Baseline Extraction: Compute FFT / periodogram and MSTL to isolate diurnal (24h), weekly (168h), and operational duty-cycle harmonics from raw sensor readings.",
            "4. Residual-Based Anomaly Scoring: Score point and collective anomalies on deseasonalized STL residuals using causal rolling Median Absolute Deviation (MAD), adaptive rolling z-scores, and Isolation Forest.",
            "5. Change-Point & Regime Shift Detection: Run cumulative sum (CUSUM), Pettitt, or BOCPD (Bayesian Online Change Point Detection) to separate persistent baseline shifts/recalibrations from transient spikes.",
            "6. Event-Window Evaluation: Evaluate anomaly detectors with sequence-aware precision/recall (NAB / affiliation metrics) and lead-time-to-failure rather than point-wise accuracy under random splits.",
        ],
    },
    "macro_and_financial_timeseries": {
        "name": "Macroeconomic & Financial Market Time-Series",
        "description": (
            "Non-stationary random-walk price/rate processes, log-returns and fractional "
            "differencing, volatility clustering (ARCH/GARCH), structural breaks, cointegration, "
            "and strict causal expanding/sliding window backtesting with purge/embargo gaps."
        ),
        "keywords": {
            "open",
            "high",
            "low",
            "close",
            "open_price",
            "high_price",
            "low_price",
            "close_price",
            "adj_close",
            "vwap",
            "volume",
            "return",
            "target_return",
            "log_return",
            "volatility",
            "spread",
            "term_spread",
            "bid",
            "ask",
            "ticker",
            "asset",
            "asset_id",
            "contract_series_id",
            "symbol",
            "yield",
            "ust_10y_yield",
            "ust_2y_yield",
            "inflation",
            "gdp",
            "cpi",
            "cpi_yoy",
            "fed_funds_rate",
            "interest",
            "fx",
            "exchange_rate",
            "portfolio",
            "sharpe",
        },
        "workflow": [
            "1. Non-Stationarity & Unit-Root Audit: Run Augmented Dickey-Fuller (ADF) and KPSS tests on raw price/index levels; transform I(1) levels into log-returns r_t = log(P_t / P_{t-1}) or apply fractional differencing (d in [0.2, 0.6]) to achieve stationarity while preserving memory.",
            "2. Survivorship & Timestamp Alignment Check: Verify point-in-time (as-of / publication lag) timestamps for macro releases and financial bars; prevent asynchronous cross-asset lookahead.",
            "3. Volatility Clustering & Conditional Heteroskedasticity: Test squared returns for ARCH effects (Ljung-Box / Engle's ARCH test), compute realized volatility across multi-scale windows, and normalize features by rolling causal volatility.",
            "4. Cointegration & Cross-Series Lead-Lag Analysis: Test linear combinations of non-stationary levels via Engle-Granger or Johansen cointegration tests to extract mean-reverting spread residuals.",
            "5. Regime & Structural Break Identification: Detect macro/market regime transitions (volatility expansion, liquidity crunches, policy rate shifts) via Chow / Bai-Perron tests or Hidden Markov Models.",
            "6. Purged & Embargoed Walk-Forward Backtesting: Validate with expanding or sliding walk-forward windows incorporating a mandatory purge and embargo period equal to the target return horizon H to eliminate overlapping label leakage.",
        ],
    },
}


FIELD_GUIDANCE_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "critical": [
        {
            "field_pattern": r"(timestamp|datetime|date|ds|time|period|week|month|dt|recorded_at|observed_at|wm_yr_wk)",
            "criticality": CriticalityLevel.MANDATORY,
            "reason": (
                "Primary temporal index governing causal ordering, sampling frequency, lag construction, "
                "seasonality extraction, and walk-forward validation split boundaries."
            ),
            "handling_instruction": (
                "Parse as timezone-aware or UTC normalized datetime, sort monotonically ascending within "
                "each entity/series, audit delta-t intervals for gaps, and extract cyclical calendar "
                "harmonics (sin/cos of hour, day-of-week, day-of-year)."
            ),
            "pitfalls": [
                "Sorting by row index instead of parsed datetime when rows arrive out of order.",
                "Implicitly dropping missing dates instead of reindexing onto a complete temporal grid, which corrupts lag(k) semantics.",
                "Mixing local daylight-saving timestamps with UTC timestamps across series.",
            ],
        },
        {
            "field_pattern": r"(series_id|entity_id|store_id|store_nbr|store|item_id|item_nbr|sku_id|product_id|sensor_id|device_id|building_id|meter_id|zone_id|site_id|asset_id|ticker|symbol|dept_id|cat_id|state_id)",
            "criticality": CriticalityLevel.MANDATORY,
            "reason": (
                "Panel entity / hierarchy identifier defining independent time-series trajectories "
                "in multi-series panel datasets."
            ),
            "handling_instruction": (
                "Group ALL lag, difference, rolling window, and expanding window operations strictly by "
                "the composite entity key before shifting across time. Use for hierarchical reconciliation "
                "and out-of-fold time-blocked target encoding."
            ),
            "pitfalls": [
                "Computing `.shift(k)` or `.rolling(w)` without `.groupby(entity_id)`, leaking the tail of series A into the head of series B.",
                "Treating high-cardinality raw IDs as continuous numeric values without categorical or target encoding.",
            ],
        },
        {
            "field_pattern": r"^(y|target|target_return|sales|unit_sales|demand|demand_qty|quantity|units|value|meter_reading|load_mw|ac_power_kw|views|pax_volume|calls_offered|cpu_usage_pct|vibration_rms|ust_10y_yield|cpi_yoy|close|close_price|adj_close|return|log_return|load|consumption|revenue|passengers|visits|exchange_rate|pm25|pm10|sunspot_count|global_active_power)$",
            "criticality": CriticalityLevel.MANDATORY,
            "reason": (
                "Primary endogenous target series y_t to be forecast or monitored for anomalies, "
                "and the source for autoregressive lags and rolling statistics."
            ),
            "handling_instruction": (
                "Inspect distribution skewness, zero-inflation ratio, and stationarity (ADF/KPSS). "
                "Construct autoregressive lags only for shifts >= forecast horizon H (or use recursive "
                "step-by-step prediction). Consider log1p, Box-Cox, or Tweedie loss for positive skewed data."
            ),
            "pitfalls": [
                "Using y_{t-1} directly in a direct multi-horizon model predicting t+7 when y_{t+6} is unknown at origin t.",
                "Evaluating MAPE on target series containing zeros or near-zero values (division by zero explosion).",
                "Fitting target scalers (StandardScaler/MinMaxScaler) on the full dataset including the validation/test horizon.",
            ],
        },
        {
            "field_pattern": r"(promo|promotion|onpromotion|holiday|is_holiday|stateholiday|schoolholiday|event|snap|is_weekend|day_of_week|dayofweek|planned_price|sell_price|day_ahead_lmp|seasonal_index|scheduled|calendar|discount_plan)",
            "criticality": CriticalityLevel.RECOMMENDED,
            "reason": (
                "Known-in-advance exogenous covariates (X_{t+h|t}) whose future values over the "
                "forecast horizon [t+1, t+H] are deterministic or scheduled at forecast origin t."
            ),
            "handling_instruction": (
                "Verify that values are genuinely known at forecast cutoff t for all future steps t+1..t+H. "
                "Engineer lead/lag countdown windows around holidays and promotions (e.g. days_until_holiday, "
                "days_since_promo_start, price_relative_to_rolling_max)."
            ),
            "pitfalls": [
                "Assuming ex-post realized discounts or emergency clearance markdowns were known in advance.",
                "Ignoring pre-holiday stockpiling (lead effect) and post-holiday demand dip (lag effect).",
            ],
        },
        {
            "field_pattern": r"(lag_|rolling_|ema_|ewm_|temperature|temp_c|temp_f|humidity|weather|rainfall_mm|ghi_irradiance|wind_speed|wind_gen_mw|dcoilwtico|jet_fuel_price|aht_sec|spindle_rpm|kurtosis_val|mem_usage_pct|disk_iops|volume|vwap|open_price|high_price|low_price|open|high|low|pressure|vibration|voltage|foot_traffic|customers)",
            "criticality": CriticalityLevel.RECOMMENDED,
            "reason": (
                "Historical observed exogenous covariates or autoregressive state features that "
                "carry high predictive signal but are only observable up to forecast origin t."
            ),
            "handling_instruction": (
                "Shift all concurrent observed covariates by at least the forecast horizon H (`X_{t-H}`) "
                "or forecast the covariate separately before feeding into the target model. Compute "
                "multi-horizon rolling ratios (e.g. rolling_7 / rolling_28) using strictly causal right-aligned windows."
            ),
            "pitfalls": [
                "Feeding unlagged concurrent `customers_t`, `volume_t`, or `weather_actual_t` at target timestamp t+H (severe lookahead leakage!).",
                "Using `center=True` in pandas `.rolling()` which leaks future observations into historical rolling means.",
            ],
        },
    ],
    "ignore": [
        {
            "field_pattern": r"(future_|post_|actual_after_|next_day_actual|realized_future|t_plus_\d+_actual|leaked_|target_next_)",
            "criticality": CriticalityLevel.IGNORE_OR_DROP,
            "reason": (
                "Direct future or post-horizon realized values that are unavailable at forecast origin t "
                "and cause catastrophic lookahead leakage."
            ),
            "handling_instruction": (
                "Drop immediately from feature matrix X; only retain as shifted ground-truth labels "
                "when constructing supervised horizon targets."
            ),
            "pitfalls": [
                "Allowing post-cutoff actuals into feature selection, which produces near-zero validation error and total production failure.",
            ],
        },
        {
            "field_pattern": r"(row_id|index|unnamed|random_id|shuffle_idx|uuid|record_hash|etl_batch_id|ingestion_ts)",
            "criticality": CriticalityLevel.IGNORE_OR_DROP,
            "reason": (
                "Arbitrary row surrogates, ETL batch metadata, or shuffle indices with no causal "
                "temporal relationship to the underlying stochastic process."
            ),
            "handling_instruction": (
                "Exclude from model features; if `row_id` encodes chronological order, replace with "
                "the explicit parsed timestamp and entity key."
            ),
            "pitfalls": [
                "Tree models memorizing `row_id` or `Unnamed: 0` as a proxy for time trend, failing completely out-of-sample.",
            ],
        },
    ],
}


ANALYSIS_ANGLES_LIBRARY: list[AnalysisAngle] = [
    AnalysisAngle(
        angle_id="TS_01_TEMPORAL_GRID_REGULARITY",
        title="Temporal Grid Regularity, Gap & Sampling Frequency Audit",
        business_question=(
            "Is the time series sampled at a consistent frequency per entity, and are missing timestamps "
            "implicit row omissions, sensor dropouts, or closed-business periods?"
        ),
        methodology=(
            "Group by panel entity key, sort by timestamp, and compute the empirical distribution of "
            "first differences `delta_t = t_i - t_{i-1}`. Identify duplicate `(entity_id, timestamp)` "
            "records, implicit calendar gaps, leading/trailing series birth/death dates, and timezone/DST transitions."
        ),
        statistical_or_domain_checks=[
            "Empirical mode and quantiles (p01, p50, p99) of inter-arrival time `delta_t` per entity",
            "Duplicate `(entity_id, timestamp)` key collision check",
            "Missing grid percentage after reindexing onto the complete theoretical `[min_t, max_t]` frequency grid",
            "Censored zero vs missing gap separation (e.g., store closed on Sunday vs missing telemetry packet)",
        ],
        key_metrics=[
            "grid_completeness_ratio",
            "duplicate_timestamp_count",
            "sampling_jitter_cv",
            "max_consecutive_gap_steps",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="TS_02_STATIONARITY_AND_TRANSFORMATION",
        title="Stationarity (ADF/KPSS) & Differencing / Variance-Stabilizing Transformation Assessment",
        business_question=(
            "Does the target series exhibit unit roots, deterministic trends, or mean-variance coupling "
            "that requires differencing, detrending, or variance stabilization before modeling?"
        ),
        methodology=(
            "Run joint Augmented Dickey-Fuller (ADF, null = unit root) and KPSS (null = stationarity) tests "
            "across representative series. Evaluate first differences (`y_t - y_{t-1}`), seasonal differences "
            "(`y_t - y_{t-s}`), fractional differencing, and Box-Cox / `log1p` transformations to stabilize "
            "heteroskedastic variance proportional to series level."
        ),
        statistical_or_domain_checks=[
            "Joint ADF p-value (< 0.05) and KPSS p-value (> 0.05) 2x2 regime matrix (Stationary, Unit-Root, Trend-Stationary, Heteroskedastic)",
            "Guerrero or log-likelihood profile for optimal Box-Cox lambda / log1p mean-variance slope check",
            "Zero-inflation / intermittency ratio (`P(y_t == 0)`) and ADI / CV^2 Syntetos-Boylan classification",
        ],
        key_metrics=[
            "adf_pvalue",
            "kpss_pvalue",
            "optimal_boxcox_lambda",
            "zero_demand_ratio",
            "adi_intermittency_index",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="TS_03_MULTI_SEASONAL_STL_AND_FOURIER",
        title="Multi-Seasonal STL Decomposition & Fourier Spectral Periodicity",
        business_question=(
            "What proportion of variance is driven by secular trend, multi-frequency seasonal cycles "
            "(diurnal, weekly, monthly, annual), and calendar/holiday shocks versus unpredictable noise?"
        ),
        methodology=(
            "Apply robust STL / MSTL decomposition (`y_t = T_t + S^{(1)}_t + S^{(2)}_t + R_t`) and compute "
            "Welch's power spectral density / Fast Fourier Transform (FFT) periodogram to discover dominant "
            "cyclical frequencies and construct compact Fourier harmonic pairs (`sin(2*pi*k*t/P), cos(2*pi*k*t/P)`)."
        ),
        statistical_or_domain_checks=[
            "Strength of Trend `F_T = max(0, 1 - Var(R_t) / Var(T_t + R_t))` and Strength of Seasonality `F_S`",
            "Top-k spectral peaks in FFT periodogram above white/red noise confidence floor",
            "Pre- and post-holiday impulse response curves (-7 to +7 days around major calendar events)",
        ],
        key_metrics=[
            "trend_strength_index",
            "seasonality_strength_index",
            "dominant_fourier_periods",
            "holiday_lift_multiplier",
        ],
        priority=2,
    ),
    AnalysisAngle(
        angle_id="TS_04_ACF_PACF_AND_HORIZON_SAFE_LAGS",
        title="Autocorrelation (ACF/PACF) & Horizon-Safe Lag/Rolling Feature Design",
        business_question=(
            "Which historical lag depths and multi-scale rolling momentum windows carry significant "
            "autoregressive memory without leaking observations inside the forecast horizon H?"
        ),
        methodology=(
            "Compute Autocorrelation (ACF), Partial Autocorrelation (PACF), and Ljung-Box Q-statistics up to "
            "multiples of the seasonal period. Design strictly horizon-safe lag features (`lag >= H`) and "
            "causal right-aligned rolling aggregations (`rolling_mean`, `rolling_std`, `rolling_skew`, "
            "`rolling_mean_7 / rolling_mean_28` momentum ratios) grouped by entity."
        ),
        statistical_or_domain_checks=[
            "ACF/PACF significance bounds (`+/- 1.96 / sqrt(T)`) at seasonal harmonics (lags 7, 14, 28, 365 or 24, 168)",
            "Ljung-Box test for residual white-noise adequacy across lags",
            "Strict Horizon Guard check verifying minimum feature lag >= forecast horizon H for direct forecasting",
            "Cross-Correlation Function (CCF) between lagged exogenous covariates `X_{t-k}` and `y_t` for `k >= H`",
        ],
        key_metrics=[
            "significant_pacf_lags",
            "ljung_box_pvalue",
            "min_feature_lag_vs_horizon_gap",
            "peak_ccf_lag",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="TS_05_STRUCTURAL_BREAKS_AND_ANOMALIES",
        title="Structural Breaks, Regime Shifts & Causal Outlier Winsorization",
        business_question=(
            "Has the data-generating process experienced permanent regime shifts, level breaks, or "
            "transient outlier spikes (stockouts, sensor glitches, flash crashes) that distort lag features?"
        ),
        methodology=(
            "Apply CUSUM, Pettitt, or Bai-Perron change-point detection on series levels and STL residuals. "
            "Flag transient point anomalies using causal rolling IQR / Median Absolute Deviation (MAD) and "
            "winsorize or replace corrupted spikes before computing lagged rolling features so a single anomaly "
            "does not echo across future lag windows."
        ),
        statistical_or_domain_checks=[
            "CUSUM / Pettitt change-point test statistic and estimated regime breakpoint timestamps",
            "Causal rolling MAD z-score (`|R_t - median| / (1.4826 * MAD) > 3.5`) outlier rate",
            "ARCH/GARCH conditional volatility clustering check on squared residuals",
        ],
        key_metrics=[
            "detected_changepoint_count",
            "outlier_contamination_rate",
            "pre_vs_post_break_mean_shift",
            "arch_lm_pvalue",
        ],
        priority=2,
    ),
    AnalysisAngle(
        angle_id="TS_06_WALK_FORWARD_CV_AND_SCALE_FREE_METRICS",
        title="Multi-Window Walk-Forward Backtesting & Scale-Free Error Metrics (MASE, RMSSE, WAPE)",
        business_question=(
            "Does the forecasting model beat the seasonal naive benchmark - and the stronger "
            "ETS/ARIMA statistical bar - consistently across multiple temporal cutoff origins "
            "when evaluated with scale-free, zero-safe metrics?"
        ),
        methodology=(
            "Construct a multi-origin Expanding or Sliding Walk-Forward Cross-Validation scheme with at least "
            "3-5 non-overlapping temporal test blocks matching the production forecast horizon H (plus purge/embargo "
            "if targets overlap). Benchmark against Seasonal Naive (`y_{t-s}`) using MASE, RMSSE, and WAPE across "
            "volume tiers and hierarchy levels. Beating seasonal-naive is a LOW bar (M5: only 7.5% of 2,666 teams "
            "beat the best statistical benchmark; ETS/ARIMA is the practical bar), so also report skill scores "
            "with bootstrap CIs over multiple horizons (fev-bench/GIFT-Eval practice)."
        ),
        statistical_or_domain_checks=[
            "Temporal train/val cutoff boundary audit (`max(train_timestamp) + embargo <= min(val_timestamp)`)",
            "Relative skill ratio vs Seasonal Naive benchmark (`MASE < 1.0` and `RMSSE < 1.0` - a LOW bar; also benchmark ETS/ARIMA, the practical bar: only 7.5% of 2,666 M5 teams beat the best statistical benchmark)",
            "Bias / over-forecasting vs under-forecasting ratio (`sum(y_hat) / sum(y)`) across hierarchical levels",
            "Diebold-Mariano test for statistically significant forecast accuracy improvement across horizons `h=1..H`",
            "Zero-scale guard: MASE/RMSSE are undefined when the in-sample naive scale is 0 (constant training window) - flag/skip those series; WAPE is undefined only when every actual is zero",
        ],
        key_metrics=[
            "wape",
            "mase",
            "rmsse",
            "forecast_bias_ratio",
        ],
        priority=1,
    ),
]


QUALITY_GATES_LIBRARY: list[QualityGate] = [
    QualityGate(
        gate_id="TS_GATE_01_TIMESTAMP_INDEX",
        name="Primary Timestamp / Temporal Index Presence Gate",
        severity="blocker",
        check_description=(
            "Verifies that the dataset contains at least one valid temporal/date/timestamp column "
            "to establish causal chronological ordering."
        ),
        validation_logic=(
            "At least one column in DatasetProfile must have dtype == 'datetime', semantic_tag 'temporal', "
            "or match temporal naming patterns (timestamp, datetime, date, ds, time, period)."
        ),
        remediation=(
            "Identify or parse the primary date/timestamp column into ISO-8601 datetime format before "
            "running any time-series decomposition, lag engineering, or forecasting."
        ),
    ),
    QualityGate(
        gate_id="TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES",
        name="Duplicate (Entity, Timestamp) & Monotonic Chronological Ordering Gate",
        severity="blocker",
        check_description=(
            "Checks sample rows for duplicate `(entity_id, timestamp)` records or unsorted/out-of-order "
            "timestamps within an entity series, which silently corrupt `.shift()` and `.rolling()` features."
        ),
        validation_logic=(
            "Group sample rows by detected entity keys (or full sample if univariate), parse timestamps, "
            "and verify zero duplicate timestamps per entity and monotonic non-decreasing timestamp order."
        ),
        remediation=(
            "Deduplicate `(entity_id, timestamp)` keys (via aggregation or latest-record retention) and "
            "sort explicitly by `df.sort_values([entity_id, timestamp])` prior to feature engineering."
        ),
    ),
    QualityGate(
        gate_id="TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD",
        name="Lookahead Leakage & Random K-Fold Prohibition Gate",
        severity="blocker",
        check_description=(
            "Detects future-leaked columns (e.g., `future_*`, `t_plus_*_actual`, `post_*`) or metadata "
            "configuring random K-Fold / shuffled train-test splits on time-series data."
        ),
        validation_logic=(
            "Inspect column names for future-leakage tokens (`future_`, `post_`, `next_day_actual`, `leaked_`) "
            "and inspect `profile.metadata` for `cv_strategy` in `{'random_kfold', 'kfold', 'stratified_kfold', 'random_split'}`."
        ),
        remediation=(
            "Drop all post-cutoff actual features, lag concurrent observed covariates by at least forecast "
            "horizon H, and replace random K-Fold with Expanding/Sliding Walk-Forward Temporal "
            "Cross-Validation. Train-vs-test AUC (adversarial validation) is the standard cheap "
            "shift detector - run it on every split."
        ),
    ),
    QualityGate(
        gate_id="TS_GATE_04_ZERO_INFLATION_MAPE_TRAP",
        name="Zero-Inflation / Intermittent Series MAPE Division-by-Zero Gate",
        severity="warning",
        check_description=(
            "Checks whether the target series contains zero or negative values in sample rows or values, "
            "which causes standard MAPE (`|y - y_hat| / |y|`) to explode to infinity and biases OLS models."
        ),
        validation_logic=(
            "Inspect target column sample values and `sample_rows` for `y <= 0` or `metadata.get('metric') == 'mape'`. "
            "Flag if zeros are present in the target series."
        ),
        remediation=(
            "Do NOT use MAPE on series containing zeros! Switch evaluation metric to WAPE (zero-safe: "
            "sum(|y - y_hat|) / sum(|y|), undefined only when every actual is zero), MASE, or RMSSE "
            "(both undefined when the in-sample naive scale is 0 on a constant training window - "
            "flag and skip those series instead of feeding inf/NaN into aggregates), or MAAPE "
            "(Kim & Kim 2016: mean of arctan(|y - y_hat| / |y|) - bounded in [0, pi/2] and "
            "zero-division-proof), and use Tweedie "
            "(`tweedie_variance_power=1.1..1.5`), Poisson, or Croston/TSB for intermittent demand."
        ),
    ),
    QualityGate(
        gate_id="TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY",
        name="Exogenous Covariate Horizon Availability Audit Gate",
        severity="warning",
        check_description=(
            "Audits concurrent observed exogenous covariates (e.g., weather, foot traffic, market volume, sensor readings) "
            "that are not known in advance over the future forecast horizon `[t+1, t+H]`."
        ),
        validation_logic=(
            "Check if unlagged concurrent historical covariates exist alongside a target series without "
            "explicit `_lag_` shifts or forecast-origin alignment."
        ),
        remediation=(
            "Partition exogenous features into Known-in-Advance (`X_{t+h|t}`: calendar, planned promo) vs "
            "Historical-Only (`X_t`: actual weather, traffic, volume). Shift all Historical-Only covariates "
            "by at least the forecast horizon H (`df.groupby(entity)[col].shift(H)`)."
        ),
    ),
    QualityGate(
        gate_id="TS_GATE_06_TEMPORAL_GRID_COMPLETENESS",
        name="Temporal Grid Regularity & Missing Period Completeness Gate",
        severity="warning",
        check_description=(
            "Verifies that each entity series is sampled on a regular temporal grid: no missing calendar "
            "periods (implicit row omissions), no irregular sampling intervals, and no mixing of frequencies."
        ),
        validation_logic=(
            "Group sample rows by entity key, parse timestamps, compute the empirical median inter-arrival "
            "step `delta_t`, and fail when any observed gap exceeds 1.5x the median step "
            "(i.e., `irregular_gap_intervals >= 1` or `estimated_missing_grid_steps >= 1`). "
            "Wide `d_1..d_k` grids: fail when any (entity, day) cell is missing or an entity's observed "
            "day range is a strict sub-range of the panel's d_1..d_k span."
        ),
        remediation=(
            "Reindex each series onto a complete regular frequency grid (asfreq/'D'/'H'/'15T'), forward-fill or "
            "causally impute the missing periods, and add explicit gap-duration indicator features before "
            "computing `.shift(k)` / `.rolling(w)` lag features. Wide grids: rebuild contiguous d_1..d_k "
            "columns and LOCF-impute missing day cells with an explicit gap flag."
        ),
    ),
    QualityGate(
        gate_id="TS_GATE_07_PROBABILISTIC_EVALUATION",
        name="Probabilistic Forecast Evaluation (Pinball/WIS) Mandate Gate",
        severity="warning",
        check_description=(
            "Detects quantile/interval forecast columns (e.g. M5-Uncertainty `q_0.005..q_0.995`, `p50`, "
            "`lower_95`/`upper_95`) or uncertainty metadata, and mandates quantile-aware scoring "
            "(pinball loss, WIS/Winkler interval score) over point metrics."
        ),
        validation_logic=(
            "Scan column names for quantile level columns (q_0.005..q_0.995 / p50 / pred_q0.5) and interval "
            "bound columns (lower_/upper_bound), and metadata keys (quantile_levels, prediction_intervals, "
            "uncertainty task). Fail when probabilistic outputs exist but the declared metric is not "
            "quantile-aware (pinball/quantile loss, WSPL, WIS, Winkler, CRPS, coverage)."
        ),
        remediation=(
            "Emit the M5-Uncertainty 9-quantile grid (0.005, 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 0.995), "
            "score each level with pinball (quantile) loss, aggregate with WIS / Winkler interval score, verify "
            "empirical coverage against nominal, and benchmark against naive quantiles (quantile score at p=0.5 "
            "equals MAE) - but beating naive quantiles is a LOW bar (M5: only 7.5% of 2,666 teams beat the "
            "best statistical benchmark; ETS/ARIMA quantiles are the practical bar), so report skill scores "
            "with bootstrap CIs over multiple horizons (fev-bench/GIFT-Eval practice). Never judge prediction "
            "intervals with RMSE/MAPE; on zero-inflated series most lower quantiles are structurally 0 - keep "
            "scoring them (WSPL dollar-weighting) instead of dropping them. "
            "Foundation-model caveat (doc-level): zero-shot TSFM 'wins' (Chronos/TimesFM/Moirai-style) need a "
            "pretraining-overlap / temporal-barrier caveat - only 6% of 401 benchmark datasets never appeared "
            "in some TSFM's pretraining (arXiv 2510.13654 family) - and LLM backtests on historical data are "
            "not skill evidence (arXiv 2608.02985)."
        ),
    ),
    QualityGate(
        gate_id="TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE",
        name="Hierarchical Coherence (Total == Sum Children) & Cross-Series Leakage Gate",
        severity="warning",
        check_description=(
            "Verifies hierarchical aggregation coherence per timestamp (a broadcast Total column, parent_id "
            "linked nodes, or a Total-labelled entity row must equal the sum of its children) and flags "
            "cross-series duplication or lead-lag leakage between panel series."
        ),
        validation_logic=(
            "When a Total/aggregate column, parent_id linkage, or total-labelled entity rows exist, group sample "
            "rows by timestamp and compare parent aggregates to child sums within a 0.5% tolerance. Separately "
            "flag feature columns replicating another series' target at the same timestamp on >=90% of evaluated "
            "rows, and target series that are exact lag-k copies of another entity's target series."
        ),
        remediation=(
            "Repair the aggregation ETL so Total == Sum(children) per timestamp before any modeling (an "
            "incoherent hierarchy poisons every rollup), and reconcile forecasts by benchmarking "
            "OLS/WLS/MinT (shrinkage) against bottom-up on a rolling origin (FPP3 examples: MinT best "
            "in one, OLS best in another - do not assume MinT wins; implemented in "
            "studio/reconciliation.py) instead of using provably biased "
            "pure top-down. Drop cross-series duplicated features produced by ungrouped merges/shifts, "
            "and group every lag/shift/merge by the entity key. Correlated series across splits are "
            "temporal-overlap leakage (arXiv 2510.13654): split by time, not by series alone."
        ),
    ),
    QualityGate(
        gate_id="TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF",
        name="LLM / Foundation-Model Forecaster Burden-of-Proof Gate",
        severity="warning",
        check_description=(
            "Detects a declared LLM / foundation-model forecaster (Chronos/TimesFM/Moirai/LLMTime/"
            "TimeGPT/LagLlama/GPT-style name tokens in metadata) and requires declared baseline-skill "
            "evidence before the forecaster is credited."
        ),
        validation_logic=(
            "Scan metadata string values for the known TSFM/LLM forecaster name tokens (chronos, timesfm, "
            "moirai, llmtime, timegpt, lagllama, gpt, ...) with the existing key-type guards. When a token "
            "matches, pass only if metadata declares baseline-skill evidence (e.g. "
            "`baseline_skill = {\"mase_vs_seasonal_naive\": 0.9}`); fail otherwise. Classical forecasters "
            "(LightGBM/ETS/ARIMA) never match the token set and always pass THIS gate - the universal "
            "baseline-skill rule for ANY declared model is TS_GATE_10; the same baseline_skill evidence "
            "satisfies both gates."
        ),
        remediation=(
            "Tan et al. (NeurIPS 2024, 'Are Language Models Actually Useful for Time Series Forecasting?') "
            "removed the LLM component in 26 of 26 evaluated cases and accuracy IMPROVED, with ~12,000x "
            "fewer parameters and ~1,400x faster training. An LLM-architecture forecaster therefore carries "
            "a burden of proof: declare `baseline_skill` metadata (e.g. {\"mase_vs_seasonal_naive\": 0.9}) "
            "measured against seasonal naive on a barrier-respecting walk-forward split (pretraining-overlap "
            "safe) before crediting the zero-shot model. The companion pretraining-overlap caveat still "
            "applies: only 6% of 401 benchmark datasets never appeared in some TSFM's pretraining corpus "
            "(arXiv 2510.13654 family), and LLM backtests on historical data are not skill evidence "
            "(arXiv 2608.02985)."
        ),
    ),
    QualityGate(
        gate_id="TS_GATE_10_SKILL_VS_BASELINE_FAMILY",
        name="Universal Skill-vs-Baseline-Family Evidence Gate (M5 7.5% Rule)",
        severity="warning",
        check_description=(
            "Requires skill-vs-baseline evidence for ANY metadata-declared forecast model "
            "(forecast_model/selected_model) - classical or foundation-model - before the model "
            "is credited."
        ),
        validation_logic=(
            "When a forecast model is declared under the forecast_model/selected_model metadata keys, pass "
            "only if skill evidence exists: declared `baseline_skill` (or `baseline_skill_evidence`) metadata, "
            "OR computed skill rows - a benchmark-family row (seasonal_naive / SES-Holt-Damped / Comb / "
            "DLinear / ES_bu / ETS / ARIMA / Croston-SBA / Theta) in the declared cv_fold_scores report. "
            "Fail otherwise, citing the M5 evidence: only 7.5% of the 5,507 Accuracy teams beat the "
            "bottom-level exponential-smoothing benchmark ES_bu (92.5% did not). No declared model -> pass "
            "(nothing to cross-examine). The required baselines are seasonal_naive plus the ES_bu/Comb "
            "family, shipped as benchmark rows in studio/forecast.py (ses/holt/damped/comb) and "
            "benchmark/kaggle/m5_replay.py (es_bu)."
        ),
        remediation=(
            "M5 Accuracy post-competition analysis: only 7.5% of the 5,507 participating teams beat the "
            "bottom-level exponential-smoothing benchmark ES_bu - 92.5% did not - and many submitted "
            "worse-than-best models because misleading validation setups hid the shortfall. A declared "
            "model with no baseline comparison is presumed below the benchmark family until measured. "
            "Provide `baseline_skill` metadata (e.g. {\"mase_vs_seasonal_naive\": 0.9}) measured on a "
            "barrier-respecting walk-forward split, or run the declared model against the required "
            "baselines (seasonal_naive + ES_bu/Comb) and keep those baseline rows in the cv_fold_scores "
            "report. Complementary to TS_GATE_09 (FM burden of proof): the same baseline_skill key "
            "satisfies both, so an evidenced forecaster is never failed twice."
        ),
    ),
]


COMPETITION_INSIGHTS_LIBRARY: list[CompetitionInsight] = [
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle M5 Forecasting Accuracy (1st-5th Place Winning Solutions)",
        winning_technique=(
            "LightGBM with Tweedie objective (`objective='tweedie'`, `tweedie_variance_power=1.1`), combining "
            "Direct Day-by-Day models (or Recursive models with out-of-fold bias correction), grouped multi-scale "
            "rolling momentum ratios (`rolling_mean_7 / rolling_mean_28`), price relative to item rolling max/mean "
            "to capture discounts, and SNAP/holiday countdown windows."
        ),
        when_to_apply=(
            "Multi-series retail/supply-chain panel forecasting with hierarchical entities (state -> store -> "
            "category -> department -> item) and zero-inflated or intermittent daily count data."
        ),
        anti_pattern_to_avoid=(
            "Training a single MSE/RMSE objective across raw unscaled hierarchical intermittent counts or using "
            "recursive lag-1 predictions over a 28-day horizon without multi-cutoff walk-forward validation, "
            "which causes severe error accumulation and drift."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle Rossmann Store Sales & Store Sales Time-Series Forecasting",
        winning_technique=(
            "Target transformation via `log1p(sales)` (aligning RMSE on log-sales with RMSPE/multiplicative error), "
            "explicit masking/dropping of closed-store zero-sales days during training with hard post-processing "
            "`y_hat = 0` when `Open == 0`, store-level out-of-fold target encoding by day-of-week and promo flag, "
            "and Fourier terms + promo2 duration counters."
        ),
        when_to_apply=(
            "Store/SKU revenue or unit sales forecasting with strong multiplicative seasonality, promotional lift "
            "cycles, and deterministic store-closure schedules."
        ),
        anti_pattern_to_avoid=(
            "Leaving structural closed-store zero days in the training distribution without an `is_open` mask, "
            "which drags down rolling averages and biases predictions on days immediately following a holiday."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle ASHRAE Great Energy Predictor III & IoT Sensor Benchmarks",
        winning_technique=(
            "Rigorous physical-unit & timezone normalization across sites, detection and removal of constant-value "
            "sensor flatline streaks (`std(rolling_24h) == 0`) prior to training, STL residual anomaly scoring, "
            "and causal weather lag/lead smoothing (heating/cooling degree hours and thermal inertia)."
        ),
        when_to_apply=(
            "High-frequency IoT telemetry, smart-meter energy consumption, and industrial sensor anomaly detection "
            "with dirty raw streams and multi-site timezones."
        ),
        anti_pattern_to_avoid=(
            "Treating sensor dropout zeroes or frozen constant telemetries as true physical readings, or applying "
            "non-causal bidirectional spline interpolation across wide sensor dropout gaps."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle G-Research Crypto Forecasting & Optiver Realized Volatility",
        winning_technique=(
            "Transforming non-stationary price levels into volatility-normalized log-returns and cross-sectional "
            "market-neutral residuals (`r_{i,t} - beta_i * r_{mkt,t}`), multi-window realized volatility ratios, "
            "and Purged Group Time-Series Cross-Validation with an embargo gap >= target horizon H."
        ),
        when_to_apply=(
            "Financial market returns, realized volatility, order-book dynamics, and macroeconomic indicator "
            "forecasting with low signal-to-noise ratio and overlapping multi-step return targets."
        ),
        anti_pattern_to_avoid=(
            "Feeding raw non-stationary price levels (`close_price`) into tree or neural models, or evaluating "
            "overlapping multi-horizon return labels without a purge/embargo gap between train and validation windows."
        ),
    ),
]
