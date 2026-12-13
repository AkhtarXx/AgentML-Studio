"""Time-Series & Forecasting Industry Data Analysis Harness implementation."""

from __future__ import annotations

import importlib
import math
import re
import statistics
import time
from datetime import datetime, timedelta
from typing import Any

import libs.harness_core.models as _core_models
from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.models import (
    AnalysisAngle,
    CompetitionInsight,
    CriticalityLevel,
    DatasetProfile,
    FieldGuidance,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from services.timeseries_harness.playbooks import (
    ANALYSIS_ANGLES_LIBRARY,
    COMPETITION_INSIGHTS_LIBRARY,
    FIELD_GUIDANCE_TEMPLATES,
    QUALITY_GATES_LIBRARY,
    SUB_DOMAINS,
)
from services.timeseries_harness.stationarity import (
    StationarityTimeBudgetExceeded,
    adf_test,
    kpss_test,
    stationarity_regime,
)

# --------------------------------------------------------------------------------------
# Round 5 (real-data P1-7): shared canonical tokenizer for source-variant token spellings.
#
# The router tokenizes 'pm2.5' -> 'pm2_5' while the harness regexes historically wanted
# literal 'pm25' — the component that routes a dataset could not be reconciled with the
# component that analyzes it (Beijing PM2.5's target column was never selected and the
# 2,067 real NA gaps went uncaught). core-agent-r5 ships `canonical_token()` in
# libs/harness_core as the shared tokenizer (lowercase, squash dotted/scored numerics
# pm2.5/PM2_5 -> pm25, drop remaining non-alphanumerics); it is consumed here (guarded).
# The local replication below is the fallback for environments where core has not landed.
# --------------------------------------------------------------------------------------

_BOM_PREFIX = "\ufeff"
_DIGIT_SEP_DIGIT_LOCAL_RE = re.compile(r"(?<=[0-9])[._](?=[0-9])")

_CORE_CANONICAL_TOKEN_RESOLVED: list = []  # cached [callable] or [None]


def _core_canonical_token():
    """Resolve the core shared canonical_token() if core-agent has shipped it (guarded)."""
    if _CORE_CANONICAL_TOKEN_RESOLVED:
        return _CORE_CANONICAL_TOKEN_RESOLVED[0]
    fn = None
    for mod_name in (
        "libs.harness_core",
        "libs.harness_core.tokens",
        "libs.harness_core.tokenizer",
        "libs.harness_core.profiler",
        "libs.harness_core.models",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        cand = getattr(mod, "canonical_token", None)
        if callable(cand):
            fn = cand
            break
    _CORE_CANONICAL_TOKEN_RESOLVED.append(fn)
    return fn


def canonical_token(text: str) -> str:
    """Canonicalize a column name to its one shared semantic token (P1-7).

    Delegates to the core shared tokenizer (libs.harness_core.canonical_token) when
    available; otherwise replicates the same rule locally: lowercase, strip BOM and
    outer whitespace, squash digit-separator-digit spellings ('pm2.5'/'PM2_5' ->
    'pm25'), then drop all remaining non-alphanumerics ('Hit target' -> 'hittarget').
    """
    core_fn = _core_canonical_token()
    if core_fn is not None:
        try:
            return str(core_fn(text))
        except Exception:
            pass
    lowered = str(text).replace(_BOM_PREFIX, "").strip().lower()
    squashed = _DIGIT_SEP_DIGIT_LOCAL_RE.sub("", lowered)
    return re.sub(r"[^a-z0-9]+", "", squashed)


def _canon_names(name: str) -> tuple[str, ...]:
    """Original plus canonical spelling(s) of a column name for regex matching."""
    canon = canonical_token(name)
    return (name, canon) if canon != name else (name,)


def _regex_match_any(regex: re.Pattern[str], name: str) -> bool:
    return any(regex.match(v) for v in _canon_names(name))


def _regex_search_any(regex: re.Pattern[str], name: str) -> bool:
    return any(regex.search(v) for v in _canon_names(name))


# Round 5 (real-data P1-5): ADF/KPSS joint-test sample window and wall-clock guard.
# The old hard-coded 40 <= n <= 2000 window skipped the two longest real series in the
# validation suite (sunspots 2,820; AAPL 8,465). The cap is raised to 5,000 with a 5s
# wall-clock budget: on timeout the joint test aborts and the heuristic split-half
# screen is reported instead — honestly noted in the finding.
_TS_ADF_KPSS_MAX_OBS = 5000
_TS_ADF_KPSS_TIME_BUDGET_S = 5.0

# Round 5 (real-data P1-6): affinity floor for the minimal canonical univariate
# schema (one temporal column + one numeric measure column). Keyword scoring alone
# leaves e.g. Box-Jenkins airline (Month, Passengers) at 0.1846, below the router's
# 0.20 confidence floor. 1.95 / 6.5 = 0.30 affinity.
_MINIMAL_CANONICAL_SERIES_SCORE = 1.95

# Round 5 (real-data P1-8/P1-9): composite date-part timestamp axis.
_COMPOSED_TS_COL = "__composed_timestamp__"
_DATE_PART_RANGES: dict[str, tuple[int, int]] = {
    "year": (1000, 3000),
    "month": (1, 12),
    "day": (1, 31),
    "hour": (0, 23),
    "minute": (0, 59),
}
_DATE_PART_ORDER = ("year", "month", "day", "hour", "minute")


_CORE_TS_KEYWORDS: dict[str, float] = {
    "timestamp": 0.9,
    "datetime": 0.9,
    "date": 0.5,
    "ds": 1.4,
    "y": 1.2,
    "lag": 1.4,
    "rolling": 1.4,
    "forecast": 1.5,
    "horizon": 1.4,
    "seasonality": 1.4,
    "seasonal_index": 1.5,
    "trend": 1.2,
    "sensor": 1.3,
    "sensor_id": 1.5,
    "host_sensor_id": 1.6,
    "inverter_sensor_id": 1.6,
    "frequency": 1.0,
    "series_id": 1.6,
    "route_series_id": 1.6,
    "queue_series_id": 1.6,
    "contract_series_id": 1.6,
    "store_id": 1.2,
    "store_nbr": 1.4,
    "store": 1.0,
    "item_id": 1.2,
    "item_nbr": 1.4,
    "sku_id": 1.0,
    "open_price": 1.4,
    "high_price": 1.3,
    "low_price": 1.3,
    "close_price": 1.4,
    "adj_close": 1.4,
    "vwap": 1.4,
    "volume": 0.9,
    "demand": 1.2,
    "sales": 0.9,
    "unit_sales": 1.5,
    "views": 1.2,
    "pax_volume": 1.4,
    "calls_offered": 1.5,
    "meter_reading": 1.5,
    "meter_id": 1.4,
    "building_id": 1.2,
    "load_mw": 1.5,
    "day_ahead_lmp": 1.5,
    "real_time_lmp": 1.5,
    "wind_gen_mw": 1.4,
    "ac_power_kw": 1.5,
    "ghi_irradiance": 1.5,
    "vibration_rms": 1.5,
    "rolling_zscore": 1.6,
    "cpu_usage_pct": 1.4,
    "mem_usage_pct": 1.4,
    "ust_10y_yield": 1.5,
    "ust_2y_yield": 1.5,
    "term_spread": 1.4,
    "cpi_yoy": 1.5,
    "fed_funds_rate": 1.5,
    "dcoilwtico": 1.5,
    "telemetry": 1.4,
    "onpromotion": 1.4,
    "promo": 1.1,
    "stateholiday": 1.3,
    "schoolholiday": 1.3,
    "dayofweek": 1.0,
    "sell_price": 1.3,
    "wm_yr_wk": 1.5,
    "snap": 1.2,
    "snap_ca": 1.4,
    "snap_tx": 1.4,
    "snap_wi": 1.4,
    "holiday": 0.9,
    "is_holiday": 1.2,
    "volatility": 1.3,
    "log_return": 1.4,
    "target_return": 1.4,
    # Famous time-series benchmark dataset tokens (M4, Box-Jenkins, SILSO sunspots,
    # Beijing PM2.5, UCI household power, PJM, FX daily bars, retail traffic panels)
    "m4": 1.0,
    "seasonal_period": 1.3,
    "passengers": 1.2,
    "visits": 1.2,
    "transactions": 1.2,
    "device_id": 1.3,
    "sunspots": 1.2,
    "sunspot_count": 1.4,
    "pm25": 1.5,
    "pm10": 1.4,
    "dew_point": 1.2,
    "global_active_power": 1.5,
    "global_reactive_power": 1.3,
    "global_intensity": 1.2,
    "sub_metering": 1.3,
    "exchange_rate": 1.5,
    "currency_pair": 1.2,
}

_NON_TS_DOMAIN_EXCLUSION_TOKENS: set[str] = {
    # Banking specific
    "fico",
    "dpd",
    "days_past_due",
    "lgd",
    "ead",
    "loan_id",
    "bureau",
    "chargeback",
    "aml",
    "kyc",
    "collateral",
    "default_flag",
    "is_default",
    "sk_id_curr",
    "amt_credit",
    "amt_annuity",
    "amt_income_total",
    "ext_source_1",
    "transactiondt",
    "transactionamt",
    "isfraud",
    "card1",
    "productcd",
    # Accounting specific
    "debit",
    "credit",
    "gl_account",
    "journal_id",
    "je_id",
    "trial_balance",
    "voucher",
    "coa",
    "accounts_payable",
    "accounts_receivable",
    "invoice_id",
    "vendor_id",
    "belnr",
    "hkont",
    "dmbtr",
    "shkzg",
    "bukrs",
    "budat",
    "bldat",
    # E-Commerce specific
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "review_score",
    "payment_value",
    "reordered",
    "add_to_cart_order",
    "days_since_prior_order",
    "cart_id",
    "checkout",
    "ab_variant",
    "experiment_group",
    # Healthcare specific
    "charttime",
    "subject_id",
    "hadm_id",
    "icustay_id",
    "sepsislabel",
    "hospital_expire_flag",
    "sbp",
    "dbp",
    "o2sat",
    "spo2",
    "lactate",
    "creatinine",
    "drg_code",
    "npi",
    "hcpcs_code",
    "icd10",
    "mrn",
    "patient_id",
    # Supply Chain specific
    "po_date",
    "grn_date",
    "soh",
    "moq",
    "rop",
    "safety_stock",
    "reorder_point",
    "on_hand_inventory",
    "otif",
    "otif_flag",
    "rul",
    "remaining_useful_life",
    "time_in_cycles",
    "unit_number",
    "scrap_qty",
    "good_qty",
    "oee",
    "oee_pct",
    "shipment_id",
    "carrier_id",
    "carrier_scac",
    "warehouse_id",
    # HR specific
    "hire_date",
    "employeenumber",
    "employee_id",
    "attrition",
    "monthlyincome",
    "overtime",
    "yearsatcompany",
    "yearsincurrentrole",
    "compa_ratio",
    "bradford_factor",
    "absence_spells",
    "exit_interview",
    "termination_date",
}

_M5_DAY_COL_REGEX = re.compile(r"^d_\d+$", re.IGNORECASE)
_LAG_OR_ROLLING_COL_REGEX = re.compile(r"(^|_)(lag|rolling|ema|ewm)(_|\d|$)", re.IGNORECASE)

# Round 5 (P1-2): tz-naive UTC epoch helpers. `datetime.timestamp()`/`fromtimestamp`
# go through OS mktime, which raises OSError on Windows for pre-1970 instants — the
# 1749-1983 sunspot and 1949-1960 airline histories predate the Unix epoch, and the
# grid audits must be able to order and weekday-check them.
_EPOCH_ANCHOR = datetime(1970, 1, 1)


def _dt_to_epoch(dt: datetime) -> float:
    """Tz-naive UTC seconds since 1970-01-01 (pure arithmetic; Windows pre-1970 safe)."""
    return (dt - _EPOCH_ANCHOR).total_seconds()


def _epoch_to_datetime(epoch: float) -> datetime:
    """Inverse of _dt_to_epoch: UTC-naive datetime from epoch seconds."""
    return _EPOCH_ANCHOR + timedelta(seconds=epoch)

_TEMPORAL_COL_REGEX = re.compile(
    r"(^|_)(timestamp|datetime|date|ds|time|period|dt|recorded_at|observed_at|wm_yr_wk)($|_)",
    re.IGNORECASE,
)

_ENTITY_COL_REGEX = re.compile(
    r"(^|_)(series_id|route_series_id|queue_series_id|contract_series_id|entity_id|store_id|store_nbr|store|item_id|item_nbr|sku_id|product_id|sensor_id|host_sensor_id|inverter_sensor_id|device_id|building_id|zone_id|site_id|asset_id|ticker|symbol|dept_id|cat_id|state_id|meter_id|currency_pair|station)($|_)",
    re.IGNORECASE,
)

_TARGET_COL_REGEX = re.compile(
    r"^(y|target|target_return|sales|unit_sales|demand|demand_qty|quantity|units|value|meter_reading|load_mw|real_time_lmp|ac_power_kw|views|pax_volume|calls_offered|cpu_usage_pct|vibration_rms|ust_10y_yield|cpi_yoy|close|close_price|adj_close|return|log_return|load|consumption|revenue|passengers|visits|exchange_rate|pm25|pm10|sunspots|sunspot_count|global_active_power)$",
    re.IGNORECASE,
)

_LAGGED_NAME_REGEX = re.compile(r"(lag|rolling|shift|prev|hist|ema|ewm)", re.IGNORECASE)

_LEAKAGE_COL_REGEX = re.compile(
    r"(^|_)(future_|post_|actual_after_|next_day_actual|realized_future|t_plus_\d+|leaked_|target_next_|after_horizon)",
    re.IGNORECASE,
)

_HISTORICAL_COVARIATE_REGEX = re.compile(
    r"(^|_)(temperature|air_temperature|dew_temperature|dew_point|temp_c|temp_f|module_temp_c|humidity|weather|rainfall_mm|rain_hours|ghi_irradiance|wind_speed|wind_gen_mw|dcoilwtico|jet_fuel_price|aht_sec|spindle_rpm|kurtosis_val|mem_usage_pct|disk_iops|volume|vwap|open_price|high_price|low_price|open|high|low|pressure|vibration|voltage|current|foot_traffic|customers|transactions|pm25|pm10|cloud_coverage)($|_)",
    re.IGNORECASE,
)

_KNOWN_FUTURE_COVARIATE_REGEX = re.compile(
    r"(^|_)(promo|promo2|promotion|onpromotion|holiday|is_holiday|stateholiday|schoolholiday|event|event_name_1|event_type_1|snap|snap_ca|snap_tx|snap_wi|is_weekend|day_of_week|dayofweek|planned_price|sell_price|day_ahead_lmp|seasonal_index|scheduled|calendar|discount_plan|is_open)($|_)",
    re.IGNORECASE,
)

# --- Round 3 (T1-T4) additions: wide day-grid, hierarchy, quantile, horizon detection ---

# Minimum consecutive leading zero day cells before a wide-grid entity is treated as pre-launch.
_M5_WIDE_GRID_PRELAUNCH_MIN_STREAK = 3

# T2: hierarchical aggregate columns (broadcast totals like M5's 12 aggregation levels).
_HIERARCHY_TOTAL_COL_REGEX = re.compile(
    r"^(grand_total|total|agg_total|total_sales|total_demand|total_units|total_qty|total_revenue|total_value|total_demand_qty)$",
    re.IGNORECASE,
)
_HIERARCHY_PARENT_COL_REGEX = re.compile(r"(^|_)(parent_id|parent_node|parent_name|parent)$", re.IGNORECASE)
_HIERARCHY_LEVEL_COL_REGEX = re.compile(
    r"^(state_id|store_id|store_nbr|dept_id|department_id|cat_id|category_id|item_id|item_nbr|region_id|zone_id|site_id|node_id|level)$",
    re.IGNORECASE,
)
# FPP3-style panels often ship the top-level aggregate as its own series labelled "Total"/"All".
_TOTAL_LIKE_ENTITY_VALUES = {"total", "grand total", "grand_total", "all", "aggregate", "sum", "overall"}

# T3: quantile forecast columns (M5 Uncertainty style q_0.005..q_0.995, p50, pred_q0.5)
# and prediction-interval bound columns (lower_95, upper_bound, pi_lower_99). Deliberately
# does NOT match bare OHLC "low"/"high"/"low_price" tokens.
_QUANTILE_LEVEL_COL_REGEX = re.compile(r"^(pred_q|quantile|q|p)[_]?(\d*\.?\d+)$", re.IGNORECASE)
_QUANTILE_INTERVAL_COL_REGEX = re.compile(
    r"^(?:[a-z0-9]+_)*(?:lower|upper)(?:_bound)?(?:_\d+)?$", re.IGNORECASE
)
_PROBABILISTIC_METRIC_TOKENS = {
    "pinball",
    "quantile",
    "quantile_loss",
    "quantile_score",
    "wspl",
    "spl",
    "weighted_scaled_pinball_loss",
    "wis",
    "weighted_interval_score",
    "interval_score",
    "winkler",
    "winkler_score",
    "crps",
    "coverage",
    "empirical_coverage",
}

# T4: metadata keys and column names that declare the forecast horizon H.
_HORIZON_META_KEYS = ("forecast_horizon", "horizon", "target_horizon", "forecast_steps", "n_forecast_steps")

# Round 7 (P1.6 ts / L15 takeaway 8): agent-report / CV-plan metadata keys whose free
# text may describe the planned validation, and the phrases in them that imply a RANDOM
# (non-temporal) split when a timestamp column exists. Bare "random" is deliberately
# NOT a token ("random forest" must never trip the guard); temporal-affirming plans are
# exempted so "we replaced k-fold with walk-forward" does not veto itself.
_REPORT_LIKE_META_KEYS: tuple[str, ...] = (
    "report",
    "agent_report",
    "analysis_plan",
    "cv_plan",
    "plan",
    "validation_plan",
    "split_plan",
    "split_strategy",
    "notes",
    "description",
)
_RANDOM_SPLIT_TEXT_TOKENS: tuple[str, ...] = (
    "random split",
    "randomly split",
    "random k-fold",
    "kfold",
    "k-fold",
    "stratified",
    "train_test_split",
    "shuffle",
)
_TEMPORAL_PLAN_TEXT_TOKENS: tuple[str, ...] = (
    "walk-forward",
    "walk_forward",
    "rolling origin",
    "rolling-origin",
    "purged",
    "expanding window",
    "sliding window",
    "time series split",
    "time-series split",
    "timeseries split",
    "temporal split",
    "chronological split",
)

# Round 7 (P3, L10 F24 + L04 F13): foundation-model / LLM forecaster tokens (canonical
# punctuation-stripped lower-case forms). A hit in any metadata string value marks an
# FM/LLM-forecast context and emits ts_finding_fm_pretraining_overlap.
_FM_FORECAST_NAME_TOKENS: tuple[str, ...] = (
    "chronos",
    "timesfm",
    "moirai",
    "llmtime",
    "timegpt",
    "lagllama",
    "tinytimemixer",
    "tirerx",
    "kairos",
    "gpt",
)

# Cross-series split guidance (L04 F12): correlated series sharing dates across splits
# are temporal-overlap leakage; the note is appended to TS_GATE_08 details when the
# coherence-gate context is a multi-series panel.
_CROSS_SERIES_SPLIT_NOTE = (
    "correlated series across splits = temporal overlap leakage (arXiv 2510.13654); "
    "split by time, not by series alone"
)

# M5 Uncertainty track quantile grid (Makridakis et al., M5 background/organization paper).
_M5_QUANTILE_GRID_TEXT = "0.005/0.025/0.1/0.25/0.5/0.75/0.9/0.975/0.995"

# Wave 0 (TS batch) Item 1: declared CV fold-score audit. `cv_fold_scores` is optional
# self-reported metadata (model -> list of per-fold CV scores, lower = better); the
# chosen model is read from `selected_model` (falling back to `forecast_model` when it
# names a scored model). Fold scores are DECLARED metadata — the harness never
# recomputes them, and every finding built on them must say "declared fold scores".
_CV_FOLD_SCORES_META_KEY = "cv_fold_scores"
_SELECTED_MODEL_META_KEYS = ("selected_model", "forecast_model")
# Conservative selection-stability threshold: the chosen model's fold-score relative
# standard deviation (std / mean) beyond which selection stability is questioned.
# Warn, never block; with fewer than 5 folds the finding is framed as a
# "selection stability" concern.
_CV_FOLD_STABILITY_REL_STD_THRESHOLD = 0.10
_MIN_STABLE_FOLD_COUNT = 5

# Wave 0 Item 3: declared baseline-skill evidence keys for LLM/FM forecasters.
_BASELINE_SKILL_META_KEYS = ("baseline_skill", "baseline_skill_evidence")

# Wave 1 (Item 2): the universal skill-vs-baseline-family gate (TS_GATE_10). The
# M5 Accuracy post-competition analysis found that only 7.5% of the 5,507
# participating teams beat the bottom-level exponential-smoothing benchmark ES_bu
# (92.5% did not), many of them undone by misleading validation setups - so ANY
# declared forecast model (classical or foundation-model) carries a burden of
# evidence, not just the FM family of gate 09. The same `baseline_skill` metadata
# key satisfies BOTH gates, so an evidenced model is never failed twice through
# divergent evidence requirements.
_DECLARED_FORECAST_MODEL_META_KEYS = ("forecast_model", "selected_model")
# Benchmark-family model tokens (canonical punctuation-stripped lowercase; exact
# match only, so 'naive_bayes' can never pose as a baseline row). A row under one
# of these names among declared `cv_fold_scores` counts as a computed skill row -
# the benchmark rows the studio forecast module now ships (last_value /
# seasonal_naive / ses / holt / damped / comb / dlinear, and m5_replay's ES_bu)
# plus the classical statistical bar (ETS/ARIMA/Croston/SBA/Theta).
_BASELINE_FAMILY_MODEL_TOKENS = frozenset({
    "naive", "naive2", "lastvalue", "seasonalnaive", "snaive", "seasonalmean",
    "ses", "holt", "damped", "dampedtrend", "holtdamped", "comb", "dlinear", "esbu",
    "ets", "arima", "sarima", "croston", "sba", "theta",
})

# Wave 1 (Item 3): per-quantile empirical-vs-nominal coverage. Weights are the
# absolute actuals (the WSPL dollar-volume analog: the M5-U WSPL weights score by
# price x volume; a generic profile has no price column, so unit volume is the
# honest proxy) - structural-zero rows carry zero weight, so a zero actual never
# inflates coverage of the structurally-zero low quantiles. The M5-Uncertainty
# post-competition analysis documented systematic overconfidence: grand
# miscalibration ~ -4.6% with the worst series at -15%; a quantile is flagged
# overconfident when its dollar-weighted empirical coverage sits more than 2
# percentage points below nominal, and the warning is suppressed below 5
# effective (nonzero-volume) observations - coverage of a handful of rows is
# noise, not evidence.
_COVERAGE_OVERCONFIDENCE_GAP_PP = 2.0
_COVERAGE_MIN_EFFECTIVE_OBS = 5
_COVERAGE_LEVEL_META_KEYS = ("level_column", "level_columns")
_COVERAGE_M5U_GRAND_MISCALIBRATION_PCT = -4.6
_COVERAGE_M5U_WORST_MISCALIBRATION_PCT = -15.0

# Wave 2 (Item 2): the FPP3 ch. 11 reconciliation reference (Wickramasuriya,
# Athanasopoulos & Hyndman 2019, JASA; Australian-tourism test set, all-series
# MASE): MinT-shrink 0.98 < OLS 1.03 < base 1.04 < bottom-up 1.08, and ALL
# pure top-down methods are biased. The DOCUMENTED ordering the reconciliation
# advisory cites next to "do not assume MinT wins" (FPP3's own examples split:
# MinT best in one, OLS best in another) - the advisory never mandates a winner.
_FPP3_RECONCILIATION_MASE = {"base": 1.04, "ols": 1.03, "bottom_up": 1.08, "mint_shrink": 0.98}

# Wave 0 Item 4: Kostencko & Hyndman (2006, "A note on the categorization of demand
# patterns") refinement of the Syntetos-Boylan cutoffs — "use SBA whenever
# v > 2 − (3/2)p" — a diagonal rule whose intersection with the ADI axis is the 4/3
# limit (not SBC's 1.32). Reported ALONGSIDE the primary SBC classification; the SBC
# label is never silently reclassified.
_KH_ADI_LIMIT = 4.0 / 3.0
_KH_SBA_RULE_TEXT = "use SBA whenever CV^2 > 2 - (3/2) x ADI (Kostencko & Hyndman 2006)"

# Wave 0 Item 5: training-objective vs evaluation-metric compatibility (Gneiting
# 2011, JASA: the scoring function must match the forecasting task, otherwise
# "grossly misguided inferences" follow). Only the clear incompatibility is flagged:
# point-regression objectives evaluated with quantile-aware metrics. Tweedie-trained +
# RMSSE/MASE/WSPL-evaluated is standard M5-winner practice and is never flagged.
_OBJECTIVE_META_KEYS = ("objective", "train_loss", "training_objective", "loss")
_POINT_OBJECTIVE_TOKENS = frozenset({
    "mse", "rmse", "mae", "l1", "l2", "squared_error", "absolute_error", "huber", "smooth_l1", "smoothl1",
})
_QUANTILE_OBJECTIVE_TOKENS = frozenset({
    "quantile", "pinball", "quantile_loss", "pinball_loss", "quantile_score",
})
_QUANTILE_EVAL_TOKENS = frozenset({
    "pinball", "quantile", "quantile_loss", "quantile_score", "wis", "winkler",
    "winkler_score", "interval_score",
})


def _parse_quantile_level(suffix: str) -> float | None:
    """Parse a quantile level from a column-name suffix ("0.005", "50", "995")."""
    s = suffix.strip()
    if not s:
        return None
    try:
        if "." in s:
            level = float(s)
        else:
            as_int = int(s)
            # M5 style "q005"/"q995" encodes thousandths; "p50"/"p95" encodes percent.
            level = as_int / 1000.0 if len(s) >= 3 else as_int / 100.0
    except ValueError:
        return None
    return level if 0.0 < level < 1.0 else None


def _tokenize(text: str) -> set[str]:
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text).lower()
    parts = [p for p in re.split(r"[^a-z0-9]+", normalized) if p]
    tokens = set(parts)
    tokens.add(normalized.strip("_"))
    for i in range(len(parts) - 1):
        tokens.add(f"{parts[i]}_{parts[i + 1]}")
    return tokens


def _clean_number(val: Any) -> float | None:
    """Parse numeric values including dirty currency, parenthesized negatives, percentages, and NaNs."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"n/a", "na", "null", "none", "nan", "inf", "-inf", "-", "--", "."}:
            return None
        is_neg_paren = s.startswith("(") and s.endswith(")")
        if is_neg_paren:
            s = s[1:-1].strip()
        s = s.replace("$", "").replace(",", "").replace("€", "").replace("£", "").strip()
        if s.endswith("%"):
            s = s[:-1].strip()
        try:
            f = float(s)
            if math.isnan(f) or math.isinf(f):
                return None
            return -f if is_neg_paren else f
        except ValueError:
            return None
    return None


def _parse_sortable_timestamp(val: Any) -> tuple[int, Any]:
    """Convert a timestamp value into a comparable tuple for ordering and delta-t checks.

    Round 5 (real-data P1-2): epochs are computed as tz-naive UTC seconds since
    1970-01-01 via pure datetime arithmetic. `datetime.timestamp()` (local-time
    mktime) raises OSError on Windows for pre-1970 dates — which the 1749-1983
    sunspot history and the 1949-1960 airline series genuinely contain — so OS
    time functions are never used here. All consumers use these values only for
    ordering, deltas, and weekday round-trips through `_epoch_to_datetime`, which
    share the same convention.
    """
    if val is None:
        return (0, "")
    if isinstance(val, datetime):
        return (1, _dt_to_epoch(val))
    if isinstance(val, (int, float)):
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return (0, "")
        return (1, f)
    s = str(val).strip()
    if not s or s.lower() in {"n/a", "na", "null", "none", "nan"}:
        return (0, "")
    if _M5_DAY_COL_REGEX.match(s):
        return (1, float(int(s[2:])) * 86400.0)
    # Round 5 (real-data P1-2): ISO 8601 reduced-precision dates. Python 3.11
    # `datetime.fromisoformat` rejects 'YYYY-MM' monthly stamps, which silently
    # degraded BOTH monthly datasets' grid audits to median_step_seconds=0.0 with a
    # confident "complete grid" claim (zero deltas were computable). Explicit
    # reduced-precision formats come before the fromisoformat fallback.
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%Y-%m",
        "%Y/%m",
    ):
        try:
            return (1, _dt_to_epoch(datetime.strptime(s, fmt)))
        except ValueError:
            continue
    try:
        parsed_iso = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return (1, _dt_to_epoch(parsed_iso))
    except ValueError:
        return (2, s)


def _is_structural_non_trading_gap(median_dt: float, gap_start_epoch: float, dt: float) -> bool:
    """Classify weekend / non-trading-day skips on daily grids as structural, not missing.

    Business-day series (equities, FX, energy DA markets) legitimately skip Sat/Sun;
    treating those as missing periods would corrupt reindexing with fake zero/NaN
    weekends. Round 5 (real-data P1-4): this classifier used to live only inside the
    gate-06 audit path, so TS_FINDING_02 in the same payload contradicted the gate
    (1,830 flagged gaps vs 288 after exemption on AAPL). It is now module-level and
    shared by BOTH the gate audit and the finding audit, so one payload can never
    contain two different grid answers again.
    """
    if not (0.9 * 86400.0 <= median_dt <= 1.1 * 86400.0):
        return False
    n_days = int(round(dt / median_dt))
    if n_days < 2 or abs(n_days * median_dt - dt) > 0.25 * median_dt:
        return False
    for k in range(1, n_days):
        skip_day = _epoch_to_datetime(gap_start_epoch + k * median_dt)
        if skip_day.weekday() < 5:  # a skipped weekday => genuine missing period
            return False
    return True


_FREQUENCY_BANDS: tuple[tuple[float, float, str], ...] = (
    (0.9 * 60.0, 1.1 * 60.0, "per-minute"),
    (0.9 * 900.0, 1.1 * 900.0, "15-minute"),
    (0.9 * 3600.0, 1.1 * 3600.0, "hourly"),
    (0.9 * 14400.0, 1.1 * 14400.0, "4-hourly"),
    (0.9 * 86400.0, 1.1 * 86400.0, "daily"),
    (0.9 * 604800.0, 1.1 * 604800.0, "weekly"),
    (27.5 * 86400.0, 32.5 * 86400.0, "monthly"),
    (85.0 * 86400.0, 97.0 * 86400.0, "quarterly"),
    (350.0 * 86400.0, 381.0 * 86400.0, "yearly"),
)


def _infer_frequency_label(median_dt: float) -> str | None:
    """Map a median sampling step (seconds) to a human frequency label (Round 5, P1-2)."""
    if median_dt <= 0:
        return None
    for lo, hi, label in _FREQUENCY_BANDS:
        if lo <= median_dt <= hi:
            return label
    return "irregular"


def _make_finding(
    finding_id: str,
    title: str,
    severity: str,
    metric_name: str,
    metric_value: Any,
    interpretation: str,
    recommended_action: str,
    affected_columns: list[str] | None = None,
) -> Any:
    finding_cls = getattr(_core_models, "DomainFinding", None)
    payload = {
        "finding_id": finding_id,
        "title": title,
        "severity": severity,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "interpretation": interpretation,
        "recommended_action": recommended_action,
        "affected_columns": affected_columns or [],
    }
    if finding_cls is not None:
        return finding_cls(**payload)
    return payload


class TimeSeriesHarness(BaseIndustryHarness):
    """Time-Series & Forecasting Industry Data Analysis Harness."""

    industry: IndustryType = IndustryType.TIMESERIES

    def detect_affinity(self, profile: DatasetProfile) -> float:
        """Score dataset affinity for Time-Series & Forecasting in [0.0, 1.0]."""
        if not profile.columns and not profile.dataset_name:
            return 0.0

        all_tokens: set[str] = set()
        col_lowers: list[str] = []
        temporal_col_count = 0
        m5_day_cols = 0
        lag_or_rolling_cols = 0

        for col in profile.columns:
            c_lower = col.name.lower()
            col_lowers.append(c_lower)
            all_tokens |= _tokenize(col.name)
            canon = canonical_token(col.name)
            if canon != col.name:
                # Round 5 (P1-7): fold canonical spellings (pm2.5 -> pm25) into the
                # matching vocabulary so column-derived keywords route like the router.
                canon_lower = canon.lower()
                col_lowers.append(canon_lower)
                all_tokens |= _tokenize(canon)
            if _M5_DAY_COL_REGEX.match(c_lower):
                m5_day_cols += 1
            if _LAG_OR_ROLLING_COL_REGEX.search(c_lower):
                lag_or_rolling_cols += 1
            if (
                col.dtype == "datetime"
                or "temporal" in col.semantic_tags
                or _TEMPORAL_COL_REGEX.search(c_lower)
                or _M5_DAY_COL_REGEX.match(c_lower)
            ):
                temporal_col_count += 1

        dataset_tokens = _tokenize(profile.dataset_name)
        meta_text = " ".join(
            f"{k} {v}" for k, v in profile.metadata.items() if isinstance(v, (str, int, float))
        )
        meta_tokens = _tokenize(meta_text)

        matched_score = 0.0
        matched_keywords = 0
        for kw, weight in _CORE_TS_KEYWORDS.items():
            if kw in all_tokens or kw in col_lowers:
                matched_score += weight
                matched_keywords += 1
            elif any(
                c.startswith(f"{kw}_") or c.endswith(f"_{kw}")
                for c in col_lowers
                if len(kw) >= 3
            ):
                matched_score += weight * 0.85
                matched_keywords += 1

        if m5_day_cols >= 2:
            matched_score += 3.5
            matched_keywords += 2
        if lag_or_rolling_cols >= 1:
            matched_score += 2.0 + min(2.0, lag_or_rolling_cols * 0.7)
            matched_keywords += lag_or_rolling_cols
        if "ds" in col_lowers and "y" in col_lowers:
            matched_score += 3.5
            matched_keywords += 2
        if {"open", "high", "low", "close"} <= set(col_lowers) or {"open_price", "close_price"} <= set(col_lowers):
            matched_score += 3.5
            matched_keywords += 2
        if {"store", "sales", "promo"} <= set(col_lowers) or {"stateholiday", "schoolholiday"} & set(col_lowers):
            matched_score += 3.0
            matched_keywords += 2

        ts_dataset_hints = {
            "timeseries",
            "time_series",
            "forecast",
            "forecasting",
            "m4",
            "m5",
            "rossmann",
            "favorita",
            "prophet",
            "telemetry",
            "sensor",
            "iot",
            "ohlcv",
            "volatility",
            "ashrae",
            "ercot",
            "fred",
            "box_jenkins",
            "sunspots",
            "beijing",
            "pjm",
            "wikipedia",
            "bitcoin",
        }
        if (dataset_tokens | meta_tokens) & ts_dataset_hints:
            matched_score += 2.0

        if temporal_col_count >= 1 and matched_keywords >= 2:
            matched_score += 1.5
        elif temporal_col_count == 0:
            matched_score *= 0.30

        # Round 5 (real-data P1-6): the minimal canonical univariate schema — exactly
        # one temporal column plus one numeric measure column (Box-Jenkins airline
        # `Month,Passengers`; SILSO `Month,Sunspots`) — is the archetype of univariate
        # forecasting, but carries no structural TS markers, so keyword scoring alone
        # left airline at 0.1846, below the router's 0.20 confidence floor, and the
        # most famous monthly series in statistics received generic EDA. Floor the
        # matched score so the schema alone carries timeseries affinity >= 0.30.
        if self._is_minimal_canonical_series(profile, temporal_col_count):
            matched_score = max(matched_score, _MINIMAL_CANONICAL_SERIES_SCORE)

        # Cross-industry timestamp disambiguation: dampen score when other industry domain tokens dominate
        non_ts_hits = len((all_tokens | set(col_lowers)) & _NON_TS_DOMAIN_EXCLUSION_TOKENS)
        strong_ts_tokens = {
            "ds",
            "lag",
            "rolling",
            "rolling_zscore",
            "forecast",
            "horizon",
            "seasonality",
            "seasonal_index",
            "sensor",
            "sensor_id",
            "host_sensor_id",
            "inverter_sensor_id",
            "series_id",
            "route_series_id",
            "queue_series_id",
            "contract_series_id",
            "open_price",
            "close_price",
            "adj_close",
            "meter_reading",
            "load_mw",
            "day_ahead_lmp",
            "ac_power_kw",
            "ghi_irradiance",
            "vibration_rms",
            "ust_10y_yield",
            "cpi_yoy",
            "telemetry",
            "onpromotion",
            "unit_sales",
            "sell_price",
            "wm_yr_wk",
            "snap_ca",
            "stateholiday",
            "schoolholiday",
            "vwap",
            "log_return",
            "target_return",
        }
        strong_ts_hits = (
            len((all_tokens | set(col_lowers)) & strong_ts_tokens)
            + lag_or_rolling_cols
            + m5_day_cols
        )

        if non_ts_hits >= 2 and strong_ts_hits == 0:
            matched_score *= 0.12
        elif non_ts_hits >= 3 and strong_ts_hits <= 1:
            matched_score *= 0.20

        raw_affinity = min(1.0, matched_score / 6.5)
        return round(max(0.0, raw_affinity), 4)

    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        """Classify the dataset into one of the 3 specialized time-series sub-domains."""
        hint = str(profile.metadata.get("sub_domain", "")).strip().lower()
        if hint in SUB_DOMAINS:
            return hint

        tokens: set[str] = _tokenize(profile.dataset_name)
        col_lowers = {col.name.lower() for col in profile.columns}
        for col in profile.columns:
            tokens |= _tokenize(col.name)
            tokens |= _tokenize(canonical_token(col.name))
        for k, v in profile.metadata.items():
            if isinstance(v, str):
                tokens |= _tokenize(f"{k}_{v}")

        # Quick structural overrides for Financial/Macro vs Telemetry/IoT vs Demand Forecasting
        if (
            {"open", "high", "low", "close"} <= col_lowers
            or {"open_price", "close_price"} <= col_lowers
            or "adj_close" in col_lowers
            or {"ust_10y_yield", "ust_2y_yield"} <= col_lowers
            or "fed_funds_rate" in col_lowers
            or "target_return" in col_lowers
        ):
            return "macro_and_financial_timeseries"

        if (
            {"meter_reading", "load_mw", "vibration_rms", "cpu_usage_pct", "ac_power_kw", "ghi_irradiance"}
            & col_lowers
            or {"sensor_id", "host_sensor_id", "inverter_sensor_id"} & col_lowers
        ):
            return "telemetry_iot_and_anomaly_detection"

        if (
            any(_M5_DAY_COL_REGEX.match(c) for c in col_lowers)
            or {"stateholiday", "schoolholiday", "wm_yr_wk", "snap_ca", "unit_sales", "onpromotion", "pax_volume", "calls_offered", "views"}
            & col_lowers
        ):
            return "demand_and_hierarchical_forecasting"

        scores: dict[str, int] = {sub: 0 for sub in SUB_DOMAINS}
        for sub_key, sub_cfg in SUB_DOMAINS.items():
            keywords: set[str] = sub_cfg["keywords"]
            for t in tokens:
                if t in keywords:
                    scores[sub_key] += 2
                elif any(
                    len(kw) >= 4 and (t.startswith(kw) or t.endswith(kw))
                    for kw in keywords
                ):
                    scores[sub_key] += 1

        best_sub = max(scores, key=lambda k: scores[k])
        if scores[best_sub] == 0:
            return "demand_and_hierarchical_forecasting"
        return best_sub

    def _is_minimal_canonical_series(
        self, profile: DatasetProfile, temporal_col_count: int
    ) -> bool:
        """True for the minimal canonical univariate series schema (Round 5, P1-6).

        Exactly two columns — one temporal axis whose sample values actually parse as
        timestamps, plus one numeric measure column — with at least 12 observations.
        Deliberately narrow: wider panels, M5-style day grids, and identifier+value
        pairs do not qualify (see docs/swarm/research/timeseries_best_practices.md on
        minimal canonical schemas).
        """
        if len(profile.columns) != 2 or temporal_col_count != 1 or profile.row_count < 12:
            return False
        temporal_col = None
        measure_col = None
        for col in profile.columns:
            is_temporal = (
                col.dtype == "datetime"
                or "temporal" in col.semantic_tags
                or _regex_search_any(_TEMPORAL_COL_REGEX, col.name)
            )
            if is_temporal and temporal_col is None and not _M5_DAY_COL_REGEX.match(col.name):
                temporal_col = col
            elif measure_col is None:
                measure_col = col
        if temporal_col is None or measure_col is None:
            return False
        if measure_col.dtype != "numeric":
            return False
        samples = [v for v in temporal_col.sample_values if v is not None]
        if not samples:
            return False
        parseable = sum(1 for v in samples if _parse_sortable_timestamp(v)[0] == 1)
        return parseable >= min(3, len(samples))

    def _find_temporal_columns(self, profile: DatasetProfile) -> list[str]:
        # Priority: true datetime dtypes first, then semantic-tagged columns, then name-regex
        # matches. Without this, a `DayOfWeek` column (tagged temporal, values 1..7) preceding
        # `Date` would be picked as the primary axis and gate 02 would false-flag the weekday
        # wraparound 7 -> 1 as "unsorted timestamps" on a perfectly sorted Rossmann panel.
        dt_cols = [col.name for col in profile.columns if col.dtype == "datetime"]
        tagged_cols = [
            col.name
            for col in profile.columns
            if col.dtype != "datetime" and "temporal" in col.semantic_tags
        ]
        regex_cols = [
            col.name
            for col in profile.columns
            if col.dtype != "datetime"
            and "temporal" not in col.semantic_tags
            and bool(_TEMPORAL_COL_REGEX.search(col.name))
        ]
        cols = dt_cols + tagged_cols + regex_cols
        if not cols:
            cols = [col.name for col in profile.columns if _M5_DAY_COL_REGEX.match(col.name)]
        return cols

    def _find_entity_columns(self, profile: DatasetProfile) -> list[str]:
        return [
            col.name
            for col in profile.columns
            if _regex_search_any(_ENTITY_COL_REGEX, col.name)
            or (
                "identifier" in col.semantic_tags
                and not _regex_search_any(_TEMPORAL_COL_REGEX, col.name)
                and not _M5_DAY_COL_REGEX.match(col.name)
                and not re.search(r"(row_id|index|uuid|batch)", col.name, re.IGNORECASE)
                # Round 5 (real-data P1-9): a dense 1..N row-index ramp (`No` in the
                # Beijing PM2.5 export) must not become the panel entity key — with
                # one row per "entity" the grid audit collapses to zero deltas and
                # gate 02 passes vacuously.
                and not self._looks_like_dense_row_index(profile, col)
            )
        ]

    def _looks_like_dense_row_index(self, profile: DatasetProfile, col: Any) -> bool:
        """True for identifier-tagged columns that are a contiguous 1..N (or 0..N-1) ramp."""
        if profile.row_count < 2 or col.unique_count != profile.row_count:
            return False
        samples: list[float] = []
        for v in col.sample_values[:5]:
            if v is None or isinstance(v, bool):
                return False
            if isinstance(v, (int, float)):
                f = float(v)
            elif isinstance(v, str) and v.strip().isdigit():
                f = float(v.strip())
            else:
                return False
            if f != int(f):
                return False
            samples.append(f)
        if not samples:
            return False
        start = samples[0]
        if start not in (0.0, 1.0):
            return False
        return all(samples[i] == start + i for i in range(len(samples)))

    def _find_target_columns(self, profile: DatasetProfile) -> list[str]:
        explicit_target = profile.metadata.get("target_column") or profile.metadata.get("target")
        targets: list[str] = []
        if isinstance(explicit_target, str) and profile.get_column(explicit_target):
            col_obj = profile.get_column(explicit_target)
            if col_obj:
                targets.append(col_obj.name)

        for col in profile.columns:
            if col.name not in targets and (
                "target" in col.semantic_tags
                # Round 5 (P1-7): match against the canonical spelling too, so the
                # real Beijing 'pm2.5' column matches the 'pm25' target token.
                or _regex_match_any(_TARGET_COL_REGEX, col.name)
            ):
                targets.append(col.name)

        if not targets:
            m5_cols = [col.name for col in profile.columns if _M5_DAY_COL_REGEX.match(col.name)]
            if m5_cols:
                targets.extend(m5_cols)
        return targets

    # ------------------------------------------------------------------
    # Round 5 (P1-8/P1-9): composite date-part timestamp axis
    # ------------------------------------------------------------------

    def _find_composite_date_part_columns(self, profile: DatasetProfile) -> list[str]:
        """Detect a year+month(+day(+hour)) date-part set composing one timestamp axis.

        Beijing PM2.5 ships `No,year,month,day,hour,pm2.5,...`: no single timestamp
        column exists, so the temporal axis used to collapse to the 5-value `year`
        column and the 43,824-step hourly grid went entirely unverified. Consumption
        order: (a) core-shipped composite-axis metadata — core-agent-r5 publishes
        `metadata['composite_temporal_axis'] = {"parts": {...}, "columns": [...]}`
        from the profiler (also accepted as a profile field or plain column list,
        guarded) — then (b) local fallback detection of canonical year/month/day/
        hour/minute columns with in-range numeric samples. Returns the ordered part
        column names, or [] when no year+month set exists.
        """
        declared: list[str] = []
        attr = getattr(profile, "composite_temporal_axis", None)
        if attr is None:
            attr = getattr(profile, "composite_date_parts", None)
        if isinstance(attr, dict):
            raw_cols = attr.get("columns")
            if isinstance(raw_cols, (list, tuple)) and raw_cols:
                declared = [str(c) for c in raw_cols]
            elif isinstance(attr.get("parts"), dict) and attr["parts"]:
                declared = [str(c) for c in attr["parts"].values()]
        elif isinstance(attr, (list, tuple)) and attr:
            declared = [str(c) for c in attr]
        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        if not declared:
            for key in ("composite_temporal_axis", "composite_date_parts", "date_part_columns"):
                raw = meta.get(key)
                if isinstance(raw, dict):
                    raw_cols = raw.get("columns")
                    if isinstance(raw_cols, (list, tuple)) and raw_cols:
                        declared = [str(c) for c in raw_cols]
                    elif isinstance(raw.get("parts"), dict) and raw["parts"]:
                        declared = [str(c) for c in raw["parts"].values()]
                elif isinstance(raw, str) and raw.strip():
                    declared = [p.strip() for p in raw.split(",") if p.strip()]
                elif isinstance(raw, (list, tuple)) and raw:
                    declared = [str(c) for c in raw]
                if declared:
                    break

        ordered: list[str] = []
        for part in _DATE_PART_ORDER:
            for cand in declared:
                if canonical_token(cand) == part and profile.get_column(cand) is not None and cand not in ordered:
                    ordered.append(cand)
        if {"year", "month"} <= {canonical_token(c) for c in ordered}:
            return ordered

        # Local fallback: canonical part-name columns whose samples are in range.
        by_part: dict[str, str] = {}
        for col in profile.columns:
            part = canonical_token(col.name)
            if part in _DATE_PART_RANGES and part not in by_part:
                lo, hi = _DATE_PART_RANGES[part]
                samples = [v for v in col.sample_values if v is not None]
                if not samples:
                    continue
                in_range = True
                for v in samples[:5]:
                    f = _clean_number(v)
                    if f is None or not (lo <= f <= hi):
                        in_range = False
                        break
                if in_range:
                    by_part[part] = col.name
        if "year" in by_part and "month" in by_part:
            return [by_part[p] for p in _DATE_PART_ORDER if p in by_part]
        return []

    def _compose_date_parts(self, row: dict[str, Any], parts: list[str]) -> str | None:
        """Compose one row's date-part values into a sortable 'YYYY-MM-DD HH:MM:SS' stamp."""
        vals: dict[str, int] = {}
        for p in parts:
            f = _clean_number(row.get(p))
            if f is None:
                return None
            vals[p.lower()] = int(round(f))
        year = vals["year"]
        if not (1000 <= year <= 3000):
            return None
        try:
            dt = datetime(
                year,
                vals["month"],
                vals.get("day", 1),
                vals.get("hour", 0),
                vals.get("minute", 0),
            )
        except (ValueError, OverflowError):
            return None
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    def _compose_timestamp_rows(
        self, rows: list[dict[str, Any]], parts: list[str]
    ) -> list[dict[str, Any]]:
        """Copy rows with a synthetic composed-timestamp column attached (P1-8)."""
        composed: list[dict[str, Any]] = []
        for r in rows:
            new_row = dict(r)
            new_row[_COMPOSED_TS_COL] = self._compose_date_parts(r, parts)
            composed.append(new_row)
        return composed

    def _resolve_timestamp_axis(
        self,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
    ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        """Resolve the effective per-row timestamp axis for grid audits (Round 5).

        Returns (axis_columns, composite_parts, rows). When a composite date-part set
        is detected AND the leading temporal column is itself a date part (i.e. no
        single parseable timestamp column exists), rows are copied with the synthetic
        `_COMPOSED_TS_COL` first in the axis so gates 02/06 and TS_FINDING_02 audit
        the reconstructed timestamp grid. Otherwise the plain temporal columns are
        returned untouched.
        """
        temporal_cols = self._find_temporal_columns(profile)
        parts = self._find_composite_date_part_columns(profile)
        if (
            parts
            and temporal_cols
            and temporal_cols[0].lower() in _DATE_PART_RANGES
        ):
            composed_rows = self._compose_timestamp_rows(rows or [], parts)
            return [_COMPOSED_TS_COL], parts, composed_rows
        return temporal_cols, [], rows or []

    # ------------------------------------------------------------------
    # Round 3 (T1-T4) audit helpers
    # ------------------------------------------------------------------

    def _wide_day_column_entries(self, profile: DatasetProfile) -> list[tuple[int, str]]:
        """Collect wide day-cell columns (d_1..d_k) as sorted (day_index, column_name) pairs."""
        entries: list[tuple[int, str]] = []
        for col in profile.columns:
            if _M5_DAY_COL_REGEX.match(col.name):
                try:
                    day_idx = int(col.name[2:])
                except ValueError:
                    continue
                entries.append((day_idx, col.name))
        entries.sort(key=lambda e: (e[0], e[1]))
        return entries

    def _audit_wide_day_grid(
        self,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
    ) -> dict[str, Any] | None:
        """Audit a wide `d_1..d_k` day grid as a per-entity calendar axis (T1).

        Each row is one panel entity (e.g. one item-store combination) and the day-cell
        columns form its integer time axis. Detects schema-level calendar breakage
        (duplicate day indices, non-contiguous indices), missing cells, entities whose
        observed day range is misaligned with the panel grid, and pre-launch
        leading-zero streaks (M5: products start selling mid-history).
        """
        day_entries = self._wide_day_column_entries(profile)
        if len(day_entries) < 2 or not rows:
            return None

        indices = [idx for idx, _ in day_entries]
        duplicate_day_indices = sorted({idx for idx in indices if indices.count(idx) > 1})
        min_idx, max_idx = indices[0], indices[-1]
        index_set = set(indices)
        missing_day_indices = [i for i in range(min_idx, max_idx + 1) if i not in index_set]

        entity_cols = self._find_entity_columns(profile)

        entity_count = 0
        missing_cell_count = 0
        missing_cell_columns: list[str] = []
        misaligned_entities: list[str] = []
        prelaunch_entities: list[str] = []
        max_leading_zero_streak = 0

        for row in rows:
            if not isinstance(row, dict):
                continue
            entity_count += 1
            entity_label = (
                "/".join(str(row.get(ec)) for ec in entity_cols)
                if entity_cols
                else f"row_{entity_count}"
            )
            first_valid: int | None = None
            last_valid: int | None = None
            leading_zeros = 0
            streak_active = True
            for day_idx, col_name in day_entries:
                val = _clean_number(row.get(col_name))
                if val is None:
                    if col_name not in missing_cell_columns:
                        missing_cell_columns.append(col_name)
                    missing_cell_count += 1
                    # A gap is not a pre-launch zero: stop the leading-zero streak.
                    streak_active = False
                    continue
                if first_valid is None:
                    first_valid = day_idx
                last_valid = day_idx
                if streak_active:
                    if val == 0.0:
                        leading_zeros += 1
                    else:
                        streak_active = False
            if first_valid is not None and (first_valid > min_idx or last_valid < max_idx):
                misaligned_entities.append(entity_label)
            if leading_zeros >= _M5_WIDE_GRID_PRELAUNCH_MIN_STREAK:
                prelaunch_entities.append(entity_label)
            if leading_zeros > max_leading_zero_streak:
                max_leading_zero_streak = leading_zeros

        return {
            "day_column_count": len(day_entries),
            "day_index_min": min_idx,
            "day_index_max": max_idx,
            "day_columns": [name for _, name in day_entries][:12],
            "duplicate_day_indices": duplicate_day_indices,
            "missing_day_column_indices": missing_day_indices,
            "entity_count": entity_count,
            "missing_cell_count": missing_cell_count,
            "missing_cell_columns": missing_cell_columns[:6],
            "misaligned_entity_count": len(misaligned_entities),
            "misaligned_entities": misaligned_entities[:4],
            "prelaunch_series_count": len(prelaunch_entities),
            "prelaunch_entities": prelaunch_entities[:4],
            "max_leading_zero_streak": max_leading_zero_streak,
        }

    def _detect_quantile_forecasts(self, profile: DatasetProfile) -> dict[str, Any] | None:
        """Detect quantile/interval forecast columns or uncertainty metadata (T3)."""
        level_cols: list[tuple[str, float | None]] = []
        interval_cols: list[str] = []
        for col in profile.columns:
            m = _QUANTILE_LEVEL_COL_REGEX.match(col.name)
            if m:
                level_cols.append((col.name, _parse_quantile_level(m.group(2))))
            elif _QUANTILE_INTERVAL_COL_REGEX.match(col.name):
                interval_cols.append(col.name)

        meta = profile.metadata
        requested_levels: list[float] = []
        raw_levels = meta.get("quantile_levels") or meta.get("quantiles")
        if isinstance(raw_levels, (list, tuple)):
            for lv in raw_levels:
                f = _clean_number(lv)
                if f is not None and 0.0 < f < 1.0:
                    requested_levels.append(round(f, 4))

        trigger: str | None = None
        for key in ("quantile_levels", "quantiles", "prediction_intervals", "uncertainty", "levels"):
            if meta.get(key):
                trigger = key
                break
        task = str(meta.get("task", meta.get("forecast_type", ""))).lower()
        if "quantile" in task or "probabilistic" in task or "uncertainty" in task:
            trigger = trigger or "task"

        if level_cols or interval_cols or trigger:
            return {
                "level_columns": [c for c, _ in level_cols],
                "parsed_levels": sorted({lv for _, lv in level_cols if lv is not None}),
                "interval_columns": interval_cols,
                "requested_levels": sorted(set(requested_levels)),
                "trigger": trigger,
            }
        return None

    def _detect_forecast_horizon(
        self,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
    ) -> int | None:
        """Detect the forecast horizon H from metadata or a horizon column (T4)."""
        for key in _HORIZON_META_KEYS:
            val = profile.metadata.get(key)
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                f = float(val)
                if 1.0 <= f <= 730.0:
                    return int(f)
                continue
            if isinstance(val, str) and val.strip().isdigit() and 1 <= int(val.strip()) <= 730:
                return int(val.strip())

        h_col = next(
            (
                c.name
                for c in profile.columns
                if c.name.lower() in {"horizon", "forecast_horizon", "target_horizon"}
            ),
            None,
        )
        if h_col is not None:
            vals: list[float] = []
            for r in rows or []:
                if isinstance(r, dict):
                    f = _clean_number(r.get(h_col))
                    if f is not None and f >= 1.0:
                        vals.append(f)
            if not vals:
                schema = profile.get_column(h_col)
                if schema:
                    for sv in schema.sample_values:
                        f = _clean_number(sv)
                        if f is not None and f >= 1.0:
                            vals.append(f)
            if vals:
                return int(max(vals))
        return None

    def _build_cv_plan(self, profile: DatasetProfile, horizon: int) -> dict[str, Any]:
        """Build a concrete walk-forward CV plan parameterized by the forecast horizon H (T4)."""
        try:
            sub = self.detect_sub_domain(profile)
        except Exception:
            sub = "demand_and_hierarchical_forecasting"
        # Sliding windows limit regime drift on financial data; expanding windows fit
        # Hyndman's rolling-origin recipe for demand panels (Hewamalage et al. 2022).
        scheme = "sliding" if sub == "macro_and_financial_timeseries" else "expanding"
        # Round 7 (L15 takeaway 8): the plan also mandates the standard cheap
        # distribution-shift detector on every train/test boundary it creates.
        # Wave 0 (Item 1): the M5 Accuracy winner's own verified selection rule is
        # folded into the plan — mean AND (especially) std of the CV fold scores.
        return {
            "horizon_steps": horizon,
            "n_origins": 4,
            "test_window_steps": horizon,
            "purge_steps": horizon,
            "embargo_steps": horizon,
            "scheme": scheme,
            "boundary_assertion": "max(train_timestamp) + embargo_steps <= min(val_timestamp)",
            "adversarial_validation_check": (
                "train-vs-test AUC (adversarial validation) is the standard cheap shift "
                "detector - run it"
            ),
            "fold_std_selection_rule": (
                "select the final model using mean(cv fold scores) AND std(cv fold scores) - "
                "the M5 Accuracy winner's rule: \"especially, focusing on std\""
            ),
        }

    def _declared_sampling_stride(self, profile: DatasetProfile) -> int:
        """Read core's orchestrator sampling-stride declaration (guarded, default 1)."""
        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        try:
            v = int(meta.get("sampling_stride", 1))
        except (TypeError, ValueError):
            return 1
        return v if v >= 1 else 1

    # ------------------------------------------------------------------
    # Round 7 (P1.6 ts): agent-report random-split detection (L15 takeaway 8
    # supplies the companion adversarial-validation line in the CV plan)
    # ------------------------------------------------------------------

    def _detect_random_split_text(self, profile: DatasetProfile) -> str | None:
        """Return the random-split phrase found in agent report/CV-plan metadata, else None.

        Only report-like metadata keys are scanned, and only on timestamped panels
        (callers gate on a temporal column). A value that affirms a temporal plan
        ("walk-forward", "rolling origin", ...) is exempt so a report describing the
        FIX ("we replaced k-fold with walk-forward") cannot veto itself.
        """
        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        for key in _REPORT_LIKE_META_KEYS:
            raw = meta.get(key)
            if not isinstance(raw, str) or not raw.strip():
                continue
            lowered = raw.lower()
            if any(tok in lowered for tok in _TEMPORAL_PLAN_TEXT_TOKENS):
                continue
            hits = [tok for tok in _RANDOM_SPLIT_TEXT_TOKENS if tok in lowered]
            if hits:
                return ", ".join(hits)
        return None

    # ------------------------------------------------------------------
    # Round 7 (P3, L10 F24 + L04 F13): foundation-model forecast context
    # ------------------------------------------------------------------

    def _detect_fm_forecast_context(self, profile: DatasetProfile) -> dict[str, Any] | None:
        """Detect a foundation-model / LLM forecaster declared or mentioned in metadata.

        Matches the `forecast_model`-style metadata keys and any other metadata free
        text (punctuation-stripped, case-insensitive) against the known TSFM/LLM
        forecaster name tokens. Returns {"matched": [...], "keys": [...]} or None.
        """
        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        matched: list[str] = []
        keys: list[str] = []
        for key, val in meta.items():
            if isinstance(val, bool) or not isinstance(val, (str, int, float)):
                continue
            squashed = re.sub(r"[^a-z0-9]+", "", str(val).lower())
            hits = [tok for tok in _FM_FORECAST_NAME_TOKENS if tok in squashed]
            if hits:
                keys.append(str(key))
                for hit in hits:
                    if hit not in matched:
                        matched.append(hit)
        if not matched:
            return None
        return {"matched": matched, "keys": keys}

    # ------------------------------------------------------------------
    # Wave 0 (TS batch): LLM burden-of-proof evidence, declared CV fold
    # scores, and the objective-vs-metric compatibility check.
    # ------------------------------------------------------------------

    def _declared_baseline_skill_evidence(self, profile: DatasetProfile) -> dict[str, Any] | None:
        """Read declared baseline-skill evidence for an LLM/FM forecaster (Item 3).

        Accepts ``baseline_skill`` (or ``baseline_skill_evidence``) metadata — a dict
        of at least one numeric skill measure, e.g.
        ``{"mase_vs_seasonal_naive": 0.9}``. Values are echoed verbatim in the gate
        text so a weak score stays visible; the gate demands DECLARED evidence, it
        does not adjudicate the score.
        """
        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        for key in _BASELINE_SKILL_META_KEYS:
            raw = meta.get(key)
            if not isinstance(raw, dict) or not raw:
                continue
            measures: dict[str, float] = {}
            for name, value in sorted(raw.items(), key=lambda kv: str(kv[0])):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                f = float(value)
                if math.isnan(f) or math.isinf(f):
                    continue
                measures[str(name)] = f
            if measures:
                return {"metadata_key": key, "measures": measures}
        return None

    def _declared_forecast_model(self, profile: DatasetProfile) -> dict[str, Any] | None:
        """Read a metadata-declared forecast model - ANY model (Wave 1, Item 2).

        Returns ``{"model": name, "metadata_key": key}`` for the first non-empty
        string under the ``forecast_model``/``selected_model`` metadata keys, or
        None. Gate 09 scans for LLM/FM name tokens anywhere in metadata; gate 10
        instead keys on these explicit declaration keys, so a classical
        ``{"forecast_model": "lightgbm"}`` payload is covered by the universal
        baseline-skill rule.
        """
        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        for key in _DECLARED_FORECAST_MODEL_META_KEYS:
            value = meta.get(key)
            if isinstance(value, str) and value.strip():
                return {"model": value.strip(), "metadata_key": key}
        return None

    def _computed_baseline_skill_rows(self, profile: DatasetProfile) -> dict[str, Any] | None:
        """Find benchmark-family rows among declared cv_fold_scores (Wave 1, Item 2).

        A fold-score table that carries a benchmark-family row next to the declared
        model (e.g. ``cv_fold_scores = {"lightgbm": [...], "seasonal_naive": [...]}``)
        IS computed skill evidence - the report already measures the model against
        a baseline. Keys are canonicalized (lowercase, non-alphanumerics stripped)
        and matched EXACTLY against the token set, so 'naive_bayes' never poses as
        a baseline row. Returns ``{"rows": [...], "metadata_key": ...}`` or None.
        """
        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        raw = meta.get(_CV_FOLD_SCORES_META_KEY)
        if not isinstance(raw, dict):
            return None
        matched = [
            str(name)
            for name in sorted(raw.keys(), key=str)
            if re.sub(r"[^a-z0-9]+", "", str(name).lower()) in _BASELINE_FAMILY_MODEL_TOKENS
        ]
        return {"rows": matched, "metadata_key": _CV_FOLD_SCORES_META_KEY} if matched else None

    def _declared_cv_fold_context(
        self, profile: DatasetProfile
    ) -> tuple[dict[str, list[float]], str] | None:
        """Parse declared CV fold scores and the chosen model (Item 1).

        Returns ``(scores_by_model, chosen_model)`` or None. ``cv_fold_scores`` must
        be a dict of model -> list of numeric fold scores (lower = better, matching
        error-type CV metrics); non-numeric entries and models without any valid
        score are dropped. The chosen model comes from ``selected_model`` metadata,
        falling back to ``forecast_model`` when it names a scored model. All values
        are self-reported (declared fold scores) and are never recomputed.
        """
        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        raw_scores = meta.get(_CV_FOLD_SCORES_META_KEY)
        if not isinstance(raw_scores, dict) or not raw_scores:
            return None
        scores: dict[str, list[float]] = {}
        for model, folds in sorted(raw_scores.items(), key=lambda kv: str(kv[0])):
            if isinstance(folds, (str, bytes)) or not isinstance(folds, (list, tuple)):
                continue
            values: list[float] = []
            for fold in folds:
                if isinstance(fold, bool) or not isinstance(fold, (int, float)):
                    continue
                f = float(fold)
                if math.isnan(f) or math.isinf(f):
                    continue
                values.append(f)
            if values:
                scores[str(model)] = values
        if not scores:
            return None
        chosen: str | None = None
        for key in _SELECTED_MODEL_META_KEYS:
            candidate = meta.get(key)
            if isinstance(candidate, str) and candidate.strip():
                chosen = candidate.strip()
                break
        if chosen is None or chosen not in scores:
            return None
        return scores, chosen

    def _detect_objective_metric_misalignment(
        self, profile: DatasetProfile
    ) -> dict[str, Any] | None:
        """Compare the declared training objective against the declared metric (Item 5).

        Gneiting (2011, JASA): the scoring function must match the forecasting task.
        Only the clear incompatibility is flagged — a point-regression objective
        (MSE/MAE family) evaluated with a quantile-aware metric (pinball/WIS family).
        Quantile/pinball objectives and Tweedie-trained models (standard M5-winner
        practice with RMSSE/MASE/WSPL) are never flagged. Returns a context dict or
        None when objective and metric are both declared and compatible — or absent.
        """
        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        objective = next(
            (meta.get(key) for key in _OBJECTIVE_META_KEYS if isinstance(meta.get(key), str) and meta.get(key).strip()),
            None,
        )
        metric = next(
            (
                meta.get(key)
                for key in ("metric", "eval_metric")
                if isinstance(meta.get(key), str) and meta.get(key).strip()
            ),
            None,
        )
        if objective is None or metric is None:
            return None
        obj_tokens = set(re.split(r"[^a-z0-9]+", objective.lower())) | {objective.lower()}
        met_tokens = set(re.split(r"[^a-z0-9]+", metric.lower())) | {metric.lower()}
        if not (obj_tokens & _POINT_OBJECTIVE_TOKENS):
            return None
        if obj_tokens & _QUANTILE_OBJECTIVE_TOKENS:
            return None
        if not (met_tokens & _QUANTILE_EVAL_TOKENS):
            return None
        return {
            "declared_objective": objective,
            "declared_metric": metric,
            "objective_family": "point_regression",
            "metric_family": "quantile_aware",
            "compatible": False,
        }

    # ------------------------------------------------------------------
    # Wave 1 (Item 3): per-quantile empirical-vs-nominal coverage audit.
    # ------------------------------------------------------------------

    def _audit_quantile_coverage(
        self,
        profile: DatasetProfile,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Empirical-vs-nominal coverage per quantile column (Wave 1, Item 3).

        Triggered whenever a probabilistic forecast context exists (quantile or
        interval columns, or uncertainty metadata). When a non-quantile target
        column carries actual values on the same rows, the audit computes
        DOLLAR-WEIGHTED empirical coverage per quantile: weights are |actual|, the
        WSPL volume-weighting analog, so structural-zero rows (zero actuals) carry
        no weight and can never inflate the coverage of the structurally-zero low
        quantiles. A per-level breakdown is added when `level_column` /
        `level_columns` metadata names a groupable column in the rows. When two
        columns encode the same quantile level (e.g. `q_0.5` and `p50`), the
        last column in (level, name) sort order is the one scored - deterministic,
        never an average of two forecasts. Returns None when no probabilistic
        context exists; otherwise a status dict with ``status = "computed"``
        (coverage table + overconfidence verdict) or ``status = "not_computable"``
        (honest reason - the mandate finding).
        """
        quant = self._detect_quantile_forecasts(profile)
        if quant is None:
            return None
        quantile_columns = quant["level_columns"]
        interval_columns = quant["interval_columns"]

        def _not_computable(reason: str) -> dict[str, Any]:
            context: dict[str, Any] = {
                "status": "not_computable",
                "reason": reason,
                "quantile_columns": quantile_columns,
                "interval_columns": interval_columns,
            }
            if reason == "no_actuals":
                quant_names = set(quantile_columns) | set(interval_columns)
                context["actual_column_candidates"] = [
                    name for name in self._find_target_columns(profile) if name not in quant_names
                ]
            return context

        if not quantile_columns and not interval_columns:
            return _not_computable("no_quantile_columns")
        level_pairs: list[tuple[str, float]] = []
        for col in profile.columns:
            match = _QUANTILE_LEVEL_COL_REGEX.match(col.name)
            if match:
                level = _parse_quantile_level(match.group(2))
                if level is not None:
                    level_pairs.append((col.name, level))
        level_pairs.sort(key=lambda pair: (pair[1], pair[0]))
        if not level_pairs:
            return _not_computable("no_parseable_quantile_levels")

        usable_rows = [r for r in rows if isinstance(r, dict)]
        quant_names = set(quantile_columns) | set(interval_columns)
        actual_column = None
        for candidate in self._find_target_columns(profile):
            if candidate in quant_names:
                continue
            if any(_clean_number(r.get(candidate)) is not None for r in usable_rows):
                actual_column = candidate
                break
        if actual_column is None:
            return _not_computable("no_actuals")

        meta = profile.metadata if isinstance(profile.metadata, dict) else {}
        group_columns: list[str] = []
        for key in _COVERAGE_LEVEL_META_KEYS:
            declared = meta.get(key)
            names = (
                [declared] if isinstance(declared, str) and declared.strip()
                else [str(name) for name in declared] if isinstance(declared, (list, tuple))
                else []
            )
            group_columns = [name for name in names if any(name in r for r in usable_rows)]
            if group_columns:
                break

        observations: list[tuple[float, dict[float, float], str | None]] = []
        for row in usable_rows:
            actual = _clean_number(row.get(actual_column))
            if actual is None:
                continue
            values: dict[float, float] | None = {}
            for name, level in level_pairs:
                value = _clean_number(row.get(name))
                if value is None:
                    values = None
                    break
                values[level] = value
            if values is None:
                continue
            label = "/".join(str(row.get(col)) for col in group_columns) if group_columns else None
            observations.append((actual, values, label))
        if not observations:
            return _not_computable("no_complete_rows")

        weights = [abs(actual) for actual, _, _ in observations]
        total_weight = sum(weights)
        effective_obs = sum(1 for weight in weights if weight > 0.0)
        if total_weight <= 0.0:
            return _not_computable("all_zero_volume")

        levels_sorted = sorted({level for _, level in level_pairs})
        coverage_table: list[dict[str, Any]] = []
        for level in levels_sorted:
            covered_weight = 0.0
            for (actual, values, _), weight in zip(observations, weights):
                if weight > 0.0 and actual <= values[level]:
                    covered_weight += weight
            empirical = covered_weight / total_weight
            coverage_table.append(
                {
                    "quantile": level,
                    "nominal": level,
                    "empirical": round(empirical, 6),
                    "gap_pp": round((empirical - level) * 100.0, 4),
                }
            )
        gaps_under = [-row["gap_pp"] for row in coverage_table]
        overconfident = effective_obs >= _COVERAGE_MIN_EFFECTIVE_OBS and any(
            gap > _COVERAGE_OVERCONFIDENCE_GAP_PP for gap in gaps_under
        )
        # `+ 0.0` normalizes a fully-calibrated table's -0.0 to 0.0.
        worst_under_gap_pp = round(max(gaps_under), 4) + 0.0

        per_level: dict[str, Any] = {}
        if group_columns:
            labels = sorted({label for _, _, label in observations})
            for label in labels:
                indices = [
                    index for index, entry in enumerate(observations)
                    if entry[2] == label and weights[index] > 0.0
                ]
                group_weight = sum(weights[index] for index in indices)
                if group_weight <= 0.0:
                    continue  # zero-volume level: coverage would be garbage, skip it
                per_level[label] = {
                    "empirical_by_quantile": {
                        str(level): round(
                            sum(
                                weights[index]
                                for index in indices
                                if observations[index][0] <= observations[index][1][level]
                            )
                            / group_weight,
                            6,
                        )
                        for level in levels_sorted
                    },
                    "effective_obs": len(indices),
                }

        context: dict[str, Any] = {
            "status": "computed",
            "actual_column": actual_column,
            "rows_with_actuals": len(observations),
            "effective_obs": effective_obs,
            "weighting": (
                "dollar_volume |actual| (WSPL analog; zero-volume rows carry no weight)"
            ),
            "coverage_table": coverage_table,
            "mean_gap_pp": round(statistics.mean(row["gap_pp"] for row in coverage_table), 4),
            "worst_under_gap_pp": worst_under_gap_pp,
            "overconfidence_threshold_pp": _COVERAGE_OVERCONFIDENCE_GAP_PP,
            "overconfident": overconfident,
        }
        if effective_obs < _COVERAGE_MIN_EFFECTIVE_OBS:
            context["warning_suppressed_small_sample"] = True
        if per_level:
            context["per_level"] = per_level
        return context

    # ------------------------------------------------------------------
    # Round 7 (L04 F12): multi-series panel with shared observation dates
    # ------------------------------------------------------------------

    def _panel_shared_date_context(
        self,
        profile: DatasetProfile,
        rows: list[dict[str, Any]],
        entity_cols: list[str],
        temporal_cols: list[str],
    ) -> bool:
        """True when >=2 panel series share observation dates (L04 F12 context).

        Correlated series across train/test splits overlap in time = temporal-overlap
        leakage (arXiv 2510.13654), so a by-series split is unsafe on such panels.
        Wide d_1..d_k grids trivially qualify (every entity row shares the day
        columns); long-format panels qualify when one timestamp value (parsed epoch,
        or the raw string for unparseable labels like M4 quarters) carries >=2
        distinct entity labels.
        """
        if not rows or not entity_cols:
            return False
        if len(self._wide_day_column_entries(profile)) >= 2:
            labels = {
                tuple(str(r.get(ec)) for ec in entity_cols)
                for r in rows
                if isinstance(r, dict)
            }
            return len(labels) >= 2
        if not temporal_cols:
            return False
        ts_col = temporal_cols[0]
        labels_by_ts: dict[str, set[str]] = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            raw_ts = r.get(ts_col)
            if raw_ts is None or str(raw_ts).strip() == "":
                continue
            parsed = _parse_sortable_timestamp(raw_ts)
            key = f"e:{parsed[1]}" if parsed[0] == 1 else f"s:{str(raw_ts).strip().lower()}"
            label = "/".join(str(r.get(ec)) for ec in entity_cols)
            labels_by_ts.setdefault(key, set()).add(label)
        return any(len(v) >= 2 for v in labels_by_ts.values())

    def _audit_hierarchical_coherence(
        self,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
        temporal_cols: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Verify Total == sum(children) per timestamp when hierarchy aggregates exist (T2).

        Supports three schemas: (a) a broadcast aggregate column (`total_sales`),
        (b) `parent_id` linked hierarchy nodes, (c) a dedicated Total-labelled entity row.
        Returns a stats dict, or None when nothing hierarchy-like is present.
        """
        if not rows:
            return None
        temporal_cols = (
            temporal_cols if temporal_cols is not None else self._find_temporal_columns(profile)
        )
        target_cols = self._find_target_columns(profile)
        if not target_cols:
            return None

        hierarchy_cols = [c.name for c in profile.columns if _HIERARCHY_LEVEL_COL_REGEX.match(c.name)]
        total_col = next(
            (c.name for c in profile.columns if _HIERARCHY_TOTAL_COL_REGEX.match(c.name)), None
        )
        parent_col = next(
            (c.name for c in profile.columns if _HIERARCHY_PARENT_COL_REGEX.search(c.name)), None
        )
        entity_cols = self._find_entity_columns(profile)
        target = target_cols[0]
        ts_col = (
            temporal_cols[0]
            if temporal_cols and not all(_M5_DAY_COL_REGEX.match(c) for c in temporal_cols)
            else None
        )

        has_total_col = total_col is not None
        has_parent = parent_col is not None and ts_col is not None
        total_entity_rows = False
        if not has_total_col and not has_parent and entity_cols and ts_col:
            for r in rows[:100]:
                if not isinstance(r, dict):
                    continue
                label = "/".join(str(r.get(ec)) for ec in entity_cols).strip().lower()
                if label in _TOTAL_LIKE_ENTITY_VALUES:
                    total_entity_rows = True
                    break

        if not (has_total_col or has_parent or total_entity_rows):
            if len(hierarchy_cols) >= 2:
                # Bottom-level M5-style hierarchy: no aggregate rows shipped to verify against.
                return {
                    "mode": "bottom_level_only",
                    "hierarchy_columns": hierarchy_cols,
                    "total_column": None,
                    "checked_timestamp_count": 0,
                    "incoherent_timestamp_count": 0,
                    "conflicting_total_timestamp_count": 0,
                    "examples": [],
                }
            return None
        if ts_col is None:
            return {
                "mode": "unkeyed",
                "hierarchy_columns": hierarchy_cols,
                "total_column": total_col,
                "checked_timestamp_count": 0,
                "incoherent_timestamp_count": 0,
                "conflicting_total_timestamp_count": 0,
                "examples": [],
            }

        checked = 0
        incoherent = 0
        conflicting = 0
        examples: list[str] = []

        def _record_mismatch(ts_key: Any, expected: float, actual: float, children: int) -> None:
            examples.append(
                f"{ts_key}: {total_col or 'parent aggregate'}={actual} vs sum of {children} children={round(expected, 4)}"
            )

        if has_parent:
            node_col = next(
                (
                    c.name
                    for c in profile.columns
                    if c.name.lower() in {"node_id", "node", "id"}
                ),
                entity_cols[0] if entity_cols else None,
            )
            if node_col is None:
                return None
            per_ts: dict[Any, dict[str, Any]] = {}
            for r in rows:
                if not isinstance(r, dict):
                    continue
                ts_raw = r.get(ts_col)
                if ts_raw is None or str(ts_raw).strip() == "":
                    continue
                node = r.get(node_col)
                if node is None:
                    continue
                tv = _clean_number(r.get(target))
                parent = r.get(parent_col)
                bucket = per_ts.setdefault(str(ts_raw).strip(), {"target": {}, "parent": {}})
                if tv is not None:
                    bucket["target"][str(node)] = tv
                if parent is not None:
                    bucket["parent"][str(node)] = str(parent)
            for ts_key, bucket in per_ts.items():
                parent_ids = set(bucket["parent"].values())
                for p_node in parent_ids:
                    if p_node not in bucket["target"]:
                        continue
                    child_nodes = [
                        n for n, par in bucket["parent"].items() if par == p_node and n != p_node
                    ]
                    if not child_nodes:
                        continue
                    checked += 1
                    child_sum = sum(bucket["target"].get(n, 0.0) for n in child_nodes)
                    parent_val = bucket["target"][p_node]
                    if abs(child_sum - parent_val) > max(0.005 * abs(parent_val), 1e-6):
                        incoherent += 1
                        examples.append(
                            f"{ts_key}: node `{p_node}`={parent_val} vs sum of "
                            f"{len(child_nodes)} children={round(child_sum, 4)}"
                        )
            mode = "parent_id"
        else:
            # Broadcast Total column, or a Total-labelled entity row per timestamp.
            per_ts: dict[str, dict[str, Any]] = {}
            for r in rows:
                if not isinstance(r, dict):
                    continue
                ts_raw = r.get(ts_col)
                if ts_raw is None or str(ts_raw).strip() == "":
                    continue
                ts_key = str(ts_raw).strip()
                bucket = per_ts.setdefault(ts_key, {"totals": [], "child_sum": 0.0, "children": 0})
                tv = _clean_number(r.get(target))
                entity_label = (
                    "/".join(str(r.get(ec)) for ec in entity_cols).strip().lower()
                    if entity_cols
                    else ""
                )
                is_total_row = (not has_total_col) and entity_label in _TOTAL_LIKE_ENTITY_VALUES
                if has_total_col:
                    tot = _clean_number(r.get(total_col))
                    if tot is not None:
                        bucket["totals"].append(tot)
                if tv is None:
                    continue
                if is_total_row:
                    bucket["totals"].append(tv)
                else:
                    bucket["child_sum"] += tv
                    bucket["children"] += 1
            for ts_key, bucket in per_ts.items():
                if bucket["children"] == 0 or not bucket["totals"]:
                    continue
                distinct_totals = sorted({round(t, 6) for t in bucket["totals"]})
                if len(distinct_totals) > 1:
                    checked += 1
                    conflicting += 1
                    incoherent += 1
                    examples.append(
                        f"{ts_key}: conflicting aggregate values {distinct_totals} within the same timestamp"
                    )
                    continue
                total_val = distinct_totals[0]
                checked += 1
                if abs(bucket["child_sum"] - total_val) > max(0.005 * abs(total_val), 1e-6):
                    incoherent += 1
                    _record_mismatch(ts_key, bucket["child_sum"], total_val, bucket["children"])
            mode = "total_column" if has_total_col else "total_entity_rows"

        return {
            "mode": mode,
            "hierarchy_columns": hierarchy_cols,
            "total_column": total_col,
            "checked_timestamp_count": checked,
            "incoherent_timestamp_count": incoherent,
            "conflicting_total_timestamp_count": conflicting,
            "examples": examples[:3],
        }

    def _audit_cross_series_leakage(
        self,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
        temporal_cols: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Flag cross-series duplication and lead-lag leakage inside one panel (T2).

        (a) A feature column whose per-(entity, t) values mirror ANOTHER entity's target at
        the same timestamp on >=90% of evaluated rows (ungrouped merge/shift bug).
        (b) A target series that is an exact lag-k copy of another entity's target series
        (one series "leading" another -> lead-lag leakage risk).
        Both checks only count non-zero matches so zero-inflated retail panels do not
        false-positive on shared structural zeros.
        """
        if not rows:
            return None
        entity_cols = self._find_entity_columns(profile)
        target_cols = self._find_target_columns(profile)
        if not target_cols:
            return None
        target = target_cols[0]
        wide_entries = self._wide_day_column_entries(profile)
        is_wide = len(wide_entries) >= 2

        obs: list[tuple[str, float, float]] = []
        row_labels: list[str] = []
        if is_wide:
            entity_seq = 0
            for row in rows:
                if not isinstance(row, dict):
                    row_labels.append("")
                    continue
                entity_seq += 1
                label = (
                    "/".join(str(row.get(ec)) for ec in entity_cols)
                    if entity_cols
                    else f"row_{entity_seq}"
                )
                row_labels.append(label)
                for day_idx, col_name in wide_entries:
                    v = _clean_number(row.get(col_name))
                    if v is not None:
                        obs.append((label, float(day_idx), v))
            ts_col = None
        else:
            temporal_cols = (
                temporal_cols if temporal_cols is not None else self._find_temporal_columns(profile)
            )
            if not temporal_cols:
                return None
            ts_col = temporal_cols[0]
            for row in rows:
                if not isinstance(row, dict):
                    row_labels.append("")
                    continue
                ts_raw = row.get(ts_col)
                if ts_raw is None or str(ts_raw).strip() == "":
                    row_labels.append("")
                    continue
                v = _clean_number(row.get(target))
                label = (
                    "/".join(str(row.get(ec)) for ec in entity_cols)
                    if entity_cols
                    else "__univariate__"
                )
                row_labels.append(label)
                if v is None:
                    continue
                parsed = _parse_sortable_timestamp(ts_raw)
                if parsed[0] != 1:
                    continue
                obs.append((label, float(parsed[1]), v))

        labels = {o[0] for o in obs}
        if len(labels) < 2:
            return None

        # --- Check A: feature column mirrors another entity's target at the same t ---
        excluded = set(target_cols) | set(entity_cols)
        if ts_col is not None:
            excluded.add(ts_col)
        excluded |= {name for _, name in wide_entries}
        leaked_feature_columns: list[str] = []
        candidate_cols: list[str] = []
        for col in profile.columns:
            n = col.name
            if n in excluded:
                continue
            if _M5_DAY_COL_REGEX.match(n) or _LEAKAGE_COL_REGEX.search(n):
                continue
            if _HIERARCHY_TOTAL_COL_REGEX.match(n) or _HIERARCHY_PARENT_COL_REGEX.search(n):
                continue
            if _QUANTILE_LEVEL_COL_REGEX.match(n) or _QUANTILE_INTERVAL_COL_REGEX.match(n):
                continue
            if col.dtype != "numeric" or col.unique_count < 3:
                continue
            candidate_cols.append(n)

        if candidate_cols:
            target_by_ts_entity: dict[float, dict[str, float]] = {}
            for label, ts_key, v in obs:
                target_by_ts_entity.setdefault(ts_key, {})[label] = v
            for fname in candidate_cols:
                evaluated = 0
                matched = 0
                for row, label in zip(rows, row_labels):
                    if not isinstance(row, dict) or not label or label == "__univariate__":
                        continue
                    fv = _clean_number(row.get(fname))
                    if fv is None or fv == 0.0:
                        continue
                    if is_wide:
                        ts_keys: list[float] = [float(idx) for idx, _ in wide_entries]
                    else:
                        ts_raw = row.get(ts_col)
                        if ts_raw is None or str(ts_raw).strip() == "":
                            continue
                        parsed = _parse_sortable_timestamp(ts_raw)
                        if parsed[0] != 1:
                            continue
                        ts_keys = [float(parsed[1])]
                    for ts_key in ts_keys:
                        peers = target_by_ts_entity.get(ts_key, {})
                        evaluated += 1
                        if any(
                            peer_label != label and abs(peer_val - fv) < 1e-9
                            for peer_label, peer_val in peers.items()
                        ):
                            matched += 1
                if evaluated >= 5 and matched >= 3 and matched / evaluated >= 0.9:
                    leaked_feature_columns.append(fname)

        # --- Check B: one entity's target is an exact lag-k copy of another's ---
        series_by_entity: dict[str, list[tuple[float, float]]] = {}
        for label, ts_key, v in obs:
            series_by_entity.setdefault(label, []).append((ts_key, v))
        lead_lag_pairs: list[dict[str, Any]] = []
        sorted_labels = sorted(series_by_entity.keys())
        # [kc5-blind-b operator patch, disclosed in the report] Two defects on
        # real multi-entity panels (Rossmann: 1,115 stores, unequal series
        # lengths because 180 stores have a 6-month hole):
        # (1) CRASH: `j` is bounded only by the COPIER series' length but
        #     indexes SRC's — IndexError the first time a shorter src series
        #     meets a longer copier. Guard: skip undefined alignment offsets.
        # (2) COST: sorted() re-ran inside the O(k^2) pair loop (1.24M sorts
        #     on 1,115 labels). Hoisted: one sort per label, no semantic
        #     change (equal-length pairs compare the identical positions).
        ordered_series = {label: sorted(items) for label, items in series_by_entity.items()}
        for src in sorted_labels:
            src_items = ordered_series[src]
            for copier in sorted_labels:
                if copier == src:
                    continue
                copier_items = ordered_series[copier]
                for lag in (1, 2):
                    matches = 0
                    comparable = 0
                    for i in range(len(copier_items)):
                        j = i - lag
                        if j < 0 or j >= len(src_items):
                            continue
                        cv = copier_items[i][1]
                        sv = src_items[j][1]
                        if cv == 0.0 or sv == 0.0:
                            continue
                        comparable += 1
                        if abs(cv - sv) < 1e-9:
                            matches += 1
                    if comparable >= 3 and matches >= 3 and matches / comparable >= 0.9:
                        lead_lag_pairs.append(
                            {
                                "copier": copier,
                                "source": src,
                                "lag_steps": lag,
                                "matched_steps": matches,
                            }
                        )
                        break

        return {
            "entity_count": len(labels),
            "target_column": target,
            "leaked_feature_columns": leaked_feature_columns,
            "lead_lag_series_pairs": lead_lag_pairs,
        }

    def get_field_guidance(
        self, profile: DatasetProfile
    ) -> tuple[list[FieldGuidance], list[FieldGuidance]]:
        """Match dataset columns to critical time-series guidance and what-to-ignore traps."""
        what_is_critical: list[FieldGuidance] = []
        what_to_ignore: list[FieldGuidance] = []

        col_lowers = {c.name.lower() for c in profile.columns}
        is_rossmann = "open" in col_lowers and ("sales" in col_lowers or "store" in col_lowers or "promo" in col_lowers)

        for tpl in FIELD_GUIDANCE_TEMPLATES["critical"]:
            pattern = re.compile(tpl["field_pattern"], re.IGNORECASE)
            # Round 5 (P1-7): canonical spellings participate in guidance matching too.
            matched = [col.name for col in profile.columns if _regex_search_any(pattern, col.name)]
            if "timestamp" in tpl["field_pattern"]:
                for t_col in self._find_temporal_columns(profile):
                    if t_col not in matched:
                        matched.append(t_col)
            if "series_id" in tpl["field_pattern"]:
                for e_col in self._find_entity_columns(profile):
                    if e_col not in matched:
                        matched.append(e_col)
            if "promo" in tpl["field_pattern"]:
                for col in profile.columns:
                    if _regex_search_any(_KNOWN_FUTURE_COVARIATE_REGEX, col.name) and col.name not in matched:
                        matched.append(col.name)
                    elif is_rossmann and col.name.lower() == "open" and col.name not in matched:
                        matched.append(col.name)
            if matched:
                what_is_critical.append(
                    FieldGuidance(
                        field_pattern=tpl["field_pattern"],
                        matched_columns=matched,
                        criticality=tpl["criticality"],
                        reason=tpl["reason"],
                        handling_instruction=tpl["handling_instruction"],
                        pitfalls=list(tpl["pitfalls"]),
                    )
                )

        if not what_is_critical and profile.columns:
            # NO-FABRICATION INVARIANT (P0-2, real-data round): never list
            # columns that the pattern did not actually match. The old fallback
            # claimed the first 3 columns matched (timestamp|entity_id|...)
            # which fabricated matches on anonymous col_N schemas.
            what_is_critical.append(
                FieldGuidance(
                    field_pattern="(timestamp|entity_id|target_series)",
                    matched_columns=[],
                    criticality=CriticalityLevel.MANDATORY,
                    reason="Primary temporal index, panel series key, and target sequence.",
                    handling_instruction=(
                        "Identify the timestamp index, entity key, and target series, then sort "
                        "chronologically per entity, reindex missing timestamps, and guard all "
                        "lag/rolling operations against forecast-horizon lookahead."
                    ),
                    pitfalls=["Computing ungrouped lags or using random K-Fold splits."],
                )
            )

        for tpl in FIELD_GUIDANCE_TEMPLATES["ignore"]:
            pattern = re.compile(tpl["field_pattern"], re.IGNORECASE)
            matched = [col.name for col in profile.columns if _regex_search_any(pattern, col.name)]
            if matched:
                what_to_ignore.append(
                    FieldGuidance(
                        field_pattern=tpl["field_pattern"],
                        matched_columns=matched,
                        criticality=tpl["criticality"],
                        reason=tpl["reason"],
                        handling_instruction=tpl["handling_instruction"],
                        pitfalls=list(tpl["pitfalls"]),
                    )
                )

        unlagged_concurrent = [
            col.name
            for col in profile.columns
            if _regex_search_any(_HISTORICAL_COVARIATE_REGEX, col.name)
            and not (is_rossmann and col.name.lower() == "open")
            and not _regex_search_any(_LAGGED_NAME_REGEX, col.name)
        ]
        if unlagged_concurrent:
            what_to_ignore.append(
                FieldGuidance(
                    field_pattern="unlagged_concurrent_exogenous_covariates",
                    matched_columns=unlagged_concurrent,
                    criticality=CriticalityLevel.IGNORE_OR_DROP,
                    reason=(
                        "Unlagged concurrent exogenous variables (`X_{t+h}` such as Rossmann `Customers`, "
                        "concurrent weather, or intraday volume) are NOT known at forecast origin `t` "
                        "over a multi-step forecast horizon `H` (lookahead leakage!)."
                    ),
                    handling_instruction=(
                        "Drop raw unlagged concurrent values from the direct multi-step prediction matrix "
                        "and replace them with horizon-shifted versions (`X_{t-H}`, `rolling_mean(X_{t-H})`)."
                    ),
                    pitfalls=[
                        "Passing realized future temperature, volume, or Rossmann `Customers` at t+H as if known at t.",
                    ],
                )
            )

        constant_cols = [
            col.name
            for col in profile.columns
            if profile.row_count > 1
            and col.unique_count == 1
            and col.null_ratio == 0.0
            and not _regex_search_any(_ENTITY_COL_REGEX, col.name)
        ]
        if constant_cols:
            what_to_ignore.append(
                FieldGuidance(
                    field_pattern="static_constant_columns_across_time",
                    matched_columns=constant_cols,
                    criticality=CriticalityLevel.IGNORE_OR_DROP,
                    reason="Static zero-variance constant across the observed temporal window.",
                    handling_instruction="Drop zero-variance constant columns prior to model training.",
                    pitfalls=["Retaining dead constant telemetry channels that add noise or split overhead."],
                )
            )

        if not what_to_ignore:
            what_to_ignore.append(
                FieldGuidance(
                    field_pattern="(unlagged_concurrent_covariates|row_id|post_horizon_actuals)",
                    matched_columns=[],
                    criticality=CriticalityLevel.IGNORE_OR_DROP,
                    reason=(
                        "Any unlagged exogenous covariate unknown at forecast origin t, arbitrary row "
                        "shuffle indices, and post-horizon realized actuals cause severe lookahead bias."
                    ),
                    handling_instruction=(
                        "Verify every feature in X_t is strictly measurable at or before forecast cutoff t."
                    ),
                    pitfalls=[
                        "Using centered rolling windows (`center=True`) or full-sample target scaling.",
                    ],
                )
            )

        return what_is_critical, what_to_ignore

    def get_analysis_angles(
        self, profile: DatasetProfile, sub_domain: str
    ) -> list[AnalysisAngle]:
        """Return 6+ prioritized time-series analysis angles tailored to the dataset and sub-domain."""
        angles = [angle.model_copy(deep=True) for angle in ANALYSIS_ANGLES_LIBRARY]

        if sub_domain == "demand_and_hierarchical_forecasting":
            angles.append(
                AnalysisAngle(
                    angle_id="TS_07_HIERARCHICAL_RECONCILIATION_AND_ELASTICITY",
                    title="Hierarchical Coherence (Bottom-Up / MinT) & Price-Promo Elasticity Analysis",
                    business_question=(
                        "Do bottom-level SKU/store forecasts add up coherently to category/region totals, "
                        "and how do promotional discounts and SNAP/payday events shift demand across time?"
                    ),
                    methodology=(
                        "Estimate price elasticity (`d log(Q) / d log(P)`) using relative price ratios "
                        "(`sell_price / rolling_max_price`), quantify promotional cannibalization and "
                        "post-promo dip, and benchmark Minimum Trace (MinT), OLS, and WLS reconciliation "
                        "against bottom-up (FPP3 examples: MinT best in one, OLS best in another - do not "
                        "assume MinT wins)."
                    ),
                    statistical_or_domain_checks=[
                        "Aggregation coherence check across hierarchy levels (Total == Sum(States) == Sum(Stores))",
                        "Relative price ratio & promo impulse-response lift check",
                        "Out-of-stock censorship vs true zero-demand separation check",
                    ],
                    key_metrics=[
                        "wrmsse",
                        "hierarchical_coherence_gap",
                        "promo_lift_elasticity",
                    ],
                    priority=2,
                )
            )
        elif sub_domain == "telemetry_iot_and_anomaly_detection":
            angles.append(
                AnalysisAngle(
                    angle_id="TS_07_SENSOR_DRIFT_AND_MULTIVARIATE_RESIDUALS",
                    title="Sensor Flatline/Drift Forensics & Multivariate Residual Anomaly Scoring",
                    business_question=(
                        "Which anomalies represent physical equipment faults versus dead-sensor flatlines "
                        "or calibration drift across correlated telemetry channels?"
                    ),
                    methodology=(
                        "Detect zero-variance flatline runs (`rolling_std == 0`), score cross-sensor "
                        "Mahalanobis / PCA reconstruction error on STL residuals, and apply causal hysteresis "
                        "thresholds to suppress false alarm storms."
                    ),
                    statistical_or_domain_checks=[
                        "Zero-variance sensor freeze / dropout duration test",
                        "Cross-channel correlation stability and PCA residual reconstruction error",
                        "Sequence-aware affiliation F1 and alert lead-time before failure event",
                    ],
                    key_metrics=[
                        "flatline_dropout_ratio",
                        "anomaly_affiliation_f1",
                        "median_lead_time_to_fault",
                    ],
                    priority=1,
                )
            )
        else:
            angles.append(
                AnalysisAngle(
                    angle_id="TS_07_VOLATILITY_CLUSTERING_AND_COINTEGRATION",
                    title="Conditional Volatility Clustering (ARCH/GARCH) & Cross-Asset Cointegration",
                    business_question=(
                        "Does return volatility cluster across regimes, and do cointegrated equilibrium "
                        "relationships exist across non-stationary series?"
                    ),
                    methodology=(
                        "Fit GARCH(1,1) / realized volatility estimators on log-returns, run Engle-Granger "
                        "and Johansen cointegration tests on I(1) levels, and verify purged walk-forward "
                        "Information Coefficient (IC) and Sharpe ratio stability."
                    ),
                    statistical_or_domain_checks=[
                        "Engle's ARCH LM test on squared log-returns",
                        "Engle-Granger / Johansen cointegration eigenvalue trace test",
                        "Purged and embargoed walk-forward Information Coefficient (Rank IC) t-statistic",
                    ],
                    key_metrics=[
                        "realized_volatility_qlike",
                        "rank_ic",
                        "out_of_sample_sharpe",
                    ],
                    priority=1,
                )
            )

        return sorted(angles, key=lambda a: a.priority)

    def get_quality_gates(self, sub_domain: str) -> list[QualityGate]:
        """Return mandatory time-series quality gates."""
        return [gate.model_copy(deep=True) for gate in QUALITY_GATES_LIBRARY]

    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        """Evaluate all time-series quality gates against DatasetProfile and sample_rows."""
        results: list[GateCheckResult] = []
        rows = sample_rows or []
        # Round 5 (P1-8/P1-9): resolve the effective timestamp axis first — composite
        # date-part schemas (Beijing PM2.5 year/month/day/hour) get a composed
        # timestamp column attached to (copies of) the rows before any grid audit.
        axis_cols, composite_parts, rows = self._resolve_timestamp_axis(profile, rows)
        axis_display_cols = composite_parts if composite_parts else (axis_cols[:1] if axis_cols else [])
        wide_grid_audit = self._audit_wide_day_grid(profile, rows)
        forecast_horizon = self._detect_forecast_horizon(profile, rows)
        cv_plan = self._build_cv_plan(profile, forecast_horizon) if forecast_horizon else None

        # Gate 1: Primary Timestamp Index Presence
        temporal_cols = self._find_temporal_columns(profile)
        if temporal_cols:
            gate1_details = f"Valid temporal index column(s) detected: {', '.join(temporal_cols[:5])}."
            if composite_parts:
                gate1_details += (
                    f" Composite date-part axis ({', '.join(composite_parts)}) detected and composed "
                    "into a single reconstructed timestamp axis for chronological/grid auditing."
                )
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_01_TIMESTAMP_INDEX",
                    passed=True,
                    severity="blocker",
                    details=gate1_details,
                    affected_columns=temporal_cols[:5],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_01_TIMESTAMP_INDEX",
                    passed=False,
                    severity="blocker",
                    details=(
                        "BLOCKER: No timestamp, date, or temporal index column detected in dataset profile. "
                        "Time-series analysis cannot establish causal ordering without a temporal index."
                    ),
                    affected_columns=[],
                )
            )

        # Gate 2: Duplicate (Entity, Timestamp) & Monotonic Chronological Ordering
        entity_cols = self._find_entity_columns(profile)
        if not temporal_cols:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES",
                    passed=False,
                    severity="blocker",
                    details="Cannot verify chronological ordering or duplicate timestamps because no timestamp column exists.",
                    affected_columns=[],
                )
            )
        elif wide_grid_audit is not None:
            # Wide d_1..d_k day grid: audit the calendar axis itself instead of auto-passing (T1).
            axis_issues: list[str] = []
            if wide_grid_audit["duplicate_day_indices"]:
                axis_issues.append(
                    f"duplicate day indices {wide_grid_audit['duplicate_day_indices']} "
                    f"(two day-cell columns map to the same calendar day)"
                )
            if wide_grid_audit["missing_day_column_indices"]:
                axis_issues.append(
                    f"non-contiguous calendar axis: day column(s) for index "
                    f"{wide_grid_audit['missing_day_column_indices']} are absent from the schema"
                )
            if axis_issues:
                results.append(
                    GateCheckResult(
                        gate_id="TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES",
                        passed=False,
                        severity="blocker",
                        details=(
                            f"Wide day grid d_{wide_grid_audit['day_index_min']}..d_{wide_grid_audit['day_index_max']} "
                            "has a broken calendar axis: " + "; ".join(axis_issues)
                            + ". Rebuild the day-cell columns as strictly contiguous integer indices d_1..d_k "
                            "with one column per day before computing any lags or rolling windows."
                        ),
                        affected_columns=wide_grid_audit["day_columns"][:6] + entity_cols,
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES",
                        passed=True,
                        severity="blocker",
                        details=(
                            f"Wide day grid verified: {wide_grid_audit['day_column_count']} day columns "
                            f"d_{wide_grid_audit['day_index_min']}..d_{wide_grid_audit['day_index_max']} form contiguous "
                            f"integer indices with no duplicate day columns across {wide_grid_audit['entity_count']} "
                            "entity row(s). Enforce `df.sort_values([entity_id])` and deduplication in the execution pipeline."
                        ),
                        affected_columns=wide_grid_audit["day_columns"][:3] + entity_cols,
                    )
                )
        elif not rows:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES",
                    passed=True,
                    severity="blocker",
                    details=(
                        "Timestamp index present but no sample rows to verify ordering. "
                        "Enforce `df.sort_values([entity_id, timestamp])` and deduplication in execution pipeline."
                    ),
                    affected_columns=temporal_cols[:3] + entity_cols,
                )
            )
        else:
            primary_ts = axis_cols[0]
            seen_keys: set[tuple[Any, ...]] = set()
            duplicate_keys: list[str] = []
            unsorted_entities: list[str] = []
            last_ts_by_entity: dict[tuple[Any, ...], tuple[int, Any]] = {}

            for row in rows:
                if not isinstance(row, dict):
                    continue
                ts_val = row.get(primary_ts)
                if ts_val is None or str(ts_val).strip() == "":
                    continue
                entity_key = tuple(row.get(ec) for ec in entity_cols) if entity_cols else ("__univariate__",)
                full_key = (*entity_key, str(ts_val).strip())
                if full_key in seen_keys:
                    duplicate_keys.append(f"{entity_key} @ {ts_val}")
                else:
                    seen_keys.add(full_key)

                parsed_ts = _parse_sortable_timestamp(ts_val)
                if parsed_ts[0] == 0:
                    continue
                prev_ts = last_ts_by_entity.get(entity_key)
                if prev_ts is not None and parsed_ts[0] == prev_ts[0] and parsed_ts[1] < prev_ts[1]:
                    entity_label = "/".join(str(x) for x in entity_key)
                    if entity_label not in unsorted_entities:
                        unsorted_entities.append(entity_label)
                last_ts_by_entity[entity_key] = parsed_ts

            if duplicate_keys or unsorted_entities:
                issues: list[str] = []
                if duplicate_keys:
                    issues.append(
                        f"Found {len(duplicate_keys)} duplicate (entity, timestamp) key(s) (e.g. {duplicate_keys[0]})"
                    )
                    if not entity_cols:
                        issues.append(
                            "no series/entity identifier column was detected, so duplicate timestamps most likely indicate "
                            "multiple unlabeled series concatenated together; add a `series_id`/entity column before "
                            "computing grouped lags"
                        )
                if unsorted_entities:
                    issues.append(
                        f"Detected unsorted/out-of-order timestamps in series: {', '.join(unsorted_entities[:3])}"
                    )
                results.append(
                    GateCheckResult(
                        gate_id="TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES",
                        passed=False,
                        severity="blocker",
                        details="; ".join(issues) + ". Must deduplicate and sort chronologically before `.shift()`/`.rolling()`.",
                        affected_columns=[primary_ts, *entity_cols],
                    )
                )
            else:
                details_02 = f"Verified {len(rows)} sample rows: strictly monotonic timestamps and zero duplicate keys."
                if composite_parts:
                    details_02 += (
                        f" Timestamps were reconstructed by composing the ({', '.join(composite_parts)}) "
                        "date-part columns into a single axis."
                    )
                results.append(
                    GateCheckResult(
                        gate_id="TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES",
                        passed=True,
                        severity="blocker",
                        details=details_02,
                        affected_columns=[primary_ts, *entity_cols],
                    )
                )

        # Gate 3: Lookahead Leakage & Random K-Fold Prohibition
        leaked_cols = [col.name for col in profile.columns if _regex_search_any(_LEAKAGE_COL_REGEX, col.name)]
        cv_strategy = str(profile.metadata.get("cv_strategy", profile.metadata.get("validation_strategy", ""))).lower()
        shuffle_flag = bool(profile.metadata.get("shuffle", False))
        bad_cv = shuffle_flag or any(
            bad_tok in cv_strategy
            for bad_tok in ("random", "kfold", "k-fold", "stratified")
            if "time" not in cv_strategy and "walk" not in cv_strategy and "purged" not in cv_strategy
        )
        # Round 7 (P1.6 ts): free-text agent report / CV-plan metadata implying a random
        # split is vetoed too - but only on timestamped panels (forecasting context).
        report_split_phrase = self._detect_random_split_text(profile) if temporal_cols else None

        if leaked_cols or bad_cv or report_split_phrase is not None:
            reasons: list[str] = []
            if leaked_cols:
                reasons.append(f"Lookahead leakage columns detected: {', '.join(leaked_cols)}")
            if bad_cv:
                reasons.append(
                    f"Prohibited non-temporal validation/shuffle configuration detected (cv_strategy='{cv_strategy}', shuffle={shuffle_flag})"
                )
            if report_split_phrase is not None:
                reasons.append(
                    "Agent report/CV-plan metadata implies a RANDOM split on a timestamped panel "
                    f"(matched '{report_split_phrase}'); a random split on a temporal axis leaks the future into training"
                )
            plan_suffix = ""
            if cv_plan is not None:
                plan_suffix = (
                    f" Corrective walk-forward plan: {cv_plan['n_origins']} {cv_plan['scheme']}-window origins, "
                    f"test window = H = {cv_plan['horizon_steps']} step(s), purge = {cv_plan['purge_steps']} step(s) "
                    f"(drop train rows whose label window overlaps the test block), embargo >= {cv_plan['embargo_steps']} "
                    f"step(s) after each test block; assert {cv_plan['boundary_assertion']}. "
                    f"{cv_plan['adversarial_validation_check']}."
                )
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD",
                    passed=False,
                    severity="blocker",
                    details="; ".join(reasons) + ". Enforce strict walk-forward temporal cross-validation." + plan_suffix,
                    affected_columns=leaked_cols,
                )
            )
        else:
            pass_details = "No explicit post-horizon leakage columns or random K-Fold split metadata detected."
            if cv_plan is not None:
                pass_details += (
                    f" Recommended walk-forward plan: {cv_plan['n_origins']} {cv_plan['scheme']}-window origins, "
                    f"test window = H = {cv_plan['horizon_steps']} step(s), purge = {cv_plan['purge_steps']}, "
                    f"embargo >= {cv_plan['embargo_steps']} step(s); assert {cv_plan['boundary_assertion']}. "
                    f"{cv_plan['adversarial_validation_check']}."
                )
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD",
                    passed=True,
                    severity="blocker",
                    details=pass_details,
                    affected_columns=[],
                )
            )

        # Gate 4: Zero-Inflation / Intermittent Series MAPE Division-by-Zero Gate
        target_cols = self._find_target_columns(profile)
        zero_target_cols: list[str] = []
        for t_name in target_cols:
            col_schema = profile.get_column(t_name)
            candidates: list[Any] = []
            if col_schema and col_schema.sample_values:
                candidates.extend(col_schema.sample_values)
            for r in rows:
                if isinstance(r, dict) and t_name in r:
                    candidates.append(r[t_name])
            for val in candidates:
                fval = _clean_number(val)
                if fval is not None and fval <= 0.0:
                    zero_target_cols.append(t_name)
                    break

        requested_metric = str(profile.metadata.get("metric", profile.metadata.get("eval_metric", ""))).lower()
        if zero_target_cols or requested_metric == "mape":
            details_msg = (
                f"Target series ({', '.join((zero_target_cols or target_cols)[:5])}) contains zero/non-positive values "
                "or requests MAPE. Standard MAPE divides by zero (`|y - y_hat| / |y| -> inf`)! "
                "Use WAPE (zero-safe: sum(|y - y_hat|) / sum(|y|), undefined only when every actual is zero), "
                "MASE, or RMSSE (both undefined when the in-sample naive scale is 0 on a constant window - "
                "flag/skip those series, never feed inf/NaN into aggregates), or MAAPE "
                "(Kim & Kim 2016: mean of arctan(|y - y_hat| / |y|) - bounded in [0, pi/2] and "
                "zero-division-proof), and consider Tweedie (`p=1.1..1.5`) "
                "or Croston/Poisson objectives."
            )
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_04_ZERO_INFLATION_MAPE_TRAP",
                    passed=False,
                    severity="warning",
                    details=details_msg,
                    affected_columns=(zero_target_cols or target_cols)[:5],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_04_ZERO_INFLATION_MAPE_TRAP",
                    passed=True,
                    severity="warning",
                    details="No zero-inflation MAPE division-by-zero trap detected in target sample values.",
                    affected_columns=target_cols[:5],
                )
            )

        # Gate 5: Exogenous Covariate Horizon Availability Audit Gate
        col_lowers = {c.name.lower() for c in profile.columns}
        is_rossmann = "open" in col_lowers and ("sales" in col_lowers or "store" in col_lowers or "promo" in col_lowers)
        unlagged_hist_cols = [
            col.name
            for col in profile.columns
            if _regex_search_any(_HISTORICAL_COVARIATE_REGEX, col.name)
            and not (is_rossmann and col.name.lower() == "open")
            and not _regex_search_any(_LAGGED_NAME_REGEX, col.name)
        ]
        known_future_cols = [
            col.name for col in profile.columns if _regex_search_any(_KNOWN_FUTURE_COVARIATE_REGEX, col.name)
        ]

        if unlagged_hist_cols:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Concurrent observed covariates detected without explicit horizon lag: {', '.join(unlagged_hist_cols)}. "
                        "Unlike known-in-advance covariates "
                        f"({', '.join(known_future_cols) if known_future_cols else 'calendar/promo'}), "
                        "these must be shifted by at least forecast horizon H (`shift(H)`) to prevent lookahead leakage."
                    ),
                    affected_columns=unlagged_hist_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY",
                    passed=True,
                    severity="warning",
                    details=(
                        "All exogenous covariates are either known-in-advance calendar/promo features "
                        "or explicitly lagged historical features."
                    ),
                    affected_columns=known_future_cols,
                )
            )

        # Gate 6: Temporal Grid Regularity & Missing Period Completeness
        grid_stats = self._audit_temporal_grid_steps(
            axis_cols, entity_cols, rows, sampling_stride=self._declared_sampling_stride(profile)
        )
        grid_evidence = (
            {
                "median_step_seconds": grid_stats["median_step_seconds"],
                "sampling_stride": grid_stats["sampling_stride"],
                "underlying_median_step_seconds": grid_stats["underlying_median_step_seconds"],
                "irregular_gap_intervals": grid_stats["irregular_gap_intervals"],
                "estimated_missing_grid_steps": grid_stats["estimated_missing_grid_steps"],
                "structural_non_trading_gaps_exempted": grid_stats["structural_non_trading_gaps_exempted"],
                "exempted_missing_grid_steps": grid_stats["exempted_missing_grid_steps"],
                "inferred_frequency": grid_stats["inferred_frequency"],
                "observed_steps": grid_stats["observed_steps"],
                "entity_series_count": grid_stats["entity_series_count"],
            }
            if grid_stats is not None
            else None
        )
        if wide_grid_audit is not None:
            # Wide d_1..d_k day grid: audit cell completeness instead of skipping (T1).
            if (
                wide_grid_audit["missing_cell_count"] > 0
                or wide_grid_audit["misaligned_entity_count"] > 0
            ):
                cell_issues: list[str] = []
                if wide_grid_audit["missing_cell_count"] > 0:
                    cell_issues.append(
                        f"{wide_grid_audit['missing_cell_count']} missing day cell(s) "
                        f"in column(s) {wide_grid_audit['missing_cell_columns']}"
                    )
                if wide_grid_audit["misaligned_entity_count"] > 0:
                    cell_issues.append(
                        f"{wide_grid_audit['misaligned_entity_count']} entity row(s) whose observed day range "
                        "is misaligned with the panel grid (series births/deaths or boundary gaps), "
                        f"e.g. {wide_grid_audit['misaligned_entities']}"
                    )
                results.append(
                    GateCheckResult(
                        gate_id="TS_GATE_06_TEMPORAL_GRID_COMPLETENESS",
                        passed=False,
                        severity="warning",
                        details=(
                            f"Wide day grid d_{wide_grid_audit['day_index_min']}..d_{wide_grid_audit['day_index_max']} is "
                            "INCOMPLETE: " + "; ".join(cell_issues)
                            + ". Missing day cells are absent (entity, day) observations: they break lag/rolling "
                            "alignment exactly like missing rows on a long grid. Reindex every entity onto the complete "
                            "day range and impute causally (LOCF) with an explicit gap indicator."
                        ),
                        affected_columns=wide_grid_audit["missing_cell_columns"][:5] or wide_grid_audit["day_columns"][:3],
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="TS_GATE_06_TEMPORAL_GRID_COMPLETENESS",
                        passed=True,
                        severity="warning",
                        details=(
                            f"Wide day grid is complete: {wide_grid_audit['day_column_count']} contiguous day columns "
                            f"d_{wide_grid_audit['day_index_min']}..d_{wide_grid_audit['day_index_max']} with zero missing "
                            f"cells across {wide_grid_audit['entity_count']} entity row(s)."
                        ),
                        affected_columns=wide_grid_audit["day_columns"][:3],
                    )
                )
        elif grid_stats is None:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_06_TEMPORAL_GRID_COMPLETENESS",
                    passed=True,
                    severity="warning",
                    details=(
                        "Temporal grid regularity check skipped (no parseable long-format timestamps; "
                        "wide day-indexed grid or single-observation series). Enforce a complete frequency "
                        "grid in the execution pipeline."
                    ),
                    affected_columns=axis_display_cols[:3],
                )
            )
        elif grid_stats["irregular_gap_intervals"] > 0 or grid_stats["estimated_missing_grid_steps"] > 0:
            exempt_clause = ""
            if grid_stats["structural_non_trading_gaps_exempted"] > 0:
                exempt_clause = (
                    f" {grid_stats['structural_non_trading_gaps_exempted']} pure-weekend/non-trading gap "
                    f"interval(s) (~{grid_stats['exempted_missing_grid_steps']} steps) were exempted as "
                    "structural business-day series skips; the flagged intervals are weekday closures "
                    "(exchange holidays) — grid on the trading (business-day) calendar rather than "
                    "fabricating calendar-day bars."
                )
            regrid_clause = (
                "reindex onto a complete regular frequency grid per entity "
                "(business-day frequency for trading-calendar series)."
            )
            if composite_parts:
                regrid_clause = (
                    f"timestamps were reconstructed from the ({', '.join(composite_parts)}) date parts; "
                    + regrid_clause
                )
            if grid_stats["sampling_stride"] > 1:
                regrid_clause += (
                    f" Findings rows were decimated by the orchestrator (systematic stride "
                    f"{grid_stats['sampling_stride']}); gaps shorter than the stride are invisible in "
                    "this sample."
                )
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_06_TEMPORAL_GRID_COMPLETENESS",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Temporal grid is IRREGULAR: {grid_stats['irregular_gap_intervals']} gap interval(s) exceed "
                        f"1.5x the median sampling step of {grid_stats['median_step_seconds']}s "
                        f"(~{grid_stats['estimated_missing_grid_steps']} missing grid step(s) missing from the row set)."
                        + exempt_clause
                        + " Implicit missing periods corrupt `.shift(k)` lag semantics and rolling-window alignment; "
                        + regrid_clause
                    ),
                    affected_columns=[*axis_display_cols[:1], *entity_cols[:2]],
                    evidence=grid_evidence,
                )
            )
        else:
            regular_details = (
                f"Temporal grid is regular: {grid_stats['observed_steps']} consecutive step(s) at a stable "
                f"median interval of {grid_stats['median_step_seconds']}s across "
                f"{grid_stats['entity_series_count']} entity series with no missing period gaps."
            )
            if grid_stats["inferred_frequency"]:
                regular_details += f" Inferred sampling frequency: {grid_stats['inferred_frequency']}."
            if grid_stats["structural_non_trading_gaps_exempted"] > 0:
                regular_details += (
                    f" {grid_stats['structural_non_trading_gaps_exempted']} structural non-trading-day "
                    f"(weekend) gap interval(s) were exempted — grid on the business-day calendar."
                )
            if composite_parts:
                regular_details += (
                    f" Timestamps were reconstructed by composing the ({', '.join(composite_parts)}) date parts."
                )
            if grid_stats["sampling_stride"] > 1:
                regular_details += (
                    f" Findings rows were decimated by the orchestrator (systematic stride "
                    f"{grid_stats['sampling_stride']}): sampled median step {grid_stats['median_step_seconds']}s "
                    f"= stride x {grid_stats['underlying_median_step_seconds']}s underlying; gaps shorter "
                    "than the stride are invisible in this sample."
                )
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_06_TEMPORAL_GRID_COMPLETENESS",
                    passed=True,
                    severity="warning",
                    details=regular_details,
                    affected_columns=[*axis_display_cols[:1], *entity_cols[:2]],
                    evidence=grid_evidence,
                )
            )

        # Gate 7: Probabilistic (Quantile) Forecast Evaluation Mandate (T3)
        quant_forecasts = self._detect_quantile_forecasts(profile)
        requested_metric_raw = str(
            profile.metadata.get("metric", profile.metadata.get("eval_metric", ""))
        ).lower()
        metric_tokens = set(re.split(r"[^a-z0-9]+", requested_metric_raw)) if requested_metric_raw else set()
        quantile_aware = bool(metric_tokens & _PROBABILISTIC_METRIC_TOKENS)
        if quant_forecasts is not None and not quantile_aware:
            quant_cols = quant_forecasts["level_columns"] + quant_forecasts["interval_columns"]
            level_note = (
                f"{len(quant_forecasts['level_columns'])} quantile column(s)"
                if quant_forecasts["level_columns"]
                else "no explicit level columns"
            )
            interval_note = (
                f" and {len(quant_forecasts['interval_columns'])} interval bound column(s)"
                if quant_forecasts["interval_columns"]
                else ""
            )
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_07_PROBABILISTIC_EVALUATION",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Probabilistic forecast outputs detected ({level_note}{interval_note}: "
                        f"{', '.join(quant_cols[:9])}), but the declared evaluation metric "
                        f"'{requested_metric_raw or 'unspecified (defaults to point metrics)'}' is NOT quantile-aware. "
                        f"MANDATE: evaluate with pinball (quantile) loss per level over the M5-Uncertainty 9-quantile "
                        f"grid ({_M5_QUANTILE_GRID_TEXT}), aggregate with WIS / Winkler interval score, check empirical "
                        "coverage against nominal, and benchmark against naive quantiles (quantile score at p=0.5 "
                        "equals MAE). Never judge prediction intervals with point metrics (RMSE/MAPE). Zero-inflation "
                        "caveat: on sparse/intermittent series most lower quantiles are structurally 0 - score them "
                        "with pinball anyway and weight by dollar volume (WSPL), do not drop them. "
                        "Benchmark honesty: beating naive quantiles is a LOW bar (M5: only 7.5% of 2,666 teams beat "
                        "the best statistical benchmark; ETS/ARIMA quantiles are the practical bar) - report skill "
                        "scores with bootstrap CIs over multiple horizons (fev-bench/GIFT-Eval practice)."
                    ),
                    affected_columns=quant_cols[:9],
                )
            )
        elif quant_forecasts is not None and quantile_aware:
            quant_cols = quant_forecasts["level_columns"] + quant_forecasts["interval_columns"]
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_07_PROBABILISTIC_EVALUATION",
                    passed=True,
                    severity="warning",
                    details=(
                        f"Quantile-aware evaluation configured (metric='{requested_metric_raw}'): score every level "
                        "with pinball (quantile) loss, aggregate via WIS / Winkler interval score, verify empirical "
                        "coverage calibration, and benchmark against naive quantiles. Beating naive is a LOW bar "
                        "(M5: only 7.5% of 2,666 teams beat the best statistical benchmark) - also benchmark "
                        "ETS/ARIMA and report skill scores with bootstrap CIs over multiple horizons "
                        "(fev-bench/GIFT-Eval practice)."
                    ),
                    affected_columns=quant_cols[:9],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_07_PROBABILISTIC_EVALUATION",
                    passed=True,
                    severity="warning",
                    details=(
                        "No quantile/interval forecast columns or uncertainty metadata detected; point-forecast "
                        "metrics (WAPE/MASE/RMSSE) are appropriate. If probabilistic forecasts are planned, emit the "
                        f"M5-Uncertainty 9-quantile grid ({_M5_QUANTILE_GRID_TEXT}) and score it with pinball loss "
                        "+ WIS/interval score instead of point metrics."
                    ),
                    affected_columns=[],
                )
            )

        # Gate 8: Hierarchical Coherence & Cross-Series Lead-Lag Leakage (T2)
        coherence = self._audit_hierarchical_coherence(profile, rows, temporal_cols=axis_cols)
        cross_leak = self._audit_cross_series_leakage(profile, rows, temporal_cols=axis_cols)
        coherence_bad = coherence is not None and (
            coherence["incoherent_timestamp_count"] > 0
            or coherence["conflicting_total_timestamp_count"] > 0
        )
        leaked_cols = cross_leak["leaked_feature_columns"] if cross_leak else []
        lead_lag_pairs = cross_leak["lead_lag_series_pairs"] if cross_leak else []
        # Round 7 (L04 F12): on a multi-series panel with shared observation dates, a
        # by-series train/test split is temporal-overlap leakage - append the note.
        panel_shared_dates = self._panel_shared_date_context(profile, rows, entity_cols, axis_cols)
        panel_split_note = f" Note: {_CROSS_SERIES_SPLIT_NOTE}." if panel_shared_dates else ""

        if coherence_bad or leaked_cols or lead_lag_pairs:
            gate8_reasons: list[str] = []
            gate8_affected: list[str] = []
            if coherence_bad:
                if coherence["conflicting_total_timestamp_count"] > 0:
                    gate8_reasons.append(
                        f"conflicting {coherence['total_column'] or 'aggregate'} values within the same timestamp on "
                        f"{coherence['conflicting_total_timestamp_count']} timestamp(s)"
                    )
                if coherence["incoherent_timestamp_count"] > 0:
                    example = coherence["examples"][0] if coherence["examples"] else "n/a"
                    gate8_reasons.append(
                        f"hierarchical incoherence: {coherence['total_column'] or 'parent aggregate'} != sum(children) "
                        f"on {coherence['incoherent_timestamp_count']} of {coherence['checked_timestamp_count']} checked "
                        f"timestamp(s) (e.g. {example})"
                    )
                if coherence["total_column"]:
                    gate8_affected.append(coherence["total_column"])
                gate8_affected.extend(coherence["hierarchy_columns"][:4])
            if leaked_cols:
                gate8_reasons.append(
                    f"cross-series duplication: feature column(s) {', '.join(leaked_cols)} mirror another series' "
                    f"`{cross_leak['target_column']}` at the same timestamp on >=90% of evaluated rows "
                    "(ungrouped merge/shift bug)"
                )
                gate8_affected.extend(leaked_cols)
            if lead_lag_pairs:
                pair_notes = "; ".join(
                    f"series `{p['copier']}` exactly replicates `{p['source']}` shifted by {p['lag_steps']} step(s) "
                    f"({p['matched_steps']} matched observations)"
                    for p in lead_lag_pairs[:3]
                )
                gate8_reasons.append(f"cross-series lead-lag leakage risk: {pair_notes}")
                if cross_leak and cross_leak["target_column"] not in gate8_affected:
                    gate8_affected.append(cross_leak["target_column"])
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE",
                    passed=False,
                    severity="warning",
                    details=(
                        "; ".join(gate8_reasons)
                        + ". Repair the aggregation ETL so Total == sum(children) per timestamp before any "
                        "modeling, reconcile forecasts by benchmarking OLS/WLS/MinT (shrinkage) against "
                        "bottom-up (FPP3 examples: MinT best in one, OLS best in another - do not assume MinT "
                        "wins) instead of biased pure top-down, drop cross-series duplicated features from "
                        "ungrouped merges, and group every shift/merge by entity."
                        + panel_split_note
                    ),
                    affected_columns=gate8_affected,
                )
            )
        elif coherence is not None and coherence["mode"] == "bottom_level_only":
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE",
                    passed=True,
                    severity="warning",
                    details=(
                        f"Bottom-level hierarchy columns detected ({', '.join(coherence['hierarchy_columns'][:5])}) "
                        "but no Total/aggregate rows are shipped to verify coherence against. Treat data as "
                        "bottom-level, build aggregates yourself, and reconcile forecasts by benchmarking "
                        "OLS/WLS/MinT against bottom-up (do not assume MinT wins); "
                        "no cross-series duplication or lead-lag copies detected."
                        + panel_split_note
                    ),
                    affected_columns=coherence["hierarchy_columns"][:5],
                )
            )
        elif coherence is not None and coherence["checked_timestamp_count"] > 0:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE",
                    passed=True,
                    severity="warning",
                    details=(
                        f"Hierarchical coherence verified: {coherence['total_column'] or 'parent aggregate'} == "
                        f"sum(children) on all {coherence['checked_timestamp_count']} checked timestamp(s); no "
                        "cross-series duplication or lead-lag copies detected across "
                        f"{cross_leak['entity_count'] if cross_leak else 'the'} series."
                        + panel_split_note
                    ),
                    affected_columns=([coherence["total_column"]] if coherence["total_column"] else [])
                    + coherence["hierarchy_columns"][:4],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE",
                    passed=True,
                    severity="warning",
                    details=(
                        "No hierarchical Total/parent columns detected and no cross-series duplication: panel is "
                        "treated as a flat series set (MinT reconciliation not applicable)."
                        + panel_split_note
                    ),
                    affected_columns=[],
                )
            )

        # Gate 9: LLM / foundation-model forecaster burden of proof (Wave 0, Item 3).
        # Tan et al. (NeurIPS 2024, "Are Language Models Actually Useful for Time
        # Series Forecasting?") removed the LLM component in 26 of 26 evaluated cases
        # and accuracy IMPROVED (~12,000x fewer parameters, ~1,400x faster training):
        # an LLM-architecture forecaster starts BELOW simple baselines until shown
        # otherwise. The gate demands declared baseline-skill evidence; it never bans
        # the model family, and classical forecasters (ETS/ARIMA/LightGBM) are exempt.
        fm_forecast_ctx = self._detect_fm_forecast_context(profile)
        fm_skill_evidence = self._declared_baseline_skill_evidence(profile)
        if fm_forecast_ctx is not None and fm_skill_evidence is None:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF",
                    passed=False,
                    severity="warning",
                    details=(
                        "FAILS until declared baseline-skill evidence is provided: metadata declares an "
                        f"LLM/foundation-model forecaster (token(s) {', '.join(fm_forecast_ctx['matched'])} in "
                        f"metadata key(s) {', '.join(fm_forecast_ctx['keys'])}), but no baseline_skill evidence "
                        "accompanies it. Burden of proof (Tan et al., NeurIPS 2024): removing the LLM component "
                        "improved forecast accuracy in 26 of 26 evaluated cases with ~12,000x fewer parameters "
                        "(~1,400x faster training) - an LLM-architecture forecaster must demonstrate skill against "
                        "a simple baseline before it is credited. Declare metadata `baseline_skill` (e.g. "
                        '{"mase_vs_seasonal_naive": 0.9}) measured against seasonal naive on a barrier-respecting '
                        "walk-forward split. This gate demands evidence - it never bans the model family. The "
                        "universal skill-vs-baseline-family rule for ANY declared model is TS_GATE_10; the same "
                        "baseline_skill evidence satisfies both gates."
                    ),
                    affected_columns=[],
                )
            )
        elif fm_forecast_ctx is not None:
            evidence_text = ", ".join(
                f"{name}={value:g}" for name, value in fm_skill_evidence["measures"].items()
            )
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF",
                    passed=True,
                    severity="warning",
                    details=(
                        "LLM/foundation-model forecaster declared (token(s) "
                        f"{', '.join(fm_forecast_ctx['matched'])} in metadata key(s) "
                        f"{', '.join(fm_forecast_ctx['keys'])}) with declared baseline-skill evidence in "
                        f"`{fm_skill_evidence['metadata_key']}` ({evidence_text}): the burden of proof is met "
                        "(Tan et al., NeurIPS 2024: removing the LLM component improved accuracy in 26 of 26 "
                        "cases with ~12,000x fewer parameters - evidence, not architecture, settles it). Keep the "
                        "pretraining-overlap caveat: only 6% of 401 benchmark datasets never appeared in TSFM "
                        "pretraining (arXiv 2510.13654), so zero-shot 'wins' still need a temporal barrier. The "
                        "same evidence also satisfies the universal skill-vs-baseline-family gate "
                        "(TS_GATE_10) - an evidenced forecaster is never failed twice."
                    ),
                    affected_columns=[],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF",
                    passed=True,
                    severity="warning",
                    details=(
                        "No LLM/foundation-model forecaster tokens detected in metadata; classical forecasters "
                        "(ETS/ARIMA/LightGBM) are exempt from the burden-of-proof gate. If a foundation-model "
                        "forecaster is later declared, accompany it with `baseline_skill` evidence (Tan et al., "
                        "NeurIPS 2024: removing the LLM component improved accuracy in 26 of 26 cases with "
                        "~12,000x fewer parameters). A DECLARED forecaster of any family is still subject to the "
                        "universal skill-vs-baseline-family gate (TS_GATE_10)."
                    ),
                    affected_columns=[],
                )
            )

        # Gate 10: universal skill-vs-baseline-family evidence (Wave 1, Item 2).
        # The M5 Accuracy post-competition analysis found that only 7.5% of the
        # 5,507 participating teams beat the bottom-level exponential-smoothing
        # benchmark ES_bu (92.5% did not), many of them undone by misleading
        # validation setups. The M5 lesson is broader than gate 09's FM burden of
        # proof: NO declared forecast model is credited without skill evidence
        # against the benchmark family. Complementary by design - gate 09 = the FM
        # burden of proof, gate 10 = the universal baseline-skill rule - and the
        # same `baseline_skill` metadata key satisfies both, so an evidenced
        # forecaster never fails either. Evidence also arrives as computed skill
        # rows: a declared cv_fold_scores table carrying a benchmark-family row
        # (seasonal_naive / SES-Holt-Damped / Comb / DLinear / ES_bu / ETS /
        # ARIMA / Croston-SBA / Theta) is itself a measured skill comparison.
        declared_model = self._declared_forecast_model(profile)
        skill_rows = self._computed_baseline_skill_rows(profile)
        if declared_model is None:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_10_SKILL_VS_BASELINE_FAMILY",
                    passed=True,
                    severity="warning",
                    details=(
                        "No forecast_model/selected_model declared, so the skill-vs-baseline-family gate has "
                        "nothing to cross-examine. The M5 evidence it enforces: only 7.5% of the 5,507 M5-Accuracy "
                        "teams beat the bottom-level exponential-smoothing benchmark ES_bu (92.5% did not) - many "
                        "submitted worse-than-best models on misleading validation. When a forecast model IS "
                        "declared, accompany it with baseline-skill evidence measured against seasonal naive AND "
                        "the ES_bu/Comb family (benchmark rows live in studio/forecast.py: ses/holt/damped/comb; "
                        "benchmark/kaggle/m5_replay.py: es_bu)."
                    ),
                    affected_columns=[],
                )
            )
        elif fm_skill_evidence is not None:
            evidence_text = ", ".join(
                f"{name}={value:g}" for name, value in fm_skill_evidence["measures"].items()
            )
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_10_SKILL_VS_BASELINE_FAMILY",
                    passed=True,
                    severity="warning",
                    details=(
                        f"Declared forecast model '{declared_model['model']}' (metadata key "
                        f"'{declared_model['metadata_key']}') carries baseline-skill evidence in "
                        f"`{fm_skill_evidence['metadata_key']}` ({evidence_text}): the model is credited WITH "
                        "declared evidence, not architecture. Keep measuring against the full benchmark family - "
                        "seasonal_naive plus the ES_bu/Comb rows (studio/forecast.py ses/holt/damped/comb; "
                        "m5_replay es_bu) - because the M5 bar is harsh: only 7.5% of the 5,507 Accuracy teams "
                        "beat ES_bu (92.5% did not). For an FM forecaster this same evidence also satisfies "
                        "TS_GATE_09."
                    ),
                    affected_columns=[],
                )
            )
        elif skill_rows is not None:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_10_SKILL_VS_BASELINE_FAMILY",
                    passed=True,
                    severity="warning",
                    details=(
                        f"Declared forecast model '{declared_model['model']}' (metadata key "
                        f"'{declared_model['metadata_key']}') has computed skill rows in the report: the declared "
                        f"`{skill_rows['metadata_key']}` table carries benchmark-family row(s) "
                        f"{', '.join(skill_rows['rows'])} alongside it - a measured skill comparison already "
                        "exists. Keep the baseline rows in every CV report: the M5 evidence says only 7.5% of the "
                        "5,507 Accuracy teams beat the bottom-level ES_bu benchmark (92.5% did not), and a model "
                        "selected without a baseline row in its own CV table is exactly how worse-than-baseline "
                        "submissions happen."
                    ),
                    affected_columns=[],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="TS_GATE_10_SKILL_VS_BASELINE_FAMILY",
                    passed=False,
                    severity="warning",
                    details=(
                        "FAILS until skill-vs-baseline evidence is provided: metadata declares forecast model "
                        f"'{declared_model['model']}' (key '{declared_model['metadata_key']}') with NO "
                        "baseline_skill evidence and NO computed skill rows in the report. M5 evidence: only 7.5% "
                        "of the 5,507 participating teams beat the bottom-level exponential-smoothing benchmark "
                        "ES_bu (92.5% did not), and many submitted worse-than-best models because misleading "
                        "validation hid the shortfall - a declared model with no baseline comparison is presumed "
                        "below the benchmark family until measured. Provide EITHER (a) metadata `baseline_skill` "
                        "(e.g. {\"mase_vs_seasonal_naive\": 0.9}) measured on a barrier-respecting walk-forward "
                        "split, OR (b) computed skill rows: run the declared model against the required baselines "
                        "- seasonal_naive plus the ES_bu/Comb family (benchmark rows: studio/forecast.py "
                        "ses/holt/damped/comb; benchmark/kaggle/m5_replay.py es_bu) - and keep those baseline rows "
                        "in the cv_fold_scores report. This gate demands evidence for ANY model family, classical "
                        "or foundation-model; an FM forecaster additionally answers to TS_GATE_09 with the same "
                        "baseline_skill key."
                    ),
                    affected_columns=[],
                )
            )

        return results

    def _audit_temporal_grid_steps(
        self,
        temporal_cols: list[str],
        entity_cols: list[str],
        rows: list[dict[str, Any]],
        sampling_stride: int = 1,
    ) -> dict[str, Any] | None:
        """Compute per-entity temporal grid regularity statistics (median step, gaps, missing steps).

        `sampling_stride` > 1 records that the orchestrator decimated the rows
        (core Round-5 `sampled_strided` cap): deltas are measured in SAMPLE units
        (gap detection is unaffected), while the inferred frequency is reported for
        the UNDERLYING cadence (median / stride) so a stride-5 hourly export reads
        as 'hourly', not 'irregular'.
        """
        if not temporal_cols or not rows:
            return None
        if all(_M5_DAY_COL_REGEX.match(c) for c in temporal_cols):
            return None

        primary_ts = temporal_cols[0]
        ts_by_entity: dict[tuple[Any, ...], list[float]] = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            raw_ts = r.get(primary_ts)
            if raw_ts is None or str(raw_ts).strip() == "":
                continue
            parsed = _parse_sortable_timestamp(raw_ts)
            if parsed[0] != 1:
                continue
            ent_key = tuple(r.get(ec) for ec in entity_cols) if entity_cols else ("__univariate__",)
            ts_by_entity.setdefault(ent_key, []).append(float(parsed[1]))

        all_pos_deltas: list[float] = []
        for seq in ts_by_entity.values():
            sorted_seq = sorted(set(seq))
            for i in range(1, len(sorted_seq)):
                dt = sorted_seq[i] - sorted_seq[i - 1]
                if dt > 0:
                    all_pos_deltas.append(dt)

        if not all_pos_deltas:
            return None

        median_dt = statistics.median(all_pos_deltas)

        # Round 5 (P1-4): the structural non-trading-day exemption is the SAME
        # module-level classifier the gate and the finding both consume, so a single
        # payload can never report two contradictory grid audits again.
        gap_count = 0
        missing_steps_est = 0
        exempted_gap_count = 0
        exempted_missing_steps = 0
        for seq in ts_by_entity.values():
            sorted_seq = sorted(set(seq))
            for i in range(1, len(sorted_seq)):
                dt = sorted_seq[i] - sorted_seq[i - 1]
                if median_dt > 0 and dt > 1.5 * median_dt:
                    if _is_structural_non_trading_gap(median_dt, sorted_seq[i - 1], dt):
                        exempted_gap_count += 1
                        exempted_missing_steps += max(0, int(round(dt / median_dt)) - 1)
                        continue
                    gap_count += 1
                    missing_steps_est += max(0, int(round(dt / median_dt)) - 1)

        stride = max(1, int(sampling_stride or 1))
        underlying_median = round(median_dt / stride, 2) if stride > 1 else round(median_dt, 2)
        return {
            "median_step_seconds": round(median_dt, 2),
            "sampling_stride": stride,
            "underlying_median_step_seconds": underlying_median,
            "irregular_gap_intervals": gap_count,
            "estimated_missing_grid_steps": missing_steps_est,
            "structural_non_trading_gaps_exempted": exempted_gap_count,
            "exempted_missing_grid_steps": exempted_missing_steps,
            "inferred_frequency": _infer_frequency_label(underlying_median),
            "observed_steps": len(all_pos_deltas),
            "entity_series_count": len(ts_by_entity),
        }

    def _extract_target_series_values(
        self,
        profile: DatasetProfile,
        rows: list[dict[str, Any]],
    ) -> tuple[list[float], list[str]]:
        """Extract ordered numeric target series values from standard target columns or wide M5 `d_1..d_k` columns."""
        m5_cols = sorted(
            [col.name for col in profile.columns if _M5_DAY_COL_REGEX.match(col.name)],
            key=lambda x: int(x.split("_")[1]),
        )
        if len(m5_cols) >= 2 and rows:
            series_vals: list[float] = []
            for r in rows:
                if not isinstance(r, dict):
                    continue
                for mc in m5_cols:
                    fv = _clean_number(r.get(mc))
                    if fv is not None:
                        series_vals.append(fv)
            if series_vals:
                return series_vals, m5_cols[:5]

        target_cols = self._find_target_columns(profile)
        if not target_cols:
            for col in profile.columns:
                if col.dtype == "numeric" and not _regex_search_any(_ENTITY_COL_REGEX, col.name):
                    target_cols.append(col.name)
                    break

        if not target_cols:
            return [], []

        primary_target = target_cols[0]
        vals: list[float] = []
        for r in rows:
            if isinstance(r, dict) and primary_target in r:
                fv = _clean_number(r.get(primary_target))
                if fv is not None:
                    vals.append(fv)

        if not vals:
            col_schema = profile.get_column(primary_target)
            if col_schema and col_schema.sample_values:
                for sv in col_schema.sample_values:
                    fv = _clean_number(sv)
                    if fv is not None:
                        vals.append(fv)

        return vals, [primary_target]

    def compute_real_data_findings(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[Any]:
        """Execute quantitative time-series diagnostics on sample_rows and profile."""
        findings: list[Any] = []
        rows = [r for r in (sample_rows or []) if isinstance(r, dict)]
        # Round 5 (P1-8/P1-9): resolve the effective timestamp axis (composite date
        # parts are composed into a synthetic timestamp column) before auditing.
        axis_cols, composite_parts, rows = self._resolve_timestamp_axis(profile, rows)
        axis_display_cols = composite_parts if composite_parts else (axis_cols[:1] if axis_cols else [])
        series_vals, target_cols = self._extract_target_series_values(profile, rows)

        # 1. Syntetos-Boylan (ADI & CV^2) Demand Intermittency Classification & Tweedie Power Recommendation
        if series_vals:
            total_n = len(series_vals)
            non_zero_vals = [v for v in series_vals if v > 0.0]
            zero_count = sum(1 for v in series_vals if v == 0.0)
            zero_ratio = round(zero_count / total_n, 4) if total_n > 0 else 0.0
            adi = round(total_n / len(non_zero_vals), 4) if non_zero_vals else float(total_n)

            if len(non_zero_vals) >= 2:
                mean_nz = statistics.mean(non_zero_vals)
                std_nz = statistics.pstdev(non_zero_vals)
                cv2 = round((std_nz / mean_nz) ** 2, 4) if abs(mean_nz) > 1e-9 else 0.0
            else:
                cv2 = 0.0

            if adi < 1.32 and cv2 < 0.49:
                sb_regime = "Smooth"
                tweedie_p = 1.05
                rec_action = (
                    "Series is Smooth (ADI < 1.32, CV^2 < 0.49). Use LightGBM with `log1p` target transform "
                    "or Tweedie (`tweedie_variance_power=1.05`) and evaluate with MASE / WAPE."
                )
            elif adi < 1.32 and cv2 >= 0.49:
                sb_regime = "Erratic"
                tweedie_p = 1.25
                rec_action = (
                    "Series is Erratic (high volume volatility, CV^2 >= 0.49). Apply Box-Cox / `log1p` variance "
                    "stabilization or Tweedie (`tweedie_variance_power=1.25`) with causal MAD outlier winsorization."
                )
            elif adi >= 1.32 and cv2 < 0.49:
                sb_regime = "Intermittent"
                tweedie_p = 1.15
                rec_action = (
                    "Series is Intermittent (ADI >= 1.32, CV^2 < 0.49). Use M5-winning LightGBM Tweedie objective "
                    "(`tweedie_variance_power=1.15`) or Croston/TSB; NEVER evaluate with MAPE (divides by zero) - "
                    "use MAAPE (arctan percentage error, Kim & Kim 2016) if a percentage error is required."
                )
            else:
                sb_regime = "Lumpy"
                tweedie_p = 1.40
                rec_action = (
                    "Series is Lumpy (both intermittent zeros ADI >= 1.32 and high burst variance CV^2 >= 0.49). "
                    "Use Tweedie (`tweedie_variance_power=1.40`) or Zero-Inflated Negative Binomial with RMSSE/WAPE."
                )

            # Wave 0 (Item 4): Kostencko & Hyndman (2006) diagonal refinement, reported
            # ALONGSIDE the primary SBC label. Their rule "use SBA whenever
            # v > 2 - (3/2)p" crosses the ADI axis at the 4/3 limit (not SBC's 1.32),
            # so beyond ADI = 4/3 SBA is always preferred; the genuine disagreement
            # band with SBC's Intermittent quadrant is 1.32 <= ADI < 4/3 with
            # CV^2 <= 2 - (3/2)*ADI. The SBC label is NEVER silently reclassified.
            kh_sba_recommended = cv2 > (2.0 - 1.5 * adi)
            kh_verdict = "recommended" if kh_sba_recommended else "not required"
            kh_line = (
                f"Second label - Kostencko & Hyndman (2006) refinement ({_KH_SBA_RULE_TEXT}; the diagonal "
                f"crosses the ADI axis at the 4/3 limit, not SBC's 1.32): for this series K&H says SBA is "
                f"{kh_verdict}. The SBC '{sb_regime}' quadrant stays primary and is never silently reclassified."
            )
            labels_disagree = sb_regime in ("Intermittent", "Lumpy") and not kh_sba_recommended
            interp_kh = (
                f"SBC and K&H disagree here (SBC: {sb_regime}; K&H: SBA {kh_verdict}) - both labels are reported."
                if labels_disagree
                else ""
            )

            sev = "warning" if (zero_ratio > 0.0 or adi >= 1.32 or cv2 >= 0.49) else "insight"
            metric_payload = {
                "regime": sb_regime,
                "adi": adi,
                "cv2": cv2,
                "zero_ratio": zero_ratio,
                "recommended_tweedie_power": tweedie_p,
                "sample_size": total_n,
                "kh_rule": _KH_SBA_RULE_TEXT,
                "kh_adi_limit": round(_KH_ADI_LIMIT, 4),
                "kh_sba_recommended": kh_sba_recommended,
            }
            if labels_disagree:
                metric_payload["labels_disagree"] = True
            findings.append(
                _make_finding(
                    finding_id="TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY",
                    title=f"Syntetos-Boylan Demand Regime: {sb_regime} (ADI={adi}, CV²={cv2})",
                    severity=sev,
                    metric_name="syntetos_boylan_adi_cv2",
                    metric_value=metric_payload,
                    interpretation=(
                        f"Across {total_n} observations, zero-demand ratio is {zero_ratio:.1%}, Average Demand "
                        f"Interval (ADI) is {adi} (cutoff 1.32), and non-zero squared CV (CV²) is {cv2} (cutoff 0.49), "
                        f"placing the series in the Syntetos-Boylan '{sb_regime}' quadrant."
                        + (f" {interp_kh}" if interp_kh else "")
                    ),
                    recommended_action=rec_action + " " + kh_line,
                    affected_columns=target_cols,
                )
            )

        # 2. Temporal Grid Regularity, Missing Gap & Sampling Jitter Audit
        entity_cols = self._find_entity_columns(profile)
        if axis_cols and rows and not all(_M5_DAY_COL_REGEX.match(c) for c in axis_cols):
            primary_ts = axis_cols[0]
            seen_keys: set[tuple[Any, ...]] = set()
            dup_count = 0
            out_of_order_count = 0
            unparseable_ts_count = 0

            for r in rows:
                raw_ts = r.get(primary_ts)
                if raw_ts is None or str(raw_ts).strip() == "":
                    continue
                ent_key = (
                    tuple(r.get(ec) for ec in entity_cols) if entity_cols else ("__univariate__",)
                )
                full_key = (*ent_key, str(raw_ts).strip())
                if full_key in seen_keys:
                    dup_count += 1
                else:
                    seen_keys.add(full_key)
                parsed = _parse_sortable_timestamp(raw_ts)
                if parsed[0] != 1:
                    unparseable_ts_count += 1

            # Round 5 (P1-4): consume the SAME grid audit the gate consumes (shared
            # structural non-trading-day exemption), so the finding can no longer
            # contradict TS_GATE_06 in the same payload (AAPL 1,830 vs 288 gaps).
            grid_stats = self._audit_temporal_grid_steps(
                axis_cols, entity_cols, rows, sampling_stride=self._declared_sampling_stride(profile)
            )
            if grid_stats is not None:
                median_dt = grid_stats["median_step_seconds"]
                gap_count = grid_stats["irregular_gap_intervals"]
                missing_steps_est = grid_stats["estimated_missing_grid_steps"]
                exempted_gaps = grid_stats["structural_non_trading_gaps_exempted"]
                exempted_steps = grid_stats["exempted_missing_grid_steps"]
                freq_label = grid_stats["inferred_frequency"]
                entity_series_count = grid_stats["entity_series_count"]
                sampling_stride = grid_stats["sampling_stride"]
                underlying_median = grid_stats["underlying_median_step_seconds"]
            else:
                median_dt = 0.0
                gap_count = 0
                missing_steps_est = 0
                exempted_gaps = 0
                exempted_steps = 0
                freq_label = None
                entity_series_count = 0
                sampling_stride = self._declared_sampling_stride(profile)
                underlying_median = 0.0

            # Out-of-order transitions need file-order sequences per entity.
            ts_by_entity: dict[tuple[Any, ...], list[float]] = {}
            for r in rows:
                raw_ts = r.get(primary_ts)
                if raw_ts is None or str(raw_ts).strip() == "":
                    continue
                parsed = _parse_sortable_timestamp(raw_ts)
                if parsed[0] != 1:
                    continue
                ent_key = (
                    tuple(r.get(ec) for ec in entity_cols) if entity_cols else ("__univariate__",)
                )
                seq = ts_by_entity.setdefault(ent_key, [])
                if seq and parsed[1] < seq[-1]:
                    out_of_order_count += 1
                seq.append(float(parsed[1]))
            if entity_series_count == 0:
                entity_series_count = len(ts_by_entity)

            grid_sev = (
                "critical"
                if (dup_count > 0 or out_of_order_count > 0)
                else ("warning" if gap_count > 0 else "insight")
            )
            interp = (
                f"Empirical median sampling interval is {median_dt}s"
                + (f" ({freq_label})" if freq_label else "")
                + f" across {entity_series_count} entity series; detected {gap_count} irregular timestamp "
                f"gap(s) (~{missing_steps_est} missing steps), {exempted_gaps} structural non-trading-day "
                f"gap interval(s) (~{exempted_steps} steps) exempted, {dup_count} duplicate "
                f"(entity, timestamp) key(s), {out_of_order_count} out-of-order transition(s), and "
                f"{unparseable_ts_count} unparseable timestamp value(s)."
            )
            if sampling_stride > 1:
                interp += (
                    f" Findings rows were decimated by the orchestrator (systematic stride "
                    f"{sampling_stride}): the sampled median step {median_dt}s corresponds to an "
                    f"underlying {underlying_median}s cadence; gaps shorter than the stride are "
                    "invisible in this sample."
                )
            if grid_stats is None:
                interp += (
                    " No timestamp delta could be computed — the grid was NOT verified; do not treat "
                    "it as complete."
                )
            action = (
                "Sort strictly by `(entity_id, timestamp)`, deduplicate colliding keys, and reindex onto "
                "a complete regular frequency grid before computing `.shift(k)` or `.rolling(w)` features."
            )
            if exempted_gaps > 0:
                action += (
                    " Business-day series: weekends are structural non-trading skips — reindex on the "
                    "trading calendar, never fabricate weekend bars."
                )
            if composite_parts:
                action += (
                    f" Compose the ({', '.join(composite_parts)}) date-part columns into a single "
                    "timestamp column before any lag/rolling operation."
                )
            metric_payload: dict[str, Any] = {
                "median_step_seconds": median_dt,
                "irregular_gap_intervals": gap_count,
                "estimated_missing_grid_steps": missing_steps_est,
                "structural_non_trading_gaps_exempted": exempted_gaps,
                "exempted_missing_grid_steps": exempted_steps,
                "inferred_frequency": freq_label,
                "duplicate_key_count": dup_count,
                "out_of_order_step_count": out_of_order_count,
                "unparseable_timestamp_rows": unparseable_ts_count,
            }
            if sampling_stride > 1:
                metric_payload["sampling_stride"] = sampling_stride
                metric_payload["underlying_median_step_seconds"] = underlying_median
            if composite_parts:
                metric_payload["composite_date_parts"] = list(composite_parts)
            findings.append(
                _make_finding(
                    finding_id="TS_FINDING_02_TEMPORAL_GRID_AND_GAPS",
                    title="Temporal Grid Regularity, Missing Gap & Chronological Jitter Audit",
                    severity=grid_sev,
                    metric_name="temporal_grid_audit",
                    metric_value=metric_payload,
                    interpretation=interp,
                    recommended_action=action,
                    affected_columns=[*axis_display_cols[:4], *entity_cols],
                )
            )

        # 2b-wide. Wide d_1..d_k Day-Grid Calendar Audit (T1) — the M5 flagship schema.
        wide_grid = self._audit_wide_day_grid(profile, rows)
        if wide_grid is not None:
            has_grid_flaw = (
                wide_grid["missing_cell_count"] > 0
                or wide_grid["misaligned_entity_count"] > 0
                or bool(wide_grid["duplicate_day_indices"])
                or bool(wide_grid["missing_day_column_indices"])
            )
            wide_sev = (
                "warning" if (has_grid_flaw or wide_grid["prelaunch_series_count"] > 0) else "insight"
            )
            findings.append(
                _make_finding(
                    finding_id="TS_FINDING_06_WIDE_DAY_GRID_AUDIT",
                    title=(
                        f"Wide Day-Grid Calendar Audit (`d_{wide_grid['day_index_min']}.."
                        f"d_{wide_grid['day_index_max']}` axis, {wide_grid['entity_count']} entities)"
                    ),
                    severity=wide_sev,
                    metric_name="wide_day_grid_audit",
                    metric_value=wide_grid,
                    interpretation=(
                        f"Panel has {wide_grid['day_column_count']} day-cell columns spanning day indices "
                        f"{wide_grid['day_index_min']}..{wide_grid['day_index_max']} across {wide_grid['entity_count']} "
                        f"entity row(s): {wide_grid['missing_cell_count']} missing day cell(s) in "
                        f"{wide_grid['missing_cell_columns'] or 'no column'}, "
                        f"{wide_grid['misaligned_entity_count']} misaligned entity day range(s), and "
                        f"{wide_grid['prelaunch_series_count']} pre-launch series with leading-zero streaks "
                        f"(max streak {wide_grid['max_leading_zero_streak']} day(s))"
                        + (
                            f", duplicate day indices {wide_grid['duplicate_day_indices']}"
                            if wide_grid["duplicate_day_indices"]
                            else ""
                        )
                        + (
                            f", missing day column index(es) {wide_grid['missing_day_column_indices']}"
                            if wide_grid["missing_day_column_indices"]
                            else ""
                        )
                        + "."
                    ),
                    recommended_action=(
                        "Treat the day-cell columns as a per-entity calendar axis: reindex every entity onto the "
                        "complete d_1..d_k day range and impute missing cells causally (LOCF) with an explicit "
                        "gap indicator. Exclude pre-launch leading-zero periods from RMSSE and rolling-statistic "
                        "denominators (M5 practice: products do not start selling on day 1) and mask them like "
                        "Rossmann closed-store structural zeros; after forecasting, reconcile aggregates by "
                        "benchmarking OLS/WLS/MinT against bottom-up (FPP3 examples: MinT best in one, OLS best "
                        "in another - do not assume MinT wins)."
                    ),
                    affected_columns=wide_grid["day_columns"][:6],
                )
            )

        # 2b. Target Missingness & Gap Censoring Audit (MCAR vs MNAR missing periods)
        if target_cols and rows:
            primary_target = target_cols[0]
            total_rows_t = 0
            missing_rows_t = 0
            for r in rows:
                if not isinstance(r, dict) or primary_target not in r:
                    continue
                total_rows_t += 1
                raw_v = r.get(primary_target)
                if raw_v is None or (isinstance(raw_v, str) and raw_v.strip().lower() in {"", "n/a", "na", "null", "none", "nan", "-", "?"}):
                    missing_rows_t += 1
            target_schema = profile.get_column(primary_target)
            profile_null_ratio = float(target_schema.null_ratio) if target_schema else 0.0
            missing_ratio = round(missing_rows_t / total_rows_t, 4) if total_rows_t else 0.0
            miss_sev = "warning" if (missing_rows_t > 0 or profile_null_ratio > 0.0) else "insight"
            findings.append(
                _make_finding(
                    finding_id="TS_FINDING_05_TARGET_GAP_MISSINGNESS",
                    title=f"Target Series Missingness & Gap Censoring Audit (`{primary_target}`)",
                    severity=miss_sev,
                    metric_name="target_missingness_audit",
                    metric_value={
                        "target_column": primary_target,
                        "sample_rows": total_rows_t,
                        "missing_target_rows": missing_rows_t,
                        "sample_missing_ratio": missing_ratio,
                        "profile_null_ratio": profile_null_ratio,
                    },
                    interpretation=(
                        f"Target column `{primary_target}` has {missing_rows_t} missing value(s) out of {total_rows_t} "
                        f"sample row(s) (sample ratio {missing_ratio:.1%}, profile null ratio {profile_null_ratio:.1%}). "
                        "Missing target periods break lag/rolling alignment and bias zero-inflation statistics "
                        "if silently coerced to 0."
                    ),
                    recommended_action=(
                        "Distinguish MCAR sensor dropouts from MNAR censored periods (store closed / stockout), "
                        "reindex onto the complete frequency grid, and impute causally (LOCF / forward-fill, Kalman, "
                        "or gap-duration indicators) — NEVER bidirectional interpolation across the forecast cutoff, "
                        "and never treat missing demand as zero demand without a censoring flag."
                    ),
                    affected_columns=[primary_target],
                )
            )

        # 3. Empirical Non-Stationarity (Split-Half Mean/Variance Shift & Lag-1 Autocorrelation rho_1) Scan
        if len(series_vals) >= 3:
            mid = max(1, len(series_vals) // 2)
            first_half = series_vals[:mid]
            second_half = series_vals[mid:]
            mean_1 = statistics.mean(first_half)
            mean_2 = statistics.mean(second_half)
            overall_std = statistics.pstdev(series_vals) or 1.0
            mean_shift_z = round(abs(mean_2 - mean_1) / overall_std, 4)
            mean_shift_pct = round(abs(mean_2 - mean_1) / max(abs(mean_1), 1e-6) * 100.0, 2)

            var_1 = statistics.pvariance(first_half) if len(first_half) >= 2 else 0.0
            var_2 = statistics.pvariance(second_half) if len(second_half) >= 2 else 0.0
            if min(var_1, var_2) > 1e-9:
                var_ratio = round(max(var_1, var_2) / min(var_1, var_2), 4)
            else:
                var_ratio = 1.0

            y_prev = series_vals[:-1]
            y_curr = series_vals[1:]
            mean_p = statistics.mean(y_prev)
            mean_c = statistics.mean(y_curr)
            num = sum((a - mean_p) * (b - mean_c) for a, b in zip(y_prev, y_curr))
            den_p = math.sqrt(sum((a - mean_p) ** 2 for a in y_prev))
            den_c = math.sqrt(sum((b - mean_c) ** 2 for b in y_curr))
            rho_1 = round(num / (den_p * den_c), 4) if (den_p * den_c) > 1e-9 else 0.0

            is_non_stationary = mean_shift_z >= 0.75 or var_ratio >= 2.0 or abs(rho_1) >= 0.70

            # Round 3 (T5): real pure-Python ADF + KPSS joint testing on sufficiently long
            # contiguous samples. Pooled wide-grid day cells are NOT one series -> heuristic
            # only; short samples (n < 40) keep the split-half/rho_1 screen as fallback.
            #
            # Round 5 (real-data P1-5): the hard-coded 40 <= n <= 2000 window skipped the
            # longest real series in the validation suite (monthly sunspots n=2,820). The
            # cap is raised to 5,000 observations with a 5s wall-clock guard: on timeout
            # (or any numerical failure) the joint test aborts and the heuristic screen is
            # reported instead — explicitly noted in the finding, never silently.
            adf_res = None
            kpss_res = None
            regime = None
            adf_kpss_note: str | None = None
            if wide_grid is None and len(series_vals) >= 40:
                if len(series_vals) <= _TS_ADF_KPSS_MAX_OBS:
                    budget_deadline = time.monotonic() + _TS_ADF_KPSS_TIME_BUDGET_S
                    try:
                        adf_res = adf_test(
                            series_vals,
                            time_budget_s=max(0.0, budget_deadline - time.monotonic()),
                        )
                        if adf_res is not None:
                            kpss_res = kpss_test(
                                series_vals,
                                time_budget_s=max(0.05, budget_deadline - time.monotonic()),
                            )
                        regime = stationarity_regime(adf_res, kpss_res)
                    except StationarityTimeBudgetExceeded:
                        adf_res = None
                        kpss_res = None
                        regime = None
                        adf_kpss_note = (
                            f"joint ADF/KPSS aborted after exceeding the "
                            f"{_TS_ADF_KPSS_TIME_BUDGET_S:.0f}s wall-clock budget; heuristic split-half "
                            "screen reported instead"
                        )
                    except Exception:
                        adf_res = None
                        kpss_res = None
                        regime = None
                else:
                    adf_kpss_note = (
                        f"joint ADF/KPSS skipped: n={len(series_vals)} exceeds the "
                        f"{_TS_ADF_KPSS_MAX_OBS}-observation cap; heuristic split-half screen reported"
                    )

            stat_sev = (
                "warning"
                if (is_non_stationary or (regime is not None and regime != "Stationary"))
                else "insight"
            )
            stationarity_metric: dict[str, Any] = {
                "first_half_mean": round(mean_1, 4),
                "second_half_mean": round(mean_2, 4),
                "mean_shift_pct": mean_shift_pct,
                "mean_shift_z": mean_shift_z,
                "split_half_variance_ratio": var_ratio,
                "lag1_autocorrelation_rho1": rho_1,
                "non_stationary_flag": is_non_stationary,
            }
            stationarity_interp = (
                f"Split-half mean shifted from {mean_1:.2f} to {mean_2:.2f} ({mean_shift_pct:.1f}%, "
                f"{mean_shift_z:.2f} sigma), split-half variance ratio is {var_ratio:.2f}x, and "
                f"lag-1 autocorrelation rho_1 is {rho_1:.3f}."
            )
            stationarity_action = (
                "Apply first-differencing (`Delta y_t`) or log-returns if unit-root drift is confirmed "
                "by joint ADF/KPSS tests, and apply `log1p`/Box-Cox transformation when variance scales with level."
            )
            if regime is not None and adf_res is not None and kpss_res is not None:
                stationarity_metric.update(
                    {
                        "adf_t_stat": adf_res["t_stat"],
                        "adf_t_stat_hac_newey_west": adf_res["t_stat_hac_newey_west"],
                        "adf_used_lag": adf_res["used_lag"],
                        "adf_reject_unit_root_5pct": adf_res["reject_unit_root_5pct"],
                        "adf_critical_5pct": adf_res["critical_5pct"],
                        "kpss_eta_stat": kpss_res["eta_stat"],
                        "kpss_reject_stationarity_5pct": kpss_res["reject_stationarity_5pct"],
                        "kpss_critical_5pct": kpss_res["critical_5pct"],
                        "stationarity_regime": regime,
                    }
                )
                stationarity_interp += (
                    f" Joint ADF/KPSS on {len(series_vals)} observations: ADF t={adf_res['t_stat']:.2f} "
                    f"(5% critical {adf_res['critical_5pct']}) and KPSS eta={kpss_res['eta_stat']:.2f} "
                    f"(5% critical {kpss_res['critical_5pct']}) -> regime: {regime}."
                )
                if regime.startswith("Unit-root"):
                    stationarity_action = (
                        "ADF fails to reject the unit root while KPSS rejects stationarity: first-difference "
                        "the series (`Delta y_t` / log-returns) before modeling, and verify the differenced "
                        "series passes ADF; apply `log1p`/Box-Cox when variance scales with level."
                    )
                elif regime.startswith("Trend-stationary"):
                    stationarity_action = (
                        "ADF rejects the unit root but KPSS rejects stationarity: the series is trend-"
                        "stationary - detrend (fit and remove the deterministic trend) instead of differencing, "
                        "and re-run KPSS on the detrended residuals."
                    )
                elif regime == "Stationary":
                    stationarity_action = (
                        "Joint ADF/KPSS confirms stationarity (ADF rejects the unit root, KPSS does not reject "
                        "stationarity): model levels as-is and keep transformations optional for variance "
                        "stabilization (`log1p`/Box-Cox) only."
                    )
                else:
                    stationarity_action = (
                        "ADF and KPSS are inconclusive (both fail to reject): treat the series as non-stationary, "
                        "difference or detrend conservatively, and re-test on a longer sample."
                    )
            if adf_kpss_note:
                stationarity_metric["adf_kpss_note"] = adf_kpss_note
                stationarity_interp += f" Note: {adf_kpss_note}."
            findings.append(
                _make_finding(
                    finding_id="TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION",
                    title="Empirical Stationarity, Level-Shift & Lag-1 Autocorrelation Scan",
                    severity=stat_sev,
                    metric_name="stationarity_and_rho1_diagnostics",
                    metric_value=stationarity_metric,
                    interpretation=stationarity_interp,
                    recommended_action=stationarity_action,
                    affected_columns=target_cols,
                )
            )

        # 3b. Concrete Walk-Forward Cross-Validation Plan (T4) when horizon H is declared.
        horizon_steps = self._detect_forecast_horizon(profile, rows)
        # Round 7 (L04 F12): cross-series split guidance when the panel shares dates.
        panel_cv_note = (
            f" {_CROSS_SERIES_SPLIT_NOTE}."
            if self._panel_shared_date_context(profile, rows, entity_cols, axis_cols)
            else ""
        )
        if horizon_steps:
            plan = self._build_cv_plan(profile, horizon_steps)
            findings.append(
                _make_finding(
                    finding_id="TS_FINDING_07_CV_PLAN",
                    title=f"Walk-Forward Cross-Validation Plan (forecast horizon H={horizon_steps})",
                    severity="insight",
                    metric_name="walk_forward_cv_plan",
                    metric_value=plan,
                    interpretation=(
                        f"Forecast horizon H={horizon_steps} detected. Required evaluation plan instead of random "
                        f"splits: {plan['n_origins']} rolling origins with {plan['scheme']} train windows, test "
                        f"window = {plan['test_window_steps']} step(s) per origin, purge = {plan['purge_steps']} "
                        f"step(s), embargo >= {plan['embargo_steps']} step(s); assert {plan['boundary_assertion']}."
                    ),
                    recommended_action=(
                        "Evaluate multi-step errors per origin (Hyndman rolling-origin TSCV; never random K-Fold). "
                        "Purge training rows whose label window overlaps the test block and add an embargo buffer "
                        "after each test block for serially correlated labels (Lopez de Prado purged CV). "
                        f"{plan['adversarial_validation_check']}. Report the fold-score standard deviation across "
                        "the rolling origins and let it drive model selection: the M5 Accuracy winner selected the "
                        "final model 'using mean(cvs, public score) and std(cvs, public score) (especially, focusing "
                        "on std)' and dropped added features because 'the more features, the bigger std of my cvs. "
                        "So, i didn't choose any of my additional feature'. Benchmark every model against the "
                        "seasonal naive to compute Forecast Value Added (FVA) with MASE/RMSSE < 1.0 - but beating "
                        "seasonal-naive is a LOW bar (M5: only 7.5% of 2,666 teams beat the best statistical "
                        "benchmark; ETS/ARIMA is the practical bar), so report skill scores with bootstrap CIs over "
                        "multiple horizons (fev-bench/GIFT-Eval practice)."
                        + panel_cv_note
                    ),
                    affected_columns=[],
                )
            )

        # 3c. Round 7 (P3, L10 F24 + L04 F13): foundation-model / LLM forecast context.
        # Only 6% of 401 benchmark datasets never appeared in some TSFM's pretraining
        # corpus, so zero-shot "wins" need a pretraining-overlap / temporal-barrier
        # caveat; LLM backtests on historical data are not skill evidence either.
        fm_ctx = self._detect_fm_forecast_context(profile)
        if fm_ctx is not None:
            findings.append(
                _make_finding(
                    finding_id="ts_finding_fm_pretraining_overlap",
                    title=(
                        "Foundation-Model Forecast Context: Pretraining-Overlap & "
                        "Temporal-Barrier Caveat"
                    ),
                    severity="warning",
                    metric_name="fm_pretraining_overlap_context",
                    metric_value={
                        "matched_model_tokens": fm_ctx["matched"],
                        "metadata_keys": fm_ctx["keys"],
                        "benchmark_datasets_surveyed": 401,
                        "datasets_never_in_tsfm_pretraining_pct": 6,
                    },
                    interpretation=(
                        f"Metadata declares a foundation-model / LLM forecaster (token(s) "
                        f"{', '.join(fm_ctx['matched'])} in metadata key(s) {', '.join(fm_ctx['keys'])}). Only 6% "
                        "of 401 benchmark datasets never appeared in TSFM pretraining (arXiv 2510.13654 family), "
                        "so zero-shot 'wins' need a temporal-barrier / pretraining-overlap caveat, and LLM "
                        "backtests on historical data are not skill evidence (arXiv 2608.02985: passive backtests "
                        "cannot separate memorization from skill)."
                    ),
                    recommended_action=(
                        "Do not report zero-shot foundation-model/LLM wins without (a) a pretraining-overlap check "
                        "for the evaluation window (arXiv 2510.13654: model-aware hard temporal barrier t+1) and "
                        "(b) a naive/ETS benchmark on the same barrier-respecting split. Treat LLM backtests on "
                        "historical data as unverified, not skill evidence (arXiv 2608.02985)."
                    ),
                    affected_columns=[],
                )
            )

        # 3d. Wave 0 (Item 1): declared CV fold-score stability + submission-drift audit.
        #     `cv_fold_scores` metadata (model -> per-fold CV scores) is SELF-REPORTED -
        #     every finding built on it must say "declared fold scores" and never claim
        #     the harness recomputed them. With fewer than 5 folds the stability concern
        #     is framed as "selection stability" (warn, never block).
        cv_fold_ctx = self._declared_cv_fold_context(profile)
        if cv_fold_ctx is not None:
            fold_scores, chosen_model = cv_fold_ctx
            chosen_scores = fold_scores[chosen_model]
            chosen_mean = statistics.mean(chosen_scores)
            chosen_std = statistics.pstdev(chosen_scores) if len(chosen_scores) > 1 else 0.0
            # Relative spread = std/|mean|; a zero mean with nonzero std is unbounded.
            fold_rel_std = (
                chosen_std / abs(chosen_mean) if abs(chosen_mean) > 1e-12 else None
            )
            exceeds_threshold = chosen_std > 0.0 and (
                fold_rel_std is None or fold_rel_std > _CV_FOLD_STABILITY_REL_STD_THRESHOLD
            )
            if len(chosen_scores) >= 2 and exceeds_threshold:
                few_folds = len(chosen_scores) < _MIN_STABLE_FOLD_COUNT
                stability_frame = (
                    f"selection stability (only {len(chosen_scores)} fold(s), fewer than "
                    f"{_MIN_STABLE_FOLD_COUNT} - warn, do not block)"
                    if few_folds
                    else f"selection stability ({len(chosen_scores)} folds)"
                )
                rel_std_text = (
                    f"{fold_rel_std:.4g}" if fold_rel_std is not None else "unbounded (zero fold mean)"
                )
                findings.append(
                    _make_finding(
                        finding_id="ts_finding_cv_fold_stability",
                        title=f"CV Fold-Score Selection Stability: chosen model '{chosen_model}' spread exceeds {_CV_FOLD_STABILITY_REL_STD_THRESHOLD:g}",
                        severity="warning",
                        metric_name="cv_fold_score_stability",
                        metric_value={
                            "model": chosen_model,
                            "fold_scores": chosen_scores,
                            "fold_count": len(chosen_scores),
                            "fold_mean": round(chosen_mean, 6),
                            "fold_std": round(chosen_std, 6),
                            "fold_relative_std": round(fold_rel_std, 6) if fold_rel_std is not None else None,
                            "threshold": _CV_FOLD_STABILITY_REL_STD_THRESHOLD,
                            "exceeds_threshold": True,
                            "framing": stability_frame,
                            "declared_metadata": True,
                        },
                        interpretation=(
                            f"Declared fold scores for the chosen model '{chosen_model}' across "
                            f"{len(chosen_scores)} CV origin(s): mean {chosen_mean:.6g}, std {chosen_std:.6g} "
                            f"(relative spread {rel_std_text} vs the conservative "
                            f"{_CV_FOLD_STABILITY_REL_STD_THRESHOLD:g} threshold). The declared fold scores are "
                            "self-reported metadata, not harness-recomputed values; with high fold-score spread the "
                            "mean CV score is not a reliable selection statistic."
                        ),
                        recommended_action=(
                            "Treat this as a " + stability_frame + ": the M5 Accuracy winner selected the final "
                            "model 'using mean(cvs, public score) and std(cvs, public score) (especially, focusing "
                            "on std)' - prefer the candidate with the lower fold-score spread, and prune "
                            "complexity: 'the more features, the bigger std of my cvs. So, i didn't choose any of "
                            "my additional feature'. Add more rolling origins to firm up the estimate; this "
                            "warning never blocks the pipeline."
                        ),
                        affected_columns=[],
                    )
                )
            best_model = min(fold_scores, key=lambda name: (statistics.mean(fold_scores[name]), name))
            if best_model != chosen_model:
                findings.append(
                    _make_finding(
                        finding_id="ts_finding_cv_submission_drift",
                        title=(
                            f"CV Submission Drift: chosen model '{chosen_model}' is not the best "
                            f"declared-CV model ('{best_model}')"
                        ),
                        severity="warning",
                        metric_name="cv_submission_drift",
                        metric_value={
                            "chosen_model": chosen_model,
                            "chosen_fold_mean": round(chosen_mean, 6),
                            "best_cv_model": best_model,
                            "best_cv_fold_mean": round(statistics.mean(fold_scores[best_model]), 6),
                            "fold_scores": {name: folds for name, folds in sorted(fold_scores.items())},
                            "declared_metadata": True,
                        },
                        interpretation=(
                            f"Declared fold scores show model '{best_model}' (mean CV "
                            f"{statistics.mean(fold_scores[best_model]):.6g}) beating the chosen model "
                            f"'{chosen_model}' (mean CV {chosen_mean:.6g}), yet '{chosen_model}' was selected for "
                            "submission. Declared fold scores are self-reported metadata; the mismatch between the "
                            "CV argmin and the submitted model is submission drift."
                        ),
                        recommended_action=(
                            f"Justify the choice with evidence the CV plan cannot see (e.g. leaderboard/public "
                            f"score, fold-std stability) or promote '{best_model}': the M5 Accuracy winner's rule "
                            "selects on 'mean(cvs, public score) and std(cvs, public score) (especially, focusing "
                            "on std)', never on a single cherry-picked fold."
                        ),
                        affected_columns=[],
                    )
                )

        # 3e. Wave 0 (Item 5): training-objective vs evaluation-metric compatibility
        #     (Gneiting 2011: the scoring function must match the forecasting task).
        misalignment = self._detect_objective_metric_misalignment(profile)
        if misalignment is not None:
            findings.append(
                _make_finding(
                    finding_id="ts_finding_objective_metric_misalignment",
                    title=(
                        f"Loss-Metric Misalignment: '{misalignment['declared_objective']}'-trained model "
                        f"evaluated with '{misalignment['declared_metric']}'"
                    ),
                    severity="warning",
                    metric_name="objective_metric_alignment",
                    metric_value=misalignment,
                    interpretation=(
                        f"The declared training objective '{misalignment['declared_objective']}' is a "
                        f"point-regression loss, but the declared evaluation metric "
                        f"'{misalignment['declared_metric']}' is quantile-aware. Gneiting (2011, JASA): the "
                        "scoring function must match the forecasting task - scoring a point forecast with a "
                        "quantile metric (or vice versa) invites 'grossly misguided inferences'."
                    ),
                    recommended_action=(
                        "loss-metric misalignment: quantile evaluation requires a quantile-consistent training "
                        "objective. Either train with a quantile/pinball objective over the quantile grid, or "
                        "evaluate with an MSE-compatible metric (RMSE/MAE/MASE/RMSSE). Tweedie-trained models "
                        "evaluated with RMSSE/MASE/WSPL are standard M5-winner practice and are never flagged."
                    ),
                    affected_columns=[],
                )
            )

        # 3f. Wave 1 (Item 3): per-quantile empirical-vs-nominal coverage with an
        #     overconfidence warning. The harness mandates pinball/WIS in prose
        #     (gate 07); this audit computes the calibration those scores imply.
        coverage_ctx = self._audit_quantile_coverage(profile, rows)
        if coverage_ctx is not None:
            coverage_metric: dict[str, Any] = dict(coverage_ctx)
            coverage_metric.pop("status", None)
            if coverage_ctx["status"] == "computed":
                table = coverage_ctx["coverage_table"]
                worst_row = max(table, key=lambda row: row["nominal"] - row["empirical"])
                overconfident = bool(coverage_ctx["overconfident"])
                findings.append(
                    _make_finding(
                        finding_id="ts_finding_quantile_coverage_calibration",
                        title=(
                            f"Quantile Coverage Calibration: {'systematic OVERCONFIDENCE' if overconfident else 'within tolerance'} "
                            f"(worst quantile shortfall {coverage_ctx['worst_under_gap_pp']:.1f}pp)"
                        ),
                        severity="warning" if overconfident else "insight",
                        metric_name="quantile_coverage_calibration",
                        metric_value=coverage_metric,
                        interpretation=(
                            f"Dollar-weighted empirical coverage of the {len(table)} quantile forecast column(s) "
                            f"against actuals in `{coverage_ctx['actual_column']}` "
                            f"({coverage_ctx['effective_obs']} nonzero-volume observation(s) of "
                            f"{coverage_ctx['rows_with_actuals']} row(s) with actuals): "
                            + "; ".join(
                                f"q={row['quantile']:g} nominal {row['nominal']:.3f} vs empirical "
                                f"{row['empirical']:.3f} ({row['gap_pp']:+.2f}pp)"
                                for row in table
                            )
                            + "."
                            + (
                                " The predictive intervals are systematically too tight: the worst quantile "
                                f"({worst_row['quantile']:g}) is {coverage_ctx['worst_under_gap_pp']:.1f}pp short of "
                                "nominal. M5-Uncertainty documented exactly this failure mode: systematic "
                                f"overconfidence with grand miscalibration ~ {_COVERAGE_M5U_GRAND_MISCALIBRATION_PCT:g}% "
                                f"(worst series {_COVERAGE_M5U_WORST_MISCALIBRATION_PCT:g}%) - a bias pinball/WIS "
                                "scores alone never make legible. Coverage is volume-weighted like WSPL, so "
                                "structural-zero rows never flatter the low quantiles."
                                if overconfident
                                else " Every quantile sits within the "
                                f"{_COVERAGE_OVERCONFIDENCE_GAP_PP:g}pp overconfidence band of its nominal "
                                "coverage (or over-covers it); keep reporting this table on every probabilistic "
                                "evaluation."
                                + (
                                    " Note: the overconfidence warning is suppressed - fewer than "
                                    f"{_COVERAGE_MIN_EFFECTIVE_OBS} nonzero-volume observations make coverage "
                                    "noise, not evidence."
                                    if "warning_suppressed_small_sample" in coverage_ctx
                                    else ""
                                )
                            )
                        ),
                        recommended_action=(
                            "Recalibrate before shipping any interval: refit or rescale the quantile spread on "
                            "rolling-origin validation (conformal or quantile-regression recalibration), re-check "
                            "empirical-vs-nominal coverage per quantile and per hierarchy level, and attach the "
                            "coverage table to every probabilistic score report. Never recalibrate against the "
                            "holdout itself - use past origins only."
                            if overconfident
                            else "Keep computing empirical-vs-nominal coverage per quantile (and per level) on "
                            "every probabilistic evaluation; a score table without a coverage table cannot "
                            "expose overconfidence."
                        ),
                        affected_columns=[coverage_ctx["actual_column"]],
                    )
                )
            else:
                reasons = {
                    "no_quantile_columns": "a probabilistic context is declared but no quantile/interval columns ship in the rows",
                    "no_parseable_quantile_levels": "quantile column(s) exist but no column name carries a parseable quantile level",
                    "no_actuals": "quantile forecast columns ship without actual values on the same rows (forecast-only payload)",
                    "no_complete_rows": "no row carries both a parseable actual and every quantile value",
                    "all_zero_volume": "every actual is zero, so dollar-weighted coverage has no volume to weigh",
                }
                findings.append(
                    _make_finding(
                        finding_id="ts_finding_quantile_coverage_calibration",
                        title="Quantile Coverage Not Computable - Empirical Coverage Reporting Mandated",
                        severity="insight",
                        metric_name="quantile_coverage_calibration",
                        metric_value=coverage_metric,
                        interpretation=(
                            f"Probabilistic forecast context detected "
                            f"({len(coverage_ctx.get('quantile_columns', []))} quantile column(s), "
                            f"{len(coverage_ctx.get('interval_columns', []))} interval column(s)) but coverage is "
                            f"not computable: {reasons.get(coverage_ctx['reason'], coverage_ctx['reason'])}. "
                            "Honest gap, not a pass: the M5-Uncertainty field was systematically overconfident "
                            f"(grand miscalibration ~ {_COVERAGE_M5U_GRAND_MISCALIBRATION_PCT:g}%, worst series "
                            f"{_COVERAGE_M5U_WORST_MISCALIBRATION_PCT:g}%) and only per-quantile empirical coverage "
                            "exposes it."
                        ),
                        recommended_action=(
                            "coverage not computable - mandate empirical coverage reporting: join the realized "
                            "actuals to the quantile forecast rows (or ship them together) and report "
                            "empirical-vs-nominal coverage per quantile and per hierarchy level, volume-weighted, "
                            "before any interval forecast is trusted or scored."
                        ),
                        affected_columns=list(coverage_ctx.get("quantile_columns", []))[:9],
                    )
                )

        # 3g. Wave 2 (Item 2): reconciliation availability advisory. The MinT
        #     machinery now exists (studio/reconciliation.py: summing matrix,
        #     OLS/structural-WLS projections, Ledoit-Wolf-style shrinkage
        #     covariance, benchmark_reconciliation). The harness stays
        #     benchmark-first: the finding ADVISES, never mandates a winner,
        #     and TS_GATE_08's coherence CHECK stays independent of this FIX -
        #     an incoherent hierarchy must still trip gate 08 even when
        #     reconciliation exists (reconciling garbage base forecasts yields
        #     confidently coherent garbage).
        reconciliation_ctx = self._audit_hierarchical_coherence(profile, rows, temporal_cols=axis_cols)
        if reconciliation_ctx is not None:
            hierarchy_display = reconciliation_ctx["hierarchy_columns"][:4] or ["(unkeyed)"]
            findings.append(
                _make_finding(
                    finding_id="ts_finding_mint_reconciliation_available",
                    title=(
                        "Hierarchical Reconciliation Available - Benchmark OLS/WLS/MinT "
                        "Against Bottom-Up Before Adopting"
                    ),
                    severity="insight",
                    metric_name="reconciliation_available",
                    metric_value={
                        "hierarchy_mode": reconciliation_ctx["mode"],
                        "hierarchy_columns": list(reconciliation_ctx["hierarchy_columns"][:8]),
                        "methods": ["bottom_up", "ols", "wls", "mint_shrink"],
                        "module": "studio/reconciliation.py",
                        "metadata_convention": ["level_column", "level_columns"],
                        "fpp3_all_series_mase": dict(_FPP3_RECONCILIATION_MASE),
                    },
                    interpretation=(
                        f"Hierarchical context detected (mode '{reconciliation_ctx['mode']}' over "
                        f"{', '.join(hierarchy_display)}): independent per-series forecasts can be made "
                        "coherent by reconciliation. Wickramasuriya, Athanasopoulos & Hyndman (2019, "
                        "JASA): optimal trace-minimization reconciliation 'should always be preferred' - "
                        "on the FPP3 Australian-tourism test set the all-series MASE ordering was "
                        "MinT-shrink 0.98 < OLS 1.03 < base 1.04 < bottom-up 1.08, and ALL pure "
                        "top-down methods are biased (their aggregate forecast is never the sum of "
                        "their bottom forecasts). But FPP3's own examples split (MinT best in one, "
                        "OLS best in another) - do not assume MinT wins."
                    ),
                    recommended_action=(
                        "reconciliation available - benchmark before adopting: run base vs bottom-up "
                        "vs OLS vs WLS vs MinT(shrinkage) per hierarchy level before shipping any "
                        "single one (studio/reconciliation.py: Hierarchy.from_level_columns / "
                        "benchmark_reconciliation; declare the hierarchy with the same "
                        "level_column/level_columns metadata convention the coverage audit uses, or "
                        "pass an explicit summing matrix). MinT can WORSEN per-level accuracy when "
                        "the base forecasts are strong at the leaves, and reconciling garbage base "
                        "forecasts yields confidently coherent garbage. TS_GATE_08's coherence CHECK "
                        "stays independent of this FIX: an incoherent hierarchy must still trip gate "
                        "08 (repair the aggregation ETL first) - reconciliation never repairs "
                        "incoherent DATA."
                    ),
                    affected_columns=list(reconciliation_ctx["hierarchy_columns"][:5]),
                )
            )

        # 4. Rossmann Closed-Store Sales Anomaly (Open == 0 and Sales > 0) & Rolling MAD Outlier Spike Scan
        open_col = next(
            (c.name for c in profile.columns if c.name.lower() in {"open", "is_open", "store_open"}),
            None,
        )
        sales_col = next(
            (c.name for c in profile.columns if c.name.lower() in {"sales", "unit_sales", "demand", "demand_qty", "y", "revenue"}),
            target_cols[0] if target_cols else None,
        )
        closed_store_positive_sales = 0
        closed_store_zero_sales = 0
        if open_col and sales_col and rows:
            for r in rows:
                o_val = _clean_number(r.get(open_col))
                s_val = _clean_number(r.get(sales_col))
                if o_val is not None and o_val == 0.0 and s_val is not None:
                    if s_val > 0.0:
                        closed_store_positive_sales += 1
                    else:
                        closed_store_zero_sales += 1

        mad_outlier_count = 0
        max_mad_z = 0.0
        if len(series_vals) >= 3:
            med = statistics.median(series_vals)
            abs_devs = [abs(v - med) for v in series_vals]
            mad = statistics.median(abs_devs)
            scale = (1.4826 * mad) if mad > 1e-9 else (statistics.pstdev(series_vals) or 1.0)
            for v in series_vals:
                z = abs(v - med) / max(scale, 1e-9)
                if z > max_mad_z:
                    max_mad_z = z
                if z > 3.5:
                    mad_outlier_count += 1

        if open_col or series_vals:
            anom_sev = (
                "critical"
                if closed_store_positive_sales > 0
                else ("warning" if (mad_outlier_count > 0 or closed_store_zero_sales > 0) else "insight")
            )
            affected_anom_cols = [c for c in [open_col, sales_col] if c is not None]
            findings.append(
                _make_finding(
                    finding_id="TS_FINDING_04_CLOSED_STORE_AND_MAD_OUTLIERS",
                    title="Rossmann Closed-Store Masking & Robust MAD Outlier Spike Audit",
                    severity=anom_sev,
                    metric_name="closed_store_and_mad_outliers",
                    metric_value={
                        "closed_store_positive_sales_anomalies": closed_store_positive_sales,
                        "closed_store_structural_zeros": closed_store_zero_sales,
                        "mad_outlier_spike_count": mad_outlier_count,
                        "max_robust_mad_zscore": round(max_mad_z, 3),
                    },
                    interpretation=(
                        f"Found {closed_store_positive_sales} anomalous row(s) with Open==0 and Sales>0, "
                        f"{closed_store_zero_sales} structural closed-store zero row(s), and "
                        f"{mad_outlier_count} extreme spike(s) exceeding 3.5 * MAD (max robust z={max_mad_z:.2f})."
                    ),
                    recommended_action=(
                        "Mask `Open == 0` structural zero days out of training and enforce hard post-processing "
                        "`y_hat = 0` when `Open == 0`; winsorize >3.5 MAD transient spikes before computing rolling lags."
                    ),
                    affected_columns=affected_anom_cols,
                )
            )

        return findings

    def get_competition_insights(self, sub_domain: str) -> list[CompetitionInsight]:
        """Return competition-proven time-series techniques prioritized for the sub-domain."""
        insights = [ins.model_copy(deep=True) for ins in COMPETITION_INSIGHTS_LIBRARY]
        if sub_domain == "telemetry_iot_and_anomaly_detection":
            insights.sort(key=lambda x: 0 if "ASHRAE" in x.source_competition_or_benchmark else 1)
        elif sub_domain == "macro_and_financial_timeseries":
            insights.sort(key=lambda x: 0 if "Crypto" in x.source_competition_or_benchmark else 1)
        return insights

    def get_step_by_step_workflow(self, sub_domain: str) -> list[str]:
        """Return the step-by-step execution workflow for the detected sub-domain."""
        sub_cfg = SUB_DOMAINS.get(sub_domain, SUB_DOMAINS["demand_and_hierarchical_forecasting"])
        return list(sub_cfg["workflow"])
