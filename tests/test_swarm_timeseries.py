"""Swarm benchmark: 20 famous time-series datasets (M5 x4, Rossmann x2, Favorita, M4, PJM,
UCI Power, Box-Jenkins Airline, SILSO Sunspots, Beijing PM2.5, Bitcoin, Stock Index,
Wikipedia Traffic, Intermittent Spare Parts, IoT Telemetry, FX Rates, GEFCom2014) with
rotated flaw-injection ground truth. Uses the orchestrator end-to-end and asserts the harness
ACTUALLY detects each injected flaw (routing, sub-domain, gates, findings, what_to_ignore).

Round 3: 8 typed gates — the original 6 plus TS_GATE_07_PROBABILISTIC_EVALUATION (pinball/WIS
mandate on quantile columns) and TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE
(Total == sum(children), cross-series duplication/lead-lag). Wide d_1..d_k M5 grids are audited
as calendar axes (missing cells, duplicate/gapped day indices, pre-launch zero streaks), and
TS_GATE_03 emits a concrete walk-forward CV plan when a forecast horizon is declared.

Round 5 REAL-DATA FIX: regression tests at the bottom reproduce the exact schemas of the four
real validation datasets (benchmark/real_data/timeseries_validation.json) and pin the fixed
behaviors: pm2.5 canonical-token target selection (P1-7), composite date-part axis (P1-8/P1-9),
'YYYY-MM' monthly grid verification (P1-2), ADF/KPSS cap 5000 + 5s budget guard (P1-5),
finding-vs-gate weekend-exemption consistency (P1-4), and the minimal canonical two-column
series affinity floor (P1-6).

Round 7 (P3 honesty + P1.6 ts temporal mandate): sMAPE banned from all output (FPP3 does not
recommend it either), LOW-bar benchmark honesty (M5 7.5% of 2,666 vs ETS/ARIMA) in gate 07 /
TS_06 / CV-plan finding, adversarial-validation (train-vs-test AUC) line in the CV-plan emitter,
agent-report random-split veto on timestamped panels, ts_finding_fm_pretraining_overlap
(TSFM pretraining-overlap + LLM-backtest caveat), MinT benchmark-not-assume wording, and the
cross-series split-by-time note on shared-date panels (arXiv 2510.13654).

Wave 0 (TS batch): fold-std as a decision metric (per-horizon mae_std in the forecast
benchmark, M5-winner fold-std mandate in the CV-plan finding, declared cv_fold_scores
metadata -> ts_finding_cv_fold_stability + ts_finding_cv_submission_drift), DLinear baseline
row in benchmark_forecast, TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF (Tan et al., NeurIPS
2024: 26/26, ~12,000x fewer parameters; passes only with declared baseline_skill evidence —
gate count moves 8 -> 9), K&H refined intermittency rule reported alongside the primary SBC
label (never reclassifying), MAAPE (Kim & Kim 2016) in the zero-inflation vocabulary, and the
Gneiting (2011) objective-vs-metric misalignment warning (MSE-trained + pinball-evaluated).

Wave 1 (TS batch): TS_GATE_10_SKILL_VS_BASELINE_FAMILY (the universal M5 7.5%/92.5% rule —
only 7.5% of the 5,507 M5-Accuracy teams beat the ES_bu bottom-level exponential-smoothing
benchmark, 92.5% did not; ANY declared forecast_model needs baseline_skill evidence or
computed skill rows — gate count moves 9 -> 10), and ts_finding_quantile_coverage_calibration
(dollar-weighted per-quantile empirical-vs-nominal coverage with an overconfidence warning
beyond 2pp, citing the M5-U grand miscalibration ~ -4.6% / worst -15%). The SES/Holt/Damped/
Comb + ES_bu benchmark rows live in tests/test_wave1_ts_upgrades.py with the WIS tests.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)
from services.timeseries_harness.harness import TimeSeriesHarness

ORCHESTRATOR = HarnessOrchestrator()
TS_HARNESS = TimeSeriesHarness()

SUB_DEMAND = "demand_and_hierarchical_forecasting"
SUB_TELEMETRY = "telemetry_iot_and_anomaly_detection"
SUB_MACRO = "macro_and_financial_timeseries"


# ---------------------------------------------------------------------------
# 15 benchmark datasets modeled on famous real-world time-series sources
# ---------------------------------------------------------------------------

SWARM_TS_DATASETS: list[dict[str, Any]] = [
    {
        # Kaggle M5 Forecasting Accuracy (Walmart) — wide d_1..d_6 daily grid.
        "name": "m5_walmart_demand",
        "modeled_after": "Kaggle M5 Forecasting Accuracy (Walmart hierarchical demand)",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "zero_inflation",
        "expected_detection": "TS_GATE_04 MAPE-trap failure + Syntetos-Boylan Intermittent finding",
        "metadata": {},
        "rows": [
            {"item_id": "HOBBIES_1_001", "dept_id": "HOBBIES_1", "cat_id": "HOBBIES", "store_id": "CA_1", "state_id": "CA", "wm_yr_wk": 11601, "sell_price": 8.26, "snap_CA": 1, "d_1": 0, "d_2": 0, "d_3": 1, "d_4": 0, "d_5": 0, "d_6": 0},
            {"item_id": "HOBBIES_1_002", "dept_id": "HOBBIES_1", "cat_id": "HOBBIES", "store_id": "CA_1", "state_id": "CA", "wm_yr_wk": 11601, "sell_price": 4.33, "snap_CA": 0, "d_1": 0, "d_2": 0, "d_3": 0, "d_4": 0, "d_5": 0, "d_6": 2},
            {"item_id": "HOBBIES_1_003", "dept_id": "HOBBIES_1", "cat_id": "HOBBIES", "store_id": "CA_1", "state_id": "CA", "wm_yr_wk": 11601, "sell_price": 2.19, "snap_CA": 1, "d_1": 1, "d_2": 0, "d_3": 0, "d_4": 0, "d_5": 0, "d_6": 0},
            {"item_id": "HOBBIES_1_004", "dept_id": "HOBBIES_1", "cat_id": "HOBBIES", "store_id": "CA_1", "state_id": "CA", "wm_yr_wk": 11601, "sell_price": 6.42, "snap_CA": 0, "d_1": 0, "d_2": 0, "d_3": 0, "d_4": 0, "d_5": 0, "d_6": 0},
            {"item_id": "HOBBIES_1_005", "dept_id": "HOBBIES_1", "cat_id": "HOBBIES", "store_id": "CA_1", "state_id": "CA", "wm_yr_wk": 11601, "sell_price": 3.98, "snap_CA": 1, "d_1": 0, "d_2": 3, "d_3": 0, "d_4": 0, "d_5": 1, "d_6": 0},
            {"item_id": "HOBBIES_1_006", "dept_id": "HOBBIES_1", "cat_id": "HOBBIES", "store_id": "CA_1", "state_id": "CA", "wm_yr_wk": 11601, "sell_price": 5.17, "snap_CA": 0, "d_1": 0, "d_2": 0, "d_3": 0, "d_4": 0, "d_5": 0, "d_6": 0},
            {"item_id": "HOBBIES_1_007", "dept_id": "HOBBIES_1", "cat_id": "HOBBIES", "store_id": "CA_1", "state_id": "CA", "wm_yr_wk": 11601, "sell_price": 9.84, "snap_CA": 1, "d_1": 2, "d_2": 0, "d_3": 0, "d_4": 0, "d_5": 0, "d_6": 0},
            {"item_id": "HOBBIES_1_008", "dept_id": "HOBBIES_1", "cat_id": "HOBBIES", "store_id": "CA_1", "state_id": "CA", "wm_yr_wk": 11601, "sell_price": 7.55, "snap_CA": 0, "d_1": 0, "d_2": 0, "d_3": 0, "d_4": 1, "d_5": 0, "d_6": 0},
        ],
    },
    {
        # Kaggle Rossmann Store Sales — closed-store anomaly + concurrent Customers.
        "name": "rossman_store_sales",
        "modeled_after": "Kaggle Rossmann Store Sales",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "closed_store_positive_sales + unlagged_customers",
        "expected_detection": "TS_FINDING_04 critical closed-store anomaly + Customers in what_to_ignore",
        "metadata": {},
        "rows": [
            {"Store": 1, "DayOfWeek": 3, "Date": "2026-07-01", "Sales": 5263.0, "Customers": 555, "Open": 1, "Promo": 1, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 1, "DayOfWeek": 4, "Date": "2026-07-02", "Sales": 5811.0, "Customers": 610, "Open": 1, "Promo": 1, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 1, "DayOfWeek": 5, "Date": "2026-07-03", "Sales": 4312.0, "Customers": 442, "Open": 1, "Promo": 0, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 1, "DayOfWeek": 6, "Date": "2026-07-04", "Sales": 5230.0, "Customers": 612, "Open": 0, "Promo": 0, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 1, "DayOfWeek": 7, "Date": "2026-07-05", "Sales": 0.0, "Customers": 0, "Open": 0, "Promo": 0, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 1, "DayOfWeek": 1, "Date": "2026-07-06", "Sales": 6942.0, "Customers": 738, "Open": 1, "Promo": 1, "StateHoliday": "0", "SchoolHoliday": 1},
            {"Store": 2, "DayOfWeek": 3, "Date": "2026-07-01", "Sales": 8120.0, "Customers": 821, "Open": 1, "Promo": 1, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 2, "DayOfWeek": 4, "Date": "2026-07-02", "Sales": 7842.0, "Customers": 795, "Open": 1, "Promo": 1, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 2, "DayOfWeek": 5, "Date": "2026-07-03", "Sales": 7221.0, "Customers": 730, "Open": 1, "Promo": 0, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 2, "DayOfWeek": 6, "Date": "2026-07-04", "Sales": 6987.0, "Customers": 705, "Open": 1, "Promo": 0, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 2, "DayOfWeek": 7, "Date": "2026-07-05", "Sales": 0.0, "Customers": 0, "Open": 0, "Promo": 0, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 2, "DayOfWeek": 1, "Date": "2026-07-06", "Sales": 8890.0, "Customers": 902, "Open": 1, "Promo": 1, "StateHoliday": "0", "SchoolHoliday": 1},
        ],
    },
    {
        # Kaggle Corporación Favorita Grocery Sales — negative returns + oil price covariate.
        "name": "favorita_grocery_sales",
        "modeled_after": "Kaggle Corporación Favorita Grocery Sales",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "negative_demand_values (returns) + unlagged exogenous oil price",
        "expected_detection": "TS_GATE_04 failure on non-positive unit_sales + TS_GATE_05 oil/transactions lag mandate",
        "metadata": {},
        "rows": [
            {"date": "2026-02-01", "store_nbr": 44, "item_nbr": 105574, "unit_sales": 18.0, "onpromotion": 1, "dcoilwtico": 74.5, "transactions": 1840, "is_holiday": 0},
            {"date": "2026-02-02", "store_nbr": 44, "item_nbr": 105574, "unit_sales": 12.0, "onpromotion": 0, "dcoilwtico": 75.1, "transactions": 1720, "is_holiday": 0},
            {"date": "2026-02-03", "store_nbr": 44, "item_nbr": 105574, "unit_sales": -2.5, "onpromotion": 0, "dcoilwtico": 73.8, "transactions": 1655, "is_holiday": 1},
            {"date": "2026-02-04", "store_nbr": 44, "item_nbr": 105574, "unit_sales": 0.0, "onpromotion": 0, "dcoilwtico": 74.0, "transactions": 1790, "is_holiday": 0},
            {"date": "2026-02-05", "store_nbr": 44, "item_nbr": 105574, "unit_sales": 34.0, "onpromotion": 1, "dcoilwtico": 72.9, "transactions": 1935, "is_holiday": 0},
            {"date": "2026-02-01", "store_nbr": 50, "item_nbr": 150058, "unit_sales": 8.0, "onpromotion": 0, "dcoilwtico": 74.5, "transactions": 2210, "is_holiday": 0},
            {"date": "2026-02-02", "store_nbr": 50, "item_nbr": 150058, "unit_sales": 6.5, "onpromotion": 0, "dcoilwtico": 75.1, "transactions": 2180, "is_holiday": 0},
            {"date": "2026-02-03", "store_nbr": 50, "item_nbr": 150058, "unit_sales": 0.0, "onpromotion": 0, "dcoilwtico": 73.8, "transactions": 2050, "is_holiday": 1},
            {"date": "2026-02-04", "store_nbr": 50, "item_nbr": 150058, "unit_sales": 11.0, "onpromotion": 1, "dcoilwtico": 74.0, "transactions": 2290, "is_holiday": 0},
            {"date": "2026-02-05", "store_nbr": 50, "item_nbr": 150058, "unit_sales": 9.0, "onpromotion": 0, "dcoilwtico": 72.9, "transactions": 2145, "is_holiday": 0},
        ],
    },
    {
        # M4 Forecasting Competition (quarterly subset) — multi-series panel.
        "name": "m4_competition_quarterly",
        "modeled_after": "Makridakis M4 Forecasting Competition (Quarterly series)",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "random_kfold + shuffle=True metadata (random-split temporal leakage)",
        "expected_detection": "TS_GATE_03 failure mandating walk-forward / temporal CV; series_id grouping guidance",
        "metadata": {"cv_strategy": "random_kfold", "shuffle": True, "forecast_horizon": 8},
        "rows": [
            {"series_id": "Q1001", "m4_category": "Macro", "period": "2024Q1", "value": 812.4, "seasonal_period": 4, "horizon": 8, "mase_baseline": 780.2, "detrended_value": -2.1},
            {"series_id": "Q1001", "m4_category": "Macro", "period": "2024Q2", "value": 828.7, "seasonal_period": 4, "horizon": 8, "mase_baseline": 795.1, "detrended_value": 1.3},
            {"series_id": "Q1001", "m4_category": "Macro", "period": "2024Q3", "value": 845.2, "seasonal_period": 4, "horizon": 8, "mase_baseline": 810.3, "detrended_value": 2.8},
            {"series_id": "Q1001", "m4_category": "Macro", "period": "2024Q4", "value": 861.9, "seasonal_period": 4, "horizon": 8, "mase_baseline": 826.7, "detrended_value": 4.2},
            {"series_id": "Q1002", "m4_category": "Micro", "period": "2024Q1", "value": 45.2, "seasonal_period": 4, "horizon": 8, "mase_baseline": 42.1, "detrended_value": -1.4},
            {"series_id": "Q1002", "m4_category": "Micro", "period": "2024Q2", "value": 52.8, "seasonal_period": 4, "horizon": 8, "mase_baseline": 45.2, "detrended_value": 1.8},
            {"series_id": "Q1002", "m4_category": "Micro", "period": "2024Q3", "value": 61.4, "seasonal_period": 4, "horizon": 8, "mase_baseline": 52.8, "detrended_value": 3.1},
            {"series_id": "Q1002", "m4_category": "Micro", "period": "2024Q4", "value": 58.9, "seasonal_period": 4, "horizon": 8, "mase_baseline": 61.4, "detrended_value": -0.7},
            {"series_id": "Q1003", "m4_category": "Industry", "period": "2024Q1", "value": 1200.5, "seasonal_period": 4, "horizon": 8, "mase_baseline": 1150.0, "detrended_value": -12.4},
            {"series_id": "Q1003", "m4_category": "Industry", "period": "2024Q2", "value": 1180.2, "seasonal_period": 4, "horizon": 8, "mase_baseline": 1200.5, "detrended_value": -31.1},
            {"series_id": "Q1003", "m4_category": "Industry", "period": "2024Q3", "value": 1352.7, "seasonal_period": 4, "horizon": 8, "mase_baseline": 1180.2, "detrended_value": 45.6},
            {"series_id": "Q1003", "m4_category": "Industry", "period": "2024Q4", "value": 1402.1, "seasonal_period": 4, "horizon": 8, "mase_baseline": 1352.7, "detrended_value": 97.3},
        ],
    },
    {
        # PJM Interconnection hourly load — irregular grid (missing hours).
        "name": "pjm_energy_load",
        "modeled_after": "PJM Interconnection Hourly Energy Consumption (Kaggle hourly-energy-consumption)",
        "expected_sub_domain": SUB_TELEMETRY,
        "flaw_injected": "irregular timestamp grid (3-hour gap / 2 missing periods)",
        "expected_detection": "TS_GATE_06 grid-completeness failure + TS_FINDING_02 gap audit",
        "metadata": {},
        "rows": [
            {"timestamp": "2026-07-15 14:00:00", "hour_of_day": 14, "load_mw": 68400.0, "day_ahead_lmp": 45.2, "real_time_lmp": 48.9, "temp_f": 98.4, "wind_gen_mw": 14200.0, "lag_24h_load": 66100.0},
            {"timestamp": "2026-07-15 15:00:00", "hour_of_day": 15, "load_mw": 71900.0, "day_ahead_lmp": 58.0, "real_time_lmp": 72.5, "temp_f": 101.2, "wind_gen_mw": 12800.0, "lag_24h_load": 69200.0},
            {"timestamp": "2026-07-15 16:00:00", "hour_of_day": 16, "load_mw": 74850.0, "day_ahead_lmp": 85.0, "real_time_lmp": 142.0, "temp_f": 103.5, "wind_gen_mw": 11100.0, "lag_24h_load": 71500.0},
            {"timestamp": "2026-07-15 19:00:00", "hour_of_day": 19, "load_mw": 75600.0, "day_ahead_lmp": 92.0, "real_time_lmp": 168.4, "temp_f": 102.9, "wind_gen_mw": 10500.0, "lag_24h_load": 72100.0},
            {"timestamp": "2026-07-15 20:00:00", "hour_of_day": 20, "load_mw": 73100.0, "day_ahead_lmp": 88.5, "real_time_lmp": 121.0, "temp_f": 101.7, "wind_gen_mw": 11200.0, "lag_24h_load": 73500.0},
            {"timestamp": "2026-07-15 21:00:00", "hour_of_day": 21, "load_mw": 70400.0, "day_ahead_lmp": 74.3, "real_time_lmp": 95.2, "temp_f": 100.8, "wind_gen_mw": 11900.0, "lag_24h_load": 72800.0},
            {"timestamp": "2026-07-15 22:00:00", "hour_of_day": 22, "load_mw": 66800.0, "day_ahead_lmp": 61.8, "real_time_lmp": 70.4, "temp_f": 99.5, "wind_gen_mw": 12600.0, "lag_24h_load": 70100.0},
            {"timestamp": "2026-07-15 23:00:00", "hour_of_day": 23, "load_mw": 61200.0, "day_ahead_lmp": 54.1, "real_time_lmp": 58.7, "temp_f": 97.9, "wind_gen_mw": 13100.0, "lag_24h_load": 67500.0},
            {"timestamp": "2026-07-16 00:00:00", "hour_of_day": 0, "load_mw": 54800.0, "day_ahead_lmp": 49.6, "real_time_lmp": 47.2, "temp_f": 96.2, "wind_gen_mw": 13800.0, "lag_24h_load": 63500.0},
            {"timestamp": "2026-07-16 01:00:00", "hour_of_day": 1, "load_mw": 51200.0, "day_ahead_lmp": 46.9, "real_time_lmp": 44.8, "temp_f": 95.4, "wind_gen_mw": 14400.0, "lag_24h_load": 60100.0},
        ],
    },
    {
        # UCI Individual Household Electric Power Consumption — duplicate meter reading.
        "name": "uci_household_electric_power",
        "modeled_after": "UCI Individual Household Electric Power Consumption (2006-2010 minute data)",
        "expected_sub_domain": SUB_TELEMETRY,
        "flaw_injected": "duplicate timestamps (repeated meter reading minute)",
        "expected_detection": "TS_GATE_02 duplicate blocker + TS_FINDING_02 duplicate_key_count >= 1 (critical)",
        "metadata": {},
        "rows": [
            {"datetime": "2026-12-16 17:24:00", "Global_active_power": 4.216, "Global_reactive_power": 0.418, "Voltage": 235.25, "Global_intensity": 18.4, "Sub_metering_1": 1.0, "Sub_metering_2": 0.0, "Sub_metering_3": 17.0},
            {"datetime": "2026-12-16 17:25:00", "Global_active_power": 3.828, "Global_reactive_power": 0.398, "Voltage": 235.91, "Global_intensity": 16.8, "Sub_metering_1": 0.0, "Sub_metering_2": 2.0, "Sub_metering_3": 17.0},
            {"datetime": "2026-12-16 17:26:00", "Global_active_power": 3.486, "Global_reactive_power": 0.388, "Voltage": 236.12, "Global_intensity": 15.2, "Sub_metering_1": 1.0, "Sub_metering_2": 1.0, "Sub_metering_3": 16.0},
            {"datetime": "2026-12-16 17:27:00", "Global_active_power": 3.622, "Global_reactive_power": 0.392, "Voltage": 235.68, "Global_intensity": 15.7, "Sub_metering_1": 1.0, "Sub_metering_2": 1.0, "Sub_metering_3": 17.0},
            {"datetime": "2026-12-16 17:28:00", "Global_active_power": 4.152, "Global_reactive_power": 0.404, "Voltage": 234.95, "Global_intensity": 17.9, "Sub_metering_1": 2.0, "Sub_metering_2": 0.0, "Sub_metering_3": 18.0},
            {"datetime": "2026-12-16 17:28:00", "Global_active_power": 4.210, "Global_reactive_power": 0.410, "Voltage": 234.82, "Global_intensity": 18.1, "Sub_metering_1": 2.0, "Sub_metering_2": 1.0, "Sub_metering_3": 17.0},
            {"datetime": "2026-12-16 17:29:00", "Global_active_power": 3.918, "Global_reactive_power": 0.396, "Voltage": 235.14, "Global_intensity": 17.1, "Sub_metering_1": 1.0, "Sub_metering_2": 0.0, "Sub_metering_3": 17.0},
            {"datetime": "2026-12-16 17:30:00", "Global_active_power": 3.650, "Global_reactive_power": 0.390, "Voltage": 235.44, "Global_intensity": 15.9, "Sub_metering_1": 1.0, "Sub_metering_2": 2.0, "Sub_metering_3": 16.0},
            {"datetime": "2026-12-16 17:31:00", "Global_active_power": 3.782, "Global_reactive_power": 0.394, "Voltage": 235.71, "Global_intensity": 16.4, "Sub_metering_1": 0.0, "Sub_metering_2": 1.0, "Sub_metering_3": 17.0},
            {"datetime": "2026-12-16 17:32:00", "Global_active_power": 3.601, "Global_reactive_power": 0.388, "Voltage": 235.98, "Global_intensity": 15.6, "Sub_metering_1": 1.0, "Sub_metering_2": 1.0, "Sub_metering_3": 17.0},
        ],
    },
    {
        # Box-Jenkins Airline Passengers — trending, multiplicative seasonality.
        "name": "airline_passengers_box_jenkins",
        "modeled_after": "Box & Jenkins International Airline Passengers (1949-1960 monthly)",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "non_stationarity (upward trend + multiplicative seasonality on untransformed levels)",
        "expected_detection": "TS_FINDING_03 non_stationary_flag=True with ADF/KPSS differencing guidance",
        "metadata": {},
        "rows": [
            {"month": "1949-01", "passengers": 112, "year": 1949, "month_num": 1, "log_passengers": 4.718, "seasonal_index_12": 0.92, "trend_component": 126.0, "lag_12_passengers": 104, "rolling_mean_12": 126.7},
            {"month": "1949-02", "passengers": 118, "year": 1949, "month_num": 2, "log_passengers": 4.771, "seasonal_index_12": 0.90, "trend_component": 127.5, "lag_12_passengers": 115, "rolling_mean_12": 127.2},
            {"month": "1949-03", "passengers": 132, "year": 1949, "month_num": 3, "log_passengers": 4.883, "seasonal_index_12": 1.02, "trend_component": 128.9, "lag_12_passengers": 145, "rolling_mean_12": 128.0},
            {"month": "1949-04", "passengers": 129, "year": 1949, "month_num": 4, "log_passengers": 4.860, "seasonal_index_12": 0.98, "trend_component": 130.2, "lag_12_passengers": 150, "rolling_mean_12": 128.9},
            {"month": "1949-05", "passengers": 121, "year": 1949, "month_num": 5, "log_passengers": 4.796, "seasonal_index_12": 0.95, "trend_component": 131.6, "lag_12_passengers": 178, "rolling_mean_12": 129.7},
            {"month": "1949-06", "passengers": 135, "year": 1949, "month_num": 6, "log_passengers": 4.905, "seasonal_index_12": 1.05, "trend_component": 133.0, "lag_12_passengers": 163, "rolling_mean_12": 130.6},
            {"month": "1949-07", "passengers": 148, "year": 1949, "month_num": 7, "log_passengers": 4.997, "seasonal_index_12": 1.12, "trend_component": 134.4, "lag_12_passengers": 172, "rolling_mean_12": 131.5},
            {"month": "1949-08", "passengers": 148, "year": 1949, "month_num": 8, "log_passengers": 4.997, "seasonal_index_12": 1.12, "trend_component": 135.8, "lag_12_passengers": 178, "rolling_mean_12": 132.4},
            {"month": "1949-09", "passengers": 136, "year": 1949, "month_num": 9, "log_passengers": 4.913, "seasonal_index_12": 1.04, "trend_component": 137.2, "lag_12_passengers": 199, "rolling_mean_12": 133.3},
            {"month": "1949-10", "passengers": 119, "year": 1949, "month_num": 10, "log_passengers": 4.779, "seasonal_index_12": 0.88, "trend_component": 138.6, "lag_12_passengers": 199, "rolling_mean_12": 134.2},
            {"month": "1949-11", "passengers": 104, "year": 1949, "month_num": 11, "log_passengers": 4.644, "seasonal_index_12": 0.78, "trend_component": 140.0, "lag_12_passengers": 184, "rolling_mean_12": 135.1},
            {"month": "1949-12", "passengers": 118, "year": 1949, "month_num": 12, "log_passengers": 4.771, "seasonal_index_12": 0.88, "trend_component": 141.4, "lag_12_passengers": 162, "rolling_mean_12": 136.0},
            {"month": "1950-01", "passengers": 145, "year": 1950, "month_num": 1, "log_passengers": 4.977, "seasonal_index_12": 0.92, "trend_component": 142.8, "lag_12_passengers": 112, "rolling_mean_12": 136.9},
            {"month": "1950-02", "passengers": 150, "year": 1950, "month_num": 2, "log_passengers": 5.011, "seasonal_index_12": 0.90, "trend_component": 144.2, "lag_12_passengers": 118, "rolling_mean_12": 137.8},
            {"month": "1950-03", "passengers": 178, "year": 1950, "month_num": 3, "log_passengers": 5.182, "seasonal_index_12": 1.02, "trend_component": 145.6, "lag_12_passengers": 132, "rolling_mean_12": 138.7},
            {"month": "1950-04", "passengers": 163, "year": 1950, "month_num": 4, "log_passengers": 5.094, "seasonal_index_12": 0.98, "trend_component": 147.0, "lag_12_passengers": 129, "rolling_mean_12": 139.6},
            {"month": "1950-05", "passengers": 172, "year": 1950, "month_num": 5, "log_passengers": 5.147, "seasonal_index_12": 0.95, "trend_component": 148.4, "lag_12_passengers": 121, "rolling_mean_12": 140.5},
            {"month": "1950-06", "passengers": 178, "year": 1950, "month_num": 6, "log_passengers": 5.182, "seasonal_index_12": 1.05, "trend_component": 149.8, "lag_12_passengers": 135, "rolling_mean_12": 141.4},
            {"month": "1950-07", "passengers": 199, "year": 1950, "month_num": 7, "log_passengers": 5.293, "seasonal_index_12": 1.12, "trend_component": 151.2, "lag_12_passengers": 148, "rolling_mean_12": 142.3},
            {"month": "1950-08", "passengers": 199, "year": 1950, "month_num": 8, "log_passengers": 5.293, "seasonal_index_12": 1.12, "trend_component": 152.6, "lag_12_passengers": 148, "rolling_mean_12": 143.2},
        ],
    },
    {
        # SILSO World Data Center sunspot number — unsorted monthly rows.
        "name": "sunspots_monthly",
        "modeled_after": "SILSO WDC-SILSO Monthly Mean Total Sunspot Number",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "unsorted / out-of-order timestamp rows",
        "expected_detection": "TS_GATE_02 unsorted blocker + TS_FINDING_02 out_of_order_count >= 1 (critical)",
        "metadata": {},
        "rows": [
            {"date": "2025-08-01", "sunspot_count": 152.9, "std_dev": 0.9, "observed_days": 30, "provisional_flag": 1, "north_hemisphere": 88.1, "south_hemisphere": 64.8, "smoothed_13m": 147.4},
            {"date": "2025-05-01", "sunspot_count": 141.8, "std_dev": 0.7, "observed_days": 31, "provisional_flag": 0, "north_hemisphere": 82.4, "south_hemisphere": 59.4, "smoothed_13m": 145.2},
            {"date": "2025-06-01", "sunspot_count": 148.6, "std_dev": 0.8, "observed_days": 30, "provisional_flag": 0, "north_hemisphere": 85.2, "south_hemisphere": 63.4, "smoothed_13m": 146.1},
            {"date": "2025-07-01", "sunspot_count": 150.3, "std_dev": 0.8, "observed_days": 31, "provisional_flag": 0, "north_hemisphere": 86.7, "south_hemisphere": 63.6, "smoothed_13m": 146.8},
            {"date": "2025-09-01", "sunspot_count": 155.2, "std_dev": 1.0, "observed_days": 30, "provisional_flag": 1, "north_hemisphere": 89.5, "south_hemisphere": 65.7, "smoothed_13m": 148.3},
            {"date": "2025-01-01", "sunspot_count": 138.4, "std_dev": 0.6, "observed_days": 31, "provisional_flag": 0, "north_hemisphere": 80.1, "south_hemisphere": 58.3, "smoothed_13m": 143.9},
            {"date": "2025-02-01", "sunspot_count": 140.7, "std_dev": 0.7, "observed_days": 28, "provisional_flag": 0, "north_hemisphere": 81.3, "south_hemisphere": 59.4, "smoothed_13m": 144.3},
            {"date": "2025-03-01", "sunspot_count": 145.9, "std_dev": 0.7, "observed_days": 31, "provisional_flag": 0, "north_hemisphere": 84.0, "south_hemisphere": 61.9, "smoothed_13m": 144.7},
            {"date": "2025-04-01", "sunspot_count": 147.2, "std_dev": 0.8, "observed_days": 30, "provisional_flag": 0, "north_hemisphere": 84.8, "south_hemisphere": 62.4, "smoothed_13m": 145.0},
            {"date": "2025-10-01", "sunspot_count": 158.1, "std_dev": 1.1, "observed_days": 31, "provisional_flag": 1, "north_hemisphere": 91.2, "south_hemisphere": 66.9, "smoothed_13m": 149.6},
        ],
    },
    {
        # UCI Beijing PM2.5 — missing target values (sensor gaps).
        "name": "beijing_pm25",
        "modeled_after": "UCI Beijing PM2.5 (PRSA Data Set, Dongsi station)",
        "expected_sub_domain": SUB_TELEMETRY,
        "flaw_injected": "missing-value pattern in target (PM2.5 sensor dropouts)",
        "expected_detection": "TS_FINDING_05 target-gap missingness audit (warning, causal imputation guidance)",
        "metadata": {},
        "rows": [
            {"timestamp": "2026-01-08 00:00:00", "pm25": 142.0, "air_temperature": -2.1, "dew_point": -12.5, "pressure_hpa": 1028.0, "wind_speed": 1.2, "rain_hours": 0.0, "wind_dir_cbwd": "NW"},
            {"timestamp": "2026-01-08 01:00:00", "pm25": None, "air_temperature": -2.8, "dew_point": -13.1, "pressure_hpa": 1029.0, "wind_speed": 1.8, "rain_hours": 0.0, "wind_dir_cbwd": "NW"},
            {"timestamp": "2026-01-08 02:00:00", "pm25": 155.0, "air_temperature": -3.5, "dew_point": -13.8, "pressure_hpa": 1030.0, "wind_speed": 2.4, "rain_hours": 0.0, "wind_dir_cbwd": "NW"},
            {"timestamp": "2026-01-08 03:00:00", "pm25": 98.0, "air_temperature": -4.2, "dew_point": -14.2, "pressure_hpa": 1031.0, "wind_speed": 3.1, "rain_hours": 0.0, "wind_dir_cbwd": "NW"},
            {"timestamp": "2026-01-08 04:00:00", "pm25": None, "air_temperature": -4.8, "dew_point": -14.9, "pressure_hpa": 1032.0, "wind_speed": 2.7, "rain_hours": 0.0, "wind_dir_cbwd": "NW"},
            {"timestamp": "2026-01-08 05:00:00", "pm25": 87.0, "air_temperature": -5.1, "dew_point": -15.2, "pressure_hpa": 1031.0, "wind_speed": 5.6, "rain_hours": 0.2, "wind_dir_cbwd": "SE"},
            {"timestamp": "2026-01-08 06:00:00", "pm25": 76.0, "air_temperature": -5.6, "dew_point": -15.8, "pressure_hpa": 1029.0, "wind_speed": 4.3, "rain_hours": 0.5, "wind_dir_cbwd": "SE"},
            {"timestamp": "2026-01-08 07:00:00", "pm25": 84.0, "air_temperature": -5.2, "dew_point": -15.1, "pressure_hpa": 1027.0, "wind_speed": 3.8, "rain_hours": 0.3, "wind_dir_cbwd": "SE"},
            {"timestamp": "2026-01-08 08:00:00", "pm25": 92.0, "air_temperature": -4.4, "dew_point": -14.3, "pressure_hpa": 1025.0, "wind_speed": 2.9, "rain_hours": 0.0, "wind_dir_cbwd": "NW"},
            {"timestamp": "2026-01-08 09:00:00", "pm25": 105.0, "air_temperature": -3.1, "dew_point": -13.2, "pressure_hpa": 1023.0, "wind_speed": 2.2, "rain_hours": 0.0, "wind_dir_cbwd": "NW"},
            {"timestamp": "2026-01-08 10:00:00", "pm25": 118.0, "air_temperature": -1.8, "dew_point": -12.1, "pressure_hpa": 1021.0, "wind_speed": 1.6, "rain_hours": 0.0, "wind_dir_cbwd": "NW"},
            {"timestamp": "2026-01-08 11:00:00", "pm25": 130.0, "air_temperature": -0.9, "dew_point": -11.4, "pressure_hpa": 1019.0, "wind_speed": 1.4, "rain_hours": 0.0, "wind_dir_cbwd": "NW"},
        ],
    },
    {
        # Bitcoin daily OHLCV — explicit future-actual leakage column.
        "name": "bitcoin_daily_prices",
        "modeled_after": "Bitcoin Daily Prices (Kaggle cryptocurrency data / G-Research style bars)",
        "expected_sub_domain": SUB_MACRO,
        "flaw_injected": "lookahead leakage (future_close_price = next day's realized close)",
        "expected_detection": "TS_GATE_03 blocker + future_close_price in what_to_ignore",
        "metadata": {},
        "rows": [
            {"date": "2026-10-01", "open": 95410.0, "high": 96120.0, "low": 94880.0, "close": 95820.0, "volume": 1180.4, "market_cap": 1887400000000.0, "log_return": 0.0043, "future_close_price": 96310.0},
            {"date": "2026-10-02", "open": 95820.0, "high": 96740.0, "low": 95610.0, "close": 96310.0, "volume": 1042.8, "market_cap": 1897100000000.0, "log_return": 0.0051, "future_close_price": 97120.0},
            {"date": "2026-10-03", "open": 96310.0, "high": 97550.0, "low": 96020.0, "close": 97120.0, "volume": 1391.6, "market_cap": 1913000000000.0, "log_return": 0.0083, "future_close_price": 96480.0},
            {"date": "2026-10-04", "open": 97120.0, "high": 97380.0, "low": 95940.0, "close": 96480.0, "volume": 1255.2, "market_cap": 1900400000000.0, "log_return": -0.0066, "future_close_price": 97890.0},
            {"date": "2026-10-05", "open": 96480.0, "high": 98260.0, "low": 96290.0, "close": 97890.0, "volume": 1122.9, "market_cap": 1927800000000.0, "log_return": 0.0144, "future_close_price": 98450.0},
            {"date": "2026-10-06", "open": 97890.0, "high": 98990.0, "low": 97510.0, "close": 98450.0, "volume": 986.1, "market_cap": 1938900000000.0, "log_return": 0.0057, "future_close_price": 97760.0},
            {"date": "2026-10-07", "open": 98450.0, "high": 98680.0, "low": 97120.0, "close": 97760.0, "volume": 1310.7, "market_cap": 1925300000000.0, "log_return": -0.0070, "future_close_price": 99120.0},
            {"date": "2026-10-08", "open": 97760.0, "high": 99540.0, "low": 97580.0, "close": 99120.0, "volume": 1428.3, "market_cap": 1952100000000.0, "log_return": 0.0137, "future_close_price": 99870.0},
            {"date": "2026-10-09", "open": 99120.0, "high": 100240.0, "low": 98870.0, "close": 99870.0, "volume": 1204.5, "market_cap": 1966800000000.0, "log_return": 0.0075, "future_close_price": 100410.0},
            {"date": "2026-10-10", "open": 99870.0, "high": 100890.0, "low": 99620.0, "close": 100410.0, "volume": 1088.9, "market_cap": 1978100000000.0, "log_return": 0.0054, "future_close_price": 99730.0},
            {"date": "2026-10-11", "open": 100410.0, "high": 100580.0, "low": 99210.0, "close": 99730.0, "volume": 1276.2, "market_cap": 1966700000000.0, "log_return": -0.0068, "future_close_price": 101180.0},
            {"date": "2026-10-12", "open": 99730.0, "high": 101420.0, "low": 99540.0, "close": 101180.0, "volume": 1367.8, "market_cap": 1993300000000.0, "log_return": 0.0144, "future_close_price": 101650.0},
        ],
    },
    {
        # Two equity indices concatenated WITHOUT a ticker/series_id column.
        "name": "stock_index_daily",
        "modeled_after": "S&P 500 / NASDAQ-100 ETF (SPY-QQQ) daily OHLCV bars",
        "expected_sub_domain": SUB_MACRO,
        "flaw_injected": "multiple series mixed without group column (duplicate dates across unlabeled series)",
        "expected_detection": "TS_GATE_02 duplicate blocker + unlabeled-series guidance + TS_FINDING_02 critical duplicates",
        "metadata": {},
        "rows": [
            {"date": "2026-01-02", "open": 580.4, "high": 584.2, "low": 579.1, "close": 582.1, "adj_close": 582.1, "volume": 78412000.0, "log_return": 0.0029},
            {"date": "2026-01-02", "open": 510.6, "high": 513.9, "low": 509.2, "close": 512.4, "adj_close": 512.4, "volume": 45213000.0, "log_return": 0.0035},
            {"date": "2026-01-05", "open": 582.1, "high": 586.4, "low": 581.0, "close": 584.6, "adj_close": 584.6, "volume": 65187000.0, "log_return": 0.0043},
            {"date": "2026-01-05", "open": 512.4, "high": 517.1, "low": 511.4, "close": 515.8, "adj_close": 515.8, "volume": 39824000.0, "log_return": 0.0066},
            {"date": "2026-01-06", "open": 584.6, "high": 585.9, "low": 581.7, "close": 583.2, "adj_close": 583.2, "volume": 56442000.0, "log_return": -0.0024},
            {"date": "2026-01-06", "open": 515.8, "high": 516.2, "low": 512.9, "close": 514.1, "adj_close": 514.1, "volume": 35876000.0, "log_return": -0.0033},
            {"date": "2026-01-07", "open": 583.2, "high": 589.6, "low": 582.8, "close": 587.9, "adj_close": 587.9, "volume": 60133000.0, "log_return": 0.0080},
            {"date": "2026-01-07", "open": 514.1, "high": 520.4, "low": 513.6, "close": 518.9, "adj_close": 518.9, "volume": 41265000.0, "log_return": 0.0093},
            {"date": "2026-01-08", "open": 587.9, "high": 589.1, "low": 584.9, "close": 586.4, "adj_close": 586.4, "volume": 52739000.0, "log_return": -0.0026},
            {"date": "2026-01-08", "open": 518.9, "high": 519.6, "low": 516.2, "close": 517.6, "adj_close": 517.6, "volume": 38247000.0, "log_return": -0.0025},
            {"date": "2026-01-09", "open": 586.4, "high": 591.8, "low": 585.7, "close": 590.2, "adj_close": 590.2, "volume": 58912000.0, "log_return": 0.0065},
            {"date": "2026-01-09", "open": 517.6, "high": 522.9, "low": 516.8, "close": 521.3, "adj_close": 521.3, "volume": 40551000.0, "log_return": 0.0071},
        ],
    },
    {
        # Kaggle Wikipedia Web Traffic — clean multi-series page panel.
        "name": "wikipedia_web_traffic",
        "modeled_after": "Kaggle Web Traffic Time Series Forecasting (Wikipedia page views)",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "none (clean baseline panel)",
        "expected_detection": "All six gates PASS; Smooth Syntetos-Boylan regime; series_id grouping guidance",
        "metadata": {},
        "rows": [
            {"series_id": "en.wikipedia.org_Machine_learning_all-access-all-agents", "date": "2026-03-01", "visits": 1240, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 1230, "rolling_mean_7_visits": 1180.0},
            {"series_id": "en.wikipedia.org_Machine_learning_all-access-all-agents", "date": "2026-03-02", "visits": 1390, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 1240, "rolling_mean_7_visits": 1220.0},
            {"series_id": "en.wikipedia.org_Machine_learning_all-access-all-agents", "date": "2026-03-03", "visits": 2150, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 1390, "rolling_mean_7_visits": 1350.0},
            {"series_id": "en.wikipedia.org_Machine_learning_all-access-all-agents", "date": "2026-03-04", "visits": 1840, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 2150, "rolling_mean_7_visits": 1430.0},
            {"series_id": "en.wikipedia.org_Machine_learning_all-access-all-agents", "date": "2026-03-05", "visits": 1210, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 1840, "rolling_mean_7_visits": 1470.0},
            {"series_id": "en.wikipedia.org_Machine_learning_all-access-all-agents", "date": "2026-03-06", "visits": 1520, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 1210, "rolling_mean_7_visits": 1490.0},
            {"series_id": "en.wikipedia.org_Algorithm_all-access-all-agents", "date": "2026-03-01", "visits": 410, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 430, "rolling_mean_7_visits": 420.0},
            {"series_id": "en.wikipedia.org_Algorithm_all-access-all-agents", "date": "2026-03-02", "visits": 380, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 410, "rolling_mean_7_visits": 415.0},
            {"series_id": "en.wikipedia.org_Algorithm_all-access-all-agents", "date": "2026-03-03", "visits": 520, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 380, "rolling_mean_7_visits": 430.0},
            {"series_id": "en.wikipedia.org_Algorithm_all-access-all-agents", "date": "2026-03-04", "visits": 605, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 520, "rolling_mean_7_visits": 455.0},
            {"series_id": "en.wikipedia.org_Algorithm_all-access-all-agents", "date": "2026-03-05", "visits": 350, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 605, "rolling_mean_7_visits": 452.0},
            {"series_id": "en.wikipedia.org_Algorithm_all-access-all-agents", "date": "2026-03-06", "visits": 480, "project": "wikipedia", "access": "all-access", "agent": "all-agents", "lag_1_visits": 350, "rolling_mean_7_visits": 458.0},
        ],
    },
    {
        # Intermittent spare-parts demand — MAPE requested on zero-inflated series.
        "name": "intermittent_spare_parts_demand",
        "modeled_after": "Intermittent demand / Croston method benchmarks (M5 spare parts, SKU ROB-style)",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "metric=MAPE requested on zero-inflated (75% zeros) lumpy demand",
        "expected_detection": "TS_GATE_04 failure recommending MASE/RMSSE/WAPE + Croston + Syntetos-Boylan Intermittent regime",
        "metadata": {"metric": "mape", "forecast_horizon": 4},
        "rows": [
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-01-05", "demand_qty": 0.0, "lag_1_demand": 0.0, "rolling_4w_mean": 0.8, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.2},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-01-12", "demand_qty": 0.0, "lag_1_demand": 0.0, "rolling_4w_mean": 0.8, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.1},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-01-19", "demand_qty": 4.0, "lag_1_demand": 0.0, "rolling_4w_mean": 1.5, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.0},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-01-26", "demand_qty": 0.0, "lag_1_demand": 4.0, "rolling_4w_mean": 1.5, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.3},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-02-02", "demand_qty": 0.0, "lag_1_demand": 0.0, "rolling_4w_mean": 1.5, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.2},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-02-09", "demand_qty": 0.0, "lag_1_demand": 0.0, "rolling_4w_mean": 1.2, "is_holiday": 1, "part_category": "hydraulic_valve", "croston_forecast": 1.1},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-02-16", "demand_qty": 1.0, "lag_1_demand": 0.0, "rolling_4w_mean": 1.0, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.0},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-02-23", "demand_qty": 0.0, "lag_1_demand": 1.0, "rolling_4w_mean": 1.0, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.2},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-03-02", "demand_qty": 0.0, "lag_1_demand": 0.0, "rolling_4w_mean": 0.8, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.1},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-03-09", "demand_qty": 0.0, "lag_1_demand": 0.0, "rolling_4w_mean": 0.8, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.0},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-03-16", "demand_qty": 7.0, "lag_1_demand": 0.0, "rolling_4w_mean": 1.5, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.0},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-03-23", "demand_qty": 0.0, "lag_1_demand": 7.0, "rolling_4w_mean": 2.0, "is_holiday": 0, "part_category": "hydraulic_valve", "croston_forecast": 1.8},
        ],
    },
    {
        # Industrial IoT machine telemetry — frozen sensor channel (flatline).
        "name": "iot_machine_telemetry",
        "modeled_after": "Industrial IoT CNC telemetry (NASA/IMS bearing-style vibration streams)",
        "expected_sub_domain": SUB_TELEMETRY,
        "flaw_injected": "sensor flatline (constant coolant_flow_lpm channel across all samples)",
        "expected_detection": "static_constant_columns_across_time in what_to_ignore + zero-entropy finding; device_id grouping guidance",
        "metadata": {},
        "rows": [
            {"device_id": "CNC_MILL_01", "timestamp": "2026-04-10 08:00:00", "temperature": 45.2, "vibration_rms": 0.82, "spindle_rpm": 11980.0, "motor_current_a": 8.4, "acoustic_emission_db": 62.1, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_01", "timestamp": "2026-04-10 08:10:00", "temperature": 45.8, "vibration_rms": 0.88, "spindle_rpm": 12010.0, "motor_current_a": 8.6, "acoustic_emission_db": 63.0, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_01", "timestamp": "2026-04-10 08:20:00", "temperature": 46.4, "vibration_rms": 0.91, "spindle_rpm": 11995.0, "motor_current_a": 8.9, "acoustic_emission_db": 63.8, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_01", "timestamp": "2026-04-10 08:30:00", "temperature": 47.1, "vibration_rms": 1.14, "spindle_rpm": 11940.0, "motor_current_a": 9.4, "acoustic_emission_db": 65.2, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_01", "timestamp": "2026-04-10 08:40:00", "temperature": 48.9, "vibration_rms": 2.48, "spindle_rpm": 11380.0, "motor_current_a": 11.8, "acoustic_emission_db": 74.6, "coolant_flow_lpm": 12.5, "is_fault": 1},
            {"device_id": "CNC_MILL_01", "timestamp": "2026-04-10 08:50:00", "temperature": 49.6, "vibration_rms": 3.12, "spindle_rpm": 10820.0, "motor_current_a": 13.2, "acoustic_emission_db": 78.9, "coolant_flow_lpm": 12.5, "is_fault": 1},
            {"device_id": "CNC_MILL_01", "timestamp": "2026-04-10 09:00:00", "temperature": 47.8, "vibration_rms": 1.42, "spindle_rpm": 11810.0, "motor_current_a": 9.8, "acoustic_emission_db": 66.4, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_01", "timestamp": "2026-04-10 09:10:00", "temperature": 46.2, "vibration_rms": 0.94, "spindle_rpm": 11960.0, "motor_current_a": 8.7, "acoustic_emission_db": 63.9, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_02", "timestamp": "2026-04-10 09:20:00", "temperature": 44.8, "vibration_rms": 0.79, "spindle_rpm": 12020.0, "motor_current_a": 8.2, "acoustic_emission_db": 61.5, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_02", "timestamp": "2026-04-10 09:30:00", "temperature": 45.1, "vibration_rms": 0.83, "spindle_rpm": 12030.0, "motor_current_a": 8.3, "acoustic_emission_db": 61.9, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_02", "timestamp": "2026-04-10 09:40:00", "temperature": 45.6, "vibration_rms": 0.86, "spindle_rpm": 12015.0, "motor_current_a": 8.5, "acoustic_emission_db": 62.4, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_02", "timestamp": "2026-04-10 09:50:00", "temperature": 46.0, "vibration_rms": 0.89, "spindle_rpm": 12005.0, "motor_current_a": 8.6, "acoustic_emission_db": 62.8, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_02", "timestamp": "2026-04-10 10:00:00", "temperature": 46.5, "vibration_rms": 0.93, "spindle_rpm": 11988.0, "motor_current_a": 8.8, "acoustic_emission_db": 63.3, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_02", "timestamp": "2026-04-10 10:10:00", "temperature": 47.0, "vibration_rms": 0.97, "spindle_rpm": 11972.0, "motor_current_a": 9.0, "acoustic_emission_db": 63.9, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_02", "timestamp": "2026-04-10 10:20:00", "temperature": 47.4, "vibration_rms": 1.01, "spindle_rpm": 11960.0, "motor_current_a": 9.1, "acoustic_emission_db": 64.4, "coolant_flow_lpm": 12.5, "is_fault": 0},
            {"device_id": "CNC_MILL_02", "timestamp": "2026-04-10 10:30:00", "temperature": 47.9, "vibration_rms": 1.05, "spindle_rpm": 11945.0, "motor_current_a": 9.3, "acoustic_emission_db": 64.9, "coolant_flow_lpm": 12.5, "is_fault": 0},
        ],
    },
    {
        # Daily FX rates — clean multi-pair panel (macro-financial baseline).
        "name": "exchange_rate_daily",
        "modeled_after": "Daily USD/JPY & USD/EUR exchange rates (ECB/PBOC daily reference rates)",
        "expected_sub_domain": SUB_MACRO,
        "flaw_injected": "none (clean baseline panel)",
        "expected_detection": "Gates 1/2/3/5/6 PASS; currency_pair entity grouping guidance",
        "metadata": {},
        "rows": [
            {"date": "2026-02-02", "currency_pair": "USD_JPY", "exchange_rate": 152.34, "interest_rate_diff": -2.15, "volatility_20d": 0.0068, "rolling_mean_30": 151.80, "lag_1_rate": 152.12, "daily_change_pct": 0.14},
            {"date": "2026-02-03", "currency_pair": "USD_JPY", "exchange_rate": 152.87, "interest_rate_diff": -2.15, "volatility_20d": 0.0065, "rolling_mean_30": 151.92, "lag_1_rate": 152.34, "daily_change_pct": 0.35},
            {"date": "2026-02-04", "currency_pair": "USD_JPY", "exchange_rate": 153.21, "interest_rate_diff": -2.14, "volatility_20d": 0.0063, "rolling_mean_30": 152.05, "lag_1_rate": 152.87, "daily_change_pct": 0.22},
            {"date": "2026-02-05", "currency_pair": "USD_JPY", "exchange_rate": 152.95, "interest_rate_diff": -2.14, "volatility_20d": 0.0064, "rolling_mean_30": 152.18, "lag_1_rate": 153.21, "daily_change_pct": -0.17},
            {"date": "2026-02-06", "currency_pair": "USD_JPY", "exchange_rate": 153.44, "interest_rate_diff": -2.13, "volatility_20d": 0.0062, "rolling_mean_30": 152.34, "lag_1_rate": 152.95, "daily_change_pct": 0.32},
            {"date": "2026-02-09", "currency_pair": "USD_JPY", "exchange_rate": 153.10, "interest_rate_diff": -2.13, "volatility_20d": 0.0060, "rolling_mean_30": 152.49, "lag_1_rate": 153.44, "daily_change_pct": -0.22},
            {"date": "2026-02-02", "currency_pair": "USD_EUR", "exchange_rate": 0.921, "interest_rate_diff": 1.25, "volatility_20d": 0.0041, "rolling_mean_30": 0.919, "lag_1_rate": 0.920, "daily_change_pct": 0.11},
            {"date": "2026-02-03", "currency_pair": "USD_EUR", "exchange_rate": 0.924, "interest_rate_diff": 1.25, "volatility_20d": 0.0040, "rolling_mean_30": 0.920, "lag_1_rate": 0.921, "daily_change_pct": 0.33},
            {"date": "2026-02-04", "currency_pair": "USD_EUR", "exchange_rate": 0.925, "interest_rate_diff": 1.24, "volatility_20d": 0.0039, "rolling_mean_30": 0.921, "lag_1_rate": 0.924, "daily_change_pct": 0.11},
            {"date": "2026-02-05", "currency_pair": "USD_EUR", "exchange_rate": 0.919, "interest_rate_diff": 1.24, "volatility_20d": 0.0040, "rolling_mean_30": 0.921, "lag_1_rate": 0.925, "daily_change_pct": -0.65},
            {"date": "2026-02-06", "currency_pair": "USD_EUR", "exchange_rate": 0.922, "interest_rate_diff": 1.23, "volatility_20d": 0.0042, "rolling_mean_30": 0.922, "lag_1_rate": 0.919, "daily_change_pct": 0.33},
            {"date": "2026-02-09", "currency_pair": "USD_EUR", "exchange_rate": 0.920, "interest_rate_diff": 1.23, "volatility_20d": 0.0041, "rolling_mean_30": 0.922, "lag_1_rate": 0.922, "daily_change_pct": -0.22},
        ],
    },
    {
        # Round 3 (T1) — wide M5 grid with a missing d_5 cell + pre-launch zero rows.
        "name": "m5_wide_grid_gaps",
        "modeled_after": "Kaggle M5 Forecasting Accuracy (wide d_1..d_7 day grid with ETL cell drops)",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "missing d_5 day cell on one entity row + pre-launch all-zero/late-birth series",
        "expected_detection": "TS_GATE_06 wide-grid completeness failure on d_5 + TS_FINDING_06 wide day-grid audit (missing cell, prelaunch streaks)",
        "metadata": {},
        "rows": [
            {"item_id": "HOBBIES_2_201", "dept_id": "HOBBIES_2", "cat_id": "HOBBIES", "store_id": "CA_3", "wm_yr_wk": 11613, "sell_price": 2.31, "snap_CA": 1, "d_1": 2, "d_2": 1, "d_3": 0, "d_4": 3, "d_5": 1, "d_6": 0, "d_7": 2},
            {"item_id": "HOBBIES_2_202", "dept_id": "HOBBIES_2", "cat_id": "HOBBIES", "store_id": "CA_3", "wm_yr_wk": 11613, "sell_price": 4.53, "snap_CA": 0, "d_1": 0, "d_2": 0, "d_3": 1, "d_4": 2, "d_6": 1, "d_7": 0},
            {"item_id": "HOBBIES_2_203", "dept_id": "HOBBIES_2", "cat_id": "HOBBIES", "store_id": "CA_3", "wm_yr_wk": 11613, "sell_price": 1.87, "snap_CA": 1, "d_1": 0, "d_2": 0, "d_3": 0, "d_4": 0, "d_5": 0, "d_6": 0, "d_7": 0},
            {"item_id": "HOBBIES_2_204", "dept_id": "HOBBIES_2", "cat_id": "HOBBIES", "store_id": "CA_3", "wm_yr_wk": 11613, "sell_price": 6.94, "snap_CA": 0, "d_1": 1, "d_2": 0, "d_3": 0, "d_4": 2, "d_5": 0, "d_6": 0, "d_7": 1},
            {"item_id": "HOBBIES_2_205", "dept_id": "HOBBIES_2", "cat_id": "HOBBIES", "store_id": "CA_3", "wm_yr_wk": 11613, "sell_price": 3.42, "snap_CA": 1, "d_1": 0, "d_2": 0, "d_3": 0, "d_4": 0, "d_5": 0, "d_6": 0, "d_7": 3},
            {"item_id": "HOBBIES_2_206", "dept_id": "HOBBIES_2", "cat_id": "HOBBIES", "store_id": "CA_3", "wm_yr_wk": 11613, "sell_price": 5.18, "snap_CA": 0, "d_1": 0, "d_2": 1, "d_3": 0, "d_4": 0, "d_5": 2, "d_6": 0, "d_7": 0},
            {"item_id": "HOBBIES_2_207", "dept_id": "HOBBIES_2", "cat_id": "HOBBIES", "store_id": "CA_3", "wm_yr_wk": 11613, "sell_price": 8.76, "snap_CA": 1, "d_1": 0, "d_2": 0, "d_3": 2, "d_4": 0, "d_5": 0, "d_6": 1, "d_7": 0},
            {"item_id": "HOBBIES_2_208", "dept_id": "HOBBIES_2", "cat_id": "HOBBIES", "store_id": "CA_3", "wm_yr_wk": 11613, "sell_price": 7.29, "snap_CA": 0, "d_1": 3, "d_2": 0, "d_3": 1, "d_4": 0, "d_5": 2, "d_6": 0, "d_7": 0},
        ],
    },
    {
        # Round 3 (T2) — M5 aggregation levels with an incoherent broadcast Total column.
        "name": "m5_aggregate_level_coherence",
        "modeled_after": "M5 aggregation levels (Total == Sum(items) per day; one child row lost in ETL)",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "hierarchical incoherence: on 2026-05-02 total_sales=27.0 but children sum to 11+9+5=25.0",
        "expected_detection": "TS_GATE_08 coherence failure: total_sales != sum(children) on the incoherent date",
        "metadata": {},
        "rows": [
            {"date": "2026-05-01", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_551", "sales": 10.0, "total_sales": 30.0, "sell_price": 3.29, "snap_CA": 1},
            {"date": "2026-05-02", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_551", "sales": 11.0, "total_sales": 27.0, "sell_price": 3.29, "snap_CA": 0},
            {"date": "2026-05-03", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_551", "sales": 13.0, "total_sales": 29.0, "sell_price": 3.29, "snap_CA": 1},
            {"date": "2026-05-01", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_552", "sales": 12.0, "total_sales": 30.0, "sell_price": 4.59, "snap_CA": 1},
            {"date": "2026-05-02", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_552", "sales": 9.0, "total_sales": 27.0, "sell_price": 4.59, "snap_CA": 0},
            {"date": "2026-05-03", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_552", "sales": 10.0, "total_sales": 29.0, "sell_price": 4.59, "snap_CA": 1},
            {"date": "2026-05-01", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_553", "sales": 8.0, "total_sales": 30.0, "sell_price": 2.19, "snap_CA": 1},
            {"date": "2026-05-02", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_553", "sales": 5.0, "total_sales": 27.0, "sell_price": 2.19, "snap_CA": 0},
            {"date": "2026-05-03", "state_id": "CA", "store_id": "CA_1", "item_id": "FOODS_3_553", "sales": 6.0, "total_sales": 29.0, "sell_price": 2.19, "snap_CA": 1},
        ],
    },
    {
        # Round 3 (T2) — Rossmann panel with an ungrouped-merge leak + lead-lag copied series.
        "name": "rossmann_lead_lag_leakage",
        "modeled_after": "Kaggle Rossmann Store Sales (ungrouped self-join bug: peer_sales mirrors the other store)",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "cross-series duplication (peer_sales == other store's same-day Sales) + Store 2 Sales == Store 1 Sales lagged 1 day",
        "expected_detection": "TS_GATE_08 cross-series duplication + lead-lag leakage failure naming peer_sales and the copied series",
        "metadata": {},
        "rows": [
            {"Store": 1, "Date": "2026-07-01", "Sales": 5263.0, "Customers": 555, "Open": 1, "Promo": 1, "peer_sales": 4900.0, "StateHoliday": "0"},
            {"Store": 1, "Date": "2026-07-02", "Sales": 5811.0, "Customers": 610, "Open": 1, "Promo": 0, "peer_sales": 5263.0, "StateHoliday": "0"},
            {"Store": 1, "Date": "2026-07-03", "Sales": 4312.0, "Customers": 442, "Open": 1, "Promo": 1, "peer_sales": 5811.0, "StateHoliday": "0"},
            {"Store": 1, "Date": "2026-07-04", "Sales": 5230.0, "Customers": 612, "Open": 1, "Promo": 0, "peer_sales": 4312.0, "StateHoliday": "0"},
            {"Store": 1, "Date": "2026-07-05", "Sales": 6942.0, "Customers": 738, "Open": 1, "Promo": 1, "peer_sales": 5230.0, "StateHoliday": "0"},
            {"Store": 1, "Date": "2026-07-06", "Sales": 6510.0, "Customers": 701, "Open": 1, "Promo": 0, "peer_sales": 6942.0, "StateHoliday": "0"},
            {"Store": 2, "Date": "2026-07-01", "Sales": 4900.0, "Customers": 821, "Open": 1, "Promo": 1, "peer_sales": 5263.0, "StateHoliday": "0"},
            {"Store": 2, "Date": "2026-07-02", "Sales": 5263.0, "Customers": 795, "Open": 1, "Promo": 0, "peer_sales": 5811.0, "StateHoliday": "0"},
            {"Store": 2, "Date": "2026-07-03", "Sales": 5811.0, "Customers": 730, "Open": 1, "Promo": 1, "peer_sales": 4312.0, "StateHoliday": "0"},
            {"Store": 2, "Date": "2026-07-04", "Sales": 4312.0, "Customers": 705, "Open": 1, "Promo": 0, "peer_sales": 5230.0, "StateHoliday": "0"},
            {"Store": 2, "Date": "2026-07-05", "Sales": 5230.0, "Customers": 902, "Open": 1, "Promo": 1, "peer_sales": 6942.0, "StateHoliday": "0"},
            {"Store": 2, "Date": "2026-07-06", "Sales": 6942.0, "Customers": 869, "Open": 1, "Promo": 0, "peer_sales": 6510.0, "StateHoliday": "0"},
        ],
    },
    {
        # Round 3 (T3) — M5 Uncertainty track: 9-quantile grid scored with a point metric.
        "name": "m5_uncertainty_wspl",
        "modeled_after": "M5 Uncertainty competition (WSPL over 9 quantiles 0.005..0.995 per item)",
        "expected_sub_domain": SUB_DEMAND,
        "flaw_injected": "quantile forecast columns evaluated with metric=rmse (point metric on probabilistic output)",
        "expected_detection": "TS_GATE_07 failure mandating pinball loss per quantile + WIS/interval-score aggregation",
        "metadata": {"metric": "rmse", "task": "quantile_forecast"},
        "rows": [
            {"item_id": "HOBBIES_3_001", "date": "2026-04-01", "sales": 10.0, "sell_price": 3.99, "snap_CA": 1, "q_0.005": 6.0, "q_0.025": 6.5, "q_0.1": 7.2, "q_0.25": 8.1, "q_0.5": 9.8, "q_0.75": 11.4, "q_0.9": 13.0, "q_0.975": 14.2, "q_0.995": 15.0},
            {"item_id": "HOBBIES_3_001", "date": "2026-04-02", "sales": 12.0, "sell_price": 3.99, "snap_CA": 0, "q_0.005": 6.0, "q_0.025": 6.5, "q_0.1": 7.2, "q_0.25": 8.1, "q_0.5": 9.8, "q_0.75": 11.4, "q_0.9": 13.0, "q_0.975": 14.2, "q_0.995": 15.0},
            {"item_id": "HOBBIES_3_001", "date": "2026-04-03", "sales": 11.0, "sell_price": 3.99, "snap_CA": 1, "q_0.005": 6.0, "q_0.025": 6.5, "q_0.1": 7.2, "q_0.25": 8.1, "q_0.5": 9.8, "q_0.75": 11.4, "q_0.9": 13.0, "q_0.975": 14.2, "q_0.995": 15.0},
            {"item_id": "HOBBIES_3_001", "date": "2026-04-04", "sales": 9.0, "sell_price": 3.99, "snap_CA": 0, "q_0.005": 6.0, "q_0.025": 6.5, "q_0.1": 7.2, "q_0.25": 8.1, "q_0.5": 9.8, "q_0.75": 11.4, "q_0.9": 13.0, "q_0.975": 14.2, "q_0.995": 15.0},
            {"item_id": "HOBBIES_3_002", "date": "2026-04-01", "sales": 14.0, "sell_price": 5.49, "snap_CA": 0, "q_0.005": 9.5, "q_0.025": 10.1, "q_0.1": 10.8, "q_0.25": 11.9, "q_0.5": 13.5, "q_0.75": 15.2, "q_0.9": 16.8, "q_0.975": 18.0, "q_0.995": 18.9},
            {"item_id": "HOBBIES_3_002", "date": "2026-04-02", "sales": 13.0, "sell_price": 5.49, "snap_CA": 1, "q_0.005": 9.5, "q_0.025": 10.1, "q_0.1": 10.8, "q_0.25": 11.9, "q_0.5": 13.5, "q_0.75": 15.2, "q_0.9": 16.8, "q_0.975": 18.0, "q_0.995": 18.9},
            {"item_id": "HOBBIES_3_002", "date": "2026-04-03", "sales": 15.0, "sell_price": 5.49, "snap_CA": 0, "q_0.005": 9.5, "q_0.025": 10.1, "q_0.1": 10.8, "q_0.25": 11.9, "q_0.5": 13.5, "q_0.75": 15.2, "q_0.9": 16.8, "q_0.975": 18.0, "q_0.995": 18.9},
            {"item_id": "HOBBIES_3_002", "date": "2026-04-04", "sales": 16.0, "sell_price": 5.49, "snap_CA": 1, "q_0.005": 9.5, "q_0.025": 10.1, "q_0.1": 10.8, "q_0.25": 11.9, "q_0.5": 13.5, "q_0.75": 15.2, "q_0.9": 16.8, "q_0.975": 18.0, "q_0.995": 18.9},
        ],
    },
    {
        # Round 3 (T4) — GEFCom2014 zonal load with an explicit 24h horizon + walk-forward CV.
        "name": "gefcom2014_load_forecast",
        "modeled_after": "GEFCom2014 probabilistic load forecasting (ISO-NE zonal load, day-ahead)",
        "expected_sub_domain": SUB_TELEMETRY,
        "flaw_injected": "none (clean panel; declares forecast_horizon=24 and walk_forward CV)",
        "expected_detection": "TS_GATE_03 passes AND emits a concrete walk-forward plan (4 origins, test window/purge/embargo = 24) + TS_FINDING_07_CV_PLAN",
        "metadata": {"forecast_horizon": 24, "cv_strategy": "walk_forward"},
        "rows": [
            {"zone_id": "ISONE_Z1", "timestamp": "2026-07-15 14:00:00", "load_mw": 68400.0, "day_ahead_lmp": 45.2, "lag_24h_load": 68100.0, "temp_f": 98.4, "dew_point": 72.1, "hour_of_day": 14},
            {"zone_id": "ISONE_Z1", "timestamp": "2026-07-15 15:00:00", "load_mw": 71900.0, "day_ahead_lmp": 58.0, "lag_24h_load": 71500.0, "temp_f": 99.1, "dew_point": 72.6, "hour_of_day": 15},
            {"zone_id": "ISONE_Z1", "timestamp": "2026-07-15 16:00:00", "load_mw": 74850.0, "day_ahead_lmp": 85.0, "lag_24h_load": 74400.0, "temp_f": 99.8, "dew_point": 73.0, "hour_of_day": 16},
            {"zone_id": "ISONE_Z1", "timestamp": "2026-07-15 17:00:00", "load_mw": 75600.0, "day_ahead_lmp": 92.0, "lag_24h_load": 75100.0, "temp_f": 100.5, "dew_point": 73.4, "hour_of_day": 17},
            {"zone_id": "ISONE_Z1", "timestamp": "2026-07-15 18:00:00", "load_mw": 73100.0, "day_ahead_lmp": 88.5, "lag_24h_load": 72800.0, "temp_f": 101.2, "dew_point": 73.9, "hour_of_day": 18},
            {"zone_id": "ISONE_Z1", "timestamp": "2026-07-15 19:00:00", "load_mw": 70400.0, "day_ahead_lmp": 74.3, "lag_24h_load": 70100.0, "temp_f": 101.9, "dew_point": 74.3, "hour_of_day": 19},
            {"zone_id": "ISONE_Z2", "timestamp": "2026-07-15 14:00:00", "load_mw": 62100.0, "day_ahead_lmp": 44.8, "lag_24h_load": 61800.0, "temp_f": 98.1, "dew_point": 71.8, "hour_of_day": 14},
            {"zone_id": "ISONE_Z2", "timestamp": "2026-07-15 15:00:00", "load_mw": 65800.0, "day_ahead_lmp": 56.7, "lag_24h_load": 65400.0, "temp_f": 98.7, "dew_point": 72.2, "hour_of_day": 15},
            {"zone_id": "ISONE_Z2", "timestamp": "2026-07-15 16:00:00", "load_mw": 68900.0, "day_ahead_lmp": 83.1, "lag_24h_load": 68500.0, "temp_f": 99.4, "dew_point": 72.6, "hour_of_day": 16},
            {"zone_id": "ISONE_Z2", "timestamp": "2026-07-15 17:00:00", "load_mw": 70100.0, "day_ahead_lmp": 90.4, "lag_24h_load": 69700.0, "temp_f": 100.1, "dew_point": 73.0, "hour_of_day": 17},
            {"zone_id": "ISONE_Z2", "timestamp": "2026-07-15 18:00:00", "load_mw": 67800.0, "day_ahead_lmp": 86.9, "lag_24h_load": 67500.0, "temp_f": 100.8, "dew_point": 73.5, "hour_of_day": 18},
            {"zone_id": "ISONE_Z2", "timestamp": "2026-07-15 19:00:00", "load_mw": 65200.0, "day_ahead_lmp": 72.8, "lag_24h_load": 64900.0, "temp_f": 101.4, "dew_point": 73.9, "hour_of_day": 19},
        ],
    },
]

for _ds in SWARM_TS_DATASETS:
    _ds["sample_rows"] = _ds["rows"]


def _orchestrate(ds: dict[str, Any]):
    return ORCHESTRATOR.orchestrate(
        OrchestrationRequest(
            dataset_name=ds["name"],
            rows=ds["rows"],
            metadata=ds.get("metadata", {}),
        )
    )


def _gate_map(payload) -> dict[str, Any]:
    return {g.gate_id: g for g in payload.gate_results}


def _finding(payload, finding_id: str):
    for f in payload.real_data_findings:
        if f.finding_id == finding_id:
            return f
    return None


def _ignore_cols(payload) -> set[str]:
    return {c for fg in payload.what_to_ignore for c in fg.matched_columns}


def _critical_cols(payload) -> set[str]:
    return {c for fg in payload.what_is_critical for c in fg.matched_columns}


# ---------------------------------------------------------------------------
# Base end-to-end routing + payload contract (20 datasets x 12 assertions)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ds", SWARM_TS_DATASETS, ids=lambda d: d["name"])
def test_swarm_timeseries_base_routing_and_contract(ds: dict[str, Any]) -> None:
    profile = profile_tabular_data(ds["name"], ds["rows"], metadata=ds.get("metadata", {}))
    affinity = TS_HARNESS.detect_affinity(profile)
    assert affinity >= 0.70, f"{ds['name']} TS affinity too low: {affinity}"

    resp = _orchestrate(ds)
    assert resp.routing_decision.primary_industry == IndustryType.TIMESERIES
    payload = resp.primary_harness
    assert payload.industry == IndustryType.TIMESERIES

    scores = resp.routing_decision.scores
    ts_score = scores.get(IndustryType.TIMESERIES.value, 0.0)
    assert ts_score == max(scores.values()), (
        f"{ds['name']}: timeseries score {ts_score} is not the routing maximum: {scores}"
    )
    assert ts_score >= 0.70

    assert payload.sub_domain == ds["expected_sub_domain"], (
        f"{ds['name']}: sub-domain {payload.sub_domain} != expected {ds['expected_sub_domain']}"
    )
    assert len(payload.what_is_critical) >= 1
    assert len(payload.what_to_ignore) >= 1
    assert len(payload.analysis_angles) >= 6
    # Wave 0 (TS batch): 9 typed gates — Round 3's 8 plus
    # TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF (Tan et al., NeurIPS 2024).
    # Wave 1 (TS batch): 10 typed gates — TS_GATE_10_SKILL_VS_BASELINE_FAMILY
    # joins (the universal M5 7.5%/92.5% skill rule for ANY declared model).
    assert len(payload.quality_gates) == 10
    assert len(payload.gate_results) == 10
    assert len(payload.real_data_findings) >= 2
    assert len(payload.step_by_step_workflow) >= 4
    assert "AI Agent Data Analysis Harness Directive: TIMESERIES" in payload.system_prompt_directive


# ---------------------------------------------------------------------------
# Flaw-injection ground truth: the harness MUST detect each injected flaw
# ---------------------------------------------------------------------------


def test_m5_walmart_demand_zero_inflation_detected() -> None:
    """Zero-inflated wide M5 grid -> MAPE-trap gate fails + Intermittent SB regime."""
    ds = SWARM_TS_DATASETS[0]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    mape_gate = gates["TS_GATE_04_ZERO_INFLATION_MAPE_TRAP"]
    assert mape_gate.passed is False
    assert "d_1" in mape_gate.affected_columns
    assert "MAPE" in mape_gate.details

    sb = _finding(payload, "TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY")
    assert sb is not None
    assert sb.metric_value["regime"] == "Intermittent"
    assert sb.metric_value["adi"] == pytest.approx(6.8571, abs=1e-3)
    assert sb.metric_value["zero_ratio"] == pytest.approx(0.8542, abs=1e-3)
    assert sb.metric_value["recommended_tweedie_power"] == 1.15
    assert sb.severity == "warning"

    # Round 3 (T1) negative control: the clean wide grid must PASS the calendar audits
    # (previously gates 02/06 auto-passed with a "skipped" note; now they really verify).
    assert gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"].passed is True
    assert gates["TS_GATE_06_TEMPORAL_GRID_COMPLETENESS"].passed is True
    wide = _finding(payload, "TS_FINDING_06_WIDE_DAY_GRID_AUDIT")
    assert wide is not None, "Wide M5 grid must produce the wide day-grid audit finding"
    assert wide.metric_value["missing_cell_count"] == 0
    assert wide.metric_value["duplicate_day_indices"] == []
    assert wide.metric_value["missing_day_column_indices"] == []
    # M5 pre-launch structural zeros: items 002/004/006/008 lead with >=3 zero days.
    assert wide.metric_value["prelaunch_series_count"] == 4
    assert wide.metric_value["max_leading_zero_streak"] == 6
    assert "pre-launch" in wide.recommended_action or "RMSSE" in wide.recommended_action


def test_rossmann_closed_store_anomaly_and_customers_leakage() -> None:
    """Open==0 with Sales>0 -> critical finding; concurrent Customers -> ignore + gate 5."""
    ds = SWARM_TS_DATASETS[1]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    anom = _finding(payload, "TS_FINDING_04_CLOSED_STORE_AND_MAD_OUTLIERS")
    assert anom is not None
    assert anom.severity == "critical"
    assert anom.metric_value["closed_store_positive_sales_anomalies"] == 1
    assert anom.metric_value["closed_store_structural_zeros"] >= 1
    assert "Open" in anom.affected_columns

    assert "Customers" in _ignore_cols(payload), "Concurrent Rossmann Customers must be flagged as ignore/shift"
    cov_gate = gates["TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY"]
    assert cov_gate.passed is False
    assert "Customers" in cov_gate.affected_columns
    assert "Open" in _critical_cols(payload), "Rossmann Open flag must be critical (closed-store masking)"


def test_favorita_negative_returns_and_oil_covariate() -> None:
    """Negative unit_sales (returns) -> non-positive target gate failure; oil price unlagged."""
    ds = SWARM_TS_DATASETS[2]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    mape_gate = gates["TS_GATE_04_ZERO_INFLATION_MAPE_TRAP"]
    assert mape_gate.passed is False
    assert "unit_sales" in mape_gate.affected_columns
    assert "non-positive" in mape_gate.details

    cov_gate = gates["TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY"]
    assert cov_gate.passed is False
    assert "dcoilwtico" in cov_gate.affected_columns
    assert "transactions" in cov_gate.affected_columns


def test_m4_random_kfold_split_guard() -> None:
    """cv_strategy=random_kfold + shuffle -> TS_GATE_03 mandates walk-forward temporal CV."""
    ds = SWARM_TS_DATASETS[3]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    split_gate = gates["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"]
    assert split_gate.passed is False
    assert split_gate.severity == "blocker"
    assert "random_kfold" in split_gate.details
    assert "shuffle=True" in split_gate.details
    assert "walk-forward" in split_gate.details.lower()

    gate_lib = {g.gate_id: g for g in payload.quality_gates}
    assert "walk-forward" in gate_lib["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"].remediation.lower()
    # Multi-series panel: series_id must be in critical entity/grouping guidance.
    assert "series_id" in _critical_cols(payload)

    # Round 3 (T4): even on the veto branch, the gate must emit a CORRECTIVE plan
    # parameterized by the declared horizon (H=8), not only veto text.
    assert "Corrective walk-forward plan" in split_gate.details
    assert "test window = H = 8 step(s)" in split_gate.details
    assert "purge = 8 step(s)" in split_gate.details
    assert "embargo >= 8 step(s)" in split_gate.details
    assert "max(train_timestamp) + embargo_steps <= min(val_timestamp)" in split_gate.details
    cv_plan = _finding(payload, "TS_FINDING_07_CV_PLAN")
    assert cv_plan is not None
    assert cv_plan.metric_value["horizon_steps"] == 8
    assert cv_plan.metric_value["test_window_steps"] == 8
    assert cv_plan.metric_value["purge_steps"] == 8
    assert cv_plan.metric_value["embargo_steps"] == 8
    assert 3 <= cv_plan.metric_value["n_origins"] <= 5


def test_pjm_missing_hours_grid_irregularity() -> None:
    """Hourly grid with a 3-hour gap -> gate 6 fails + finding 2 quantifies missing steps."""
    ds = SWARM_TS_DATASETS[4]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    grid_gate = gates["TS_GATE_06_TEMPORAL_GRID_COMPLETENESS"]
    assert grid_gate.passed is False
    assert "IRREGULAR" in grid_gate.details

    grid = _finding(payload, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    assert grid is not None
    assert grid.metric_value["irregular_gap_intervals"] == 1
    assert grid.metric_value["estimated_missing_grid_steps"] == 2
    assert grid.metric_value["duplicate_key_count"] == 0
    assert grid.severity == "warning"


def test_uci_household_power_duplicate_timestamps() -> None:
    """Duplicated meter-reading minute -> duplicate-key blocker + critical grid finding."""
    ds = SWARM_TS_DATASETS[5]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    dup_gate = gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"]
    assert dup_gate.passed is False
    assert dup_gate.severity == "blocker"
    assert "duplicate" in dup_gate.details.lower()
    assert "datetime" in dup_gate.affected_columns

    grid = _finding(payload, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    assert grid is not None
    assert grid.metric_value["duplicate_key_count"] == 1
    assert grid.severity == "critical"


def test_airline_box_jenkins_non_stationarity() -> None:
    """Trending multiplicative airline series -> non-stationary finding + ADF/KPSS guidance."""
    ds = SWARM_TS_DATASETS[6]
    payload = _orchestrate(ds).primary_harness

    stat = _finding(payload, "TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION")
    assert stat is not None
    assert stat.metric_value["non_stationary_flag"] is True
    assert stat.metric_value["mean_shift_pct"] > 10.0
    assert stat.metric_value["lag1_autocorrelation_rho1"] >= 0.5
    assert stat.severity == "warning"
    action_lower = stat.recommended_action.lower()
    assert "adf" in action_lower or "differencing" in action_lower


def test_sunspots_unsorted_timestamps() -> None:
    """Out-of-order monthly rows -> unsorted blocker + out-of-order transitions counted."""
    ds = SWARM_TS_DATASETS[7]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    order_gate = gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"]
    assert order_gate.passed is False
    assert order_gate.severity == "blocker"
    assert "unsorted" in order_gate.details.lower()

    grid = _finding(payload, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    assert grid is not None
    assert grid.metric_value["out_of_order_step_count"] >= 2
    assert grid.severity == "critical"


def test_beijing_pm25_target_missingness() -> None:
    """PM2.5 sensor dropouts -> target-gap missingness finding with causal imputation."""
    ds = SWARM_TS_DATASETS[8]
    payload = _orchestrate(ds).primary_harness

    miss = _finding(payload, "TS_FINDING_05_TARGET_GAP_MISSINGNESS")
    assert miss is not None
    assert miss.severity == "warning"
    assert miss.metric_value["target_column"] == "pm25"
    assert miss.metric_value["missing_target_rows"] == 2
    assert miss.metric_value["sample_missing_ratio"] == pytest.approx(0.1667, abs=1e-3)
    assert miss.metric_value["profile_null_ratio"] == pytest.approx(0.1667, abs=1e-3)
    action_lower = miss.recommended_action.lower()
    assert "locf" in action_lower or "forward-fill" in action_lower
    assert "bidirectional" in action_lower  # must warn against non-causal interpolation


def test_bitcoin_future_close_leakage() -> None:
    """future_close_price (t+1 realized close) -> lookahead blocker + ignore guidance."""
    ds = SWARM_TS_DATASETS[9]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    leak_gate = gates["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"]
    assert leak_gate.passed is False
    assert leak_gate.severity == "blocker"
    assert "future_close_price" in leak_gate.affected_columns
    assert "future_close_price" in _ignore_cols(payload)
    assert payload.sub_domain == SUB_MACRO


def test_stock_index_mixed_series_without_group_column() -> None:
    """Two unlabeled indices sharing dates -> duplicate keys + unlabeled-series guidance."""
    ds = SWARM_TS_DATASETS[10]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    dup_gate = gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"]
    assert dup_gate.passed is False
    assert "duplicate" in dup_gate.details.lower()
    assert "series_id" in dup_gate.details  # unlabeled-series hint must be surfaced

    grid = _finding(payload, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    assert grid is not None
    assert grid.metric_value["duplicate_key_count"] == 6
    assert grid.severity == "critical"


def test_wikipedia_clean_panel_all_gates_pass() -> None:
    """Clean multi-series panel: every gate passes, Smooth regime, series grouping guidance."""
    ds = SWARM_TS_DATASETS[11]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    assert all(g.passed for g in payload.gate_results), (
        f"Clean wikipedia panel must pass all gates: "
        f"{[(g.gate_id, g.details) for g in payload.gate_results if not g.passed]}"
    )
    grid = _finding(payload, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    assert grid is not None
    assert grid.severity == "insight"

    sb = _finding(payload, "TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY")
    assert sb is not None
    assert sb.metric_value["regime"] == "Smooth"
    assert "series_id" in _critical_cols(payload)


def test_intermittent_spare_parts_mape_trap() -> None:
    """MAPE metric on 75%-zero lumpy demand -> gate recommends MASE/RMSSE/WAPE + Croston instead."""
    ds = SWARM_TS_DATASETS[12]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    mape_gate = gates["TS_GATE_04_ZERO_INFLATION_MAPE_TRAP"]
    assert mape_gate.passed is False
    details_lower = mape_gate.details.lower()
    assert "mape" in details_lower
    # Round 7 (P3): sMAPE is banned from every recommendation (FPP3 does not recommend
    # it either); MASE/RMSSE/WAPE stay with an explicit zero-scale caveat.
    assert "MASE" in mape_gate.details
    assert "RMSSE" in mape_gate.details
    assert "WAPE" in mape_gate.details
    assert "smape" not in details_lower
    assert "Croston" in mape_gate.details
    assert "demand_qty" in mape_gate.affected_columns

    sb = _finding(payload, "TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY")
    assert sb is not None
    assert sb.metric_value["regime"] == "Intermittent"
    assert sb.metric_value["adi"] == pytest.approx(4.0)
    assert sb.metric_value["zero_ratio"] == pytest.approx(0.75)
    assert "croston" in sb.recommended_action.lower()


def test_iot_machine_telemetry_sensor_flatline() -> None:
    """Frozen coolant-flow channel -> constant-column ignore guidance + zero-entropy finding."""
    ds = SWARM_TS_DATASETS[13]
    payload = _orchestrate(ds).primary_harness

    ignore_map = {fg.field_pattern: fg for fg in payload.what_to_ignore}
    const_guidance = ignore_map.get("static_constant_columns_across_time")
    assert const_guidance is not None, "Constant flatline channel must appear in what_to_ignore"
    assert "coolant_flow_lpm" in const_guidance.matched_columns

    entropy = next(
        (f for f in payload.real_data_findings if f.finding_id == "sota_stat_entropy_and_cardinality_audit"),
        None,
    )
    assert entropy is not None
    assert "coolant_flow_lpm" in entropy.metric_value["zero_entropy_constant_columns"]

    # Grouping guidance + per-entity chronological order must hold for the clean panel part.
    assert "device_id" in _critical_cols(payload)
    gates = _gate_map(payload)
    assert gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"].passed is True


def test_exchange_rate_clean_panel_and_pair_grouping() -> None:
    """Clean FX panel: gates pass and currency_pair is treated as entity grouping key."""
    ds = SWARM_TS_DATASETS[14]
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    assert payload.sub_domain == SUB_MACRO
    for gate_id in (
        "TS_GATE_01_TIMESTAMP_INDEX",
        "TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES",
        "TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD",
        "TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY",
        "TS_GATE_06_TEMPORAL_GRID_COMPLETENESS",
    ):
        assert gates[gate_id].passed is True, f"{gate_id} must pass on clean FX panel"

    assert "currency_pair" in _critical_cols(payload), "currency_pair must be critical as the panel entity key"
    assert "exchange_rate" in _critical_cols(payload)

    # Round 3 negative controls: the new gates must not false-positive on a clean macro panel.
    assert gates["TS_GATE_07_PROBABILISTIC_EVALUATION"].passed is True
    assert gates["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"].passed is True


def test_all_15_datasets_have_balanced_schema() -> None:
    """Dataset hygiene: 20 unique names, 8-20 rows, 8-14 columns each, timestamp present."""
    assert len(SWARM_TS_DATASETS) == 20
    names = [d["name"] for d in SWARM_TS_DATASETS]
    assert len(set(names)) == 20
    for d in SWARM_TS_DATASETS:
        assert 8 <= len(d["rows"]) <= 20, f"{d['name']} must have 8-20 rows"
        cols = set()
        temporal = False
        for row in d["rows"]:
            cols.update(row.keys())
            for key, val in row.items():
                kl = key.lower()
                if (
                    kl in ("timestamp", "datetime", "date", "ds", "month", "period")
                    or "date" in kl
                    or kl.startswith("d_")
                    or kl in ("wm_yr_wk",)
                ):
                    temporal = True
        assert 8 <= len(cols) <= 14, f"{d['name']} must have 8-14 columns, has {len(cols)}"
        assert temporal, f"{d['name']} must contain a timestamp column"


# ---------------------------------------------------------------------------
# Round 3 (T1-T4): wide day-grid audit, coherence/leakage, pinball mandate, CV plan
# ---------------------------------------------------------------------------


def _ds_by_name(name: str) -> dict[str, Any]:
    for ds in SWARM_TS_DATASETS:
        if ds["name"] == name:
            return ds
    raise KeyError(name)


def test_m5_wide_grid_missing_cell_and_prelaunch_detected() -> None:
    """T1: wide M5 grid with a dropped d_5 cell -> gate 6 fails + wide-grid audit finding."""
    ds = _ds_by_name("m5_wide_grid_gaps")
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    grid_gate = gates["TS_GATE_06_TEMPORAL_GRID_COMPLETENESS"]
    assert grid_gate.passed is False
    assert grid_gate.severity == "warning"
    assert "INCOMPLETE" in grid_gate.details
    assert "d_5" in grid_gate.affected_columns

    # Calendar axis itself is intact (contiguous d_1..d_7, no duplicates): gate 2 passes.
    axis_gate = gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"]
    assert axis_gate.passed is True
    assert "contiguous" in axis_gate.details

    wide = _finding(payload, "TS_FINDING_06_WIDE_DAY_GRID_AUDIT")
    assert wide is not None
    assert wide.severity == "warning"
    assert wide.metric_value["missing_cell_count"] == 1
    assert wide.metric_value["missing_cell_columns"] == ["d_5"]
    assert wide.metric_value["day_index_min"] == 1
    assert wide.metric_value["day_index_max"] == 7
    # HOBBIES_2_203 (never launched, 7 zero days) + HOBBIES_2_205 (late birth, 6 zero days).
    assert wide.metric_value["prelaunch_series_count"] == 2
    assert wide.metric_value["max_leading_zero_streak"] == 7
    assert wide.metric_value["misaligned_entity_count"] == 0
    assert "d_1" in wide.affected_columns and "d_5" in wide.affected_columns


def test_wide_day_grid_duplicate_and_missing_day_index_blockers() -> None:
    """T1 edge modes: duplicate day columns and schema gaps break the calendar axis (gate 2)."""
    harness = TimeSeriesHarness()

    dup_rows = [
        {"item_id": "X_1", "d_1": 1, "d_2": 2, "D_2": 5, "d_3": 0},
        {"item_id": "X_2", "d_1": 3, "d_2": 1, "D_2": 2, "d_3": 4},
    ]
    profile = profile_tabular_data("wide_duplicate_day_index", dup_rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=dup_rows)}
    axis_gate = gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"]
    assert axis_gate.passed is False
    assert axis_gate.severity == "blocker"
    assert "duplicate day indices [2]" in axis_gate.details

    gap_rows = [
        {"item_id": "Y_1", "d_1": 1, "d_2": 2, "d_3": 3, "d_5": 4},
        {"item_id": "Y_2", "d_1": 2, "d_2": 0, "d_3": 1, "d_5": 2},
    ]
    profile = profile_tabular_data("wide_schema_day_gap", gap_rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=gap_rows)}
    axis_gate = gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"]
    assert axis_gate.passed is False
    assert "non-contiguous" in axis_gate.details
    assert "[4]" in axis_gate.details


def test_m5_aggregate_coherence_incoherent_total_detected() -> None:
    """T2: Total column != sum of children on one date -> TS_GATE_08 coherence failure."""
    ds = _ds_by_name("m5_aggregate_level_coherence")
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    coh_gate = gates["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"]
    assert coh_gate.passed is False
    assert coh_gate.severity == "warning"
    assert "total_sales" in coh_gate.affected_columns
    details = coh_gate.details
    assert "hierarchical incoherence" in details
    assert "1 of 3 checked timestamp(s)" in details
    assert "2026-05-02" in details
    assert "total_sales=27.0" in details and "sum of 3 children=25.0" in details
    assert "MinT" in details

    # The other two dates are coherent; no cross-series issues on this fixture
    # (the trailing repair guidance mentions cross-series hygiene generically).
    assert "cross-series duplication" not in details
    assert "lead-lag leakage risk" not in details


def test_rossmann_cross_series_and_lead_lag_leakage_detected() -> None:
    """T2: ungrouped-merge peer column + lag-1 copied target -> TS_GATE_08 leakage failure."""
    ds = _ds_by_name("rossmann_lead_lag_leakage")
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    leak_gate = gates["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"]
    assert leak_gate.passed is False
    assert leak_gate.severity == "warning"
    assert "peer_sales" in leak_gate.affected_columns
    details = leak_gate.details
    assert "cross-series duplication" in details
    assert "peer_sales" in details
    assert "lead-lag leakage risk" in details
    assert "shifted by 1 step(s)" in details
    # The gate must explain the repair: grouped operations + MinT-style aggregation hygiene.
    assert "group" in details.lower()


def test_m5_uncertainty_quantile_gate_mandates_pinball_wis() -> None:
    """T3: 9-quantile forecast columns + metric=rmse -> TS_GATE_07 pinball/WIS mandate."""
    ds = _ds_by_name("m5_uncertainty_wspl")
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    quant_gate = gates["TS_GATE_07_PROBABILISTIC_EVALUATION"]
    assert quant_gate.passed is False
    assert quant_gate.severity == "warning"
    affected = quant_gate.affected_columns
    assert "q_0.005" in affected and "q_0.5" in affected and "q_0.995" in affected
    details = quant_gate.details
    assert "pinball" in details
    assert "WIS" in details
    assert "0.005/0.025/0.1/0.25/0.5/0.75/0.9/0.975/0.995" in details  # M5 9-quantile grid
    assert "rmse" in details
    assert "NOT quantile-aware" in details
    assert "Zero-inflation" in details  # sparse-series quantile caveat

    # Gate library ships the typed remediation for downstream consumers.
    gate_lib = {g.gate_id: g for g in payload.quality_gates}
    assert "TS_GATE_07_PROBABILISTIC_EVALUATION" in gate_lib
    assert "pinball" in gate_lib["TS_GATE_07_PROBABILISTIC_EVALUATION"].remediation.lower()
    assert "wis" in gate_lib["TS_GATE_07_PROBABILISTIC_EVALUATION"].remediation.lower()


def test_gefcom2014_cv_plan_emitted_on_pass() -> None:
    """T4: forecast_horizon metadata -> gate 3 passes AND emits a concrete walk-forward plan."""
    ds = _ds_by_name("gefcom2014_load_forecast")
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    split_gate = gates["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"]
    assert split_gate.passed is True
    details = split_gate.details
    assert "Recommended walk-forward plan" in details
    assert "4 expanding-window origins" in details
    assert "test window = H = 24 step(s)" in details
    assert "purge = 24" in details
    assert "embargo >= 24 step(s)" in details
    assert "max(train_timestamp) + embargo_steps <= min(val_timestamp)" in details

    cv_plan = _finding(payload, "TS_FINDING_07_CV_PLAN")
    assert cv_plan is not None
    assert cv_plan.severity == "insight"
    assert cv_plan.metric_value["horizon_steps"] == 24
    assert cv_plan.metric_value["n_origins"] == 4
    assert cv_plan.metric_value["test_window_steps"] == 24
    assert cv_plan.metric_value["purge_steps"] == 24
    assert cv_plan.metric_value["embargo_steps"] == 24
    assert cv_plan.metric_value["scheme"] == "expanding"
    assert "FVA" in cv_plan.recommended_action or "seasonal naive" in cv_plan.recommended_action

    # Clean panel negative controls for the new gates.
    assert gates["TS_GATE_07_PROBABILISTIC_EVALUATION"].passed is True
    assert gates["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"].passed is True


def test_hierarchical_coherence_edge_modes() -> None:
    """T2 unit-level: parent_id hierarchy coherence + coherent Total panel negative control."""
    harness = TimeSeriesHarness()

    # level/parent_id mode: TOTAL row says 100 but children CA+TX sum to 95.
    parent_rows = [
        {"node_id": "TOTAL", "parent_id": None, "date": "2026-06-01", "demand": 100.0},
        {"node_id": "CA", "parent_id": "TOTAL", "date": "2026-06-01", "demand": 60.0},
        {"node_id": "TX", "parent_id": "TOTAL", "date": "2026-06-01", "demand": 35.0},
    ]
    profile = profile_tabular_data("tourism_parent_hierarchy", parent_rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=parent_rows)}
    coh_gate = gates["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"]
    assert coh_gate.passed is False
    assert "TOTAL" in coh_gate.details and "95.0" in coh_gate.details

    # Coherent broadcast Total: gate 8 passes and says coherence was verified.
    coherent_rows: list[dict[str, Any]] = []
    for date, (vals, total) in {
        "2026-05-01": ([10.0, 12.0, 8.0], 30.0),
        "2026-05-02": ([11.0, 9.0, 5.0], 25.0),
        "2026-05-03": ([13.0, 10.0, 6.0], 29.0),
    }.items():
        for item_id, v in zip(["FOODS_3_551", "FOODS_3_552", "FOODS_3_553"], vals):
            coherent_rows.append(
                {
                    "date": date,
                    "state_id": "CA",
                    "store_id": "CA_1",
                    "item_id": item_id,
                    "sales": v,
                    "total_sales": total,
                    "sell_price": 3.29,
                    "snap_CA": 1,
                }
            )
    profile = profile_tabular_data("m5_aggregate_coherent_control", coherent_rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=coherent_rows)}
    coh_gate = gates["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"]
    assert coh_gate.passed is True
    assert "all 3 checked timestamp(s)" in coh_gate.details


def test_quantile_aware_metric_passes_probabilistic_gate() -> None:
    """T3 negative control: metric=pinball on quantile columns -> gate 7 passes."""
    harness = TimeSeriesHarness()
    rows = [
        {"item_id": "HOBBIES_3_009", "date": "2026-04-01", "sales": 10.0, "sell_price": 3.99, "snap_CA": 1, "q_0.1": 8.0, "q_0.5": 10.0, "q_0.9": 12.0},
        {"item_id": "HOBBIES_3_009", "date": "2026-04-02", "sales": 11.0, "sell_price": 3.99, "snap_CA": 0, "q_0.1": 8.0, "q_0.5": 10.0, "q_0.9": 12.0},
        {"item_id": "HOBBIES_3_009", "date": "2026-04-03", "sales": 9.0, "sell_price": 3.99, "snap_CA": 1, "q_0.1": 8.0, "q_0.5": 10.0, "q_0.9": 12.0},
        {"item_id": "HOBBIES_3_010", "date": "2026-04-01", "sales": 14.0, "sell_price": 5.49, "snap_CA": 0, "q_0.1": 12.0, "q_0.5": 14.0, "q_0.9": 16.0},
        {"item_id": "HOBBIES_3_010", "date": "2026-04-02", "sales": 13.0, "sell_price": 5.49, "snap_CA": 1, "q_0.1": 12.0, "q_0.5": 14.0, "q_0.9": 16.0},
        {"item_id": "HOBBIES_3_010", "date": "2026-04-03", "sales": 15.0, "sell_price": 5.49, "snap_CA": 0, "q_0.1": 12.0, "q_0.5": 14.0, "q_0.9": 16.0},
    ]
    profile = profile_tabular_data(
        "m5_uncertainty_pinball_control", rows, metadata={"metric": "pinball", "task": "quantile_forecast"}
    )
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}
    quant_gate = gates["TS_GATE_07_PROBABILISTIC_EVALUATION"]
    assert quant_gate.passed is True
    assert "pinball" in quant_gate.details.lower()


# ---------------------------------------------------------------------------
# Round 3 (T5): pure-Python ADF (OLS + MacKinnon criticals + Newey-West) / KPSS
# ---------------------------------------------------------------------------


def _deterministic_noise(n: int, seed: int) -> list[float]:
    """Deterministic pseudo-noise in [-1, 1) via a fixed LCG (no random module needed)."""
    state = seed
    out: list[float] = []
    for _ in range(n):
        state = (state * 1103515245 + 12345) % (2**31)
        out.append((state / 2**30) - 1.0)
    return out


def test_pure_python_adf_kPSS_regime_matrix() -> None:
    """T5: ADF+KPSS classify a random walk vs a stationary AR(1) vs a differenced trend."""
    from services.timeseries_harness.stationarity import (
        adf_test,
        kpss_test,
        stationarity_regime,
    )

    # Unit-root random walk: ADF must fail to reject, KPSS must reject stationarity.
    walk = [0.0]
    for e in _deterministic_noise(119, 42):
        walk.append(walk[-1] + e)
    adf_w = adf_test(walk)
    kpss_w = kpss_test(walk)
    assert adf_w is not None and kpss_w is not None
    assert adf_w["reject_unit_root_5pct"] is False
    assert adf_w["t_stat"] == pytest.approx(-1.3077, abs=1e-3)
    assert adf_w["critical_5pct"] == -2.86  # hard-coded MacKinnon constant-case critical
    assert adf_w["t_stat_hac_newey_west"] is not None
    assert kpss_w["reject_stationarity_5pct"] is True
    assert kpss_w["critical_5pct"] == 0.463  # Kwiatkowski et al. 1992 level case
    assert stationarity_regime(adf_w, kpss_w) == "Unit-root (first-difference the series)"

    # Stationary mean-reverting AR(1): both tests agree on stationarity.
    ar = [5.0]
    for e in _deterministic_noise(119, 7):
        ar.append(0.3 * ar[-1] + e)
    adf_a = adf_test(ar)
    kpss_a = kpss_test(ar)
    assert adf_a["reject_unit_root_5pct"] is True
    assert adf_a["t_stat"] == pytest.approx(-10.2731, abs=1e-3)
    assert kpss_a["reject_stationarity_5pct"] is False
    assert stationarity_regime(adf_a, kpss_a) == "Stationary"

    # Deterministic trend is non-stationary in levels, Stationary after differencing
    # (the research's airline benchmark recipe: differenced variant must pass).
    trend = [round(112.0 + 2.2 * i + 18.0 * math.sin(math.radians(30 * i)), 1) for i in range(60)]
    adf_t = adf_test(trend)
    kpss_t = kpss_test(trend)
    assert stationarity_regime(adf_t, kpss_t).startswith("Unit-root")
    differenced = [trend[i] - trend[i - 1] for i in range(1, len(trend))]
    adf_d = adf_test(differenced)
    kpss_d = kpss_test(differenced)
    assert adf_d["reject_unit_root_5pct"] is True
    assert kpss_d["reject_stationarity_5pct"] is False
    assert stationarity_regime(adf_d, kpss_d) == "Stationary"

    # Guards: too-short and constant series return None instead of computing garbage.
    assert adf_test([1.0, 2.0, 3.0]) is None
    assert kpss_test([1.0, 2.0]) is None
    assert adf_test([5.0] * 50) is None
    assert kpss_test([5.0] * 50) is None


def test_stationarity_tests_wired_into_finding_03() -> None:
    """T5 wire-in: a >=40-obs contiguous series gets real ADF/KPSS fields in finding 03;
    pooled wide-grid day cells (not one series) stay on the heuristic screen only."""
    from datetime import date, timedelta

    harness = TimeSeriesHarness()
    start = date(2026, 1, 1)
    long_rows = [
        {
            "date": (start + timedelta(days=i)).isoformat(),
            "sales": round(100.0 + 1.5 * i + 6.0 * math.sin(math.radians(30 * i)), 2),
        }
        for i in range(48)
    ]
    profile = profile_tabular_data("daily_revenue_long_series", long_rows)
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=long_rows)}
    stat = findings["TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION"]
    assert stat.severity == "warning"
    assert "adf_t_stat" in stat.metric_value
    assert stat.metric_value["adf_reject_unit_root_5pct"] is False
    assert stat.metric_value["kpss_reject_stationarity_5pct"] is True
    assert stat.metric_value["stationarity_regime"] == "Unit-root (first-difference the series)"
    assert stat.metric_value["adf_critical_5pct"] == -2.86
    assert stat.metric_value["kpss_critical_5pct"] == 0.463
    assert "ADF t=" in stat.interpretation and "KPSS eta=" in stat.interpretation
    assert "first-difference" in stat.recommended_action
    # Heuristic screen still present alongside the real tests.
    assert stat.metric_value["non_stationary_flag"] is True

    # Negative control: the pooled wide M5 day cells are NOT a single series -> no ADF fields.
    ds = _ds_by_name("m5_walmart_demand")
    payload = _orchestrate(ds).primary_harness
    pooled = _finding(payload, "TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION")
    assert pooled is not None
    assert "adf_t_stat" not in pooled.metric_value
    assert "stationarity_regime" not in pooled.metric_value


# ---------------------------------------------------------------------------
# Round 5 REAL-DATA FIX (P1-2 .. P1-9): regression tests for the four real datasets
# (airline, sunspots, beijing pm2.5, appl 1980-2014). Each test reproduces the exact
# real-data schema of benchmark/real_data/timeseries_validation.json and asserts the
# previously-broken behavior now works.
# ---------------------------------------------------------------------------

# Exact PRSA export schema (UCI ID 381): No,year,month,day,hour,pm2.5,DEWP,TEMP,PRES,
# cbwd,Iws,Is,Ir — hourly 2010-01-01, with two 'NA' pm2.5 sensor dropouts (hours 1, 3).
BEIJING_REAL_SCHEMA_ROWS: list[dict[str, Any]] = [
    {
        "No": i + 1,
        "year": 2010,
        "month": 1,
        "day": 1,
        "hour": i,
        "pm2.5": v,
        "DEWP": -16 + (i % 3),
        "TEMP": -6 - (i % 4),
        "PRES": 1027 + (i % 5),
        "cbwd": "SE" if i % 4 == 0 else "NW",
        "Iws": round(1.5 + 0.4 * i, 2),
        "Is": 0,
        "Ir": 0,
    }
    for i, v in enumerate(
        [129.0, "NA", 148.0, "NA", 159.0, 181.0, 138.0, 142.0, 155.0, 164.0, 172.0, 150.0]
    )
]

# Exact airline-passengers.csv schema (Month 'YYYY-MM', Passengers) with the real
# 1949-01..1950-07 values.
AIRLINE_PAX_1949 = [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118]
AIRLINE_PAX_1950_JUL = [145, 150, 178, 163, 172, 178, 199]
AIRLINE_REAL_SCHEMA_ROWS: list[dict[str, Any]] = [
    {"Month": f"{y}-{m:02d}", "Passengers": v}
    for y, pax in ((1949, AIRLINE_PAX_1949), (1950, AIRLINE_PAX_1950_JUL))
    for m, v in enumerate(pax, start=1)
]


def test_canonical_token_unifies_pm25_spellings() -> None:
    """P1-7: pm2.5/PM2_5/pm2_5/pm25 all canonicalize to the shared 'pm25' token."""
    from services.timeseries_harness.harness import canonical_token

    for variant in ("pm2.5", "PM2.5", "pm2_5", "PM2_5", "pm25", "PM25", "pm 2.5"):
        assert canonical_token(variant) == "pm25", variant
    # Core shared-tokenizer contract (libs.harness_core.canonical_token): lowercase,
    # squash dotted/scored numerics, drop remaining non-alphanumerics.
    assert canonical_token("PRES") == "pres"
    assert canonical_token("close_price") == "closeprice"


def test_beijing_real_schema_targets_pm25_and_composes_hourly_axis() -> None:
    """P1-7 + P1-9: 'pm2.5' is the audited target; 'No' is never target, entity, or axis."""
    profile = profile_tabular_data("beijing_pm25_real_schema", BEIJING_REAL_SCHEMA_ROWS)

    # The harness target regex must reach the canonical 'pm25' spelling of 'pm2.5'.
    targets = TS_HARNESS._find_target_columns(profile)
    assert targets == ["pm2.5"]
    assert "No" not in targets
    # P1-9: the dense 1..N row-index ramp must not become the (vacuous) entity key.
    assert "No" not in TS_HARNESS._find_entity_columns(profile)

    payload = _orchestrate(
        {"name": "beijing_pm25_real_schema", "rows": BEIJING_REAL_SCHEMA_ROWS, "metadata": {}}
    ).primary_harness
    assert payload.industry == IndustryType.TIMESERIES

    # The mission's target check: TS_FINDING_05 audits the pm2.5 column and catches the NAs.
    miss = _finding(payload, "TS_FINDING_05_TARGET_GAP_MISSINGNESS")
    assert miss is not None
    assert miss.metric_value["target_column"] == "pm2.5"
    assert miss.metric_value["missing_target_rows"] == 2
    assert miss.metric_value["sample_missing_ratio"] == pytest.approx(2 / 12, abs=1e-3)
    assert miss.severity == "warning"

    # Stationarity runs on pm2.5 levels, NOT the row-index ramp (first half of the
    # 10 non-null readings averages 151.0; the No-ramp would average 3.5).
    stat = _finding(payload, "TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION")
    assert stat.affected_columns == ["pm2.5"]
    assert stat.metric_value["first_half_mean"] == pytest.approx(151.0, abs=1e-3)

    # P1-8: year/month/day/hour composed into a timestamp axis -> the hourly grid is
    # genuinely verified (median step 3600s, zero gaps), not skipped.
    grid = _finding(payload, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    assert grid.metric_value["median_step_seconds"] == 3600.0
    assert grid.metric_value["irregular_gap_intervals"] == 0
    assert grid.metric_value["composite_date_parts"] == ["year", "month", "day", "hour"]

    gates = _gate_map(payload)
    assert gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"].passed is True
    g6 = gates["TS_GATE_06_TEMPORAL_GRID_COMPLETENESS"]
    assert g6.passed is True
    assert "regular" in g6.details.lower()
    assert g6.evidence["median_step_seconds"] == 3600.0

    # Canonical matching reaches the guidance templates too: pm2.5 is the target series.
    assert "pm2.5" in _critical_cols(payload)


def test_beijing_composed_axis_catches_missing_hour() -> None:
    """P1-8 negative control: a dropped hour is caught through the composed axis."""
    holed = [r for r in BEIJING_REAL_SCHEMA_ROWS if r["hour"] != 5]
    payload = _orchestrate({"name": "beijing_pm25_real_schema", "rows": holed, "metadata": {}}).primary_harness

    grid = _finding(payload, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    assert grid.metric_value["median_step_seconds"] == 3600.0
    assert grid.metric_value["irregular_gap_intervals"] == 1
    assert grid.metric_value["estimated_missing_grid_steps"] == 1
    assert grid.severity == "warning"

    gates = _gate_map(payload)
    g6 = gates["TS_GATE_06_TEMPORAL_GRID_COMPLETENESS"]
    assert g6.passed is False
    assert "IRREGULAR" in g6.details
    # Finding and gate agree through the composed axis.
    assert g6.evidence["irregular_gap_intervals"] == grid.metric_value["irregular_gap_intervals"]


def test_composite_date_part_metadata_consumption_and_local_fallback() -> None:
    """P1-8: core composite-axis metadata is consumed; local detection is the fallback."""
    profile = profile_tabular_data("beijing_pm25_real_schema", BEIJING_REAL_SCHEMA_ROWS)

    # Local fallback detection (exact lowercase part names, in-range numeric samples).
    assert TS_HARNESS._find_composite_date_part_columns(profile) == ["year", "month", "day", "hour"]

    # Core-shipped metadata variants are honored when present (core-agent-r5 contract:
    # metadata['composite_temporal_axis'] = {"parts": {...}, "columns": [...]}).
    core_axis = {
        "parts": {"year": "year", "month": "month", "day": "day", "hour": "hour"},
        "columns": ["year", "month", "day", "hour"],
    }
    for meta in (
        {"composite_temporal_axis": core_axis},
        {"composite_date_parts": "year,month,day,hour"},
        {"date_part_columns": ["year", "month", "day", "hour"]},
    ):
        meta_profile = profile_tabular_data(
            "beijing_pm25_real_schema", BEIJING_REAL_SCHEMA_ROWS, metadata=meta
        )
        assert TS_HARNESS._find_composite_date_part_columns(meta_profile) == [
            "year",
            "month",
            "day",
            "hour",
        ], meta

    # The live profiler publishes the composite axis itself (core P1-8) — consumed as-is.
    live_profile = profile_tabular_data("beijing_pm25_real_schema", BEIJING_REAL_SCHEMA_ROWS)
    assert "composite_temporal_axis" in live_profile.metadata
    assert TS_HARNESS._find_composite_date_part_columns(live_profile) == [
        "year",
        "month",
        "day",
        "hour",
    ]

    # Unknown declared names are ignored -> local detection still rescues the axis.
    bogus_profile = profile_tabular_data(
        "beijing_pm25_real_schema",
        BEIJING_REAL_SCHEMA_ROWS,
        metadata={"composite_date_parts": "yr,mth,d"},
    )
    assert TS_HARNESS._find_composite_date_part_columns(bogus_profile) == [
        "year",
        "month",
        "day",
        "hour",
    ]

    # Core-shipped profile field (DatasetProfile extra="allow") wins over local detection.
    attr_profile = profile.model_copy(
        update={"composite_temporal_axis": {"parts": {"year": "year"}, "columns": ["year", "month", "day", "hour"]}}
    )
    assert TS_HARNESS._find_composite_date_part_columns(attr_profile) == [
        "year",
        "month",
        "day",
        "hour",
    ]


def test_sampling_stride_metadata_consumption() -> None:
    """Core orchestrator declares `sampling_stride` when it decimates findings rows
    (Round-5 `sampled_strided` cap). The grid audit measures deltas in sample units
    but reports the UNDERLYING cadence honestly (18,000s stride-5 = hourly)."""
    rows = [
        {"timestamp": f"2026-01-01 {h:02d}:00:00", "load_mw": 100.0 + h}
        for h in (0, 5, 10, 15, 20)
    ]
    harness = TimeSeriesHarness()
    profile = profile_tabular_data(
        "strided_hourly",
        rows,
        metadata={"sampling_stride": 5, "sampling_method": "sampled_strided"},
    )

    findings = {
        f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)
    }
    grid = findings["TS_FINDING_02_TEMPORAL_GRID_AND_GAPS"]
    assert grid.metric_value["median_step_seconds"] == 18000.0  # measured in sample units
    assert grid.metric_value["sampling_stride"] == 5
    assert grid.metric_value["underlying_median_step_seconds"] == 3600.0
    assert grid.metric_value["inferred_frequency"] == "hourly"  # not 'irregular'
    assert "decimated" in grid.interpretation

    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}
    g6 = gates["TS_GATE_06_TEMPORAL_GRID_COMPLETENESS"]
    assert g6.passed is True
    assert "decimated" in g6.details
    assert g6.evidence["sampling_stride"] == 5
    assert g6.evidence["underlying_median_step_seconds"] == 3600.0


def test_yyyy_mm_monthly_grid_actually_verifies() -> None:
    """P1-2: 'YYYY-MM' stamps parse; the monthly grid is VERIFIED (median step > 0)."""
    from services.timeseries_harness.harness import _parse_sortable_timestamp

    assert _parse_sortable_timestamp("1949-01")[0] == 1
    assert _parse_sortable_timestamp("1749-01")[0] == 1  # 1749 sunspot history start
    assert _parse_sortable_timestamp("1949-01")[1] < _parse_sortable_timestamp("1949-12")[1]

    payload = _orchestrate(
        {"name": "airline_passengers", "rows": AIRLINE_REAL_SCHEMA_ROWS, "metadata": {}}
    ).primary_harness
    grid = _finding(payload, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    mv = grid.metric_value
    assert mv["median_step_seconds"] > 2_000_000  # deltas actually computed (was 0.0)
    assert mv["median_step_seconds"] < 3_000_000  # monthly cadence
    assert mv["irregular_gap_intervals"] == 0
    assert mv["inferred_frequency"] == "monthly"
    assert mv["unparseable_timestamp_rows"] == 0
    assert grid.severity == "insight"

    gates = _gate_map(payload)
    g6 = gates["TS_GATE_06_TEMPORAL_GRID_COMPLETENESS"]
    assert g6.passed is True
    assert "regular" in g6.details.lower()  # verified, no longer "skipped"
    assert gates["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"].passed is True

    # Negative control: drop March 1950 -> the missing month MUST be caught now.
    holed = [r for r in AIRLINE_REAL_SCHEMA_ROWS if r["Month"] != "1950-03"]
    payload2 = _orchestrate({"name": "airline_passengers", "rows": holed, "metadata": {}}).primary_harness
    grid2 = _finding(payload2, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    assert grid2.metric_value["irregular_gap_intervals"] == 1
    assert grid2.metric_value["estimated_missing_grid_steps"] == 1
    assert grid2.severity == "warning"
    g6b = _gate_map(payload2)["TS_GATE_06_TEMPORAL_GRID_COMPLETENESS"]
    assert g6b.passed is False
    assert "IRREGULAR" in g6b.details


def test_minimal_canonical_two_column_series_routes_timeseries() -> None:
    """P1-6: datetime+value two-column numeric panel carries timeseries affinity >= 0.30."""
    natural = profile_tabular_data("airline_passengers", AIRLINE_REAL_SCHEMA_ROWS)
    neutral = profile_tabular_data("uploaded_dataset", AIRLINE_REAL_SCHEMA_ROWS)
    for prof in (natural, neutral):
        affinity = TS_HARNESS.detect_affinity(prof)
        assert affinity >= 0.30, f"minimal canonical series affinity {affinity} < 0.30"

    # End-to-end under the fully neutral name: the Box-Jenkins series reaches the
    # time-series harness instead of generic EDA (the Round-4 flagship misroute).
    resp = _orchestrate({"name": "uploaded_dataset", "rows": AIRLINE_REAL_SCHEMA_ROWS, "metadata": {}})
    assert resp.routing_decision.primary_industry == IndustryType.TIMESERIES
    scores = resp.routing_decision.scores
    assert scores[IndustryType.TIMESERIES.value] == max(scores.values())
    assert scores[IndustryType.TIMESERIES.value] >= 0.30
    payload = resp.primary_harness
    assert payload.industry == IndustryType.TIMESERIES
    # The flagship stationarity machinery now runs in the live pipeline (n=19 < 40,
    # so the heuristic screen fires; routing was the fix, not the test statistic).
    assert _finding(payload, "TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION") is not None

    # Negative controls: the floor is deliberately narrow.
    id_value_rows = [{"customer_id": i, "balance": float(i * 37)} for i in range(1, 25)]
    assert TS_HARNESS.detect_affinity(profile_tabular_data("uploaded_dataset", id_value_rows)) < 0.20
    unparseable_month_rows = [
        {"month": ["Jan", "Feb", "Mar", "Apr", "May"][i % 5], "value": float(i)}
        for i in range(24)
    ]
    assert (
        TS_HARNESS.detect_affinity(profile_tabular_data("uploaded_dataset", unparseable_month_rows))
        < 0.30
    )


def test_adf_kpss_cap_raised_to_5000_on_long_series() -> None:
    """P1-5: n=2050 (above the old 2000 cap) now gets the real ADF/KPSS regime matrix."""
    from datetime import date, timedelta

    start = date(2000, 1, 1)
    vals: list[float] = [50.0]
    for e in _deterministic_noise(2049, 99):
        vals.append(2.0 + 0.35 * (vals[-1] - 2.0) + 3.0 * e)
    rows = [
        {"date": (start + timedelta(days=i)).isoformat(), "close": round(v, 6)}
        for i, v in enumerate(vals)
    ]
    assert len(rows) == 2050

    harness = TimeSeriesHarness()
    profile = profile_tabular_data("long_daily_close", rows)
    findings = {
        f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)
    }
    stat = findings["TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION"]
    assert "adf_t_stat" in stat.metric_value  # the old code skipped n > 2000 outright
    assert "kpss_eta_stat" in stat.metric_value
    assert "stationarity_regime" in stat.metric_value
    assert "adf_kpss_note" not in stat.metric_value
    assert stat.metric_value["adf_reject_unit_root_5pct"] is True  # stationary AR(1)
    assert stat.metric_value["adf_critical_5pct"] == -2.86


def test_adf_kpss_time_budget_timeout_falls_back_honestly(monkeypatch) -> None:
    """P1-5: exceeding the wall-clock budget aborts to the heuristic screen, honestly noted."""
    import services.timeseries_harness.harness as ts_harness_module
    from datetime import date, timedelta

    monkeypatch.setattr(ts_harness_module, "_TS_ADF_KPSS_TIME_BUDGET_S", 0.0)
    start = date(2020, 1, 1)
    rows = [
        {"date": (start + timedelta(days=i)).isoformat(), "sales": 100.0 + 2.0 * i}
        for i in range(60)
    ]
    harness = TimeSeriesHarness()
    profile = profile_tabular_data("budget_timeout_series", rows)
    findings = {
        f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)
    }
    stat = findings["TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION"]
    # No fake test statistics: the joint matrix is absent and the abort is reported.
    assert "adf_t_stat" not in stat.metric_value
    assert "stationarity_regime" not in stat.metric_value
    note = stat.metric_value["adf_kpss_note"]
    assert "wall-clock" in note
    assert "heuristic" in note
    assert note in stat.interpretation
    # The heuristic split-half screen still ran.
    assert stat.metric_value["non_stationary_flag"] is True


def test_stationarity_time_budget_guard_semantics() -> None:
    """P1-5 unit level: budgets abort honestly; a generous budget is bit-identical; numpy fast path."""
    from services.timeseries_harness.stationarity import (
        StationarityTimeBudgetExceeded,
        adf_test,
        kpss_test,
    )

    walk = [0.0]
    for e in _deterministic_noise(119, 42):
        walk.append(walk[-1] + e)

    # Generous budget: the pure path (n < 600) produces bit-identical results.
    assert adf_test(walk, time_budget_s=30.0) == adf_test(walk)
    assert kpss_test(walk, time_budget_s=30.0) == kpss_test(walk)

    # Zero budget: abort with the dedicated exception instead of stalling.
    with pytest.raises(StationarityTimeBudgetExceeded):
        adf_test(walk, time_budget_s=0.0)
    with pytest.raises(StationarityTimeBudgetExceeded):
        kpss_test(walk, time_budget_s=0.0)

    # Large-n numpy fast path (n >= 600) selects the same decision on a stationary AR(1).
    long_vals: list[float] = [50.0]
    for e in _deterministic_noise(799, 7):
        long_vals.append(2.0 + 0.35 * (long_vals[-1] - 2.0) + 3.0 * e)
    fast = adf_test(long_vals, time_budget_s=5.0)
    assert fast is not None
    assert fast["reject_unit_root_5pct"] is True
    assert fast["nobs"] >= 600


def test_finding_and_gate_weekend_exemption_consistency() -> None:
    """P1-4: TS_FINDING_02 reuses the gate's structural non-trading-day exemption.

    Business-day series over 4 weeks with one weekday exchange-holiday closure: the
    finding and the gate must report the SAME grid audit (the AAPL payload used to
    contradict itself: 1,830 flagged gaps vs 288 after weekend exemption).
    """
    from datetime import date, timedelta

    d = date(2026, 3, 2)
    business_days: list[date] = []
    while len(business_days) < 20:
        if d.weekday() < 5:
            business_days.append(d)
        d += timedelta(days=1)
    assert business_days[10].weekday() == 0  # the third Monday
    dates = [dd for dd in business_days if dd != business_days[10]]  # holiday closure
    rows = [
        {
            "date": dd.isoformat(),
            "open": 100.0 + 0.5 * i,
            "high": 101.0 + 0.5 * i,
            "low": 99.0 + 0.5 * i,
            "close": 100.5 + 0.5 * i,
            "volume": 1000 + i,
        }
        for i, dd in enumerate(dates)
    ]

    payload = _orchestrate({"name": "exchange_daily_bars", "rows": rows, "metadata": {}}).primary_harness
    gates = _gate_map(payload)
    grid_gate = gates["TS_GATE_06_TEMPORAL_GRID_COMPLETENESS"]
    grid = _finding(payload, "TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")

    # THE FIX: one payload, one answer — finding and gate share the exemption logic.
    assert grid_gate.evidence is not None
    assert (
        grid.metric_value["irregular_gap_intervals"]
        == grid_gate.evidence["irregular_gap_intervals"]
    )
    assert (
        grid.metric_value["estimated_missing_grid_steps"]
        == grid_gate.evidence["estimated_missing_grid_steps"]
    )
    assert (
        grid.metric_value["structural_non_trading_gaps_exempted"]
        == grid_gate.evidence["structural_non_trading_gaps_exempted"]
    )
    # The two pure-weekend skips (Fri->Mon) are exempted; only the weekday holiday
    # closure (Fri->Tue across the dropped Monday) is flagged as missing.
    assert grid.metric_value["structural_non_trading_gaps_exempted"] == 2
    assert grid.metric_value["exempted_missing_grid_steps"] == 4
    assert grid.metric_value["irregular_gap_intervals"] == 1
    assert grid.metric_value["estimated_missing_grid_steps"] == 3
    assert grid.severity == "warning"  # weekends no longer inflate the finding
    assert grid_gate.passed is False
    assert "trading" in grid_gate.details  # exchange-calendar remedy, not calendar reindex


# ---------------------------------------------------------------------------
# Round 7 (P3 honesty + P1.6 ts temporal mandate): sMAPE removal, benchmark-honest
# LOW-bar wording, adversarial-validation CV-plan line, agent-report random-split veto,
# FM pretraining-overlap caveat, MinT benchmark wording, cross-series split note.
# ---------------------------------------------------------------------------


def _collect_text(value: Any, out: list[str]) -> None:
    """Recursively collect every string from pydantic models / dicts / lists."""
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            out.append(str(k))
            _collect_text(v, out)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            _collect_text(item, out)
    elif hasattr(value, "model_dump"):
        _collect_text(value.model_dump(), out)


def _all_harness_output_text() -> list[str]:
    """Every string the timeseries harness/library can emit: playbook constants,
    per-sub-domain angles/gates/insights/workflows, and full runtime payloads."""
    from services.timeseries_harness import playbooks as ts_playbooks

    out: list[str] = []
    for const in (
        ts_playbooks.SUB_DOMAINS,
        ts_playbooks.FIELD_GUIDANCE_TEMPLATES,
        ts_playbooks.ANALYSIS_ANGLES_LIBRARY,
        ts_playbooks.QUALITY_GATES_LIBRARY,
        ts_playbooks.COMPETITION_INSIGHTS_LIBRARY,
    ):
        _collect_text(const, out)
    wiki_profile = profile_tabular_data(
        "wikipedia_web_traffic", _ds_by_name("wikipedia_web_traffic")["rows"]
    )
    for sub in (SUB_DEMAND, SUB_TELEMETRY, SUB_MACRO):
        _collect_text(TS_HARNESS.get_analysis_angles(wiki_profile, sub), out)
        _collect_text(TS_HARNESS.get_quality_gates(sub), out)
        _collect_text(TS_HARNESS.get_competition_insights(sub), out)
        _collect_text(TS_HARNESS.get_step_by_step_workflow(sub), out)
    for ds in SWARM_TS_DATASETS:
        payload = _orchestrate(ds).primary_harness
        dumped = payload.model_dump()
        dumped.pop("dataset_profile", None)  # harness-emitted text only, not echoed inputs
        _collect_text(dumped, out)
    return out


def test_round7_no_smape_in_any_timeseries_output_text() -> None:
    """P3 (L10 F5/F19): sMAPE must not be recommended anywhere in harness output.

    FPP3 does not recommend sMAPE either; zero-scale guidance is MASE/RMSSE/WAPE with
    an explicit zero-scale caveat. Only historical changelog comments (source code,
    not output) may still mention it.
    """
    offenders = [t for t in _all_harness_output_text() if "smape" in t.lower()]
    assert not offenders, f"'smape' found in timeseries output text: {offenders[:3]}"


def test_round7_gate07_and_ts06_angle_carry_low_bar_benchmark_honesty() -> None:
    """P3 (L10 F4/F17): beating seasonal naive is a LOW bar - M5 7.5%/2,666 stat-benchmark
    honesty, ETS/ARIMA as the practical bar, skill scores with bootstrap CIs."""
    ds = _ds_by_name("m5_uncertainty_wspl")
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    quant_gate = gates["TS_GATE_07_PROBABILISTIC_EVALUATION"]
    assert quant_gate.passed is False
    for token in ("LOW bar", "7.5%", "2,666", "ETS/ARIMA", "bootstrap CIs", "fev-bench/GIFT-Eval"):
        assert token in quant_gate.details, token

    # Quantile-aware pass branch carries the same honesty.
    rows = [
        {"item_id": "HOBBIES_3_009", "date": "2026-04-01", "sales": 10.0, "q_0.1": 8.0, "q_0.5": 10.0, "q_0.9": 12.0},
        {"item_id": "HOBBIES_3_009", "date": "2026-04-02", "sales": 11.0, "q_0.1": 8.0, "q_0.5": 10.0, "q_0.9": 12.0},
        {"item_id": "HOBBIES_3_009", "date": "2026-04-03", "sales": 9.0, "q_0.1": 8.0, "q_0.5": 10.0, "q_0.9": 12.0},
    ]
    profile = profile_tabular_data(
        "m5_uncertainty_pinball_lowbar", rows, metadata={"metric": "pinball", "task": "quantile_forecast"}
    )
    pass_gate = {
        g.gate_id: g for g in TS_HARNESS.evaluate_quality_gates(profile, sample_rows=rows)
    }["TS_GATE_07_PROBABILISTIC_EVALUATION"]
    assert pass_gate.passed is True
    assert "LOW bar" in pass_gate.details and "7.5%" in pass_gate.details

    # Library (doc) text and the walk-forward angle carry the same framing.
    gate_lib = {g.gate_id: g for g in payload.quality_gates}
    lib_remediation = gate_lib["TS_GATE_07_PROBABILISTIC_EVALUATION"].remediation
    assert "LOW bar" in lib_remediation and "7.5%" in lib_remediation and "ETS/ARIMA" in lib_remediation
    ts06 = next(a for a in payload.analysis_angles if a.angle_id == "TS_06_WALK_FORWARD_CV_AND_SCALE_FREE_METRICS")
    assert "LOW bar" in ts06.methodology and "7.5%" in ts06.methodology
    assert "ETS/ARIMA" in ts06.methodology and "bootstrap CIs" in ts06.methodology
    assert "smape" not in ts06.methodology.lower()
    assert "smape" not in [m.lower() for m in ts06.key_metrics]


def test_round7_cv_plan_emits_adversarial_validation_line() -> None:
    """P1.6-ts (L15 takeaway 8): the CV-plan emitter mandates train-vs-test AUC
    (adversarial validation) as the standard cheap shift detector on both branches."""
    ds = _ds_by_name("gefcom2014_load_forecast")
    payload = _orchestrate(ds).primary_harness
    gates = _gate_map(payload)

    split_gate = gates["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"]
    assert split_gate.passed is True
    assert "adversarial validation" in split_gate.details
    assert "shift detector" in split_gate.details

    cv_plan = _finding(payload, "TS_FINDING_07_CV_PLAN")
    assert cv_plan is not None
    assert cv_plan.metric_value["adversarial_validation_check"] == (
        "train-vs-test AUC (adversarial validation) is the standard cheap shift detector - run it"
    )
    assert "adversarial validation" in cv_plan.recommended_action

    # Veto branch (m4 random-kfold fixture): the corrective plan carries the line too.
    m4_payload = _orchestrate(_ds_by_name("m4_competition_quarterly")).primary_harness
    m4_gate = _gate_map(m4_payload)["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"]
    assert m4_gate.passed is False
    assert "Corrective walk-forward plan" in m4_gate.details
    assert "adversarial validation" in m4_gate.details


def test_round7_agent_report_random_split_text_vetoed_on_timestamped_panel() -> None:
    """P1.6-ts: agent report / CV-plan free text implying a random split is vetoed on
    timestamped panels; temporal-affirming reports and non-temporal datasets are exempt."""
    panel_rows = _ds_by_name("wikipedia_web_traffic")["rows"]

    bad = _orchestrate(
        {
            "name": "wikipedia_web_traffic",
            "rows": panel_rows,
            "metadata": {
                "report": "Plan: evaluate with a stratified k-fold split across all page rows.",
                "forecast_horizon": 6,
            },
        }
    ).primary_harness
    split_gate = _gate_map(bad)["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"]
    assert split_gate.passed is False
    assert split_gate.severity == "blocker"
    assert "RANDOM split" in split_gate.details
    assert "stratified" in split_gate.details
    assert "walk-forward" in split_gate.details.lower()  # existing veto text stays
    assert "Corrective walk-forward plan" in split_gate.details

    # Temporal-affirming report + bare "random forest" do NOT trip the guard.
    good = _orchestrate(
        {
            "name": "wikipedia_web_traffic",
            "rows": panel_rows,
            "metadata": {
                "report": "Plan: walk-forward rolling-origin evaluation with random forest features.",
                "forecast_horizon": 6,
            },
        }
    ).primary_harness
    assert _gate_map(good)["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"].passed is True

    # A random-split report on a NON-timestamped table is out of the temporal mandate's
    # scope (the healthcare sibling owns non-forecasting contexts; ids stay distinct).
    no_dates_rows = [{"series_id": "A", "value": 1.0}, {"series_id": "B", "value": 2.0}]
    no_dates_profile = profile_tabular_data(
        "non_temporal_table", no_dates_rows, metadata={"report": "Plan: stratified k-fold split."}
    )
    gate_results = {
        g.gate_id: g
        for g in TS_HARNESS.evaluate_quality_gates(no_dates_profile, sample_rows=no_dates_rows)
    }
    assert gate_results["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"].passed is True


def test_round7_fm_metadata_finding_fires_and_is_silent_without() -> None:
    """P3 (L10 F24 + L04 F13): FM/LLM-forecast metadata -> ts_finding_fm_pretraining_overlap
    warning (6% of 401 datasets never in TSFM pretraining; LLM backtests != skill)."""
    fm_rows = [
        {"series_id": "FM_A", "date": "2026-01-01", "sales": 10.0, "sell_price": 2.0, "onpromotion": 0},
        {"series_id": "FM_A", "date": "2026-01-02", "sales": 12.0, "sell_price": 2.0, "onpromotion": 1},
        {"series_id": "FM_A", "date": "2026-01-03", "sales": 9.0, "sell_price": 2.1, "onpromotion": 0},
        {"series_id": "FM_A", "date": "2026-01-04", "sales": 14.0, "sell_price": 2.1, "onpromotion": 1},
        {"series_id": "FM_B", "date": "2026-01-01", "sales": 5.0, "sell_price": 1.0, "onpromotion": 0},
        {"series_id": "FM_B", "date": "2026-01-02", "sales": 6.0, "sell_price": 1.0, "onpromotion": 0},
        {"series_id": "FM_B", "date": "2026-01-03", "sales": 4.0, "sell_price": 1.1, "onpromotion": 1},
        {"series_id": "FM_B", "date": "2026-01-04", "sales": 7.0, "sell_price": 1.1, "onpromotion": 0},
    ]

    # (a) metadata key `forecast_model` with a known FM name -> finding fires end-to-end.
    payload = _orchestrate(
        {"name": "fm_forecast_panel", "rows": fm_rows, "metadata": {"forecast_model": "chronos-t5-small"}}
    ).primary_harness
    fm = _finding(payload, "ts_finding_fm_pretraining_overlap")
    assert fm is not None
    assert fm.severity == "warning"
    assert "chronos" in fm.metric_value["matched_model_tokens"]
    assert fm.metric_value["metadata_keys"] == ["forecast_model"]
    assert fm.metric_value["datasets_never_in_tsfm_pretraining_pct"] == 6
    assert fm.metric_value["benchmark_datasets_surveyed"] == 401
    for token in ("6%", "401", "2510.13654", "2608.02985"):
        assert token in fm.interpretation, token
    assert "temporal-barrier" in fm.recommended_action or "pretraining-overlap" in fm.recommended_action
    assert "not skill evidence" in fm.recommended_action

    # (b) free-text mention in metadata fires too (Moirai + TimesFM named in notes).
    profile = profile_tabular_data(
        "fm_forecast_panel",
        fm_rows,
        metadata={"notes": "Compare Moirai and TimesFM zero-shot forecasts against ARIMA."},
    )
    findings = {f.finding_id: f for f in TS_HARNESS.compute_real_data_findings(profile, sample_rows=fm_rows)}
    fm2 = findings.get("ts_finding_fm_pretraining_overlap")
    assert fm2 is not None
    assert set(fm2.metric_value["matched_model_tokens"]) >= {"moirai", "timesfm"}
    assert fm2.metric_value["metadata_keys"] == ["notes"]

    # (c) silent without FM context - neither an empty metadata dict nor a classical
    # model name in `forecast_model` may fire the caveat.
    for meta in ({}, {"forecast_model": "lightgbm"}, {"forecast_model": "ets"}):
        profile = profile_tabular_data("fm_forecast_panel", fm_rows, metadata=meta)
        findings = {f.finding_id: f for f in TS_HARNESS.compute_real_data_findings(profile, sample_rows=fm_rows)}
        assert "ts_finding_fm_pretraining_overlap" not in findings, meta

    # (d) doc-level caveat lives in the uncertainty gate (TS_GATE_07) library text.
    gate_lib = {g.gate_id: g for g in payload.quality_gates}
    lib_remediation = gate_lib["TS_GATE_07_PROBABILISTIC_EVALUATION"].remediation
    assert "Foundation-model caveat" in lib_remediation
    assert "6% of 401" in lib_remediation
    assert "2608.02985" in lib_remediation


def test_round7_mint_wording_is_benchmark_not_assume() -> None:
    """P3 (L10 F23): wherever MinT is recommended we must say benchmark OLS/WLS/MinT
    against bottom-up (FPP3: MinT best in one example, OLS best in another)."""
    # Runtime coherence-failure branch.
    payload = _orchestrate(_ds_by_name("m5_aggregate_level_coherence")).primary_harness
    coh_gate = _gate_map(payload)["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"]
    assert coh_gate.passed is False
    assert "benchmarking OLS/WLS/MinT" in coh_gate.details
    assert "do not assume MinT wins" in coh_gate.details
    assert "MinT" in coh_gate.details  # MinT stays named

    # Gate library remediation.
    gate_lib = {g.gate_id: g for g in payload.quality_gates}
    g08 = gate_lib["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"].remediation
    assert "benchmarking OLS/WLS/MinT" in g08
    assert "do not assume MinT wins" in g08
    assert "split by time, not by series alone" in g08

    # Demand-sub-domain hierarchical angle + wide-grid finding + bottom-level gate branch.
    demand_payload = _orchestrate(_ds_by_name("m5_walmart_demand")).primary_harness
    ts07 = next(
        a for a in demand_payload.analysis_angles
        if a.angle_id == "TS_07_HIERARCHICAL_RECONCILIATION_AND_ELASTICITY"
    )
    assert "benchmark Minimum Trace (MinT), OLS, and WLS" in ts07.methodology
    assert "do not assume MinT wins" in ts07.methodology
    wide = _finding(demand_payload, "TS_FINDING_06_WIDE_DAY_GRID_AUDIT")
    assert "do not assume MinT wins" in wide.recommended_action
    g08_runtime = _gate_map(demand_payload)["TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"]
    assert g08_runtime.passed is True  # bottom_level_only mode
    assert "benchmarking OLS/WLS/MinT against bottom-up" in g08_runtime.details
    assert "do not assume MinT wins" in g08_runtime.details

    # Sub-domain description + workflow step 6 in the playbooks module.
    from services.timeseries_harness import playbooks as ts_playbooks

    description = ts_playbooks.SUB_DOMAINS["demand_and_hierarchical_forecasting"]["description"]
    assert "benchmarking OLS/WLS/MinT against bottom-up" in description
    workflow = ts_playbooks.SUB_DOMAINS["demand_and_hierarchical_forecasting"]["workflow"]
    assert any("benchmark OLS/WLS/MinT reconciliation against bottom-up" in step for step in workflow)


def test_round7_cross_series_split_note_when_panel_detected() -> None:
    """L04 F12: multi-series panels with shared dates get the temporal-overlap leakage
    note (arXiv 2510.13654, split by time not by series alone); univariate/non-overlapping
    panels do not."""
    # Shared-date panel: wikipedia (2 series x 6 shared dates).
    wiki_gate = _gate_map(_orchestrate(_ds_by_name("wikipedia_web_traffic")).primary_harness)[
        "TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"
    ]
    assert wiki_gate.passed is True
    assert "arXiv 2510.13654" in wiki_gate.details
    assert "split by time, not by series alone" in wiki_gate.details

    # Wide M5 day grid: every entity row shares the day columns -> note applies.
    wide_gate = _gate_map(_orchestrate(_ds_by_name("m5_walmart_demand")).primary_harness)[
        "TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"
    ]
    assert "split by time, not by series alone" in wide_gate.details

    # Univariate panel (no entity column) and non-overlapping device windows: no note.
    for name in ("bitcoin_daily_prices", "iot_machine_telemetry"):
        gate = _gate_map(_orchestrate(_ds_by_name(name)).primary_harness)[
            "TS_GATE_08_HIERARCHICAL_COHERENCE_AND_CROSS_SERIES_LEAKAGE"
        ]
        assert "arXiv 2510.13654" not in gate.details, name

    # The CV-plan finding carries the note on panel fixtures (m4: 3 series share
    # quarter labels; gefcom: 2 zones share hours).
    m4_cv = _finding(
        _orchestrate(_ds_by_name("m4_competition_quarterly")).primary_harness,
        "TS_FINDING_07_CV_PLAN",
    )
    assert m4_cv is not None
    assert "split by time, not by series alone" in m4_cv.recommended_action
    gefcom_cv = _finding(
        _orchestrate(_ds_by_name("gefcom2014_load_forecast")).primary_harness,
        "TS_FINDING_07_CV_PLAN",
    )
    assert "split by time, not by series alone" in gefcom_cv.recommended_action


# ---------------------------------------------------------------------------
# Wave 0 (TS batch): fold-std decision metric, DLinear baseline row (forecast
# module lives in tests/test_wave0_ts_upgrades.py), LLM burden-of-proof gate 09,
# K&H refined intermittency alongside SBC, and the objective-metric check.
# ---------------------------------------------------------------------------

_WAVE0_PANEL_ROWS: list[dict[str, Any]] = [
    {"series_id": "W0_A", "timestamp": f"2026-01-{d:02d}", "demand_qty": v}
    for d, v in zip(range(1, 11), [0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 5.0, 0.0, 0.0, 5.0])
]


def test_wave0_cv_plan_finding_carries_fold_std_mandate() -> None:
    """Item 1b: the CV-plan finding gains the M5 winner's fold-std selection rule."""
    payload = _orchestrate(_ds_by_name("gefcom2014_load_forecast")).primary_harness
    cv_plan = _finding(payload, "TS_FINDING_07_CV_PLAN")
    assert cv_plan is not None
    assert "fold_std_selection_rule" in cv_plan.metric_value
    assert "std" in cv_plan.metric_value["fold_std_selection_rule"]
    for token in ("mean(cvs, public score)", "std(cvs, public score)", "focusing", "std"):
        assert token in cv_plan.recommended_action, token
    assert "the more features, the bigger std of my cvs" in cv_plan.recommended_action


def test_wave0_high_spread_chosen_model_gets_stability_warning() -> None:
    """Item 1c: declared cv_fold_scores with a high-spread chosen model ->
    ts_finding_cv_fold_stability (selection-stability framing, <5 folds, warn-not-block)."""
    payload = _orchestrate(
        {
            "name": "wave0_cv_panel",
            "rows": _WAVE0_PANEL_ROWS,
            "metadata": {
                "forecast_horizon": 4,
                "cv_fold_scores": {
                    "lgbm_tweedie": [0.91, 0.92, 0.90, 1.51],
                    "ets": [1.02, 1.03, 1.01, 1.02],
                },
                "selected_model": "lgbm_tweedie",
            },
        }
    ).primary_harness
    stability = _finding(payload, "ts_finding_cv_fold_stability")
    assert stability is not None
    assert stability.severity == "warning"
    assert stability.metric_value["model"] == "lgbm_tweedie"
    assert stability.metric_value["fold_count"] == 4
    assert stability.metric_value["fold_relative_std"] > 0.10  # 1 bad fold of 4 -> ~0.245
    assert stability.metric_value["threshold"] == 0.10
    # <5 folds: framed as selection stability, warn-not-block.
    assert "selection stability" in stability.metric_value["framing"]
    assert "fewer than 5" in stability.metric_value["framing"]
    assert "never blocks" in stability.recommended_action
    # Declared scores are self-reported metadata — the finding text must say so.
    assert "declared fold scores" in stability.interpretation.lower()
    assert "mean(cvs, public score)" in stability.recommended_action

    # A low-spread chosen model emits no stability finding.
    stable_payload = _orchestrate(
        {
            "name": "wave0_cv_panel",
            "rows": _WAVE0_PANEL_ROWS,
            "metadata": {
                "forecast_horizon": 4,
                "cv_fold_scores": {"lgbm_tweedie": [0.91, 0.92, 0.90, 0.91], "ets": [1.02, 1.03, 1.01, 1.02]},
                "selected_model": "lgbm_tweedie",
            },
        }
    ).primary_harness
    assert _finding(stable_payload, "ts_finding_cv_fold_stability") is None


def test_wave0_chosen_model_not_cv_argmin_gets_drift_warning() -> None:
    """Item 1c: chosen model != declared-CV argmin -> ts_finding_cv_submission_drift
    naming the better-CV model."""
    payload = _orchestrate(
        {
            "name": "wave0_cv_panel",
            "rows": _WAVE0_PANEL_ROWS,
            "metadata": {
                "forecast_horizon": 4,
                "cv_fold_scores": {
                    "deep_ar": [1.40, 1.38, 1.42, 1.39],  # mean 1.3975 - chosen
                    "seasonal_naive": [1.01, 1.02, 1.01, 1.02],  # mean 1.015 - argmin
                },
                "selected_model": "deep_ar",
            },
        }
    ).primary_harness
    drift = _finding(payload, "ts_finding_cv_submission_drift")
    assert drift is not None
    assert drift.severity == "warning"
    assert drift.metric_value["chosen_model"] == "deep_ar"
    assert drift.metric_value["best_cv_model"] == "seasonal_naive"
    assert "seasonal_naive" in drift.interpretation  # the better-CV model is named
    assert "seasonal_naive" in drift.recommended_action
    assert "declared fold scores" in drift.interpretation.lower()

    # Negative control: the chosen model IS the argmin -> no drift finding.
    ok_payload = _orchestrate(
        {
            "name": "wave0_cv_panel",
            "rows": _WAVE0_PANEL_ROWS,
            "metadata": {
                "forecast_horizon": 4,
                "cv_fold_scores": {"naive2": [0.80, 0.81, 0.80, 0.81], "ets": [1.02, 1.03, 1.01, 1.02]},
                "selected_model": "naive2",
            },
        }
    ).primary_harness
    assert _finding(ok_payload, "ts_finding_cv_submission_drift") is None
    # Malformed payloads (chosen model without scores / non-dict) stay silent.
    for meta in (
        {"cv_fold_scores": {"a": [1.0, 2.0]}, "selected_model": "missing_model"},
        {"cv_fold_scores": "not-a-dict", "selected_model": "a"},
        {"selected_model": "a"},
    ):
        silent = _orchestrate(
            {"name": "wave0_cv_panel", "rows": _WAVE0_PANEL_ROWS, "metadata": meta}
        ).primary_harness
        assert _finding(silent, "ts_finding_cv_fold_stability") is None, meta
        assert _finding(silent, "ts_finding_cv_submission_drift") is None, meta


def test_wave0_llm_forecaster_burden_of_proof_gate() -> None:
    """Item 3: FM tokens without declared baseline-skill evidence -> TS_GATE_09 fails
    citing Tan et al. (NeurIPS 2024); with baseline_skill -> passes; classical exempt."""
    # (a) chronos declared, no evidence -> gate FAILS.
    payload = _orchestrate(
        {
            "name": "wave0_fm_panel",
            "rows": _WAVE0_PANEL_ROWS,
            "metadata": {"forecast_model": "chronos"},
        }
    ).primary_harness
    gates = _gate_map(payload)
    burden = gates["TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF"]
    assert burden.passed is False
    assert burden.severity == "warning"
    for token in ("26 of 26", "12,000x", "1,400x", "baseline_skill", "never bans the model family"):
        assert token in burden.details, token
    # The pretraining-overlap warning finding (a different concern) still fires.
    overlap = _finding(payload, "ts_finding_fm_pretraining_overlap")
    assert overlap is not None
    assert "2510.13654" in overlap.interpretation

    # (b) same payload + declared baseline_skill evidence -> gate PASSES.
    payload_ok = _orchestrate(
        {
            "name": "wave0_fm_panel",
            "rows": _WAVE0_PANEL_ROWS,
            "metadata": {"forecast_model": "chronos", "baseline_skill": {"mase_vs_seasonal_naive": 0.9}},
        }
    ).primary_harness
    burden_ok = _gate_map(payload_ok)["TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF"]
    assert burden_ok.passed is True
    assert "mase_vs_seasonal_naive=0.9" in burden_ok.details
    assert "burden of proof is met" in burden_ok.details

    # (c) classical forecasters never match the token set -> pass branch.
    for model in ("lightgbm", "ets", "arima"):
        classical = _gate_map(
            _orchestrate(
                {"name": "wave0_fm_panel", "rows": _WAVE0_PANEL_ROWS, "metadata": {"forecast_model": model}}
            ).primary_harness
        )["TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF"]
        assert classical.passed is True, model
        assert "classical forecasters" in classical.details.lower()

    # (d) the matcher's key-type guards: non-string metadata values and unrelated
    # tokens (e.g. 'gpg' near the 'gpt' token) must not false-positive the gate.
    guarded = _gate_map(
        _orchestrate(
            {
                "name": "wave0_fm_panel",
                "rows": _WAVE0_PANEL_ROWS,
                "metadata": {"encryption": "gpg", "nested": {"model": "chronos"}, "count": 7},
            }
        ).primary_harness
    )["TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF"]
    assert guarded.passed is True  # dict value skipped; 'gpg' is not 'gpt'

    # (e) library gate ships the typed remediation for downstream consumers.
    gate_lib = {g.gate_id: g for g in payload.quality_gates}
    lib = gate_lib["TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF"]
    assert "26 of 26" in lib.remediation
    assert "12,000x" in lib.remediation
    assert "baseline_skill" in lib.remediation


def test_wave0_kh_refined_intermittency_reported_alongside_sbc() -> None:
    """Item 4a: K&H's diagonal rule (SBA whenever CV^2 > 2 - (3/2)*ADI, ADI limit
    4/3) is reported as a SECOND label; the SBC quadrant is never reclassified.

    The genuine SBC/K&H disagreement band is 1.32 <= ADI < 4/3 with
    CV^2 <= 2 - (3/2)*ADI: 61 weekly obs, 46 near-constant non-zero demands
    (ADI=1.3261, CV^2=0.0001) land exactly there.
    """
    start = datetime(2026, 1, 5)
    band_values: list[float] = []
    zero_at = iter([3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59])
    next_zero = next(zero_at, None)
    size_idx = 0
    for i in range(61):
        if i == next_zero:
            band_values.append(0.0)
            next_zero = next(zero_at, None)
        else:
            band_values.append([1.0, 1.02][size_idx % 2])
            size_idx += 1
    band_rows = [
        {"series_id": "W0_BAND", "timestamp": (start + timedelta(weeks=i)).isoformat(), "demand_qty": v}
        for i, v in enumerate(band_values)
    ]
    payload = _orchestrate({"name": "wave0_sb_band", "rows": band_rows, "metadata": {}}).primary_harness
    sb = _finding(payload, "TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY")
    assert sb is not None
    mv = sb.metric_value
    assert mv["regime"] == "Intermittent"  # SBC primary label unchanged
    assert mv["adi"] == pytest.approx(1.3261, abs=1e-4)
    assert mv["cv2"] == pytest.approx(0.0001, abs=1e-4)
    assert mv["kh_sba_recommended"] is False
    assert mv["labels_disagree"] is True
    assert mv["kh_adi_limit"] == pytest.approx(4.0 / 3.0, abs=1e-4)
    assert "Kostencko & Hyndman (2006)" in sb.recommended_action
    assert "SBA is not required" in sb.recommended_action
    assert "stays primary" in sb.recommended_action  # never silently reclassified
    assert "both labels are reported" in sb.interpretation


def test_wave0_kh_rule_at_adi_136_cv2_030_reports_both_labels() -> None:
    """Item 4a acceptance point (ADI=1.36, CV^2=0.30): both labels are reported.

    Honest note: the spec's acceptance expected "K&H: SBA not required" here, but
    the primary source's rule (Kostencko & Hyndman 2006: "use SBA whenever
    v > 2 - (3/2)p") puts (ADI=1.36, CV^2=0.30) ABOVE the diagonal
    (0.30 > 2 - 1.5*1.36 = -0.04), i.e. inside the SBA region — and ADI=1.36 is
    beyond the 4/3 limit (4/3 = 1.3333), where K&H prefer SBA unconditionally.
    The harness therefore reports "SBA is recommended" at this point; the true
    "SBA not required" disagreement band (1.32 <= ADI < 4/3, tiny CV^2) is covered
    by the previous test.
    """
    start = datetime(2026, 1, 5)
    noise = _deterministic_noise(50, 7)
    mean_e = sum(noise) / len(noise)
    std_e = (sum((x - mean_e) ** 2 for x in noise) / len(noise)) ** 0.5
    sizes = [4.0 + 2.19089 * (e - mean_e) / std_e for e in noise]  # mean 4, CV^2 ~ 0.30
    zero_positions = {i for i in range(68) if i % 4 == 2} | {67}  # 18 zeros -> 50 non-zero
    values: list[float] = []
    size_idx = 0
    for i in range(68):
        if i in zero_positions:
            values.append(0.0)
        else:
            values.append(round(sizes[size_idx], 6))
            size_idx += 1
    rows = [
        {"series_id": "W0_P136", "timestamp": (start + timedelta(weeks=i)).isoformat(), "demand_qty": v}
        for i, v in enumerate(values)
    ]
    payload = _orchestrate({"name": "wave0_sb_136", "rows": rows, "metadata": {}}).primary_harness
    sb = _finding(payload, "TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY")
    assert sb is not None
    assert sb.metric_value["adi"] == pytest.approx(1.36, abs=1e-4)
    assert sb.metric_value["cv2"] == pytest.approx(0.30, abs=1e-3)
    assert sb.metric_value["regime"] == "Intermittent"  # SBC label
    assert sb.metric_value["kh_sba_recommended"] is True  # 0.30 > 2 - 1.5*1.36 = -0.04
    assert "SBA is recommended" in sb.recommended_action
    assert "SBA is" in sb.recommended_action  # the K&H second label is always present


def test_wave0_kh_labels_do_not_flip_existing_fixture() -> None:
    """Item 4a regression: SPARE_VALVE_77 (ADI=4.0, CV^2=0.375) stays Intermittent;
    the K&H verdict is additive metadata, not a reclassification."""
    payload = _orchestrate(_ds_by_name("intermittent_spare_parts_demand")).primary_harness
    sb = _finding(payload, "TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY")
    assert sb is not None
    assert sb.metric_value["regime"] == "Intermittent"
    assert sb.metric_value["adi"] == pytest.approx(4.0)
    assert sb.metric_value["zero_ratio"] == pytest.approx(0.75)
    assert sb.metric_value["kh_sba_recommended"] is True  # 0.375 > 2 - 1.5*4 = -4
    assert "croston" in sb.recommended_action.lower()
    # Clean smooth panel stays Smooth with SBA not required (ADI=1.0 < 4/3).
    wiki = _orchestrate(_ds_by_name("wikipedia_web_traffic")).primary_harness
    wiki_sb = _finding(wiki, "TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY")
    assert wiki_sb.metric_value["regime"] == "Smooth"
    assert wiki_sb.metric_value["kh_sba_recommended"] is False


def test_wave0_objective_metric_misalignment_warning() -> None:
    """Item 5: MSE-trained + pinball-evaluated -> Gneiting (2011) misalignment warning;
    Tweedie-trained + RMSSE-evaluated stays silent (standard M5-winner practice)."""
    # (a) objective=mse + metric=pinball -> warning.
    payload = _orchestrate(
        {
            "name": "wave0_obj_panel",
            "rows": _WAVE0_PANEL_ROWS,
            "metadata": {"forecast_horizon": 4, "objective": "mse", "metric": "pinball"},
        }
    ).primary_harness
    mis = _finding(payload, "ts_finding_objective_metric_misalignment")
    assert mis is not None
    assert mis.severity == "warning"
    assert mis.metric_value["declared_objective"] == "mse"
    assert mis.metric_value["declared_metric"] == "pinball"
    assert mis.metric_value["compatible"] is False
    assert (
        "loss-metric misalignment: quantile evaluation requires a quantile-consistent "
        "training objective" in mis.recommended_action
    )
    assert "Gneiting (2011" in mis.interpretation
    # Gate 07 is untouched by the training-side check (quantile columns absent here).
    assert _gate_map(payload)["TS_GATE_07_PROBABILISTIC_EVALUATION"].passed is True

    # (b) objective=tweedie + metric=rmsse -> silent (M5-winner practice, never flagged).
    for objective, metric in (
        ("tweedie", "rmsse"),
        ("tweedie", "wspl"),
        ("tweedie", "mase"),
        ("pinball", "wis"),
        ("quantile", "pinball"),
        ("mse", "rmse"),
        ("lightgbm_tweedie", "rmsse"),
    ):
        silent = _orchestrate(
            {
                "name": "wave0_obj_panel",
                "rows": _WAVE0_PANEL_ROWS,
                "metadata": {"forecast_horizon": 4, "objective": objective, "metric": metric},
            }
        ).primary_harness
        assert _finding(silent, "ts_finding_objective_metric_misalignment") is None, (objective, metric)

    # (c) missing declarations stay silent.
    for meta in ({"objective": "mse"}, {"metric": "pinball"}, {}):
        silent = _orchestrate(
            {"name": "wave0_obj_panel", "rows": _WAVE0_PANEL_ROWS, "metadata": meta}
        ).primary_harness
        assert _finding(silent, "ts_finding_objective_metric_misalignment") is None, meta
