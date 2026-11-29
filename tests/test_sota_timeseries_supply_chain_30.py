"""SOTA 30-Dataset Benchmark Suite for Time-Series (15 datasets) & Supply Chain (15 datasets)."""

from __future__ import annotations

from typing import Any

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)
from services.supply_chain_harness.harness import SupplyChainHarness
from services.timeseries_harness.harness import TimeSeriesHarness

TIMESERIES_SOTA_DATASETS: list[dict[str, Any]] = [
    {
        "dataset_name": "ts_01_m5_walmart_demand_forecasting",
        "name": "ts_01_m5_walmart_demand_forecasting",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "demand_and_hierarchical_forecasting",
        "sub_domain": "demand_and_hierarchical_forecasting",
        "description": "M5 Walmart Hierarchical Demand Forecasting with SNAP & Sell Price",
        "rows": [
            {"item_id": "FOODS_3_090", "dept_id": "FOODS_3", "cat_id": "FOODS", "store_id": "CA_1", "timestamp": "2026-01-01", "wm_yr_wk": 11601, "sales": 14.0, "sell_price": 1.48, "snap_CA": 1},
            {"item_id": "FOODS_3_090", "dept_id": "FOODS_3", "cat_id": "FOODS", "store_id": "CA_1", "timestamp": "2026-01-02", "wm_yr_wk": 11601, "sales": 0.0, "sell_price": 1.48, "snap_CA": 0},
            {"item_id": "FOODS_3_090", "dept_id": "FOODS_3", "cat_id": "FOODS", "store_id": "CA_1", "timestamp": "2026-01-03", "wm_yr_wk": 11601, "sales": 28.0, "sell_price": 1.25, "snap_CA": 1},
            {"item_id": "FOODS_3_090", "dept_id": "FOODS_3", "cat_id": "FOODS", "store_id": "CA_1", "timestamp": "2026-01-04", "wm_yr_wk": 11601, "sales": 0.0, "sell_price": 1.48, "snap_CA": 0},
        ],
    },
    {
        "dataset_name": "ts_02_rossmann_store_sales",
        "name": "ts_02_rossmann_store_sales",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "demand_and_hierarchical_forecasting",
        "sub_domain": "demand_and_hierarchical_forecasting",
        "description": "Rossmann Store Sales with Open/Promo/Holiday and Closed-Store Masking",
        "rows": [
            {"Store": 1, "Date": "2026-01-01", "DayOfWeek": 4, "Sales": 0.0, "Customers": 0, "Open": 0, "Promo": 0, "StateHoliday": "a", "SchoolHoliday": 1},
            {"Store": 1, "Date": "2026-01-02", "DayOfWeek": 5, "Sales": 5820.0, "Customers": 610, "Open": 1, "Promo": 1, "StateHoliday": "0", "SchoolHoliday": 1},
            {"Store": 1, "Date": "2026-01-03", "DayOfWeek": 6, "Sales": 5410.0, "Customers": 575, "Open": 1, "Promo": 1, "StateHoliday": "0", "SchoolHoliday": 0},
            {"Store": 1, "Date": "2026-01-04", "DayOfWeek": 7, "Sales": 120.0, "Customers": 14, "Open": 0, "Promo": 0, "StateHoliday": "0", "SchoolHoliday": 0},
        ],
    },
    {
        "dataset_name": "ts_03_corporacion_favorita_grocery_forecasting",
        "name": "ts_03_corporacion_favorita_grocery_forecasting",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "demand_and_hierarchical_forecasting",
        "sub_domain": "demand_and_hierarchical_forecasting",
        "description": "Corporación Favorita Grocery Sales with Oil Price & Promotions",
        "rows": [
            {"date": "2026-02-01", "store_nbr": 44, "item_nbr": 105574, "unit_sales": 18.0, "onpromotion": 1, "dcoilwtico": 74.5, "is_holiday": 0},
            {"date": "2026-02-02", "store_nbr": 44, "item_nbr": 105574, "unit_sales": 12.0, "onpromotion": 0, "dcoilwtico": 75.1, "is_holiday": 0},
            {"date": "2026-02-03", "store_nbr": 44, "item_nbr": 105574, "unit_sales": 34.0, "onpromotion": 1, "dcoilwtico": 73.8, "is_holiday": 1},
            {"date": "2026-02-04", "store_nbr": 44, "item_nbr": 105574, "unit_sales": 15.0, "onpromotion": 0, "dcoilwtico": 74.0, "is_holiday": 0},
        ],
    },
    {
        "dataset_name": "ts_04_ashrae_building_energy_meter",
        "name": "ts_04_ashrae_building_energy_meter",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "telemetry_iot_and_anomaly_detection",
        "sub_domain": "telemetry_iot_and_anomaly_detection",
        "description": "ASHRAE Great Energy Predictor III Smart Building Meter Telemetry",
        "rows": [
            {"building_id": 104, "meter_id": 0, "timestamp": "2026-01-01 00:00:00", "meter_reading": 215.4, "air_temperature": 14.2, "dew_temperature": 8.1, "wind_speed": 3.6},
            {"building_id": 104, "meter_id": 0, "timestamp": "2026-01-01 01:00:00", "meter_reading": 210.8, "air_temperature": 13.8, "dew_temperature": 7.9, "wind_speed": 3.2},
            {"building_id": 104, "meter_id": 0, "timestamp": "2026-01-01 02:00:00", "meter_reading": 208.1, "air_temperature": 13.5, "dew_temperature": 7.8, "wind_speed": 2.9},
            {"building_id": 104, "meter_id": 0, "timestamp": "2026-01-01 03:00:00", "meter_reading": 395.0, "air_temperature": 18.9, "dew_temperature": 9.4, "wind_speed": 5.1},
        ],
    },
    {
        "dataset_name": "ts_05_gresearch_crypto_high_frequency_ohlcv",
        "name": "ts_05_gresearch_crypto_high_frequency_ohlcv",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "macro_and_financial_timeseries",
        "sub_domain": "macro_and_financial_timeseries",
        "description": "G-Research Crypto High-Frequency Minute Bars & 15-Min Target Return",
        "rows": [
            {"timestamp": "2026-03-01 09:00:00", "Asset_ID": 1, "open": 62100.0, "high": 62250.0, "low": 62050.0, "close": 62210.0, "volume": 142.5, "vwap": 62180.0, "target_return": 0.0018},
            {"timestamp": "2026-03-01 09:01:00", "Asset_ID": 1, "open": 62210.0, "high": 62340.0, "low": 62190.0, "close": 62300.0, "volume": 168.2, "vwap": 62275.0, "target_return": -0.0012},
            {"timestamp": "2026-03-01 09:02:00", "Asset_ID": 1, "open": 62300.0, "high": 62310.0, "low": 61980.0, "close": 62020.0, "volume": 295.0, "vwap": 62110.0, "target_return": 0.0031},
            {"timestamp": "2026-03-01 09:03:00", "Asset_ID": 1, "open": 62020.0, "high": 62490.0, "low": 62010.0, "close": 62450.0, "volume": 310.4, "vwap": 62320.0, "target_return": 0.0009},
        ],
    },
    {
        "dataset_name": "ts_06_ercot_electricity_load_and_lmp",
        "name": "ts_06_ercot_electricity_load_and_lmp",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "telemetry_iot_and_anomaly_detection",
        "sub_domain": "telemetry_iot_and_anomaly_detection",
        "description": "ERCOT Grid Load MW & Day-Ahead / Real-Time Locational Marginal Price",
        "rows": [
            {"timestamp": "2026-07-15 14:00:00", "zone_id": "ERCOT_NORTH", "load_mw": 68400.0, "day_ahead_lmp": 45.2, "real_time_lmp": 48.9, "wind_gen_mw": 14200.0, "temp_f": 98.4, "lag_24h_load": 66100.0},
            {"timestamp": "2026-07-15 15:00:00", "zone_id": "ERCOT_NORTH", "load_mw": 71900.0, "day_ahead_lmp": 58.0, "real_time_lmp": 72.5, "wind_gen_mw": 12800.0, "temp_f": 101.2, "lag_24h_load": 69200.0},
            {"timestamp": "2026-07-15 16:00:00", "zone_id": "ERCOT_NORTH", "load_mw": 74850.0, "day_ahead_lmp": 85.0, "real_time_lmp": 142.0, "wind_gen_mw": 11100.0, "temp_f": 103.5, "lag_24h_load": 71500.0},
            {"timestamp": "2026-07-15 17:00:00", "zone_id": "ERCOT_NORTH", "load_mw": 75600.0, "day_ahead_lmp": 92.0, "real_time_lmp": 168.4, "wind_gen_mw": 10500.0, "temp_f": 102.9, "lag_24h_load": 72100.0},
        ],
    },
    {
        "dataset_name": "ts_07_wikipedia_web_traffic_page_views",
        "name": "ts_07_wikipedia_web_traffic_page_views",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "demand_and_hierarchical_forecasting",
        "sub_domain": "demand_and_hierarchical_forecasting",
        "description": "Wikipedia Web Traffic Daily Page Views with Rolling Momentum Features",
        "rows": [
            {"series_id": "en.wikipedia.org_AI_desktop", "date": "2026-01-01", "views": 1240.0, "rolling_mean_7": 1180.0, "rolling_mean_28": 1105.0, "lag_1": 1210.0, "lag_7": 1150.0},
            {"series_id": "en.wikipedia.org_AI_desktop", "date": "2026-01-02", "views": 1390.0, "rolling_mean_7": 1220.0, "rolling_mean_28": 1120.0, "lag_1": 1240.0, "lag_7": 1190.0},
            {"series_id": "en.wikipedia.org_AI_desktop", "date": "2026-01-03", "views": 2150.0, "rolling_mean_7": 1350.0, "rolling_mean_28": 1160.0, "lag_1": 1390.0, "lag_7": 1230.0},
            {"series_id": "en.wikipedia.org_AI_desktop", "date": "2026-01-04", "views": 1840.0, "rolling_mean_7": 1430.0, "rolling_mean_28": 1185.0, "lag_1": 2150.0, "lag_7": 1280.0},
        ],
    },
    {
        "dataset_name": "ts_08_industrial_iot_bearing_vibration_telemetry",
        "name": "ts_08_industrial_iot_bearing_vibration_telemetry",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "telemetry_iot_and_anomaly_detection",
        "sub_domain": "telemetry_iot_and_anomaly_detection",
        "description": "High-Frequency Bearing Vibration RMS & Rolling Z-Score Telemetry",
        "rows": [
            {"sensor_id": "VIB_BRG_01", "timestamp": "2026-04-10 08:00:00", "vibration_rms": 1.12, "kurtosis_val": 3.05, "spindle_rpm": 1795.0, "temp_c": 42.1, "rolling_zscore": 0.35},
            {"sensor_id": "VIB_BRG_01", "timestamp": "2026-04-10 08:01:00", "vibration_rms": 1.18, "kurtosis_val": 3.12, "spindle_rpm": 1796.0, "temp_c": 42.4, "rolling_zscore": 0.52},
            {"sensor_id": "VIB_BRG_01", "timestamp": "2026-04-10 08:02:00", "vibration_rms": 2.95, "kurtosis_val": 6.80, "spindle_rpm": 1782.0, "temp_c": 49.8, "rolling_zscore": 3.85},
            {"sensor_id": "VIB_BRG_01", "timestamp": "2026-04-10 08:03:00", "vibration_rms": 3.40, "kurtosis_val": 7.45, "spindle_rpm": 1775.0, "temp_c": 52.3, "rolling_zscore": 4.42},
        ],
    },
    {
        "dataset_name": "ts_09_intermittent_spare_parts_demand",
        "name": "ts_09_intermittent_spare_parts_demand",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "demand_and_hierarchical_forecasting",
        "sub_domain": "demand_and_hierarchical_forecasting",
        "description": "Zero-Inflated Lumpy/Intermittent Spare Parts Weekly Time-Series",
        "rows": [
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-01-04", "demand_qty": 0.0, "lag_1_demand": 0.0, "rolling_4w_mean": 0.5, "is_holiday": 0},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-01-11", "demand_qty": 6.0, "lag_1_demand": 0.0, "rolling_4w_mean": 1.5, "is_holiday": 0},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-01-18", "demand_qty": 0.0, "lag_1_demand": 6.0, "rolling_4w_mean": 1.5, "is_holiday": 1},
            {"series_id": "SPARE_VALVE_77", "timestamp": "2026-01-25", "demand_qty": 0.0, "lag_1_demand": 0.0, "rolling_4w_mean": 1.5, "is_holiday": 0},
        ],
    },
    {
        "dataset_name": "ts_10_fred_macroeconomic_yield_curve_and_cpi",
        "name": "ts_10_fred_macroeconomic_yield_curve_and_cpi",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "macro_and_financial_timeseries",
        "sub_domain": "macro_and_financial_timeseries",
        "description": "FRED Macroeconomic Treasury Yield Curve Term Spread & CPI Inflation",
        "rows": [
            {"date": "2026-01-01", "series_id": "US_MACRO", "ust_10y_yield": 4.15, "ust_2y_yield": 4.35, "term_spread": -0.20, "cpi_yoy": 3.1, "fed_funds_rate": 5.25, "lag_1m_cpi": 3.2},
            {"date": "2026-02-01", "series_id": "US_MACRO", "ust_10y_yield": 4.28, "ust_2y_yield": 4.40, "term_spread": -0.12, "cpi_yoy": 3.0, "fed_funds_rate": 5.25, "lag_1m_cpi": 3.1},
            {"date": "2026-03-01", "series_id": "US_MACRO", "ust_10y_yield": 4.32, "ust_2y_yield": 4.22, "term_spread": 0.10, "cpi_yoy": 2.8, "fed_funds_rate": 5.00, "lag_1m_cpi": 3.0},
            {"date": "2026-04-01", "series_id": "US_MACRO", "ust_10y_yield": 4.45, "ust_2y_yield": 4.15, "term_spread": 0.30, "cpi_yoy": 2.7, "fed_funds_rate": 5.00, "lag_1m_cpi": 2.8},
        ],
    },
    {
        "dataset_name": "ts_11_airline_monthly_passenger_traffic",
        "name": "ts_11_airline_monthly_passenger_traffic",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "demand_and_hierarchical_forecasting",
        "sub_domain": "demand_and_hierarchical_forecasting",
        "description": "Airline Route Monthly Passenger Volume with Multiplicative Seasonality",
        "rows": [
            {"route_series_id": "JFK_LHR", "date": "2026-01-01", "pax_volume": 42100.0, "seasonal_index": 0.88, "lag_12m_pax": 40500.0, "rolling_3m_pax": 44200.0, "jet_fuel_price": 2.45},
            {"route_series_id": "JFK_LHR", "date": "2026-02-01", "pax_volume": 39800.0, "seasonal_index": 0.84, "lag_12m_pax": 38900.0, "rolling_3m_pax": 41900.0, "jet_fuel_price": 2.52},
            {"route_series_id": "JFK_LHR", "date": "2026-03-01", "pax_volume": 51400.0, "seasonal_index": 1.05, "lag_12m_pax": 49100.0, "rolling_3m_pax": 44433.0, "jet_fuel_price": 2.60},
            {"route_series_id": "JFK_LHR", "date": "2026-04-01", "pax_volume": 56900.0, "seasonal_index": 1.14, "lag_12m_pax": 53800.0, "rolling_3m_pax": 49366.0, "jet_fuel_price": 2.58},
        ],
    },
    {
        "dataset_name": "ts_12_call_center_intraday_15min_arrivals",
        "name": "ts_12_call_center_intraday_15min_arrivals",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "demand_and_hierarchical_forecasting",
        "sub_domain": "demand_and_hierarchical_forecasting",
        "description": "Contact Center Intraday 15-Minute Call Arrival Forecasting",
        "rows": [
            {"queue_series_id": "BILLING_EN", "timestamp": "2026-05-01 09:00:00", "calls_offered": 84.0, "lag_96_calls": 80.0, "rolling_4_calls": 72.5, "aht_sec": 310.0, "is_holiday": 0},
            {"queue_series_id": "BILLING_EN", "timestamp": "2026-05-01 09:15:00", "calls_offered": 112.0, "lag_96_calls": 105.0, "rolling_4_calls": 86.0, "aht_sec": 325.0, "is_holiday": 0},
            {"queue_series_id": "BILLING_EN", "timestamp": "2026-05-01 09:30:00", "calls_offered": 138.0, "lag_96_calls": 129.0, "rolling_4_calls": 104.0, "aht_sec": 340.0, "is_holiday": 0},
            {"queue_series_id": "BILLING_EN", "timestamp": "2026-05-01 09:45:00", "calls_offered": 125.0, "lag_96_calls": 120.0, "rolling_4_calls": 114.75, "aht_sec": 318.0, "is_holiday": 0},
        ],
    },
    {
        "dataset_name": "ts_13_cloud_server_cpu_memory_telemetry",
        "name": "ts_13_cloud_server_cpu_memory_telemetry",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "telemetry_iot_and_anomaly_detection",
        "sub_domain": "telemetry_iot_and_anomaly_detection",
        "description": "Cloud Kubernetes Node CPU, Memory & Disk IOPS Telemetry Stream",
        "rows": [
            {"host_sensor_id": "K8S_NODE_07", "timestamp": "2026-06-01 12:00:00", "cpu_usage_pct": 44.2, "mem_usage_pct": 68.5, "disk_iops": 1250.0, "rolling_std_cpu": 3.4, "lag_1_cpu": 42.8},
            {"host_sensor_id": "K8S_NODE_07", "timestamp": "2026-06-01 12:01:00", "cpu_usage_pct": 46.8, "mem_usage_pct": 69.0, "disk_iops": 1310.0, "rolling_std_cpu": 3.6, "lag_1_cpu": 44.2},
            {"host_sensor_id": "K8S_NODE_07", "timestamp": "2026-06-01 12:02:00", "cpu_usage_pct": 94.5, "mem_usage_pct": 88.2, "disk_iops": 4820.0, "rolling_std_cpu": 18.9, "lag_1_cpu": 46.8},
            {"host_sensor_id": "K8S_NODE_07", "timestamp": "2026-06-01 12:03:00", "cpu_usage_pct": 97.1, "mem_usage_pct": 91.4, "disk_iops": 5190.0, "rolling_std_cpu": 24.5, "lag_1_cpu": 94.5},
        ],
    },
    {
        "dataset_name": "ts_14_agricultural_commodity_futures_ohlcv",
        "name": "ts_14_agricultural_commodity_futures_ohlcv",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "macro_and_financial_timeseries",
        "sub_domain": "macro_and_financial_timeseries",
        "description": "CBOT Corn & Wheat Commodity Futures OHLCV with Rainfall Covariate",
        "rows": [
            {"contract_series_id": "ZC_DEC26", "date": "2026-05-01", "open_price": 452.0, "high_price": 458.5, "low_price": 449.0, "close_price": 456.25, "volume": 84200.0, "rainfall_mm": 12.4},
            {"contract_series_id": "ZC_DEC26", "date": "2026-05-02", "open_price": 456.25, "high_price": 464.0, "low_price": 455.0, "close_price": 462.50, "volume": 91500.0, "rainfall_mm": 2.1},
            {"contract_series_id": "ZC_DEC26", "date": "2026-05-03", "open_price": 462.50, "high_price": 471.0, "low_price": 461.0, "close_price": 469.75, "volume": 112400.0, "rainfall_mm": 0.0},
            {"contract_series_id": "ZC_DEC26", "date": "2026-05-04", "open_price": 469.75, "high_price": 470.5, "low_price": 459.0, "close_price": 461.00, "volume": 98300.0, "rainfall_mm": 28.5},
        ],
    },
    {
        "dataset_name": "ts_15_solar_pv_inverter_irradiance_forecast",
        "name": "ts_15_solar_pv_inverter_irradiance_forecast",
        "expected_industry": IndustryType.TIMESERIES,
        "industry": IndustryType.TIMESERIES,
        "expected_sub_domain": "telemetry_iot_and_anomaly_detection",
        "sub_domain": "telemetry_iot_and_anomaly_detection",
        "description": "Solar PV Inverter AC Power kW & GHI Irradiance Diurnal Time-Series",
        "rows": [
            {"inverter_sensor_id": "INV_WEST_03", "timestamp": "2026-06-21 06:00:00", "ac_power_kw": 12.5, "ghi_irradiance": 85.0, "module_temp_c": 21.4, "lag_1_power": 0.0, "rolling_6_power": 2.1},
            {"inverter_sensor_id": "INV_WEST_03", "timestamp": "2026-06-21 09:00:00", "ac_power_kw": 185.0, "ghi_irradiance": 640.0, "module_temp_c": 38.2, "lag_1_power": 110.0, "rolling_6_power": 92.4},
            {"inverter_sensor_id": "INV_WEST_03", "timestamp": "2026-06-21 12:00:00", "ac_power_kw": 298.4, "ghi_irradiance": 985.0, "module_temp_c": 51.0, "lag_1_power": 275.0, "rolling_6_power": 218.5},
            {"inverter_sensor_id": "INV_WEST_03", "timestamp": "2026-06-21 15:00:00", "ac_power_kw": 210.2, "ghi_irradiance": 710.0, "module_temp_c": 46.5, "lag_1_power": 255.0, "rolling_6_power": 245.0},
        ],
    },
]

for _ds in TIMESERIES_SOTA_DATASETS:
    _ds["sample_rows"] = _ds["rows"]


SUPPLY_CHAIN_SOTA_DATASETS: list[dict[str, Any]] = [
    {
        "dataset_name": "sc_01_bosch_production_line_station_path",
        "name": "sc_01_bosch_production_line_station_path",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "description": "Bosch Production Line Station-Path Telemetry & Quality Scrap/Response",
        "rows": [
            {"Id": 101, "L0_S0_F0": 0.03, "L0_S0_D1": 120.0, "L3_S38_F3952": -0.01, "L3_S38_D3953": 128.5, "good_qty": 99, "scrap_qty": 1, "Response": 0},
            {"Id": 102, "L0_S0_F0": -0.18, "L0_S0_D1": 121.2, "L3_S38_F3952": 0.24, "L3_S38_D3953": 135.0, "good_qty": 92, "scrap_qty": 8, "Response": 1},
            {"Id": 103, "L0_S0_F0": 0.01, "L0_S0_D1": 122.0, "L3_S38_F3952": 0.00, "L3_S38_D3953": 129.1, "good_qty": 100, "scrap_qty": 0, "Response": 0},
            {"Id": 104, "L0_S0_F0": 0.04, "L0_S0_D1": 123.5, "L3_S38_F3952": -0.02, "L3_S38_D3953": 130.0, "good_qty": 98, "scrap_qty": 2, "Response": 0},
        ],
    },
    {
        "dataset_name": "sc_02_nasa_cmapss_turbofan_rul",
        "name": "sc_02_nasa_cmapss_turbofan_rul",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "description": "NASA C-MAPSS Turbofan Multi-Regime Sensor Degradation & RUL",
        "rows": [
            {"unit_number": 1, "time_in_cycles": 1, "op_setting_1": -0.0007, "op_setting_2": -0.0004, "op_setting_3": 100.0, "s_2": 641.82, "s_3": 1589.70, "s_4": 1400.60, "s_11": 47.47, "rul": 191},
            {"unit_number": 1, "time_in_cycles": 50, "op_setting_1": 0.0012, "op_setting_2": 0.0001, "op_setting_3": 100.0, "s_2": 642.45, "s_3": 1592.10, "s_4": 1406.20, "s_11": 47.69, "rul": 142},
            {"unit_number": 1, "time_in_cycles": 120, "op_setting_1": -0.0003, "op_setting_2": 0.0002, "op_setting_3": 100.0, "s_2": 643.15, "s_3": 1598.40, "s_4": 1418.90, "s_11": 48.02, "rul": 72},
            {"unit_number": 1, "time_in_cycles": 170, "op_setting_1": 0.0008, "op_setting_2": -0.0002, "op_setting_3": 100.0, "s_2": 643.89, "s_3": 1605.80, "s_4": 1431.10, "s_11": 48.35, "rul": 22},
        ],
    },
    {
        "dataset_name": "sc_03_multi_echelon_warehouse_bullwhip",
        "name": "sc_03_multi_echelon_warehouse_bullwhip",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "inventory_optimization_and_replenishment",
        "sub_domain": "inventory_optimization_and_replenishment",
        "description": "Multi-Echelon DC Replenishment with Bullwhip & Stockout Censorship",
        "rows": [
            {"sku_id": "SKU_100", "warehouse_id": "DC_EAST", "demand_qty": 50.0, "order_qty": 20.0, "on_hand_inventory": 110.0, "safety_stock": 40.0, "rop": 85.0, "lead_time_days": 6.0},
            {"sku_id": "SKU_100", "warehouse_id": "DC_EAST", "demand_qty": 48.0, "order_qty": 240.0, "on_hand_inventory": 0.0, "safety_stock": 40.0, "rop": 85.0, "lead_time_days": 9.0},
            {"sku_id": "SKU_100", "warehouse_id": "DC_EAST", "demand_qty": 52.0, "order_qty": 0.0, "on_hand_inventory": 180.0, "safety_stock": 40.0, "rop": 85.0, "lead_time_days": 5.0},
            {"sku_id": "SKU_100", "warehouse_id": "DC_EAST", "demand_qty": 49.0, "order_qty": 15.0, "on_hand_inventory": 135.0, "safety_stock": 40.0, "rop": 85.0, "lead_time_days": 7.0},
        ],
    },
    {
        "dataset_name": "sc_04_supplier_purchase_order_otif",
        "name": "sc_04_supplier_purchase_order_otif",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "logistics_otif_and_supplier_lead_time",
        "sub_domain": "logistics_otif_and_supplier_lead_time",
        "description": "Supplier Purchase Order (PO) to Goods Receipt Note (GRN) OTIF Audit",
        "rows": [
            {"po_number": "PO_801", "vendor_id": "VEND_10", "sku_id": "SKU_20", "po_date": "2026-01-02", "promised_date": "2026-01-10", "grn_date": "2026-01-09", "order_qty": 200.0, "received_qty": 200.0, "lead_time_days": 7.0, "otif_flag": 1},
            {"po_number": "PO_802", "vendor_id": "VEND_10", "sku_id": "SKU_20", "po_date": "2026-01-12", "promised_date": "2026-01-20", "grn_date": "2026-01-25", "order_qty": 500.0, "received_qty": 420.0, "lead_time_days": 13.0, "otif_flag": 0},
            {"po_number": "PO_803", "vendor_id": "VEND_10", "sku_id": "SKU_20", "po_date": "2026-02-01", "promised_date": "2026-02-09", "grn_date": "2026-02-08", "order_qty": 180.0, "received_qty": 180.0, "lead_time_days": 7.0, "otif_flag": 1},
            {"po_number": "PO_804", "vendor_id": "VEND_10", "sku_id": "SKU_20", "po_date": "2026-02-15", "promised_date": "2026-02-23", "grn_date": "2026-02-28", "order_qty": 350.0, "received_qty": 310.0, "lead_time_days": 13.0, "otif_flag": 0},
        ],
    },
    {
        "dataset_name": "sc_05_semiconductor_wafer_fab_yield_scrap",
        "name": "sc_05_semiconductor_wafer_fab_yield_scrap",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "description": "Semiconductor Wafer Fab Lithography/Etch Yield, Scrap & OEE",
        "rows": [
            {"lot_id": "LOT_01", "wafer_id": "W_01", "machine_id": "EUV_LITH_02", "chamber_pressure": 14.2, "metrology_cd_nm": 3.02, "good_qty": 480, "scrap_qty": 12, "oee_pct": 0.89},
            {"lot_id": "LOT_01", "wafer_id": "W_02", "machine_id": "EUV_LITH_02", "chamber_pressure": 15.8, "metrology_cd_nm": 3.25, "good_qty": 430, "scrap_qty": 62, "oee_pct": 0.76},
            {"lot_id": "LOT_02", "wafer_id": "W_03", "machine_id": "EUV_LITH_02", "chamber_pressure": 14.1, "metrology_cd_nm": 3.00, "good_qty": 490, "scrap_qty": 5, "oee_pct": 0.91},
            {"lot_id": "LOT_02", "wafer_id": "W_04", "machine_id": "EUV_LITH_02", "chamber_pressure": 14.3, "metrology_cd_nm": 3.04, "good_qty": 485, "scrap_qty": 8, "oee_pct": 0.88},
        ],
    },
    {
        "dataset_name": "sc_06_cold_chain_logistics_reefer_container",
        "name": "sc_06_cold_chain_logistics_reefer_container",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "logistics_otif_and_supplier_lead_time",
        "sub_domain": "logistics_otif_and_supplier_lead_time",
        "description": "Cold-Chain Biopharma Reefer Container Lead-Time & Thermal Excursion",
        "rows": [
            {"shipment_id": "SHP_C01", "container_id": "REEF_11", "vendor_id": "V_BIO", "sku_id": "VAX_01", "po_date": "2026-01-01", "grn_date": "2026-01-05", "lead_time_days": 4.0, "excursion_temp_c": 4.2, "otif_flag": 1, "order_qty": 100.0, "demand_qty": 95.0},
            {"shipment_id": "SHP_C02", "container_id": "REEF_12", "vendor_id": "V_BIO", "sku_id": "VAX_01", "po_date": "2026-01-08", "grn_date": "2026-01-17", "lead_time_days": 9.0, "excursion_temp_c": 11.8, "otif_flag": 0, "order_qty": 260.0, "demand_qty": 100.0},
            {"shipment_id": "SHP_C03", "container_id": "REEF_11", "vendor_id": "V_BIO", "sku_id": "VAX_01", "po_date": "2026-01-19", "grn_date": "2026-01-23", "lead_time_days": 4.0, "excursion_temp_c": 3.9, "otif_flag": 1, "order_qty": 90.0, "demand_qty": 98.0},
            {"shipment_id": "SHP_C04", "container_id": "REEF_13", "vendor_id": "V_BIO", "sku_id": "VAX_01", "po_date": "2026-01-25", "grn_date": "2026-01-30", "lead_time_days": 5.0, "excursion_temp_c": 4.5, "otif_flag": 1, "order_qty": 110.0, "demand_qty": 96.0},
        ],
    },
    {
        "dataset_name": "sc_07_automotive_tier1_oee_machine_downtime",
        "name": "sc_07_automotive_tier1_oee_machine_downtime",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "description": "Automotive Stamping Press OEE, Unplanned Downtime & Buffer Inventory",
        "rows": [
            {"workcenter_machine_id": "PRESS_04", "sku_id": "DOOR_PNL_L", "planned_prod_min": 480.0, "downtime_min": 25.0, "good_qty": 910, "scrap_qty": 14, "oee_pct": 0.87, "on_hand_inventory": 320.0},
            {"workcenter_machine_id": "PRESS_04", "sku_id": "DOOR_PNL_L", "planned_prod_min": 480.0, "downtime_min": 115.0, "good_qty": 680, "scrap_qty": 48, "oee_pct": 0.68, "on_hand_inventory": 0.0},
            {"workcenter_machine_id": "PRESS_04", "sku_id": "DOOR_PNL_L", "planned_prod_min": 480.0, "downtime_min": 18.0, "good_qty": 935, "scrap_qty": 10, "oee_pct": 0.90, "on_hand_inventory": 210.0},
            {"workcenter_machine_id": "PRESS_04", "sku_id": "DOOR_PNL_L", "planned_prod_min": 480.0, "downtime_min": 30.0, "good_qty": 895, "scrap_qty": 15, "oee_pct": 0.86, "on_hand_inventory": 265.0},
        ],
    },
    {
        "dataset_name": "sc_08_freight_carrier_lane_lead_time_otif",
        "name": "sc_08_freight_carrier_lane_lead_time_otif",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "logistics_otif_and_supplier_lead_time",
        "sub_domain": "logistics_otif_and_supplier_lead_time",
        "description": "Over-the-Road Freight Carrier Lane Transit Variability & Freight Cost",
        "rows": [
            {"shipment_id": "FRT_101", "carrier_scac": "JBHT", "warehouse_id": "DC_DAL", "sku_id": "SKU_77", "po_date": "2026-02-01", "promised_date": "2026-02-05", "actual_delivery_date": "2026-02-04", "lead_time_days": 3.0, "freight_cost_usd": 1450.0, "otif_flag": 1},
            {"shipment_id": "FRT_102", "carrier_scac": "XPO", "warehouse_id": "DC_DAL", "sku_id": "SKU_77", "po_date": "2026-02-06", "promised_date": "2026-02-10", "actual_delivery_date": "2026-02-14", "lead_time_days": 8.0, "freight_cost_usd": 2380.0, "otif_flag": 0},
            {"shipment_id": "FRT_103", "carrier_scac": "JBHT", "warehouse_id": "DC_DAL", "sku_id": "SKU_77", "po_date": "2026-02-15", "promised_date": "2026-02-19", "actual_delivery_date": "2026-02-18", "lead_time_days": 3.0, "freight_cost_usd": 1490.0, "otif_flag": 1},
            {"shipment_id": "FRT_104", "carrier_scac": "KNIG", "warehouse_id": "DC_DAL", "sku_id": "SKU_77", "po_date": "2026-02-20", "promised_date": "2026-02-24", "actual_delivery_date": "2026-02-24", "lead_time_days": 4.0, "freight_cost_usd": 1610.0, "otif_flag": 1},
        ],
    },
    {
        "dataset_name": "sc_09_bom_mrp_component_shortage",
        "name": "sc_09_bom_mrp_component_shortage",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "inventory_optimization_and_replenishment",
        "sub_domain": "inventory_optimization_and_replenishment",
        "description": "Multi-Level Bill-of-Materials (BOM) MRP Explosion & UoM Replenishment",
        "rows": [
            {"parent_sku_id": "ASSY_900", "component_sku_id": "COMP_A1", "warehouse_id": "PLANT_01", "bom_qty_per": 4.0, "uom": "EA", "soh": 400.0, "moq": 500.0, "rop": 250.0, "lead_time_days": 10.0, "demand_qty": 120.0, "order_qty": 0.0},
            {"parent_sku_id": "ASSY_900", "component_sku_id": "COMP_A2", "warehouse_id": "PLANT_01", "bom_qty_per": 2.0, "uom": "KG", "soh": 0.0, "moq": 500.0, "rop": 200.0, "lead_time_days": 14.0, "demand_qty": 115.0, "order_qty": 600.0},
            {"parent_sku_id": "ASSY_900", "component_sku_id": "COMP_A1", "warehouse_id": "PLANT_01", "bom_qty_per": 4.0, "uom": "EA", "soh": 280.0, "moq": 500.0, "rop": 250.0, "lead_time_days": 11.0, "demand_qty": 125.0, "order_qty": 500.0},
            {"parent_sku_id": "ASSY_900", "component_sku_id": "COMP_A3", "warehouse_id": "PLANT_01", "bom_qty_per": 1.0, "uom": "EA", "soh": 190.0, "moq": 250.0, "rop": 150.0, "lead_time_days": 8.0, "demand_qty": 118.0, "order_qty": 0.0},
        ],
    },
    {
        "dataset_name": "sc_10_last_mile_distribution_hub_otif",
        "name": "sc_10_last_mile_distribution_hub_otif",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "logistics_otif_and_supplier_lead_time",
        "sub_domain": "logistics_otif_and_supplier_lead_time",
        "description": "Last-Mile Cross-Dock Distribution Hub Manifest OTIF & Route Lead-Time",
        "rows": [
            {"manifest_id": "MNF_01", "warehouse_id": "HUB_NYC", "sku_id": "SKU_F1", "promised_date": "2026-03-02", "actual_delivery_date": "2026-03-02", "lead_time_days": 1.0, "order_qty": 80.0, "demand_qty": 75.0, "otif_flag": 1},
            {"manifest_id": "MNF_02", "warehouse_id": "HUB_NYC", "sku_id": "SKU_F1", "promised_date": "2026-03-03", "actual_delivery_date": "2026-03-05", "lead_time_days": 3.0, "order_qty": 220.0, "demand_qty": 78.0, "otif_flag": 0},
            {"manifest_id": "MNF_03", "warehouse_id": "HUB_NYC", "sku_id": "SKU_F1", "promised_date": "2026-03-04", "actual_delivery_date": "2026-03-04", "lead_time_days": 1.0, "order_qty": 40.0, "demand_qty": 74.0, "otif_flag": 1},
            {"manifest_id": "MNF_04", "warehouse_id": "HUB_NYC", "sku_id": "SKU_F1", "promised_date": "2026-03-05", "actual_delivery_date": "2026-03-05", "lead_time_days": 1.2, "order_qty": 90.0, "demand_qty": 76.0, "otif_flag": 1},
        ],
    },
    {
        "dataset_name": "sc_11_chemical_batch_reactor_yield_scrap",
        "name": "sc_11_chemical_batch_reactor_yield_scrap",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "sub_domain": "manufacturing_quality_oee_and_predictive_maintenance",
        "description": "Continuous/Batch Chemical Reactor Process Telemetry, Yield & Off-Spec Scrap",
        "rows": [
            {"batch_id": "B_501", "reactor_machine_id": "RX_02", "sku_id": "POLY_G1", "catalyst_kg": 12.5, "reaction_temp_c": 185.0, "good_qty": 1950.0, "scrap_qty": 50.0, "on_hand_inventory": 4200.0},
            {"batch_id": "B_502", "reactor_machine_id": "RX_02", "sku_id": "POLY_G1", "catalyst_kg": 11.1, "reaction_temp_c": 198.4, "good_qty": 1620.0, "scrap_qty": 380.0, "on_hand_inventory": 0.0},
            {"batch_id": "B_503", "reactor_machine_id": "RX_02", "sku_id": "POLY_G1", "catalyst_kg": 12.6, "reaction_temp_c": 184.5, "good_qty": 1970.0, "scrap_qty": 30.0, "on_hand_inventory": 3100.0},
            {"batch_id": "B_504", "reactor_machine_id": "RX_02", "sku_id": "POLY_G1", "catalyst_kg": 12.4, "reaction_temp_c": 185.2, "good_qty": 1960.0, "scrap_qty": 40.0, "on_hand_inventory": 3800.0},
        ],
    },
    {
        "dataset_name": "sc_12_retail_dc_pick_pack_ship_replenishment",
        "name": "sc_12_retail_dc_pick_pack_ship_replenishment",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "inventory_optimization_and_replenishment",
        "sub_domain": "inventory_optimization_and_replenishment",
        "description": "Retail Distribution Center Wave Pick-Pack-Ship Short-Picks & Safety Stock",
        "rows": [
            {"wave_id": "WV_01", "warehouse_id": "DC_ATL", "sku_id": "SKU_55", "soh": 95.0, "rop": 60.0, "safety_stock": 25.0, "demand_qty": 35.0, "order_qty": 0.0, "lead_time_days": 4.0, "short_pick_qty": 0.0},
            {"wave_id": "WV_02", "warehouse_id": "DC_ATL", "sku_id": "SKU_55", "soh": 0.0, "rop": 60.0, "safety_stock": 25.0, "demand_qty": 22.0, "order_qty": 180.0, "lead_time_days": 7.0, "short_pick_qty": 18.0},
            {"wave_id": "WV_03", "warehouse_id": "DC_ATL", "sku_id": "SKU_55", "soh": 140.0, "rop": 60.0, "safety_stock": 25.0, "demand_qty": 38.0, "order_qty": 20.0, "lead_time_days": 4.0, "short_pick_qty": 0.0},
            {"wave_id": "WV_04", "warehouse_id": "DC_ATL", "sku_id": "SKU_55", "soh": 110.0, "rop": 60.0, "safety_stock": 25.0, "demand_qty": 36.0, "order_qty": 0.0, "lead_time_days": 5.0, "short_pick_qty": 0.0},
        ],
    },
    {
        "dataset_name": "sc_13_aviation_rotable_mro_spare_parts",
        "name": "sc_13_aviation_rotable_mro_spare_parts",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "inventory_optimization_and_replenishment",
        "sub_domain": "inventory_optimization_and_replenishment",
        "description": "Aviation MRO Rotable Component Pool Inventory, Turnaround Lead-Time & RUL",
        "rows": [
            {"part_sku_id": "APU_GEN_09", "depot_warehouse_id": "MRO_ORD", "unit_number": 11, "time_in_cycles": 40, "soh": 4.0, "rop": 2.0, "lead_time_days": 18.0, "demand_qty": 1.0, "order_qty": 0.0, "rul": 160},
            {"part_sku_id": "APU_GEN_09", "depot_warehouse_id": "MRO_ORD", "unit_number": 12, "time_in_cycles": 145, "soh": 0.0, "rop": 2.0, "lead_time_days": 28.0, "demand_qty": 1.0, "order_qty": 6.0, "rul": 35},
            {"part_sku_id": "APU_GEN_09", "depot_warehouse_id": "MRO_ORD", "unit_number": 13, "time_in_cycles": 85, "soh": 5.0, "rop": 2.0, "lead_time_days": 20.0, "demand_qty": 1.0, "order_qty": 0.0, "rul": 110},
            {"part_sku_id": "APU_GEN_09", "depot_warehouse_id": "MRO_ORD", "unit_number": 14, "time_in_cycles": 60, "soh": 3.0, "rop": 2.0, "lead_time_days": 21.0, "demand_qty": 2.0, "order_qty": 1.0, "rul": 138},
        ],
    },
    {
        "dataset_name": "sc_14_ocean_container_port_demurrage",
        "name": "sc_14_ocean_container_port_demurrage",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "logistics_otif_and_supplier_lead_time",
        "sub_domain": "logistics_otif_and_supplier_lead_time",
        "description": "Ocean Container Bill-of-Lading Port Dwell, Demurrage Days & OTIF",
        "rows": [
            {"bl_shipment_id": "BL_701", "vendor_id": "V_SHENZHEN", "warehouse_id": "DC_LAX", "sku_id": "ELEC_01", "po_date": "2026-01-01", "promised_date": "2026-01-25", "grn_date": "2026-01-24", "lead_time_days": 23.0, "demurrage_days": 0.0, "order_qty": 1000.0, "demand_qty": 950.0, "otif_flag": 1},
            {"bl_shipment_id": "BL_702", "vendor_id": "V_SHENZHEN", "warehouse_id": "DC_LAX", "sku_id": "ELEC_01", "po_date": "2026-01-10", "promised_date": "2026-02-05", "grn_date": "2026-02-14", "lead_time_days": 35.0, "demurrage_days": 6.0, "order_qty": 2500.0, "demand_qty": 980.0, "otif_flag": 0},
            {"bl_shipment_id": "BL_703", "vendor_id": "V_SHENZHEN", "warehouse_id": "DC_LAX", "sku_id": "ELEC_01", "po_date": "2026-01-20", "promised_date": "2026-02-15", "grn_date": "2026-02-14", "lead_time_days": 25.0, "demurrage_days": 0.0, "order_qty": 800.0, "demand_qty": 920.0, "otif_flag": 1},
            {"bl_shipment_id": "BL_704", "vendor_id": "V_SHENZHEN", "warehouse_id": "DC_LAX", "sku_id": "ELEC_01", "po_date": "2026-02-01", "promised_date": "2026-02-26", "grn_date": "2026-03-02", "lead_time_days": 29.0, "demurrage_days": 3.0, "order_qty": 1500.0, "demand_qty": 960.0, "otif_flag": 0},
        ],
    },
    {
        "dataset_name": "sc_15_sop_consensus_replenishment_inventory",
        "name": "sc_15_sop_consensus_replenishment_inventory",
        "expected_industry": IndustryType.SUPPLY_CHAIN,
        "industry": IndustryType.SUPPLY_CHAIN,
        "expected_sub_domain": "inventory_optimization_and_replenishment",
        "sub_domain": "inventory_optimization_and_replenishment",
        "description": "S&OP Consensus Replenishment Planning with Safety Stock, ROP & MOQ",
        "rows": [
            {"sku_id": "SKU_SOP_1", "warehouse_id": "DC_CENTRAL", "soh": 340.0, "safety_stock": 120.0, "rop": 260.0, "moq": 200.0, "lead_time_days": 8.0, "demand_qty": 85.0, "order_qty": 0.0, "otif_flag": 1},
            {"sku_id": "SKU_SOP_1", "warehouse_id": "DC_CENTRAL", "soh": 0.0, "safety_stock": 120.0, "rop": 260.0, "moq": 200.0, "lead_time_days": 12.0, "demand_qty": 60.0, "order_qty": 600.0, "otif_flag": 0},
            {"sku_id": "SKU_SOP_1", "warehouse_id": "DC_CENTRAL", "soh": 510.0, "safety_stock": 120.0, "rop": 260.0, "moq": 200.0, "lead_time_days": 7.0, "demand_qty": 90.0, "order_qty": 200.0, "otif_flag": 1},
            {"sku_id": "SKU_SOP_1", "warehouse_id": "DC_CENTRAL", "soh": 420.0, "safety_stock": 120.0, "rop": 260.0, "moq": 200.0, "lead_time_days": 8.0, "demand_qty": 88.0, "order_qty": 0.0, "otif_flag": 1},
        ],
    },
]

for _ds in SUPPLY_CHAIN_SOTA_DATASETS:
    _ds["sample_rows"] = _ds["rows"]


@pytest.mark.parametrize("ds", TIMESERIES_SOTA_DATASETS, ids=lambda d: d["dataset_name"])
def test_sota_timeseries_15_datasets(ds: dict[str, Any]) -> None:
    ts_harness = TimeSeriesHarness()
    sc_harness = SupplyChainHarness()
    orchestrator = HarnessOrchestrator()

    profile = profile_tabular_data(ds["dataset_name"], ds["rows"])
    ts_aff = ts_harness.detect_affinity(profile)
    sc_aff = sc_harness.detect_affinity(profile)
    assert ts_aff >= 0.70, f"{ds['dataset_name']} had low TS affinity {ts_aff}"
    assert ts_aff > sc_aff, f"{ds['dataset_name']} TS affinity {ts_aff} <= SC affinity {sc_aff}"

    resp = orchestrator.orchestrate(
        OrchestrationRequest(
            dataset_name=ds["dataset_name"],
            rows=ds["rows"],
        )
    )
    payload = resp.primary_harness
    assert payload.industry == IndustryType.TIMESERIES
    assert payload.sub_domain == ds["expected_sub_domain"]
    assert len(payload.what_is_critical) >= 1
    assert len(payload.what_to_ignore) >= 1
    assert len(payload.analysis_angles) >= 6
    assert len(payload.quality_gates) >= 5
    assert len(payload.real_data_findings) >= 2


@pytest.mark.parametrize("ds", SUPPLY_CHAIN_SOTA_DATASETS, ids=lambda d: d["dataset_name"])
def test_sota_supply_chain_15_datasets(ds: dict[str, Any]) -> None:
    sc_harness = SupplyChainHarness()
    ts_harness = TimeSeriesHarness()
    orchestrator = HarnessOrchestrator()

    profile = profile_tabular_data(ds["dataset_name"], ds["rows"])
    sc_aff = sc_harness.detect_affinity(profile)
    ts_aff = ts_harness.detect_affinity(profile)
    assert sc_aff >= 0.70, f"{ds['dataset_name']} had low SC affinity {sc_aff}"
    assert sc_aff > ts_aff, f"{ds['dataset_name']} SC affinity {sc_aff} <= TS affinity {ts_aff}"

    resp = orchestrator.orchestrate(
        OrchestrationRequest(
            dataset_name=ds["dataset_name"],
            rows=ds["rows"],
        )
    )
    payload = resp.primary_harness
    assert payload.industry == IndustryType.SUPPLY_CHAIN
    assert payload.sub_domain == ds["expected_sub_domain"]
    assert len(payload.what_is_critical) >= 1
    assert len(payload.what_to_ignore) >= 1
    assert len(payload.analysis_angles) == 6
    assert len(payload.quality_gates) >= 6
    assert len(payload.real_data_findings) >= 2
