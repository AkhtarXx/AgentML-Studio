"""Comprehensive pytest suite for the Time-Series & Forecasting Data Analysis Harness."""

from __future__ import annotations

from fastapi.testclient import TestClient

from libs.harness_core.models import ColumnSchema, CriticalityLevel, DatasetProfile, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.timeseries_harness.app import app
from services.timeseries_harness.harness import TimeSeriesHarness

client = TestClient(app)


def _build_demand_forecasting_rows() -> list[dict]:
    return [
        {
            "row_id": 1,
            "store_id": "CA_1",
            "item_id": "FOODS_3_090",
            "timestamp": "2026-01-01",
            "sales": 12.0,
            "sell_price": 1.48,
            "onpromotion": 0,
            "is_holiday": 1,
            "lag_7": 10.0,
            "rolling_mean_28": 11.2,
        },
        {
            "row_id": 2,
            "store_id": "CA_1",
            "item_id": "FOODS_3_090",
            "timestamp": "2026-01-02",
            "sales": 0.0,  # Zero-inflated intermittent demand!
            "sell_price": 1.48,
            "onpromotion": 0,
            "is_holiday": 0,
            "lag_7": 9.0,
            "rolling_mean_28": 10.8,
        },
        {
            "row_id": 3,
            "store_id": "CA_1",
            "item_id": "FOODS_3_090",
            "timestamp": "2026-01-03",
            "sales": 25.0,
            "sell_price": 1.25,
            "onpromotion": 1,
            "is_holiday": 0,
            "lag_7": 14.0,
            "rolling_mean_28": 11.5,
        },
    ]


def _build_sensor_telemetry_rows() -> list[dict]:
    return [
        {
            "sensor_id": "TURBINE_A_01",
            "timestamp": "2026-03-01 00:00:00",
            "meter_reading": 412.5,
            "temperature": 68.4,
            "vibration": 0.042,
            "pressure": 101.3,
            "anomaly": 0,
        },
        {
            "sensor_id": "TURBINE_A_01",
            "timestamp": "2026-03-01 00:05:00",
            "meter_reading": 418.0,
            "temperature": 69.1,
            "vibration": 0.045,
            "pressure": 101.2,
            "anomaly": 0,
        },
        {
            "sensor_id": "TURBINE_A_01",
            "timestamp": "2026-03-01 00:10:00",
            "meter_reading": 589.2,
            "temperature": 84.7,
            "vibration": 0.310,
            "pressure": 97.5,
            "anomaly": 1,
        },
    ]


def test_demand_forecasting_affinity_and_subdomain() -> None:
    harness = TimeSeriesHarness()
    rows = _build_demand_forecasting_rows()
    profile = profile_tabular_data("m5_store_sales_forecast", rows)

    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.70

    sub_domain = harness.detect_sub_domain(profile)
    assert sub_domain == "demand_and_hierarchical_forecasting"

    payload = harness.build_harness_payload(profile, sample_rows=rows)
    assert payload.industry == IndustryType.TIMESERIES
    assert payload.sub_domain == "demand_and_hierarchical_forecasting"
    assert len(payload.analysis_angles) >= 6
    assert len(payload.competition_insights) >= 3
    assert "Tweedie" in payload.system_prompt_directive
    assert "MASE" in payload.system_prompt_directive


def test_sensor_telemetry_anomaly_detection_subdomain_and_covariate_gate() -> None:
    harness = TimeSeriesHarness()
    rows = _build_sensor_telemetry_rows()
    profile = profile_tabular_data("ashrae_iot_sensor_telemetry", rows)

    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.70

    sub_domain = harness.detect_sub_domain(profile)
    assert sub_domain == "telemetry_iot_and_anomaly_detection"

    payload = harness.build_harness_payload(profile, sample_rows=rows)
    gate_map = {g.gate_id: g for g in payload.gate_results}
    # Concurrent unlagged temperature, vibration, pressure should trigger TS_GATE_05 warning
    assert "TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY" in gate_map
    cov_gate = gate_map["TS_GATE_05_FUTURE_COVARIATE_HORIZON_AVAILABILITY"]
    assert cov_gate.passed is False
    assert "temperature" in cov_gate.affected_columns
    assert "vibration" in cov_gate.affected_columns


def test_macro_and_financial_timeseries_subdomain() -> None:
    harness = TimeSeriesHarness()
    rows = [
        {
            "ticker": "BTC-USD",
            "timestamp": "2026-02-01 09:30:00",
            "open_price": 91200.0,
            "close_price": 91550.0,
            "vwap": 91410.0,
            "volume": 1520.4,
            "log_return": 0.0038,
            "volatility": 0.021,
        },
        {
            "ticker": "BTC-USD",
            "timestamp": "2026-02-01 09:31:00",
            "open_price": 91550.0,
            "close_price": 91400.0,
            "vwap": 91480.0,
            "volume": 1180.2,
            "log_return": -0.0016,
            "volatility": 0.022,
        },
    ]
    profile = profile_tabular_data("crypto_ohlcv_volatility", rows)
    assert harness.detect_affinity(profile) >= 0.70
    assert harness.detect_sub_domain(profile) == "macro_and_financial_timeseries"


def test_field_guidance_critical_vs_ignore() -> None:
    harness = TimeSeriesHarness()
    rows = [
        {
            "row_id": 101,
            "store_id": "S1",
            "timestamp": "2026-01-01",
            "sales": 100.0,
            "onpromotion": 1,
            "temperature": 22.5,
            "future_sales_actual": 115.0,
            "static_const": "CONST_V1",
        },
        {
            "row_id": 102,
            "store_id": "S1",
            "timestamp": "2026-01-02",
            "sales": 115.0,
            "onpromotion": 0,
            "temperature": 21.0,
            "future_sales_actual": 98.0,
            "static_const": "CONST_V1",
        },
    ]
    profile = profile_tabular_data("retail_panel", rows)
    critical, ignore = harness.get_field_guidance(profile)

    critical_cols = {c for fg in critical for c in fg.matched_columns}
    ignore_cols = {c for fg in ignore for c in fg.matched_columns}

    assert "timestamp" in critical_cols
    assert "store_id" in critical_cols
    assert "sales" in critical_cols
    assert "onpromotion" in critical_cols

    assert "row_id" in ignore_cols
    assert "future_sales_actual" in ignore_cols
    assert "temperature" in ignore_cols  # Unlagged concurrent exogenous variable
    assert "static_const" in ignore_cols  # Static constant across time
    assert all(fg.criticality == CriticalityLevel.IGNORE_OR_DROP for fg in ignore)


def test_quality_gate_duplicate_and_unsorted_timestamps() -> None:
    harness = TimeSeriesHarness()
    unsorted_and_dup_rows = [
        {"store_id": "CA_1", "timestamp": "2026-01-03", "sales": 15.0},
        {"store_id": "CA_1", "timestamp": "2026-01-01", "sales": 10.0},  # Unsorted!
        {"store_id": "CA_1", "timestamp": "2026-01-01", "sales": 12.0},  # Duplicate key!
    ]
    profile = profile_tabular_data("unsorted_demand", unsorted_and_dup_rows)
    gate_results = {
        g.gate_id: g
        for g in harness.evaluate_quality_gates(profile, sample_rows=unsorted_and_dup_rows)
    }

    order_gate = gate_results["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"]
    assert order_gate.passed is False
    assert order_gate.severity == "blocker"
    assert "duplicate" in order_gate.details.lower()
    assert "unsorted" in order_gate.details.lower()


def test_quality_gate_missing_timestamp_blocker_and_leakage_guard() -> None:
    harness = TimeSeriesHarness()
    profile = DatasetProfile(
        dataset_name="broken_ts_without_dates",
        row_count=50,
        column_count=3,
        columns=[
            ColumnSchema(name="series_id", dtype="identifier", unique_count=5),
            ColumnSchema(name="y", dtype="numeric", unique_count=40, sample_values=[10.0, 20.0]),
            ColumnSchema(name="future_y_leaked", dtype="numeric", unique_count=40),
        ],
        metadata={"cv_strategy": "random_kfold", "shuffle": True},
    )

    gate_results = {g.gate_id: g for g in harness.evaluate_quality_gates(profile)}
    assert gate_results["TS_GATE_01_TIMESTAMP_INDEX"].passed is False
    assert gate_results["TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES"].passed is False
    assert gate_results["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"].passed is False
    assert "future_y_leaked" in gate_results["TS_GATE_03_LOOKAHEAD_LEAKAGE_AND_SPLIT_GUARD"].affected_columns


def test_quality_gate_zero_inflation_mape_trap_warning() -> None:
    harness = TimeSeriesHarness()
    rows = _build_demand_forecasting_rows()  # Contains sales = 0.0 on 2026-01-02
    profile = profile_tabular_data("zero_inflated_retail", rows)

    gate_results = {
        g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)
    }
    mape_gate = gate_results["TS_GATE_04_ZERO_INFLATION_MAPE_TRAP"]
    assert mape_gate.passed is False
    assert mape_gate.severity == "warning"
    assert "sales" in mape_gate.affected_columns
    assert "MAPE" in mape_gate.details
    assert "Tweedie" in mape_gate.details


def test_fastapi_endpoints() -> None:
    # 1. GET /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"
    assert health_resp.json()["industry"] == "timeseries"

    # 2. GET /playbooks
    playbooks_resp = client.get("/playbooks")
    assert playbooks_resp.status_code == 200
    pb_data = playbooks_resp.json()
    assert "demand_and_hierarchical_forecasting" in pb_data["sub_domains"]
    assert "telemetry_iot_and_anomaly_detection" in pb_data["sub_domains"]
    assert "macro_and_financial_timeseries" in pb_data["sub_domains"]
    assert len(pb_data["analysis_angles"]) >= 6

    # 3. POST /detect-affinity
    rows = _build_demand_forecasting_rows()
    profile = profile_tabular_data("m5_demand", rows)
    aff_resp = client.post("/detect-affinity", json=profile.model_dump())
    assert aff_resp.status_code == 200
    aff_json = aff_resp.json()
    assert aff_json["industry"] == "timeseries"
    assert aff_json["affinity"] >= 0.70
    assert aff_json["sub_domain"] == "demand_and_hierarchical_forecasting"

    # 4. POST /analyze-profile (wrapped with sample_rows)
    analyze_resp = client.post(
        "/analyze-profile",
        json={"profile": profile.model_dump(), "sample_rows": rows},
    )
    assert analyze_resp.status_code == 200
    payload_json = analyze_resp.json()
    assert payload_json["industry"] == "timeseries"
    assert payload_json["sub_domain"] == "demand_and_hierarchical_forecasting"
    assert len(payload_json["what_is_critical"]) >= 3
    assert len(payload_json["what_to_ignore"]) >= 1
    assert len(payload_json["analysis_angles"]) >= 6
    assert "AI Agent Data Analysis Harness Directive: TIMESERIES" in payload_json["system_prompt_directive"]
