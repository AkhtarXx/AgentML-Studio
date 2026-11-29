"""Edge-case, competition-schema, and quantitative real-data findings tests for TimeSeriesHarness."""

from __future__ import annotations

from libs.harness_core.profiler import profile_tabular_data
from services.timeseries_harness.harness import TimeSeriesHarness


def test_m5_wide_and_long_competition_schema_and_syntetos_boylan() -> None:
    harness = TimeSeriesHarness()
    # M5 intermittent/lumpy retail demand schema with wide d_1..d_6 and long features
    m5_rows = [
        {
            "item_id": "HOBBIES_1_001",
            "dept_id": "HOBBIES_1",
            "cat_id": "HOBBIES",
            "store_id": "CA_1",
            "state_id": "CA",
            "wm_yr_wk": 11101,
            "snap_CA": 1,
            "sell_price": "$8.26",
            "d_1": 0,
            "d_2": 0,
            "d_3": 4,
            "d_4": 0,
            "d_5": 0,
            "d_6": 12,
        },
        {
            "item_id": "HOBBIES_1_001",
            "dept_id": "HOBBIES_1",
            "cat_id": "HOBBIES",
            "store_id": "CA_1",
            "state_id": "CA",
            "wm_yr_wk": 11102,
            "snap_CA": 0,
            "sell_price": "$8.26",
            "d_1": 0,
            "d_2": 1,
            "d_3": 0,
            "d_4": 0,
            "d_5": 0,
            "d_6": 0,
        },
    ]
    profile = profile_tabular_data("m5_forecasting_accuracy", m5_rows)
    assert harness.detect_affinity(profile) >= 0.75
    assert harness.detect_sub_domain(profile) == "demand_and_hierarchical_forecasting"

    findings = harness.compute_real_data_findings(profile, sample_rows=m5_rows)
    finding_map = {f.finding_id: f for f in findings}
    assert "TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY" in finding_map
    sb = finding_map["TS_FINDING_01_SYNTETOS_BOYLAN_INTERMITTENCY"]
    # 12 values total, only 3 non-zero (4, 12, 1) -> ADI = 12 / 3 = 4.0 >= 1.32 -> Intermittent or Lumpy
    assert sb.metric_value["adi"] == 4.0
    assert sb.metric_value["zero_ratio"] == 0.75
    assert sb.metric_value["regime"] in ("Intermittent", "Lumpy")
    assert sb.metric_value["recommended_tweedie_power"] >= 1.15


def test_rossmann_store_sales_closed_store_anomaly_and_customers_leakage() -> None:
    harness = TimeSeriesHarness()
    rossmann_rows = [
        {
            "Store": 1,
            "DayOfWeek": 1,
            "Date": "2026-01-01",
            "Sales": "$5,263.00",
            "Customers": 555,
            "Open": 1,
            "Promo": 1,
            "StateHoliday": "0",
            "SchoolHoliday": 1,
        },
        {
            "Store": 1,
            "DayOfWeek": 2,
            "Date": "2026-01-02",
            "Sales": "$0.00",
            "Customers": 0,
            "Open": 0,  # Legitimate closed store zero
            "Promo": 0,
            "StateHoliday": "a",
            "SchoolHoliday": 1,
        },
        {
            "Store": 1,
            "DayOfWeek": 3,
            "Date": "2026-01-03",
            "Sales": "$450.00",
            "Customers": 42,
            "Open": 0,  # Anomaly: Open == 0 but Sales > 0!
            "Promo": 0,
            "StateHoliday": "0",
            "SchoolHoliday": 0,
        },
        {
            "Store": 1,
            "DayOfWeek": 4,
            "Date": "2026-01-04",
            "Sales": "$5,100.00",
            "Customers": 530,
            "Open": 1,
            "Promo": 1,
            "StateHoliday": "0",
            "SchoolHoliday": 0,
        },
    ]
    profile = profile_tabular_data("rossmann_store_sales", rossmann_rows)
    assert harness.detect_affinity(profile) >= 0.75
    assert harness.detect_sub_domain(profile) == "demand_and_hierarchical_forecasting"

    # Concurrent `Customers` must be flagged in what_to_ignore as unlagged concurrent covariate, while `Open` is critical
    critical, ignore = harness.get_field_guidance(profile)
    crit_cols = {c for fg in critical for c in fg.matched_columns}
    ign_cols = {c for fg in ignore for c in fg.matched_columns}
    assert "Open" in crit_cols
    assert "Customers" in ign_cols

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rossmann_rows)}
    assert "TS_FINDING_04_CLOSED_STORE_AND_MAD_OUTLIERS" in findings
    anom = findings["TS_FINDING_04_CLOSED_STORE_AND_MAD_OUTLIERS"]
    assert anom.severity == "critical"
    assert anom.metric_value["closed_store_positive_sales_anomalies"] == 1
    assert anom.metric_value["closed_store_structural_zeros"] == 1


def test_prophet_and_ohlcv_stationarity_and_gap_detection() -> None:
    harness = TimeSeriesHarness()
    # Prophet ds/y daily schema with TWO injected grid flaws (Round 5 update):
    #   - Sat 2026-01-03 skipped  -> pure-weekend skip, structurally EXEMPTED (P1-4)
    #   - Thu 2026-01-08 skipped  -> genuine weekday gap, must be FLAGGED
    # and a strong trend shift across the gap.
    prophet_rows = [
        {"ds": "2026-01-01", "y": 100.0},
        {"ds": "2026-01-02", "y": 105.0},
        # 2026-01-03 (Saturday) missing — structural weekend skip, exempted
        {"ds": "2026-01-04", "y": 240.0},
        {"ds": "2026-01-05", "y": 260.0},
        {"ds": "2026-01-06", "y": 280.0},
        {"ds": "2026-01-07", "y": 300.0},
        # 2026-01-08 (Thursday) missing — genuine daily-grid gap!
        {"ds": "2026-01-09", "y": 320.0},
        {"ds": "2026-01-10", "y": 340.0},
        {"ds": "2026-01-11", "y": 360.0},
        {"ds": "2026-01-12", "y": 380.0},
    ]
    profile = profile_tabular_data("prophet_daily_series", prophet_rows)
    assert harness.detect_affinity(profile) >= 0.70

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=prophet_rows)}
    grid = findings["TS_FINDING_02_TEMPORAL_GRID_AND_GAPS"]
    # Only the Thursday gap counts as irregular; the Saturday skip is exempted.
    assert grid.metric_value["irregular_gap_intervals"] == 1
    assert grid.metric_value["estimated_missing_grid_steps"] == 1
    assert grid.metric_value["structural_non_trading_gaps_exempted"] == 1
    assert grid.metric_value["inferred_frequency"] == "daily"

    stat = findings["TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION"]
    assert stat.metric_value["non_stationary_flag"] is True
    assert stat.metric_value["mean_shift_pct"] > 50.0

    # Financial OHLCV schema
    ohlcv_rows = [
        {"timestamp": "2026-02-01", "open": 100.0, "high": 105.0, "low": 98.0, "close": 103.0, "adj_close": 103.0, "volume": 50000},
        {"timestamp": "2026-02-02", "open": 103.0, "high": 108.0, "low": 101.0, "close": 107.0, "adj_close": 107.0, "volume": 62000},
        {"timestamp": "2026-02-03", "open": 107.0, "high": 112.0, "low": 106.0, "close": 111.0, "adj_close": 111.0, "volume": 58000},
    ]
    ohlcv_profile = profile_tabular_data("equity_ohlcv_bars", ohlcv_rows)
    assert harness.detect_affinity(ohlcv_profile) >= 0.75
    assert harness.detect_sub_domain(ohlcv_profile) == "macro_and_financial_timeseries"


def test_cross_industry_timestamp_disambiguation_and_degenerate_inputs() -> None:
    harness = TimeSeriesHarness()

    # Banking IEEE-CIS dataset with TransactionDT must NOT score high on TimeSeriesHarness
    banking_profile = profile_tabular_data(
        "ieee_cis_transactions",
        [{"TransactionID": 1, "TransactionDT": 86400, "TransactionAmt": 150.0, "card1": 1234, "isFraud": 0}],
    )
    assert harness.detect_affinity(banking_profile) < 0.35

    # Healthcare ICU dataset with charttime must NOT score high on TimeSeriesHarness
    hc_profile = profile_tabular_data(
        "mimic_icu_stays",
        [{"subject_id": 10, "hadm_id": 20, "icustay_id": 30, "charttime": "2026-01-01 01:00:00", "HR": 95, "SBP": 115, "SepsisLabel": 0}],
    )
    assert harness.detect_affinity(hc_profile) < 0.35

    # Degenerate empty rows
    empty_profile = profile_tabular_data("empty_dataset", [])
    assert harness.detect_affinity(empty_profile) == 0.0
    payload = harness.build_harness_payload(empty_profile, sample_rows=[])
    assert isinstance(payload.real_data_findings, list)
