"""Edge-case, competition-schema, and quantitative real-data findings tests for SupplyChainHarness."""

from __future__ import annotations

import math

from libs.harness_core.profiler import profile_tabular_data
from services.supply_chain_harness.harness import SupplyChainHarness


def test_bosch_production_line_schema_and_yield_finding() -> None:
    harness = SupplyChainHarness()
    bosch_rows = [
        {"Id": 1, "L0_S0_F0": 0.03, "L0_S0_F2": -0.04, "L3_S38_D3953": 1450.2, "Response": 0},
        {"Id": 2, "L0_S0_F0": -0.12, "L0_S0_F2": 0.19, "L3_S38_D3953": 1455.8, "Response": 1},
        {"Id": 3, "L0_S0_F0": 0.01, "L0_S0_F2": 0.00, "L3_S38_D3953": 1460.0, "Response": 0},
        {"Id": 4, "L0_S0_F0": 0.05, "L0_S0_F2": -0.02, "L3_S38_D3953": 1462.1, "Response": 0},
    ]
    profile = profile_tabular_data("bosch_production_line_performance", bosch_rows)
    assert harness.detect_affinity(profile) >= 0.75
    assert harness.detect_sub_domain(profile) == "manufacturing_quality_oee_and_predictive_maintenance"

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=bosch_rows)}
    assert "SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP" in findings
    mfg = findings["SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP"]
    assert mfg.metric_value["scrap_or_defect_rate_pct"] == 25.0
    assert mfg.metric_value["first_pass_yield_pct"] == 75.0


def test_nasa_cmapss_schema_and_piecewise_linear_rul_cap_finding() -> None:
    harness = SupplyChainHarness()
    cmapss_rows = [
        {
            "unit_number": 1,
            "time_in_cycles": 1,
            "op_setting_1": -0.0007,
            "op_setting_2": -0.0004,
            "s_1": 518.67,
            "s_2": 641.82,
            "s_21": 23.419,
            "rul": 191,  # Uncapped > 125!
        },
        {
            "unit_number": 1,
            "time_in_cycles": 2,
            "op_setting_1": 0.0019,
            "op_setting_2": -0.0003,
            "s_1": 518.67,
            "s_2": 642.15,
            "s_21": 23.423,
            "rul": 190,  # Uncapped > 125!
        },
        {
            "unit_number": 1,
            "time_in_cycles": 80,
            "op_setting_1": -0.0010,
            "op_setting_2": 0.0001,
            "s_1": 518.67,
            "s_2": 643.50,
            "s_21": 23.100,
            "rul": 112,
        },
    ]
    profile = profile_tabular_data("nasa_cmapss_fd001", cmapss_rows)
    assert harness.detect_affinity(profile) >= 0.75
    assert harness.detect_sub_domain(profile) == "manufacturing_quality_oee_and_predictive_maintenance"

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=cmapss_rows)}
    assert "SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP" in findings
    rul_finding = findings["SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP"]
    assert rul_finding.severity == "warning"
    assert rul_finding.metric_value["uncapped_rul_over_125_count"] == 2
    assert rul_finding.metric_value["max_observed_rul_or_cycle"] == 191.0
    assert rul_finding.metric_value["recommended_rul_cap"] == 125


def test_erp_bullwhip_stockout_censorship_and_stochastic_safety_stock() -> None:
    harness = SupplyChainHarness()
    erp_rows = [
        {
            "sku_id": "SKU_900",
            "soh": 150,
            "moq": 100,
            "rop": 80,
            "demand": 40,
            "order_qty": 0,
            "po_date": "2026-01-01",
            "grn_date": "2026-01-06",
            "promised_date": "2026-01-07",
            "actual_delivery_date": "2026-01-06",
            "good_qty": 98,
            "scrap_qty": 2,
        },
        {
            "sku_id": "SKU_900",
            "soh": 0,  # Stockout demand censorship!
            "moq": 100,
            "rop": 80,
            "demand": 20,  # Censored during stockout
            "order_qty": 300,  # Bullwhip spike!
            "po_date": "2026-01-10",
            "grn_date": "2026-01-20",
            "promised_date": "2026-01-16",
            "actual_delivery_date": "2026-01-20",  # Late delivery!
            "good_qty": 290,
            "scrap_qty": 10,
        },
        {
            "sku_id": "SKU_900",
            "soh": 200,
            "moq": 100,
            "rop": 80,
            "demand": 44,
            "order_qty": 50,
            "po_date": "2026-01-22",
            "grn_date": "2026-01-27",
            "promised_date": "2026-01-28",
            "actual_delivery_date": "2026-01-27",
            "good_qty": 50,
            "scrap_qty": 0,
        },
    ]
    profile = profile_tabular_data("erp_po_grn_inventory", erp_rows)
    assert harness.detect_affinity(profile) >= 0.75

    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=erp_rows)}

    # 1. Bullwhip Effect: the finding reports the MEAN-NORMALIZED ratio
    #    BWR = (Var(O)/mean(O)^2) / (Var(D)/mean(D)^2) = CV^2 ratio (13.8x
    #    here), per Lee et al. 1997 / angle SC_04. The legacy raw variance
    #    ratio Var(O)/Var(D) = 156.25x is retained as `raw_variance_ratio`.
    #    (Bug fix: this test previously asserted the raw ratio under the
    #    `bullwhip_ratio` key before the metric was normalized in S4/R4.)
    bw = findings["SC_FINDING_01_BULLWHIP_AMPLIFICATION"]
    assert bw.metric_value["amplification_detected"] is True
    assert bw.metric_value["bullwhip_ratio"] > 1.0
    assert bw.metric_value["bullwhip_ratio"] == 13.7959
    assert bw.metric_value["raw_variance_ratio"] == 156.25

    # 2. Stockout Censorship (`soh == 0` in 1 of 3 rows = 33.33%)
    so = findings["SC_FINDING_02_STOCKOUT_CENSORSHIP_BIAS"]
    assert so.metric_value["stockout_row_count"] == 1
    assert so.metric_value["stockout_rate_pct"] == 33.33
    assert so.metric_value["uncensored_in_stock_mean_demand"] == 42.0
    assert so.metric_value["estimated_lost_sales_units"] == 22.0

    # 3. OTIF & Dynamic Stochastic Safety Stock SS = 1.65 * sqrt(mu_LT * sigma_D^2 + mu_D^2 * sigma_LT^2)
    ss = findings["SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"]
    assert ss.metric_value["otif_rate_pct"] == 66.67  # 2 of 3 on-time
    mu_lt = ss.metric_value["mean_lead_time_days"]  # (5 + 10 + 5) / 3 = 6.6667
    sigma_lt = ss.metric_value["std_lead_time_days"]
    mu_d = ss.metric_value["mean_demand"]
    sigma_d = ss.metric_value["std_demand"]
    expected_ss = round(1.65 * math.sqrt(mu_lt * (sigma_d ** 2) + (mu_d ** 2) * (sigma_lt ** 2)), 4)
    assert abs(ss.metric_value["safety_stock_95pct_csl"] - expected_ss) < 0.05

    # 4. Scrap rate from good_qty (438) and scrap_qty (12) -> 12 / 450 = 2.667%
    mfg = findings["SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP"]
    assert abs(mfg.metric_value["scrap_or_defect_rate_pct"] - 2.667) < 0.01
