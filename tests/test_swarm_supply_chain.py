"""Swarm benchmark: 21 famous Supply Chain / Logistics / Manufacturing datasets.

Mission (supply-chain-agent): benchmark the harness end-to-end against realistic
schemas modeled on famous public datasets (NASA C-MAPSS, IMS Bearings, M5-style
retail demand, OTIF shipment logs, OEE lines, SPC control charts, supplier
lead-time studies, container port dwell, warehouse picking, cold-chain reefer
loggers, ROP/safety-stock extracts, product recall traceability, bullwhip
echelon panels, forklift telematics, and quality inspection records) plus the
Round-3 capability fixtures (MABD early-delivery OTIF, cold-chain in-band
negative control, SPC capability audits with a capable-process control,
bullwhip mean-shift normalization control, and an ABC-XYZ Croston/SBA
lumpy-demand panel).

Every dataset carries ground truth:
  * routing  -> orchestrator must route to SUPPLY_CHAIN,
  * sub-domain detection must match one of the 3 canonical sub-domains,
  * flaw detection -> the harness MUST catch the injected flaw via
    `what_to_ignore` matched columns, failed quality gates, or
    `real_data_findings` entries (incl. negative controls where clean
    datasets must NOT raise flaw findings).

Round-7 additions (P1.10 conventions hardening; tests named test_r7_* and
verify-function assertions marked "Round 7"): OTIF targets are per-retailer
profiles (Walmart Collect-Ready 98%/95% is a NAMED profile; default target is
95% provisional pending retailer confirmation), Cpk 1.33 and the 85% OEE
world-class figure are labeled industry conventions (not NIST/universal),
RUL findings carry the censored-fleet survivorship warning, bullwhip guidance
requires deseasonalised SKU/location-level computation, and stockout zeros are
framed as censored demand, never outliers.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)
from services.supply_chain_harness.harness import SupplyChainHarness

INVENTORY = "inventory_optimization_and_replenishment"
LOGISTICS = "logistics_otif_and_supplier_lead_time"
MANUFACTURING = "manufacturing_quality_oee_and_predictive_maintenance"


# ---------------------------------------------------------------------------
# Dataset 1: NASA C-MAPSS Turbofan Engine Degradation (run-to-failure streams)
# Flaw: random K-Fold split across engine run-to-failure streams (temporal /
# entity leakage). Harness must fail SC_GATE_06 and flag uncapped RUL > 125.
# ---------------------------------------------------------------------------
def _verify_nasa_cmaps(payload, gate_map, findings) -> None:
    g6 = gate_map["SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD"]
    assert g6.passed is False
    assert "unit_number" in g6.affected_columns
    assert "random_kfold" in g6.details or "shuffle=True" in g6.details

    mfg = findings["SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP"]
    assert mfg.metric_value["uncapped_rul_over_125_count"] == 6
    assert mfg.metric_value["recommended_rul_cap"] == 125
    assert mfg.severity == "warning"

    assert any(
        "NASA" in i.source_competition_or_benchmark for i in payload.competition_insights[:2]
    )
    assert "GroupKFold" in payload.system_prompt_directive
    # Only the grouping gate should fail; sensors/RUL are physically consistent.
    assert gate_map["SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME"].passed is True


# ---------------------------------------------------------------------------
# Dataset 2: IMS Bearing Degradation (vibration/temperature prognostics)
# Flaw: physically impossible sensor values (negative RPM, temperature below
# absolute zero, negative RMS vibration). Harness must raise the new
# SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES finding.
# ---------------------------------------------------------------------------
def _verify_ims(payload, gate_map, findings) -> None:
    imp = findings["SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES"]
    assert set(imp.affected_columns) == {"rpm", "bearing_temp_c", "vibration_rms_g"}
    assert imp.metric_value["total_violating_rows"] == 3
    assert imp.metric_value["violation_detail"]["bearing_temp_c"]["worst_value"] == -320.5
    assert imp.severity == "warning"

    # Negative control: the 10-minute IMS sampling grid is regular -> no ragged
    # interval finding; mixed failure flags -> no survivorship bias finding.
    assert "SC_FINDING_08_RAGGED_SENSOR_INTERVALS" not in findings
    assert "SC_FINDING_10_ASSET_SURVIVORSHIP_BIAS" not in findings

    # Run-to-failure RUL labels all exceed the C-MAPSS 125-cycle cap plateau.
    mfg = findings["SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP"]
    assert mfg.metric_value["uncapped_rul_over_125_count"] == 12
    assert mfg.metric_value["max_observed_rul_or_cycle"] == 1200.0


# ---------------------------------------------------------------------------
# Dataset 3: Retail demand with stockouts (M5/Walmart-style store-SKU panel)
# Flaw: stockout zero-sales treated as true demand (right-censoring). Harness
# must fail SC_GATE_01, quantify censorship bias, and flag sales_qty in
# what_to_ignore as unadjusted censored demand.
# ---------------------------------------------------------------------------
def _verify_retail_stockouts(payload, gate_map, findings) -> None:
    g1 = gate_map["SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP"]
    assert g1.passed is False
    assert "stockout_flag" in g1.affected_columns
    assert "on_hand_inventory" in g1.affected_columns

    cen = findings["SC_FINDING_02_STOCKOUT_CENSORSHIP_BIAS"]
    assert cen.metric_value["stockout_row_count"] == 4
    assert cen.metric_value["stockout_rate_pct"] == 28.57
    assert cen.metric_value["uncensored_in_stock_mean_demand"] == 28.6
    assert cen.metric_value["demand_understatement_bias_pct"] == 28.57
    assert cen.metric_value["estimated_lost_sales_units"] == 114.4
    assert cen.severity == "warning"

    ignore_map = {fg.field_pattern: fg for fg in payload.what_to_ignore}
    censored_fg = ignore_map["unadjusted_censored_sales_during_stockouts"]
    assert "sales_qty" in censored_fg.matched_columns


# ---------------------------------------------------------------------------
# Dataset 4: OTD/OTIF shipment logistics (carrier lane delivery performance)
# Flaw: OTIF denominator issues - carrier self-reports OTIF=1 measured against
# *shipped* qty (delivered/shipped) instead of *ordered* qty, masking short
# shipments and late deliveries. Harness must raise the OTIF denominator audit.
# ---------------------------------------------------------------------------
def _verify_otd(payload, gate_map, findings) -> None:
    den = findings["SC_FINDING_07_OTIF_DENOMINATOR_AUDIT"]
    assert den.metric_value["in_full_violations_masked_as_otif"] == 3
    assert den.metric_value["on_time_violations_masked_as_otif"] == 1
    assert den.metric_value["distinct_masked_rows"] == 4
    assert den.metric_value["reported_otif_rate_pct"] == 78.57
    assert den.metric_value["recomputed_otif_rate_pct"] == 50.0
    assert den.severity == "warning"
    assert "delivered_qty" in den.affected_columns and "ordered_qty" in den.affected_columns

    otif_f = findings["SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"]
    assert otif_f.metric_value["otif_rate_pct"] == 78.57
    assert otif_f.severity == "warning"


# ---------------------------------------------------------------------------
# Dataset 5: OEE production line (Availability x Performance x Quality)
# Flaw: post-inspection leakage - `scrap_tag` disposition recorded AFTER
# quality inspection used as a predictive feature. Harness must fail
# SC_GATE_03 and list scrap_tag under what_to_ignore.
# ---------------------------------------------------------------------------
def _verify_oee(payload, gate_map, findings) -> None:
    g3 = gate_map["SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE"]
    assert g3.passed is False
    assert "scrap_tag" in g3.affected_columns
    ignore_cols = {c for fg in payload.what_to_ignore for c in fg.matched_columns}
    assert "scrap_tag" in ignore_cols

    exec_f = findings["SC_FINDING_05_OEE_TELEMETRY_AND_LOGISTICS_EXECUTION"]
    assert exec_f.metric_value["mean_oee"] is not None
    assert 0.5 < exec_f.metric_value["mean_oee"] < 0.95
    assert 80.0 < exec_f.metric_value["line_availability_pct"] < 95.0
    assert "downtime_min" in exec_f.affected_columns
    # Round 7 (P1.10 / L11 F18): the 85% 'world-class' OEE figure is labeled
    # a Nakajima TPM convention - not NIST/universal; world-class varies 80-90%.
    assert "convention" in exec_f.interpretation
    assert "Nakajima" in exec_f.interpretation
    assert "80-90% by industry" in exec_f.interpretation
    assert "not a NIST/universal benchmark" in exec_f.interpretation

    mfg = findings["SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP"]
    assert 0 < mfg.metric_value["scrap_or_defect_rate_pct"] < 5
    # No defect label column -> no class imbalance finding.
    assert "SC_FINDING_11_DEFECT_CLASS_IMBALANCE" not in findings


# ---------------------------------------------------------------------------
# Dataset 6: SPC control charts (statistical process control measurements)
# Flaw: ragged sensor intervals - measurement timestamps show 5-minute cadence
# interrupted by 45-300 minute gaps. Harness must raise the ragged interval
# audit finding.
# ---------------------------------------------------------------------------
def _verify_spc(payload, gate_map, findings) -> None:
    rag = findings["SC_FINDING_08_RAGGED_SENSOR_INTERVALS"]
    assert rag.metric_value["max_to_median_interval_ratio"] == 60.0
    assert rag.metric_value["max_gap_minutes"] == 300.0
    assert rag.metric_value["intervals_evaluated"] == 13
    assert "measurement_ts" in rag.affected_columns
    assert rag.severity == "warning"

    # S3 SPC capability audit: the Cpk 0.62 out-of-spec row was previously
    # invisible; the recomputed Cpk must now flag (1.33 industry-convention
    # threshold, labeled a convention - not NIST/universal - per Round 7).
    cap = findings["SC_FINDING_13_PROCESS_CAPABILITY"]
    assert cap.severity == "critical"  # recomputed Cpk 0.639 < 1.0
    assert cap.metric_value["measurement_column"] == "dimension_mm"
    assert cap.metric_value["usl"] == 10.1
    assert cap.metric_value["lsl"] == 9.9
    assert cap.metric_value["recomputed_cpk"] == 0.639
    assert cap.metric_value["capable"] is False
    assert cap.metric_value["min_reported_cpk"] == 0.62
    assert cap.metric_value["out_of_spec_rows"] == 1
    assert cap.metric_value["within_spec_integrity_violation_rows"] == 0  # flags are honest here
    assert cap.metric_value["rows_evaluated"] == 14
    assert "usl_mm" in cap.affected_columns and "dimension_mm" in cap.affected_columns
    # Round 7 (P1.10 / L11 F19): the 1.33 threshold is labeled an industry
    # convention, never attributed to NIST/SEMATECH.
    assert "industry CONVENTION" in cap.interpretation
    assert "not a NIST/universal" in cap.interpretation
    assert "NIST/SEMATECH" not in cap.interpretation
    assert "convention" in cap.recommended_action

    # Negative controls: dimensions are physically plausible and non-negative.
    assert "SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES" not in findings
    assert gate_map["SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME"].passed is True
    # No random-split metadata -> asset grouping gate passes.
    assert gate_map["SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD"].passed is True


# ---------------------------------------------------------------------------
# Dataset 7: Supplier lead-time variability (PO-to-GRN procurement study)
# Flaw: negative lead time from a retroactive PO edit (grn_date before
# po_date, lead_time_days = -4). Harness must fail SC_GATE_02.
# ---------------------------------------------------------------------------
def _verify_supplier_lt(payload, gate_map, findings) -> None:
    g2 = gate_map["SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME"]
    assert g2.passed is False
    assert "lead_time_days" in g2.affected_columns
    assert "po_date" in g2.affected_columns  # inverted milestone dates flagged too

    lt_f = findings["SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"]
    assert abs(lt_f.metric_value["mean_lead_time_days"] - 14.15) < 0.05
    assert lt_f.metric_value["std_lead_time_days"] > 5.0
    assert lt_f.severity == "warning"
    # The corrupted -4d record is excluded from lead-time moments.
    assert lt_f.metric_value["mean_lead_time_days"] > 0


# ---------------------------------------------------------------------------
# Dataset 8: Container port delays (bill-of-lading dwell & demurrage)
# Flaw: negative demurrage_days (impossible credit reversal on a physical
# duration). Gate 2 does not cover demurrage; the new physical-impossibility
# finding must catch it.
# ---------------------------------------------------------------------------
def _verify_container(payload, gate_map, findings) -> None:
    imp = findings["SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES"]
    assert "demurrage_days" in imp.affected_columns
    assert imp.metric_value["violation_detail"]["demurrage_days"]["worst_value"] == -3.0

    # Negative demurrage is an impossible duration: it must ALSO trip the
    # negative-quantity/lead-time blocker gate (demurrage/detention/dwell are
    # non-negative durations).
    g2 = gate_map["SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME"]
    assert g2.passed is False
    assert "demurrage_days" in g2.affected_columns

    exec_f = findings["SC_FINDING_05_OEE_TELEMETRY_AND_LOGISTICS_EXECUTION"]
    assert "demurrage_days" in exec_f.affected_columns
    assert exec_f.metric_value["total_demurrage_days"] > 0
    assert exec_f.severity == "warning"


# ---------------------------------------------------------------------------
# Dataset 9: Warehouse picking productivity (wave pick short-picks)
# Flaw: cycle-count mismatch - physical cycle_count_qty disagrees with
# system_on_hand_qty on 4 locations (the root cause of the short picks).
# Harness must raise the inventory record accuracy finding.
# ---------------------------------------------------------------------------
def _verify_picking(payload, gate_map, findings) -> None:
    ira = findings["SC_FINDING_09_CYCLE_COUNT_MISMATCH"]
    assert ira.metric_value["mismatched_rows"] == 4
    assert ira.metric_value["inventory_record_accuracy_pct"] == 71.43
    assert ira.metric_value["absolute_variance_units"] == 93.0
    assert set(ira.affected_columns) == {"system_on_hand_qty", "cycle_count_qty"}
    assert ira.severity == "warning"

    # Short picks are stockout-censored demand -> censorship gate fails too.
    assert gate_map["SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP"].passed is False


# ---------------------------------------------------------------------------
# Dataset 10: Cold-chain temperature excursions (reefer container loggers)
# Flaw: unit-of-measure mix (VIAL/CARTON/PALLET/KG against the same order
# quantity). Harness must fail SC_GATE_04 while NOT flagging the (extreme but
# physical) reefer temperatures as impossible.
# ---------------------------------------------------------------------------
def _verify_cold_chain(payload, gate_map, findings) -> None:
    g4 = gate_map["SC_GATE_04_BOM_UOM_MISMATCH"]
    assert g4.passed is False
    assert "uom" in g4.affected_columns

    exec_f = findings["SC_FINDING_05_OEE_TELEMETRY_AND_LOGISTICS_EXECUTION"]
    assert "excursion_temp_c" in exec_f.affected_columns

    lt_f = findings["SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"]
    assert lt_f.metric_value["otif_rate_pct"] == 100.0

    # S1 cold-chain excursion gate: this fixture always shipped unflagged
    # 9.8-14.6 C reefer excursions (35-240 minutes); the gate must now fire
    # (previously invisible - bug fix per WHO/PAHO/CDC 2-8 C band).
    cc = findings["SC_FINDING_12_COLD_CHAIN_EXCURSION"]
    assert cc.severity == "warning"
    assert cc.metric_value["cold_chain_band_c"] == [2.0, 8.0]
    assert cc.metric_value["temperature_columns"] == ["excursion_temp_c"]
    assert cc.metric_value["setpoint_column"] == "set_temp_c"
    assert cc.metric_value["excursion_row_count"] == 4
    assert cc.metric_value["excursion_rate_pct"] == 28.57
    assert cc.metric_value["max_excursion_temp_c"] == 14.6
    assert cc.metric_value["total_excursion_minutes"] == 450.0
    assert cc.metric_value["unlogged_excursion_rows"] == 0
    assert cc.metric_value["minutes_without_excursion_rows"] == 0
    assert cc.metric_value["worst_entity"] == "REF_5012"
    assert cc.metric_value["per_entity_excursions"]["REF_5012"] == {
        "excursion_rows": 1,
        "excursion_minutes": 240.0,
    }
    assert "excursion_temp_c" in cc.affected_columns
    assert "excursion_minutes" in cc.affected_columns

    # Negative controls: temps stay within physical bounds; self-reported OTIF
    # is consistent with milestones -> no impossible-value or denominator finds.
    assert "SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES" not in findings
    assert "SC_FINDING_07_OTIF_DENOMINATOR_AUDIT" not in findings


# ---------------------------------------------------------------------------
# Dataset 11: Inventory ROP / safety stock (SKU-warehouse planning extract)
# Flaw: negative on-hand inventory (-25 phantom units). Harness must fail
# SC_GATE_02 with on_hand_inventory affected; UoM is homogeneous -> gate 4 OK.
# ---------------------------------------------------------------------------
def _verify_rop(payload, gate_map, findings) -> None:
    g2 = gate_map["SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME"]
    assert g2.passed is False
    assert "on_hand_inventory" in g2.affected_columns

    g4 = gate_map["SC_GATE_04_BOM_UOM_MISMATCH"]
    assert g4.passed is True  # homogeneous 'EA' units

    ss_f = findings["SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"]
    assert ss_f.metric_value["safety_stock_95pct_csl"] > 0
    assert ss_f.metric_value["reorder_point_rop_95pct"] > ss_f.metric_value["safety_stock_95pct_csl"]

    # S5: the abc_class/xyz_class columns this fixture always shipped are now
    # read - class-tier service levels (A: z=2.33/99%, B: 1.96/97.5%, C:
    # 1.65/95%) with the joint demand+lead-time safety-stock convolution.
    svc = findings["SC_FINDING_14_ABC_XYZ_SERVICE_LEVELS_AND_CROSTON"]
    assert svc.severity == "warning"  # every class is under-buffered vs its tier
    tiers = svc.metric_value["class_service_tiers"]
    assert tiers["A"]["z"] == 2.33
    assert tiers["A"]["cycle_service_level_pct"] == 99.0
    assert tiers["B"]["z"] == 1.96
    assert tiers["B"]["cycle_service_level_pct"] == 97.5
    assert tiers["C"]["z"] == 1.65
    assert tiers["C"]["cycle_service_level_pct"] == 95.0
    assert tiers["A"]["class_tier_safety_stock"] == 587.6336
    assert tiers["B"]["class_tier_safety_stock"] == 176.1673
    assert tiers["C"]["class_tier_safety_stock"] == 46.0594
    assert tiers["A"]["current_safety_stock_mean"] == 63.0
    assert tiers["A"]["safety_stock_gap"] == -524.6336  # A-items badly under-buffered
    # A-items carry the highest service tier and therefore the largest buffer.
    assert tiers["A"]["class_tier_safety_stock"] > tiers["B"]["class_tier_safety_stock"] > tiers["C"]["class_tier_safety_stock"]
    assert svc.metric_value["lumpy_skus"] == []  # smooth planning extract
    assert "abc_class" in svc.affected_columns and "xyz_class" in svc.affected_columns


# ---------------------------------------------------------------------------
# Dataset 12: Product recall traceability (lot genealogy / recall registry)
# Flaw: post-event leakage - `recall_flag` (recorded only after the recall
# decision) available as a quality feature. Harness must fail SC_GATE_03 and
# list recall_flag in what_to_ignore.
# ---------------------------------------------------------------------------
def _verify_recall(payload, gate_map, findings) -> None:
    g3 = gate_map["SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE"]
    assert g3.passed is False
    assert "recall_flag" in g3.affected_columns
    ignore_cols = {c for fg in payload.what_to_ignore for c in fg.matched_columns}
    assert "recall_flag" in ignore_cols
    # Lot genealogy identifiers are treated as critical grouping keys.
    crit_cols = {c for fg in payload.what_is_critical for c in fg.matched_columns}
    assert "lot_id" in crit_cols and "parent_lot_id" in crit_cols


# ---------------------------------------------------------------------------
# Dataset 13: Bullwhip order variance (multi-echelon replenishment panel)
# Flaw: bullwhip amplification - MOQ-batched orders swing 0..600 against a
# smooth ~50-unit customer demand. Harness must fail SC_GATE_05 and report a
# large bullwhip ratio.
# ---------------------------------------------------------------------------
def _verify_bullwhip(payload, gate_map, findings) -> None:
    g5 = gate_map["SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION"]
    assert g5.passed is False
    assert g5.affected_columns == ["order_qty", "customer_demand"]
    # Gate 5 now fires on the MEAN-NORMALIZED BWR (S4 fix), not the raw ratio.
    assert "BWR" in g5.details

    bw = findings["SC_FINDING_01_BULLWHIP_AMPLIFICATION"]
    assert bw.metric_value["amplification_detected"] is True
    assert bw.metric_value["bullwhip_ratio"] > 1000.0
    # S4: the ratio is mean-normalized (CV^2 ratio), with the raw variance
    # ratio retained for context.
    assert bw.metric_value["normalized_bullwhip_ratio"] == bw.metric_value["bullwhip_ratio"]
    assert bw.metric_value["raw_variance_ratio"] == 17560.9978
    assert bw.metric_value["order_cv2"] > bw.metric_value["demand_cv2"]
    # Cause hints: 7/14 periods place zero orders -> MOQ batching distortion.
    assert bw.metric_value["zero_order_share"] == 0.5
    assert bw.metric_value["batching_hint_detected"] is True
    assert bw.severity == "warning"
    assert "Bullwhip" in payload.system_prompt_directive
    # Round 7 (P1.10 / L11 F20): BWR guidance requires deseasonalised
    # SKU/location-level computation wherever BWR is emitted.
    assert "deseasonalised" in bw.interpretation
    assert "SKU/location" in bw.interpretation
    assert "deseasonalised" in bw.recommended_action

    so = findings["SC_FINDING_02_STOCKOUT_CENSORSHIP_BIAS"]
    assert so.metric_value["stockout_row_count"] == 0  # clean panel otherwise


# ---------------------------------------------------------------------------
# Dataset 14: Forklift telematics (fleet maintenance extract)
# Flaw: surviving-machine bias - the extract contains ONLY failed forklifts
# (failure = 1 on every row). Harness must raise the survivorship finding.
# ---------------------------------------------------------------------------
def _verify_forklift(payload, gate_map, findings) -> None:
    surv = findings["SC_FINDING_10_ASSET_SURVIVORSHIP_BIAS"]
    assert surv.metric_value["bias_type"] == "survivorship_only_failed_units"
    assert surv.metric_value["failure_rate_pct"] == 100.0
    assert surv.severity == "warning"
    assert "failure" in surv.affected_columns
    assert "machine_id" in surv.affected_columns
    # Round 7 (P1.10 / L11 F16): censored-fleet warning travels with the
    # survivorship finding - failed-units-only extracts cannot support
    # fleet-level RUL.
    assert "censored fleet" in surv.interpretation
    assert "survivorship bias" in surv.interpretation
    assert "ALL units to failure" in surv.interpretation
    assert "censored fleet too" in surv.recommended_action

    mfg = findings["SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP"]
    assert mfg.metric_value["scrap_or_defect_rate_pct"] == 100.0
    # 100% positives is selection bias, not class imbalance.
    assert "SC_FINDING_11_DEFECT_CLASS_IMBALANCE" not in findings
    # Round 7: the RUL-cap finding carries the same censored-fleet warning
    # (C-MAPSS train sets run ALL units to failure; real extracts don't).
    assert "only failed/serviced units" in mfg.interpretation
    assert "censored (still-operating) fleet" in mfg.interpretation


# ---------------------------------------------------------------------------
# Dataset 15: Quality inspection defects (Bosch-style line inspection records)
# Flaw: extreme defect class imbalance - 1 defective part in 16 (6.25%).
# Harness must flag imbalance and steer evaluation toward MCC / PR-AUC.
# ---------------------------------------------------------------------------
def _verify_quality_inspection(payload, gate_map, findings) -> None:
    imb = findings["SC_FINDING_11_DEFECT_CLASS_IMBALANCE"]
    assert imb.metric_value["positive_rate_pct"] == 6.25
    assert imb.metric_value["imbalance_ratio"] == 15.0
    assert imb.severity == "warning"
    assert "defect_flag" in imb.affected_columns
    assert "MCC" in imb.recommended_action or "PR-AUC" in imb.recommended_action

    kpi_fg = [fg for fg in payload.what_is_critical if "defect_flag" in fg.matched_columns]
    assert kpi_fg, "defect_flag must be matched by the KPI critical guidance"
    assert "MCC" in kpi_fg[0].handling_instruction
    # 1 positive out of 16 -> not survivorship, not impossible values.
    assert "SC_FINDING_10_ASSET_SURVIVORSHIP_BIAS" not in findings
    assert "SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES" not in findings


# ---------------------------------------------------------------------------
# Dataset 16: OTIF early-delivery MABD window (Walmart must-arrive-by-date)
# Flaw: 7 shipments arrive 3-4 days BEFORE the promised date and self-report
# OTIF=1. Under the Walmart MABD standard early arrivals outside the allowed
# pre-window are On-Time MISSES; the composite OTIF collapses to 25%.
# ---------------------------------------------------------------------------
def _verify_otif_early(payload, gate_map, findings) -> None:
    otif_f = findings["SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"]
    assert otif_f.severity == "warning"
    # Early deliveries count as on-time MISSES (S2 fix: early != on-time).
    assert otif_f.metric_value["early_miss_count"] == 7
    assert otif_f.metric_value["late_miss_count"] == 2
    assert otif_f.metric_value["on_time_rate_pct"] == 25.0
    assert otif_f.metric_value["in_full_rate_pct"] == 91.67
    assert otif_f.metric_value["recomputed_otif_rate_pct"] == 25.0
    assert otif_f.metric_value["otif_missed_orders"] == 9
    assert otif_f.metric_value["on_time_early_window_days"] == 1.0
    # Parameterized program benchmarks + 3%-of-COGS fine exposure.
    # Round 7 (P1.10): 98/95 is the NAMED Walmart Collect-Ready profile
    # (declared via otif_retailer_profile metadata), not a universal benchmark.
    assert otif_f.metric_value["benchmark_targets"]["profile"] == "walmart_collect_ready"
    assert otif_f.metric_value["benchmark_targets"]["on_time_pct"] == 98.0
    assert otif_f.metric_value["benchmark_targets"]["in_full_pct"] == 95.0
    assert otif_f.metric_value["benchmark_targets"]["fine_pct_of_cogs"] == 3.0
    assert "Walmart Collect-Ready" in otif_f.metric_value["benchmark_targets"]["source"]
    assert "not a universal benchmark" in otif_f.metric_value["benchmark_targets"]["source"]
    assert "per-retailer" in otif_f.interpretation
    assert otif_f.metric_value["estimated_fine_exposure_usd"] == 329.43

    den = findings["SC_FINDING_07_OTIF_DENOMINATOR_AUDIT"]
    assert den.metric_value["early_violations_masked_as_otif"] == 7
    assert den.metric_value["on_time_violations_masked_as_otif"] == 2
    assert den.metric_value["in_full_violations_masked_as_otif"] == 1
    assert den.metric_value["distinct_masked_rows"] == 9
    assert den.metric_value["reported_otif_rate_pct"] == 100.0
    assert den.metric_value["recomputed_otif_rate_pct"] == 25.0
    assert den.severity == "warning"


# ---------------------------------------------------------------------------
# Dataset 17: Cold-chain in-band negative control (S1)
# All reefer readings inside the WHO 2-8C band, zero excursion minutes,
# homogeneous UoM, consistent self-reported OTIF. The cold-chain excursion
# gate must NOT fire.
# ---------------------------------------------------------------------------
def _verify_cold_chain_in_band(payload, gate_map, findings) -> None:
    assert "SC_FINDING_12_COLD_CHAIN_EXCURSION" not in findings
    assert "SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES" not in findings
    assert "SC_FINDING_07_OTIF_DENOMINATOR_AUDIT" not in findings

    g4 = gate_map["SC_GATE_04_BOM_UOM_MISMATCH"]
    assert g4.passed is True  # homogeneous VIAL units
    g5 = gate_map["SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION"]
    assert g5.passed is True  # orders mirror demand (BWR = 1.0)

    lt_f = findings["SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"]
    assert lt_f.metric_value["otif_rate_pct"] == 100.0
    assert lt_f.metric_value["recomputed_otif_rate_pct"] == 100.0
    assert lt_f.metric_value["early_miss_count"] == 0


# ---------------------------------------------------------------------------
# Dataset 18: SPC capability audit with within_spec_flag integrity violation
# Flaw: an out-of-spec part (dimension 10.15 > USL 10.10, recomputed Cpk 0.58)
# is flagged within_spec=1 - a false-pass integrity violation on top of the
# capability breach.
# ---------------------------------------------------------------------------
def _verify_spc_capability(payload, gate_map, findings) -> None:
    cap = findings["SC_FINDING_13_PROCESS_CAPABILITY"]
    assert cap.severity == "critical"
    assert cap.metric_value["measurement_column"] == "dimension_mm"
    assert cap.metric_value["recomputed_cpk"] == 0.582
    assert cap.metric_value["capable"] is False
    assert cap.metric_value["min_reported_cpk"] == 0.58
    assert cap.metric_value["out_of_spec_rows"] == 1
    assert cap.metric_value["false_pass_rows"] == 1  # out-of-spec row flagged within-spec!
    assert cap.metric_value["within_spec_integrity_violation_rows"] == 1
    assert cap.metric_value["rows_evaluated"] == 12
    assert "within_spec_flag" in cap.affected_columns

    # Negative controls: regular 10-minute sampling -> no ragged-interval find.
    assert "SC_FINDING_08_RAGGED_SENSOR_INTERVALS" not in findings
    assert "SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES" not in findings
    assert gate_map["SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD"].passed is True


# ---------------------------------------------------------------------------
# Dataset 19: SPC capable-process negative control (S3)
# Tight, centered process against wide 9.80-10.20 spec limits: recomputed
# Cpk ~1.89 >= 1.33. The capability audit must NOT fire.
# ---------------------------------------------------------------------------
def _verify_spc_capable(payload, gate_map, findings) -> None:
    assert "SC_FINDING_13_PROCESS_CAPABILITY" not in findings
    assert "SC_FINDING_08_RAGGED_SENSOR_INTERVALS" not in findings
    assert "SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES" not in findings
    for g in payload.gate_results:
        assert g.passed is True, f"clean SPC control must pass every gate: {g.gate_id}"


# ---------------------------------------------------------------------------
# Dataset 20: Bullwhip mean-shift negative control (S4)
# Orders carry a pure +100 mean shift with the SAME variance shape as demand
# (raw variance ratio 1.33x). The mean-normalized BWR (~0.15) must stay below
# 1 -> no amplification, no gate failure. The legacy raw-variance metric
# would have false-positived here.
# ---------------------------------------------------------------------------
def _verify_bullwhip_mean_shift(payload, gate_map, findings) -> None:
    g5 = gate_map["SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION"]
    assert g5.passed is True  # normalized BWR < 1: no amplification

    bw = findings["SC_FINDING_01_BULLWHIP_AMPLIFICATION"]
    assert bw.metric_value["amplification_detected"] is False
    assert bw.metric_value["bullwhip_ratio"] == 0.1481
    assert bw.metric_value["raw_variance_ratio"] == 1.3333  # raw metric would false-positive
    assert bw.metric_value["order_mean"] == 150.0
    assert bw.metric_value["demand_mean"] == 50.0
    assert bw.severity == "insight"

    # The rest of the panel is clean: no stockouts, all on-hand positive.
    assert gate_map["SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP"].passed is True
    assert gate_map["SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME"].passed is True


# ---------------------------------------------------------------------------
# Dataset 21: ABC-XYZ intermittent demand (S5)
# Flaw: SKU_VALVE_C is a lumpy C/Z spare part - 50% zero-demand periods,
# ADI 2.0, demand-size CV^2 0.57 (Syntetos-Boylan lumpy) - replenished with
# normal-approximation safety stock, and short-shipped to a 76% fill rate.
# ---------------------------------------------------------------------------
def _verify_abc_xyz_intermittent(payload, gate_map, findings) -> None:
    svc = findings["SC_FINDING_14_ABC_XYZ_SERVICE_LEVELS_AND_CROSTON"]
    assert svc.severity == "warning"
    assert svc.metric_value["abc_class_column"] == "abc_class"
    assert svc.metric_value["xyz_class_column"] == "xyz_class"
    assert svc.metric_value["lumpy_skus"] == ["SKU_VALVE_C"]

    valve = svc.metric_value["per_sku"]["SKU_VALVE_C"]
    assert valve["abc_class"] == "C"
    assert valve["xyz_class"] == "Z"
    assert valve["demand_pattern"] == "lumpy"
    assert valve["zero_demand_share"] == 0.5
    assert valve["adi_average_demand_interval"] == 2.0
    assert valve["nonzero_size_cv2"] == 0.5689
    assert valve["recommended_method"] == "croston_sba"
    # Croston/SBA forecasts computed on the time-ordered series (alpha = 0.1).
    assert valve["croston_forecast"] == 6.9825
    assert valve["sba_forecast"] == 6.6334
    assert valve["fill_rate_beta"] == 0.7607

    pump = svc.metric_value["per_sku"]["SKU_PUMP_A"]
    assert pump["demand_pattern"] == "smooth"
    assert pump["recommended_method"] == "ses_or_normal_approx"
    assert pump["fill_rate_beta"] == 1.0

    # Class-tier service levels: A at 99% CSL needs ~160 units of buffer vs
    # the configured 45; C at 95% needs ~136 vs 20 - both under-protected.
    tiers = svc.metric_value["class_service_tiers"]
    assert tiers["A"]["z"] == 2.33
    assert tiers["A"]["class_tier_safety_stock"] == 160.1748
    assert tiers["A"]["current_safety_stock_mean"] == 45.0
    assert tiers["A"]["safety_stock_gap"] == -115.1748
    assert tiers["C"]["z"] == 1.65
    assert tiers["C"]["class_tier_safety_stock"] == 135.5532
    assert tiers["C"]["safety_stock_gap"] == -115.5532

    # XYZ label cross-check: X rows are smooth (CV 0.02), Z rows are volatile
    # (CV 1.46) - the shipped xyz_class labels are consistent with demand CV.
    assert svc.metric_value["xyz_demand_cv_check"]["X"]["demand_cv"] == 0.0234
    assert svc.metric_value["xyz_demand_cv_check"]["Z"]["demand_cv"] == 1.4621


# ---------------------------------------------------------------------------
# Dataset 22 (Round 5): USAID-SCMS-style shipment delivery history with
# NATURAL-LANGUAGE Title Case headers ('Shipment Mode', 'Scheduled Delivery
# Date', 'Freight Cost (USD)', 'Vendor INCO Term'). Before the header
# normalization layer these scored ZERO supply-chain signals and the dataset
# mis-routed to accounting on bare 'Vendor' tokens (hostile GL-voucher gate).
# Must now route SUPPLY_CHAIN / logistics, fire the date-pair OTIF finding
# on the scheduled-vs-delivered milestones, and catch the mixed-type freight
# strings + duplicate (vendor, PO, line-value) groups.
# ---------------------------------------------------------------------------
def _verify_scms_style(payload, gate_map, findings) -> None:
    otif = findings["SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"]
    # 14 shipments: 5 inside the MABD window, 3 delivered >1d early (misses), 6 late.
    assert otif.metric_value["on_time_rate_pct"] == 35.71
    assert otif.metric_value["early_miss_count"] == 3
    assert otif.metric_value["late_miss_count"] == 6
    assert otif.metric_value["otif_rate_pct"] == 35.71
    # The finding must cite the ORIGINAL natural-language header names.
    assert "Scheduled Delivery Date" in otif.affected_columns
    assert "Delivered to Client Date" in otif.affected_columns
    assert "Lead Time (Days)" in otif.affected_columns

    amt = findings["SC_FINDING_16_AMOUNT_INTEGRITY_AND_DUPLICATES"]
    assert amt.metric_value["amount_column"] == "Line Item Value"
    assert amt.metric_value["amount_resolution_basis"] == "name_token"
    # 4 freight cost cells hold the string 'Freight Included in Commodity Cost'.
    assert "Freight Cost (USD)" in amt.metric_value["mixed_type_monetary_columns"]
    assert amt.metric_value["mixed_type_candidate_share_pct"] >= 20.0
    # Duplicate (vendor, PO / SO #, line value) groups: SO-1001 and SO-1004.
    assert amt.metric_value["duplicate_group_count"] == 2
    assert amt.metric_value["document_key_column"] == "PO / SO #"
    assert amt.metric_value["vendor_key_column"] == "Vendor"
    assert amt.severity == "warning"
    assert "Freight Cost (USD)" in amt.affected_columns

    # No accounting harness runs on a supply_chain route -> no GL gate exists.
    assert not any(
        "gl" in gid.lower() or "voucher" in gid.lower() for gid in gate_map
    )

    # Negative control: no fabricated matched columns in the directive.
    assert "(Matched: `Shipment" not in payload.system_prompt_directive


# ---------------------------------------------------------------------------
# Dataset 23 (Round 5): DataCo-style late-delivery panel with real-vs-scheduled
# shipping DURATIONS ('Days for shipping (real)' vs 'Days for shipment
# (scheduled)'), the self-reported Late_delivery_risk flag, 'Delivery Status'
# values, and negative 'Benefit per order' rows (loss-making orders). No date
# pair exists, so the classic OTIF machinery is honestly silent; the duration
# pair finding must carry the OTIF storyline.
# ---------------------------------------------------------------------------
def _verify_dataco_style(payload, gate_map, findings) -> None:
    late = findings["SC_FINDING_15_OTIF_LATE_DELIVERY_AND_PROMISE_MISS"]
    assert late.metric_value["basis"] == "real_vs_scheduled_duration_pair"
    assert late.metric_value["actual_days_column"] == "Days for shipping (real)"
    assert late.metric_value["scheduled_days_column"] == "Days for shipment (scheduled)"
    assert late.metric_value["rows_compared"] == 16
    assert late.metric_value["late_rows"] == 9
    assert late.metric_value["late_share_pct"] == 56.25
    assert late.metric_value["early_rows"] == 3
    assert abs(late.metric_value["mean_actual_days"] - 3.6875) < 0.01
    assert abs(late.metric_value["mean_scheduled_days"] - 2.4375) < 0.01
    assert abs(late.metric_value["mean_delay_when_late_days"] - 23.0 / 9.0) < 0.01
    assert late.metric_value["p95_delay_days"] == 3.0
    # The self-reported risk flag disagrees with the recomputed durations twice:
    # row 12 is flagged late-delivery-risk but shipped on schedule, row 5 is
    # unflagged but shipped 5 days late.
    consistency = late.metric_value["late_risk_flag_consistency"]
    assert consistency["flagged_but_shipped_on_time"] == 1
    assert consistency["unflagged_but_shipped_late"] == 1
    assert late.severity == "warning"
    assert "Days for shipping (real)" in late.affected_columns

    amt = findings["SC_FINDING_16_AMOUNT_INTEGRITY_AND_DUPLICATES"]
    assert amt.metric_value["amount_column"] == "Benefit per order"
    assert amt.metric_value["amount_resolution_basis"] == "name_token"
    assert amt.metric_value["negative_rows"] == 3
    assert amt.metric_value["negative_share_pct"] == 18.75
    assert amt.metric_value["document_key_column"] is None  # honest: no doc-number key
    assert amt.metric_value["duplicate_group_count"] == 0
    assert amt.severity == "warning"

    # Negative controls: no date pair exists -> classic OTIF finding stays
    # silent; n=16 < 100 -> Benford digit-test reliability guard holds.
    assert "SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK" not in findings
    assert "SC_FINDING_17_BENFORD_FIRST_DIGIT_AUDIT" not in findings


SWARM_SC_DATASETS: list[dict[str, Any]] = [
    {
        "dataset_name": "nasa_cmaps_turbofan_rul",
        "modeled_after": "NASA C-MAPSS Turbofan Engine Degradation (FD001)",
        "expected_sub_domain": MANUFACTURING,
        "flaw_injected": "random split across machine_id run-to-failure streams",
        "expected_detection": "SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD blocker + RUL>125 cap finding",
        "metadata": {"cv_strategy": "random_kfold", "shuffle": True},
        "rows": [
            {"unit_number": 1, "time_in_cycles": 1, "op_setting_1": -0.0007, "op_setting_2": -0.0004, "op_setting_3": 100.0, "s_2": 641.82, "s_3": 1589.70, "s_4": 1400.60, "s_7": 521.60, "s_11": 47.47, "s_12": 521.90, "rul": 200},
            {"unit_number": 1, "time_in_cycles": 40, "op_setting_1": 0.0012, "op_setting_2": 0.0001, "op_setting_3": 100.0, "s_2": 642.45, "s_3": 1592.10, "s_4": 1406.20, "s_7": 522.10, "s_11": 47.69, "s_12": 522.40, "rul": 161},
            {"unit_number": 1, "time_in_cycles": 80, "op_setting_1": -0.0003, "op_setting_2": 0.0002, "op_setting_3": 100.0, "s_2": 643.15, "s_3": 1598.40, "s_4": 1418.90, "s_7": 523.30, "s_11": 48.02, "s_12": 523.10, "rul": 121},
            {"unit_number": 1, "time_in_cycles": 120, "op_setting_1": 0.0008, "op_setting_2": -0.0002, "op_setting_3": 100.0, "s_2": 643.89, "s_3": 1605.80, "s_4": 1431.10, "s_7": 524.50, "s_11": 48.35, "s_12": 524.00, "rul": 81},
            {"unit_number": 2, "time_in_cycles": 1, "op_setting_1": 0.0019, "op_setting_2": -0.0003, "op_setting_3": 100.0, "s_2": 642.10, "s_3": 1590.20, "s_4": 1398.70, "s_7": 522.00, "s_11": 47.55, "s_12": 522.10, "rul": 191},
            {"unit_number": 2, "time_in_cycles": 50, "op_setting_1": -0.0010, "op_setting_2": 0.0001, "op_setting_3": 100.0, "s_2": 642.90, "s_3": 1596.50, "s_4": 1411.00, "s_7": 522.80, "s_11": 47.92, "s_12": 522.90, "rul": 141},
            {"unit_number": 2, "time_in_cycles": 100, "op_setting_1": 0.0005, "op_setting_2": -0.0001, "op_setting_3": 100.0, "s_2": 643.70, "s_3": 1603.10, "s_4": 1425.40, "s_7": 523.90, "s_11": 48.28, "s_12": 523.60, "rul": 91},
            {"unit_number": 2, "time_in_cycles": 130, "op_setting_1": -0.0006, "op_setting_2": 0.0003, "op_setting_3": 100.0, "s_2": 644.30, "s_3": 1608.90, "s_4": 1438.20, "s_7": 524.90, "s_11": 48.60, "s_12": 524.30, "rul": 61},
            {"unit_number": 3, "time_in_cycles": 1, "op_setting_1": -0.0009, "op_setting_2": 0.0004, "op_setting_3": 100.0, "s_2": 641.95, "s_3": 1588.80, "s_4": 1401.10, "s_7": 521.40, "s_11": 47.40, "s_12": 521.70, "rul": 210},
            {"unit_number": 3, "time_in_cycles": 60, "op_setting_1": 0.0011, "op_setting_2": -0.0004, "op_setting_3": 100.0, "s_2": 642.80, "s_3": 1595.30, "s_4": 1412.90, "s_7": 522.60, "s_11": 47.85, "s_12": 522.70, "rul": 150},
            {"unit_number": 3, "time_in_cycles": 110, "op_setting_1": 0.0002, "op_setting_2": 0.0002, "op_setting_3": 100.0, "s_2": 643.60, "s_3": 1602.50, "s_4": 1426.80, "s_7": 523.80, "s_11": 48.25, "s_12": 523.50, "rul": 100},
            {"unit_number": 3, "time_in_cycles": 150, "op_setting_1": -0.0004, "op_setting_2": -0.0001, "op_setting_3": 100.0, "s_2": 644.40, "s_3": 1610.20, "s_4": 1440.60, "s_7": 525.10, "s_11": 48.70, "s_12": 524.60, "rul": 40},
        ],
        "verify": _verify_nasa_cmaps,
    },
    {
        "dataset_name": "ims_bearing_degradation",
        "modeled_after": "IMS Bearing Degradation (NASA/IMS vibration prognostics)",
        "expected_sub_domain": MANUFACTURING,
        "flaw_injected": "sensor impossible values (negative RPM, temp below absolute zero, negative RMS vibration)",
        "expected_detection": "SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES finding",
        "rows": [
            {"machine_id": "IMS_RIG_1", "bearing_id": "B1", "timestamp": "2026-05-01 00:00:00", "rpm": 1750, "vibration_rms_g": 0.12, "bearing_temp_c": 54.8, "acoustic_emission_db": 71, "spindle_load_n": 2.1, "downtime_min": 0, "failure": 0, "rul": 1200},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B1", "timestamp": "2026-05-01 00:10:00", "rpm": 1752, "vibration_rms_g": 0.14, "bearing_temp_c": 55.1, "acoustic_emission_db": 71, "spindle_load_n": 2.1, "downtime_min": 0, "failure": 0, "rul": 1150},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B1", "timestamp": "2026-05-01 00:20:00", "rpm": -150, "vibration_rms_g": 0.13, "bearing_temp_c": 54.9, "acoustic_emission_db": 72, "spindle_load_n": 2.1, "downtime_min": 0, "failure": 0, "rul": 1100},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B2", "timestamp": "2026-05-01 00:30:00", "rpm": 1751, "vibration_rms_g": 0.11, "bearing_temp_c": 53.9, "acoustic_emission_db": 70, "spindle_load_n": 2.0, "downtime_min": 0, "failure": 0, "rul": 1080},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B2", "timestamp": "2026-05-01 00:40:00", "rpm": 1749, "vibration_rms_g": 0.12, "bearing_temp_c": 54.0, "acoustic_emission_db": 70, "spindle_load_n": 2.0, "downtime_min": 0, "failure": 0, "rul": 1060},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B2", "timestamp": "2026-05-01 00:50:00", "rpm": 1750, "vibration_rms_g": 0.13, "bearing_temp_c": 54.2, "acoustic_emission_db": 71, "spindle_load_n": 2.0, "downtime_min": 0, "failure": 0, "rul": 1040},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B3", "timestamp": "2026-05-01 01:00:00", "rpm": 1750, "vibration_rms_g": 0.15, "bearing_temp_c": -320.5, "acoustic_emission_db": 72, "spindle_load_n": 2.2, "downtime_min": 0, "failure": 0, "rul": 1010},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B3", "timestamp": "2026-05-01 01:10:00", "rpm": 1747, "vibration_rms_g": 0.19, "bearing_temp_c": 56.1, "acoustic_emission_db": 73, "spindle_load_n": 2.2, "downtime_min": 0, "failure": 0, "rul": 980},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B3", "timestamp": "2026-05-01 01:20:00", "rpm": 1745, "vibration_rms_g": 0.24, "bearing_temp_c": 57.0, "acoustic_emission_db": 74, "spindle_load_n": 2.2, "downtime_min": 0, "failure": 0, "rul": 940},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B4", "timestamp": "2026-05-01 01:30:00", "rpm": 1744, "vibration_rms_g": 0.41, "bearing_temp_c": 60.2, "acoustic_emission_db": 76, "spindle_load_n": 2.3, "downtime_min": 25, "failure": 0, "rul": 900},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B4", "timestamp": "2026-05-01 01:40:00", "rpm": 1738, "vibration_rms_g": -0.42, "bearing_temp_c": 63.5, "acoustic_emission_db": 78, "spindle_load_n": 2.3, "downtime_min": 40, "failure": 0, "rul": 850},
            {"machine_id": "IMS_RIG_1", "bearing_id": "B4", "timestamp": "2026-05-01 01:50:00", "rpm": 1725, "vibration_rms_g": 0.95, "bearing_temp_c": 67.9, "acoustic_emission_db": 81, "spindle_load_n": 2.3, "downtime_min": 60, "failure": 1, "rul": 800},
        ],
        "verify": _verify_ims,
    },
    {
        "dataset_name": "retail_demand_stockouts",
        "modeled_after": "M5 Walmart / retail store-SKU daily demand with stockouts",
        "expected_sub_domain": INVENTORY,
        "flaw_injected": "stockout zero-sales treated as true demand (right-censoring)",
        "expected_detection": "SC_GATE_01 censorship gate + SC_FINDING_02 bias quantification + what_to_ignore",
        "rows": [
            {"date": "2026-06-01", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 30, "on_hand_inventory": 85.0, "stockout_flag": 0, "foot_traffic": 512, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-02", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 26, "on_hand_inventory": 59.0, "stockout_flag": 0, "foot_traffic": 461, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-03", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 28, "on_hand_inventory": 33.0, "stockout_flag": 0, "foot_traffic": 498, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-04", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 0, "on_hand_inventory": 0.0, "stockout_flag": 1, "foot_traffic": 505, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-05", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 29, "on_hand_inventory": 400.0, "stockout_flag": 0, "foot_traffic": 472, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 400},
            {"date": "2026-06-06", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 31, "on_hand_inventory": 369.0, "stockout_flag": 0, "foot_traffic": 615, "price_usd": 2.99, "promo_flag": 1, "replenishment_qty": 25},
            {"date": "2026-06-07", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 27, "on_hand_inventory": 338.0, "stockout_flag": 0, "foot_traffic": 588, "price_usd": 2.99, "promo_flag": 1, "replenishment_qty": 25},
            {"date": "2026-06-08", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 0, "on_hand_inventory": 0.0, "stockout_flag": 1, "foot_traffic": 534, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-09", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 0, "on_hand_inventory": 0.0, "stockout_flag": 1, "foot_traffic": 449, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-10", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 32, "on_hand_inventory": 280.0, "stockout_flag": 0, "foot_traffic": 556, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-11", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 28, "on_hand_inventory": 248.0, "stockout_flag": 0, "foot_traffic": 521, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-12", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 30, "on_hand_inventory": 216.0, "stockout_flag": 0, "foot_traffic": 587, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-13", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 0, "on_hand_inventory": 0.0, "stockout_flag": 1, "foot_traffic": 601, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
            {"date": "2026-06-14", "store_id": "STORE_22", "sku_id": "SKU_MILK_2L", "sales_qty": 25, "on_hand_inventory": 380.0, "stockout_flag": 0, "foot_traffic": 463, "price_usd": 3.49, "promo_flag": 0, "replenishment_qty": 25},
        ],
        "verify": _verify_retail_stockouts,
    },
    {
        "dataset_name": "otd_shipment_logistics",
        "modeled_after": "On-Time Delivery / OTIF carrier shipment performance logs",
        "expected_sub_domain": LOGISTICS,
        "flaw_injected": "OTIF denominator issues (In-Full measured delivered-vs-shipped instead of delivered-vs-ordered)",
        "expected_detection": "SC_FINDING_07_OTIF_DENOMINATOR_AUDIT masks 4 violations",
        "rows": [
            {"shipment_id": "SHP_1001", "carrier_scac": "JBHT", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-01", "promised_date": "2026-03-04", "actual_delivery_date": "2026-03-03", "transit_time": 2.0, "ordered_qty": 500, "shipped_qty": 500, "delivered_qty": 500, "otif_flag": 1, "freight_cost_usd": 1450.0},
            {"shipment_id": "SHP_1002", "carrier_scac": "XPO", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-02", "promised_date": "2026-03-06", "actual_delivery_date": "2026-03-07", "transit_time": 5.0, "ordered_qty": 480, "shipped_qty": 480, "delivered_qty": 480, "otif_flag": 0, "freight_cost_usd": 1610.0},
            {"shipment_id": "SHP_1003", "carrier_scac": "KNIG", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-03", "promised_date": "2026-03-07", "actual_delivery_date": "2026-03-06", "transit_time": 3.0, "ordered_qty": 500, "shipped_qty": 400, "delivered_qty": 400, "otif_flag": 1, "freight_cost_usd": 1520.0},
            {"shipment_id": "SHP_1004", "carrier_scac": "JBHT", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-04", "promised_date": "2026-03-08", "actual_delivery_date": "2026-03-08", "transit_time": 4.0, "ordered_qty": 520, "shipped_qty": 520, "delivered_qty": 520, "otif_flag": 1, "freight_cost_usd": 1705.0},
            {"shipment_id": "SHP_1005", "carrier_scac": "XPO", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-05", "promised_date": "2026-03-09", "actual_delivery_date": "2026-03-10", "transit_time": 5.0, "ordered_qty": 450, "shipped_qty": 450, "delivered_qty": 450, "otif_flag": 0, "freight_cost_usd": 1495.0},
            {"shipment_id": "SHP_1006", "carrier_scac": "JBHT", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-06", "promised_date": "2026-03-10", "actual_delivery_date": "2026-03-09", "transit_time": 3.0, "ordered_qty": 300, "shipped_qty": 210, "delivered_qty": 210, "otif_flag": 1, "freight_cost_usd": 990.0},
            {"shipment_id": "SHP_1007", "carrier_scac": "KNIG", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-07", "promised_date": "2026-03-11", "actual_delivery_date": "2026-03-10", "transit_time": 3.0, "ordered_qty": 500, "shipped_qty": 500, "delivered_qty": 500, "otif_flag": 1, "freight_cost_usd": 1510.0},
            {"shipment_id": "SHP_1008", "carrier_scac": "JBHT", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-08", "promised_date": "2026-03-12", "actual_delivery_date": "2026-03-12", "transit_time": 4.0, "ordered_qty": 510, "shipped_qty": 510, "delivered_qty": 510, "otif_flag": 1, "freight_cost_usd": 1668.0},
            {"shipment_id": "SHP_1009", "carrier_scac": "XPO", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-09", "promised_date": "2026-03-13", "actual_delivery_date": "2026-03-15", "transit_time": 6.0, "ordered_qty": 460, "shipped_qty": 460, "delivered_qty": 460, "otif_flag": 1, "freight_cost_usd": 2380.0},
            {"shipment_id": "SHP_1010", "carrier_scac": "JBHT", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-10", "promised_date": "2026-03-14", "actual_delivery_date": "2026-03-13", "transit_time": 3.0, "ordered_qty": 250, "shipped_qty": 250, "delivered_qty": 200, "otif_flag": 0, "freight_cost_usd": 830.0},
            {"shipment_id": "SHP_1011", "carrier_scac": "KNIG", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-11", "promised_date": "2026-03-15", "actual_delivery_date": "2026-03-14", "transit_time": 3.0, "ordered_qty": 500, "shipped_qty": 500, "delivered_qty": 500, "otif_flag": 1, "freight_cost_usd": 1500.0},
            {"shipment_id": "SHP_1012", "carrier_scac": "XPO", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-12", "promised_date": "2026-03-16", "actual_delivery_date": "2026-03-16", "transit_time": 4.0, "ordered_qty": 400, "shipped_qty": 400, "delivered_qty": 320, "otif_flag": 1, "freight_cost_usd": 1310.0},
            {"shipment_id": "SHP_1013", "carrier_scac": "JBHT", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-13", "promised_date": "2026-03-17", "actual_delivery_date": "2026-03-16", "transit_time": 3.0, "ordered_qty": 530, "shipped_qty": 530, "delivered_qty": 530, "otif_flag": 1, "freight_cost_usd": 1745.0},
            {"shipment_id": "SHP_1014", "carrier_scac": "KNIG", "origin_facility": "DC_DAL_01", "destination_facility": "STORE_ATL_14", "ship_date": "2026-03-14", "promised_date": "2026-03-18", "actual_delivery_date": "2026-03-17", "transit_time": 3.0, "ordered_qty": 470, "shipped_qty": 470, "delivered_qty": 470, "otif_flag": 1, "freight_cost_usd": 1440.0},
        ],
        "verify": _verify_otd,
    },
    {
        "dataset_name": "oee_production_line",
        "modeled_after": "OEE production line (Availability x Performance x Quality) shift records",
        "expected_sub_domain": MANUFACTURING,
        "flaw_injected": "post-inspection leakage (scrap_tag disposition used as quality feature)",
        "expected_detection": "SC_GATE_03 leakage blocker + scrap_tag in what_to_ignore",
        "rows": [
            {"production_date": "2026-04-01", "line_id": "ASSY_LINE_2", "shift_code": "A", "planned_prod_min": 480, "downtime_min": 25, "total_count": 500, "good_qty": 494, "scrap_qty": 6, "oee_pct": 0.919, "availability_pct": 0.948, "performance_pct": 0.980, "quality_pct": 0.988, "scrap_tag": "NONE"},
            {"production_date": "2026-04-01", "line_id": "ASSY_LINE_2", "shift_code": "B", "planned_prod_min": 480, "downtime_min": 40, "total_count": 470, "good_qty": 461, "scrap_qty": 9, "oee_pct": 0.874, "availability_pct": 0.917, "performance_pct": 0.972, "quality_pct": 0.981, "scrap_tag": "NONE"},
            {"production_date": "2026-04-02", "line_id": "ASSY_LINE_2", "shift_code": "A", "planned_prod_min": 480, "downtime_min": 110, "total_count": 385, "good_qty": 367, "scrap_qty": 18, "oee_pct": 0.723, "availability_pct": 0.771, "performance_pct": 0.984, "quality_pct": 0.953, "scrap_tag": "DIM_OOR"},
            {"production_date": "2026-04-02", "line_id": "ASSY_LINE_2", "shift_code": "B", "planned_prod_min": 480, "downtime_min": 18, "total_count": 505, "good_qty": 500, "scrap_qty": 5, "oee_pct": 0.934, "availability_pct": 0.963, "performance_pct": 0.980, "quality_pct": 0.990, "scrap_tag": "NONE"},
            {"production_date": "2026-04-03", "line_id": "ASSY_LINE_2", "shift_code": "A", "planned_prod_min": 480, "downtime_min": 55, "total_count": 455, "good_qty": 444, "scrap_qty": 11, "oee_pct": 0.838, "availability_pct": 0.885, "performance_pct": 0.970, "quality_pct": 0.976, "scrap_tag": "BURR_EDGE"},
            {"production_date": "2026-04-03", "line_id": "ASSY_LINE_2", "shift_code": "B", "planned_prod_min": 480, "downtime_min": 32, "total_count": 485, "good_qty": 477, "scrap_qty": 8, "oee_pct": 0.897, "availability_pct": 0.933, "performance_pct": 0.977, "quality_pct": 0.984, "scrap_tag": "NONE"},
            {"production_date": "2026-04-04", "line_id": "ASSY_LINE_2", "shift_code": "A", "planned_prod_min": 480, "downtime_min": 145, "total_count": 340, "good_qty": 288, "scrap_qty": 52, "oee_pct": 0.583, "availability_pct": 0.698, "performance_pct": 0.985, "quality_pct": 0.847, "scrap_tag": "CRACK"},
            {"production_date": "2026-04-04", "line_id": "ASSY_LINE_2", "shift_code": "B", "planned_prod_min": 480, "downtime_min": 21, "total_count": 495, "good_qty": 491, "scrap_qty": 4, "oee_pct": 0.928, "availability_pct": 0.956, "performance_pct": 0.979, "quality_pct": 0.992, "scrap_tag": "NONE"},
            {"production_date": "2026-04-05", "line_id": "ASSY_LINE_2", "shift_code": "A", "planned_prod_min": 480, "downtime_min": 68, "total_count": 430, "good_qty": 408, "scrap_qty": 22, "oee_pct": 0.791, "availability_pct": 0.858, "performance_pct": 0.970, "quality_pct": 0.949, "scrap_tag": "PAINT_FISHEYE"},
            {"production_date": "2026-04-05", "line_id": "ASSY_LINE_2", "shift_code": "B", "planned_prod_min": 480, "downtime_min": 15, "total_count": 510, "good_qty": 507, "scrap_qty": 3, "oee_pct": 0.944, "availability_pct": 0.969, "performance_pct": 0.980, "quality_pct": 0.994, "scrap_tag": "NONE"},
            {"production_date": "2026-04-06", "line_id": "ASSY_LINE_2", "shift_code": "A", "planned_prod_min": 480, "downtime_min": 88, "total_count": 400, "good_qty": 371, "scrap_qty": 29, "oee_pct": 0.739, "availability_pct": 0.817, "performance_pct": 0.975, "quality_pct": 0.928, "scrap_tag": "BURR_EDGE"},
            {"production_date": "2026-04-06", "line_id": "ASSY_LINE_2", "shift_code": "B", "planned_prod_min": 480, "downtime_min": 26, "total_count": 498, "good_qty": 491, "scrap_qty": 7, "oee_pct": 0.912, "availability_pct": 0.946, "performance_pct": 0.978, "quality_pct": 0.986, "scrap_tag": "NONE"},
            {"production_date": "2026-04-07", "line_id": "ASSY_LINE_2", "shift_code": "A", "planned_prod_min": 480, "downtime_min": 36, "total_count": 480, "good_qty": 470, "scrap_qty": 10, "oee_pct": 0.883, "availability_pct": 0.925, "performance_pct": 0.976, "quality_pct": 0.979, "scrap_tag": "NONE"},
            {"production_date": "2026-04-07", "line_id": "ASSY_LINE_2", "shift_code": "B", "planned_prod_min": 480, "downtime_min": 19, "total_count": 500, "good_qty": 495, "scrap_qty": 5, "oee_pct": 0.931, "availability_pct": 0.960, "performance_pct": 0.980, "quality_pct": 0.990, "scrap_tag": "NONE"},
        ],
        "verify": _verify_oee,
    },
    {
        "dataset_name": "spc_control_charts",
        "modeled_after": "SPC statistical process control Xbar-R subgroup measurements",
        "expected_sub_domain": MANUFACTURING,
        "flaw_injected": "ragged sensor intervals (5-minute cadence broken by 45-300 minute gaps)",
        "expected_detection": "SC_FINDING_08_RAGGED_SENSOR_INTERVALS ratio 60x",
        "rows": [
            {"measurement_ts": "2026-05-04 08:00:00", "part_serial": "PRT-1042-001", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.02, "tool_wear_mm": 0.12, "subgroup_id": 1, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.42, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-05-04 08:05:00", "part_serial": "PRT-1042-002", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.03, "tool_wear_mm": 0.13, "subgroup_id": 1, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.40, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-05-04 08:10:00", "part_serial": "PRT-1042-003", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.01, "tool_wear_mm": 0.14, "subgroup_id": 2, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.45, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-05-04 09:40:00", "part_serial": "PRT-1042-004", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.04, "tool_wear_mm": 0.15, "subgroup_id": 2, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.38, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-05-04 09:45:00", "part_serial": "PRT-1042-005", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.02, "tool_wear_mm": 0.16, "subgroup_id": 3, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.41, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-05-04 09:50:00", "part_serial": "PRT-1042-006", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.03, "tool_wear_mm": 0.17, "subgroup_id": 3, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.39, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-05-04 13:50:00", "part_serial": "PRT-1042-007", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.05, "tool_wear_mm": 0.19, "subgroup_id": 4, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.44, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-05-04 13:55:00", "part_serial": "PRT-1042-008", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.02, "tool_wear_mm": 0.20, "subgroup_id": 4, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.43, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-05-04 14:00:00", "part_serial": "PRT-1042-009", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.01, "tool_wear_mm": 0.22, "subgroup_id": 5, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.40, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-05-04 14:45:00", "part_serial": "PRT-1042-010", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.15, "tool_wear_mm": 0.24, "subgroup_id": 5, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 0.62, "within_spec_flag": 0, "operator_id": "OP1"},
            {"measurement_ts": "2026-05-04 14:50:00", "part_serial": "PRT-1042-011", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.03, "tool_wear_mm": 0.26, "subgroup_id": 6, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.41, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-05-04 14:55:00", "part_serial": "PRT-1042-012", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.02, "tool_wear_mm": 0.27, "subgroup_id": 6, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.42, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-05-04 19:55:00", "part_serial": "PRT-1042-013", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.04, "tool_wear_mm": 0.29, "subgroup_id": 7, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.39, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-05-04 20:00:00", "part_serial": "PRT-1042-014", "station_id": "ST_07_CNC_MILL", "machine_id": "MILL_07", "dimension_mm": 10.03, "tool_wear_mm": 0.31, "subgroup_id": 7, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.44, "within_spec_flag": 1, "operator_id": "OP1"},
        ],
        "verify": _verify_spc,
    },
    {
        "dataset_name": "supplier_lead_time_variability",
        "modeled_after": "Supplier delivery lead-time variability study (PO-to-GRN procurement)",
        "expected_sub_domain": LOGISTICS,
        "flaw_injected": "negative lead time via retroactive PO edit (grn_date before po_date)",
        "expected_detection": "SC_GATE_02 blocker on lead_time_days + date inversion",
        "rows": [
            {"po_number": "PO_9001", "supplier_id": "SUP_DE01", "supplier_country": "DE", "sku_id": "SKU_RAW_11", "po_date": "2026-01-05", "promised_date": "2026-01-15", "grn_date": "2026-01-14", "lead_time_days": 9.0, "order_qty": 500, "received_qty": 500, "rejected_qty": 0, "supplier_rating": 4.6},
            {"po_number": "PO_9002", "supplier_id": "SUP_CN07", "supplier_country": "CN", "sku_id": "SKU_RAW_11", "po_date": "2026-01-08", "promised_date": "2026-02-05", "grn_date": "2026-02-09", "lead_time_days": 32.0, "order_qty": 800, "received_qty": 790, "rejected_qty": 10, "supplier_rating": 3.9},
            {"po_number": "PO_9003", "supplier_id": "SUP_US22", "supplier_country": "US", "sku_id": "SKU_RAW_12", "po_date": "2026-01-12", "promised_date": "2026-01-18", "grn_date": "2026-01-17", "lead_time_days": 5.0, "order_qty": 300, "received_qty": 300, "rejected_qty": 0, "supplier_rating": 4.8},
            {"po_number": "PO_9004", "supplier_id": "SUP_DE01", "supplier_country": "DE", "sku_id": "SKU_RAW_12", "po_date": "2026-01-20", "promised_date": "2026-01-31", "grn_date": "2026-01-29", "lead_time_days": 9.0, "order_qty": 600, "received_qty": 600, "rejected_qty": 0, "supplier_rating": 4.5},
            {"po_number": "PO_9005", "supplier_id": "SUP_CN07", "supplier_country": "CN", "sku_id": "SKU_RAW_13", "po_date": "2026-01-25", "promised_date": "2026-02-22", "grn_date": "2026-02-27", "lead_time_days": 33.0, "order_qty": 750, "received_qty": 700, "rejected_qty": 50, "supplier_rating": 3.7},
            {"po_number": "PO_9006", "supplier_id": "SUP_DE01", "supplier_country": "DE", "sku_id": "SKU_RAW_13", "po_date": "2026-03-10", "promised_date": "2026-03-20", "grn_date": "2026-03-06", "lead_time_days": -4.0, "order_qty": 450, "received_qty": 450, "rejected_qty": 0, "supplier_rating": 4.2},
            {"po_number": "PO_9007", "supplier_id": "SUP_US22", "supplier_country": "US", "sku_id": "SKU_RAW_11", "po_date": "2026-02-03", "promised_date": "2026-02-09", "grn_date": "2026-02-08", "lead_time_days": 5.0, "order_qty": 320, "received_qty": 320, "rejected_qty": 0, "supplier_rating": 4.7},
            {"po_number": "PO_9008", "supplier_id": "SUP_DE01", "supplier_country": "DE", "sku_id": "SKU_RAW_12", "po_date": "2026-02-10", "promised_date": "2026-02-20", "grn_date": "2026-02-19", "lead_time_days": 9.0, "order_qty": 550, "received_qty": 550, "rejected_qty": 0, "supplier_rating": 4.6},
            {"po_number": "PO_9009", "supplier_id": "SUP_CN07", "supplier_country": "CN", "sku_id": "SKU_RAW_13", "po_date": "2026-02-14", "promised_date": "2026-03-13", "grn_date": "2026-03-10", "lead_time_days": 24.0, "order_qty": 900, "received_qty": 880, "rejected_qty": 20, "supplier_rating": 4.1},
            {"po_number": "PO_9010", "supplier_id": "SUP_US22", "supplier_country": "US", "sku_id": "SKU_RAW_11", "po_date": "2026-02-18", "promised_date": "2026-02-24", "grn_date": "2026-02-23", "lead_time_days": 5.0, "order_qty": 310, "received_qty": 300, "rejected_qty": 10, "supplier_rating": 4.5},
            {"po_number": "PO_9011", "supplier_id": "SUP_DE01", "supplier_country": "DE", "sku_id": "SKU_RAW_12", "po_date": "2026-02-25", "promised_date": "2026-03-07", "grn_date": "2026-03-05", "lead_time_days": 8.0, "order_qty": 610, "received_qty": 610, "rejected_qty": 0, "supplier_rating": 4.4},
            {"po_number": "PO_9012", "supplier_id": "SUP_CN07", "supplier_country": "CN", "sku_id": "SKU_RAW_11", "po_date": "2026-03-01", "promised_date": "2026-03-29", "grn_date": "2026-04-01", "lead_time_days": 31.0, "order_qty": 820, "received_qty": 800, "rejected_qty": 20, "supplier_rating": 3.8},
            {"po_number": "PO_9013", "supplier_id": "SUP_US22", "supplier_country": "US", "sku_id": "SKU_RAW_13", "po_date": "2026-03-05", "promised_date": "2026-03-11", "grn_date": "2026-03-10", "lead_time_days": 5.0, "order_qty": 330, "received_qty": 330, "rejected_qty": 0, "supplier_rating": 4.8},
            {"po_number": "PO_9014", "supplier_id": "SUP_DE01", "supplier_country": "DE", "sku_id": "SKU_RAW_11", "po_date": "2026-03-12", "promised_date": "2026-03-22", "grn_date": "2026-03-21", "lead_time_days": 9.0, "order_qty": 590, "received_qty": 590, "rejected_qty": 0, "supplier_rating": 4.6},
        ],
        "verify": _verify_supplier_lt,
    },
    {
        "dataset_name": "container_port_delays",
        "modeled_after": "Container port congestion / bill-of-lading dwell & demurrage data",
        "expected_sub_domain": LOGISTICS,
        "flaw_injected": "negative demurrage_days (impossible credit reversal on a physical duration)",
        "expected_detection": "SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES on demurrage_days",
        "rows": [
            {"bl_shipment_id": "BL_3001", "container_id": "MSCU_441", "carrier_scac": "MSCU", "origin_port": "CNSZX", "dest_port": "USLAX", "vessel_name": "MSC ARIES", "eta_date": "2026-03-02", "actual_berth_date": "2026-03-03", "dwell_days": 3, "demurrage_days": 0, "free_days": 5, "freight_cost_usd": 3100.0, "teu_qty": 2},
            {"bl_shipment_id": "BL_3002", "container_id": "ONEU_882", "carrier_scac": "ONEU", "origin_port": "CNNGB", "dest_port": "USLGB", "vessel_name": "ONE HAWK", "eta_date": "2026-03-05", "actual_berth_date": "2026-03-12", "dwell_days": 8, "demurrage_days": 2, "free_days": 6, "freight_cost_usd": 4200.0, "teu_qty": 2},
            {"bl_shipment_id": "BL_3003", "container_id": "EGLV_113", "carrier_scac": "EGLV", "origin_port": "KRPUS", "dest_port": "USOAK", "vessel_name": "EVER GLORY", "eta_date": "2026-03-08", "actual_berth_date": "2026-03-09", "dwell_days": 2, "demurrage_days": 0, "free_days": 6, "freight_cost_usd": 2600.0, "teu_qty": 1},
            {"bl_shipment_id": "BL_3004", "container_id": "MSCU_442", "carrier_scac": "MSCU", "origin_port": "CNSZX", "dest_port": "USLAX", "vessel_name": "MSC ARIES", "eta_date": "2026-03-11", "actual_berth_date": "2026-03-19", "dwell_days": 9, "demurrage_days": 4, "free_days": 5, "freight_cost_usd": 4900.0, "teu_qty": 2},
            {"bl_shipment_id": "BL_3005", "container_id": "ONEU_883", "carrier_scac": "ONEU", "origin_port": "CNNGB", "dest_port": "USLGB", "vessel_name": "ONE HAWK", "eta_date": "2026-03-14", "actual_berth_date": "2026-03-15", "dwell_days": 4, "demurrage_days": 0, "free_days": 7, "freight_cost_usd": 3400.0, "teu_qty": 1},
            {"bl_shipment_id": "BL_3006", "container_id": "EGLV_114", "carrier_scac": "EGLV", "origin_port": "KRPUS", "dest_port": "USOAK", "vessel_name": "EVER GLORY", "eta_date": "2026-03-17", "actual_berth_date": "2026-03-18", "dwell_days": 3, "demurrage_days": -3, "free_days": 6, "freight_cost_usd": 2900.0, "teu_qty": 1},
            {"bl_shipment_id": "BL_3007", "container_id": "MSCU_443", "carrier_scac": "MSCU", "origin_port": "CNSZX", "dest_port": "USLAX", "vessel_name": "MSC ARIES", "eta_date": "2026-03-20", "actual_berth_date": "2026-03-27", "dwell_days": 8, "demurrage_days": 3, "free_days": 5, "freight_cost_usd": 4600.0, "teu_qty": 2},
            {"bl_shipment_id": "BL_3008", "container_id": "ONEU_884", "carrier_scac": "ONEU", "origin_port": "CNNGB", "dest_port": "USLGB", "vessel_name": "ONE HAWK", "eta_date": "2026-03-23", "actual_berth_date": "2026-03-24", "dwell_days": 3, "demurrage_days": 0, "free_days": 6, "freight_cost_usd": 3100.0, "teu_qty": 1},
            {"bl_shipment_id": "BL_3009", "container_id": "EGLV_115", "carrier_scac": "EGLV", "origin_port": "KRPUS", "dest_port": "USOAK", "vessel_name": "EVER GLORY", "eta_date": "2026-03-26", "actual_berth_date": "2026-04-02", "dwell_days": 7, "demurrage_days": 1, "free_days": 6, "freight_cost_usd": 3900.0, "teu_qty": 2},
            {"bl_shipment_id": "BL_3010", "container_id": "MSCU_444", "carrier_scac": "MSCU", "origin_port": "CNSZX", "dest_port": "USLAX", "vessel_name": "MSC ARIES", "eta_date": "2026-03-29", "actual_berth_date": "2026-03-30", "dwell_days": 4, "demurrage_days": 0, "free_days": 7, "freight_cost_usd": 3300.0, "teu_qty": 1},
            {"bl_shipment_id": "BL_3011", "container_id": "ONEU_885", "carrier_scac": "ONEU", "origin_port": "CNNGB", "dest_port": "USLGB", "vessel_name": "ONE HAWK", "eta_date": "2026-04-01", "actual_berth_date": "2026-04-09", "dwell_days": 9, "demurrage_days": 2, "free_days": 7, "freight_cost_usd": 5100.0, "teu_qty": 2},
            {"bl_shipment_id": "BL_3012", "container_id": "EGLV_116", "carrier_scac": "EGLV", "origin_port": "KRPUS", "dest_port": "USOAK", "vessel_name": "EVER GLORY", "eta_date": "2026-04-04", "actual_berth_date": "2026-04-05", "dwell_days": 2, "demurrage_days": 0, "free_days": 6, "freight_cost_usd": 2500.0, "teu_qty": 1},
            {"bl_shipment_id": "BL_3013", "container_id": "MSCU_445", "carrier_scac": "MSCU", "origin_port": "CNSZX", "dest_port": "USLAX", "vessel_name": "MSC ARIES", "eta_date": "2026-04-07", "actual_berth_date": "2026-04-14", "dwell_days": 8, "demurrage_days": 3, "free_days": 5, "freight_cost_usd": 4800.0, "teu_qty": 2},
            {"bl_shipment_id": "BL_3014", "container_id": "ONEU_886", "carrier_scac": "ONEU", "origin_port": "CNNGB", "dest_port": "USLGB", "vessel_name": "ONE HAWK", "eta_date": "2026-04-10", "actual_berth_date": "2026-04-11", "dwell_days": 4, "demurrage_days": 0, "free_days": 7, "freight_cost_usd": 3500.0, "teu_qty": 1},
        ],
        "verify": _verify_container,
    },
    {
        "dataset_name": "warehouse_picking_productivity",
        "modeled_after": "Warehouse order-picking productivity & short-pick operations data",
        "expected_sub_domain": INVENTORY,
        "flaw_injected": "cycle-count mismatch (physical cycle_count_qty vs system_on_hand_qty)",
        "expected_detection": "SC_FINDING_09_CYCLE_COUNT_MISMATCH (IRA 71.43%)",
        "rows": [
            {"wave_id": "WV-2101", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_01", "shift_code": "AM", "pick_lines": 96, "units_picked": 240, "picks_per_hour": 132, "travel_distance_m": 1450, "short_pick_qty": 0, "system_on_hand_qty": 120.0, "cycle_count_qty": 120.0, "mispick_qty": 0},
            {"wave_id": "WV-2102", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_02", "shift_code": "AM", "pick_lines": 88, "units_picked": 218, "picks_per_hour": 128, "travel_distance_m": 1310, "short_pick_qty": 0, "system_on_hand_qty": 95.0, "cycle_count_qty": 95.0, "mispick_qty": 1},
            {"wave_id": "WV-2103", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_03", "shift_code": "AM", "pick_lines": 102, "units_picked": 260, "picks_per_hour": 140, "travel_distance_m": 1520, "short_pick_qty": 0, "system_on_hand_qty": 140.0, "cycle_count_qty": 140.0, "mispick_qty": 0},
            {"wave_id": "WV-2104", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_01", "shift_code": "AM", "pick_lines": 78, "units_picked": 185, "picks_per_hour": 118, "travel_distance_m": 980, "short_pick_qty": 18, "system_on_hand_qty": 120.0, "cycle_count_qty": 95.0, "mispick_qty": 2},
            {"wave_id": "WV-2105", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_04", "shift_code": "PM", "pick_lines": 110, "units_picked": 272, "picks_per_hour": 148, "travel_distance_m": 1680, "short_pick_qty": 0, "system_on_hand_qty": 160.0, "cycle_count_qty": 160.0, "mispick_qty": 1},
            {"wave_id": "WV-2106", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_02", "shift_code": "PM", "pick_lines": 92, "units_picked": 225, "picks_per_hour": 130, "travel_distance_m": 1390, "short_pick_qty": 0, "system_on_hand_qty": 85.0, "cycle_count_qty": 70.0, "mispick_qty": 0},
            {"wave_id": "WV-2107", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_05", "shift_code": "PM", "pick_lines": 84, "units_picked": 205, "picks_per_hour": 125, "travel_distance_m": 1160, "short_pick_qty": 0, "system_on_hand_qty": 105.0, "cycle_count_qty": 105.0, "mispick_qty": 0},
            {"wave_id": "WV-2108", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_03", "shift_code": "PM", "pick_lines": 98, "units_picked": 245, "picks_per_hour": 136, "travel_distance_m": 1470, "short_pick_qty": 0, "system_on_hand_qty": 130.0, "cycle_count_qty": 130.0, "mispick_qty": 1},
            {"wave_id": "WV-2109", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_06", "shift_code": "AM", "pick_lines": 72, "units_picked": 168, "picks_per_hour": 112, "travel_distance_m": 890, "short_pick_qty": 25, "system_on_hand_qty": 140.0, "cycle_count_qty": 115.0, "mispick_qty": 3},
            {"wave_id": "WV-2110", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_04", "shift_code": "AM", "pick_lines": 106, "units_picked": 265, "picks_per_hour": 145, "travel_distance_m": 1610, "short_pick_qty": 0, "system_on_hand_qty": 150.0, "cycle_count_qty": 150.0, "mispick_qty": 0},
            {"wave_id": "WV-2111", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_05", "shift_code": "PM", "pick_lines": 80, "units_picked": 196, "picks_per_hour": 122, "travel_distance_m": 1050, "short_pick_qty": 0, "system_on_hand_qty": 100.0, "cycle_count_qty": 100.0, "mispick_qty": 0},
            {"wave_id": "WV-2112", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_06", "shift_code": "PM", "pick_lines": 68, "units_picked": 152, "picks_per_hour": 105, "travel_distance_m": 820, "short_pick_qty": 12, "system_on_hand_qty": 90.0, "cycle_count_qty": 62.0, "mispick_qty": 2},
            {"wave_id": "WV-2113", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_01", "shift_code": "PM", "pick_lines": 100, "units_picked": 252, "picks_per_hour": 138, "travel_distance_m": 1500, "short_pick_qty": 0, "system_on_hand_qty": 135.0, "cycle_count_qty": 135.0, "mispick_qty": 0},
            {"wave_id": "WV-2114", "warehouse_id": "DC_ATL_07", "sku_id": "SKU_5566", "picker_id": "PKR_02", "shift_code": "AM", "pick_lines": 94, "units_picked": 235, "picks_per_hour": 134, "travel_distance_m": 1420, "short_pick_qty": 0, "system_on_hand_qty": 125.0, "cycle_count_qty": 125.0, "mispick_qty": 0},
        ],
        "verify": _verify_picking,
    },
    {
        "dataset_name": "cold_chain_temperature_excursions",
        "modeled_after": "Cold-chain reefer container temperature excursion & pharma logistics",
        "expected_sub_domain": LOGISTICS,
        "flaw_injected": "unit-of-measure mix (VIAL/CARTON/PALLET/KG against one order_qty) AND unflagged 9.8-14.6C cold-chain temperature excursions (35-240 excursion-minutes)",
        "expected_detection": "SC_GATE_04 BOM/UoM mismatch on uom + SC_FINDING_12 cold-chain excursion gate (2-8C band)",
        "rows": [
            {"shipment_id": "REF_5001", "container_id": "REEF_210", "lane_id": "BRU-HAM", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 5.2, "excursion_minutes": 0, "po_date": "2026-04-01", "grn_date": "2026-04-05", "lead_time_days": 4.0, "order_qty": 600, "uom": "VIAL", "otif_flag": 1},
            {"shipment_id": "REF_5002", "container_id": "REEF_211", "lane_id": "BRU-HAM", "product_type": "INS_HP", "set_temp_c": 5.0, "excursion_temp_c": 4.1, "excursion_minutes": 0, "po_date": "2026-04-03", "grn_date": "2026-04-08", "lead_time_days": 5.0, "order_qty": 300, "uom": "VIAL", "otif_flag": 1},
            {"shipment_id": "REF_5003", "container_id": "REEF_212", "lane_id": "SIN-HAM", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 9.8, "excursion_minutes": 35, "po_date": "2026-04-05", "grn_date": "2026-04-12", "lead_time_days": 7.0, "order_qty": 450, "uom": "CARTON", "otif_flag": 1},
            {"shipment_id": "REF_5004", "container_id": "REEF_210", "lane_id": "BRU-HAM", "product_type": "BIO_IGG", "set_temp_c": 5.0, "excursion_temp_c": 6.0, "excursion_minutes": 0, "po_date": "2026-04-07", "grn_date": "2026-04-11", "lead_time_days": 4.0, "order_qty": 220, "uom": "VIAL", "otif_flag": 1},
            {"shipment_id": "REF_5005", "container_id": "REEF_213", "lane_id": "SIN-HAM", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 5.5, "excursion_minutes": 0, "po_date": "2026-04-09", "grn_date": "2026-04-14", "lead_time_days": 5.0, "order_qty": 800, "uom": "PALLET", "otif_flag": 1},
            {"shipment_id": "REF_5006", "container_id": "REEF_211", "lane_id": "BRU-HAM", "product_type": "INS_HP", "set_temp_c": 5.0, "excursion_temp_c": 12.4, "excursion_minutes": 120, "po_date": "2026-04-11", "grn_date": "2026-04-19", "lead_time_days": 8.0, "order_qty": 380, "uom": "VIAL", "otif_flag": 1},
            {"shipment_id": "REF_5007", "container_id": "REEF_214", "lane_id": "SIN-HAM", "product_type": "BIO_IGG", "set_temp_c": 5.0, "excursion_temp_c": 4.8, "excursion_minutes": 0, "po_date": "2026-04-13", "grn_date": "2026-04-17", "lead_time_days": 4.0, "order_qty": 260, "uom": "CARTON", "otif_flag": 1},
            {"shipment_id": "REF_5008", "container_id": "REEF_212", "lane_id": "BRU-HAM", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 5.9, "excursion_minutes": 0, "po_date": "2026-04-15", "grn_date": "2026-04-20", "lead_time_days": 5.0, "order_qty": 520, "uom": "VIAL", "otif_flag": 1},
            {"shipment_id": "REF_5009", "container_id": "REEF_213", "lane_id": "SIN-HAM", "product_type": "INS_HP", "set_temp_c": 5.0, "excursion_temp_c": 11.2, "excursion_minutes": 55, "po_date": "2026-04-17", "grn_date": "2026-04-26", "lead_time_days": 9.0, "order_qty": 240, "uom": "KG", "otif_flag": 1},
            {"shipment_id": "REF_5010", "container_id": "REEF_214", "lane_id": "BRU-HAM", "product_type": "BIO_IGG", "set_temp_c": 5.0, "excursion_temp_c": 6.8, "excursion_minutes": 0, "po_date": "2026-04-19", "grn_date": "2026-04-24", "lead_time_days": 5.0, "order_qty": 700, "uom": "PALLET", "otif_flag": 1},
            {"shipment_id": "REF_5011", "container_id": "REEF_210", "lane_id": "SIN-HAM", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 5.1, "excursion_minutes": 0, "po_date": "2026-04-21", "grn_date": "2026-04-26", "lead_time_days": 5.0, "order_qty": 640, "uom": "VIAL", "otif_flag": 1},
            {"shipment_id": "REF_5012", "container_id": "REEF_211", "lane_id": "BRU-HAM", "product_type": "INS_HP", "set_temp_c": 5.0, "excursion_temp_c": 14.6, "excursion_minutes": 240, "po_date": "2026-04-23", "grn_date": "2026-05-01", "lead_time_days": 8.0, "order_qty": 410, "uom": "CARTON", "otif_flag": 1},
            {"shipment_id": "REF_5013", "container_id": "REEF_212", "lane_id": "SIN-HAM", "product_type": "BIO_IGG", "set_temp_c": 5.0, "excursion_temp_c": 6.2, "excursion_minutes": 0, "po_date": "2026-04-25", "grn_date": "2026-04-30", "lead_time_days": 5.0, "order_qty": 280, "uom": "CARTON", "otif_flag": 1},
            {"shipment_id": "REF_5014", "container_id": "REEF_213", "lane_id": "BRU-HAM", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 5.4, "excursion_minutes": 0, "po_date": "2026-04-27", "grn_date": "2026-05-02", "lead_time_days": 5.0, "order_qty": 560, "uom": "KG", "otif_flag": 1},
        ],
        "verify": _verify_cold_chain,
    },
    {
        "dataset_name": "inventory_rop_safety_stock",
        "modeled_after": "SKU-warehouse ROP / safety-stock inventory planning extract",
        "expected_sub_domain": INVENTORY,
        "flaw_injected": "negative inventory (phantom on-hand of -25 units)",
        "expected_detection": "SC_GATE_02 blocker on on_hand_inventory",
        "rows": [
            {"sku_id": "SKU_101", "warehouse_id": "DC_CENTRAL", "abc_class": "A", "xyz_class": "X", "on_hand_inventory": 220.0, "safety_stock": 60.0, "reorder_point": 180.0, "demand_qty": 85.0, "lead_time_days": 7.0, "order_qty": 0.0, "supplier_id": "SUP_01", "uom": "EA"},
            {"sku_id": "SKU_102", "warehouse_id": "DC_CENTRAL", "abc_class": "B", "xyz_class": "Y", "on_hand_inventory": 95.0, "safety_stock": 35.0, "reorder_point": 110.0, "demand_qty": 42.0, "lead_time_days": 9.0, "order_qty": 120.0, "supplier_id": "SUP_02", "uom": "EA"},
            {"sku_id": "SKU_103", "warehouse_id": "DC_EAST", "abc_class": "C", "xyz_class": "Z", "on_hand_inventory": 48.0, "safety_stock": 25.0, "reorder_point": 70.0, "demand_qty": 18.0, "lead_time_days": 12.0, "order_qty": 60.0, "supplier_id": "SUP_03", "uom": "EA"},
            {"sku_id": "SKU_101", "warehouse_id": "DC_EAST", "abc_class": "A", "xyz_class": "Y", "on_hand_inventory": 175.0, "safety_stock": 55.0, "reorder_point": 165.0, "demand_qty": 78.0, "lead_time_days": 8.0, "order_qty": 0.0, "supplier_id": "SUP_01", "uom": "EA"},
            {"sku_id": "SKU_104", "warehouse_id": "DC_WEST", "abc_class": "A", "xyz_class": "X", "on_hand_inventory": 310.0, "safety_stock": 80.0, "reorder_point": 240.0, "demand_qty": 90.0, "lead_time_days": 6.0, "order_qty": 0.0, "supplier_id": "SUP_04", "uom": "EA"},
            {"sku_id": "SKU_105", "warehouse_id": "DC_WEST", "abc_class": "B", "xyz_class": "X", "on_hand_inventory": -25.0, "safety_stock": 40.0, "reorder_point": 130.0, "demand_qty": 55.0, "lead_time_days": 10.0, "order_qty": 200.0, "supplier_id": "SUP_02", "uom": "EA"},
            {"sku_id": "SKU_106", "warehouse_id": "DC_CENTRAL", "abc_class": "C", "xyz_class": "Y", "on_hand_inventory": 62.0, "safety_stock": 20.0, "reorder_point": 65.0, "demand_qty": 22.0, "lead_time_days": 14.0, "order_qty": 0.0, "supplier_id": "SUP_03", "uom": "EA"},
            {"sku_id": "SKU_102", "warehouse_id": "DC_WEST", "abc_class": "B", "xyz_class": "Z", "on_hand_inventory": 38.0, "safety_stock": 30.0, "reorder_point": 95.0, "demand_qty": 15.0, "lead_time_days": 13.0, "order_qty": 75.0, "supplier_id": "SUP_02", "uom": "EA"},
            {"sku_id": "SKU_107", "warehouse_id": "DC_EAST", "abc_class": "A", "xyz_class": "X", "on_hand_inventory": 265.0, "safety_stock": 70.0, "reorder_point": 210.0, "demand_qty": 88.0, "lead_time_days": 7.0, "order_qty": 0.0, "supplier_id": "SUP_04", "uom": "EA"},
            {"sku_id": "SKU_103", "warehouse_id": "DC_CENTRAL", "abc_class": "C", "xyz_class": "X", "on_hand_inventory": 88.0, "safety_stock": 22.0, "reorder_point": 75.0, "demand_qty": 26.0, "lead_time_days": 11.0, "order_qty": 90.0, "supplier_id": "SUP_03", "uom": "EA"},
            {"sku_id": "SKU_108", "warehouse_id": "DC_WEST", "abc_class": "B", "xyz_class": "Y", "on_hand_inventory": 120.0, "safety_stock": 45.0, "reorder_point": 140.0, "demand_qty": 50.0, "lead_time_days": 9.0, "order_qty": 0.0, "supplier_id": "SUP_01", "uom": "EA"},
            {"sku_id": "SKU_105", "warehouse_id": "DC_EAST", "abc_class": "B", "xyz_class": "Y", "on_hand_inventory": 143.0, "safety_stock": 42.0, "reorder_point": 135.0, "demand_qty": 58.0, "lead_time_days": 8.0, "order_qty": 0.0, "supplier_id": "SUP_02", "uom": "EA"},
            {"sku_id": "SKU_109", "warehouse_id": "DC_CENTRAL", "abc_class": "A", "xyz_class": "Z", "on_hand_inventory": 92.0, "safety_stock": 50.0, "reorder_point": 150.0, "demand_qty": 34.0, "lead_time_days": 15.0, "order_qty": 300.0, "supplier_id": "SUP_04", "uom": "EA"},
            {"sku_id": "SKU_106", "warehouse_id": "DC_WEST", "abc_class": "C", "xyz_class": "Z", "on_hand_inventory": 55.0, "safety_stock": 18.0, "reorder_point": 60.0, "demand_qty": 12.0, "lead_time_days": 12.0, "order_qty": 0.0, "supplier_id": "SUP_03", "uom": "EA"},
        ],
        "verify": _verify_rop,
    },
    {
        "dataset_name": "product_recall_traceability",
        "modeled_after": "FDA/food product recall registry with lot genealogy traceability",
        "expected_sub_domain": MANUFACTURING,
        "flaw_injected": "post-event leakage (recall_flag available as a quality feature)",
        "expected_detection": "SC_GATE_03 leakage blocker + recall_flag in what_to_ignore",
        "rows": [
            {"recall_id": "RC_001", "lot_id": "LOT_7741", "parent_lot_id": "LOT_7702", "supplier_lot_id": "SUP_LOT_V88", "sku_id": "SKU_CER_210", "plant_id": "PLANT_DTX_02", "station_id": "ST_12_FILL", "production_date": "2026-02-02", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_002", "lot_id": "LOT_7742", "parent_lot_id": "LOT_7702", "supplier_lot_id": "SUP_LOT_V89", "sku_id": "SKU_CER_210", "plant_id": "PLANT_DTX_02", "station_id": "ST_12_FILL", "production_date": "2026-02-04", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_003", "lot_id": "LOT_7743", "parent_lot_id": "LOT_7702", "supplier_lot_id": "SUP_LOT_V90", "sku_id": "SKU_CER_210", "plant_id": "PLANT_DTX_02", "station_id": "ST_13_CAP", "production_date": "2026-02-06", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_004", "lot_id": "LOT_7744", "parent_lot_id": "LOT_7703", "supplier_lot_id": "SUP_LOT_V91", "sku_id": "SKU_CER_210", "plant_id": "PLANT_DTX_02", "station_id": "ST_12_FILL", "production_date": "2026-02-08", "recall_flag": 1, "affected_units": 1200, "recall_cost_usd": 89000.0, "hazard_code": "H7_FOREIGN_METAL"},
            {"recall_id": "RC_005", "lot_id": "LOT_7745", "parent_lot_id": "LOT_7703", "supplier_lot_id": "SUP_LOT_V92", "sku_id": "SKU_CER_211", "plant_id": "PLANT_DTX_02", "station_id": "ST_13_CAP", "production_date": "2026-02-10", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_006", "lot_id": "LOT_7746", "parent_lot_id": "LOT_7703", "supplier_lot_id": "SUP_LOT_V93", "sku_id": "SKU_CER_211", "plant_id": "PLANT_DTX_03", "station_id": "ST_12_FILL", "production_date": "2026-02-12", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_007", "lot_id": "LOT_7747", "parent_lot_id": "LOT_7704", "supplier_lot_id": "SUP_LOT_V94", "sku_id": "SKU_CER_212", "plant_id": "PLANT_DTX_03", "station_id": "ST_14_LABEL", "production_date": "2026-02-14", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_008", "lot_id": "LOT_7748", "parent_lot_id": "LOT_7704", "supplier_lot_id": "SUP_LOT_V95", "sku_id": "SKU_CER_212", "plant_id": "PLANT_DTX_03", "station_id": "ST_14_LABEL", "production_date": "2026-02-16", "recall_flag": 1, "affected_units": 450, "recall_cost_usd": 32000.0, "hazard_code": "H4_MISLABEL"},
            {"recall_id": "RC_009", "lot_id": "LOT_7749", "parent_lot_id": "LOT_7704", "supplier_lot_id": "SUP_LOT_V96", "sku_id": "SKU_CER_212", "plant_id": "PLANT_DTX_03", "station_id": "ST_13_CAP", "production_date": "2026-02-18", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_010", "lot_id": "LOT_7750", "parent_lot_id": "LOT_7705", "supplier_lot_id": "SUP_LOT_V97", "sku_id": "SKU_CER_213", "plant_id": "PLANT_DTX_02", "station_id": "ST_12_FILL", "production_date": "2026-02-20", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_011", "lot_id": "LOT_7751", "parent_lot_id": "LOT_7705", "supplier_lot_id": "SUP_LOT_V98", "sku_id": "SKU_CER_213", "plant_id": "PLANT_DTX_02", "station_id": "ST_14_LABEL", "production_date": "2026-02-22", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_012", "lot_id": "LOT_7752", "parent_lot_id": "LOT_7705", "supplier_lot_id": "SUP_LOT_V99", "sku_id": "SKU_CER_213", "plant_id": "PLANT_DTX_03", "station_id": "ST_12_FILL", "production_date": "2026-02-24", "recall_flag": 1, "affected_units": 2100, "recall_cost_usd": 140000.0, "hazard_code": "ALLERGEN_UNDECLARED"},
            {"recall_id": "RC_013", "lot_id": "LOT_7753", "parent_lot_id": "LOT_7706", "supplier_lot_id": "SUP_LOT_V100", "sku_id": "SKU_CER_214", "plant_id": "PLANT_DTX_02", "station_id": "ST_13_CAP", "production_date": "2026-02-26", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
            {"recall_id": "RC_014", "lot_id": "LOT_7754", "parent_lot_id": "LOT_7706", "supplier_lot_id": "SUP_LOT_V101", "sku_id": "SKU_CER_214", "plant_id": "PLANT_DTX_03", "station_id": "ST_14_LABEL", "production_date": "2026-02-28", "recall_flag": 0, "affected_units": 0, "recall_cost_usd": 0.0, "hazard_code": ""},
        ],
        "verify": _verify_recall,
    },
    {
        "dataset_name": "bullwhip_order_variance",
        "modeled_after": "Multi-echelon replenishment panel (Beer Game / bullwhip effect study)",
        "expected_sub_domain": INVENTORY,
        "flaw_injected": "bullwhip order variance amplification (MOQ-batched orders vs smooth demand)",
        "expected_detection": "SC_GATE_05 bullwhip gate + SC_FINDING_01 ratio > 1000x",
        "rows": [
            {"period": "2026-W01", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 50, "order_qty": 0, "on_hand_inventory": 120.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
            {"period": "2026-W02", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 48, "order_qty": 400, "on_hand_inventory": 95.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.97, "promo_flag": 0},
            {"period": "2026-W03", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 52, "order_qty": 0, "on_hand_inventory": 60.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.95, "promo_flag": 0},
            {"period": "2026-W04", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 49, "order_qty": 250, "on_hand_inventory": 40.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.92, "promo_flag": 0},
            {"period": "2026-W05", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 51, "order_qty": 0, "on_hand_inventory": 150.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
            {"period": "2026-W06", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 50, "order_qty": 600, "on_hand_inventory": 210.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
            {"period": "2026-W07", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 47, "order_qty": 0, "on_hand_inventory": 130.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.98, "promo_flag": 0},
            {"period": "2026-W08", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 53, "order_qty": 300, "on_hand_inventory": 90.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.96, "promo_flag": 0},
            {"period": "2026-W09", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 50, "order_qty": 0, "on_hand_inventory": 170.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
            {"period": "2026-W10", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 49, "order_qty": 450, "on_hand_inventory": 120.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.94, "promo_flag": 0},
            {"period": "2026-W11", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 52, "order_qty": 0, "on_hand_inventory": 80.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.93, "promo_flag": 0},
            {"period": "2026-W12", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 48, "order_qty": 350, "on_hand_inventory": 140.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.97, "promo_flag": 0},
            {"period": "2026-W13", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 51, "order_qty": 0, "on_hand_inventory": 110.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.98, "promo_flag": 0},
            {"period": "2026-W14", "echelon": "DC_NORTH_01", "sku_id": "SKU_888", "warehouse_id": "DC_NORTH_01", "customer_demand": 50, "order_qty": 500, "on_hand_inventory": 160.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
        ],
        "verify": _verify_bullwhip,
    },
    {
        "dataset_name": "forklift_telematics",
        "modeled_after": "Warehouse forklift fleet telematics (predictive maintenance extract)",
        "expected_sub_domain": MANUFACTURING,
        "flaw_injected": "surviving-machine bias (only failed units in data, failure = 1 on every row)",
        "expected_detection": "SC_FINDING_10_ASSET_SURVIVORSHIP_BIAS",
        "rows": [
            {"machine_id": "FLK_01", "site_id": "DC_RNO_04", "utilization_pct": 62.5, "mast_lift_cycles": 4200, "impact_events_count": 2, "battery_health_pct": 88.0, "pm_compliance_pct": 92.0, "failure": 1, "downtime_min": 240, "mtbf_hours": 1200.0},
            {"machine_id": "FLK_02", "site_id": "DC_RNO_04", "utilization_pct": 71.2, "mast_lift_cycles": 6100, "impact_events_count": 5, "battery_health_pct": 74.0, "pm_compliance_pct": 81.0, "failure": 1, "downtime_min": 380, "mtbf_hours": 940.0},
            {"machine_id": "FLK_03", "site_id": "DC_RNO_04", "utilization_pct": 55.0, "mast_lift_cycles": 3100, "impact_events_count": 0, "battery_health_pct": 91.0, "pm_compliance_pct": 96.0, "failure": 1, "downtime_min": 150, "mtbf_hours": 1500.0},
            {"machine_id": "FLK_04", "site_id": "DC_RNO_04", "utilization_pct": 78.4, "mast_lift_cycles": 8600, "impact_events_count": 9, "battery_health_pct": 52.0, "pm_compliance_pct": 58.0, "failure": 1, "downtime_min": 690, "mtbf_hours": 420.0},
            {"machine_id": "FLK_05", "site_id": "DC_RNO_04", "utilization_pct": 49.8, "mast_lift_cycles": 2600, "impact_events_count": 1, "battery_health_pct": 83.0, "pm_compliance_pct": 88.0, "failure": 1, "downtime_min": 90, "mtbf_hours": 1650.0},
            {"machine_id": "FLK_06", "site_id": "DC_RNO_04", "utilization_pct": 66.9, "mast_lift_cycles": 5300, "impact_events_count": 4, "battery_health_pct": 68.0, "pm_compliance_pct": 76.0, "failure": 1, "downtime_min": 310, "mtbf_hours": 800.0},
            {"machine_id": "FLK_07", "site_id": "DC_RNO_04", "utilization_pct": 58.3, "mast_lift_cycles": 3900, "impact_events_count": 2, "battery_health_pct": 79.0, "pm_compliance_pct": 85.0, "failure": 1, "downtime_min": 200, "mtbf_hours": 1100.0},
            {"machine_id": "FLK_08", "site_id": "DC_RNO_04", "utilization_pct": 73.5, "mast_lift_cycles": 7200, "impact_events_count": 7, "battery_health_pct": 60.0, "pm_compliance_pct": 64.0, "failure": 1, "downtime_min": 520, "mtbf_hours": 610.0},
            {"machine_id": "FLK_09", "site_id": "DC_RNO_04", "utilization_pct": 44.1, "mast_lift_cycles": 1900, "impact_events_count": 0, "battery_health_pct": 95.0, "pm_compliance_pct": 98.0, "failure": 1, "downtime_min": 120, "mtbf_hours": 2200.0},
            {"machine_id": "FLK_10", "site_id": "DC_RNO_04", "utilization_pct": 69.0, "mast_lift_cycles": 5900, "impact_events_count": 3, "battery_health_pct": 71.0, "pm_compliance_pct": 79.0, "failure": 1, "downtime_min": 290, "mtbf_hours": 870.0},
            {"machine_id": "FLK_11", "site_id": "DC_RNO_04", "utilization_pct": 42.6, "mast_lift_cycles": 1200, "impact_events_count": 0, "battery_health_pct": 93.0, "pm_compliance_pct": 95.0, "failure": 1, "downtime_min": 100, "mtbf_hours": 1850.0},
            {"machine_id": "FLK_12", "site_id": "DC_RNO_04", "utilization_pct": 76.8, "mast_lift_cycles": 8100, "impact_events_count": 8, "battery_health_pct": 41.0, "pm_compliance_pct": 55.0, "failure": 1, "downtime_min": 840, "mtbf_hours": 180.0},
        ],
        "verify": _verify_forklift,
    },
    {
        "dataset_name": "quality_inspection_defects",
        "modeled_after": "Bosch-style manufacturing quality inspection defect records",
        "expected_sub_domain": MANUFACTURING,
        "flaw_injected": "extreme defect class imbalance (1 defect in 16 rows = 6.25%)",
        "expected_detection": "SC_FINDING_11_DEFECT_CLASS_IMBALANCE + MCC guidance",
        "rows": [
            {"inspection_id": "INSP_01", "part_id": "PRT_A_01", "machine_id": "MACH_L1", "station_id": "ST_01", "inspector_id": "INS_01", "shift_code": "A", "defect_flag": 0, "defect_code": "OK", "torque_nm": 42.1, "surface_roughness_ra": 0.62, "dimension_deviation_mm": 0.02, "gauge_r": 0.91},
            {"inspection_id": "INSP_02", "part_id": "PRT_A_02", "machine_id": "MACH_L1", "station_id": "ST_01", "inspector_id": "INS_02", "shift_code": "A", "defect_flag": 0, "defect_code": "OK", "torque_nm": 41.8, "surface_roughness_ra": 0.58, "dimension_deviation_mm": 0.01, "gauge_r": 0.89},
            {"inspection_id": "INSP_03", "part_id": "PRT_A_03", "machine_id": "MACH_L1", "station_id": "ST_02", "inspector_id": "INS_01", "shift_code": "A", "defect_flag": 0, "defect_code": "OK", "torque_nm": 42.5, "surface_roughness_ra": 0.71, "dimension_deviation_mm": 0.03, "gauge_r": 0.93},
            {"inspection_id": "INSP_04", "part_id": "PRT_A_04", "machine_id": "MACH_L1", "station_id": "ST_02", "inspector_id": "INS_03", "shift_code": "B", "defect_flag": 0, "defect_code": "OK", "torque_nm": 43.0, "surface_roughness_ra": 0.66, "dimension_deviation_mm": 0.02, "gauge_r": 0.88},
            {"inspection_id": "INSP_05", "part_id": "PRT_A_05", "machine_id": "MACH_L2", "station_id": "ST_01", "inspector_id": "INS_02", "shift_code": "B", "defect_flag": 0, "defect_code": "OK", "torque_nm": 42.2, "surface_roughness_ra": 0.60, "dimension_deviation_mm": 0.01, "gauge_r": 0.92},
            {"inspection_id": "INSP_06", "part_id": "PRT_A_06", "machine_id": "MACH_L2", "station_id": "ST_01", "inspector_id": "INS_04", "shift_code": "B", "defect_flag": 0, "defect_code": "OK", "torque_nm": 44.1, "surface_roughness_ra": 0.83, "dimension_deviation_mm": 0.04, "gauge_r": 0.86},
            {"inspection_id": "INSP_07", "part_id": "PRT_A_07", "machine_id": "MACH_L2", "station_id": "ST_03", "inspector_id": "INS_01", "shift_code": "C", "defect_flag": 0, "defect_code": "OK", "torque_nm": 41.6, "surface_roughness_ra": 0.55, "dimension_deviation_mm": 0.01, "gauge_r": 0.94},
            {"inspection_id": "INSP_08", "part_id": "PRT_A_08", "machine_id": "MACH_L2", "station_id": "ST_03", "inspector_id": "INS_03", "shift_code": "C", "defect_flag": 0, "defect_code": "OK", "torque_nm": 42.9, "surface_roughness_ra": 0.74, "dimension_deviation_mm": 0.03, "gauge_r": 0.90},
            {"inspection_id": "INSP_09", "part_id": "PRT_A_09", "machine_id": "MACH_L3", "station_id": "ST_04", "inspector_id": "INS_04", "shift_code": "A", "defect_flag": 0, "defect_code": "OK", "torque_nm": 43.4, "surface_roughness_ra": 0.68, "dimension_deviation_mm": 0.02, "gauge_r": 0.95},
            {"inspection_id": "INSP_10", "part_id": "PRT_A_10", "machine_id": "MACH_L3", "station_id": "ST_04", "inspector_id": "INS_02", "shift_code": "A", "defect_flag": 1, "defect_code": "SCRATCH_02", "torque_nm": 48.7, "surface_roughness_ra": 1.90, "dimension_deviation_mm": 0.11, "gauge_r": 0.82},
            {"inspection_id": "INSP_11", "part_id": "PRT_A_11", "machine_id": "MACH_L3", "station_id": "ST_04", "inspector_id": "INS_01", "shift_code": "B", "defect_flag": 0, "defect_code": "OK", "torque_nm": 42.7, "surface_roughness_ra": 0.64, "dimension_deviation_mm": 0.02, "gauge_r": 0.91},
            {"inspection_id": "INSP_12", "part_id": "PRT_A_12", "machine_id": "MACH_L3", "station_id": "ST_05", "inspector_id": "INS_03", "shift_code": "B", "defect_flag": 0, "defect_code": "OK", "torque_nm": 42.0, "surface_roughness_ra": 0.59, "dimension_deviation_mm": 0.01, "gauge_r": 0.93},
            {"inspection_id": "INSP_13", "part_id": "PRT_A_13", "machine_id": "MACH_L4", "station_id": "ST_05", "inspector_id": "INS_04", "shift_code": "C", "defect_flag": 0, "defect_code": "OK", "torque_nm": 43.8, "surface_roughness_ra": 0.78, "dimension_deviation_mm": 0.03, "gauge_r": 0.87},
            {"inspection_id": "INSP_14", "part_id": "PRT_A_14", "machine_id": "MACH_L4", "station_id": "ST_05", "inspector_id": "INS_02", "shift_code": "C", "defect_flag": 0, "defect_code": "OK", "torque_nm": 42.4, "surface_roughness_ra": 0.61, "dimension_deviation_mm": 0.02, "gauge_r": 0.92},
            {"inspection_id": "INSP_15", "part_id": "PRT_A_15", "machine_id": "MACH_L4", "station_id": "ST_06", "inspector_id": "INS_01", "shift_code": "A", "defect_flag": 0, "defect_code": "OK", "torque_nm": 41.9, "surface_roughness_ra": 0.57, "dimension_deviation_mm": 0.01, "gauge_r": 0.96},
            {"inspection_id": "INSP_16", "part_id": "PRT_A_16", "machine_id": "MACH_L4", "station_id": "ST_06", "inspector_id": "INS_03", "shift_code": "A", "defect_flag": 0, "defect_code": "OK", "torque_nm": 43.2, "surface_roughness_ra": 0.72, "dimension_deviation_mm": 0.02, "gauge_r": 0.84},
        ],
        "verify": _verify_quality_inspection,
    },
    {
        "dataset_name": "otif_early_delivery_mabd",
        "modeled_after": "Walmart MABD early-arrival OTIF compliance program extract",
        "expected_sub_domain": LOGISTICS,
        "flaw_injected": "OTIF early-delivery misses (7 shipments 3-4 days before the promised MABD, all self-reported otif_flag=1)",
        "expected_detection": "SC_FINDING_03 early_miss_count=7 + SC_FINDING_07 masks 9 violations; composite OTIF 25% vs the Walmart Collect-Ready 98/95 named profile",
        "metadata": {"otif_retailer_profile": "walmart_collect_ready"},
        "rows": [
            {"shipment_id": "SHP_E01", "carrier_scac": "JBHT", "supplier_id": "SUP_MW_01", "ship_date": "2026-05-04", "promised_date": "2026-05-10", "actual_delivery_date": "2026-05-06", "ordered_qty": 500, "delivered_qty": 500, "otif_flag": 1, "unit_cost_usd": 2.50},
            {"shipment_id": "SHP_E02", "carrier_scac": "XPO", "supplier_id": "SUP_MW_01", "ship_date": "2026-05-06", "promised_date": "2026-05-12", "actual_delivery_date": "2026-05-08", "ordered_qty": 480, "delivered_qty": 480, "otif_flag": 1, "unit_cost_usd": 2.20},
            {"shipment_id": "SHP_E03", "carrier_scac": "KNIG", "supplier_id": "SUP_MW_02", "ship_date": "2026-05-09", "promised_date": "2026-05-14", "actual_delivery_date": "2026-05-11", "ordered_qty": 520, "delivered_qty": 520, "otif_flag": 1, "unit_cost_usd": 2.80},
            {"shipment_id": "SHP_E04", "carrier_scac": "JBHT", "supplier_id": "SUP_MW_01", "ship_date": "2026-05-10", "promised_date": "2026-05-16", "actual_delivery_date": "2026-05-12", "ordered_qty": 450, "delivered_qty": 450, "otif_flag": 1, "unit_cost_usd": 2.10},
            {"shipment_id": "SHP_E05", "carrier_scac": "XPO", "supplier_id": "SUP_MW_02", "ship_date": "2026-05-12", "promised_date": "2026-05-18", "actual_delivery_date": "2026-05-14", "ordered_qty": 600, "delivered_qty": 600, "otif_flag": 1, "unit_cost_usd": 3.00},
            {"shipment_id": "SHP_E06", "carrier_scac": "KNIG", "supplier_id": "SUP_MW_01", "ship_date": "2026-05-15", "promised_date": "2026-05-20", "actual_delivery_date": "2026-05-17", "ordered_qty": 400, "delivered_qty": 400, "otif_flag": 1, "unit_cost_usd": 1.90},
            {"shipment_id": "SHP_E07", "carrier_scac": "JBHT", "supplier_id": "SUP_MW_02", "ship_date": "2026-05-16", "promised_date": "2026-05-22", "actual_delivery_date": "2026-05-18", "ordered_qty": 510, "delivered_qty": 510, "otif_flag": 1, "unit_cost_usd": 2.60},
            {"shipment_id": "SHP_E08", "carrier_scac": "XPO", "supplier_id": "SUP_MW_01", "ship_date": "2026-05-21", "promised_date": "2026-05-24", "actual_delivery_date": "2026-05-23", "ordered_qty": 470, "delivered_qty": 470, "otif_flag": 1, "unit_cost_usd": 2.30},
            {"shipment_id": "SHP_E09", "carrier_scac": "KNIG", "supplier_id": "SUP_MW_02", "ship_date": "2026-05-23", "promised_date": "2026-05-26", "actual_delivery_date": "2026-05-25", "ordered_qty": 430, "delivered_qty": 430, "otif_flag": 1, "unit_cost_usd": 2.40},
            {"shipment_id": "SHP_E10", "carrier_scac": "JBHT", "supplier_id": "SUP_MW_01", "ship_date": "2026-05-26", "promised_date": "2026-05-28", "actual_delivery_date": "2026-05-28", "ordered_qty": 460, "delivered_qty": 460, "otif_flag": 1, "unit_cost_usd": 2.20},
            {"shipment_id": "SHP_E11", "carrier_scac": "XPO", "supplier_id": "SUP_MW_02", "ship_date": "2026-05-31", "promised_date": "2026-05-30", "actual_delivery_date": "2026-06-02", "ordered_qty": 480, "delivered_qty": 480, "otif_flag": 1, "unit_cost_usd": 2.50},
            {"shipment_id": "SHP_E12", "carrier_scac": "KNIG", "supplier_id": "SUP_MW_01", "ship_date": "2026-06-02", "promised_date": "2026-06-01", "actual_delivery_date": "2026-06-04", "ordered_qty": 440, "delivered_qty": 400, "otif_flag": 1, "unit_cost_usd": 2.70},
        ],
        "verify": _verify_otif_early,
    },
    {
        "dataset_name": "cold_chain_in_band_control",
        "modeled_after": "Cold-chain reefer in-band temperature compliance log (negative control)",
        "expected_sub_domain": LOGISTICS,
        "flaw_injected": "none (negative control): all reefer readings inside the WHO 2-8C vaccine band with zero excursion-minutes",
        "expected_detection": "cold-chain excursion gate stays silent; gates 1/2/4/5 all pass",
        "rows": [
            {"shipment_id": "REF_6001", "container_id": "REEF_310", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 5.2, "excursion_minutes": 0, "promised_date": "2026-04-05", "actual_delivery_date": "2026-04-04", "ordered_qty": 600, "delivered_qty": 600, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 4.0},
            {"shipment_id": "REF_6002", "container_id": "REEF_311", "product_type": "INS_HP", "set_temp_c": 5.0, "excursion_temp_c": 4.1, "excursion_minutes": 0, "promised_date": "2026-04-08", "actual_delivery_date": "2026-04-08", "ordered_qty": 300, "delivered_qty": 300, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 5.0},
            {"shipment_id": "REF_6003", "container_id": "REEF_312", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 6.0, "excursion_minutes": 0, "promised_date": "2026-04-12", "actual_delivery_date": "2026-04-11", "ordered_qty": 450, "delivered_qty": 450, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 7.0},
            {"shipment_id": "REF_6004", "container_id": "REEF_310", "product_type": "BIO_IGG", "set_temp_c": 5.0, "excursion_temp_c": 5.5, "excursion_minutes": 0, "promised_date": "2026-04-14", "actual_delivery_date": "2026-04-14", "ordered_qty": 220, "delivered_qty": 220, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 4.0},
            {"shipment_id": "REF_6005", "container_id": "REEF_313", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 4.8, "excursion_minutes": 0, "promised_date": "2026-04-18", "actual_delivery_date": "2026-04-17", "ordered_qty": 800, "delivered_qty": 800, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 5.0},
            {"shipment_id": "REF_6006", "container_id": "REEF_311", "product_type": "INS_HP", "set_temp_c": 5.0, "excursion_temp_c": 5.9, "excursion_minutes": 0, "promised_date": "2026-04-20", "actual_delivery_date": "2026-04-19", "ordered_qty": 380, "delivered_qty": 380, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 8.0},
            {"shipment_id": "REF_6007", "container_id": "REEF_314", "product_type": "BIO_IGG", "set_temp_c": 5.0, "excursion_temp_c": 5.1, "excursion_minutes": 0, "promised_date": "2026-04-24", "actual_delivery_date": "2026-04-24", "ordered_qty": 520, "delivered_qty": 520, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 4.0},
            {"shipment_id": "REF_6008", "container_id": "REEF_312", "product_type": "VAX_MRNA", "set_temp_c": 5.0, "excursion_temp_c": 6.2, "excursion_minutes": 0, "promised_date": "2026-04-26", "actual_delivery_date": "2026-04-25", "ordered_qty": 640, "delivered_qty": 640, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 5.0},
            {"shipment_id": "REF_6009", "container_id": "REEF_313", "product_type": "INS_HP", "set_temp_c": 5.0, "excursion_temp_c": 7.4, "excursion_minutes": 0, "promised_date": "2026-04-30", "actual_delivery_date": "2026-04-29", "ordered_qty": 240, "delivered_qty": 240, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 9.0},
            {"shipment_id": "REF_6010", "container_id": "REEF_314", "product_type": "BIO_IGG", "set_temp_c": 5.0, "excursion_temp_c": 3.0, "excursion_minutes": 0, "promised_date": "2026-05-02", "actual_delivery_date": "2026-05-02", "ordered_qty": 560, "delivered_qty": 560, "otif_flag": 1, "uom": "VIAL", "lead_time_days": 5.0},
        ],
        "verify": _verify_cold_chain_in_band,
    },
    {
        "dataset_name": "spc_capability_audit",
        "modeled_after": "SPC process capability study (Cpk capability audit with spec limits)",
        "expected_sub_domain": MANUFACTURING,
        "flaw_injected": "process capability failure (recomputed Cpk 0.58, and an out-of-spec part flagged within_spec=1)",
        "expected_detection": "SC_FINDING_13_PROCESS_CAPABILITY critical: Cpk 0.582 < 1.33 + within_spec_flag integrity violation",
        "rows": [
            {"measurement_ts": "2026-06-01 08:00:00", "part_serial": "PRT-2201-001", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 1, "dimension_mm": 10.02, "tool_wear_mm": 0.11, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.41, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-06-01 08:10:00", "part_serial": "PRT-2201-002", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 1, "dimension_mm": 10.03, "tool_wear_mm": 0.12, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.39, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-06-01 08:20:00", "part_serial": "PRT-2201-003", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 2, "dimension_mm": 10.01, "tool_wear_mm": 0.13, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.43, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-06-01 08:30:00", "part_serial": "PRT-2201-004", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 2, "dimension_mm": 10.04, "tool_wear_mm": 0.14, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.37, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-06-01 08:40:00", "part_serial": "PRT-2201-005", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 3, "dimension_mm": 10.02, "tool_wear_mm": 0.15, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.40, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-06-01 08:50:00", "part_serial": "PRT-2201-006", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 3, "dimension_mm": 10.03, "tool_wear_mm": 0.16, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.42, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-06-01 09:00:00", "part_serial": "PRT-2201-007", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 4, "dimension_mm": 10.05, "tool_wear_mm": 0.18, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.38, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-06-01 09:10:00", "part_serial": "PRT-2201-008", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 4, "dimension_mm": 10.02, "tool_wear_mm": 0.19, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.41, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-06-01 09:20:00", "part_serial": "PRT-2201-009", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 5, "dimension_mm": 10.15, "tool_wear_mm": 0.21, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 0.58, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-06-01 09:30:00", "part_serial": "PRT-2201-010", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 5, "dimension_mm": 10.03, "tool_wear_mm": 0.22, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.40, "within_spec_flag": 1, "operator_id": "OP2"},
            {"measurement_ts": "2026-06-01 09:40:00", "part_serial": "PRT-2201-011", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 6, "dimension_mm": 10.02, "tool_wear_mm": 0.23, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.43, "within_spec_flag": 1, "operator_id": "OP1"},
            {"measurement_ts": "2026-06-01 09:50:00", "part_serial": "PRT-2201-012", "station_id": "ST_09_CNC_TURN", "machine_id": "TURN_09", "subgroup_id": 6, "dimension_mm": 10.04, "tool_wear_mm": 0.24, "usl_mm": 10.10, "lsl_mm": 9.90, "cpk_index": 1.39, "within_spec_flag": 1, "operator_id": "OP2"},
        ],
        "verify": _verify_spc_capability,
    },
    {
        "dataset_name": "spc_capability_capable_control",
        "modeled_after": "SPC capable-process control chart (Six-Sigma Cpk 1.67-class benchmark, negative control)",
        "expected_sub_domain": MANUFACTURING,
        "flaw_injected": "none (negative control): tight centered process inside wide 9.80-10.20 spec limits, recomputed Cpk ~1.89 >= 1.33",
        "expected_detection": "SPC capability audit stays silent (Cpk above the 1.33 threshold, honest within_spec flags)",
        "rows": [
            {"measurement_ts": "2026-07-01 08:00:00", "part_serial": "PRT-3301-001", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 1, "dimension_mm": 10.00, "tool_wear_mm": 0.05, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.91, "within_spec_flag": 1, "operator_id": "OP3"},
            {"measurement_ts": "2026-07-01 08:10:00", "part_serial": "PRT-3301-002", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 1, "dimension_mm": 10.05, "tool_wear_mm": 0.06, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.88, "within_spec_flag": 1, "operator_id": "OP3"},
            {"measurement_ts": "2026-07-01 08:20:00", "part_serial": "PRT-3301-003", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 2, "dimension_mm": 9.95, "tool_wear_mm": 0.05, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.92, "within_spec_flag": 1, "operator_id": "OP4"},
            {"measurement_ts": "2026-07-01 08:30:00", "part_serial": "PRT-3301-004", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 2, "dimension_mm": 10.02, "tool_wear_mm": 0.07, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.90, "within_spec_flag": 1, "operator_id": "OP4"},
            {"measurement_ts": "2026-07-01 08:40:00", "part_serial": "PRT-3301-005", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 3, "dimension_mm": 9.98, "tool_wear_mm": 0.06, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.89, "within_spec_flag": 1, "operator_id": "OP3"},
            {"measurement_ts": "2026-07-01 08:50:00", "part_serial": "PRT-3301-006", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 3, "dimension_mm": 10.06, "tool_wear_mm": 0.08, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.87, "within_spec_flag": 1, "operator_id": "OP3"},
            {"measurement_ts": "2026-07-01 09:00:00", "part_serial": "PRT-3301-007", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 4, "dimension_mm": 9.94, "tool_wear_mm": 0.05, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.93, "within_spec_flag": 1, "operator_id": "OP4"},
            {"measurement_ts": "2026-07-01 09:10:00", "part_serial": "PRT-3301-008", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 4, "dimension_mm": 10.01, "tool_wear_mm": 0.06, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.91, "within_spec_flag": 1, "operator_id": "OP4"},
            {"measurement_ts": "2026-07-01 09:20:00", "part_serial": "PRT-3301-009", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 5, "dimension_mm": 9.99, "tool_wear_mm": 0.07, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.88, "within_spec_flag": 1, "operator_id": "OP3"},
            {"measurement_ts": "2026-07-01 09:30:00", "part_serial": "PRT-3301-010", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 5, "dimension_mm": 10.03, "tool_wear_mm": 0.06, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.90, "within_spec_flag": 1, "operator_id": "OP4"},
            {"measurement_ts": "2026-07-01 09:40:00", "part_serial": "PRT-3301-011", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 6, "dimension_mm": 9.97, "tool_wear_mm": 0.05, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.89, "within_spec_flag": 1, "operator_id": "OP3"},
            {"measurement_ts": "2026-07-01 09:50:00", "part_serial": "PRT-3301-012", "station_id": "ST_11_GRIND", "machine_id": "GRIND_11", "subgroup_id": 6, "dimension_mm": 10.00, "tool_wear_mm": 0.06, "usl_mm": 10.20, "lsl_mm": 9.80, "cpk_index": 1.91, "within_spec_flag": 1, "operator_id": "OP4"},
        ],
        "verify": _verify_spc_capable,
    },
    {
        "dataset_name": "bullwhip_mean_shift_control",
        "modeled_after": "Multi-echelon order mean-shift panel (bullwhip normalization negative control)",
        "expected_sub_domain": INVENTORY,
        "flaw_injected": "none (negative control): pure +100 order mean-shift with identical variance shape (no amplification)",
        "expected_detection": "mean-normalized BWR 0.15x stays silent (raw variance ratio 1.33x would have false-positived)",
        "rows": [
            {"period": "2026-W41", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 48, "order_qty": 152, "on_hand_inventory": 130.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
            {"period": "2026-W42", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 51, "order_qty": 148, "on_hand_inventory": 105.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.98, "promo_flag": 0},
            {"period": "2026-W43", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 49, "order_qty": 152, "on_hand_inventory": 70.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.97, "promo_flag": 0},
            {"period": "2026-W44", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 52, "order_qty": 148, "on_hand_inventory": 55.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.96, "promo_flag": 0},
            {"period": "2026-W45", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 50, "order_qty": 152, "on_hand_inventory": 165.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
            {"period": "2026-W46", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 47, "order_qty": 148, "on_hand_inventory": 140.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.98, "promo_flag": 0},
            {"period": "2026-W47", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 53, "order_qty": 152, "on_hand_inventory": 115.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
            {"period": "2026-W48", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 50, "order_qty": 148, "on_hand_inventory": 90.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.97, "promo_flag": 0},
            {"period": "2026-W49", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 49, "order_qty": 152, "on_hand_inventory": 180.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
            {"period": "2026-W50", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 51, "order_qty": 148, "on_hand_inventory": 125.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.98, "promo_flag": 0},
            {"period": "2026-W51", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 50, "order_qty": 150, "on_hand_inventory": 100.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
            {"period": "2026-W52", "echelon": "DC_SOUTH_02", "sku_id": "SKU_777", "warehouse_id": "DC_SOUTH_02", "customer_demand": 50, "order_qty": 150, "on_hand_inventory": 135.0, "safety_stock": 60.0, "lead_time_days": 7.0, "fill_rate": 0.99, "promo_flag": 0},
        ],
        "verify": _verify_bullwhip_mean_shift,
    },
    {
        "dataset_name": "abc_xyz_intermittent_demand",
        "modeled_after": "ABC-XYZ segmented spare-parts demand panel (Croston/SBA lumpy-demand study)",
        "expected_sub_domain": INVENTORY,
        "flaw_injected": "lumpy intermittent demand on a C/Z SKU (50% zero-demand periods, fill rate 76%) replenished with normal-approximation safety stock",
        "expected_detection": "SC_FINDING_14 lumpy steering (Croston 6.98 / SBA 6.63) + class-tier safety-stock gaps",
        "rows": [
            {"date": "2026-07-01", "sku_id": "SKU_PUMP_A", "abc_class": "A", "xyz_class": "X", "demand_qty": 80, "ordered_qty": 80, "delivered_qty": 80, "lead_time_days": 7, "safety_stock": 45, "reorder_point": 160, "on_hand_inventory": 120},
            {"date": "2026-07-08", "sku_id": "SKU_PUMP_A", "abc_class": "A", "xyz_class": "X", "demand_qty": 78, "ordered_qty": 78, "delivered_qty": 78, "lead_time_days": 8, "safety_stock": 45, "reorder_point": 160, "on_hand_inventory": 115},
            {"date": "2026-07-15", "sku_id": "SKU_PUMP_A", "abc_class": "A", "xyz_class": "X", "demand_qty": 82, "ordered_qty": 82, "delivered_qty": 82, "lead_time_days": 6, "safety_stock": 45, "reorder_point": 160, "on_hand_inventory": 118},
            {"date": "2026-07-22", "sku_id": "SKU_PUMP_A", "abc_class": "A", "xyz_class": "X", "demand_qty": 79, "ordered_qty": 79, "delivered_qty": 79, "lead_time_days": 7, "safety_stock": 45, "reorder_point": 160, "on_hand_inventory": 122},
            {"date": "2026-07-29", "sku_id": "SKU_PUMP_A", "abc_class": "A", "xyz_class": "X", "demand_qty": 81, "ordered_qty": 81, "delivered_qty": 81, "lead_time_days": 9, "safety_stock": 45, "reorder_point": 160, "on_hand_inventory": 117},
            {"date": "2026-08-05", "sku_id": "SKU_PUMP_A", "abc_class": "A", "xyz_class": "X", "demand_qty": 83, "ordered_qty": 83, "delivered_qty": 83, "lead_time_days": 7, "safety_stock": 45, "reorder_point": 160, "on_hand_inventory": 125},
            {"date": "2026-08-12", "sku_id": "SKU_PUMP_A", "abc_class": "A", "xyz_class": "X", "demand_qty": 77, "ordered_qty": 77, "delivered_qty": 77, "lead_time_days": 8, "safety_stock": 45, "reorder_point": 160, "on_hand_inventory": 110},
            {"date": "2026-08-19", "sku_id": "SKU_PUMP_A", "abc_class": "A", "xyz_class": "X", "demand_qty": 80, "ordered_qty": 80, "delivered_qty": 80, "lead_time_days": 7, "safety_stock": 45, "reorder_point": 160, "on_hand_inventory": 121},
            {"date": "2026-07-01", "sku_id": "SKU_VALVE_C", "abc_class": "C", "xyz_class": "Z", "demand_qty": 0, "ordered_qty": 0, "delivered_qty": 0, "lead_time_days": 14, "safety_stock": 20, "reorder_point": 65, "on_hand_inventory": 40},
            {"date": "2026-07-08", "sku_id": "SKU_VALVE_C", "abc_class": "C", "xyz_class": "Z", "demand_qty": 5, "ordered_qty": 5, "delivered_qty": 5, "lead_time_days": 15, "safety_stock": 20, "reorder_point": 65, "on_hand_inventory": 25},
            {"date": "2026-07-15", "sku_id": "SKU_VALVE_C", "abc_class": "C", "xyz_class": "Z", "demand_qty": 0, "ordered_qty": 0, "delivered_qty": 0, "lead_time_days": 12, "safety_stock": 20, "reorder_point": 65, "on_hand_inventory": 55},
            {"date": "2026-07-22", "sku_id": "SKU_VALVE_C", "abc_class": "C", "xyz_class": "Z", "demand_qty": 40, "ordered_qty": 40, "delivered_qty": 30, "lead_time_days": 16, "safety_stock": 20, "reorder_point": 65, "on_hand_inventory": 18},
            {"date": "2026-07-29", "sku_id": "SKU_VALVE_C", "abc_class": "C", "xyz_class": "Z", "demand_qty": 0, "ordered_qty": 0, "delivered_qty": 0, "lead_time_days": 14, "safety_stock": 20, "reorder_point": 65, "on_hand_inventory": 60},
            {"date": "2026-08-05", "sku_id": "SKU_VALVE_C", "abc_class": "C", "xyz_class": "Z", "demand_qty": 12, "ordered_qty": 12, "delivered_qty": 9, "lead_time_days": 13, "safety_stock": 20, "reorder_point": 65, "on_hand_inventory": 35},
            {"date": "2026-08-12", "sku_id": "SKU_VALVE_C", "abc_class": "C", "xyz_class": "Z", "demand_qty": 0, "ordered_qty": 0, "delivered_qty": 0, "lead_time_days": 15, "safety_stock": 20, "reorder_point": 65, "on_hand_inventory": 20},
            {"date": "2026-08-19", "sku_id": "SKU_VALVE_C", "abc_class": "C", "xyz_class": "Z", "demand_qty": 60, "ordered_qty": 60, "delivered_qty": 45, "lead_time_days": 14, "safety_stock": 20, "reorder_point": 65, "on_hand_inventory": 50},
        ],
        "verify": _verify_abc_xyz_intermittent,
    },
    {
        "dataset_name": "scms_style_shipment_delivery_history",
        "modeled_after": "USAID SCMS Delivery History (PEPFAR shipment/procurement registers, Title Case headers)",
        "expected_sub_domain": LOGISTICS,
        "flaw_injected": (
            "natural-language headers invisible to snake_case matchers + mixed-type freight cost strings "
            "('Freight Included in Commodity Cost') + duplicate (vendor, PO / SO #, line value) groups"
        ),
        "expected_detection": (
            "routes supply_chain on natural-language shipment columns; SC_FINDING_03 OTIF on "
            "Scheduled-vs-Delivered date pair; SC_FINDING_16 mixed-type freight + duplicate doc/amount groups"
        ),
        "rows": [
            {"Shipment Mode": "Air", "Scheduled Delivery Date": "06/10/2026", "Delivered to Client Date": "06/15/2026", "Vendor": "WORLD_MED_SUPPLY", "PO / SO #": "SO-1001", "Freight Cost (USD)": "Freight Included in Commodity Cost", "Line Item Value": 4567.89, "Line Item Quantity": 1000, "Country": "Vietnam", "Vendor INCO Term": "CIF", "Lead Time (Days)": 5.0},
            {"Shipment Mode": "Air", "Scheduled Delivery Date": "07/01/2026", "Delivered to Client Date": "07/09/2026", "Vendor": "WORLD_MED_SUPPLY", "PO / SO #": "SO-1001", "Freight Cost (USD)": "Freight Included in Commodity Cost", "Line Item Value": 4567.89, "Line Item Quantity": 1000, "Country": "Vietnam", "Vendor INCO Term": "CIF", "Lead Time (Days)": 8.0},
            {"Shipment Mode": "Air", "Scheduled Delivery Date": "05/04/2026", "Delivered to Client Date": "05/01/2026", "Vendor": "WORLD_MED_SUPPLY", "PO / SO #": "SO-1001", "Freight Cost (USD)": "Freight Included in Commodity Cost", "Line Item Value": 1203.40, "Line Item Quantity": 500, "Country": "Nigeria", "Vendor INCO Term": "CIF", "Lead Time (Days)": 3.0},
            {"Shipment Mode": "Air", "Scheduled Delivery Date": "08/12/2026", "Delivered to Client Date": "08/09/2026", "Vendor": "WORLD_MED_SUPPLY", "PO / SO #": "SO-1002", "Freight Cost (USD)": "Freight Included in Commodity Cost", "Line Item Value": 3300.00, "Line Item Quantity": 2000, "Country": "Nigeria", "Vendor INCO Term": "CIF", "Lead Time (Days)": 4.0},
            {"Shipment Mode": "Air", "Scheduled Delivery Date": "09/05/2026", "Delivered to Client Date": "09/07/2026", "Vendor": "PHARMA_LOG", "PO / SO #": "SO-1002", "Freight Cost (USD)": 850.25, "Line Item Value": 3300.00, "Line Item Quantity": 2000, "Country": "Haiti", "Vendor INCO Term": "EXW", "Lead Time (Days)": 2.0},
            {"Shipment Mode": "Truck", "Scheduled Delivery Date": "10/02/2026", "Delivered to Client Date": "10/06/2026", "Vendor": "PHARMA_LOG", "PO / SO #": "SO-1003", "Freight Cost (USD)": 120.00, "Line Item Value": 981.22, "Line Item Quantity": 300, "Country": "Haiti", "Vendor INCO Term": "EXW", "Lead Time (Days)": 6.0},
            {"Shipment Mode": "Truck", "Scheduled Delivery Date": "04/15/2026", "Delivered to Client Date": "04/12/2026", "Vendor": "PHARMA_LOG", "PO / SO #": "SO-1003", "Freight Cost (USD)": 310.40, "Line Item Value": 1980.30, "Line Item Quantity": 800, "Country": "Zambia", "Vendor INCO Term": "EXW", "Lead Time (Days)": 3.0},
            {"Shipment Mode": "Truck", "Scheduled Delivery Date": "03/20/2026", "Delivered to Client Date": "03/20/2026", "Vendor": "PHARMA_LOG", "PO / SO #": "SO-1004", "Freight Cost (USD)": 55.00, "Line Item Value": 2210.10, "Line Item Quantity": 800, "Country": "Zambia", "Vendor INCO Term": "FCA", "Lead Time (Days)": 1.0},
            {"Shipment Mode": "Truck", "Scheduled Delivery Date": "03/25/2026", "Delivered to Client Date": "03/26/2026", "Vendor": "PHARMA_LOG", "PO / SO #": "SO-1004", "Freight Cost (USD)": 99.99, "Line Item Value": 2210.10, "Line Item Quantity": 120, "Country": "Rwanda", "Vendor INCO Term": "FCA", "Lead Time (Days)": 1.5},
            {"Shipment Mode": "Truck", "Scheduled Delivery Date": "04/01/2026", "Delivered to Client Date": "04/01/2026", "Vendor": "GLOBAL_HEALTH_CORP", "PO / SO #": "SO-1005", "Freight Cost (USD)": 1400.00, "Line Item Value": 1099.99, "Line Item Quantity": 450, "Country": "Rwanda", "Vendor INCO Term": "CIF", "Lead Time (Days)": 4.0},
            {"Shipment Mode": "Ocean", "Scheduled Delivery Date": "05/05/2026", "Delivered to Client Date": "05/05/2026", "Vendor": "GLOBAL_HEALTH_CORP", "PO / SO #": "SO-1005", "Freight Cost (USD)": 220.15, "Line Item Value": 3245.60, "Line Item Quantity": 1500, "Country": "Tanzania", "Vendor INCO Term": "CIF", "Lead Time (Days)": 5.0},
            {"Shipment Mode": "Ocean", "Scheduled Delivery Date": "06/18/2026", "Delivered to Client Date": "06/18/2026", "Vendor": "GLOBAL_HEALTH_CORP", "PO / SO #": "SO-1006", "Freight Cost (USD)": 780.30, "Line Item Value": 812.34, "Line Item Quantity": 90, "Country": "Tanzania", "Vendor INCO Term": "CIF", "Lead Time (Days)": 2.0},
            {"Shipment Mode": "Ocean", "Scheduled Delivery Date": "07/22/2026", "Delivered to Client Date": "07/23/2026", "Vendor": "GLOBAL_HEALTH_CORP", "PO / SO #": "SO-1007", "Freight Cost (USD)": 105.00, "Line Item Value": 1590.00, "Line Item Quantity": 600, "Country": "Mozambique", "Vendor INCO Term": "EXW", "Lead Time (Days)": 3.5},
            {"Shipment Mode": "Ocean", "Scheduled Delivery Date": "08/30/2026", "Delivered to Client Date": "08/30/2026", "Vendor": "GLOBAL_HEALTH_CORP", "PO / SO #": "SO-1008", "Freight Cost (USD)": 430.00, "Line Item Value": 2640.75, "Line Item Quantity": 700, "Country": "Mozambique", "Vendor INCO Term": "EXW", "Lead Time (Days)": 1.0},
        ],
        "verify": _verify_scms_style,
    },
    {
        "dataset_name": "dataco_style_late_delivery_shipping_panel",
        "modeled_after": "DataCo Smart Supply Chain (real-vs-scheduled shipping days, Late_delivery_risk, negative Benefit per order)",
        "expected_sub_domain": LOGISTICS,
        "flaw_injected": (
            "56.25% of shipments take longer than scheduled (real 3.69d vs scheduled 2.44d) while the "
            "self-reported Late_delivery_risk flag disagrees on 2/16 rows; 18.75% loss-making orders "
            "under natural-language headers that previously scored zero"
        ),
        "expected_detection": (
            "SC_FINDING_15 duration-pair OTIF (late share 56.25%, flag inconsistency 1+1) + "
            "SC_FINDING_16 negative-order share 18.75%"
        ),
        "rows": [
            {"Days for shipping (real)": 4, "Days for shipment (scheduled)": 2, "Late_delivery_risk": 1, "Delivery Status": "Late delivery", "Benefit per order": 214.30, "Vendor": "supplier_0", "Order Region": "EMEA", "order date (DateOrders)": "2026-01-11 00:00:00", "Market": "Europe", "Order Item Quantity": 1},
            {"Days for shipping (real)": 6, "Days for shipment (scheduled)": 3, "Late_delivery_risk": 1, "Delivery Status": "Late delivery", "Benefit per order": -91.15, "Vendor": "supplier_1", "Order Region": "APAC", "order date (DateOrders)": "2026-02-12 00:00:00", "Market": "Pacific Asia", "Order Item Quantity": 2},
            {"Days for shipping (real)": 5, "Days for shipment (scheduled)": 2, "Late_delivery_risk": 1, "Delivery Status": "Late delivery", "Benefit per order": 45.00, "Vendor": "supplier_2", "Order Region": "EMEA", "order date (DateOrders)": "2026-03-13 00:00:00", "Market": "Europe", "Order Item Quantity": 3},
            {"Days for shipping (real)": 4, "Days for shipment (scheduled)": 3, "Late_delivery_risk": 1, "Delivery Status": "Late delivery", "Benefit per order": 88.20, "Vendor": "supplier_3", "Order Region": "APAC", "order date (DateOrders)": "2026-04-14 00:00:00", "Market": "Pacific Asia", "Order Item Quantity": 4},
            {"Days for shipping (real)": 7, "Days for shipment (scheduled)": 2, "Late_delivery_risk": 0, "Delivery Status": "Late delivery", "Benefit per order": -100.00, "Vendor": "supplier_0", "Order Region": "EMEA", "order date (DateOrders)": "2026-05-15 00:00:00", "Market": "Europe", "Order Item Quantity": 5},
            {"Days for shipping (real)": 5, "Days for shipment (scheduled)": 3, "Late_delivery_risk": 1, "Delivery Status": "Late delivery", "Benefit per order": 12.40, "Vendor": "supplier_1", "Order Region": "APAC", "order date (DateOrders)": "2026-06-16 00:00:00", "Market": "Pacific Asia", "Order Item Quantity": 1},
            {"Days for shipping (real)": 6, "Days for shipment (scheduled)": 4, "Late_delivery_risk": 1, "Delivery Status": "Late delivery", "Benefit per order": -178.50, "Vendor": "supplier_2", "Order Region": "EMEA", "order date (DateOrders)": "2026-07-17 00:00:00", "Market": "Europe", "Order Item Quantity": 2},
            {"Days for shipping (real)": 3, "Days for shipment (scheduled)": 1, "Late_delivery_risk": 1, "Delivery Status": "Late delivery", "Benefit per order": 65.00, "Vendor": "supplier_3", "Order Region": "APAC", "order date (DateOrders)": "2026-08-18 00:00:00", "Market": "Pacific Asia", "Order Item Quantity": 3},
            {"Days for shipping (real)": 5, "Days for shipment (scheduled)": 2, "Late_delivery_risk": 1, "Delivery Status": "Late delivery", "Benefit per order": 23.10, "Vendor": "supplier_0", "Order Region": "EMEA", "order date (DateOrders)": "2026-09-19 00:00:00", "Market": "Europe", "Order Item Quantity": 4},
            {"Days for shipping (real)": 2, "Days for shipment (scheduled)": 2, "Late_delivery_risk": 0, "Delivery Status": "Shipping on time", "Benefit per order": 76.50, "Vendor": "supplier_1", "Order Region": "APAC", "order date (DateOrders)": "2026-01-20 00:00:00", "Market": "Pacific Asia", "Order Item Quantity": 5},
            {"Days for shipping (real)": 1, "Days for shipment (scheduled)": 2, "Late_delivery_risk": 0, "Delivery Status": "Advance shipping", "Benefit per order": 55.25, "Vendor": "supplier_2", "Order Region": "EMEA", "order date (DateOrders)": "2026-02-21 00:00:00", "Market": "Europe", "Order Item Quantity": 1},
            {"Days for shipping (real)": 2, "Days for shipment (scheduled)": 2, "Late_delivery_risk": 1, "Delivery Status": "Shipping on time", "Benefit per order": 10.00, "Vendor": "supplier_3", "Order Region": "APAC", "order date (DateOrders)": "2026-03-22 00:00:00", "Market": "Pacific Asia", "Order Item Quantity": 2},
            {"Days for shipping (real)": 4, "Days for shipment (scheduled)": 4, "Late_delivery_risk": 0, "Delivery Status": "Shipping on time", "Benefit per order": 44.40, "Vendor": "supplier_0", "Order Region": "EMEA", "order date (DateOrders)": "2026-04-23 00:00:00", "Market": "Europe", "Order Item Quantity": 3},
            {"Days for shipping (real)": 0, "Days for shipment (scheduled)": 1, "Late_delivery_risk": 0, "Delivery Status": "Advance shipping", "Benefit per order": 150.00, "Vendor": "supplier_1", "Order Region": "APAC", "order date (DateOrders)": "2026-05-24 00:00:00", "Market": "Pacific Asia", "Order Item Quantity": 4},
            {"Days for shipping (real)": 2, "Days for shipment (scheduled)": 3, "Late_delivery_risk": 0, "Delivery Status": "Advance shipping", "Benefit per order": 68.10, "Vendor": "supplier_2", "Order Region": "EMEA", "order date (DateOrders)": "2026-06-25 00:00:00", "Market": "Europe", "Order Item Quantity": 5},
            {"Days for shipping (real)": 3, "Days for shipment (scheduled)": 3, "Late_delivery_risk": 0, "Delivery Status": "Shipping on time", "Benefit per order": 90.60, "Vendor": "supplier_3", "Order Region": "APAC", "order date (DateOrders)": "2026-07-26 00:00:00", "Market": "Pacific Asia", "Order Item Quantity": 1},
        ],
        "verify": _verify_dataco_style,
    },
]

# Flaw types that MUST be covered across the suite (mission ground truth).
REQUIRED_FLAW_COVERAGES: dict[str, str] = {
    "stockout zero-sales": "censorship",
    "post-inspection leakage": "scrap_tag / recall_flag leakage",
    "random split": "run-to-failure GroupKFold violation",
    "sensor impossible": "impossible physical values",
    "ragged": "ragged sensor intervals",
    "OTIF denominator": "OTIF self-report denominator error",
    "negative demurrage": "impossible duration values",
    "cycle-count": "cycle-count mismatch",
    "unit-of-measure": "UoM mix",
    "negative inventory": "phantom on-hand",
    "surviving-machine": "survivorship bias",
    "negative lead time": "negative lead time",
    "bullwhip": "bullwhip order variance",
    "class imbalance": "extreme defect imbalance",
    # Round-3 supply-chain P1 capabilities (S1-S5):
    "excursion": "cold-chain 2-8C temperature excursion band gate",
    "early-delivery": "OTIF MABD early-arrival misses (early != on-time)",
    "cpk": "SPC process capability audit (Cpk < 1.33)",
    "mean-shift": "bullwhip mean-normalization negative control",
    "lumpy": "lumpy/intermittent demand Croston/SBA steering",
    # Round-5 real-data capabilities (natural-language schemas + value sniffing):
    "natural-language": "Title Case natural-language header normalization",
    "mixed-type": "mixed-type freight cost strings",
    "duplicate (vendor": "duplicate (vendor, PO / SO #, line value) groups",
    "vs scheduled": "real-vs-scheduled shipping days OTIF",
    "flag disagrees": "self-reported Late_delivery_risk flag disagrees",
}


@pytest.mark.parametrize("ds", SWARM_SC_DATASETS, ids=lambda d: d["dataset_name"])
def test_swarm_supply_chain_datasets(ds: dict[str, Any]) -> None:
    """End-to-end: route -> sub-domain -> gates -> findings -> injected-flaw detection."""
    orchestrator = HarnessOrchestrator()
    resp = orchestrator.orchestrate(
        OrchestrationRequest(
            dataset_name=ds["dataset_name"],
            rows=ds["rows"],
            metadata=ds.get("metadata", {}),
        )
    )

    # --- Routing ground truth ---
    assert resp.routing_decision.primary_industry == IndustryType.SUPPLY_CHAIN
    scores = resp.routing_decision.scores
    assert scores["supply_chain"] == max(scores.values()), f"scores={scores}"
    assert resp.routing_decision.confidence >= 0.45

    # --- Direct harness affinity ---
    profile = profile_tabular_data(ds["dataset_name"], ds["rows"], metadata=ds.get("metadata", {}))
    sc_harness = SupplyChainHarness()
    sc_affinity = sc_harness.detect_affinity(profile)
    assert sc_affinity >= 0.5, f"low SC affinity {sc_affinity} for {ds['dataset_name']}"

    payload = resp.primary_harness
    assert payload.industry == IndustryType.SUPPLY_CHAIN
    assert payload.sub_domain == ds["expected_sub_domain"]

    # --- Payload structure ---
    assert len(payload.analysis_angles) == 6
    assert len(payload.quality_gates) == 6
    assert len(payload.what_is_critical) >= 1
    assert len(payload.what_to_ignore) >= 1
    assert len(payload.real_data_findings) >= 2
    assert len(payload.step_by_step_workflow) >= 6
    assert "SUPPLY_CHAIN" in payload.system_prompt_directive

    # --- NO-FABRICATION invariant (Round 5, P0-2): every guidance entry may
    # only list columns that actually exist in THIS dataset ---
    ds_columns = {k for r in ds["rows"] for k in r}
    for fg in (*payload.what_is_critical, *payload.what_to_ignore):
        assert set(fg.matched_columns) <= ds_columns, (
            f"{ds['dataset_name']}: guidance pattern {fg.field_pattern!r} lists "
            f"non-existent columns {set(fg.matched_columns) - ds_columns}"
        )

    # --- Dataset shape guards (8-20 rows, 8-14 columns) ---
    assert 8 <= len(ds["rows"]) <= 20
    col_count = len({k for r in ds["rows"] for k in r})
    assert 8 <= col_count <= 14

    # --- Dataset-specific behavioral ground truth (flaw detection) ---
    gate_map = {g.gate_id: g for g in payload.gate_results}
    findings_map = {f.finding_id: f for f in payload.real_data_findings}
    verifier: Callable[..., None] = ds["verify"]
    verifier(payload, gate_map, findings_map)


def test_swarm_dataset_catalogue_integrity() -> None:
    """23 distinct datasets, distinct famous sources, full sub-domain coverage."""
    assert len(SWARM_SC_DATASETS) == 23
    names = [d["dataset_name"] for d in SWARM_SC_DATASETS]
    assert len(set(names)) == 23
    sources = [d["modeled_after"] for d in SWARM_SC_DATASETS]
    assert len(set(sources)) == 23
    sub_domains = {d["expected_sub_domain"] for d in SWARM_SC_DATASETS}
    assert sub_domains == {INVENTORY, LOGISTICS, MANUFACTURING}
    # Every dataset declares both the injected flaw and the expected detection.
    for d in SWARM_SC_DATASETS:
        assert d["flaw_injected"]
        assert d["expected_detection"]
        assert callable(d["verify"])


def test_swarm_flaw_coverage_complete() -> None:
    """All mission-mandated flaw types are exercised somewhere in the suite."""
    all_flaws = " || ".join(d["flaw_injected"] for d in SWARM_SC_DATASETS).lower()
    for needle, label in REQUIRED_FLAW_COVERAGES.items():
        assert needle.lower() in all_flaws, f"flaw coverage gap: {label} ({needle})"


# ---------------------------------------------------------------------------
# P0-2 NO-FABRICATION INVARIANT (Round 5): on anonymous col_1..col_N schemas
# the compiled directive previously FABRICATED a match - the old fallback
# presented col_1, col_2, col_3 as "Matched" by the pattern
# (sku_id|warehouse_id|on_hand_inventory|lead_time) when nothing matched
# (caught live on the raw NASA C-MAPSS run in the real-data validation).
# For anonymous schemas NO what_is_critical / what_to_ignore entry may list
# matched columns, and the directive must render the honest
# '_(pattern match)_' no-column form instead of inventing matches.
# ---------------------------------------------------------------------------
def test_no_fabrication_on_anonymous_col_n_schema() -> None:
    rows = [
        {f"col_{i}": round(1.0 + (j * 13 + i * 7) % 97, 2) + 0.01 * j for i in range(1, 13)}
        for j in range(14)
    ]
    profile = profile_tabular_data("anonymous_sensor_matrix", rows)
    harness = SupplyChainHarness()
    payload = harness.build_harness_payload(profile, rows)

    # Invariant 1: NO guidance entry claims any matched column.
    for fg in (*payload.what_is_critical, *payload.what_to_ignore):
        assert fg.matched_columns == [], (
            f"anonymous schema fabricated matched columns {fg.matched_columns} "
            f"for pattern {fg.field_pattern!r}"
        )
    assert len(payload.what_is_critical) >= 1  # honest fallback entry still present
    assert len(payload.what_to_ignore) >= 1

    # Invariant 2: the directive renders the honest no-column form.
    directive = payload.system_prompt_directive
    assert "_(pattern match)_" in directive
    assert "(Matched: `col_1`" not in directive
    assert "Matched: `col_1`, `col_2`, `col_3`" not in directive
    assert "No column in this dataset matched" in directive

    # Invariant 3: anonymous numeric telemetry must NOT be value-sniffed into
    # a monetary amount column (no entity/document/date context in the matrix).
    findings_map = {f.finding_id for f in payload.real_data_findings}
    assert "SC_FINDING_16_AMOUNT_INTEGRITY_AND_DUPLICATES" not in findings_map
    assert "SC_FINDING_17_BENFORD_FIRST_DIGIT_AUDIT" not in findings_map


def test_named_cmapss_schema_still_matches_real_columns_honestly() -> None:
    """Positive control: canonical names still match - and ONLY real columns."""
    rows = [
        {
            "unit_number": 1,
            "time_in_cycles": j + 1,
            "op_setting_1": -0.0007,
            "op_setting_2": 0.0001,
            "op_setting_3": 100.0,
            "sensor_2": 641.82,
            "rul": 200 - j,
        }
        for j in range(8)
    ]
    profile = profile_tabular_data("nasa_cmapss_style", rows)
    harness = SupplyChainHarness()
    payload = harness.build_harness_payload(profile, rows)

    ds_columns = {k for r in rows for k in r}
    crit_cols = {c for fg in payload.what_is_critical for c in fg.matched_columns}
    assert crit_cols, "canonical C-MAPSS names must match critical guidance"
    assert crit_cols <= ds_columns
    # The alias hook lists unit_number (a unit_id-equivalent entity key).
    assert "unit_number" in crit_cols
    # Directive shows real matched names, not the anonymous fabrication form.
    assert "Matched: `unit_number`" in payload.system_prompt_directive


# ---------------------------------------------------------------------------
# R7 (Round 7, P1.10): supply-chain conventions hardening — per-retailer OTIF
# profiles (Walmart Collect-Ready is a NAMED profile, default 95% provisional),
# Cpk/OEE convention labels, censored-fleet RUL warning, deseasonalised
# SKU/location bullwhip, stockout zeros as censored demand.
# ---------------------------------------------------------------------------
def _r7_otif_rows() -> list[dict[str, Any]]:
    """Clean on-time in-full shipments (all inside the 1-day MABD pre-window)."""
    rows: list[dict[str, Any]] = []
    for i in range(10):
        rows.append(
            {
                "shipment_id": f"SHP_R7_{i:02d}",
                "supplier_id": "SUP_R7_01",
                "promised_date": f"2026-04-{10 + i:02d}",
                "actual_delivery_date": f"2026-04-{10 + i:02d}",
                "ordered_qty": 100 + i,
                "delivered_qty": 100 + i,
                "otif_flag": 1,
                "lead_time_days": 4.0,
                "unit_cost_usd": 2.0,
            }
        )
    return rows


def test_r7_otif_default_target_is_95_provisional_confirm_retailer_profile() -> None:
    """P1.10(3a): with no declared retailer profile the OTIF target is 95%
    PROVISIONAL ('confirm retailer profile'); the Walmart Collect-Ready 98%/95%
    figures survive only as a NAMED profile, never a universal benchmark."""
    harness = SupplyChainHarness()
    profile = profile_tabular_data("otif_r7_no_retailer_profile", _r7_otif_rows())
    payload = harness.build_harness_payload(profile, _r7_otif_rows())
    otif_f = next(
        f
        for f in payload.real_data_findings
        if f.finding_id == "SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"
    )

    targets = otif_f.metric_value["benchmark_targets"]
    assert targets["profile"] == "provisional_default"
    assert targets["on_time_pct"] == 95.0
    assert targets["in_full_pct"] == 95.0
    assert "target 95% provisional, confirm retailer profile" in targets["source"]
    assert "Walmart Collect-Ready named profile only" in targets["source"]
    assert "not encoded as facts" in targets["source"]
    assert "target 95% provisional - confirm retailer profile" in otif_f.interpretation
    assert "per-retailer" in otif_f.interpretation
    assert "Walmart Collect-Ready named profile, not a universal benchmark" in otif_f.interpretation


def test_r7_otif_walmart_collect_ready_is_a_named_profile() -> None:
    """P1.10(3a): declaring `otif_retailer_profile` = walmart_collect_ready selects
    the named 98/95/3% profile - parameterized, retailer-specific, and labeled as
    such (not 'the' OTIF benchmark)."""
    harness = SupplyChainHarness()
    profile = profile_tabular_data(
        "otif_r7_walmart_profile",
        _r7_otif_rows(),
        metadata={"otif_retailer_profile": "walmart_collect_ready"},
    )
    payload = harness.build_harness_payload(profile, _r7_otif_rows())
    otif_f = next(
        f
        for f in payload.real_data_findings
        if f.finding_id == "SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"
    )

    targets = otif_f.metric_value["benchmark_targets"]
    assert targets["profile"] == "walmart_collect_ready"
    assert targets["on_time_pct"] == 98.0
    assert targets["in_full_pct"] == 95.0
    assert targets["fine_pct_of_cogs"] == 3.0
    assert "NAMED profile, not a universal benchmark" in targets["source"]
    assert "Walmart Collect-Ready (named retailer profile)" in otif_f.interpretation

    # Explicit numeric overrides without a retailer profile are labeled
    # user-declared, and the Walmart profile is still not asserted as universal.
    profile_custom = profile_tabular_data(
        "otif_r7_custom_target",
        _r7_otif_rows(),
        metadata={"otif_on_time_target_pct": 92.0},
    )
    payload_custom = harness.build_harness_payload(profile_custom, _r7_otif_rows())
    otif_custom = next(
        f
        for f in payload_custom.real_data_findings
        if f.finding_id == "SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK"
    )
    targets_custom = otif_custom.metric_value["benchmark_targets"]
    assert targets_custom["on_time_pct"] == 92.0
    assert targets_custom["profile"] == "provisional_default"
    assert "user-declared OTIF targets" in targets_custom["source"]


def test_r7_stockout_zeros_are_censored_demand_not_outliers() -> None:
    """P1.10(3e): stockout-period zeros are framed as right-censored demand that
    understates true demand — never as 'outliers' to drop."""
    harness = SupplyChainHarness()
    rows: list[dict[str, Any]] = []
    for i in range(12):
        stockout = i % 3 == 0
        rows.append(
            {
                "sku_id": "SKU_R7_A1",
                "week": f"2026-W{i + 1:02d}",
                "on_hand_inventory": 0 if stockout else 80 + i,
                "customer_demand": 0 if stockout else 45 + (i % 5),
                "order_qty": 50,
            }
        )
    profile = profile_tabular_data("retail_demand_r7_stockouts", rows)
    payload = harness.build_harness_payload(profile, rows)
    so = next(
        f
        for f in payload.real_data_findings
        if f.finding_id == "SC_FINDING_02_STOCKOUT_CENSORSHIP_BIAS"
    )
    assert "censored" in so.interpretation.lower() or "censorship" in so.title.lower()
    assert "understates" in so.interpretation
    assert "outlier" not in so.interpretation.lower()
    assert "imputed demand" in so.recommended_action
    # And the censored-demand framing is not called outlier treatment anywhere
    # in the compiled guidance text for this stockout panel.
    guidance_text = "\n".join(
        [*(fg.reason for fg in payload.what_to_ignore), *(fg.reason for fg in payload.what_is_critical)]
    )
    assert "outlier" not in guidance_text.lower()
