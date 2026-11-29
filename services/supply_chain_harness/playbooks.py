"""Deep Supply Chain, Logistics & Manufacturing domain playbooks.

Covers:
1. inventory_optimization_and_replenishment (ABC-XYZ segmentation, Dynamic Safety Stock & Reorder Point [ROP] under demand + lead-time variance, Stockout demand censorship, Bullwhip ratio)
2. logistics_otif_and_supplier_lead_time (OTIF [On-Time In-Full], supplier lead-time variability, detention/demurrage, freight lane cost-per-unit, multi-echelon transit bottlenecks)
3. manufacturing_quality_oee_and_predictive_maintenance (Bosch Production Line station-path sequences, NASA C-MAPSS piecewise-linear RUL capping at 125 cycles, OEE = Availability x Performance x Quality, run-to-failure GroupKFold)
"""

from __future__ import annotations

from typing import Any

from libs.harness_core.models import (
    AnalysisAngle,
    CompetitionInsight,
    CriticalityLevel,
    QualityGate,
)

SUB_DOMAINS: dict[str, dict[str, Any]] = {
    "inventory_optimization_and_replenishment": {
        "name": "Inventory Optimization, ABC-XYZ Segmentation & Replenishment",
        "description": (
            "SKU-warehouse inventory control focusing on ABC-XYZ volume/volatility segmentation, "
            "stochastic Safety Stock and Reorder Point (ROP) calculation under joint demand and "
            "lead-time uncertainty, stockout demand censorship recovery, and Bullwhip amplification."
        ),
        "keywords": {
            "inventory",
            "on_hand",
            "on_hand_inventory",
            "on_hand_qty",
            "stock",
            "stockout",
            "stockout_flag",
            "safety_stock",
            "reorder_point",
            "rop",
            "eoq",
            "order_qty",
            "replenishment",
            "backorder",
            "backorder_qty",
            "fill_rate",
            "service_level",
            "days_of_supply",
            "inventory_turns",
            "holding_cost",
            "shrinkage",
            "sku",
            "sku_id",
            "warehouse",
            "warehouse_id",
            "dc_id",
            "uom",
            "unit_of_measure",
        },
        "workflow": [
            "Audit Unit-of-Measure (UoM) & Bill-of-Materials (BoM) Consistency: Normalize all on-hand, order, and demand quantities into a single base UoM (e.g. EA vs CASE vs PALLET) before aggregating across SKUs or distribution centers.",
            "Uncensor Stockout-Constrained Demand: Identify periods where `on_hand_inventory == 0` or `stockout_flag == 1`; impute true unconstrained latent demand rather than treating zero-inventory sales caps as true customer demand.",
            "Execute Dual ABC-XYZ Matrix Segmentation: Classify SKUs along Value/Volume contribution (Pareto ABC: Top 80% / 15% / 5%) and Demand Coefficient of Variation `CV = sigma_D / mu_D` (XYZ: Smooth, Erratic, Lumpy/Intermittent).",
            "Compute Joint-Variance Dynamic Safety Stock & ROP: Calculate `Safety_Stock = Z_alpha * sqrt(L * sigma_D^2 + mu_D^2 * sigma_L^2)` and `ROP = mu_D * L + Safety_Stock` explicitly incorporating both demand variance (`sigma_D^2`) and supplier lead-time variance (`sigma_L^2`).",
            "Quantify Multi-Echelon Bullwhip Ratio: Compare the MEAN-NORMALIZED replenishment order amplification against customer sell-through (`BWR = (Var(Order)/Mean(Order)^2) / (Var(Demand)/Mean(Demand)^2)`) grouped by echelon and SKU, diagnosing batching (zero-order share), promotional forward-buying, forecast updating, and shortage gaming; a pure order mean-shift must NOT be counted as amplification. Compute BWR at SKU/location level on DESEASONALISED data - aggregation and seasonality mask bullwhip (Cachon et al.), so an aggregate-level 'no bullwhip' reading is uninformative.",
            "Differentiate Service Levels by ABC-XYZ Class: Key the safety-stock z-score off `abc_class` (A: 99% CSL / z=2.33, B: 97.5% / 1.96, C: 95% / 1.65), track per-SKU fill rate `beta = sum(delivered_qty)/sum(ordered_qty)`, and steer lumpy/intermittent SKUs (zero-demand share >= 40%, ADI >= 1.32 on the Syntetos-Boylan grid) to Croston/SBA forecasts instead of the normal-approximation formula.",
            "Optimize Working Capital vs Fill-Rate Frontier: Simulate cycle service level (CSL) and item fill rate against inventory holding cost, dead/obsolete stock exposure (SLOB), and minimum order quantity (MOQ) constraints.",
        ],
    },
    "logistics_otif_and_supplier_lead_time": {
        "name": "Logistics, OTIF Performance & Supplier Lead-Time Reliability",
        "description": (
            "Inbound/outbound shipment analytics covering On-Time In-Full (OTIF) decompose, "
            "supplier lead-time mean vs tail variability (p95 - p50), carrier lane transit drift, "
            "freight cost per unit/ton-mile, and detention/demurrage bottlenecks."
        ),
        "keywords": {
            "shipment",
            "shipment_id",
            "carrier",
            "carrier_id",
            "supplier",
            "supplier_id",
            "vendor",
            "lead_time",
            "lead_time_days",
            "transit_time",
            "otif",
            "on_time",
            "in_full",
            "promised_date",
            "delivery_date",
            "ship_date",
            "po_id",
            "purchase_order",
            "freight",
            "freight_cost",
            "lane",
            "origin",
            "destination",
            "demurrage",
            "detention",
            "dock",
            "customs",
            "route",
        },
        "workflow": [
            "Validate Chronological Milestone Ordering: Verify `order_date <= ship_date <= delivery_date` and flag negative lead-time or timezone/EDI timestamp inversion records.",
            "Decompose OTIF into Orthogonal Root Causes: Break On-Time In-Full (`OTIF = On_Time_Flag * In_Full_Flag`) into Supplier Production Delay, Carrier Transit Delay, Short-Shipped Quantity (`delivered_qty < ordered_qty`), and Receiving Dock Bottlenecks.",
            "Score On-Time Against the MABD Delivery Window: Arrivals EARLIER than the allowed pre-window (at most 1 day by default, or per `earliest_allowed_date`) count as On-Time MISSES just like late arrivals (Walmart standard). Benchmark against the retailer's declared OTIF profile - the 98% on-time / 95% in-full figures are the Walmart Collect-Ready NAMED profile, not a universal benchmark (Walmart prepaid is reported ~90% on-time; Target/Amazon windows and penalty shapes differ); without a declared profile use target 95% provisional and confirm the retailer profile - and quantify the 3%-of-COGS (Walmart-profile) chargeback exposure on every missed order.",
            "Enforce the Cold-Chain Temperature Band: For reefer/pharma/vaccine lanes, verify every product temperature reading against the +2 to +8 C storage band (WHO/PAHO/CDC), accumulate excursion-minutes per container/shipment, and require documented disposition of excursed lots before release.",
            "Profile Supplier Lead-Time Distribution & Tail Risk: Measure both mean lead time (`mu_L`), standard deviation (`sigma_L`), and tail buffer (`p95_lead_time - promised_lead_time`) per supplier-SKU-lane.",
            "Analyze Carrier & Lane Cost-to-Serve Efficiency: Normalize freight expenditure by weight/volume and distance (`cost_per_kg_km`), isolating spot-market expedition surcharges and accessorial detention/demurrage fees.",
            "Model Arrival Delay Propagation: Predict shipment tardiness (`max(0, actual_delivery - promised_delivery)`) using only pre-dispatch and in-transit milestone features available at prediction origin.",
            "Feed Empirical Lead-Time Moments into ERP Parameters: Update static ERP planned lead times with empirical rolling `(mu_L, sigma_L)` estimates to prevent premature or late PO triggers.",
        ],
    },
    "manufacturing_quality_oee_and_predictive_maintenance": {
        "name": "Manufacturing Quality, OEE & Predictive Maintenance (RUL)",
        "description": (
            "Production line quality and equipment reliability covering Bosch-style station-path "
            "routing and delta-timestamp defect detection, NASA C-MAPSS piecewise-linear Remaining "
            "Useful Life (RUL) estimation, OEE (Availability x Performance x Quality), and strict "
            "machine/unit GroupKFold validation."
        ),
        "keywords": {
            "machine",
            "machine_id",
            "unit_id",
            "engine_id",
            "equipment",
            "station",
            "station_id",
            "line_id",
            "cycle",
            "cycles",
            "rul",
            "remaining_useful_life",
            "oee",
            "downtime",
            "availability",
            "scrap",
            "defect",
            "yield",
            "first_pass_yield",
            "rework",
            "failure",
            "mtbf",
            "mttr",
            "tool_wear",
            "torque",
            "rpm",
            "spindle",
            "lot_id",
            "batch_id",
        },
        "workflow": [
            "Enforce Unit / Machine / Lot GroupKFold Isolation: Group all run-to-failure trajectories by `unit_id`, `machine_id`, or `batch_id` so degradation cycles from the same physical asset never span train and validation splits.",
            "Quarantine Post-Inspection & Post-Failure Leakage: Remove ex-post quality disposition codes (`scrap_reason_code`, `warranty_claim_date`, `post_failure_repair_cost`, `recall_batch_flag`) when predicting in-line defect probability or RUL.",
            "Reconstruct Station-Path Topology & Cycle-Time Deltas: Following Bosch winning playbooks, encode the exact sequence of manufacturing stations visited (`station_path_hash`), entry/exit timestamp deltas, and same-station sequential part runs.",
            "Normalize Sensor Telemetry by Operating Regime: Following NASA C-MAPSS winning playbooks, cluster operational settings (speed, load, ambient pressure/temp) and z-score normalize sensor channels within each operating regime before computing degradation slopes.",
            "Apply Piecewise-Linear RUL Target Capping: Cap early-life Remaining Useful Life targets at an upper plateau (`RUL_capped = min(RUL, 125)`) so models focus capacity on active degradation phases rather than healthy baseline noise. Censored-fleet check: the NASA C-MAPSS train set carries ALL units to failure, but real maintenance extracts usually contain only failed/serviced units - if only failed/serviced units are in the extract, survivorship bias makes fleet-level RUL unrepresentative; fleet-level RUL needs the censored (still-operating) fleet too.",
            "Audit Process Capability Against Spec Limits: Recompute `Cpk = min(USL - mu, mu - LSL) / (3 * sigma)` from USL/LSL columns rather than trusting reported indices; flag Cpk < 1.33 (critical below 1.0; 1.33 is a common industry convention - not NIST/universal - and presumes a stable, roughly normal process; 1.67 for safety-critical characteristics) and cross-check every `within_spec_flag` against recomputation (out-of-spec rows passed as within-spec are integrity violations).",
            "Decompose OEE Six Big Losses: Quantify `OEE = Availability * Performance * Quality`, isolating unplanned breakdown downtime, setup/changeover losses, minor micro-stops, reduced speed, startup scrap, and in-process rework.",
        ],
    },
}


FIELD_GUIDANCE_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "critical": [
        {
            "field_pattern": r"(sku|sku_id|item_id|part_id|material_id|warehouse_id|dc_id|plant_id|supplier_id|vendor_id|carrier_id|machine_id|unit_id|engine_id|station_id|line_id|po_id|shipment_id|lot_id|batch_id)",
            "criticality": CriticalityLevel.MANDATORY,
            "reason": (
                "Core supply chain, logistics, and manufacturing entity identifiers defining physical assets, "
                "SKU-location nodes, supplier lanes, and production routing hierarchies."
            ),
            "handling_instruction": (
                "Use composite keys (`(sku_id, warehouse_id)`, `(supplier_id, lane_id)`, `(unit_id, cycle)`) "
                "for all grouping, lag/rolling calculations, and `GroupKFold` cross-validation splits."
            ),
            "pitfalls": [
                "Splitting run-to-failure cycles of the same `unit_id` or `machine_id` across train and test sets.",
                "Aggregating inventory across warehouses without preserving node-level stockout censorship.",
            ],
        },
        {
            "field_pattern": r"(on_hand|inventory|stock|safety_stock|reorder_point|rop|order_qty|ordered_qty|delivered_qty|shipped_qty|backorder|demand|sales_qty|consumption|scrap_qty|defect_count)",
            "criticality": CriticalityLevel.MANDATORY,
            "reason": (
                "Physical quantity and flow variables governing inventory mass-balance invariants, "
                "fill-rate / In-Full calculation, Bullwhip amplification, and yield ratios."
            ),
            "handling_instruction": (
                "Verify unit-of-measure (UoM) homogeneity (`uom`), check mass-balance continuity "
                "(`Ending_Inv == Beginning_Inv + Receipts - Shipments - Adjustments`), and flag `on_hand == 0` "
                "periods where observed sales/shipments are right-censored by stockouts."
            ),
            "pitfalls": [
                "Equating observed shipments/sales during a stockout (`on_hand == 0`) with true unconstrained demand.",
                "Summing quantities across mixed units of measure (e.g., EA + CASE + KG) without UoM conversion factors.",
            ],
        },
        {
            "field_pattern": r"(lead_time|transit_time|cycle_time|downtime|mtbf|mttr|rul|remaining_useful_life|promised_date|delivery_date|ship_date|order_date|receipt_date|cycle|cycles)",
            "criticality": CriticalityLevel.MANDATORY,
            "reason": (
                "Temporal duration, milestone timestamps, and equipment degradation cycle counters driving "
                "OTIF, lead-time variance (`sigma_L^2`), safety stock buffers, and RUL survival modeling."
            ),
            "handling_instruction": (
                "Compute both mean (`mu_L`) and dispersion (`sigma_L`, `p95 - p50`) of lead times; verify "
                "non-negative durations (`delivery_date >= ship_date >= order_date`); cap early-life RUL "
                "at 125 cycles for piecewise-linear degradation modeling."
            ),
            "pitfalls": [
                "Using deterministic average lead time (`mu_L`) in safety stock formulas while ignoring lead-time variance (`sigma_L^2`).",
                "Allowing negative lead times from retroactive ERP PO edits to corrupt lead-time std estimates.",
            ],
        },
        {
            "field_pattern": r"(otif|on_time|in_full|fill_rate|stockout_flag|oee|availability|performance|quality|defect_flag|failure|is_failure|response|yield_rate)",
            "criticality": CriticalityLevel.MANDATORY,
            "reason": (
                "Primary supply chain, logistics, and manufacturing KPI targets and failure indicators."
            ),
            "handling_instruction": (
                "Evaluate extreme class imbalance in manufacturing defect detection (e.g., Bosch < 1% defect rate) "
                "using Matthews Correlation Coefficient (MCC) or PR-AUC rather than accuracy; decompose composite "
                "KPIs (`OTIF`, `OEE`) into their multiplicative components."
            ),
            "pitfalls": [
                "Using raw accuracy or uncalibrated 0.5 thresholds on 0.5% manufacturing defect rates.",
            ],
        },
        {
            "field_pattern": r"(uom|unit_of_measure|bom|conversion_factor|moq|lot_size|unit_cost|holding_cost|freight_cost|operating_setting|op_setting|tool_wear|torque|rpm|temperature|vibration|pressure)",
            "criticality": CriticalityLevel.RECOMMENDED,
            "reason": (
                "Operational constraints (UoM, MOQ, lot sizing, costs) and machine regime/sensor telemetry "
                "essential for cost-optimal replenishment and regime-normalized predictive maintenance."
            ),
            "handling_instruction": (
                "Normalize sensor telemetry conditional on `operating_setting` clusters; enforce `MOQ` and "
                "case-pack multiples when translating theoretical EOQ/ROP into actionable purchase orders."
            ),
            "pitfalls": [
                "Comparing raw sensor readings across different machine operating loads/speeds without regime normalization.",
            ],
        },
    ],
    "ignore": [
        {
            "field_pattern": r"(post_inspection_scrap|scrap_disposition|recall_flag|warranty_claim|post_failure_|repair_invoice|root_cause_after_fault|final_scrap_code|post_delivery_claim|scrap_tag|scrap_reason_code|recall_disposition)",
            "criticality": CriticalityLevel.IGNORE_OR_DROP,
            "reason": (
                "Post-failure, post-inspection, or post-delivery disposition fields recorded only AFTER "
                "a quality defect, machine breakdown, or shipment failure has occurred (100% target leakage!)."
            ),
            "handling_instruction": (
                "Drop immediately from predictive feature matrices for defect detection, RUL, or OTIF forecasting; "
                "use solely for historical root-cause Pareto charting."
            ),
            "pitfalls": [
                "Including `scrap_disposition_code` or `repair_duration` when predicting whether a part will fail inspection.",
            ],
        },
        {
            "field_pattern": r"(erp_print_seq|print_timestamp|edi_transmission_guid|label_barcode_hash|row_id|unnamed| pallet_sticker_uuid|wms_ui_theme)",
            "criticality": CriticalityLevel.IGNORE_OR_DROP,
            "reason": (
                "ERP/WMS document print sequence surrogates, barcode hashes, and UI/EDI transport metadata "
                "with no causal link to physical inventory, logistics, or equipment degradation."
            ),
            "handling_instruction": (
                "Drop from analytical and predictive models to prevent spurious split memorization."
            ),
            "pitfalls": [
                "Allowing GBDT models to overfit sequential `erp_print_seq` or `row_id` numbers.",
            ],
        },
    ],
}


ANALYSIS_ANGLES_LIBRARY: list[AnalysisAngle] = [
    AnalysisAngle(
        angle_id="SC_01_ABC_XYZ_AND_DYNAMIC_SAFETY_STOCK",
        title="ABC-XYZ Segmentation & Stochastic Safety Stock / Reorder Point (ROP) Optimization",
        business_question=(
            "Which SKU-warehouse nodes are over-buffered with slow-moving working capital (SLOB) versus "
            "under-protected against joint demand and supplier lead-time volatility?"
        ),
        methodology=(
            "Construct a 9-box ABC (revenue/volume Pareto 80/15/5%) by XYZ (demand `CV = sigma_D / mu_D`) "
            "matrix. Compute stochastic Safety Stock `SS = Z_alpha * sqrt(L_bar * sigma_D^2 + D_bar^2 * sigma_L^2)` "
            "and Reorder Point `ROP = D_bar * L_bar + SS`, comparing current on-hand buffers against target "
            "Cycle Service Level (CSL) and Fill Rate."
        ),
        statistical_or_domain_checks=[
            "Dual ABC-XYZ classification matrix and coefficient of variation `CV` per SKU-location",
            "Joint demand + lead-time variance safety stock comparison (`SS_actual - SS_optimal`)",
            "Dead / Slow-Moving / Obsolete (SLOB) inventory capital tie-up (`days_of_supply > 180`)",
        ],
        key_metrics=[
            "abc_xyz_service_level_gap",
            "optimal_safety_stock_delta_pct",
            "inventory_turnover_ratio",
            "days_inventory_outstanding_dio",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="SC_02_STOCKOUT_CENSORSHIP_AND_LOST_SALES",
        title="Stockout Demand Censorship Recovery & Lost-Sales Opportunity Audit",
        business_question=(
            "By how much do historical sales records understate true customer demand due to zero-inventory "
            "stockouts (`on_hand_inventory == 0`), and how much revenue is lost to stockouts?"
        ),
        methodology=(
            "Detect censored demand intervals where `on_hand_inventory <= 0` or `stockout_flag == 1` (or where "
            "`delivered_qty < ordered_qty`). Estimate unconstrained latent demand via censored Poisson/Tobit "
            "regression or pre-stockout velocity imputation before fitting replenishment models."
        ),
        statistical_or_domain_checks=[
            "Stockout frequency rate (`P(on_hand_inventory == 0)`) and censored demand share per SKU",
            "Censored vs uncensored mean demand ratio (`mu_D_uncensored / mu_D_observed`)",
            "Downward spiral audit: checking if stockout-depressed sales triggered ERP reorder-point reductions",
        ],
        key_metrics=[
            "stockout_rate_pct",
            "estimated_lost_sales_units",
            "censorship_demand_bias_pct",
            "item_fill_rate",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="SC_03_OTIF_AND_SUPPLIER_LEAD_TIME_TAIL_RISK",
        title="OTIF Root-Cause Decomposition & Supplier Lead-Time Tail Variability (p95 vs Promised)",
        business_question=(
            "Are delivery failures driven by supplier manufacturing tardiness, carrier transit delays, or "
            "short-shipped quantities, and which vendors exhibit extreme tail lead-time jitter?"
        ),
        methodology=(
            "Decompose `OTIF = On_Time * In_Full` across suppliers, carriers, and lanes. Audit the empirical "
            "distribution of `actual_lead_time - promised_lead_time`, quantifying lead-time variance `sigma_L^2`, "
            "IQR, and 95th-percentile tail delay (`p95_L - p50_L`)."
        ),
        statistical_or_domain_checks=[
            "Joint contingency decomposition of On-Time (`delivery_date <= promised_date`) vs In-Full (`delivered_qty >= ordered_qty`)",
            "Supplier lead-time reliability ratio (`sigma_L / mu_L`) and 95th percentile tail buffer check",
            "Kruskal-Wallis / ANOVA test for carrier transit delay differences across origin-destination lanes",
            "Declare the OTIF definition before any benchmark comparison: measurement level (case/PO line/shipment), window, early-arrival rule and retailer profile - 98%/95% is the Walmart Collect-Ready named profile, not a universal benchmark; default target 95% provisional until the retailer profile is confirmed",
        ],
        key_metrics=[
            "otif_rate_pct",
            "on_time_delivery_pct",
            "in_full_fill_rate_pct",
            "lead_time_p95_minus_p50_days",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="SC_04_BULLWHIP_EFFECT_AND_ORDER_AMPLIFICATION",
        title="Multi-Echelon Bullwhip Ratio & Order Batching Amplification Audit",
        business_question=(
            "Are replenishment orders placed to upstream suppliers/plants amplifying end-customer demand "
            "volatility (`Var(Orders) > Var(Demand)`), causing boom-bust inventory oscillations?"
        ),
        methodology=(
            "Compute the Bullwhip Ratio `BW = (Var(O_t) / Mean(O_t)^2) / (Var(D_t) / Mean(D_t)^2)` across "
            "SKUs and echelons. Diagnose root causes: frequent forecast updating, MOQ/truckload order batching, "
            "promotional forward-buying, and shortage gaming."
        ),
        statistical_or_domain_checks=[
            "F-test / Variance ratio test (`Var(Order_Qty) / Var(Customer_Demand) > 1.0`)",
            "Order batching seasonality / day-of-week clustering test",
            "Cross-correlation between forecast revisions and upstream order spikes",
            "Deseasonalise the order and demand series and compute BWR at SKU/location level - aggregation and seasonality mask bullwhip; an aggregate-level 'no bullwhip' reading is uninformative",
        ],
        key_metrics=[
            "bullwhip_variance_ratio",
            "order_to_demand_cv_ratio",
            "moq_batching_distortion_index",
        ],
        priority=2,
    ),
    AnalysisAngle(
        angle_id="SC_05_MANUFACTURING_OEE_AND_STATION_PATH_DEFECTS",
        title="Manufacturing OEE Six-Big-Losses & Bosch-Style Station-Path Defect Forensics",
        business_question=(
            "Which manufacturing lines, tool paths, and cycle-time anomalies drive quality scrap, rework, "
            "and Overall Equipment Effectiveness (`OEE = Availability * Performance * Quality`) losses?"
        ),
        methodology=(
            "Compute `OEE` components per line/station. Reconstruct part routing paths (`station_sequence`), "
            "inter-station transit deltas (`t_exit - t_entry`), and consecutive-part run streaks following "
            "winning Kaggle Bosch Production Line techniques to isolate high-defect routing combinations."
        ),
        statistical_or_domain_checks=[
            "Multiplicative OEE decomposition (`Availability * Performance * Quality`) vs the 85% 'world-class' benchmark (a Nakajima TPM convention, not NIST/universal - world-class varies 80-90% by industry and planned-downtime treatment differs)",
            "Chi-square / Fisher exact test for defect rate lift across station-path sequences and machine clusters",
            "Matthews Correlation Coefficient (MCC) and PR-AUC evaluation under extreme defect rarity (< 1%)",
        ],
        key_metrics=[
            "oee_pct",
            "first_pass_yield_fpy",
            "scrap_and_rework_rate_pct",
            "defect_detection_mcc",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="SC_06_PREDICTIVE_MAINTENANCE_RUL_AND_REGIME_DRIFT",
        title="Predictive Maintenance Remaining Useful Life (RUL) & Regime-Normalized Sensor Degradation",
        business_question=(
            "How many operational cycles remain before equipment failure (RUL), and how do multi-sensor "
            "degradation trajectories evolve after normalizing for operating load/speed regimes?"
        ),
        methodology=(
            "Cluster operational settings (`op_setting_1..3`), z-score normalize sensor channels within each "
            "regime, compute EWMA degradation slopes, cap early-life targets at `min(RUL, 125)` (NASA C-MAPSS "
            "piecewise-linear standard), and validate with asymmetric late-prediction penalty scoring under "
            "`GroupKFold(groups=unit_id)`."
        ),
        statistical_or_domain_checks=[
            "Strict `GroupKFold` / asset-level split verification (`set(train_units).isdisjoint(set(val_units))`)",
            "Piecewise-linear RUL knee-point detection (healthy plateau vs active degradation onset)",
            "Asymmetric NASA PHM08 prognostic score (penalizing late RUL over-estimates more severely than early warnings)",
            "Censored-fleet survivorship check: the C-MAPSS train set carries ALL units to failure, but real extracts usually contain only failed/serviced units - if only failed/serviced units are in the extract, survivorship bias makes fleet-level RUL invalid; declare the RUL label definition (capped vs uncapped) and add the censored fleet",
        ],
        key_metrics=[
            "rul_rmse",
            "nasa_phm_asymmetric_score",
            "mtbf_cycles",
            "early_warning_lead_cycles",
        ],
        priority=2,
    ),
]


QUALITY_GATES_LIBRARY: list[QualityGate] = [
    QualityGate(
        gate_id="SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP",
        name="Stockout Demand Censorship Gate (Observed Sales < True Demand when On-Hand == 0)",
        severity="warning",
        check_description=(
            "Detects records where `on_hand_inventory == 0` (or `stockout_flag == 1` / `delivered_qty < ordered_qty`), "
            "indicating that observed sales/shipments are right-censored by stock availability and understate true demand."
        ),
        validation_logic=(
            "Inspect `sample_rows` and column profiles for `on_hand == 0`, `stockout_flag == 1`, or `backorder > 0` "
            "co-occurring with sales/demand columns without an explicit uncensored demand adjustment."
        ),
        remediation=(
            "Do NOT feed raw stockout-capped sales directly into demand forecasts or safety-stock formulas! "
            "Impute uncensored latent demand during stockout windows (e.g., via Tobit/censored Poisson or rolling "
            "in-stock velocity) to avoid a downward replenishment spiral."
        ),
    ),
    QualityGate(
        gate_id="SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME",
        name="Negative Physical Inventory, Quantity, or Lead-Time Blocker",
        severity="blocker",
        check_description=(
            "Verifies that physical inventory (`on_hand_inventory`), order/shipment quantities, RUL cycles, "
            "and lead times (`lead_time_days`, or `delivery_date - ship_date`) do not contain impossible negative values."
        ),
        validation_logic=(
            "Check numeric sample values and `sample_rows` for `< 0` in on-hand inventory, order/delivery quantities, "
            "lead times, or inverted dates (`delivery_date < ship_date` or `ship_date < order_date`)."
        ),
        remediation=(
            "Quarantine negative inventory book-entry glitches (phantom inventory / unposted receipts) and fix "
            "inverted milestone timestamps before computing lead-time mean/variance or safety stock."
        ),
    ),
    QualityGate(
        gate_id="SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE",
        name="Post-Failure / Post-Inspection Scrap & Disposition Leakage Blocker",
        severity="blocker",
        check_description=(
            "Detects ex-post quality inspection disposition, scrap reason codes, warranty claims, or post-failure "
            "repair columns that leak the target outcome in defect detection or predictive maintenance."
        ),
        validation_logic=(
            "Match column names against post-event leakage patterns (`post_inspection_scrap`, `scrap_disposition`, "
            "`recall_flag`, `warranty_claim`, `post_failure_`, `repair_invoice`, `final_scrap_code`)."
        ),
        remediation=(
            "Drop all post-inspection disposition and post-failure repair columns from feature matrix X before "
            "training defect classification or Remaining Useful Life (RUL) models."
        ),
    ),
    QualityGate(
        gate_id="SC_GATE_04_BOM_UOM_MISMATCH",
        name="Bill-of-Materials (BoM) / Unit-of-Measure (UoM) Heterogeneity Gate",
        severity="warning",
        check_description=(
            "Checks whether quantity or cost columns span multiple distinct Units of Measure (`uom`: e.g. `EA`, "
            "`CASE`, `PALLET`, `KG`, `LB`) without normalization to a base unit."
        ),
        validation_logic=(
            "Inspect `uom` / `unit_of_measure` columns in `DatasetProfile` (`unique_count > 1`) or `sample_rows` "
            "containing multiple distinct UoM strings across rows."
        ),
        remediation=(
            "Convert all quantities and unit costs into a standardized base Unit of Measure (`base_qty = qty * uom_conversion_factor`) "
            "prior to cross-SKU summation, ABC segmentation, or safety stock calculation."
        ),
    ),
    QualityGate(
        gate_id="SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION",
        name="Bullwhip Effect (Mean-Normalized Order Amplification > 1) Audit Gate",
        severity="warning",
        check_description=(
            "Audits whether replenishment orders amplify underlying customer demand using the "
            "mean-normalized ratio `BWR = (Var(order)/mean(order)^2) / (Var(demand)/mean(demand)^2)` "
            "in `sample_rows` (flag when BWR > 1), so pure order mean-shifts are not miscalled as bullwhip."
        ),
        validation_logic=(
            "When both order quantity (`order_qty`, `replenishment_qty`, `po_qty`) and customer demand (`demand`, "
            "`sales_qty`, `consumption`) exist in `sample_rows`, compare the CV^2 of orders against the CV^2 "
            "of demand (raw Var ratio retained as context)."
        ),
        remediation=(
            "Dampen Bullwhip amplification by smoothing forecast updates (exponential smoothing), reducing MOQ/batch "
            "sizes, sharing point-of-sale (POS) sell-through data upstream, and eliminating promotional forward-buying."
        ),
    ),
    QualityGate(
        gate_id="SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD",
        name="Run-to-Failure Asset / Machine / Lot GroupKFold Split Enforcement Gate",
        severity="blocker",
        check_description=(
            "Ensures that multi-cycle equipment degradation or production lot datasets enforce `GroupKFold` by "
            "`unit_id` / `machine_id` / `lot_id` rather than random row splits."
        ),
        validation_logic=(
            "Check if asset/machine/unit identifiers exist alongside `cycle`/`rul`/`failure` columns while "
            "`profile.metadata` specifies `random_kfold`, `stratified_kfold`, or `shuffle=True`."
        ),
        remediation=(
            "Enforce `GroupKFold(groups=unit_id)` (or time-blocked lot split) so adjacent degradation cycles from "
            "the same physical engine or machine never leak across train and validation sets."
        ),
    ),
]


COMPETITION_INSIGHTS_LIBRARY: list[CompetitionInsight] = [
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle Bosch Production Line Performance (1st-3rd Place Winning Solutions)",
        winning_technique=(
            "Constructing part routing topology features (`station_path_hash`, first/last station visited, total "
            "stations visited), entry/exit timestamp deltas (`time_since_last_part_at_station`), and neighbor-part "
            "lead/lag defect correlations sorted by `(timestamp, Id)`, evaluated with calibrated probability "
            "thresholds maximizing Matthews Correlation Coefficient (MCC)."
        ),
        when_to_apply=(
            "High-dimensional manufacturing assembly line telemetry with sparse station routing matrices and "
            "extreme defect class imbalance (< 1% failure rate)."
        ),
        anti_pattern_to_avoid=(
            "Imputing missing station sensor values with global means (missingness itself encodes which physical "
            "routing path the part took!) or optimizing default 0.5 threshold accuracy instead of MCC / PR-AUC."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="NASA C-MAPSS Turbofan Engine Degradation & PHM Society Benchmarks",
        winning_technique=(
            "Piecewise-linear Remaining Useful Life (RUL) target capping at `max_rul = 125` cycles (treating early "
            "healthy operation as constant 125 RUL until degradation knee-point), K-Means clustering of operational "
            "settings (`op_setting_1..3`) for regime-specific z-score sensor normalization, and multi-window causal "
            "linear regression slope + EWMA features per sensor channel."
        ),
        when_to_apply=(
            "Run-to-failure predictive maintenance and Remaining Useful Life (RUL) estimation across multi-regime "
            "industrial machinery, turbines, and fleet assets."
        ),
        anti_pattern_to_avoid=(
            "Fitting linear RUL targets (`RUL = 300, 299, ...`) during early healthy life when sensor signatures "
            "are flat stationary noise, or using random K-Fold splits that put cycle `t` in train and cycle `t+1` "
            "of the same engine in validation."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Supply Chain Inventory & Replenishment Grandmaster Playbooks (ABC-XYZ & Stochastic ROP)",
        winning_technique=(
            "Uncensoring stockout periods (`on_hand == 0`) via Tobit / censored Poisson demand imputation prior to "
            "forecasting, combining ABC volume tiers with XYZ demand volatility (`CV = sigma_D / mu_D`), and sizing "
            "Safety Stock with the full convolution formula `Z_alpha * sqrt(L_bar * sigma_D^2 + D_bar^2 * sigma_L^2)` "
            "using empirical 95th-percentile supplier lead-time spread."
        ),
        when_to_apply=(
            "Multi-echelon retail, distribution center, and manufacturing raw-material inventory replenishment "
            "with variable vendor lead times and periodic stockouts."
        ),
        anti_pattern_to_avoid=(
            "Using the textbook constant-lead-time safety stock formula `Z * sigma_D * sqrt(L)` when supplier "
            "lead-time variance `sigma_L^2 > 0`, which severely under-buffers A-items and causes chronic stockouts."
        ),
    ),
]
