# Supply Chain / Logistics / Manufacturing — Swarm Benchmark Report

**Agent:** `supply-chain-agent` (Round 3: `supply-chain-agent-r3`; Round 7 conventions hardening: `r7-hr-sc`) · **Domain:** `supply_chain` · **Date:** 2026-11-25 (Round-3) / Round-7 addendum 2026-11-27
**Test file:** `tests/test_swarm_supply_chain.py` + `services/supply_chain_harness/tests/**`
**Result: 45/45 passed, 0 xfail (30 swarm incl. 23 parametrized datasets + 15 service tests) — ~677 executed behavioral assertions; the Round-3 baseline was 33/33 with 631 assertions**

## What was built

### Rounds 1–2 (recap)
15 realistic benchmark datasets (12–16 rows × 10–13 columns each) modeled one-to-one on famous public sources, run end-to-end through `HarnessOrchestrator` with behavioral ground truth: routing, sub-domain, structural payload shape, and — critically — **injected-flaw detection** asserted through failed gates, `real_data_findings`, or `what_to_ignore` matched columns.

### Round 3 — supply-chain P1 capabilities (S1–S5)

Implementing the top-5 recommendations from `docs/swarm/research/supply_chain_best_practices.md` (R1–R5), each with a firing fixture and a negative control:

| Item | Capability | Implementation | Evidence |
|------|-----------|----------------|----------|
| **S1** | **Cold-chain excursion gate** — 2–8 °C band check on product temperature readings when cold-chain context exists (reefer/pharma/vaccine/cold_chain tokens in names, columns, metadata, or row values), with excursion-minute accumulation per container/shipment | `SC_FINDING_12_COLD_CHAIN_EXCURSION` (warning; setpoint & ambient columns excluded) | Existing `cold_chain_temperature_excursions` fixture's long-unflagged 9.8–14.6 °C / 35–240-min excursions now fire (4 rows, 450 excursion-minutes, worst entity `REF_5012`); new in-band negative control stays silent |
| **S2** | **OTIF MABD window + program benchmarks** — early arrivals outside the allowed pre-window count as On-Time **misses** (Walmart standard); targets parameterized (98 % on-time collect-ready / 95 % in-full provisional, `otif_early_window_days` / `earliest_allowed_date`); on-time %, in-full %, and composite reported separately; 3 %-of-COGS fine exposure | `SC_FINDING_03` + `SC_FINDING_07` (severity now escalates on recomputed composite breaches) | New `otif_early_delivery_mabd` fixture: 7 early (3–4 day) + 2 late + 1 short misses self-reported as OTIF → recomputed on-time 25 %, composite 25 % vs reported 100 %, fine exposure **$329.43** |
| **S3** | **SPC capability audit** — recompute `Cpk = min(USL−μ, μ−LSL)/(3σ)` from USL/LSL columns, flag < 1.33 (critical < 1.0, NIST); cross-check `within_spec_flag` (false-pass = integrity violation) and reported `cpk_index` | `SC_FINDING_13_PROCESS_CAPABILITY` | Existing `spc_control_charts` fixture's invisible Cpk 0.62 row now flags (recomputed 0.639, critical); new `spc_capability_audit` fixture adds a false-pass integrity row (10.15 > USL flagged within-spec, recomputed Cpk 0.582); new `spc_capability_capable_control` (Cpk ≈ 1.89) correctly stays silent |
| **S4** | **Normalized bullwhip ratio** — mean-normalized `BWR = (σ²_O/μ²_O)/(σ²_D/μ²_D)` (CV² ratio, Lee et al. 1997 / angle SC_04), grouped per echelon/SKU (+ abc/xyz class), flag > 1, with zero-order-share (MOQ batching) and promo-lift cause hints | `SC_GATE_05` + `SC_FINDING_01` (raw ratio retained as context) | Existing `bullwhip_order_variance` fixture: BWR 1059.39× (raw 17 560.99×), batching hint on 0.5 zero-order share; new `bullwhip_mean_shift_control` proves the fix: pure +100 order mean shift (raw ratio 1.33× — the old gate would false-positive) yields BWR 0.148× → no fire |
| **S5** | **ABC-XYZ class-tier service levels + Croston/SBA** — z-tiers keyed off `abc_class` (A: 2.33/99 % CSL, B: 1.96/97.5 %, C: 1.65/95 %), class-tier safety stock via the joint demand+lead-time convolution, per-SKU fill-rate β = Σdelivered/Σordered, Syntetos–Boylan ADI/CV² pattern grid, computed Croston/SBA forecasts (α = 0.1) steering lumpy SKUs | `SC_FINDING_14_ABC_XYZ_SERVICE_LEVELS_AND_CROSTON` | Existing `inventory_rop_safety_stock` fixture's never-read `abc_class`/`xyz_class` columns now drive tier gaps (A-items: 587.6 needed vs 63 configured); new `abc_xyz_intermittent_demand` fixture: `SKU_VALVE_C` lumpy (zero share 0.5, ADI 2.0, size CV² 0.569) → Croston 6.9825 / SBA 6.6334, fill-rate β 0.7607 |

## Dataset catalogue (21)

| # | Dataset | Modeled after | Sub-domain | Injected flaw | Detected via |
|---|---------|---------------|------------|---------------|--------------|
| 1 | `nasa_cmaps_turbofan_rul` | NASA C-MAPSS FD001 | manufacturing | random K-Fold across run-to-failure streams | `SC_GATE_06` blocker (unit_number) + RUL>125 cap audit (6 uncapped) |
| 2 | `ims_bearing_degradation` | NASA/IMS bearing prognostics | manufacturing | impossible sensor values (rpm −150, −320.5 °C, RMS −0.42) | `SC_FINDING_06` (3 violating cols/rows) |
| 3 | `retail_demand_stockouts` | M5 Walmart-style demand panel | inventory | stockout zero-sales treated as demand | `SC_GATE_01` + `SC_FINDING_02` (28.57 % rate, 114.4 lost units) |
| 4 | `otd_shipment_logistics` | OTD/OTIF carrier performance | logistics | OTIF denominator error (In-Full = delivered/shipped) | `SC_FINDING_07` (78.57 % reported vs 50 % recomputed) |
| 5 | `oee_production_line` | OEE shift records | manufacturing | post-inspection leakage (`scrap_tag`) | `SC_GATE_03` + `what_to_ignore` |
| 6 | `spc_control_charts` | SPC Xbar-R measurements | manufacturing | ragged intervals **+ invisible Cpk 0.62 out-of-spec part** | `SC_FINDING_08` (60× ratio) + `SC_FINDING_13` (recomputed Cpk 0.639, critical) |
| 7 | `supplier_lead_time_variability` | PO-to-GRN lead-time study | logistics | negative lead time (retroactive PO edit) | `SC_GATE_02`; MABD window also exposes 4 early-arrival misses |
| 8 | `container_port_delays` | BL port dwell & demurrage | logistics | negative demurrage_days (−3) | `SC_GATE_02` + `SC_FINDING_06` |
| 9 | `warehouse_picking_productivity` | Picking productivity / short-picks | inventory | cycle-count vs system on-hand mismatch | `SC_FINDING_09` (IRA 71.43 %, 93 units) |
| 10 | `cold_chain_temperature_excursions` | Reefer pharma cold chain | logistics | UoM mix **+ unflagged 9.8–14.6 °C excursions (450 excursion-minutes)** | `SC_GATE_04` (uom) + `SC_FINDING_12` (2–8 °C WHO band, worst entity REF_5012) |
| 11 | `inventory_rop_safety_stock` | ROP/safety-stock planning extract | inventory | negative inventory (phantom −25) **+ class-blind z = 1.65 safety stock** | `SC_GATE_02` + `SC_FINDING_14` (A-tier needs 587.6 vs 63 configured) |
| 12 | `product_recall_traceability` | FDA recall registry + lot genealogy | manufacturing | post-event leakage (`recall_flag`) | `SC_GATE_03` + `what_to_ignore` |
| 13 | `bullwhip_order_variance` | Beer-Game multi-echelon panel | inventory | bullwhip order amplification | `SC_GATE_05` + `SC_FINDING_01` (normalized BWR 1059×, batching hint) |
| 14 | `forklift_telematics` | Fleet telematics maintenance extract | manufacturing | surviving-machine bias (all failure=1) | `SC_FINDING_10` (survivorship, 100 % failure rate) |
| 15 | `quality_inspection_defects` | Bosch-style inspection records | manufacturing | extreme class imbalance (1/16 = 6.25 %) | `SC_FINDING_11` (MCC/PR-AUC steering) |
| 16 | `otif_early_delivery_mabd` | Walmart MABD early-arrival OTIF program | logistics | 7 shipments 3–4 days early, all self-reported OTIF=1 | `SC_FINDING_03` (7 early misses, composite 25 %, $329.43 fine exposure) + `SC_FINDING_07` (9 masked violations) |
| 17 | `cold_chain_in_band_control` | Reefer in-band compliance log *(negative control)* | logistics | none — all readings inside 2–8 °C | excursion gate silent; gates 1/2/4/5 green |
| 18 | `spc_capability_audit` | SPC capability study with spec limits | manufacturing | recomputed Cpk 0.58 **+ out-of-spec part flagged within_spec=1** | `SC_FINDING_13` critical: Cpk 0.582 + 1 false-pass integrity row |
| 19 | `spc_capability_capable_control` | Six-Sigma Cpk 1.67-class control chart *(negative control)* | manufacturing | none — Cpk ≈ 1.89 ≥ 1.33 | capability audit silent; all gates pass |
| 20 | `bullwhip_mean_shift_control` | Order mean-shift panel *(negative control)* | inventory | none — pure +100 mean shift, no amplification | normalized BWR 0.148× stays silent (raw 1.33× would have false-positived) |
| 21 | `abc_xyz_intermittent_demand` | ABC-XYZ spare-parts Croston/SBA panel | inventory | lumpy C/Z SKU (50 % zero-demand, β = 76 %) with normal-approximation safety stock | `SC_FINDING_14`: lumpy steering (Croston 6.98 / SBA 6.63) + class-tier SS gaps |

**Coverage:** all 3 sub-domains (9 manufacturing / 6 logistics / 6 inventory) · all 19 rotated flaw types (14 original + 5 Round-3: cold-chain excursion, early-delivery, Cpk capability, mean-shift normalization control, lumpy demand) · 4 negative controls prove the new gates do **not** over-fire (in-band cold chain, capable process, mean-shift orders, plus the original IMS/cold-chain/forklift controls).

## Accuracy

| Metric | Result |
|--------|--------|
| Routing to `supply_chain` (orchestrator, top score, all 21 datasets) | **21/21 = 1.00** |
| Sub-domain detection | **21/21 = 1.00** |
| Flaw-detection recall (asserted gate/finding/ignore matches, incl. negative-control silence) | **21/21 = 1.00** |
| Owned suite (`tests/test_swarm_supply_chain.py` + `services/supply_chain_harness`) | **33/33 green** (631 executed assertions) |
| Read-only regression (SOTA SC datasets, real-world matrix, e2e SC test) | **32/32 green** |

## Round-7 conventions hardening (P1.10 — supply-chain side; agent `r7-hr-sc`, 2026-11-27)

| Item | Status | Evidence |
|---|---|---|
| **Per-retailer OTIF profiles** (Walmart Collect-Ready 98%/95% is a NAMED profile; default target 95% provisional, "confirm retailer profile") | **DONE** | `_DEFAULT_OTIF_ON_TIME_TARGET_PCT` 98 → **95 (provisional)**; new `otif_retailer_profile` metadata selects the named Walmart Collect-Ready profile (98/95/3%-COGS). `SC_FINDING_03` `benchmark_targets` now carry `profile` + per-retailer `source` labels; interpretation states "OTIF targets are per-retailer … 98%/95% is the Walmart Collect-Ready named profile, not a universal benchmark". Walmart prepaid (~90% on-time) and Target/Amazon differences are explicitly *not* encoded as facts (L11 F1–F3). Tests: `test_r7_otif_default_target_is_95_provisional_confirm_retailer_profile`, `test_r7_otif_walmart_collect_ready_is_a_named_profile`; the `otif_early_delivery_mabd` fixture now declares the Walmart profile via metadata |
| **Cpk 1.33 + OEE 85% labeled conventions (not NIST/universal)** | **DONE** | Cpk: `SC_FINDING_13` interpretation now says "a common industry CONVENTION (automotive/AIAG minimum; 1.67 for safety-critical characteristics), not a NIST/universal standard" — the Round-3 "NIST/SEMATECH" attribution (see bug 3 below) is corrected; OEE: `SC_FINDING_05` now labels 85% "a convention (Nakajima's TPM target) … world-class varies 80–90% by industry and planned-downtime treatment differs" (L11 F18–F19). Tests: extended `_verify_spc_capability`, `_verify_oee` |
| **Censored-fleet warning on RUL/degradation data** | **DONE** | `SC_FINDING_04` (RUL cap) and `SC_FINDING_10` (asset survivorship) both warn: "the NASA C-MAPSS train set carries ALL units to failure, but real maintenance extracts usually contain only failed/serviced units — if only failed/serviced units are in the extract, survivorship bias makes fleet-level RUL/degradation estimates unrepresentative; fleet-level RUL needs the censored (still-operating) fleet too", plus RUL label-definition (capped vs uncapped) and split-by-unit declarations (L11 F15–F16). Test: extended `_verify_forklift` (failed-units-only fixture) |
| **Bullwhip on deseasonalised SKU/location data** | **DONE** | Wherever BWR is emitted — `SC_FINDING_01` interpretation + action, the inventory playbook workflow, the SC_03 OTIF-definition check and the SC_04 angle — the guidance now requires "compute on deseasonalised data at SKU/location level; aggregation and seasonality mask bullwhip (Cachon et al.); an aggregate-level 'no bullwhip' reading is uninformative" (L11 F20). Test: extended `_verify_bullwhip` |
| **Stockout zeros = censored demand** | **VERIFIED (no change needed)** | SC playbooks/findings already framed stockout-period sales as right-censored demand under-stating true demand; no playbook text calls them "outliers". Pinned by `test_r7_stockout_zeros_are_censored_demand_not_outliers` |

## Bugs fixed in Round 3 (all in `services/supply_chain_harness/**` + owned tests; surgical & backward compatible)

1. **Cold-chain excursion blindness** (`harness.py`): the suite's own cold-chain fixture shipped 9.8–14.6 °C readings with 35–240-minute excursions and raised *nothing* — the old negative control even asserted silence. Added `SC_FINDING_12` with the WHO/PAHO/CDC 2–8 °C band, context gating, excursion-minute accumulation, per-entity localization, and unlogged-excursion cross-checks.
2. **Early = on-time bug** (`harness.py`): `on_time_ok` accepted any arrival before the promised date. Findings 03/07 now enforce the MABD pre-window (default 1 day, `earliest_allowed_date` column or `otif_early_window_days` metadata), split early/late misses, parameterize the 98/95 Walmart targets, and compute 3 %-of-COGS fine exposure.
3. **Process-capability blindness** (`harness.py`): USL/LSL/`cpk_index`/`within_spec_flag` columns were never read, so the SPC fixture's Cpk 0.62 out-of-spec row was invisible. Added `SC_FINDING_13` (recomputed Cpk, within-spec integrity cross-check). *Round-3 text attributed the 1.33 threshold to "NIST" — corrected in Round 7 to "a common industry CONVENTION (automotive/AIAG minimum; 1.67 for safety-critical), not a NIST/universal standard" (L11 F19).*
4. **Bullwhip mean-shift conflation** (`harness.py`): gate 5 and finding 01 used the raw variance ratio; both now fire on the mean-normalized BWR with per-echelon/SKU grouping and batching/promo cause hints. **Test expectation corrected openly** (`tests/test_supply_chain_edge_cases.py`): the ERP edge case asserted `bullwhip_ratio > 50` under the old raw semantics — it now asserts the normalized BWR (13.7959×) and the raw ratio (156.25×) separately, with a comment documenting the semantic change.
5. **ABC-XYZ columns never read** (`harness.py`): z was hardcoded at 1.65 for every SKU while the ROP fixture shipped `abc_class`/`xyz_class`. Added `SC_FINDING_14` with class z-tiers, joint-convolution class-tier safety stock, per-SKU fill-rate β, Syntetos–Boylan pattern classification, and computed Croston/SBA forecasts.
6. **Self-inflicted implementation bug caught by its own fixture** (`harness.py`): the SPC measurement-column heuristic matched `"measure"` inside `measurement_ts`, selecting the *timestamp* as the measured dimension and silently disabling the capability audit; timestamp-like columns are now excluded and candidates must parse numerically.

## Core change requests (cannot touch per ownership rules)

1. `services/router_service/classifier.py` — the `has_sc_ops` disambiguation whitelist omits predictive-maintenance columns (`machine_id`, `downtime_min`, `failure`, `mtbf_hours`, `tool_wear`), so telematics datasets without `rul`/inventory columns get hard-boosted to TIMESERIES.
2. `services/router_service/classifier.py` — the dedicated-timeseries boost fires on a plain `timestamp` column; consider requiring `lag_/rolling_/series_id` markers or a forecasting target.
3. `libs/harness_core` — no core-level physical-bounds validation exists; a per-column physical-bounds metadata field on `DatasetProfile` would let all domains share one impossible-values gate.
4. `libs/harness_core/base_harness.py` — gates are fixed libraries; declarative column-scope extension would beat editing gate internals.
5. `libs/harness_core/models.py` — `DomainFinding.severity` has no `blocker` level (`Literal['critical','warning','insight','info']`) while `QualityGate` does; gate-grade findings must map blocker → critical by convention.

## Top remaining gaps (honest)

1. **Cold-chain context is token-based** — reefer/pharma/vaccine/cold_chain tokens gate the 2–8 °C check; a reefer dataset with none of those tokens and generically named temperature channels won't trigger it, and frozen bands (−20 °C) are unsupported.
2. **SPC measurement-column selection is heuristic** (dimension > measurement > value tiers); exotic characteristic names need patterns, per-machine Cpk and Western-Electric/Nelson run rules are unimplemented, and varying per-row spec limits fall back to the median.
3. **Class-tier safety stock pools demand moments across class members** — honest for an audit, inflated when class SKUs differ in scale; per-SKU SS needs longer panels than `sample_rows` provide; Croston α is fixed at 0.1 without bootstrap intervals.
4. **OTIF audit needs milestones** — extracts carrying only final flags cannot be cross-checked; fine exposure uses list unit cost rather than actual COGS.
5. **Name-heuristic dependence persists** (ragged/impossible/cold-chain checks key on `*_temp_c`, `_ts` suffixes); unlabeled IoT `value` channels still slip through.
6. **Survivorship threshold** still fires only on degenerate 0 %/100 % failure rates; partially censored extracts (e.g. 85 %) are not flagged.

## SOTA recommendations

- Score On-Time against the full MABD window (early outside the pre-window is a **miss**) and benchmark against the **retailer's declared OTIF profile** — the 98%/95% figures are the Walmart Collect-Ready NAMED profile only (not a universal benchmark; Walmart prepaid is reported ~90% on-time; Target/Amazon windows and penalty shapes differ); without a declared profile use target 95% provisional and confirm the retailer profile, with 3%-of-COGS (Walmart-profile) chargeback exposure — vendor scorecards systematically overstate compliance.
- Enforce the cold-chain 2–8 °C product band with excursion-minute accumulation per container/shipment and documented disposition before release (WHO/PAHO/CDC); treat reefer telemetry as release-gating.
- Recompute `Cpk = min(USL−μ, μ−LSL)/(3σ)` from spec-limit columns instead of trusting reported cpk indices or `within_spec` flags; treat sub-1.0 capability or false-pass flags as critical.
- Measure bullwhip with the mean-normalized BWR grouped per echelon/SKU so pure order mean-shifts are never miscalled as amplification; pair with MOQ-batching and promo-lift cause hints to localize Lee et al.'s four causes.
- Key safety-stock service levels off ABC-XYZ classes (A: 99 %/z = 2.33, B: 97.5 %/1.96, C: 95 %/1.65) with the joint demand+lead-time convolution, track fill-rate β per SKU, and use Croston/SBA on lumpy SKUs (zero share ≥ 40 %, ADI ≥ 1.32).
- Quarantine physically impossible telemetry with hard bounds before degradation modeling; model asset failures on the full fleet with Weibull/Kaplan–Meier; resample ragged sensor streams onto a regular grid; evaluate rare-defect classifiers with MCC/PR-AUC under asset-level GroupKFold — never accuracy.
