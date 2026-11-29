# Supply Chain / Logistics / Manufacturing Harness — Best-Practices Gap Analysis

Research agent: `supply-chain-research-agent` (8-agent swarm) · Date: 2026-11-25
Scope: `services/supply_chain_harness/` (harness.py 1,653 lines, playbooks.py 596 lines), `tests/test_swarm_supply_chain.py` (15 datasets), `docs/research/additional_industries_playbooks.md` (Domain 6), `docs/swarm/SOTA_ROADMAP.md` (SUPPLY_CHAIN section).
Method: every harness claim verified by reading the full source files; every industry claim carries a source URL (Section 6).

---

## 1. Executive summary

- **The data-quality gates are genuinely strong** — the OTIF denominator audit, stockout-censorship quantification, IRA (95% threshold), RUL>125 cap audit, GroupKFold enforcement, physical-bounds and ragged-interval checks are implemented and test-verified. This is ahead of typical data-profiling tooling. Credit where due.
- **But the harness is detection-biased, not prescriptive**: Tobit/censored-Poisson uncensoring, Croston methods, Cpk evaluation, regime normalization, and PHM08 asymmetric scoring are all *recommended in prose* (playbooks.py, findings' `recommended_action`) and **never computed**. The user is told what to do, not given the numbers.
- **Named blind spots with in-suite evidence**: the cold-chain test dataset hits 14.6 °C and 240-minute excursions and triggers **zero** findings (the test asserts none fire); the SPC dataset's `cpk_index = 0.62` out-of-spec row is never flagged; Walmart counts *early* deliveries as OTIF misses while the harness treats any early arrival as on-time; `free_days`/`dwell_days` exist in the container test data but demurrage is never checked against `max(0, dwell − free_days)`.
- **Benchmark drift from industry**: OEE warning fires at <80% vs the 85% world-class benchmark; OTIF warning at <90% vs Walmart's 98% collect-ready / 95% in-full mandate; the bullwhip finding uses a raw variance ratio while the harness's own playbook (SC_04) and the design doc define the *mean-normalized* ratio.
- **The GroupKFold blocker is metadata-dependent**: it only fires when `cv_strategy`/`shuffle` metadata is *declared*; a run-to-failure dataset submitted with no split metadata passes silently (`harness.py` `evaluate_quality_gates`, Gate 6; the test only exercises the declared-bad case).
- **All three `docs/swarm/SOTA_ROADMAP.md` SUPPLY_CHAIN items are validated as real gaps** (see §5.6): name-based IoT channel detection, typed OTIF milestone evidence on gates, and degenerate-only (0%/100%) survivorship sensitivity.

---

## 2. Current harness capabilities (verified facts from code)

All facts below verified in `services/supply_chain_harness/harness.py` and `services/supply_chain_harness/playbooks.py` (line numbers as read on 2026-11-25).

### 2.1 Routing / detection
- **Affinity scoring** — `detect_affinity` (harness.py ~325–407): ~86 weighted SC keywords, Bosch station-column regex `L\d+_S\d+_[FD]\d+` (l.185), C-MAPSS regex `s_\d+|sensor_\d+|op_setting_\d+` (l.186), PO/GRN date-pair and `soh|moq|rop` boosts, dataset-name hints, and cross-industry exclusion tokens (banking/accounting/healthcare/HR/e-commerce/time-series) with a 0.15 damping factor.
- **Sub-domain classifier** — `detect_sub_domain` (~409–456): 3 sub-domains (inventory_optimization_and_replenishment, logistics_otif_and_supplier_lead_time, manufacturing_quality_oee_and_predictive_maintenance) via name-based heuristics; default is inventory.

### 2.2 Quality gates (`evaluate_quality_gates`, ~594–852)
- **SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP** (warning): flags `on_hand == 0` / `stockout_flag == 1` rows in `sample_rows` (also checks profile `sample_values`); demands unconstrained-demand imputation before safety stock.
- **SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME** (blocker): negative on-hand/order-qty/lead-time/demurrage-class values + inverted milestone dates (`grn_date < po_date`) — quarantines phantom inventory and retroactive PO edits.
- **SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE** (blocker): 11-pattern leakage regex (`_LEAKAGE_REGEX`, l.213–216) catching `post_inspection_scrap`, `scrap_disposition`, `recall_flag`, `warranty_claim`, `post_failure_*`, `repair_invoice`, `final_scrap_code`, `scrap_reason_code`, etc.
- **SC_GATE_04_BOM_UOM_MISMATCH** (warning): mixed units-of-measure detection via profile `unique_count > 1` or distinct row values.
- **SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION** (warning): fires when `Var(order_qty) > 1.15 × Var(demand)` on sample rows (l.785).
- **SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD** (blocker): fires **only when metadata declares** `cv_strategy` with random/kfold/stratified (without "group") or `shuffle=True` AND machine-ID columns exist (l.818–823).

### 2.3 Findings (`compute_real_data_findings`, ~854–1635)
- **SC_FINDING_01_BULLWHIP_AMPLIFICATION**: global `BW = Var(Order)/Var(Demand)`, threshold 1.15× (l.882–915). Raw variance ratio — *not* the mean-normalized formula its own playbook angle SC_04 defines (playbooks.py l.366–368).
- **SC_FINDING_02_STOCKOUT_CENSORSHIP_BIAS**: stockout rate %, observed vs in-stock mean demand, understatement bias %, estimated lost-sales units (l.917–990). "Uncensored" estimate = **naive in-stock mean substitution**; Tobit/censored-Poisson only appears in `recommended_action`.
- **SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK**: recomputes OTIF (on-time: `actual ≤ promised`; in-full: `delivered ≥ ordered` with deliberate denominator preference delivered > received > good > shipped, l.1005–1016), lead-time μ/σ from `lead_time_days` or PO→GRN delta (negatives excluded), and computes **King's combined safety stock** `SS = 1.65·√(μ_LT·σ_D² + μ_D²·σ_LT²)` + `ROP = μ_D·μ_LT + SS` (l.1066–1071) — z fixed at 1.65 (95% CSL) for all SKUs.
- **SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP**: scrap/defect rate, first-pass yield, count of uncapped RUL > 125 with `recommended_rul_cap = 125` (NASA C-MAPSS piecewise-linear standard) (l.1103–1175).
- **SC_FINDING_05_OEE_TELEMETRY_AND_LOGISTICS_EXECUTION**: mean OEE (read from an existing `oee`/`oee_pct` column), availability = `(planned − downtime)/planned`, max telemetry-channel CV (first 5 name-matched channels), mean freight cost, total demurrage days; severity warning if demurrage > 0 or mean OEE < 0.80 (l.1177–1254). No performance/quality computation, no A×P×Q identity check, no six-big-losses decomposition.
- **SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES**: negative RPM/vibration/duration values (`demurrage_days`, `detention_days`, `dwell_days`, `excursion_minutes`, `downtime_min`, `planned_prod_min`) and temperatures outside `[−273.15 °C, 2000 °C]` (l.1256–1328).
- **SC_FINDING_07_OTIF_DENOMINATOR_AUDIT**: audits self-reported `otif_flag=1` rows against recomputed on-time/in-full, counting masked short-deliveries and late arrivals, and reporting reported vs recomputed OTIF (l.1330–1396). This is a genuinely sophisticated check.
- **SC_FINDING_08_RAGGED_SENSOR_INTERVALS**: per-entity timestamp gap analysis; fires when max/median gap ratio ≥ 8×; recommends regular-grid resampling (l.1398–1472).
- **SC_FINDING_09_CYCLE_COUNT_MISMATCH**: Inventory Record Accuracy = exact-match % between physical count and system on-hand; warning when IRA < 95% (l.1474–1527). Note: mismatch = any delta > 1e-9 (no tolerance band).
- **SC_FINDING_10_ASSET_SURVIVORSHIP_BIAS**: fires **only** when failure rate is exactly 0.0 or 1.0 (degenerate cases) (l.1539–1544); recommends Weibull/Kaplan–Meier on combined fleets.
- **SC_FINDING_11_DEFECT_CLASS_IMBALANCE**: fires when 0% < positive rate < 10%; steers to MCC/PR-AUC and calibrated thresholds (l.1583–1619).
- **SC_FINDING_00_SCHEMA_READINESS**: fallback profile finding when < 2 findings (l.1621–1633).

### 2.4 Playbooks (`playbooks.py`)
- **3 sub-domain configs** with keyword sets and 6-step workflows (l.20–161): inventory (UoM normalization → stockout uncensoring → ABC-XYZ → joint-variance SS/ROP → bullwhip → working-capital vs fill-rate frontier incl. MOQ/SLOB), logistics (milestone ordering → OTIF decomposition → lead-time tail p95−p50 → cost-per-kg-km → delay propagation → empirical lead-time moments into ERP), manufacturing (GroupKFold → leakage quarantine → station-path topology → regime normalization → RUL cap 125 → six-big-losses OEE).
- **5 critical + 2 ignore field-guidance templates** (l.164–278), incl. composite-key GroupKFold pitfall, mass-balance invariant text, MCC-under-imbalance, regime normalization.
- **6 analysis angles** SC_01–SC_06 (l.281–433): ABC-XYZ & stochastic SS/ROP; stockout censorship & lost sales; OTIF tail risk; bullwhip (mean-normalized BWR in methodology text); OEE six-big-losses & Bosch station-path; RUL & regime drift. Angles SC_05/SC_06 reference the **85% world-class OEE benchmark** and **NASA PHM08 asymmetric score** in prose only.
- **3 competition insights** (l.543–596): Bosch station-path + MCC; NASA C-MAPSS piecewise-linear RUL cap 125 + regime clustering; ABC-XYZ stochastic ROP + σ_LT prioritization.

### 2.5 Tests (`tests/test_swarm_supply_chain.py`)
- **15 end-to-end datasets** (8–20 rows each) modeled on famous sources (C-MAPSS FD001, IMS bearings, M5-style retail stockouts, OTIF carrier logs, OEE shifts, SPC control charts, supplier lead-time, port dwell/demurrage, warehouse picking, cold-chain reefers, ROP/safety stock, recall genealogy, bullwhip echelons, forklift telematics, Bosch-style inspection) with **14 mandated flaw coverages** (l.719–734) and exact expected metric values (e.g., bullwhip ratio > 1000×, IRA 71.43%, reported OTIF 78.57% vs recomputed 50.0%, ragged ratio 60×, survivorship 100%).
- **Negative controls** verify clean datasets do *not* raise flaw findings — including the cold-chain case which asserts `SC_FINDING_06` and `SC_FINDING_07` do **not** fire even though that dataset contains 9.8–14.6 °C excursions up to 240 minutes (l.245–259) — confirming excursion detection is absent by design today.

---

## 3. Industry best practices (each with source)

**Demand**
1. **Uncensor demand during stockouts before fitting replenishment models.** Observed sales during zero-inventory periods are right-censored; industry pipelines recover latent demand via Tobit-style MLE or inverse-Mills-ratio heuristics before forecasting/safety-stock sizing. (MDPI *Forecasting*, "A Reproducible, Leakage-Free Pipeline for Censored Demand" — https://www.mdpi.com/2411-5134/11/5/89)
2. **Under lost-sales policies, naive sales-based estimates cause a spiral-down effect** — forecasts shrink, order points drop, stockouts become chronic; censored-demand estimation is required. (International Journal of Forecasting, "Demand forecasting under lost sales stock policies" — https://www.sciencedirect.com/science/article/pii/S0169207023000961; see also FreshRetailNet-LT stockout-annotated dataset — https://arxiv.org/html/2505.16319v3)
3. **Use intermittent-demand methods (Croston family, SBA bias correction) for slow/lumpy movers** rather than normal-approximation forecasts; Croston's method separates demand size and inter-arrival time; Syntetos–Boylan corrects its bias. (Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* 3rd ed. §13.2 — https://otexts.com/fpp3/counts.html)

**OTIF / OTD**
4. **OTIF = orders on-time AND in-full ÷ total orders × 100, never the product of the two rates**; on-time must be evaluated against the delivery *window*, and **early arrivals count as misses** (Walmart's must-arrive-by-date window is at most 1–3 days early depending on DC/freight type). (Morsa OTIF guide, citing SPS Commerce/Walmart Retail Link — https://morsa.ai/guides/otif-on-time-in-full)
5. **Walmart's current OTIF mandates (since Feb 2024): 90% of cases on-time (prepaid), 98% ready at pickup (collect), 95% in-full (both)**; misses are charged at **3% of cost of goods per missed case**, scored monthly, billed quarterly. (SPS Commerce, "Walmart's OTIF Performance Metrics" — https://www.spscommerce.com/community/articles/walmart-otif-metrics; summary in Morsa guide — https://morsa.ai/guides/otif-on-time-in-full)
6. **In-full denominators must use *ordered* quantity, and on-time bases differ from in-full bases** (Walmart scores on-time on cases delivered, in-full on cases ordered). The harness already enforces this; industry practice confirms the shipped-qty denominator is the classic scorecard inflation error. (SPS Commerce — https://www.spscommerce.com/community/articles/walmart-otif-fundamentals)

**Inventory**
7. **Size safety stock with the combined demand + lead-time variability formula** `SS = Z·√(L̄·σ_D² + D̄²·σ_L²)`, `ROP = D̄·L̄ + SS` — lead-time variance term dominates for A-items. (D. J. King, "Cracking the Safety Stock Puzzle", MIT 2.810 reading — https://web.mit.edu/2.810/www/files/readings/King_SafetyStock.pdf)
8. **Inventory Record Accuracy targets of 95%+ (world-class programs reach 99%+), sustained by ABC-classed cycle counting** (A items counted frequently — monthly or more — rather than annual wall-to-wall counts). (Redbeam, "Cycle Counting: Methods, Frequency, and Accuracy Benchmarks" — https://redbeam.com/blog/cycle-counting-methods; Strategos cycle-counting case data — https://strategosinc.com/RESOURCES/10-Inventory/CC2/cycle_count.htm)
9. **Differentiate cycle service level (z) by item class** (e.g., 95% C-items → 98–99.9% A-items) and report fill-rate β alongside CSL; lot-sizing must respect MOQ/case-pack constraints (EOQ as the unconstrained baseline). (King, op. cit. — https://web.mit.edu/2.810/www/files/readings/King_SafetyStock.pdf)

**Manufacturing / SPC**
10. **OEE = Availability × Performance × Quality; world-class ≈ 85%** (≈90% availability × 95% performance × 99.9% quality per Nakajima's TPM origins); most plants run 45–60%. (Vorne, "World-Class OEE" — https://www.oee.com/world-class-oee/)
11. **Decompose losses with the Six Big Losses** — breakdowns, setup/adjustments, minor stops, reduced speed, process defects, reduced startup yield — mapped to A/P/Q. (Vorne, "Six Big Losses" — https://www.oee.com/oee-six-big-losses/)
12. **Control charts use 3-sigma limits with sensitivity run rules** (Western Electric rules: 1 point beyond 3σ; 2-of-3 beyond 2σ; 4-of-5 beyond 1σ; 8 consecutive on one side; trends). (NIST/SEMATECH e-Handbook §6.3.2 — https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc32.htm)
13. **Process capability (Cp/Cpk) compares an in-control process against spec limits**; capability indices assume statistical control first; Cpk < 1.33 is conventionally flagged (Cpk 1.0 ≈ ~3σ margin). (NIST/SEMATECH e-Handbook §6.1.6 — https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm)

**Predictive maintenance**
14. **RUL benchmarks: NASA C-MAPSS turbofan run-to-failure simulation** (Saxena, Goebel, Simon, Eklund, PHM 2008) with piecewise-linear RUL targets, operating-regime normalization, and asset-level splits; the **PHM08 challenge scoring is asymmetric — late predictions penalized exponentially more than early** ("better to predict failure too soon than too late"). (NASA PCoE dataset — https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data; PHM08 challenge — https://c3.ndc.nasa.gov/dashlink/projects/15/)
15. **Run-to-failure datasets must include surviving (censored) units** for calibrated fleet risk; IMS bearing degradation data (Qiu, Lee, Lin 2006) is the canonical vibration prognostics benchmark. (NASA PCoE Prognostics Data Repository — https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/; IMS bearings — https://data.nasa.gov/dataset/ims-bearings)

**Logistics / cold chain / traceability**
16. **Demurrage accrues only after contractual free time expires inside the terminal** (detention = equipment outside terminal); free-time/dwell bookkeeping is the basis of every D&D tariff. (Hapag-Lloyd, "Detention and Demurrage — What is the D&D charge" — https://www.hapag-lloyd.com/en/online-business/digital-insights-dock/insights/2024/06/detention-and-demurrage--what-is-the-d-d-charge-in-shipping---.html)
17. **Vaccines and most biologic pharmaceuticals must be kept at +2 °C to +8 °C** throughout storage/transport; excursions outside the band require documented disposition; temperature monitoring is continuous. (WHO Controlled Temperature Chain — https://www.who.int/teams/immunization-vaccines-and-biologicals/essential-programme-on-immunization/supply-chain/controlled-temperature-chain-(ctc); PAHO/WHO cold-chain FAQ — https://www.paho.org/en/immunization/cold-chain; CDC Vaccine Storage & Handling Toolkit — https://www.cdc.gov/vaccines/hcp/downloads/storage-handling-toolkit.pdf; WHO Vaccine Management Handbook WHO/IVB/15.04 — https://www.who.int/publications/i/item/WHO-IVB-15.04)
18. **Supply-chain visibility events should follow the GS1 EPCIS standard** (what/where/when/why event model) enabling one-up/one-down recall genealogy; EPCIS 2.0 ratified June 2022. (GS1 — https://ref.gs1.org/standards/epcis/)

**Bullwhip**
19. **The bullwhip effect: order variance exceeds demand variance and amplifies upstream; four canonical causes** — demand-signal processing (forecast updating), order batching, price fluctuations, and rationing/shortage gaming; countermeasures: POS data sharing, smaller/more frequent orders, EDLP. (Lee, Padmanabhan & Whang 1997, *Management Science* 43(4):546–558, DOI 10.1287/mnsc.43.4.546, summarized at — https://en.wikipedia.org/wiki/Bullwhip_effect)

---

## 4. Gap analysis

| Best practice | Harness status | Priority | Effort | Concrete implementation note for THIS codebase |
|---|---|---|---|---|
| BP1 Uncensor stockout demand (Tobit/IMR/censored-Poisson) before SS/ROP | **PARTIAL** | P1 | M | `SC_FINDING_02` quantifies bias but "uncensors" with the naive in-stock mean (harness.py l.950–958). Add a per-SKU IMR-style or censored-Poisson adjustment on stockout windows and feed corrected `μ_D/σ_D` into `SC_FINDING_03`'s SS/ROP. |
| BP2 Intermittent demand → Croston/SBA for lumpy SKUs | **MISSING** | P2 | M | No zero-share/ADI/CV² classification anywhere; playbooks only name "Lumpy/Intermittent". Add a demand-pattern scan on `demand_cols` (zero share > ~40% + demand-size CV) emitting a finding that steers to Croston/SBA instead of normal-approx SS. |
| BP3 Lost-sales spiral-down detection | **PARTIAL** | P3 | M | Angle SC_02 lists a "downward spiral audit" as a *check* only (playbooks.py l.323); nothing computes ROP-response to censored periods. Requires time-ordered panels — worth a guidance note in the workflow, not sample-row code. |
| BP4 OTIF on-time window incl. **early = miss** | **PARTIAL** | P1 | S | `on_time_ok = d_act <= d_prom` (harness.py l.1049) accepts any early arrival as on-time; Walmart penalizes early outside a 1–3-day pre-MABD window. Add `earliest_allowed_date`/`must_arrive_by` support and count early as miss in `SC_FINDING_03`/`07`. |
| BP5 OTIF program benchmarks (90% prepaid on-time, 98% collect-ready, 95% in-full; 3% COGS fines) | **MISSING** | P2 | S | Severity threshold is a flat `otif_rate < 90` (l.1079) with no benchmark context. Parameterize targets per program type and add fine-exposure arithmetic (`missed cases × COGS × 3%`) to `recommended_action`/`metric_value`. |
| BP6 In-full denominator = ordered qty (never shipped) | **HAS** | — | — | Implemented exactly (preference chain delivered > received > good > shipped, l.1005–1016) and audited in `SC_FINDING_07`. Strength — keep. |
| BP7 King's combined SS/ROP formula | **HAS** | — | — | Exact formula at l.1067–1071. Keep; note z is fixed at 1.65 (see BP9). |
| BP8 IRA ≥ 95% + ABC-classed cycle counting | **PARTIAL** | P2 | S | IRA computed with 95% warning threshold (l.1507) — aligned. But mismatch is any delta > 1e-9 (l.1496) with no ±2% tolerance band (industry counts within-tolerance as accurate), and no ABC-frequency guidance is emitted. |
| BP9 Class-differentiated CSL (z-tiers) + fill-rate β | **PARTIAL** | P2 | S–M | z fixed at 1.65 for every SKU (l.1066); test data literally ships `abc_class`/`xyz_class` columns that the harness ignores. Add z-tiers (95/97.5/99%) keyed off `abc_class` when present and compute fill rate β = Σdelivered/Σordered per SKU-node. |
| BP10 EOQ + MOQ/case-pack lot-size constraints | **MISSING** | P3 | M | `eoq`/`moq` appear only as keywords/guidance text (playbooks.py l.39, l.240). No computation anywhere. |
| BP11 OEE world-class 85% + A×P×Q identity + six big losses | **PARTIAL** | P2 | M | Reads mean `oee_pct` and computes availability only (l.1195–1204); warning at <80% not the 85% benchmark; test data has `total_count/good_qty/performance_pct/quality_pct` that could verify `A×P×Q ≈ OEE` — unused. Six big losses are prose-only. |
| BP12 SPC 3-sigma limits + WECO/Nelson run rules | **MISSING** | P2 | M | The `spc_control_charts` test dataset triggers only the ragged-interval finding; no control-limit or run-rule evaluation exists. Implement a sample-window run-rule scan (NIST WECO set) when a measurement column + subgroup/entity key exist. |
| BP13 Cp/Cpk capability ≥ 1.33 | **MISSING** | P1 | S | `usl_mm/lsl_mm/cpk_index` exist in the SPC test rows; the out-of-spec `cpk 0.62` row is **not flagged** (verified: `_verify_spc` checks only the ragged finding). Recompute `Cpk = min(USL−μ, μ−LSL)/3σ` from spec columns and cross-check `within_spec_flag`. |
| BP14 Run-to-failure GroupKFold enforcement | **HAS** (metadata-dependent) | P2 | S | Gate 6 fires only on declared bad metadata; emit an info-level advisory when machine-ID + cycle/RUL columns exist but *no* `cv_strategy` metadata is supplied, so silent submissions get a warning. |
| BP15 RUL piecewise-linear cap at 125 | **HAS** | — | — | `SC_FINDING_04` counts uncapped RUL > 125 and recommends the cap (l.1131, l.1163). Matches C-MAPSS practice. |
| BP16 PHM08 asymmetric scoring + regime normalization | **PARTIAL** | P3 | M–L | Both appear in playbook/insight prose (playbooks.py l.423, l.563–570) but are never computed; regime clustering needs multi-window telemetry beyond `sample_rows` — document as modeling-stage guidance or compute a small-sample proxy. |
| BP17 Cold chain 2–8 °C excursion rules | **MISSING** | P1 | S | **Verified blind spot**: cold-chain test rows at 9.8–14.6 °C with 35–240 min excursions raise zero findings (test l.245–259 asserts none); `excursion_minutes` is only checked for negativity (l.1269). Add product-class temperature bands (default 2–8 °C when `product_type`/`set_temp_c` present) + excursion-time accumulation. |
| BP18 Demurrage free-time consistency (`dem = max(0, dwell − free)`) | **MISSING** | P2 | S | `free_days`/`dwell_days` exist in the container test rows and are unused; only negative demurrage and the demurrage sum are handled. Add a cross-field consistency check and a dwell-vs-free-time buffer metric. |
| BP19 GS1 EPCIS recall genealogy (one-up/one-down) | **PARTIAL** | P3 | M | `lot_id`/`parent_lot_id` matched as critical grouping keys (recall test asserts this); no genealogy traversal, no EPCIS event-model framing. |
| BP20 Bullwhip: normalized ratio + Lee 4-cause localization | **PARTIAL** | P1 | S | `SC_FINDING_01`/Gate 5 use the raw `Var(O)/Var(D)` global ratio; the harness's own angle SC_04 and design doc define the mean-normalized `BWR = (Var/mean²)_O / (Var/mean²)_D`. No per-echelon/per-SKU grouping; no batching/price/promo cause flags (test data has `promo_flag` — unused). |
| BP21 Include surviving (censored) assets in fleet risk | **PARTIAL** | P2 | M | `SC_FINDING_10` fires only at exact 0%/100% failure rates (l.1539–1544); an 85%-failure extract (still biased) passes silently — the SOTA roadmap already flags this. |
| BP22 Value-semantic sensor detection (name-independent) | **MISSING** | P2 | M | All telemetry checks are name-based (`_BOSCH/_CMAPSS` regexes, `_rpm`/`vibration`/`_temp_c` suffixes, l.185–186, l.1259–1270). A vibration channel named `ch_07` evades every check — SOTA roadmap item confirmed. |
| BP23 Freight cost-to-serve normalization (per kg-km/TEU) | **PARTIAL** | P3 | S | Mean freight cost computed (l.1206–1211); workflow step 4 describes per-unit normalization — text only. `teu_qty` in container test rows is unused. |

---

## 5. Top 5 prioritized recommendations

### R1 — Add a cold-chain temperature-excursion gate (P1, effort S)
- **What**: Flag readings outside the product's storage band (default +2…+8 °C for vaccine/pharma products) and accumulate excursion durations; report per-shipment excursion counts/minutes.
- **Why (fact-based)**: The test suite's `cold_chain_temperature_excursions` dataset contains 9.8–14.6 °C readings with 35–240-minute excursions and the harness raises nothing — `_verify_cold_chain` (tests/test_swarm_supply_chain.py l.245–259) asserts the absence of `SC_FINDING_06`/`07`; the only excursion check is *negativity* of `excursion_minutes` (harness.py l.1269). WHO/PAHO/CDC all mandate 2–8 °C with monitored excursions (sources 13–15).
- **How**: In `compute_real_data_findings`, when `set_temp_c`/`product_type`/`excursion_temp_c`-like columns exist, apply a band check `[2, 8]` (or `set_temp_c ± tolerance`) instead of the generic `[−273.15, 2000]` bound; emit a new `SC_FINDING_12_COLD_CHAIN_EXCURSION` with excursion row count, max °C, and total excursion minutes; flip the cold-chain test's negative control to expect it. No new dependencies (pure Python, mirrors `_scan_temperature`).

### R2 — Complete the OTIF on-time window and add program benchmarks (P1, effort S)
- **What**: Treat early deliveries outside the allowed pre-window as on-time *misses*; parameterize targets (90% prepaid on-time / 98% collect-ready / 95% in-full) and add fine-exposure math to the finding.
- **Why (fact-based)**: `on_time_ok = d_act <= d_prom` (harness.py l.1049) counts any early arrival as on-time, but Walmart's MABD window allows at most 1–3 days early and charges early as a miss (source 4/5). The flat `otif_rate < 90` warning (l.1079) ignores the 98%/95% mandate regime; the harness's excellent denominator audit (finding 07) then understates the *contractual* miss rate.
- **How**: Extend `SC_FINDING_03`/`07` with an optional earliest-allowed date column (`earliest_date`/`ship_not_before`) or a metadata-declared window width; split `on_time_masked` into early vs late; add `benchmark_targets` and `estimated_fine_usd` (missed cases × COGS × 3%) to `metric_value` when a cost column is present. Update the OTD test expectations accordingly.

### R3 — Add an SPC capability audit: recompute Cpk and check spec violations (P1, effort S→M)
- **What**: When USL/LSL (or one-sided spec) columns coexist with a measurement column, recompute `Cpk = min(USL−μ, μ−LSL)/(3σ)`, flag Cpk < 1.33 (warning) and < 1.0 (blocker-grade), and cross-check any supplied `within_spec_flag`/`cpk_index` against the recomputation.
- **Why (fact-based)**: The `spc_control_charts` test dataset includes `usl_mm/lsl_mm/cpk_index/within_spec_flag` and an out-of-spec part (`cpk 0.62`, `dimension 10.15 > USL 10.10`, tests l.492) and the harness flags only ragged intervals — `_verify_spc` (l.163–175) asserts nothing quality-related. Capability assessment against spec limits is the canonical SPC practice (NIST sources 3/4/13).
- **How**: New finding `SC_FINDING_13_PROCESS_CAPABILITY` in `compute_real_data_findings`; reuse `_to_float`; group measurements by the existing machine/subgroup entity column; optionally add a minimal Western-Electric run-rule pass (8-in-a-row, 2-of-3 beyond 2σ) over the time-ordered series — same statistics-only machinery as finding 08.

### R4 — Fix the bullwhip metric: mean-normalized BWR, per-echelon grouping, cause flags (P1, effort S)
- **What**: Compute `BWR = (Var(O)/mean(O)²) / (Var(D)/mean(D)²)` — the formula already written in the harness's own angle SC_04 (playbooks.py l.366–368) — grouped by echelon/SKU (not pooled), and flag batching/promo correlates.
- **Why (fact-based)**: Gate 5 and `SC_FINDING_01` use the raw `Var(O)/Var(D)` pooled over all sample rows (harness.py l.783–787, l.886–890), which conflates mean shifts with variance amplification and cannot localize *where* the whip originates; Lee et al.'s four causes (demand-signal processing, batching, price fluctuations, shortage gaming) require localization to be actionable (source 19). The bullwhip test's ground truth (`order_qty` swings against flat ~50 demand, `promo_flag` present) even carries a `promo_flag` column the harness never reads.
- **How**: In finding 01, group by an echelon/warehouse/SKU key when present; report both raw and normalized ratios; add MOQ-batching and promo-correlation indicators to `metric_value`. The design doc `docs/research/additional_industries_playbooks.md` (l.221–225) already specifies the normalized formula — implementation is a small edit.

### R5 — Differentiate service levels and add intermittent-demand steering to safety stock (P2, effort M)
- **What**: Key the safety-stock z-score off `abc_class`/`xyz_class` when present (e.g., 95/97.5/99% tiers), compute per-SKU fill rate β = Σdelivered/Σordered, and detect intermittent demand patterns (zero share + demand-size CV) steering to Croston/SBA instead of the normal-approximation formula.
- **Why (fact-based)**: `SC_FINDING_03` hardcodes `z_95 = 1.65` for every SKU (harness.py l.1066) while the test data ships `abc_class`/`xyz_class` columns the harness never reads (tests l.603–616); King's method and standard practice differentiate service level by item class (source 7/9), and Croston/SBA is the accepted treatment for lumpy demand (source 5). The ABC-XYZ angle (SC_01) promises this matrix; no finding delivers it.
- **How**: Extend finding 03's SS/ROP block to read class columns and emit per-class service-level deltas; add a small intermittent-demand scan (zero-share > 40% of demand rows, non-zero-demand CV) that emits guidance text pointing to Croston/SBA and (per BP1) feeds *uncensored* demand moments once R1's sibling work lands. Pure `statistics`-based; no new deps.

### 5.6 Validation of `docs/swarm/SOTA_ROADMAP.md` SUPPLY_CHAIN items
- **"Naming-independent IoT channel detection … rather than column names" — VALIDATED.** Every telemetry/impossibility check is name-driven: `_BOSCH_STATION_COL_REGEX`/`_CMAPSS_SENSOR_COL_REGEX` (harness.py l.185–186), the name-list `telemetry_cols` (l.1183–1192), and `_rpm`/`vibration`/`_temp_c` suffix matches (l.1259–1270). A sensor channel named `ch_07` or `proc_var_3` bypasses all checks. (Round-2 router work counted condition-monitoring columns for *routing*, but harness *findings* remain name-based.)
- **"OTIF quantity/date milestone contract: typed in-full and on-time sub-checks with per-milestone evidence on GateCheckResult" — VALIDATED, with progress noted.** `SC_FINDING_07` already decomposes masked in-full vs on-time *counts* (l.1331–1396), but the six quality gates carry no typed OTIF sub-checks and `GateCheckResult` has no per-milestone evidence field. R2 is the natural vehicle; consider adding an `evidence` dict to `GateCheckResult` in `libs/harness_core/models`.
- **"Survivorship finding sensitivity beyond degenerate 0%/100% rates (KM-style estimates)" — VALIDATED.** `SC_FINDING_10` fires only at `fail_rate == 1.0` or `== 0.0` (l.1539–1544); heavily-biased extracts (e.g., 85% failures) pass silently. A distribution-aware heuristic (fire when failure rate > ~60% on a per-asset dataset and recommend censoring-aware survival estimation) is a small first step; full KM needs event-time columns.

---

## 6. Sources

1. Vorne Industries — "World-Class OEE" (OEE = Availability × Performance × Quality; 85% world-class; Nakajima TPM origins) — https://www.oee.com/world-class-oee/
2. Vorne Industries — "Six Big Losses" — https://www.oee.com/oee-six-big-losses/
3. NIST/SEMATECH e-Handbook of Statistical Methods, §6.3.2 — control charts, 3-sigma limits, Western Electric (WECO) run rules — https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc32.htm
4. NIST/SEMATECH e-Handbook of Statistical Methods, §6.1.6 — "What is Process Capability?" (Cp/Cpk) — https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm
5. Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (3rd ed.), §13.2 — Croston's method, Syntetos–Boylan bias, Shenstone & Hyndman — https://otexts.com/fpp3/counts.html
6. Wikipedia — "Bullwhip effect" (with Lee, Padmanabhan & Whang 1997, *Management Science* 43(4):546–558, DOI 10.1287/mnsc.43.4.546; four causes) — https://en.wikipedia.org/wiki/Bullwhip_effect
7. Morsa — "OTIF (On-Time In-Full): Formula, Walmart Rules and Fines" (updated Nov 2026; cites SPS Commerce, 8th & Walton, Walmart Retail Link OTIF FAQ) — https://morsa.ai/guides/otif-on-time-in-full
8. SPS Commerce — "Walmart's OTIF Performance Metrics" (Feb 2024 thresholds) — https://www.spscommerce.com/community/articles/walmart-otif-metrics
9. SPS Commerce — "Walmart OTIF Fundamentals" (MABD windows, case-level scoring, denominator rules) — https://www.spscommerce.com/community/articles/walmart-otif-fundamentals
10. GS1 — EPCIS standard (visibility event data; EPCIS 2.0, June 2022) — https://ref.gs1.org/standards/epcis/
11. NASA — "CMAPSS Jet Engine Simulated Data" (Turbofan Engine Degradation Simulation; Saxena, Goebel, Simon & Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008) — https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
12. NASA Dashlink — "Prognostics Data Challenge" (PHM08 asymmetric scoring function; late predictions penalized more heavily) — https://c3.ndc.nasa.gov/dashlink/projects/15/
13. NASA — Prognostics Center of Excellence (PCoE) Data Set Repository — https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
14. NASA — "IMS Bearings" (Qiu, Lee, Lin & Yu, *J. Sound and Vibration* 289:1066–1090, 2006) — https://data.nasa.gov/dataset/ims-bearings
15. WHO — Controlled Temperature Chain (CTC): long-term +2 °C to +8 °C storage condition — https://www.who.int/teams/immunization-vaccines-and-biologicals/essential-programme-on-immunization/supply-chain/controlled-temperature-chain-(ctc)
16. PAHO/WHO — Cold chain FAQ (2–8 °C for freeze-sensitive vaccines) — https://www.paho.org/en/immunization/cold-chain
17. CDC — Vaccine Storage and Handling Toolkit (July 2026) — https://www.cdc.gov/vaccines/hcp/downloads/storage-handling-toolkit.pdf
18. WHO — Vaccine Management Handbook: "How to monitor temperatures in the vaccine cold chain" (WHO/IVB/15.04) — https://www.who.int/publications/i/item/WHO-IVB-15.04
19. Hapag-Lloyd — "Detention and Demurrage — What is the D&D charge in shipping?" (free-time mechanics) — https://www.hapag-lloyd.com/en/online-business/digital-insights-dock/insights/2024/06/detention-and-demurrage--what-is-the-d-d-charge-in-shipping---.html
20. King, D. J. — "Cracking the Safety Stock Puzzle" (combined demand + lead-time variability formula; MIT 2.810 course reading) — https://web.mit.edu/2.810/www/files/readings/King_SafetyStock.pdf
21. MDPI *Forecasting* — "A Reproducible, Leakage-Free Pipeline for Censored Demand" (inverse-Mills-ratio recovery benchmarked against maximum-likelihood Tobit) — https://www.mdpi.com/2411-5134/11/5/89
22. *International Journal of Forecasting* — "Demand forecasting under lost sales stock policies" (censored demand estimation; spiral-down effect) — https://www.sciencedirect.com/science/article/pii/S0169207023000961
23. arXiv — FreshRetailNet-LT: stockout-annotated censored-demand dataset paper — https://arxiv.org/html/2505.16319v3
24. Redbeam — "Cycle Counting: Methods, Frequency, and Accuracy Benchmarks" (IRA benchmarks, ABC frequency) — https://redbeam.com/blog/cycle-counting-methods
25. Strategos — "Cycle Counting & Inventory Record Accuracy" (IRA program case data) — https://strategosinc.com/RESOURCES/10-Inventory/CC2/cycle_count.htm
