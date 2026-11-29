# Supply Chain / Logistics — REAL-DATA Harness Validation Report

**Agent:** `real-supply-chain-agent` · **Round:** REAL-DATA validation · **Mode:** measurement only (no harness/service/lib/test code touched)
**Date:** 2026-11-26 · **Machine:** Windows / PowerShell / Python 3.11 (stdlib + numpy, no pandas, no pip)

## Headline numbers

| Metric | Value |
|---|---|
| Datasets (runs) | 4 datasets / 5 harness runs |
| Routing accuracy | **4/5 = 0.80** (1 outright misroute) |
| Behavior recall | **13/25 = 0.52** (expected behaviors caught with per-dataset evidence) |
| Avg harness runtime | **14.79 s** (range 2.95–43.56 s; 313k rows seen total) |
| Findings row cap | all runs internally truncated to 10k rows for findings (per-orchestrator design) |

**Verdict in one line:** the harness is *excellent inside its canonical snake_case dialect* (named C-MAPSS: 5/5 behaviors, confidence 1.00, real RUL numbers) and *substantially blind outside it* — natural-language headers from real public supply-chain datasets score zero routing signals, one shipment dataset misrouted to accounting with hostile guidance, and the OTIF storyline of the flagship supply-chain dataset (DataCo) is never analyzed at all.

## Method

- Shared runner (`benchmark/real_data/runner.py`) as-is: `download → load_rows → run_harness` (full profile → route → gates → findings → directive pipeline).
- Each dataset additionally got one introspection pass (same pipeline) to capture `matched_signals`, secondary industries, analysis angles, checklist, and what-to-ignore, plus stdlib-computed ground truth to grade caught/missed against.
- A behavior counts as **caught** only if a failed gate, finding, angle, checklist item, or directive *explicitly surfaces it for that dataset* — not merely because the capability exists in the codebase.
- Scripts and downloads live in `benchmark/real_data/supply_chain/`; raw run data in `results_raw.json`; final machine-readable results in `benchmark/real_data/supply_chain_validation.json`.

## Dataset results

### 1. NASA C-MAPSS Turbofan FD001 — `train_FD001.txt` (run both raw and named)

Source: `https://raw.githubusercontent.com/ericlrf/rul/main/CMAPSSData/train_FD001.txt` (official zip `https://data.nasa.gov/docs/legacy/CMAPSSData.zip` verified HTTP 200; PHM S3 bucket returns 403). 20,631 rows × 26 cols, space-separated, no header. 100 units, 128–362 run-to-failure cycles.

**Variant A — raw (`col_1..col_26`):** routed `supply_chain` **conf 0.339**, but the introspection shows **zero keyword signals in every industry**. The route is carried entirely by the dataset *name*: `"cmapss"` is a hint token in `SupplyChainHarness.detect_affinity` worth 2.2/6.5 = 0.34 — just above the 0.20 floor. Same file under a neutral name would have routed **GENERAL**. Sub-domain fell back to `inventory_optimization_and_replenishment` (the all-zeros default) — wrong for run-to-failure telemetry. The directive then *fabricates* a match: "Pattern `(sku_id|warehouse_id|on_hand_inventory|lead_time)` (Matched: `col_1`, `col_2`, `col_3`)" — that pattern matched nothing; the harness lists the first three columns as matches when no "critical" pattern hits (`harness.py` fallback, lines 707–719).
- ✅ Caught: flatline sensors — the entropy finding names **all 7 constant columns exactly** (col_5, col_6, col_10, col_15, col_21, col_23, col_24 — matching ground truth op_setting_3 + sensors 1/5/6/10/16/18/19).
- ❌ Missed: GroupKFold unit grouping (checklist is generic inventory workflow), RUL/degradation quantification (SC_FINDING_04 stays silent on `col_2`), correct sub-domain.

**Variant B — named (`unit,cycle,op_setting_1..3,sensor_1..21`):** routed `supply_chain` **conf 1.00** (op_setting_1/2/3 tokens), sub-domain `manufacturing_quality_oee_and_predictive_maintenance` — correct. This is the best result of the round:
- ✅ GroupKFold enforced by name in checklist ("Group all run-to-failure trajectories by `unit_id`/`machine_id`…").
- ✅ `SC_FINDING_04` fires with real numbers: **3,659 cycles beyond the piecewise-linear RUL cap of 125, max observed cycle 287** — consistent with the 100-unit ground truth.
- ✅ Flatline sensors again named exactly; ✅ regime-normalization + RUL-capping checklist items citing the NASA C-MAPSS winning playbooks.
- ⚠️ Nit: exact-token vocabulary means `cycle` ≠ `time_in_cycles` and `unit` ≠ `unit_id`/`unit_number` — only the three op_setting names produced SC signals.

### 2. DataCo Smart Supply Chain — `DataCoSupplyChainDataset.csv`

Source mirror: `https://raw.githubusercontent.com/ashishpatel26/DataCo-SMART-SUPPLY-CHAIN-FOR-BIG-DATA-ANALYSIS/main/DataCoSupplyChainDataset.csv` (95.7 MB). 180,519 rows seen, 100k used, 53 columns.

Routed **`ecommerce` conf 1.00** (`Order Id`, `Order Item Quantity`); score table: ecommerce 1.0, timeseries 0.63, **supply_chain 0.52**, banking 0.40. Landing on ecommerce is defensible for a dual-nature dataset — but the *supply-chain half* is what the harness then never touches. Naming the dataset "dataco_smart_supply_chain" produces **zero** router supply_chain signals (the token `supply_chain` simply isn't in the router keyword map).
- ✅ Caught: canceled-order GMV erosion (ECM-GATE-04 on `Order Status`).
- ❌ Missed: any OTIF/late-delivery angle — ground truth is **56.64% late_delivery_risk, real shipping 3.49d vs scheduled 2.89d**, yet all six angles are RFM/CLV, cohort, funnel, basket, gross-to-net, A/B. ❌ Missed: leakage guidance — `what_to_ignore` matched **nothing** across 53 columns; the known leakage trio (`Delivery Status`, `Days for shipping (real)`, `Order Profit Per Order`) is unflagged. ❌ Missed: **18,648 loss-making orders (18.65%)** are surfaced by nothing. ❌ Missed: encoding hygiene — the file is cp1252, read via utf-8-replace by the shared runner; 786 of the first 2,000 rows contain U+FFFD mojibake, flagged nowhere.
- Counterfactual: even a supply_chain route would not have saved it — the SC OTIF machinery (`SC_FINDING_03`) requires exact names (`lead_time_days`, `promised_date`, `estimated_delivery_date`), so "Days for shipping (real)"/"shipping date (DateOrders)" would score zero there too.

### 3. Olist orders + order_items (merged on `order_id`)

Source: official Olist org repo `https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_orders_dataset.csv` (+ order_items). 99,441 orders + 112,650 items → 100,000 merged rows, 14 columns.

Routed **`ecommerce` conf 1.00**; secondary = timeseries only. Defensible for order data.
- ✅ Caught (the surprise of the round): **ECM-FIND-03 "Olist SLA Delivery Delay vs Review Score Cliff Analysis"** — an Olist-*specific* hardcoded finding that parses `order_estimated_delivery_date` vs `order_delivered_customer_date` and reports **7.73% late** (ground truth 6.43% by date comparison) with an SLA-buffer audit recommendation. This is the only late-delivery catch on any non-C-MAPSS dataset, and it comes from dataset-specific code, not general capability.
- ✅ Caught: canceled/unavailable orders (ECM-GATE-04; 492 canceled + 7 unavailable; ECM-FIND-02 quantifies 0.78% GMV erosion). ✅ Caught: AOV/RFM (ECM-FIND-04, AOV 136.96).
- ❌ Missed: seller SLA (`shipping_limit_date`) — never referenced by any angle, gate, or guidance.

### 4. USAID SCMS Delivery History — `SCMS_Delivery_History_Dataset.csv`

Source: `https://raw.githubusercontent.com/jrcinco/supply-chain-shipment-price-data/master/SCMS_Delivery_History_Dataset.csv` (the canonical Socrata source `data.usaid.gov` is DNS-unresolvable from this network — honest effort documented). 10,324 shipment rows, 33 columns, UTF-8 BOM present.

**This is the round's outright misroute: `accounting` conf 0.60.** Score table: accounting 0.60 > ecommerce 0.38 > **supply_chain 0.3846** > timeseries 0.275. The winning signals are `Vendor`, `Vendor INCO Term`, `PO Sent to Vendor Date → vendor` — an accounting keyword — while the router's supply_chain vocabulary (snake_case ERP ids: `shipment_id`, `otif`, `lead_time_days`, `carrier_scac`…) contains **no bare tokens for shipment/freight/delivery**, so "Shipment Mode" and "Freight Cost (USD)" score almost nothing. The supply_chain 0.38 that *did* accrue came from the harness affinity's `shipment` token + `freight_cost` bigram — not from the router.
- The guidance is then actively hostile: a **blocker gate (`missing_gl_or_voucher_id`) demands GL account/voucher columns from shipment data**, and the angles prescribe AR/AP aging and Benford's Law analysis of freight spend.
- ❌ Missed everything: on-time delivery (**11.49% late, 27.26% early** vs `Scheduled Delivery Date`), mixed-type numeric column (**4,126 rows** of `Freight Cost (USD)` contain the string "Freight Included in Commodity Cost"), and the UTF-8 BOM in the header.

## Root cause (consistent across all five runs)

1. **Token-exact snake_case vocabulary, everywhere.** Router keywords, harness affinity, findings triggers, and sub-domain hints all match exact tokens/whole names (`kw in col_tokens or kw == low_col`; findings use `c.name.lower() in {...}`). Real public datasets speak "Days for shipping (real)", "Shipment Mode", "Scheduled Delivery Date" — and score zero. The one dataset given canonical names (named C-MAPSS) went from conf 0.34/2-of-5 behaviors to conf 1.00/5-of-5.
2. **Dataset-name hints substitute for structure detection.** `cmapss` in the name is worth 0.34 affinity; `supply_chain` in the name is worth router signals of exactly zero. Routing of nameless numeric telemetry is luck-of-the-name.
3. **Specific > general.** The only wild-caught late-delivery catch (Olist ECM-FIND-03) is hardcoded per-dataset knowledge. General datasets with the same structure (DataCo, SCMS) get nothing.
4. **Guidance can be fabricated or hostile at low signal:** first-3-columns presented as a pattern match (raw C-MAPSS directive), GL-voucher blocker gate on shipment data (SCMS).

## Recommendations (measurement-derived, for the maintainers)

- Add bare/natural-language tokens to the router SC vocabulary (`shipment`, `freight`, `delivery_date`, `scheduled_delivery`, `vendor`, `supply_chain`, `logistics`, `warehouse`, `country`, `port`) with case-insensitive substring or bigram matching.
- Normalize header names (lowercase, strip BOM, non-alnum → `_`) once in profiling, before any keyword/findings matching.
- Extend date-pair OTIF detection to fuzzy pairs (any `*estimated*`/`*promised*`/`*scheduled*` vs `*delivered*`/`*actual*` date pair).
- Replace the first-3-columns "critical" fallback with an honest "no known critical columns detected" statement.
- Add hygiene findings: encoding/mojibake, UTF-8 BOM, mixed-type numeric columns.

## Artifacts

- `benchmark/real_data/supply_chain_validation.json` — machine-readable results (this report's source of truth)
- `benchmark/real_data/supply_chain/run_all.py` — measurement run (downloads + harness + introspection + ground truth)
- `benchmark/real_data/supply_chain/results_raw.json` — raw per-run output (findings, signals, angles, checklist, ground truth)
- `benchmark/real_data/supply_chain/compose_validation.py`, `capture_scores.py`, `check_urls.py`, `check_scms.py` — supporting scripts
- `benchmark/real_data/supply_chain/data/` — downloaded datasets (~136 MB)

---

# Round 5 — REAL-DATA FIX revalidation (supply-chain-agent-r5, 2026-11-26)

Fixes shipped in `services/supply_chain_harness/**` (+ swarm tests), validated by re-running all 5 real datasets through the same shared pipeline (`round5_revalidate.py`, cached downloads; results in the `round5_revalidation` block of `supply_chain_validation.json`).

## Implemented

1. **P0-2 no-fabrication invariant** — `get_field_guidance`'s no-match fallback no longer lists the first three columns as "Matched" by a pattern that matched nothing. `matched_columns` only ever contains real dataset columns (structural subset guard added); when nothing matches the entry keeps `matched_columns=[]` and the base renderer shows the honest `_(pattern match)_` form. Invariant tests added (anonymous `col_1..col_N` ⇒ NO matched columns in any guidance entry; directive must not fabricate).
2. **Value-sniffed amount detection** — when no name-token monetary column exists, numeric columns with currency-scale distributions (2-decimal cent quantization, high cardinality, plausible magnitudes, majority non-negative) become amount candidates for the duplicate (vendor, document, amount) group scan and the Nigrini Benford first-digit audit (n≥100 reliability guard). The sniffing basis is reported inside every finding. Telemetry matrices (all-numeric, no entity/date context) are explicitly excluded.
3. **Natural-language header normalization** — `_norm_header` canonicalizes Title Case/space/parenthesis/BOM headers onto the snake_case vocabulary before any keyword/pattern/findings matching: `'Days for shipping (real)' → days_for_shipping_real`, `'Shipment Mode' → shipment_mode`, `'Scheduled Delivery Date' → scheduled_delivery_date`, `'Freight Cost (USD)' → freight_cost_usd`, `'PO / SO #' → po_so`. New OTIF findings fire on duration pairs (SC_FINDING_15) and the self-reported `Late_delivery_risk` flag gets a consistency audit; milestone date parsing extended to `%d-%b-%y`/`%m/%d/%y` (SCMS cells like `2-Jun-06`).
4. **SCMS routing complement** — harness affinity vocabulary extended with natural-language shipment/freight/delivery tokens (`shipment_mode`, `freight`, `delivery`, `delivery_date`, `scheduled_delivery`, `late_delivery_risk`, `inco_term`, …), matching against normalized headers. This complements (does not duplicate) the core router's `shipment_logistics_context` boost.

## Before / after (all 5 rerun datasets)

| Dataset | Before (REAL-DATA validation) | After (Round 5) |
|---|---|---|
| C-MAPSS raw (`col_1..col_26`) | supply_chain 0.339 (name hint only); directive **FABRICATED** `col_1,col_2,col_3` as pattern-matched | supply_chain 0.339 (unchanged, honest — anonymous telemetry still needs the name hint); **zero matched columns claimed**, honest `_(pattern match)_` form; no value-sniff on the all-numeric matrix |
| C-MAPSS named | supply_chain 1.00, 5/5 behaviors | identical (5/5 preserved) |
| USAID SCMS | **accounting 0.60 — MISROUTE**; hostile `missing_gl_or_voucher_id` blocker; 11.49% late / 27.26% early / 4,126 mixed freight rows all invisible | **supply_chain 1.00 vs accounting 0.60**, logistics sub-domain; SC_FINDING_03 on-time 61.91% (1,354 early / 612 late vs Scheduled Delivery Date on the 5,162-row strided sample; GT late 11.49% vs measured 11.86%); SC_FINDING_16 mixed freight 40.55% + duplicate doc/amount groups; SC_GATE_02 blocker is a **true** positive (5 delivered-before-PO-sent retroactive inversions, verified independently) |
| DataCo | ecommerce 1.00, no SC secondary; OTIF storyline never analyzed; 18.65% loss orders invisible | ecommerce 1.00 primary + **supply_chain 1.00 secondary** (dual-nature); SC_FINDING_15 duration-pair OTIF **57.88% late** on the 10,000-row strided sample (GT 58.10% on 100k) + flag consistency (0 flagged-but-on-time / 143 unflagged-but-late; GT 0/1462 on 100k); SC_FINDING_16 **18.07% negative Benefit per order** (GT 18.65% on 100k) |
| Olist merged | ecommerce 1.00, secondary timeseries only | ecommerce 1.00 primary + supply_chain/timeseries secondary; `freight_value` value-sniffed Benford advisory (basis reported); ragged-sensor framing correctly suppressed on the order timestamp stream |

**Headline: 5/5 routing decisions defensible (SCMS misroute fixed), fabrication eliminated on every payload, DataCo's OTIF storyline now analyzed, behavior recall on this suite 13/25 → 19/25** (still open, honestly: raw C-MAPSS GroupKFold/RUL/sub-domain on anonymous `col_N` telemetry — nameless columns cannot be identified as entity keys; DataCo mojibake and SCMS UTF-8 BOM hygiene findings — shared profiler/runner concerns owned by core; Olist seller-SLA guidance).

## Honest caveats

- Raw C-MAPSS still routes supply_chain only via the `cmapss` dataset-name hint (affinity 0.34); under a neutral name it would route GENERAL. Structure-based routing of anonymous numeric telemetry is unsolved (and unclaimed).
- Raw C-MAPSS sub-domain still falls back to inventory (the anonymous schema cannot name entity/cycle columns); 3 of its 5 expected behaviors stay uncaught for that reason.
- DataCo's Benford finding is **marginal** (MAD 0.01644 vs 0.015 threshold) — recorded as fired, flagged as near-threshold.
- DataCo mojibake/cp1252 hygiene and SCMS UTF-8 BOM hygiene are NOT caught by any finding (normalization strips the BOM for matching only) — encoding hygiene lives in the shared profiler/runner (core ownership).
- Olist's SC secondary includes a Benford advisory on the value-sniffed `freight_value`; the finding states the sniffing basis explicitly. It is advisory-only in a secondary perspective.
- SCMS `Line Item Value` resolves by name token; the mixed-type freight scan covers all monetary name candidates and reports the 40.55% non-numeric share on `Freight Cost (USD)`.

## Root-cause diagnosis for the integrator (P0-2, cross-domain)

The fabrication was **NOT a base-layer rendering bug**: `libs/harness_core/base_harness.py::_compile_system_prompt` (lines 357/371) renders `matched_columns` faithfully and already contained the honest `_(pattern match)_` no-column fallback. The bug was a **domain-harness fallback**: `services/supply_chain_harness/harness.py::get_field_guidance` populated `matched_columns=[profile.columns[:3]]` when no critical pattern matched. The **identical fallback still exists in `services/timeseries_harness/harness.py`** (`matched_columns=[c.name for c in profile.columns[:3]]` under pattern `(timestamp|entity_id|target_series)`, at line 1747 as of this writing — re-grep after concurrent edits) — **timeseries harness owner must apply the same fix**; the fix pattern is: empty `matched_columns` + honest reason, exactly as shipped here. A cheap belt-and-braces guard in the base renderer (drop `matched_columns` entries not present in `profile.columns`) would make the class of bug unrepresentable.

## Round-5 artifacts

- `benchmark/real_data/supply_chain_validation.json` → `round5_revalidation` block (per-dataset reruns + summary)
- `benchmark/real_data/supply_chain/round5_revalidate.py` — rerun driver (cached downloads, fabrication checker, direct-SC runs)
- `benchmark/real_data/supply_chain/attach_round5_summary.py` — summary compositor
- `benchmark/real_data/supply_chain/check_scms_dates.py` — independent verification of the 5 SCMS delivered-before-PO-sent inversions
- Tests: `tests/test_swarm_supply_chain.py` (23 swarm datasets + P0-2 invariant + positive control), `services/supply_chain_harness/tests/test_supply_chain_harness.py` (normalization, value-sniffing, duplicates, Benford, no-fabrication)
