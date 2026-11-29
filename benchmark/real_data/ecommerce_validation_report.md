# REAL-DATA Validation Report — E-Commerce / Retail Domain

**Agent:** `real-ecommerce-agent` · **Round:** REAL-DATA (full-size public datasets) · **Date:** 2026-11-25
**Method:** measurement only — no harness/service/lib/test code was modified.
**Runner:** shared `benchmark/real_data/runner.py` (`run_full()`, default `max_rows=100_000`), stdlib-only, run from repo root.
**Raw outputs:** `benchmark/real_data/ecommerce/results/*_result.json` · ground truth: `benchmark/real_data/ecommerce/ground_truth_stats.json` (computed independently with `ground_truth_stats.py`, no harness code involved).
**Round-5 follow-up:** the misses below were fixed by `ecommerce-agent-r5` on 2026-11-26 — see the [Round-5 Re-Validation](#round-5-re-validation-2026-11-26-fixes-and-re-measurement) section at the bottom of this report; quirk recall moved from 9/19 to 15/19 (domain-only: 6/19 → 11/19).

---

## Datasets (all mirrors verified by downloading before measurement)

| # | Dataset | Source (raw) | Rows seen / used | Routed | Conf | Sec | Gate fails |
|---|---------|--------------|------------------|--------|------|-----|-----------|
| 1 | Sample Superstore 2014-2017 (retail orders) | `raw.githubusercontent.com/JeremyISL-Hub/Sample_Superstore/main/Sample_ Superstore.csv` | 9,994 / 9,994 | **ecommerce** / merchandising_basket_and_conversion_funnel | 1.000 | 1.84 | 0 |
| 2 | IBM Telco Customer Churn (telecom CRM) | `raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv` | 7,043 / 7,043 | **ecommerce** / customer_retention_clv_and_rfm | 0.782 | 2.03 | 0 |
| 3 | Olist Brazilian E-commerce Orders (official Olist repo) | `raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_orders_dataset.csv` | 99,441 / 99,441 | **ecommerce** / customer_retention_clv_and_rfm | 1.000 | 4.52 | 1 (ECM-GATE-04) |
| 4 | UCI Online Retail 2010-2011 (UK gift store, full mirror) | `raw.githubusercontent.com/Huyen-P/UCI_Online_Retail_Analysis/main/01_online_retail_main.csv` | 541,909 / 100,000 | **ecommerce** / customer_retention_clv_and_rfm | 1.000 | 5.48 | 1 (ECM-GATE-02, blocker) |

**Routing: 4/4 correct (100%).** All four full-size public e-commerce datasets routed to `ecommerce`. Telco churn is an honest edge case (telecom CRM, no telecom industry exists in `IndustryType`); the router chose `ecommerce/customer_retention_clv_and_rfm` at **0.782 confidence — the lowest of the four**, which is appropriate uncertainty for out-of-domain data, and the retention sub-domain matches the analytical shape. No misroutes to banking/HR/healthcare/accounting/timeseries occurred.

**Mirror-hunting honesty note:** web search was unavailable (empty results), so mirrors were located via the unauthenticated GitHub repo/tree APIs and verified by downloading. The first Superstore candidate (`leonism/sample-superstore`) was **rejected before measurement**: it is a year-shifted 2015-2018 variant concatenated with 806 junk lines from unrelated sheets (`Person,Region`, `Returned,Order ID` lookups). The chosen mirror is the clean canonical 9,994-row 2014-2017 dataset. All four committed mirrors downloaded successfully and were verified against known row counts/shapes (9,994 / 7,043 / 99,441 / 541,909).

---

## Per-dataset detail

### 1. Sample Superstore — routed ✓, quirks largely MISSED

Ground truth (computed independently): 9,994 line items → 5,009 unique Order IDs (4,985 duplicate-ID lines; max 14 lines/order); **1,871 negative-Profit rows** (min −6,599.98); Ship Date ≥ Order Date everywhere; mixed date separators (M/D/YYYY and MM-DD-YYYY); constant `Country`.

| Expected quirk | Verdict |
|---|---|
| Duplicate Order IDs across line items (grain hazard) | **MISSED** — ECM-FIND-07 only detects exact duplicate rows (0 here). ECM-FIND-04's text counted 5,009 distinct orders but its headline metric was a "repeat customer rate" of **99.37% computed from line-item counts per customer** — line items conflated with repeat purchases. No finding flags that AOV/funnel metrics must dedupe to order grain. |
| 1,871 negative-Profit rows (returns/losses) | **MISSED — structurally invisible.** `Profit` is absent from `_PRICE_QUANTITY_TOKENS` (ECM-GATE-02 passed) and from the GMV token list; `Sales` is not recognized as a GMV column so `gross_gmv=0` and the GMV-erosion finding (ECM-FIND-02) never fired. Zero gate failures on the dataset whose defining quirk is returns. |
| Ship Date vs Order Date funnel | **MISSED** — ECM-FIND-05 fired as a vacuous fallback (`profiled_session_rows = 9994.0`, i.e. the row count). No code path computes fulfillment lag from the two date columns. |
| Mixed date separators | **MISSED** — no date-format/parseability finding exists. |
| Row ID identifier; constant Country | **CAUGHT** — `what_to_ignore_matched=['Row ID']` + SOTA entropy audit flagged Row ID (unique key) and `Country` (zero entropy). |

Bonus catches: SOTA skew audit flagged Sales (skew 12.97)/Quantity/Discount for log transforms.

### 2. IBM Telco Customer Churn — routed ✓ (0.782, honestly defensible), key quirks MISSED

Ground truth: 7,043 customers; **11 blank `TotalCharges`** (all zero-tenure); churn 26.54% Yes; `customerID` unique; `SeniorCitizen` 0/1 with 83.79% zeros.

| Expected quirk | Verdict |
|---|---|
| 11 blank TotalCharges (string-typed numeric) | **MISSED** — 0.16% null ratio, far under the CORE 20% missingness threshold; TotalCharges also fell out of numeric profiling (SOTA stats saw only 5 numeric features), so the mixed-type hazard went unflagged. |
| 26.5% churn class imbalance | **MISSED** — `Churn` doesn't match ECM-FIND-06's conversion-event tokens; no generic minority-class check exists. |
| customerID identifier | **CAUGHT** (partially) — SOTA entropy audit lists it as a unique-key column; note the domain `what_to_ignore` list did **not** match it (unlike Superstore's Row ID) — inconsistent identifier handling. |
| SeniorCitizen 0/1 encoding | **CAUGHT** — CORE zero-inflation screen (zero_share 0.8379). |

Honest positives: the router's 0.782 confidence and the collinearity scan auto-identifying `tenure → Churn` as the modeling target (r = −0.35) are exactly right. Honest negative: domain findings fire vacuously on non-commerce data — RFM emitted **AOV/repeat = 0.0** and the "funnel" finding counted 7,043 customers as `profiled_session_rows`. No input-existence guard.

### 3. Olist Orders (full 99,441 rows) — routed ✓, partial catches; dataset-specific finding shines

Ground truth: status mix delivered 96,478 / canceled **625** / unavailable **609** / shipped 1,107 / invoiced 314 / processing 301 / created 5 / approved 2; **2,965 missing `order_delivered_customer_date`**; 7,827/96,476 = **8.11% late** deliveries vs estimated date.

| Expected quirk | Verdict |
|---|---|
| canceled orders (625) | **CAUGHT** — ECM-GATE-04 failed citing `order_status contains ['canceled']` (warning severity). |
| unavailable orders (609) | **MISSED** — `invalid_statuses` = {cancelled, canceled, returned, refunded, voided, failed}; Olist's `unavailable` ("seller never shipped") is absent, so 609 dead orders pass the gate. |
| 2,965 missing delivery dates | **MISSED** — below the 20% missingness threshold; ECM-FIND-03 silently skips missing-date rows with no gap warning (includes 619 canceled + all 609 unavailable). |
| Estimated-vs-actual delivery SLA | **CAUGHT — and accurate.** ECM-FIND-03 (a genuinely Olist-specific finding) computed **8.32% late** on its 10k sample vs **8.11%** independent full-file ground truth, correctly degrading to late-rate when no review-score column exists. |

Scale behavior: profile saw all 99,441 rows; findings/gates ran on an internal 10k sample, transparently recorded (`findings_rows_used=10000`). Runtime 4.52s.

### 4. UCI Online Retail (541,909 lines seen; runner cap → 100,000 used) — routed ✓, best catch rate

Ground truth (full file): 10,624 negative-Quantity lines; 9,288 C-prefixed cancellation invoices; 2,519 zero-price lines; 135,080 missing CustomerID (24.93%; 34.91% in the first 100k used); 10,147 exact duplicate rows; 1,454 missing Descriptions; day-first `InvoiceDate`.

| Expected quirk | Verdict |
|---|---|
| Negative Quantity / C-invoices | **CAUGHT** — ECM-GATE-02 **blocker**: "Quantity (min=−9360), UnitPrice (min=0.0). Isolate credit-memo/return adjustments…"; ECM-FIND-02 built a Gross-to-Net GMV bridge with sign-preserving price×qty logic → **1.94% GMV erosion**. |
| Zero UnitPrice | **CAUGHT** — same gate failure (min=0.0). |
| Missing CustomerID | **CAUGHT** — CORE missing-value screen fired (null_ratio 0.3492 ≥ 0.2). |
| Exact duplicate rows | **CAUGHT** — ECM-FIND-07: 196 dupes in its 10k sample (924 in the 100k used; 10,147 full file — understated by internal truncation, transparently recorded). |
| Day-first InvoiceDate ambiguity | **MISSED** — no date-format check exists. |
| Missing Description (0.27%) | **MISSED** — far below the 20% threshold (minor). |

Truncation honesty: the gate's reported `min Quantity −9,360` comes from the internal 10k sample, while the 100k rows actually profiled contain −74,215 (full file −80,995). Severity correct; magnitude is sample-luck.

---

## Verdict

**Routing: excellent (4/4).** On real, full-size retail data the router is decisive and correct — 3 of 4 at confidence 1.0, and appropriately humble (0.782) on out-of-domain telecom CRM. Scale is a non-issue: 99k rows profiled in 4.5s, 541k-line file capped at 100k in 5.5s.

**Quirk detection: mixed (9/19 ≈ 47% recall overall; ~32% from domain-specific checks alone).**
The harness is strongest exactly where its token dictionaries align with the dataset's column names — Online Retail (`UnitPrice`/`Quantity`/`InvoiceNo`) got a correct blocker + GMV-erosion bridge + missingness + duplicate catches, and the Olist SLA finding was accurate to within 0.2pp of ground truth. But the flagship **Sample Superstore produced zero gate failures**: `Profit` and `Sales` are missing from the harness's token lists, making the dataset's defining quirks (negative-profit returns, line-item grain) structurally undetectable. Two token-list gaps (`profit`/`sales` as monetary tokens; `unavailable` as an invalid status) and one threshold mismatch (20% missingness screen vs. identifier-level gaps like Telco's 11 blanks or Olist's 2,965 missing delivery dates) account for most of the misses. The internal 10k findings truncation is transparently recorded but makes gate magnitudes sample-dependent.

**Surprises (honest):** a vacuous-metric guard is missing (RFM/funnel findings emit 0.0/row-count values when their inputs don't exist); ECM-FIND-04 conflates line items with orders (99.37% "repeat rate" on Superstore); identifier handling is inconsistent across datasets (`Row ID` matched the ignore-list, `customerID` didn't); and mirror quality matters — one candidate Superstore mirror was a multi-sheet concatenation with 806 junk lines and had to be rejected.

**Bottom line:** routing and scale-handling are production-grade; quirk recall on real data is token-dictionary-limited. Fixing three concrete gaps (monetary tokens for profit/sales, `unavailable` in invalid statuses, a low-threshold identifier-gap screen) plus a vacuous-finding guard would convert most of the misses.

---

## Reproduction

```powershell
# from repo root
python benchmark\real_data\ecommerce\ground_truth_stats.py   # independent ground truth
python benchmark\real_data\ecommerce\run_validation.py       # re-download + run all 4 (or pass a slug)
```

Downloads (~65 MB total) land in `benchmark/real_data/ecommerce/`. No pandas, no pip, no harness modifications.

---

# Round-5 Re-Validation (2026-11-26): Fixes and Re-Measurement

**Agent:** `ecommerce-agent-r5` · **Scope:** `services/ecommerce_harness/**`, `tests/test_swarm_ecommerce.py`, `benchmark/real_data/ecommerce_validation.{json,md}` + `benchmark/real_data/ecommerce/` — nothing else touched.

The five fixes below target the misses recorded in this report. Re-validation ran the **same four datasets through the same shared runner pipeline on the same locally cached mirrors** (no re-download): raw outputs in `results/*_round5_result.json`, independent ground-truth cross-checks in `results/round5_revalidation_block.json` (script: `run_round5_revalidation.py`, stdlib-only, no harness code involved).

## Fixes shipped

1. **Monetary/value tokens** — `profit`, `sales`, `revenue`, `gross`, `net_amount`, `amount`, `spend`, `gmv`, `basket_value` added to ECM-GATE-02 price/quantity tokens and the ECM-FIND-02 GMV-bridge value-column candidates (post-checkout leakage columns excluded). Negative profit/margin rows now count as **refund-like GMV erosion** (their full sales value), mirroring the cancelled-order treatment.
2. **`unavailable` order status** — added to the invalid/cancelled set of ECM-GATE-04 and the GMV bridge; new **ECM-FIND-16** (Missing Delivery Confirmation vs Order Status) reports missing `order_delivered_customer_date` rows with a per-status breakdown and flags delivered-without-date integrity contradictions.
3. **ECM-FIND-04 repeat-rate semantics** — AOV and repeat rate recomputed on **unique order/customer keys**; both line-item and unique-key counts reported explicitly.
4. **Vacuous-finding guards** — ECM-FIND-04 emits nothing when its measures are absent/degenerate; ECM-FIND-05 no longer falls back to a vacuous `profiled_session_rows` row count (fires only with a real ROAS-like benchmark column or real funnel-stage columns).
5. **Low-count missingness** — new **ECM-FIND-17** mandatory-field scan (entity/order keys, monetary columns incl. telco-style `*Charges`, order status, purchase/approved timestamps) reports gaps at **any ratio**: info below 20%, warning at/above (leakage columns and delivery dates excluded — the former are legitimately null pre-outcome, the latter covered by ECM-FIND-16).

## Before / After (same datasets, same runner)

| Dataset | Round-4 (before) | Round-5 (after) |
|---|---|---|
| **Sample Superstore** | 0 gate failures; `gross_gmv=0` (Sales not a GMV token); headline metric **99.37 bogus line-item "repeat rate"**; vacuous ECM-FIND-05 `profiled_session_rows=9994.0` | **ECM-GATE-02 blocker: `Profit (min=-6599.978)`** (1,871 negative-Profit rows); ECM-FIND-02 warning: **$468,707.15 / 20.40% refund-like GMV erosion across 1,871 rows** (Gross $2,297,200.86); ECM-FIND-04: **AOV=$458.61 per unique order** (9,994 lines → 5,009 unique orders, 4,985 duplicate-key lines; repeat 98.5% unique-key vs 99.4% line-item, both reported) |
| **IBM Telco Churn** | vacuous ECM-FIND-04 **AOV=0.0** + ECM-FIND-05 counting 7,043 customers as sessions; 11 blank TotalCharges (0.16%) invisible | both vacuous findings **gone**; **ECM-FIND-17 info: TotalCharges 11 missing (0.16%)**; SOTA diagnostics unchanged (tenure→Churn r=−0.35, skew, entropy, zero-inflation); routing confidence unchanged at 0.782 |
| **Olist Orders** | GATE-04 caught `canceled` only; 609 `unavailable` passed; 2,965 missing delivery dates unflagged; vacuous ECM-FIND-04 AOV=0.0 | **GATE-04 now fails on `['canceled', 'unavailable']`** (66 + 56 in the 9,945-row strided sample); **ECM-FIND-16: 287/9,945 missing delivery dates**, all in unfulfilled statuses (shipped 108, canceled 66, unavailable 56, invoiced 28, processing 29); ECM-FIND-17 info: `order_approved_at` 19 missing (bonus catch); SLA cliff 8.24% on the strided sample vs 8.32% (head-10k) and 8.11% full-file ground truth; vacuous FIND-04 suppressed |
| **UCI Online Retail** | GATE-02 blocker (Quantity −9,360 on head-10k sample, UnitPrice 0.0); 1.94% GMV erosion; 196 duplicate rows; AOV 359.86 | **all Round-4 catches still fire for the same reasons** (negative-quantity blocker — min Quantity −200 on the strided sample — zero-price blocker, GMV-erosion bridge 3.12%, duplicate rows 6, CustomerID gap 3,486/10,000 = 34.86%); ECM-FIND-17 warning on CustomerID. Sample-scoped magnitudes differ from Round 4 because core-agent-r5's strided sampling (same round) replaced the head-10k sample |

## Re-validation questions

| Question | Answer | Evidence |
|---|---|---|
| Superstore negative-profit now caught? | **YES** | ECM-GATE-02 blocker cites `Profit (min=-6599.978)`; ECM-FIND-02 counts 1,871 refund-like rows eroding $468,707.15 (20.40%) — matches independent ground truth exactly (1,871 rows / $468,707.15) |
| `unavailable` caught? | **YES** | ECM-GATE-04 fails citing `['canceled', 'unavailable']` (609 full-file / 56 in the strided sample); ECM-FIND-16 reports the delivery-date gap as 287/9,945 sample rows (2,965 full-file) with per-status breakdown |
| Repeat-rate sane? | **YES** | Headline metric is now AOV=$458.61 per unique order (2,297,200.86 / 5,009 orders); repeat rate computed on unique order keys (98.49% ground truth) with the line-item rate (99.37%) reported alongside as the conflation warning |
| Vacuous findings gone? | **YES** | Telco no longer emits AOV=0.0 RFM or session-count "funnel" findings; Superstore's `profiled_session_rows=9994.0` fallback is gone; Olist's vacuous FIND-04 is suppressed. Honest SOTA/CORE diagnostics still fire on the same rows |

## Verdict

Quirk recall on the same 19 expected real-data quirks moved from **9/19 (47%) to 15/19 (79%)**; counting only unambiguous domain catches, **6/19 (32%) → 11/19 (58%)**. All Round-4 catches still fire for the same underlying reasons (no regressions in kind), routing is unchanged (4/4 to `ecommerce`, telco still honestly uncertain at 0.782), and runtimes stay in the 1.9–5.5s range. Still open (honest): Superstore's Ship-Date-vs-Order-Date fulfillment lag and mixed date separators, telco's 26.5% churn imbalance, and Online Retail's day-first `InvoiceDate` ambiguity — all date-format/parseability or generic-imbalance checks that remain future work for this harness.

**Concurrent core changes (consumed, not blocked on):** core-agent-r5 shipped mid-round — (a) systematic **strided findings sampling** (every ceil(n/10k)-th row across the full range, replacing the head-10k slice) and (b) a CORE **sentinel-string missingness screen** (per-column sentinel share > 20%). The revalidation above was re-run against the integrated state after both landed. Effects: Olist/Online-Retail sample-scoped magnitudes moved (Olist SLA cliff 8.32% → 8.24%, *closer* to the 8.11% full-file ground truth), while Superstore/Telco (below the sampling cap) are unchanged. The sentinel screen and ECM-FIND-17 are complementary: CORE catches wholesale sentinel *coding* (>20% of a column), ECM-FIND-17 catches identifier-level gaps in mandatory fields at *any* ratio — telco's 11 blank TotalCharges (0.16%) are covered regardless.

**Test verification:** `python -m pytest -p no:cacheprovider -q tests/test_swarm_ecommerce.py services/ecommerce_harness` → **55 passed** (49 pre-existing + 6 new Round-5 fix tests).

## Reproduction (Round-5)

```powershell
# from repo root (uses the locally cached mirrors; no re-download)
python benchmark\real_data\ecommerce\run_round5_revalidation.py
```

**Ground-truth artifact fix (Round-5):** `ground_truth_stats.py` previously read `superstore.csv` — a leftover local copy of the *rejected* leonism mirror (10,800 rows incl. 806 junk lines) — so the committed `ground_truth_stats.json` superstore block did not match the canonical mirror this report cites. The script now reads `sample_superstore.csv` and parses the mirror's mixed `M/D/YYYY` / `MM-DD-YYYY` date separators explicitly (the old lexicographic string comparison is meaningless across formats). Regenerated `ground_truth_stats.json` now matches the canonical mirror exactly: 9,994 rows, 5,009 unique Order IDs (2,471 multi-line orders, max 14 lines, 4,985 duplicate-ID lines), 1,871 negative-Profit rows (min −$6,599.98), 0 ship-before-order dates, and a quantified mixed-separator split (5,952 `M/D/YYYY` vs 4,042 `MM-DD-YYYY`).

