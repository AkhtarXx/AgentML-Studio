# REAL-DATA Validation Report — Accounting / Vendor-Payment Domain

**Agent:** `real-accounting-agent` (REAL-DATA validation swarm)
**Repo:** `AgentML-Studio` — harness measured, never modified
**Dates:** 2026-11-25 / 2026-11-26 · **Runner:** `benchmark/real_data/runner.py` (stdlib only, no pandas)
**Deliverables:** `benchmark/real_data/accounting_validation.json` + this report + scripts under `benchmark/real_data/accounting/`

---

## 1. The reality note: public double-entry GL data does not exist (in practice)

True double-entry general-ledger extracts (debit/credit pairs, account codes, voucher-balanced
journal entries) are **not published as open data** — they sit inside ERPs (SAP/Oracle) and are
commercially or privacy constrained. The realistic, genuinely public substitute is the
**government vendor-payment register**: who got paid, how much, when, by which department, against
which invoice/check/voucher. That is real accounts-payable data — the same surface an AP auditor
works — and it is exactly what open-data portals publish. This round therefore measures the
harness on **four real government payment registers** (Socrata/SODA CSV exports, no API keys):

| # | Dataset | Portal | Portal rows | Export measured | Amount col | Invoice-ish cols |
|---|---------|--------|-------------|-----------------|------------|------------------|
| 1 | Chicago Payments (`s4vu-giwb`) | data.cityofchicago.org | 490,204 | 100,000 | `amount` | `voucher_number` |
| 2 | Fulton County GA Vendor Payments (`mxhc-krcg`) | data.fultoncountyga.gov | 235,044 | 30,000 | `amount` | `vendor_invoice_no`, `check_no` |
| 3 | Cincinnati Vendor Payments (`qrj9-83t8`) | data.cincinnati-oh.gov | 1,262,298 | 100,000 | `amount` | `trans_id`, `check_no` |
| 4 | Dallas Vendor Payments (`x5ih-idh7`) | www.dallasopendata.com | 93,790 (= entire dataset) | 93,790 | `chksubtot` | `invoicenumber` |

All four URLs were verified to download before committing (catalog-API ID lookup + probe
downloads). SODA unauthenticated exports allow `$limit=100000` (no 50k cap); note SODA
**reorders columns** relative to catalog metadata — headers were always read from the actual
downloaded file.

**Memory protocol (integrator directive, 2026-11-26):** after the Chicago OOM findings below, all
fresh harness runs were capped at `max_rows=30,000` (`rows_seen` still recorded honestly from
the full export), runs are strictly sequential with `gc.collect()` between datasets, and no
download exceeded 40MB (Fulton was re-exported at `$limit=30000`, ~12MB). Full-size (100k)
measurements taken earlier under the same runner are preserved per-dataset in
`prior_fullsize_measurement` inside the JSON.

## 2. Method

Per dataset, **three variants** of the same real data (same dataset name) were pushed through the
full pipeline (`run_harness` → profile → route → gates → findings):

- **raw** — the natural portal CSV export (real column names, e.g. `vendor_name`, `amount`);
- **headerless_auto** — header line stripped, synthetic names `col_1..col_N` (simulates a
  headerless ERP extract; isolates structure-only capability);
- **headerless_named** — header stripped then real names restored (isolates the effect of
  column-name semantics).

**Expected industry:** `accounting` for all four (AP/vendor-payment data). Behaviors graded per
dataset, anchored to independently computed ground truth (pure stdlib):

1. `routes_to_accounting` — routed industry == accounting;
2. `duplicate_payment_scan_fires` — the layered duplicate-invoice/payment finding fires AND
   reports >0 clusters while ground truth shows real duplicate (vendor, |amount|) groups;
3. `benford_digit_test_fires` — Benford first-digit/first-two-digit finding fires with n≥100 on
   real amounts;
4. `amount_parsed_as_monetary` — the amount column is actually consumed as money (Benford sample
   / duplicate exposure) or picked as the numeric summary column;
5. `vendor_department_dimension_visible` — vendor/department dimensions visible in the output.

Ground truth computed per dataset: exact duplicate (vendor, |amount|) groups, stricter
(vendor, invoice, |amount|) triples, Benford first-digit MAD/χ² (df=8) vs Nigrini thresholds,
amount parse rate, vendor/department cardinality, date parse rate.

## 3. Headline finding #1 — the harness OOM-crashes on real Chicago payment data (a measured capability limit)

**The accounting harness cannot process the Chicago Payments register at any realistic size.**
Measured facts (16GB machine, Windows, Python 3.11):

- Two independent full-size runs (100,000 rows) plus an isolated repro (50,000 rows) all ended
  in `MemoryError` **inside the accounting harness**, with peak process RAM of **7.4GB** observed
  by the integrator (the list-of-dicts row representation inflates ~3–4×, and the fatal
  allocation below grows on top of it).
- Crash probes crashed at **every** probed size: 100k, 50k, 5k, 500, 100, and even **20 rows** —
  the crash is **span-driven, not row-count-driven**.
- Root cause (stack trace, `services/accounting_harness/harness.py:1402`,
  `_voucher_sequence_gap_groups`):

  ```python
  missing = sorted(set(range(lo + 1, hi)) - nums)
  ```

  The voucher-sequence gate extracts **trailing numbers** from voucher keys. Real Chicago voucher
  formats are alphanumeric like `PV27232762143`, and across the export the extracted numbers span
  from 70,323 to **2,326,252,301,133** — a single ("ALL","ALL") group of 7,469 distinct numbers
  with a span of **~2.3 trillion**. Materializing `set(range(...))` over that span is hopeless;
  the set grows dynamically until the OS refuses (the observed 7.4GB inflation), then
  `MemoryError`. The group needs only **≥5 numbered vouchers** to trigger, so even a 20-row
  sample dies. The 30% "sample-like suppression" guard runs *after* materialization and cannot
  help.
- A faithful **zero-allocation simulator** of the gate's grouping arithmetic
  (`voucher_gate_fatality` in the validation script — same column tokens, entity/period keying,
  trailing-number regex, ≥5-voucher rule) reproduces and predicts this exactly, and was used as
  a safety pre-check before every accounting-routed harness run in the final round.
- The bug fires only where a column matches the harness's voucher tokens (`voucher*`, `je_id`,
  `journal_id`, `belnr`, `tranid`, `txnid`, `doc_id` (exact), `contract_id`, …). Among the four
  real registers, only Chicago's `voucher_number` matches — which is why Chicago is uniquely
  fatal while Fulton/Cincinnati/Dallas pass through the same gate untouched. Synthetic fixtures
  with small contiguous voucher numbers (V000001, V000002, …) never expose it; **real voucher
  formats do.**
- The **only** way real Chicago data gets through the harness is when column names are stripped
  (routing falls back to `general`, which skips the voucher gate): the headerless_auto variant
  processed the full 100k rows in 1.8s without incident.

This is recorded in the JSON as `measured_oom_limit` plus per-dataset
`prior_fullsize_measurement` / `voucher_span_analysis`, and the raw variant for Chicago is marked
`harness_skipped` (predicted fatal) rather than re-attempted, per the integrator's directive.

## 4. Headline finding #2 — semantic column-name dependence

The harness's accounting capability is gated on **column-name tokens**, demonstrated three ways
on real data:

**(a) The Dallas miss.** Dallas names its payment subtotal `chksubtot`. The accounting harness's
monetary-column tokens (`amount`, `debit`, `credit`, `dmbtr`, …) do not match it, so on a
register with **1,976 real duplicate (vendor,|amount|) groups (27% of rows)** the harness produced
**no Benford test, no duplicate-payment scan, and no monetary parsing** — it routed to accounting
(correctly) and then analyzed the register as if it had no money in it. The irony: the
*general* harness in the headerless_auto variant did pick it as `mean(col_2)`. A real
duplicate-payment audit of Dallas would silently return "nothing to report."

**(b) Headerless routing collapse.** Strip the header and every one of the four registers routes
to `general` (0/4 accounting). The router's accounting affinity comes almost entirely from
column-name tokens (`voucher`, `invoice`, `vendor`, `amount`, `journal`, `gl_` …) — including
the `combo:general_ledger_structure` bonus, which is itself token-gated. There is no
structure-only path into the accounting harness even for 30k rows of amounts, dates, vendors,
and departments.

**(c) What the general fallback does with a register.** With names stripped, the general harness
picked the *first numeric column* as its "primary metric": `mean(col_1)` = **fiscal_year** for
Fulton and Cincinnati (position luck), `mean(col_2)` = the amount for Chicago/Dallas. Its gates
fired on constant columns (fiscal fields constant in a slice) and missingness — honest generic
checks, but no accounting value.

**Name-restored recovery:** the `headerless_named` variant fully restores accounting routing and
all findings (Fulton/Cincinnati/Dallas identical to raw) — confirming the dependence is purely
about names, not data.

## 5. Per-dataset results

| Dataset | Rows used (seen) | Routed (raw / auto / named) | Behaviors caught | Key harness output vs ground truth |
|---|---|---|---|---|
| Chicago Payments | 30,000 (100,000) | accounting* / general / skipped-fatal | **1/5** | Accounting route = OOM (see §3). GT: 1,068 dup groups (8.9% of rows; 5,293 @100k), Benford MAD 0.0096, 10,639 vendors, 53 depts — none of it analyzable via the accounting route. Auto variant @100k: 1.8s, general gates only (honest missingness flag on ~33% empty vouchers). |
| Fulton County GA | 30,000 (30,000) | accounting / general / accounting | **4/5** | Duplicate gate FAILED (warning) with **982 clusters** on its 10k sample (GT: 897 exact groups on the same 10k; 3,003 groups / 40.8% of rows over 30k, incl. **291 vendor+invoice+amount triple-duplicates**). Benford fired, severity warning: first-digit MAD 0.0077 (conformant) but **first-two-digit MAD 0.00253 > 0.0022**. Amounts parsed. Miss: vendor/dept dimension not visible in the output (§6). 24.5s raw. |
| Cincinnati | 30,000 (100,000) | accounting / general / accounting | **5/5** | Duplicate gate FAILED with **721 clusters vs ground-truth 724 exact groups on the same 10k sample — 99.6% agreement.** Benford warning (first-two-digit MAD 0.00224 > 0.0022). `missing_gl_or_voucher_id` gate honestly flagged that a payment register carries no GL/voucher identifiers (`trans_id` doesn't match its tokens). Full-size prior: 100k rows in 12.3s, same results. 3.9s raw @30k. |
| Dallas | 30,000 (93,790 = full dataset) | accounting / general / accounting | **2/5** | Routed to accounting, then **Benford/duplicate/monetary all missed**: `chksubtot` matches no monetary token (§4a). `missing_gl_or_voucher_id` gate failed. GT: 1,976 dup groups (27% of rows), MAD 0.0067, 3,304 vendors — invisible to the harness. General fallback parsed `mean(col_2)` = chksubtot. Full-size prior: 93,790 rows in 13.3s. 4.2s raw @30k. |

\* Chicago raw routing graded `accounting` on measured crash-site evidence (the crash is inside
the accounting harness's gate evaluation, which happens *after* routing) — the run itself returned
no payload, so all four downstream behaviors are missed-by-crash/skip.

Ground truth common to all four: **amount columns parse at 100%** (SODA emits clean numerics),
dates parse at ~100%, Benford first-digit MAD is conformant (0.0067–0.0096 < 0.015) while χ²
exceeds the p=0.05 critical value on all (expected — χ² over-powers at n≈30k; the harness itself
marks χ² report-only), and **every register contains thousands of duplicate (vendor, amount)
groups** — legitimate recurring billing that is exactly the surface a duplicate-payment scan
exists to surface.

## 6. Cross-cutting observations

- **Benford design works as intended on real data.** MAD-first (Nigrini) logic did not
  false-alarm on conformant first digits; the first-two-digit test (threshold 0.0022) fired on
  Fulton (0.00253) and Cincinnati (0.00224) — real threshold/round-number effects in government
  billing. χ² is computed and explicitly reported as never-a-trigger.
- **Duplicate scanner is accurate when it can see the columns** — 721 vs 724 groups (Cincinnati)
  and 982 vs 897 (Fulton; layered fuzzy matching finds more than exact grouping) on identical
  10k samples.
- **`missing_gl_or_voucher_id` gate** fails on payment registers (Cincinnati, Dallas) — honest
  behavior: AP registers genuinely lack GL account/voucher identifiers, and the gate says so
  rather than pretending; but its token list also missed `trans_id`, so a register that *did*
  carry a usable document id could pass unnoticed.
- **Output-contract truncation hides evidence.** The runner caps finding `metric_value` strings
  at 160 chars; Fulton's duplicate finding carries vendor names beyond that, so the
  vendor/department dimension never appears in the output even though the scan keyed on it —
  graded honestly as a miss for `vendor_department_dimension_visible`, with this caveat.
- **Portal mechanics worth recording:** SODA reorders columns vs the catalog; unauthenticated
  exports allow 100k rows; portals throttle/drop large downloads intermittently (two
  `IncompleteRead`s across attempts — retries with partial-file cleanup handled it); Dallas'
  full dataset (93,790 rows) fits in one export.

## 7. Summary metrics + verdict

| Metric | Value |
|---|---|
| Routing accuracy (raw, natural headers) | **4/4 = 100%** |
| Routing accuracy (all 12 variant decisions) | 7/12 = 58.3% (auto 0/4 — all general; named 3/4 — Chicago skipped-fatal) |
| Behavior recall (raw variants) | **12/20 = 60%** (Chicago 1/5, Fulton 4/5, Cincinnati 5/5, Dallas 2/5) |
| Harness speed | avg 7.6s per executed run (10 runs, 75.9s total); range 1.8s–24.5s @30k rows; full-size priors 12.3s @100k (Cincinnati), 13.3s @93,790 (Dallas) |
| Runs skipped as predicted-fatal | 2 (Chicago raw + headerless_named) after 7 empirically observed OOMs |
| Measured OOM limit | accounting harness, voucher-gap gate: `set(range(lo,hi))` over a 2.33-trillion span; peak 7.4GB; fatal at any size ≥5 numbered vouchers |

**Verdict — honest and mixed:**

1. **Routing is excellent when column names are real** (4/4 raw) and the forensic core is
   genuinely good: on name-clean registers the duplicate-payment scan agrees with independent
   ground truth to within 0.4–9% and the Benford digit tests behave exactly as their Nigrini
   design intends on real money.
2. **The harness is brittle to real-world naming variance.** One non-semantic amount column
   (`chksubtot`) silently disabled every money-related analysis on a full city register, and
   stripping headers collapses all routing to `general`. Column-name tokens are a single point
   of failure for the entire accounting capability.
3. **One of four flagship public registers cannot be processed at all** — the Chicago Payments
   dataset OOM-crashes the accounting harness at *any* size because the voucher-sequence gate
   assumes small contiguous voucher numbers and real voucher formats span ~10^12. This is the
   round's most important finding: a synthetic-fixture-validated gate fails catastrophically
   (and silently, via OOM) on the first real register with unlucky voucher formats.

**Bottom line for the swarm:** capability is real but fragile — 100% raw routing, 60% behavior
recall, one unprocessable dataset, and a fixable-but-serious OOM at
`services/accounting_harness/harness.py:1402` (`set(range(lo+1, hi))` needs a span guard or
windowed gap check before materialization).
