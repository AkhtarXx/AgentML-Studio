# Accounting / Audit Swarm Benchmark Report

**Agent:** `accounting-agent-r3` (Round 3 implementation swarm) · **Domain:** ACCOUNTING (Forensic Audit & Corporate Finance)
**Test file:** `tests/test_swarm_accounting.py` · **Result JSON:** `benchmark/results/accounting.json`
**Result (round 3):** 26/26 tests passed, 0 xfail, 0 failed (285 assert statements / ~511 executed checks)
**Round 7 pass (r7-accounting, P1.5 + P1.8):** 36/36 tests passed (451 assert statements), full repo suite **913 tests green** (0 failed, 1 pre-existing skip)

---

## 0. Round 7 (r7-accounting, Wave 2) — P1.5 population completeness + P1.8 Benford hardening (L08 F1-F12)

Five new `acct_finding_*` diagnostics + a hardened Benford path, all in `services/accounting_harness/harness.py`; the 9-gate contract is untouched (the TB input arrives via request metadata, which gates do not receive).

| New finding | Fires when | Severity | Proof fixture (test) |
|---|---|---|---|
| `acct_finding_tb_reconciliation` | request metadata `trial_balance=[{account, period, balance}]` supplied → sum of lines per (account, period) vs TB movement; missing TB on a ledger extract → "completeness unproven — PCAOB's #1 JE-testing deficiency is untested population completeness (PCAOB Audit Focus 2025)" | info reconciled / warning mismatch (per-account diffs) / info unproven | `tb_reconciliation_happy` (5/5 account-periods, `movement_direct`) & `tb_reconciliation_mismatch` (1010-CASH +$500, 6900-SUSPENSE TB-only) — `test_25`/`test_26` |
| `acct_finding_extract_provenance` | always on ledger/monetary extracts: row count, control totals, per-period counts, extraction date, extract parameters + the **nine IPE questions** (L08 F10) as a checklist answered from metadata | info when provenance metadata present / **warning "unproven extract"** when absent (cites the ~17% PCAOB IPC deficiency rate) | `test_25` (9/9 answered) / `test_26` (8/9 unanswered → warning) |
| `acct_finding_erp_sign_convention` | unsigned amount column (DMBTR/WRBTR-class) + D/C indicator (SHKZG-class), no explicit debit/credit pair | warning: "unsigned amounts + debit/credit flag — sum without sign = turnover, not balance (SAP DMBTR/WRBTR pattern)" | `sap_unsigned_amounts` — `test_27` (the SHKZG-signing tie-out still balances: the trap is invisible to raw sums) |
| `acct_finding_multi_ledger_duplicates` | RLDNR/ledger column + duplicate (company, fiscal year, document, line) keys across ledgers | warning: "parallel-ledger double counting — filter RLDNR" (info when single-ledger / key incomplete, naming missing parts) | `sap_multi_ledger_duplicates` (4 keys under 0L & 2L) — `test_28` |
| `acct_finding_header_line_reconciliation` | BELNR-like doc column; (doc, line) keys unique per (company, year) but (company, doc) repeats across fiscal years → 2-field join fan-out | warning on the fan-out signature / duplicate doc-line keys; info with lines-per-doc stats otherwise | `sap_two_field_join_fanout` (1 signature, 0 false-positive dup keys) — `test_29` |

**Benford hardening (P1.8):** first-digit AND first-two-digit always both computed, disagreement surfaced (`digit_tests_agree` / `digit_test_disagreement`); trigger floors **n ≥ 1,700** (first digit, ISACA simulation basis) and **n ≥ 5,000** (first two digits, Nigrini JoA Sep 2022) with the floors and bases reported in `metric_value` and explicit floor messages below them; applicability guard refuses ID/account-number/date/FX-rate/policy-threshold columns with per-column reasons (a REFUSED finding replaces the statistics when no monetary column qualifies); ranked top-8 spike table carrying the **exact repeated amounts** behind each spike; threshold-cluster pre-note ("a $X,999-style cluster just below the limit is a known policy artefact"); chi-square p-value added via an incomplete-gamma survival function but still `reported_only_never_trigger` with the 29/29 large-n excess-power caveat; 0.0022 relabeled as an ISACA simulation value, not a Nigrini band; **never** the word "fraud" in any Benford output (grep-tested by `test_33`) and "Do not rerun the digit tests after removing spike transactions" always present.

Round-7 fixtures: `benford_two_digit_floor_population` (5,400 rows — first-digit MAD ~0.0001 conforms, F2D MAD explodes, trigger fires at n ≥ 5,000, spike bin 15 = $1,500.00 ×163, 770 near-limit amounts; `test_30`) and `benford_first_digit_floor_population` (1,800 rows — 100% leading 9s: first-digit trigger fires at n ≥ 1,700 while the two-digit trigger stays floor-suppressed; `test_31`), plus `benford_id_only_schema` (refusal, `test_32`). `test_18` was rewritten: at n=108 both MADs are still reported (0.0195, spike bin 25) but the trigger is correctly floor-suppressed with a message instead of firing.

**Deviations (documented):** the first-digit trigger floor moved from the legacy n ≥ 100 to n ≥ 1,700 per the P1.8 instruction to report the ISACA n=1,700 basis (historically the simulation basis for the 0.0022 two-digit critical value — the distinction is stated in every payload); the P1.5 checks ship as findings, not gates, because the trial-balance input flows through request metadata.

---

## 0a. Round 3b — gate promotions (integrator relaxed the frozen gate-count pins)

The round-1 core request "gate-count pins force new detections into findings" is now **resolved**: the integrator relaxed
`len(quality_gates) == 6` → `>= 6` in `tests/test_sota_accounting_healthcare_30.py`, and the three strongest round-3
checks — the ones with **crisp deterministic pass/fail semantics** — were promoted from findings-only status into properly
declared + evaluated gates. Declared gate count: **6 → 9** (existing `gate_id`s untouched).

| Promoted gate | Severity | Pass/fail logic | Proof |
|---|---|---|---|
| `duplicate_invoice_or_payment` | warning | PASS iff zero unreversed duplicate clusters across the layered exact + fuzzy scan (credit memos paired first); N/A-pass without a counterparty + invoice-amount dimension | FAILS on `city_of_chicago_payments` ($8,400), `supplier_invoice_duplicates` ($30,290 + reversal separation), `ocr_fuzzy_duplicate_invoices` (fuzzy pair) |
| `three_way_match_bypass` | warning | PASS iff every PO-backed invoice satisfies `invoice_amount <= po_amount × 1.10` and carries a positive goods-receipt amount | FAILS on `p2p_three_way_match_exceptions` (1 price variance + 2 missing GRs, $920 overbilling); passes on the core edge AP fixture (ratio 1.04) |
| `voucher_sequence_gap` | warning | PASS iff no missing document numbers in any (entity, period) group with ≥ 5 numbered vouchers (missing ratio ≤ 30% guards sample extracts) | FAILS on `voucher_sequence_gaps` (VCH-2004 & VCH-2009); passes on all contiguous JE/BELNR populations; suppresses the sample-like expense extract |

**Kept as findings on judgment** (no crisp deterministic pass/fail): materiality/SAB 99 severity scaling (a severity input,
not a control), Benford digit tests (statistical screening), composite JE risk ranking (fixed-weight heuristics),
period-end revenue spike (mean + 2σ), rare-account/rare-user frequency strata, and the payroll/FX/SOX control-readout scans
(audit-test results over schema-specific extracts).

**Engineering note:** the three scan engines were extracted into shared helpers (`_layered_duplicate_scan`,
`_three_way_match_exceptions`, `_voucher_sequence_gap_groups`) consumed by **both** `evaluate_quality_gates` and
`compute_real_data_findings`, so a promoted gate and its finding twin compute from one implementation and can never drift.
Gate results now carry structured `evidence` (cluster counts, exposure, reversal separation, exception counts, missing
numbers). Pins updated in my own scope: `tests/test_swarm_accounting.py` (`== 6` → `== 9` + a 9-result/gate-id contract
check in `_assert_routing`) and `services/accounting_harness/tests/test_accounting_harness.py` (FastAPI payload `== 9`;
the balanced-GL fixture must pass all 9 — the promoted gates hit their N/A/pass paths there).

## 0. Round 3 — what changed (research P1 items C1–C5, all implemented)

| Item | Implementation (all in `services/accounting_harness/harness.py`) | Proof fixture (test) |
|---|---|---|
| **C1** Layered fuzzy duplicate-payment engine | Exact `(vendor, abs(amount))` layer **+ fuzzy layer**: normalized invoice number (uppercase, strip punctuation / `INV` prefix / leading zeros) at Levenshtein ≤ 1, ±3% amount tolerance, 30-day invoice-date window; credit memos paired **first**; union-find merge so layers never double-count; structured pair evidence (`ocr-variant` / `exact` / `normalized-equal` / `amount-only`, amounts, Δ%, date gap) | `ocr_fuzzy_duplicate_invoices` (`test_16`): INV-6612O vs INV-66120 caught at 2.1% amount delta; amount-only and date-window pairs correctly rejected |
| **C2** Complete Benford | 90-bin **first-two-digit** MAD with Nigrini **0.0022** threshold + top-5 spikes; **n ≥ 100 reliability guard** (digit MADs report-only below the floor); **χ² permanently reported-only** at all n (`chi_square_role=reported_only_never_trigger`) | `benford_small_sample_guard` (`test_17`, negative control: gross violation suppressed at n=20) and `benford_first_two_digit_population` (`test_18`: first-digit MAD 0.0082 conforms, F2D MAD 0.0195 fires at n=108) |
| **C3** ISA 240 ¶A44 rare-account/rare-user + composite JE risk score | Rare GL accounts / infrequent posters via posting-frequency strata (guard: ≥3 distinct entities, max count ≥3, rare = count ≤ max(1, max//2)); additive per-voucher score **SoD 35 / rare-account 25 / rare-user 20 / weekend 20 / backdated 20 / round 15**, ranked top-10 in new `acct_finding_je_risk_ranking` | `isa240_rare_account_je_cluster` (`test_19`): 8990-SUSPENSE via consultant_zk scores **135/135** with all six flags; 8 clean automated JEs score 0 |
| **C4** Three-way match + sequence gaps | `acct_finding_three_way_match_exceptions`: invoice > po × 1.10 price variance + missing/zero goods-receipt flags with overbilling exposure; `acct_finding_voucher_sequence_gaps`: trailing-number extraction grouped by (entity, fiscal period), warns only at ≥5 vouchers and ≤30% missing ratio (sample extracts suppressed) | `p2p_three_way_match_exceptions` (`test_20`: 1 price variance +21.9%, 2 missing GRs, $920 exposure) and `voucher_sequence_gaps` (`test_21`: 2004 & 2009 missing) |
| **C5** Materiality wiring (SAB 99) | `materiality_threshold` / `approval_threshold` / `tolerable_misstatement` columns consumed (median) to drive an exposure ladder — insight < 10% of threshold, warning 10–100%, **critical > 100%** — on duplicate, three-way, composite-JE, and revenue-spike findings; `approval_threshold` consumed for sub-threshold windows ([90%, 100%) of per-row limit) when present; **days-past-due recomputed from due_date** on a common as-of date (mismatches > 3 days flagged); **period-end revenue spike test** (last-3-days vs daily mean + 2σ) | `materiality_scaled_duplicate_payments` (`test_22`: $64,700 exposure vs $50,000 threshold → **critical**; direct-call controls prove warning/insight bands), `accounts_payable_aging` dpd recompute (`test_23`: 11/12 rows inconsistent, as-of 2026-05-07), `period_end_revenue_spike_cutoff` (`test_24`: final day 235,000 > mean+2σ = 204,633; last-3-day share 59.4%) |

**Round-3 bug found & fixed:** the duplicate/three-way scans keyed on `inv_amt_cols[0]`, which resolves to `po_amount` when the PO column precedes `invoice_amount` (SAP MM extracts) — silently comparing PO to PO. Introduced `disb_amt_cols` (invoice-side amounts only) for the duplicate key, three-way invoice side, and composite row-amount fallback. Found by the C4a fixture.

**Gate posture after round 3b:** 9 declared quality gates — the 6 original (with stable ids) plus the 3 promotions above; every payload carries 9 `gate_results` whose ids exactly match the declared gates.

## 1. Benchmark datasets (30 total: 15 round-1/2 + 8 round-3 capability + 7 round-7 completeness/Benford fixtures)

| # | Dataset | Rows × Cols | Sub-domain | Injected flaw | Detection |
|---|---------|-------------|------------|---------------|-----------|
| 1 | `enron_general_ledger` | 12 × 13 | GL audit | Double-entry imbalance ($22,500, JE-2001-4473) | Blocker gate FAIL + critical tie-out finding ✅ |
| 2 | `city_of_chicago_payments` | 14 × 13 | AR/AP | Duplicate invoice numbers (INV-7741 ×2) | Exact layer: $8,400 exposure ✅ |
| 3 | `corporate_double_entry_journal` | 9 × 10 | GL audit | Unbalanced JE-3012 (truncated split line) | Voucher-level blocker + critical finding ✅ |
| 4 | `accounts_payable_aging` | 12 × 12 | AR/AP | Missing account codes (3/12 null) | Blocker gate FAIL ✅ (+ new: dpd recompute flags 11/12 rows, `test_23`) |
| 5 | `accounts_receivable_aging` | 12 × 12 | AR/AP | Negative receivables (2) + credit-limit breaches (3) | Sub-ledger finding ✅ |
| 6 | `benford_forensic_journal_entries` | 16 × 10 | GL audit | Benford 9-lead violation + threshold splits | MAD 0.19, 12 sub-threshold splits ✅ (digit verdicts now guard-aware) |
| 7 | `intercompany_eliminations` | 12 × 12 | GL audit | 4 currencies, no FX column | `multi_currency_unnormalized` FAIL ✅ |
| 8 | `expense_report_audit` | 12 × 11 | GL audit | Duplicate $4,850 claim + sub-threshold cluster | Duplicate cluster + split count 4 ✅ |
| 9 | `payroll_ledger_reconciliation` | 10 × 11 | GL audit | Payroll tie-out mismatch ($1,000) | `acct_finding_payroll_tie_out` + blocker ✅ |
| 10 | `multicurrency_fx_transactions` | 12 × 10 | GL audit | FX decimal-shift (150.0 vs 1.08) | `acct_finding_fx_rate_integrity` ✅ |
| 11 | `segregation_of_duties_violations` | 12 × 10 | GL audit | Self-approvals (2 users) | Blocker + critical SoD finding ✅ (+ composite ranks JE-7712 at 95) |
| 12 | `supplier_invoice_duplicates` | 14 × 12 | AR/AP | Exact dup + OCR dup + legit credit memo | 2 clusters / $30,290; reversal separated; INV-9012O now classified `ocr-variant` ✅ |
| 13 | `month_end_close_checklist` | 14 × 11 | Fin. stmts | Post-closing backdated entries (24–31 d) | Cut-off gate FAIL + backdated count 3 ✅ |
| 14 | `sox_control_testing` | 13 × 13 | GL audit | ICFR control deficiencies (4/13) | `acct_finding_sox_control_testing` ✅ |
| 15 | `monetary_unit_sampling_audit` | 12 × 11 | GL audit | Negative MUS book value (−$3,750) | Sub-ledger negative-balance scan ✅ |
| 16 | `ocr_fuzzy_duplicate_invoices` | 8 × 9 | AR/AP | OCR-variant duplicate with 2.1% amount noise | **C1 fuzzy layer fires**: $14,538, ocr-variant evidence ✅ |
| 17 | `benford_small_sample_guard` | 20 × 10 | GL audit | Benford violation at n=20 < 100 | **C2 guard holds**: insight, no triggers ✅ |
| 18 | `benford_first_two_digit_population` | 108 × 10 | GL audit | First-two-digit violation at n=108 | **C2 F2D fires**: MAD 0.0195 > 0.0022, sole trigger ✅ |
| 19 | `isa240_rare_account_je_cluster` | 20 × 10 | GL audit | Rare-account + rare-user weekend/backdated/round cluster | **C3 composite ranks it**: 135/135, both vouchers ✅ |
| 20 | `p2p_three_way_match_exceptions` | 10 × 10 | AR/AP | Invoice +21.9% over PO; zero/null GRs | **C4a fires**: 3 exceptions, $920 exposure ✅ |
| 21 | `voucher_sequence_gaps` | 20 × 9 | GL audit | VCH-2004 & VCH-2009 missing | **C4b fires**: 2 gaps within entity/period ✅ |
| 22 | `materiality_scaled_duplicate_payments` | 10 × 9 | AR/AP | $64,700 duplicates vs $50,000 materiality | **C5 ladder escalates to critical** (129.4%) ✅ |
| 23 | `period_end_revenue_spike_cutoff` | 15 × 8 | GL audit | Last-3-days = 59.4% of revenue; 235k > mean+2σ | **C5 spike test fires** ✅ |
| 24 | `tb_reconciliation_happy` | 6 × 9 | GL audit | none (positive control; TB metadata supplied) | **R7 TB reconciles**: 5/5 account-periods, `movement_direct`, provenance 9/9 ✅ |
| 25 | `tb_reconciliation_mismatch` | 6 × 9 | GL audit | TB off by $500 + TB-only suspense account; no provenance | **R7 TB mismatch warning** + "unproven extract" warning ✅ |
| 26 | `sap_unsigned_amounts` | 7 × 10 | GL audit | Unsigned DMBTR + SHKZG side flag | **R7 sign gate fires** ("turnover, not balance") ✅ |
| 27 | `sap_multi_ledger_duplicates` | 8 × 10 | GL audit | Same doc/line key under ledgers 0L & 2L | **R7 RLDNR gate fires**: 4 duplicate keys, "filter RLDNR" ✅ |
| 28 | `sap_two_field_join_fanout` | 4 × 10 | GL audit | BELNR reused across GJAHR 2025/2026 | **R7 header/line gate fires**: 2-field join signature, 0 false-positive dups ✅ |
| 29 | `benford_two_digit_floor_population` | 5400 × 4 | GL audit | First-digit conforms, F2D MAD explodes at n=5,400 | **R7 two-digit trigger fires above the 5,000 floor**; disagreement surfaced; spike bin 15 = $1,500 ×163; 770 near-limit amounts ✅ |
| 30 | `benford_first_digit_floor_population` | 1800 × 4 | GL audit | 100% leading 9 at n=1,800 | **R7 first-digit trigger fires** (n ≥ 1,700) while the two-digit trigger stays floor-suppressed ✅ |

**Coverage:** 7,628 rows total across 30 catalog datasets; every injected flaw caught. The 108-row
`benford_first_two_digit_population` fixture deliberately exceeds the 8–20 row brief band because the
Nigrini N ≥ 100 reliability floor can only be crossed with a population-size extract (54 balanced
2-line JEs → 108 magnitudes); the round-7 Benford fixtures (1,800 and 5,400 rows) exceed it for the
same reason — digit-test floors (1,700 / 5,000) are population-size by definition. All other fixtures
stay within 8–20 rows × 8–14 columns.

## 2. Accuracy

| Metric | Score | Evidence |
|--------|-------|----------|
| Routing | **23/23 = 1.00** | `orchestrate()` → `primary_industry == ACCOUNTING` for every dataset; accounting affinity ≥ every other industry (all 8 round-3 fixtures at affinity 1.0, next-best ≤ 0.25) |
| Sub-domain | **23/23 = 1.00** | Exact match against the 3 canonical sub-domains (14 GL, 8 AR/AP, 1 financial statements across both catalogs) |
| Flaw detection recall | **24/24 = 1.00** | Every injected flaw caught by a failing gate, warning/critical finding, or structured negative-control assertion. 0 xfails → no core-blocked detections |

## 3. Regression status (run read-only, all green)

- `tests/test_swarm_accounting.py` + `services/accounting_harness` (incl. FastAPI service tests): **47/47** — with the
  9-gate contract (`quality_gates == 9`, `gate_results == 9`, id sets equal) asserted on every one of the 31 orchestrations
- **Full repo suite after round 7: 913 tests, 0 failed (1 pre-existing skip), exit 0** (re-run twice before concluding)
- `tests/test_sota_accounting_healthcare_30.py` (accounting + healthcare SOTA-30): **green with the relaxed
  `>= 6` pin** — the accounting half declares 9 gates; the healthcare half is unaffected by this agent
- `tests/test_real_world_behavior_matrix.py`, `tests/test_end_to_end.py`, `tests/test_swarm_core.py`: **green**
  (core contract invariants hold: every failed gate auto-derives a `satisfied=false` checklist item, and the only
  accounting-routed core edge fixture passes all three promoted gates)
- Round-1/2 pinned behaviors (exact duplicate exposure $30,290 / $8,400 / $4,850; Enron $22,500 imbalance;
  benford MAD > 0.15 at n=16 with 12 sub-threshold splits; credit-memo reversal separation) all unchanged.

## 4. Core change requests (NOT made — outside my ownership)

1. Router keyword coverage for SOX/ICFR + MUS schemas (unchanged from round 1).
2. **RESOLVED in round 3b**: the `len(quality_gates) == 6` pin was relaxed by the integrator in
   `tests/test_sota_accounting_healthcare_30.py`; this agent promoted the 3 strongest checks to real gates (9 declared)
   and updated its own pins (`tests/test_swarm_accounting.py`, `services/accounting_harness/tests/test_accounting_harness.py`).
3. Profiler `_IDENTIFIER_TOKENS` gaps (unchanged from round 1).
4. **New:** profiler/harness datetime plumbing — `_parse_date` returns date only, so the ISA 240/ICAEW
   22:00–05:00 off-hours test cannot run on timestamped extracts without a core datetime dtype.

## 5. Remaining gaps (honest)

1. **Off-hours window** (22:00–05:00 + holidays) still unimplemented — needs datetime parsing (core request #4).
2. **Cross-vendor duplicates** (vendor-master clones, shared bank accounts) remain guidance-only; the fuzzy engine matches within vendor buckets.
3. Benford **second-digit** and **last-two-digit** tests + per-account-class / per-preparer partitioning still open
   (round 7 added the floors, applicability refusal, exact-amount spike tables, disagreement surfacing and
   stratification hints; the remaining work is the two extra digit tests and per-stratum execution).
4. **MUS evaluation math** (tainting × interval, UML ≤ TM) and the **bank-to-book equation** remain prose-only.
5. Composite JE score is a fixed-weight CAAT matrix, not a probabilistic ensemble.
6. Aging as-of date is inferred (max implied due+dpd) rather than read from an explicit report_date column.
7. Sequence-gap detection is number-range inference; deletion-log cross-referencing would make it evidentiary.

## 6. SOTA recommendations

1. Cross-vendor fuzzy layer (vendor-name clustering + shared-bank grouping) once vendor-master extracts are modeled.
2. Complete the five canonical Nigrini digit tests and partition digit analysis by GL class / entry source.
3. Implement MUS evaluation math, the bank-to-book equation, and Beneish TATA/DSRI computations as findings.
