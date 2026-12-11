# Wave 2 Ablation Extension — Implementation Report
**Agent:** Ablation-corpus implementer · **Session:** ses_d9a64c002ffeao3i031akbaSpV
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-w2-ablation` · **Commit:** `1d36d22` (no push, no merge), working tree clean.
**Status:** ✅ COMPLETE — all 7 harnesses now exercised

---

## (a) Which 3 harnesses the 9 types exercised before (confirmed, not assumed)
Read the graders/catchers **and** the committed `ablation.json`'s per-variant `routed_industry` fields: **banking** (a, e, f, h, i), **healthcare** (b, d, g), **HR** (c — routes to `hr`, but its catch is the generic `core_stat_duplicate_rows` screen, not an HR domain gate). The unexercised four: **accounting, e-commerce, supply-chain, time-series** — matching report limitation #8 and R6 Bet 5. Note: the item's parenthetical listed HR as unexercised and omitted time-series; per this finding HR was already exercised (via a generic screen), and time-series was the fourth gap — both handled (all four covered, plus one HR type added since HR's *domain gates* were never a catcher and the item named the disparate-impact pattern).

## (b) New types per domain and their catching gates (9 types, all with EXISTING gates — no harness source touched)

| Type | Domain | Catching gate(s) + findings (evidence-predicated) |
|---|---|---|
| (j) duplicate vendor payments (OCR-variant `INV-5007` vs `INV-5007A`) | accounting | `duplicate_invoice_or_payment` + `acct_finding_duplicate_invoices_and_reversals` (cluster_count ≥ 1) |
| (k) three-way-match bypass (invoice = 1.25 × PO) | accounting | `three_way_match_bypass` + `acct_finding_three_way_match_exceptions` (price_variance_count ≥ 1) |
| (l) A/B sample-ratio mismatch (88/12 split, χ² p < 1e-14) | e-commerce | `ECM-GATE-03` + `ECM-FIND-01` (critical, χ² ≥ 10) |
| (m) Googlebot sessions in the experiment funnel | e-commerce | `ECM-GATE-05` |
| (n) negative on-hand inventory (phantom stock) | supply-chain | `SC_GATE_02` |
| (o) stockout demand censorship (right-censored sales) | supply-chain | `SC_GATE_01` + `SC_FINDING_02` (stockout_row_count > 0) |
| (p) duplicate (store, ds) panel keys, conflicting values | time-series | `TS_GATE_02` + `TS_FINDING_02` (duplicate_key_count > 0) |
| (q) missing calendar days (irregular grid) | time-series | `TS_GATE_06` + `TS_FINDING_02` (irregular_gap_intervals > 0) |
| (r) EEOC four-fifths disparate-impact hiring (ratio ≈ 0.35) | HR | `HR-GATE-02` adverse-impact breach text (bespoke details-phrase catcher — the gate's quarantine advisory fires on clean controls by design) + `HR-FIND-EEOC-DIR` family (ratio < 0.80) |

## (c) Measured per-type numbers
Every new type: **ON recall 6/6 (100%), ON FPR 0/6, OFF 0/6, sensitivity arm 0/6** — all nine are domain-gate-only detections. Nothing loosened: all Wave-1 thresholds unchanged; new types held to the same 100%/0% bar.

## (d) New corpus headline
**18 failure types × 6 seeds = 108 flawed + 108 clean (216 datasets). Harness ON 100.0% recall (108/108), 0.0% FPR (0/108). Generic OFF 8.3% (9/108), 0.0% FPR. Sensitivity arm 30.6% (33/108). Delta +91.67pp** (was 9 types, 54+54, 16.7%, 61.1%, +83.33pp).

## (e) The honesty findings
- **No harness failed the bar**: all four previously-unexercised harnesses had existing gates that caught clean planted flaws 6/6 with silent clean controls — no weak flaw was forced in.
- Documented as new report limitations #10–12: HR-GATE-02's quarantine advisory fires on any protected-attribute schema (the four-fifths **breach text** is the grader); the SRM catch rides the gate's row-level χ² (one row = one assigned session here, so it *is* the assignment-level test); Wave-2 catches are schema-anchored (gates audit canonical column names).
- Construction note: the SC bullwhip screen (`SC_GATE_05`) false-positived on 4/6 clean SC controls with naive replenishment — fixed by a smoothed base-stock order policy in the base, not by touching the gate.

## (f) Counts before/after (junitxml)
**Before: 1380 tests, 0 failures, 0 errors, 12 skipped. After: 1380 tests, 0 failures, 0 errors, 12 skipped** (identical — no test functions added/removed). Ablation file: 10/10 green including artifact-parity (fresh run reproduces committed JSON).

## (g) Drift vs spec
1. The item's unexercised list said "accounting / ecommerce / HR / supply-chain" — HR was actually exercised (generic screen); **time-series** was the omitted fourth. All four covered (mission: all 7 harnesses).
2. **One consequential edit outside the 4 owned files**: `tests/test_wave1_trainer_gates.py` imports the corpus builder and asserted `len(controls) == 54` — it broke (108) the moment the corpus grew. Scoped to the Wave-1 types its thresholds were resolved on (still 54 controls, zero loosening); verified standalone and in the full suite. A pre-fix control run confirmed it was the *only* cross-file coupling (exactly 1 failure, the predicted `assert 108 == 54`).
3. **Out-of-batch stale pins (flagged, not touched — outside ownership, same class R8 flagged for the integrator)**: root `README.md:33/284/345` and `docs/METHODOLOGY.md:59/114` still publish the 9-type/54+54/+83.33pp numbers.

## (h) Unfinished
Nothing within scope. Committed `1d36d22` on the worktree; no push, no merge.
