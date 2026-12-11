# R9 — Independent Implementation Review (Wave 2 batches)

**Reviewer:** independent senior code reviewer (did not author any reviewed code)
**Date:** 2026-12-11
**Scope:** the six Wave 2 implementation commits, audited against the six implementer reports (`IMPL_W2_{HEALTH,BANKING,LAKE,EVALS,MINT,ABLATION}_report.md` — the health report read from its worktree where that agent committed it, the other five read from the main checkout) and the R8 review conventions. All six worktrees share the same parent `b9dec5e` (main after the Wave 1 merge), verified by `git rev-parse HEAD^` in each. The common "before" suite (1380 collected / 1368 passed / 12 skipped) was confirmed by the implementers' baseline re-runs and by the ablation batch's after-run (1380, no test functions added).

| Worktree | Commit | Batch |
|---|---|---|
| `…\impl-w2-health` | `d98ead6` | Healthcare calibration stack (O/E, flexible curves, event floors) + pmsampsize CI-width audit + PetFinder hash-shaped-identifier screen |
| `…\impl-w2-banking` | `08523f1` | Trainer label maturity + maturation windows + BNK-FIND-15 structured upgrade + banking calibration slope |
| `…\impl-w2-lake` | `4664a19` | Row-fate index (`studio why`) + join-cardinality check + duplicate-payment standalone |
| `…\impl-w2-evals` | `b549823` | Run-pinned metric receipts + era-mixing + answer deltas + dbt-eval SQL assertions |
| `…\impl-w2-mint` | `d1bf720` | Two-tier public/private evaluation + MinT reconciliation |
| `…\impl-w2-ablation` | `1d36d22` | Planted-flaw corpus extended to all 7 harnesses (18 types, 108+108) |

---

## 1. Executive summary

**VERDICT: MERGE READY WITH NOTES** — the union-conflict resolution is fully prescribed below and **empirically validated end-to-end**: I built the union in a temp tree, resolved the conflict by the prescribed rule, regenerated the two ablation artifacts, and ran the full suite there — **1492 collected, 1480 passed, 12 skipped, 0 failed**, exactly the counts I predicted in writing before the run. Every cross-worktree pin I predicted green is green.

All six commits stay inside their declared file ownership (each verified by `git diff HEAD^ HEAD --name-only`; the two disclosed out-of-ownership items — health's committed report file and ablation's `tests/test_wave1_trainer_gates.py` edit — are exactly what their reports disclose, no more). I ran the full suite in **all six worktrees**: every one green, and every implementer's claimed count matched my run **exactly** (health 1404, banking 1396, lake 1402, evals 1413, mint 1397, ablation 1380). A determinism sweep across all six diffs found no wall-clock reads, no unseeded randomness, no unsorted stored output (every grep hit is a seeded `random.Random(...)` fixture or a date-value parse).

The briefed conflict (health × ablation over `tests/test_harness_ablation.py`, `benchmark/ablation_report.md`, `benchmark/results/ablation.json`) is real — both patches edit all three files and cannot merge cleanly — and the prescribed **union rule holds, now proven**: W2-F's 18-type corpus as base + W2-A's specific additions (the new screen id in `METHODOLOGY_SCREEN_FINDING_IDS` + the "five"→"six" renumbering), then **regenerate** the two artifacts via `python tests/test_harness_ablation.py`. The regenerated union artifacts differ from W2-F's committed ones by **definition strings only** (2 lines in the JSON, 4 in the report; every number byte-identical: ON 108/108, OFF 9/108, sensitivity 33/108, +91.67pp). The decisive enabler, measured by me: **the new hash screen is silent on all 216 union-corpus variants** (0 fires on clean, 0 on flawed).

The notes:

1. **A fourth conflict file the integrator must fix at merge time** (found by this review, not by either implementer — neither could have seen it): health's new `tests/test_wave2_hash_identifier_screen.py` ends with `test_ablation_corpus_clean_controls_stay_silent`, which imports `build_ablation_corpus` and pins `assert len(clean) == 54`. On the union (108 clean controls) it fails as `assert 108 == 54` — the same coupling class W2-F itself fixed in `test_wave1_trainer_gates.py`. Exact fix in §6.3. The union suite is green with it; it would be the sole red test without it.
2. **The union regeneration is mandatory**, not optional: W2-F's committed artifacts carry the 5-screen/"five" definition strings, and the union code (6 screens) fails `test_benchmark_artifacts_match_fresh_run` against them. Regeneration command and measured output in §3.
3. **One report-accuracy nit (banking)**: the "honest contradiction" section's headline "30.6% reported vs **44.4% true**" is wrong on the second number — the shipped fixture measures **30.6% (11/36) vs 41.7% (15/36)** (I recomputed the fixture myself). The test itself asserts only the mechanically-guaranteed direction (`actual_true > shown`), which is the honest thing; the prose number is stale from an earlier fixture iteration and appears nowhere in code. (Same class as R8's 16+10→18+8 nit.)
4. Minor per-file test-split nits: health's report says 9+8+7 new tests; actual **8+7+9** (total 24 ✓). Lake's report says 10+6+6; actual **9+7+6** (total 22 ✓). Totals and suite counts are right in both.
5. Integration TODOs in §6.4–6.5 (stale public numbers in README/METHODOLOGY; the W2 reports index; the datalake ParserException TODO; monitor.py maturity follow-up; no-CLI-surface TODOs).

---

## 2. Per-worktree verdicts

### 2.1 impl-w2-health — `d98ead6` (10 files, +1469/−69) — **PASS**

**Scope check — PASS.** `services/healthcare_harness/{harness,playbooks}.py`, `libs/harness_core/sota_stats.py`, `tests/test_harness_ablation.py`, `benchmark/ablation_report.md`, `benchmark/results/ablation.json`, three new `tests/test_wave2_*.py` files, plus its own report committed at `docs/…/implementation/IMPL_W2_HEALTH_report.md` (disclosed; content as reviewed). All within briefed health ownership.

**Tests — PASS, count exact.** Full suite: **1392 passed, 12 skipped, 0 failed (1404 collected)** in 346.99s; junit parsed (1404/0/12). New tests counted by me: 8 (`test_wave2_calibration_stack.py`) + 7 (`test_wave2_validation_sample_size_audit.py`) + 9 (`test_wave2_hash_identifier_screen.py`) = **24** ✓ (1380+24=1404). The report's per-file split (9+8+7) is transposed; the total is right.

**Item 1 (calibration stack) — ACCEPTANCE MET; formulas hand-verified.**
- O/E: `Σy/Σp̂` with the SMR-style Poisson log-normal 95% CI `O/E·exp(±1.96/√O)`; O=0 → exact two-sided 95% Poisson upper limit `3.689/E` (−ln 0.025). Asserted in `test_oe_zero_events_uses_exact_poisson_upper_limit`.
- Flexible curve: decile-anchored (`np.argsort(kind="stable")` + `array_split`), per-bin Wilson score interval. **I hand-derived the published check**: Wilson for 8/10 → center (0.8+0.19208)/1.38416 = 0.7168, half-width 1.41601·√0.025604 = 0.2266 → **[0.490, 0.943]** — matches `test_wilson_pointwise_ci_matches_published_interval`.
- Event floors: `_CAL_SLOPE_EVENT_FLOOR=100`, `_CAL_CURVE_EVENT_FLOOR=200`, `_Z95=1.959963984540054` (in the diff). Below the floor the slope is returned as descriptive with the named `calibration_slope_event_floor_reason` + gate-text caveat; the curve is suppressed with its named reason. The no-loosening regression is real: `test_small_n_slope_screen_still_fires_below_floor_no_loosening` (12-row 6/6 fixture still fails gate 9 with the slope reason; "descriptive only" in details). The descriptive-not-nulled drift choice is the spec's own escape hatch, documented (nilling would have silenced the pre-existing n≥8 screen — a loosening).
- Fixtures: 253/247 seeded events over the floor (`test_over_250_250_reports_validated_slope_and_flexible_curve`: 10-point curve, every bin n≥40, means sorted, CI brackets observed); overconfident fixture asserts O/E<0.9 with CI-high<1.0 (excludes 1), the over-prediction reason, slope<0.85, every mid-curve bin below the diagonal (`test_overconfident_cohort_shows_in_oe_slope_and_curve`).
- Temperature scaling honestly NOT-APPLICABLE: trainer pool is naive/linear/logistic/LightGBM; documented in `_calibration_metrics`' docstring, nothing forced.

**Item 2 (validation CI-width audit) — ACCEPTANCE MET.** Closed-form criteria (`calibration_slope_precision` target ≤0.2 via observed-Fisher-information SE of the recalibration fit; `c_statistic_precision` target ≤0.1 via the Hanley–McNeil large-sample SE; width = 2·z₉₅·SE), wired into the power audit as `validation_ci_width_audit`; finding `hc_finding_validation_sample_size_audit` (warning when any criterion unusable, insight when both usable). `test_riley_worked_example_scale_cohort_passes_both_criteria`: 9,835-row two-component mixture with **exactly 177 events pinned** (`n_events == 177`), both criteria usable, "9,835" in provenance; the 200-row/8-event/30-predictor fixture fails both named criteria with the pre-existing EPV 8/30 screen riding along; determinism, Hanley–McNeil shrink, both-classes-required all tested. The audit-level (not full-wiring) Riley-scale choice is disclosed and correct — the closed-form check carries the information without a 200×9,835 bootstrap.

**Item 3 (PetFinder hash screen) — ACCEPTANCE MET.** `detect_hash_shaped_identifier_columns` (block 9c → `core_stat_hash_shaped_identifier_columns`, WARNING, never blocking): identifier-role (dtype-identifier OR profiler text re-typing of >45-char digests — the documented blind spot), ≥98% unique, single fixed length ∈ {32,40,64,128} pure hex or {24,28,44,88} '='-padded base64, ≥95% hex-letter carriers, ≥25 rows. Tests: hex fires naming the column with PetFinder provenance; sha256 fires despite text dtype; padded base64 fires; **undashed `uuid4().hex` fires while the DASHED uuid stays silent** (`test_undashed_uuid_hex_fires_and_dashed_uuid_is_the_legitimate_form`); non-targets silent (dashed UUIDs, Snowflake decimal, 32-digit decimal, categorical codes, 8-char vouchers); non-unique digests silent; target column never screened; deterministic + sorted. The corpus FPR claim is real and I extended its measurement to the union's 216 variants (§3): 0 fires. HIPAA dual-use (hashed MRNs are the same shape) documented in the finding text with a provenance remediation, not a block.

**Shared-file changes** — exactly as claimed: the artifact diff is definition-strings-only ("five"→"six" + the new id; numbers byte-identical: 54/54 ON, 0 FPR, OFF 9/54, delta +83.33pp, sensitivity 33/54).

### 2.2 impl-w2-banking — `08523f1` (5 files, +1161/−8) — **PASS**

**Scope check — PASS.** `studio/trainer.py`, `services/banking_harness/harness.py`, three new test files. `monitor.py` untouched (not in the changed-file list).

**Tests — PASS, count exact.** Full suite: **1384 passed, 12 skipped, 0 failed (1396 collected)** in 387.30s; junit parsed (1396/0/12). New tests: 8+4+4 = **16** ✓.

**Item 1 (label maturity) — ACCEPTANCE MET; honest contradiction adjudicated in §4.1.** `_LABEL_MATURATION_WINDOWS` registry (fraud 14 / credit 90 / readmission 30, each `provisional_default` + "provisional, confirm profile" — `test_label_maturation_window_registry_is_provisional` incl. the "7-day"/"0.158" source citation). `_label_maturity_audit` anchors on the snapshot as-of time (the documented, justified drift from a literal split-cutoff anchor); declared window → exclusion from fit, inner validation, final refit AND test scoring; BNK-FIND-15 heuristic alone → flag-only, byte-identical to the renamed-column control; declared arrivals exclude the never-maturing 15% from training (4 train / 4 test, scores equal the recorded-arrivals-only baseline); no arrival data → silent; window-without-time-axis → named ValueError. `verify_training_run` replays the declared filter (asserted in both exclusion tests). Window-mode clean-unreachable-by-construction documented + tested. The maturity hint computes AFTER the fits (trainer.py:1014, with the budget-determinism rationale in the comment) — verified in code.

**Item 2 (BNK-FIND-15 structured upgrade) — ACCEPTANCE MET, additive-only.** `label_style`/`maturation_recommended_days` (14/90/None)/`maturation_profile`/`maturation_source`/`evidence` (0.158-vs-0.930 appended after the byte-identical legacy sentence) + split-metadata cross-check (matured/evaluated rows, share vs 0.25, `exceeded`). `test_bnk_find_15_fraud_style_structured_fields_citation_and_cross_check` asserts all of it (8/12 matured, 33% > 25% EXCEEDS); credit-style → 90 days, no cross-check without metadata; unresolved → days None, no invented numbers; `test_32_label_maturity_recent_vintages` stays green in-suite (additive-only verified).

**Item 3 (banking calibration slope) — ACCEPTANCE MET.** Pure-NumPy Newton–Raphson Cox slope/intercept in the B4a block (first numpy import in that harness — disclosed, healthcare-parity precedent); 100/100 event floor with named suppression; reported alongside the existing PD-vs-observed flag which alone still drives severity; `metric_value` stays float. `test_b4a_overconfident_pd_flags_slope_below_one_with_intercept` (PD 0.6/0.4 vs 53%/47% → slope ~0.30 < 0.6 flagged, intercept ~0, mean-PD passes, "MISCALIBRATED" correctly absent); `test_b4a_small_event_support_suppresses_slope_with_named_floor_reason` (3/17 → suppressed, named floor, legacy fragments intact); the disclosed separation honesty tested as reported (`test_b4a_perfectly_separated_pairs_flag_underconfidence` — clipped Newton converges to slope>1 "underconfident", not "not estimable").

### 2.3 impl-w2-lake — `4664a19` (10 files, +1718/−1) — **PASS**

**Scope check — PASS.** `studio/{lineage,datalake,cli,data_quality,relational,dupes}.py`, ONE accounting wrapper (`services/accounting_harness/harness.py` — the 24-line `scan_duplicate_payments` thin public wrapper over `_layered_duplicate_scan`; engine untouched, verified in the diff), three new test files. `executor.py`, `verification.py`, `shift.py` untouched.

**Tests — PASS, count exact.** Full suite: **1390 passed, 12 skipped, 0 failed (1402 collected)** in 359.67s; junit parsed (1402/0/12). New tests: 9+7+6 = **22** ✓ (report's 10+6+6 split transposed; total right).

**Item 1 (row-fate index) — ACCEPTANCE MET.** `test_filter_removal_named_with_version_entry_action_params` (removal event carries version, entry_id == the apply's lineage_id, action_id, params; state retrievable at old versions); `test_row_fate_index_is_written_at_append_lineage_time` (stored file == rebuild); chain still verifies; **`test_delete_and_rebuild_reproduces_the_index_byte_identically`** (delete sidecar → lazy rebuild → identical bytes; explicit rebuild stable; `_time_keys(index) == []` — no timestamps anywhere); `test_row_fate_index_deterministic_across_replay_modulo_entry_uuids` (fresh-lake replay byte-equal modulo uuid entry ids + chain head — the W1 receipts exception discipline); content-mode position+hash identity explicitly labeled; direct saves attributed honestly; CLI `why` output + error paths. The report's honest notes (index = pure function of lineage.jsonl + stored CSVs, not lineage alone; positional attribution convention; O(versions×rows) rebuild) are in the module docstring.

**Item 2 (join cardinality) — ACCEPTANCE MET.** `join_cardinality` check in `compare_versions`: reference-unique key duplicated in candidate → one warning check with full evidence (reference/candidate rows+distinct, duplicated_groups, affected_rows, max_group_size, fan_out_ratio); the `max(reference_keys.values()) == 1` guard keeps never-unique fan-out advisory. Six tests: the 2× fan-out, unique-stays-unique silent, all-null guard, advisory-only negatives, and the relational `declared_key_uniqueness` path (per-version evidence; silent when never/always unique; incomplete-key rows skipped; determinism).

**Item 3 (dupes standalone) — ACCEPTANCE MET.** `test_inv100_ocr_pair_flags_one_cluster_with_exposure`: INV-100 vs INV-100O → 1 cluster, exposure $1,002.00, exit 2, find_cols detection shown; negative controls (amount-only INV-7731/7732, window-only INV-8845/8846) unmatched; `list_datasets() == []` (no registration); **`test_scan_output_identical_to_full_harness_routing_modulo_fields`** — the same rows through `HarnessOrchestrator` AR/AP routing produce identical cluster count/exposure/fuzzy count/reversal count/labels/pair evidence via the routed `acct_finding_duplicate_invoices_and_reversals` finding; credit-memo exclusion + exact layer; determinism; `--columns` override; **`test_check_file_still_requires_target`** pins the `--target` argparse→handler move.

### 2.4 impl-w2-evals — `b549823` (8 files, +2228/−13) — **PASS**

**Scope check — PASS.** `studio/{metric_receipts,eval_sets,mcp_server,receipts}.py`, `tests/test_studio_mcp_cli.py`, `README.md`, two new test files. receipts.py stays the envelope (+2 `RECEIPT_TOOLS` entries for `certify_answer`/`answer_delta` — verified).

**Tests — PASS, count exact.** Full suite: **1401 passed, 12 skipped, 0 failed (1413 collected)** in 313.89s; junit parsed (1413/0/12). New tests: 15+18 = **33** ✓.

**Item 1 (run-pinned metric receipts + era-mixing) — ACCEPTANCE MET.** `pin_metric` pure 4-field; `certify_answer` pins every metric with sandbox-recomputed values (declared values re-checked; mismatch refuses); **the era-mix acceptance**: certify on v3 → v4 renames `net_sales`→`net_sales_ex_returns` → YoY re-run fires the deterministic "two definition eras in one window" flag naming BOTH hashes and BOTH versions (`test_yoy_rerun_across_a_definition_rename_fires_the_era_mix_flag` — also pins the movement 7800→9360 and the silent same-definition replay with the honest "definition not runnable on v4" note); **`test_certified_receipts_are_timestamp_free_and_byte_identical_on_replay`** (`answer_certificates.json` byte-identical across fresh lakes; no ran_at/created_at/saved_at).

**Item 2 (answer deltas) — ACCEPTANCE MET.** `test_churn_answer_delta_emits_receipt_delta_and_explain_diff` (certified v3 count 3 / rate 0.25 → v4 receipts + deltas 3→7 / 0.25→0.35 + `explain()` diff; byte-identical on repeat); MCP tools carry envelopes. Tool-count pins updated deliberately: `MCP_TOOL_NAMES` 19→21; README badge "19 Tools"→"21 Tools" + the stale "17 guardrailed" enumeration fixed. I ran `_tool_specs()` myself: evals tree 21, base 19.

**Item 3 (dbt-eval SQL grammar) — ACCEPTANCE MET; grading semantics verified.** Truth recomputed per version through `DataLake.query` verbatim (spy-tested, `max_rows=ASSERTION_MAX_ROWS`); **`test_is_demo_ignoring_sql_rejected_on_the_held_out_version`** (passes v3, rejected v4 with evidence rows; default target = latest = held-out); **`test_literal_paste_fails_on_the_later_version_while_the_correct_query_passes`** (paste passes v3, rejected v4 "8 pasted vs the recomputed 9"; correct query passes both — proving the stored `expected` is never the grading target); order-insensitive greedy multiset comparison + row_count scope + default/explicit float tolerance; malformed/hostile SQL unverifiable never a crash; add-time refusal of the never-recomputable; mixed metric+SQL reverify; MCP `verify_report` grades `sql_eval` claims (both spellings); replay determinism. The `duckdb.ParserException` escape is REAL — reproduced live, §4.3 — and the wrappers convert everything to ValueError (metric_receipts.py:264-267).

### 2.5 impl-w2-mint — `d1bf720` (6 files, +1622/−8) — **PASS**

**Scope check — PASS.** `benchmark/kaggle/m5_replay.py`, `services/timeseries_harness/{harness,playbooks}.py`, new `studio/reconciliation.py`, two new test files.

**Tests — PASS, count exact.** Full suite: **1385 passed, 12 skipped, 0 failed (1397 collected)** in 288.46s; junit parsed (1397/0/12). New tests: 10+7 = **17** ✓.

**Item 1 (two-tier evaluation) — ACCEPTANCE MET.** `PUBLIC_HORIZON = HORIZON // 2 = 14` (temporal first/second half, d_1942–1955 / d_1956–1969; documented convention — the exact Kaggle split is not discernible); `score_tiers` carries both tiers per method (per-tier WRMSSE uses H=14 in the RMSSE denominator — documented sub-window analog); the overfit-to-public fixture shows public≪private divergence, winner flips, `shake_up_detected=True` with tuned gap > 5× honest drift; `shake_up_report` rank-shift threshold 2, deterministic; WIS per tier; tiered output byte-identical; "DO NOT TUNE ON THE PUBLIC TIER" + `submission_attempts` first-class (all verified in the m5_replay diff). The disclosed interpretation (published winner number = full-window WRMSSE, kept atol=1e-5; per-tier winner additionally must top the private tier; replay asserts fire only against the real archives) is honest.

**Item 2 (MinT reconciliation) — ACCEPTANCE MET; honesty verified in §4.2.** `Hierarchy` from `level_column`/`level_columns` or explicit S (validated); `reconcile()` bottom_up/ols/wls/mint_shrink; `shrinkage_covariance()` hand-math tested; OLS matches hand math incl. projection-orthogonality; coherent by construction, base incoherent; degenerate inputs refused; the linear-base degeneracy honestly documented (median base, not mean). **FPP3 ordering test** pins MinT 0.859036 < OLS 0.863746 (abs 1e-4; WLS 0.872814 < base 0.873835 < bottom-up 0.887441 in the docstring), asserts the direction chain, per-level deltas, the honest Total-level reversal (delta_vs_base total MinT > 0), FPP3 reference as reference-not-template, byte-identical twin. **TS_GATE_08 independence**: `test_gate08_still_fires_when_reconciliation_is_available` — the incoherent fixture still fails gate 08 with the advisory present. Gate-count pin untouched: mint added a FINDING, not a gate (verified in its harness diff; `test_swarm_timeseries.py:591-592` `== 10` not in its diff).

### 2.6 impl-w2-ablation — `1d36d22` (5 files, +50246/−10329) — **PASS**

**Scope check — PASS with the disclosed out-of-ownership edit.** `tests/test_harness_ablation.py`, `benchmark/README.md`, the 2 regenerated artifacts, and `tests/test_wave1_trainer_gates.py` (disclosed). The trainer-gates edit is **exactly the scoped fix, zero loosening** (full diff read, 15 added lines): the clean-controls filter gains `and v.flaw_type in _CONTROL_TARGETS` (Wave-1 types only — the types its thresholds were resolved on), `assert len(controls) == 54` UNCHANGED, docstring documents the scoping (Wave-2 bases carry no ML target column). No threshold, bar, or count touched.

**Tests — PASS, count exact.** Full suite: **1368 passed, 12 skipped, 0 failed (1380 collected)** in 360.03s; junit parsed (1380/0/12). No test functions added or removed — the ablation file still has exactly the same 10 `def test_` functions (enumerated: corpus contract, OFF-definition enforcement, determinism, no-tool, ON recall/FPR per type, OFF bounds, OFF FPR, delta headline, artifact parity).

**Corpus extension — ACCEPTANCE MET; committed numbers verified directly.** I read `benchmark/results/ablation.json` overall blocks: harness_on **108/108 recall 1.0, FPR 0/108**; generic_stats_off **9/108 = 0.0833, FPR 0**; sensitivity **33/108 = 0.3056, FPR 0**; `ablation_delta_pp: 91.67` — every headline number matches the report. The 9 new types (j–r) each ON 6/6, FPR 0/6, OFF 0/6, sensitivity 0/6 (domain-gate-only by construction — the JSON's new honesty note says so). New catchers ride EXISTING gates only (no harness source touched). `benchmark/README.md` updated consistently (18 types, 108+108, 8.3%, 30.6%, +91.67pp; "33 from core screens and 75 only from domain gates" — 33+75=108 ✓). The pre-fix single-failure prediction (`assert 108 == 54`) was documented and the fix is the scoped one. The (a) analysis (HR already exercised via a generic screen; time-series the omitted fourth) is consistent with the corpus.

**Determinism note:** the +50k line count is the two JSON artifacts (per-variant records at 216 variants), regenerated deterministically; the artifact-parity test was green in my run.

---

## 3. Merged-tree simulation (the critical gate)

**Method.** Temp clone of the main checkout at `b9dec5e` (`C:\Users\hp\AppData\Local\Temp\opencode\r9_union\repo`), six git-native `git diff --binary --output` patches applied in merge order with the union resolution (recipe in §6). Fidelity spot-check: SHA-256 of six load-bearing files (trainer.py, dupes.py, metric_receipts.py, reconciliation.py, sota_stats.py, test_wave1_trainer_gates.py) union-vs-owning-worktree — all IDENTICAL after CRLF normalization (patched lines are LF under this Windows setup; Python-irrelevant, same as R8). Union tree = 41 changed paths = 10+5+10+8+6+5 raw minus the 3 shared files counted twice.

**Predictions were written BEFORE the runs** (pre-registered in the temp tree as `PREDICTIONS_BEFORE_RUN.md`): collected 1492; passed 1480 / skipped 12 / failed 0; ablation numbers identical to W2-F's commit with only definition strings changing; all pins green.

**The union construction (the W2-A × W2-F conflict resolved):**
1. W2-F's patch first (the structural corpus change).
2. W2-A's patch with the three shared files excluded — its remaining 7 files apply cleanly.
3. The three shared files: W2-F's versions as base, re-applying W2-A's specific additions (verified: a 13+/11− delta on the test file) — the `core_stat_hash_shaped_identifier_columns` id into `METHODOLOGY_SCREEN_FINDING_IDS`, the PetFinder mention in the comment above it, and the 7 "five"→"six" renumbers (module docstring ×2 incl. the id list, `run_off_full_core_sensitivity` docstring, JSON generator ×2, report generator ×2).
4. The fourth union fix (this review): `tests/test_wave2_hash_identifier_screen.py` corpus pin `len(clean) == 54` → `== 108` (+ docstring).
5. Regenerate the two artifacts: `python tests/test_harness_ablation.py`.

**The decisive pre-check, measured:** the hash screen is silent on the entire union corpus — all 216 variants through `detect_hash_shaped_identifier_columns` in the union tree: **fired on clean: 0, fired on flawed: 0**. This reconciles the two implementers' claims: W2-A's 108-variant silence (its 9-type corpus) extends to W2-F's 108 new variants (their bases use `INV-####`, `V###`, integer session/candidate ids, `SKU###-#`, `WH-##`, `S##`, dates — no fixed-length pure-hex/padded-base64 ≥98%-unique column exists in any), and W2-F's domain-gate-only types are disjoint from the methodology-screens list, so the 6th screen cannot move the sensitivity arm.

**Regeneration result (measured):** `python tests/test_harness_ablation.py` printed exactly the predicted headline — **Harness ON 108/108 (100.0%), FPR 0/108; Generic OFF 9/108 (8.3%), FPR 0/108; delta +91.67pp**; every one of the 18 types ON 6/6, FPR 0/6 (the 9 Wave-2 types OFF 0/6). Regenerated sensitivity block: **33/108 (0.3056), FPR 0**. The artifacts now carry "six methodology screens" + `core_stat_hash_shaped_identifier_columns` in every definition string (3 "six" mentions in the report, 0 "five" remaining). **Union-vs-W2-F artifact diffs: JSON 2 insertions/2 deletions, report 4/4 — definition strings ONLY; every number byte-identical to W2-F's commit.**

**Full suite on the union tree: 1492 collected, 1480 passed, 12 skipped, 0 failed** (364.26s). The union arithmetic is exact: 1380 + 24 + 16 + 22 + 33 + 17 + 0 = 1492. The 12 skips are the same environment skips as everywhere. **Zero failures — the conflict resolution plus the two union edits is complete; nothing else breaks.**

### 3.1 Cross-worktree pins, checked on the union

- **MCP tool count:** union `_tool_specs()` == **21** (measured; evals' +2; lake/mint worktrees measured 19 — no other batch adds tools). `MCP_TOOL_NAMES` pins updated by evals. GREEN.
- **TS gate-count pin (`test_swarm_timeseries.py:591-592`, == 10):** mint shipped a finding, not a gate. GREEN.
- **Receipts Breck mapping (`test_frozen_mapping_pins_every_live_gate_id`, 58 gates):** no Wave 2 batch registers a new gate id. GREEN (individually confirmed in the union junit).
- **`test_adversarial_validation_clean_controls_stay_below_the_entity_shift_bar`** (54 controls): GREEN under W2-F's scoped `_CONTROL_TARGETS` filter (individually confirmed).
- **Ablation artifact parity (`test_benchmark_artifacts_match_fresh_run`):** GREEN after regeneration (individually confirmed) — a fresh in-memory run reproduces the committed union JSON.
- **`test_ablation_corpus_clean_controls_stay_silent`:** GREEN only with the 54→108 fix (individually confirmed); would fail as `assert 108 == 54` without it — the one union edit beyond the three shared files.
- **No other corpus-size couplings:** grep across all six trees — only `test_harness_ablation.py` itself, `test_wave1_trainer_gates.py` (W2-F-fixed), and health's hash-screen test consume `build_ablation_corpus`.

---

## 4. Claims adjudication (verified myself)

**4.1 — W2-B's big honest contradiction (0.158-vs-0.930 magnitude NOT reproduced): VERDICT — HONEST, AS REPORTED; one prose number stale.**
The test file states the split explicitly (F8 mechanism reproduced; magnitude NOT; the earlier 0.417→0.664 probe was a budget-timeout artifact) and asserts only what is mechanically guaranteed: `test_naive_reported_prevalence_understates_true_matured_prevalence` computes from fixture ground truth that the naive reported test prevalence equals the SHOWN rate while the TRUE rate is higher (censored fraud reads 0), asserting `actual_true > shown` — never a model-degradation direction. **I recomputed the fixture myself**: shown 11/36 = 30.56% vs true 15/36 = 41.67% (4 pending-fraud rows censored in test; 0 never-maturing rows in test; censored fraud all read label 0). The reported "30.6% vs **44.4%**" is therefore half wrong: 30.6% ✓, 44.4% ✗ (actual 41.7%; the figure appears nowhere in code — stale prose from an earlier fixture iteration). Citing F8 as mechanism-evidence (the "recent months look artificially clean" censoring mechanism + the BNK-FIND-15 evidence string) while explicitly declining to fake the magnitude is the honest-claims discipline done right. The "scores EXACTLY equal the matured-vintages-only baseline" claim is asserted literally (`windowed["test"]["scores"] == baseline["test"]["scores"]`, `selected` equal, supports 22) and replayed through `verify_training_run`.

**4.2 — W2-E's MinT honesty (20-config sweep; MinT doesn't universally win): VERDICT — CONFIRMED; I re-ran the sweep myself.**
The pinned ordering is asserted exactly as briefed: `test_australian_tourism_analog_reproduces_fpp3_ordering` pins MinT 0.859036 < OLS 0.863746 (abs 1e-4) plus the direction chain (WLS 0.872814 < base 0.873835 < bottom-up 0.887441 in the docstring), the Total-level honest reversal, and the FPP3 reference as reference-not-template. TS_GATE_08 independence is tested. **My own sensitivity sweep** (seeds 11–30 through `benchmark_reconciliation`): full FPP3 ordering in 1/20 draws; MinT<OLS in 7/20; MinT−OLS loss margins 0.0002–0.0096 — confirming the report's substance ("MinT-shrink loses to OLS on most neighbors by small margins") though the report's exact "4/20, ~0.003–0.006" came from a different (delta-configuration) grid. The pinned seed is presented as A draw, never a law; the harness finding says "benchmark before adopting". Honest.

**4.3 — W2-D's grading-target semantics: VERDICT — CORRECT, AND THE PARSER-BUG CLAIM REPRODUCED LIVE.**
Truth recomputed per version through `DataLake.query` verbatim (spy-tested); the stored `expected` is the vet-time snapshot and the literal-paste bait, never the grading target — proven by `test_literal_paste_fails_on_the_later_version_while_the_correct_query_passes` (paste passes v3, rejected v4; correct query passes both — unsatisfiable under stored-expected grading) and `test_is_demo_ignoring_sql_rejected_on_the_held_out_version` (default target = latest = held-out). **I reproduced the `duckdb.ParserException` escape in the evals worktree**: `lake.query('users', 'SELEC broken FROM data')` raises `_duckdb.ParserException` (not ValueError) — `con.extract_statements(sql)` at `studio/datalake.py:1725` sits in the outer try whose only handler is `finally: con.close()`; the inner `except duckdb.Error` (:1739) guards only `con.execute`. The batch's wrappers are hardened (metric_receipts.py:264-267) and the malformed/hostile-SQL test covers the downstream paths. The datalake TODO (hoist `extract_statements` into the guarded try) is accurately scoped to the datalake owner.

**4.4 — W2-F's out-of-ownership edit: VERDICT — EXACTLY THE SCOPED FIX, ZERO LOOSENING.**
Full diff read: corpus filter gains `v.flaw_type in _CONTROL_TARGETS`, `assert len(controls) == 54` unchanged, docstring documents the Wave-1 scoping. No thresholds/bars/counts touched. The pre-fix single-failure prediction is documented and matches the coupling class. W2-F's "exactly 1 cross-file coupling" claim was true in its own tree (verified by grep: only `test_wave1_trainer_gates.py` consumes the corpus outside the ablation file there); the union adds health's hash-screen test as a second coupling neither implementer could see.

**4.5 — W2-A's claims: VERDICT — ALL VERIFIED.**
O/E SMR log-normal CI + exact 3.689/E at O=0 asserted; Wilson pointwise CI hand-verified by me against the published 8/10 → [0.490, 0.943]; the 9,835/177 Riley fixture reproduces the worked-example pass with the event count pinned; PetFinder screen: dashed-UUID silent / undashed `uuid4().hex` fires (adjacent fixtures in one test); the 54-control corpus loop asserting 0% FPR (and 0 fires on flawed) is a real test, and I extended the measurement to the union's 216 variants: 0/0. The "artifact diff = definition strings only" claim verified by reading both artifact diffs.

**4.6 — W2-C's claims: VERDICT — ALL VERIFIED.**
Row-fate delete-and-rebuild byte-identity + `_time_keys(index) == []`; replay determinism modulo uuid entry ids + chain head; dupes scan parity with full-harness routing asserted field-by-field against the routed finding (modulo routing-only fields); `--target` move regression-pinned; the accounting wrapper is 24 lines over the untouched engine.

---

## 5. Test evidence (runs I executed)

| Run | Collected | Passed | Skipped | Failed | Wall |
|---|---|---|---|---|---|
| impl-w2-health full suite | 1404 | **1392** | 12 | **0** | 346.99s |
| impl-w2-banking full suite | 1396 | **1384** | 12 | **0** | 387.30s |
| impl-w2-lake full suite | 1402 | **1390** | 12 | **0** | 359.67s |
| impl-w2-evals full suite | 1413 | **1401** | 12 | **0** | 313.89s |
| impl-w2-mint full suite | 1397 | **1385** | 12 | **0** | 288.46s |
| impl-w2-ablation full suite | 1380 | **1368** | 12 | **0** | 360.03s |
| Union tree — artifact regeneration | — | — | — | — | (216-variant run; output §3) |
| **Union tree — full suite** | **1492** | **1480** | 12 | **0** | 364.26s |

- Every implementer's claimed after-count matches my run EXACTLY (health 1404 = 1392+12; banking 1396; lake 1402; evals 1413; mint 1397; ablation 1380). New-test counts counted by me: health 24 (8+7+9), banking 16 (8+4+4), lake 22 (9+7+6), evals 33 (15+18), mint 17 (10+7), ablation 0. Union arithmetic 1380+24+16+22+33+17+0 = **1492** — exact.
- Union-suite pin tests individually confirmed PASS from the junit: `test_benchmark_artifacts_match_fresh_run`, `test_ablation_corpus_clean_controls_stay_silent`, `test_frozen_mapping_pins_every_live_gate_id`, `test_adversarial_validation_clean_controls_stay_below_the_entity_shift_bar`, `test_australian_tourism_analog_reproduces_fpp3_ordering`, `test_gate08_still_fires_when_reconciliation_is_available`, `test_yoy_rerun_across_a_definition_rename_fires_the_era_mix_flag`, `test_literal_paste_fails_on_the_later_version_while_the_correct_query_passes`.
- Command per worktree: `python -m pytest --tb=no --junitxml=r_<batch>.xml` (pyproject addopts is `-q`; no extra -q added). junit XMLs parsed for exact counts, then deleted — all six worktrees left `git status` CLEAN.
- Targeted read-only probes additionally executed: banking prevalence fixture math; mint 20-seed reconciliation sweep; evals ParserException reproduction; `_tool_specs()` counts in base/evals/lake/mint/union; the union 216-variant hash-screen silence loop.

---

## 6. The exact merge recipe for the integrator

**Order:** merge W2-F (`1d36d22`) FIRST, then W2-A (`d98ead6`), then banking (`08523f1`), lake (`4664a19`), evals (`b549823`), mint (`d1bf720`) in any order (pairwise disjoint among themselves and with the conflict pair outside the three shared files).

**6.1 The three shared files (conflict; resolve by hand):**
- `tests/test_harness_ablation.py` — take W2-F's version, then apply W2-A's delta onto it (13 insertions / 11 deletions total; union-tree line numbers from W2-F's base):
  1. `METHODOLOGY_SCREEN_FINDING_IDS` (~:1513): add `"core_stat_hash_shaped_identifier_columns",` after `"core_stat_sentinel_string_columns",`.
  2. The comment above it (~:1508): extend "…the Wave 1 in-loop target-encoding fingerprint" with ", the Wave 2 PetFinder hash-shaped answer-smuggling signature".
  3. Seven "five"→"six" renumbers: module docstring OFF arm (~:98, and add `core_stat_hash_shaped_identifier_columns` to the parenthesized DISABLED list ~:100), module docstring sensitivity arm (~:111), `run_off_full_core_sensitivity` docstring (~:1680), JSON generator `generic_stats_off` string (~:2210), JSON generator `off_full_core_sensitivity` string (~:2221), report generator sensitivity line (~:2497), report generator limitation 4 (~:2645).
- `benchmark/ablation_report.md` and `benchmark/results/ablation.json` — do NOT hand-merge; regenerate (6.2).

**6.2 Regenerate the artifacts (mandatory — the parity test fails against W2-F's committed 5-screen strings):**
```
python tests/test_harness_ablation.py
```
Measured output on the union: `Harness ON : recall 108/108 (100.0%), FPR 0/108 (0.0%)`; `Generic OFF: recall 9/108 (8.3%), FPR 0/108 (0.0%)`; `Ablation delta: +91.67pp`; every type ON 6/6 FPR 0/6. The artifacts then carry "six methodology screens" + the new id in the definition strings, every number identical to W2-F's commit. `test_benchmark_artifacts_match_fresh_run` is green against them (verified on the union).

**6.3 The fourth file (union-break found by this review; rides the merge):**
- `tests/test_wave2_hash_identifier_screen.py`, `test_ablation_corpus_clean_controls_stay_silent` (~:209): docstring "54 seeded clean controls (9 flaw types x 6 seeds)" → "108 seeded clean controls (18 flaw types x 6 seeds)", the flawed-variant count 54→108, and `assert len(clean) == 54` → `== 108`. Without it, this test is the union suite's only red (`assert 108 == 54`).

**6.4 Doc bumps (numbers the merge moves; verified stale in the main checkout):**
1. `README.md:9` — MCP badge "(19 Tools)" → "(21 Tools)" — already carried by evals' patch; verify it lands.
2. `README.md:11` — Tests badge "1,380 collected (0 failing)" → **"1,492 collected (0 failing)"**.
3. `README.md:33` — ablation blurb: "9 literature-cited data-science failure types ($\times 6$ seeds = 54 flawed + 54 clean…100% (54/54)…16.7% (9/54)…+83.33 percentage points…61.1% (33/54)" → "18 literature-cited … $\times 6$ seeds = 108 flawed + 108 clean…100% (108/108)…8.3% (9/108)…+91.67 percentage points…30.6% (33/108)".
4. `README.md:273` — "at the Wave 1 merge the full merged suite ran **1,380 collected (1,368 passed, 12 skipped, 0 failing)**" → extend with the Wave 2 merge: **1,492 collected (1,480 passed, 12 skipped, 0 failing)**.
5. `README.md:284` — "detected **54/54 planted flaws** across nine failure types…**9/54**…54 clean controls" → "detected **108/108 planted flaws** across eighteen failure types…**9/108**…108 clean controls".
6. `README.md:345` — "ablation_report.md # Seeded ablation study, 54 flawed + 54 clean tables (+83.33pp)" → "108 flawed + 108 clean tables (+91.67pp)".
7. `docs/METHODOLOGY.md:59` — row "**54/54 vs 16.7%** … across 9 literature-cited…" → "**108/108 vs 8.3%** … across 18 literature-cited … (54+54 → 108+108; 61.1% (33/54) → 30.6% (33/108); +83.33 → +91.67)".
8. `docs/METHODOLOGY.md:114` — limitation: "reaches 61.1%" → "reaches 30.6%".
9. `docs/METHODOLOGY.md:61` — "**1,380 tests (0 failing, 12 skipped)** … (1,368 passed)" → "**1,492 tests (0 failing, 12 skipped)** … (1,480 passed)".
10. `benchmark/README.md` — already updated by W2-F's patch (verified consistent); lands with the merge.
11. `docs/METHODOLOGY.md:152` (sources table, optional) — extend the corpus recount history with "→18 types (Wave 2)".

**6.5 Noted TODOs (flagged by implementers; no action in this merge):**
- `studio/datalake.py:1725` — hoist `con.extract_statements(sql)` inside the guarded `try` so `duckdb.ParserException` converts to ValueError at the source (escape reproduced live; W2-D's TODO).
- `studio/monitor.py` — the monitor's own rescoring of later versions doesn't maturity-filter observed outcomes (W2-B follow-up; monitor.py untouched by all six batches — verified).
- No CLI surface for `add_sql_claim`/`certify_answer` (`studio eval-claims --add` handles metric claims only; W2-D TODO).
- No MCP tools for `studio why`/`--dupes` (W2-C scope note).
- `studio/CONTRACTS.md:111` still lists the original ~12-tool enumeration (stale since Wave 1; W2-D noted; badge and `MCP_TOOL_NAMES` are the live pins).
- `docs/README.md` — the `expert-reviews/implementation/` folder (IMPL_W2_* reports + R8/R9) is not indexed; add an index entry.
- Health's optional follow-ups (honestly deferred): unpadded-base64 digest detection; development-side pmsampsize.

---

## 7. Honest limitations of this review

- **One full suite per worktree** (review rule); the only extra runs were the union full suite, the union artifact regeneration, the 216-variant hash-screen loop, and small read-only probes (fixture math, tool counts, a 20-seed MinT sweep, the ParserException reproduction). No worktree suite was re-run.
- **The union tree is a simulation**: a temp clone of `b9dec5e` with git-native patches applied in merge order plus the prescribed hand-union of the three shared files and the §6.3 fix — not a `git merge`. Merge mechanics (conflict hunk presentation, hooks) were not exercised; the union was verified by content (SHA-256 fidelity spot-checks) and by the suite.
- **The banking report's "44.4% true" figure**: I measured 41.7% on the shipped fixture; I did not hunt the earlier fixture iteration that produced 44.4% (immaterial — the test asserts direction only).
- **The mint report's "20-config sweep (4/20, ~0.003–0.006)"**: my replication used a seed-only grid (1/20 full ordering; MinT wins 7/20; margins 0.0002–0.0096). I confirmed the phenomenon and the honest framing; I did not reconstruct their exact config grid.
- **Artifact regeneration ran only in the temp union tree** (sanctioned); the worktrees' committed artifacts were never regenerated or modified by me.
- **W2-F's per-type catch claims** were verified by reading the catchers/corpus code and the committed per-type JSON blocks, not by re-deriving each catch from first principles; the 108/108 fresh-run reproduction (parity test, green in the ablation worktree suite AND the union suite) is the empirical certificate.
- **Union-suite wall time (364s)** is noticeably close to the per-worktree runs despite ~112 more tests because pytest parallelism is off and the ablation corpus dominates; the count arithmetic (1492 = sum of deltas) and the junit parse are the certificates, not the wall time.
