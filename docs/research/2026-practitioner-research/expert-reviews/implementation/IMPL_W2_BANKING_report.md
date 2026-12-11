# Wave 2 Banking Batch (Label Maturity) — Implementation Report
**Agent:** Banking/maturity implementer · **Session:** ses_d9a64c01effeIC7u4b26bUjTFr
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-w2-banking` · **Commit:** `08523f1` (no push, no merge).
**Status:** ✅ COMPLETE — all 3 items acceptance-met, with the program's most important honest contradiction (see Item 1)

---

## Suite counts
Before **1380 tests / 0 failures / 12 skipped** → after **1396 / 0 / 0 / 12** (+16 new tests, all green; parsed from junit XML per the `-q`-gotcha). `test_32_label_maturity_recent_vintages` verified green explicitly and in-suite. Second determinism re-run of all new files: green.

## Item 1 — Label maturity in the trainer

**Files:** `studio/trainer.py` (+~250 lines), new `tests/test_wave2_label_maturity_trainer.py` (8 tests).

**Built:**
- `TrainingConfig.maturation_window_days` + `label_available_time`; registry `_LABEL_MATURATION_WINDOWS` (fraud 14-day chargeback / credit 90+ DPD / readmission 30-day, each `provisional_default` + "provisional, confirm profile" — the OTIF pattern).
- `_label_maturity_audit`: mature ⇔ label can have arrived by the **snapshot as-of time** (max event/arrival timestamp). Declared window → `event_time + window <= as_of`; declared arrivals → arrival present and ≤ as-of (missing = the 15%-never case, flagged immature deliberately). **Exclusion** (fit, inner validation, final refit AND test scoring) only on declared metadata; BNK-FIND-15 heuristic alone → **flag-only** ("immature-label rows flagged: N (k train, m test)", provisional wording); no timestamps → silent. Report gains a structured `label_maturity` block; `verify_training_run` replays the declared filter deterministically.

**Acceptance: all met.** Chargeback fixture (labels arrive T+7, 15% never): naive run flags 14 immature rows via the harness heuristic and is byte-identical to a renamed-column control (no behavior change); window declared → test scores/support/selected **exactly equal** the matured-vintages-only baseline; arrival column declared → never-maturing rows excluded from **training** (4 train / 4 test), scores equal the recorded-arrivals-only baseline; no-arrival-data → silent. Declared window with no time axis → named ValueError (deliberate honest error).

**Drift vs spec (deliberate, documented in docstrings):**
1. **SplitManifest untouched** — `training_split.py` is outside file ownership; the manifest already carries the needed time axis and is hash-bound (adding fields would churn every recorded manifest). The concept lives on `TrainingConfig`.
2. **Rule anchors on the snapshot as-of time, not literally the split cutoff.** A literal train/test-cutoff anchor would mark the *entire test partition* immature. Report 11's own gate wording ("labels matured ≥ N days before **threshold selection**") and BNK-FIND-15's "restrict to vintages whose window has fully matured" both support the as-of anchor.
3. Window-mode "clean" verdict unreachable by construction (the snapshot edge can never clear a window anchored to itself) — reachable in arrival mode; tested + documented.

**Honest contradiction (required reading): the 0.158-vs-0.930 magnitude is NOT reproduced, and naive model-degradation direction is not reproducible on this fixture.** The first probe's 0.417→0.664 "direction" was a **budget-timeout artifact** (the pre-existing ~9.3s adversarial screen had starved the naive run into constant-model fallback). With adequate budgets, naive and matured runs fit identical linear models with identical rankings on cleaned rows — 8 mislabeled rows in 120 don't move a one-feature logistic. What *is* mechanically guaranteed and asserted: censored labels read as negatives, so the naive report **understates true test prevalence (30.6% reported vs 44.4% true)** — the "recent months look artificially clean" mechanism, asserted from fixture ground truth. Also fixed during dev: the hint payload originally ran pre-fit and made temporal runs budget-fragile; it now runs **after** the fits (flag never filters rows, so late computation is identical and can't break replay determinism).

## Item 2 — BNK-FIND-15 structured upgrade

**Files:** `services/banking_harness/harness.py`, new `tests/test_wave2_bnk_find15_structured.py` (4 tests).

Detection, warning severity, never-block, legacy texts all preserved (additive only). `metric_value` gains `label_style` (fraud/credit/unresolved), `maturation_recommended_days` (14/90/None), `maturation_profile: provisional_default`, `maturation_source` ("provisional, confirm profile"), `evidence` (0.158-vs-0.930 F8 citation, appended after the byte-identical legacy sentence). Split metadata triggers the cross-check: `matured_rows`/`evaluated_rows`/`immature_vintage_share`/threshold 0.25/`exceeded` + interpretation clause. Acceptance met: fraud-style profile fires with all structured fields + citation (share 33% > 25% → EXCEEDS); credit-style → 90 days, no cross-check without metadata; unresolved target → days None, no invented numbers; test_32's asserts stay green. Drift: the 25% tolerance mirrors the split audit's quarter-of-rows convention (spec gave no number); fraud-target vocabulary reuses the existing `_FRAUD_TARGET_TOKENS`.

## Item 3 — Banking calibration slope/intercept

**Files:** `services/banking_harness/harness.py` (first numpy import in that harness — core dependency, healthcare-parity precedent), new `tests/test_wave2_banking_calibration_slope.py` (4 tests).

Pure-NumPy Newton–Raphson Cox slope/intercept in the B4a block, wired into exactly where B4a reports (the calibration note inside BNK-FIND-04). Event floor 100/100 (Report 14 F7/F9) with a **named** suppression reason; reported *alongside* the existing PD-vs-observed flag, which alone still drives severity; `metric_value` stays a float (the `isinstance` asserts demanded it). Acceptance met: overconfident fixture (PD 0.6/0.4 vs outcomes 53%/47%, exactly 100/100) → slope **0.296 < 1 flagged with intercept −0.000 while mean-PD passes** (slope catches what mean-PD misses, "MISCALIBRATED" correctly absent); small-event fixture (3/17) → suppressed with the floor reason; legacy fragments intact. **Honest contradiction:** perfectly-separated pairs (0.01/0.99, 100/100) do *not* trip the quasi-separation guard — clipped Newton converges to a finite slope ≈3.86, so the harness flags "underconfident" (sensible, but not the nominal "not estimable" outcome); the |slope|>10 guard remains for genuinely divergent fits.

## Unfinished / follow-ups
`studio/monitor.py` untouched by scope decision — the monitor's own rescoring of later versions doesn't maturity-filter observed outcomes (its internal replay via `verify_training_run` does apply the declared filter); the `arrival > reference` branch is defensive (fixture uses recorded-arrival semantics, pending → NULL); the as-of reference is self-anchored to the snapshot edge, so re-filtering pre-filtered data with the window still declared re-anchors it (documented in the tests). No new deps; determinism kept (seeded, sorted, no wall-clock in findings).
