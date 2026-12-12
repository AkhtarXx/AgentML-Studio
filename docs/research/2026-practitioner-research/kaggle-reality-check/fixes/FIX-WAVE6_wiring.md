# Fix Wave 6 — WIRING Batch Report (the R12 §4 single prescribed fix)
**Agent:** FIX-9 implementer (subagent) · **Worktree:** `fix6-wiring` · **Base:** merged main `3154ece` (1702 = 1690 passed + 12 skipped, 0 failed — re-measured by this batch's own before-run, XML below).
**Status:** ✅ COMPLETE — 1702 → **1711 collected = 1699 passed + 12 skipped, 0 failed** (full-suite XML `after.xml`; before-run re-measured the base at 1702 = 1690 passed + 12 skipped, 0 failed in 761.16 s; after-run 702.55 s; one wave-4 exit pin re-baselined in-commit, disclosed below).

**Scope (per R12's ownership rules):** `studio/trainer.py` (the wiring + the channel feed — the manifest's test-side schema is known in `train_baseline` itself, so no CLI/datalake seam was needed), `tests/test_fix_wave6_wiring.py` (new, 9 tests), `tests/test_fix_wave4.py` (one exit pin re-baselined — R12 §4's own predicted fallout, "wave-2/3/4 exit tests must be re-baselined in the same commit (the R11 §4.2 precedent)"). **No `studio/notebook.py` change was needed:** `check` derives `blocked` from the shared `leakage_exclusions`, so the four new branches flip the check-block side automatically (R12's prescription (2) is achieved in the one shared function — the prescription's "if needed" clause resolved to "not needed"). No cli.py/datalake.py touch (see Deviation 1).

## The fix (R12 §4's prescription, the KC1-wave-1 precedent)

1. **Four exclude-unless-confirmed branches in `leakage_exclusions`** (`studio/trainer.py`, extending the wave-1 AUROC if/elif chain, inserted before `return reasons`):
   - `core_stat_target_identity_datetime_leak` (wave 3, warning tier, KC7) — every offender's `column` (the suspect datetime), reason citing the identity.
   - `core_stat_target_identity_sum_leak` (wave 5, CRITICAL, KC9) — every identity member in `record["columns"]`; the reason states the target IS the exact sum.
   - `core_stat_target_leakage_multiclass_label_map` (wave 5, CRITICAL, KC11) — every offender `feature`.
   - `core_stat_train_only_columns` (wave 5, warning tier, KC11) — every `train_only_columns` entry.
   All four honour `confirmed` exactly like the AUROC tiers (prescription (4): the escape hatch covers the whole family, consistent with the wave-3 domain-rule escape).
2. **Check-block flip** (prescription (2)): automatic through the shared function — the Bike sum members, the Descript label map and the taxi datetimes now land in `check.blocked` → `ok=False` (the Higgs Weight wired behavior unchanged, re-pinned).
3. **The metadata channel fed** (prescription (3) / R12 W2f): `harness_payload` gains the documented `test_partition_columns` channel parameter (`OrchestrationRequest.metadata` → `profile.metadata["test_partition_columns"]` — the FIX-8 profiler docstring contract); `train_baseline` feeds it with `_partition_present_columns(test)` — the split's test side by value presence, computed from the RAW manifest membership (before maturity/rare-class filtering), sorted for byte-identical replay. The manifest is in hand at exactly one studio call site (`train_baseline` → `_domain_exclusions`), which is where R12 said to feed it; unfed callers (check, scarcity, direct harness calls) keep byte-identical pre-wave-6 payloads (pinned).

## Acceptance (R12's own scenarios), measured

| # | Scenario | Result |
|---|---|---|
| (a) | Bike-shaped: `train_baseline` with casual/registered REFUSES — `ValueError: training features are target, split keys or excluded by policy: … casual … registered …` + the confirmed_features hint; honest sealed RMSE restored (see numbers below); `confirmed_features=["casual","registered"]` keeps the operator's explicit choice trainable (the oracle measurably rides to ~0 — the pre-fix 0.000044 behavior, now opt-in); `check` blocks both members (blocked was `{}` pre-wave-6) | ✅ `test_bike_sum_identity_members_refused_at_intake`, `test_bike_honest_sealed_rmse_restored_and_override_trains` |
| (b) | Descript-shaped multiclass: refuses by name; honest inner logloss restored (see numbers); `check` blocks Descript | ✅ `test_descript_label_map_refused_at_intake`, `test_descript_oracle_inner_logloss_contrast_and_escape_hatch` |
| (c) | Higgs Weight wired behavior unchanged: `check` → `Weight` in blocked ("alone predicts the label (AUROC 0.0)"), `ok=False`, out of safe_features; trainer refuses it by name | ✅ `test_higgs_weight_wired_behavior_unchanged` |
| (d) | Datetime-identity (taxi): `dropoff_datetime` excluded at intake (refusal + `check.blocked`); confirmed override trains and replays | ✅ `test_datetime_identity_refused_blocked_and_confirmable` + the re-baselined wave-4 pin |
| (e) | The metadata channel: an SF-Crime-shaped manifest through the REAL CLI emits the train-only catch — ingest → `check` (exit 2, Descript in blocked) → `prep split` (time-ordered, test side = the Descript/Resolution-null rows) → `train` REFUSES naming Descript+Resolution (exit 1) — silent in every real flow pre-wave-6 (W2f); the confirmed config trains (exit 0, lightgbm selected); the honest config seals the prior-band logloss | ✅ `test_cli_train_flow_emits_the_train_only_catch` |
| (f) | All regression pins green: full suite **1711 = 1699 passed + 12 skipped, 0 failed** (before base re-measured 1702 = 1690 + 12, 0 failed) — GMSC/Santander/Higgs/Titanic/Otto/Ames pins included (R12's 24/24 table lives in the suite's own files; the targeted neighbors batch — wave1/3/4/5 + competition + notebook files, 148 tests — ran green after the one disclosed re-baseline, then the full suite confirmed) | ✅ XML below |

## Measured numbers (fixture scale)

- (a) Bike (n=120, same split as the pin): honest sealed RMSE **60.307880** (pool correctly ships the naive constant — the honest features carry nothing) vs confirmed-override sealed RMSE **0.000063** (linear_cv rides the exact identity). The refusal makes the honest band the ONLY default path; the override reproduces the R12 W1 measured seal (0.000044 on the real mirror) as the operator's explicit opt-in.
- (b) SF-Crime shape (n=600, R12's own measured scale caveat honored — at 60 rows LightGBM's min_data_in_leaf makes no splits and the oracle cannot ride): honest inner logloss **1.80471** vs oracle inner logloss **0.01714** — the R12 W2 contrast (2.20349 vs 0.02505) reproduced at fixture scale, a ~105× gap. Sealed: honest **1.61972** (the ln 5 ≈ 1.609 prior band) vs oracle **0.00018**.

## Pins & re-baselines (disclosed)

- **`tests/test_fix_wave4.py::test_check_other_findings_do_not_flip_ok_after_the_wiring` → `test_check_datetime_identity_joins_blocked_after_wave6_wiring`** — the ONE existing pin R12's expected fallout hit: it asserted the taxi datetime finding stays findings-only (`ok=True`, `blocked={}`). Wave 6 supersedes that scoping (the identity family joins the wired AUROC/null-share exits). Re-pinned to the new contract with the raw-value-identity scale effect documented in the docstring (both datetimes carry raw-value identities at n=40 — 53·i stays under the mod-2700 wrap — while the n=80 mod-wrapped regime pins the KC7 pair-difference shape in the wave-6 file). No other existing test changed.
- **New file `tests/test_fix_wave6_wiring.py` (9 tests):** the (a)–(e) pins + the channel unit contract (`_partition_present_columns` presence semantics; fed-fires/unfed-silent; the confirmed lift) + the channel determinism (double-call equality; every train run ends in `verify_training_run` replay).

## Deviations

1. **No cli.py/datalake.py seam.** The tasking allowed a CLI/lake touch "only if unavoidable" for the channel feed. It is not needed: `train_baseline` is the one studio caller holding both the manifest and the rows, so the feed lives entirely in trainer.py. This covers every real manifest flow (CLI `train`, MCP `train_model`, notebook `fit`, workflow runs) through the single seam. `check` never sees the channel because no check flow declares a test partition (its data is unsplit caller data) — the train-only screen stays silent there BY DESIGN, matching the screen's presence-based contract.
2. **The confirmed-override sealed score is not a contrast on the (e) fixture** (documented in-test): the train-only oracle column is null on the whole test side, so the override's sealed score cannot ride there — the honest/oracle contrast lives at the inner level, pinned in the Descript contrast test. This is the train-only shape's own lesson (a column that cannot exist at prediction time cannot help the sealed score either).
3. **The Bike honest feature set drops weather/humidity** (kept in the fixture): the fixture's `datetime` column routes to the TIMESERIES harness, whose PRE-EXISTING unlagged-exogenous domain rule blocks exactly those two — orthogonal to wave 6, and the refusal/override pins only need the identity members.

## Determinism

- Every new trainer test ends in `verify_training_run` replay (byte-identical refit + re-score), the house contract.
- `_partition_present_columns` is sorted and double-run-pinned; the channel value is derived from raw manifest membership, so maturity/rare-class filtering cannot perturb it.
- The channel key rides `OrchestrationRequest.metadata` only; the router never reads `profile.metadata` (verified), so `industry` routing and every unfed payload stay byte-identical.
- Before/after full-suite XMLs: `%TEMP%\opencode\fix6\before.xml` (1702/0/12) and `%TEMP%\opencode\fix6\after.xml`.
