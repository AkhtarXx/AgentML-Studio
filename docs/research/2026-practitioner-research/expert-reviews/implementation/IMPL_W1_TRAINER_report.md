# Wave 1 Trainer Gates Batch — Implementation Report
**Agent:** Trainer-gates implementer · **Session:** ses_d9ad150bcffeuUSXdbRwnth4Cz
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-w1-trainer` · **Commit:** `ebd67d7`, working tree clean. No push, no merge.
**Status:** ✅ COMPLETE — all 4 items done, measured

---

## Counts (full suite, XML-parsed)
Before **1223 passed / 12 skipped / 0 failures** (1235 collected) → after **1249 passed / 12 skipped / 0 failures** (1261 collected). Net **+26 tests** (10 in `tests/test_wave1_te_fingerprint.py`, 16 in `tests/test_wave1_trainer_gates.py`), zero regressions.

## Item 1 — Adversarial validation wired into the trainer ✅
**Files:** `studio/trainer.py` (`_adversarial_validation`, `_stride_sample`, threshold constants, report key `adversarial_validation`, entity-shift warning), `tests/test_wave1_trainer_gates.py` (6 tests).
- **Acceptance — all met, measured:** Numerai-style shifted fixture → AUC **0.866** ≥ 0.8 with `era_score` the top feature; in-distribution → **0.47**, silent; clean temporal split (real covariate drift) → "expected temporal drift" framing, **not in warnings**, no exception; clean controls → **0% above the entity bar**; deterministic (block-equality test).
- **Threshold resolution (empirical):** 48 clean controls through the same seeded splits the trainer builds: AUC **0.32–0.60, median 0.47, 48/48 silent**. Note bar kept at **0.7** (shift.py's own convention; measured margin 0.10); entity bar **0.95** (IEEE-CIS near-1; margin 0.35). The panel's ~0.8 sits inside the drift band and would only thin informational notes — reasoning documented at the constants.
- **Drift vs spec:** the split-axis time column is excluded from the screen (`compare(ignore=...)`) — on a temporal split it separates train/test *by construction* (AUC≈1 definitionally), which would misroute every temporal split into the entity tier. Without this, interpretation (a) could never occur.
- **Honest note:** the entity-shift interpretation surfaces one advisory warnings string (leak suspects named); it never raises. Without pandas/scipy/sklearn the screen degrades to `unavailable`, silent (tested).

## Item 2 — TE fingerprint gate ✅
**Files:** `libs/harness_core/sota_stats.py` (shared rule `detect_in_loop_target_encodings` + critical finding `core_stat_target_leakage_te_fingerprint`), `studio/trainer.py` (`leakage_exclusions` branch + `_train_partition_te_exclusions`), 10 screen tests + 3 trainer tests.
- **Acceptance — all met:** planted global in-loop `merchant_te` (rare ~4-row categories) → fires (match_share 1.0, critical) + auto-excluded unless `confirmed_features`; the same information from studio's **Encoder → SILENT** at both screen and trainer level (regression tests); ablation type (e) still fires (test + corpus 6/6); clean controls 0% FPR (**0/96 pre-existing variants measured directly; 0/54 in the suite**).
- **Value signature, not names:** innocently-named column carrying the encoding fires; `_te`-suffixed noise stays silent (both tested).
- **Honest scoping:** each consumer computes level means on the partition it screens. The trainer screens the manifest **train partition** (fit + inner validation — exactly the rows whose labels a global encoding bakes into the inner CV); the sealed test partition is never consulted. A TE computed over the *full* snapshot is caught exactly by the dataset-level harness screen and only approximately by the trainer's AUROC tiers (measured r 0.39–0.53, review band on 3/6 seeds) — documented in the helper docstring, not hidden.

## Item 3 — Resampling provenance gate ✅
**Files:** `studio/trainer.py` (action tokens + `_resampling_lineage_actions`, `lineage=` param, `ResamplingCalibrationAB` evidence model, gate warning, report block `resampling_provenance`, and `calibration_slope`/`calibration_intercept` added to `scores()`), 7 tests.
- **Acceptance — all met:** resampling lineage + no evidence → warning fires (names actions, JAMIA evidence, required config field); evidence attached → silent; **class-weights-only → silent, never flagged** (also `sample_rows` subsampling deliberately unmatched); deterministic.
- **Drift vs spec:** the trainer requires the A/B evidence *attached* rather than computing both arms inline; `scores()` now reports Brier + Cox slope/intercept per arm so the replayable trainer produces both arms. Evidence is pydantic-validated (round-trip + incomplete-arm rejection tested).
- **Unfinished (outside ownership):** `mcp_server`/`cli` don't yet thread lineage into `train_baseline` (files excluded from this ownership) — the gate is API-complete via the new `lineage=` parameter and inert for existing callers (no behavior change).

## Item 4 — 9th planted-flaw type ✅
**Files:** `tests/test_harness_ablation.py` (planter, `FLAW_TYPES`/labels/catchers/thresholds, prose), regenerated `benchmark/ablation_report.md` + `benchmark/results/ablation.json`.
- **Measured, nothing loosened:** planted **6/6 recalled** (fingerprint on all 6; the review tier additionally on seeds 20263/20265/20266), clean **6/6 silent**, OFF **0/6**. Full corpus is now 54 flawed + 54 clean: **ON 100.0% recall, 0.0% FPR (0/54), OFF 16.7%, delta +83.33pp** (floor +50pp), sensitivity arm 61.1% (33/54 — the fingerprint adds exactly the 6 type-(i) catches to the core-screen arm). Clean control = out-of-fold per-merchant means (the Encoder's construction), the honest mirror of the planted global means.

## Cross-cutting
- No new dependencies; stdlib/numpy plus the existing optional pandas/scipy/sklearn extras. `shift.py` imported and called only via its public `compare()`; `datalake`/`mcp_server`/`cli`/`forecast`/`timeseries` untouched; `monitor.py` needed no change.
- Artifact parity re-verified after the final regeneration (`test_benchmark_artifacts_match_fresh_run` green).
- Honest limitations recorded in-code: fingerprint source cap 500 levels and ≥95% match bar (encodings corrupted beyond 5% of rows fall to the AUROC backstop); bare `resampl` action ids deliberately unmatched (time-grid resampling is not class rebalancing).
