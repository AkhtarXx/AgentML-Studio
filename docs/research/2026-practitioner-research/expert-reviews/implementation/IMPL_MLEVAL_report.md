# Wave 0 ML-eval Batch — Implementation Report
**Agent:** ML-eval implementer · **Session:** ses_d9b2a3c9fffetvU0qZmjFo0nFm
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-mleval` · **Commit:** `07ef3a5` — *"Wave 0 ML-eval batch: SMOTE fix, PR-AUC, review-tier AUROC wiring, numeric sentinels, env stamping, holdout ledger, docs honesty"* (7 files, +824/−35). Worktree only; not pushed, not merged.
**Status:** ✅ COMPLETE — all 7 items addressed (item 7 honestly reported NOT APPLICABLE), tested, committed

---

## Test runs (`python -m pytest -q`, the repo's documented command)
- **Before:** 1180 collected → **1168 passed + 12 skipped, 0 failed** (matches the README badge)
- **After:** 1198 collected → **1186 passed + 12 skipped, 0 failed** (+18 new tests, all passing)

## Item 1 — SMOTE recommendation removal (highest priority) ✅
- **File:** `libs/harness_core/sota_stats.py` (imbalance `recommended_action`, now line 843; was ~813 — minor drift).
- Removed "SMOTE inside CV folds"; replaced with: tune the decision threshold first; resampling is **not** recommended (no AUROC gain, calibration-intercept damage ≤ −4.5 at 1% prevalence; Elor 2022; van den Goorbergh 2022; Blagus & Lusa 2013 — the citation trio the repo's own round-7 research verified); if resampling is used anyway, validate calibration (Brier/slope/intercept) before AND after and treat resampled CV scores as optimistic. Kept stratified CV/class weights + PR-AUC/recall@precision/Brier guidance.
- **Tests:** `tests/test_wave0_mleval_screens.py::test_class_imbalance_finding_replaces_smote_with_threshold_and_calibration` (no "smote" anywhere in the finding text; threshold/calibration/optimistic present).
- **Notes:** No existing test asserted the old text (verified by grep). The old string also survives in two *frozen historical benchmark run records* (`benchmark/real_data/banking/results/fulldetails_bank.json`, `round5_runs.json`) — past-run outputs, not live guidance; left untouched deliberately.

## Item 2 — PR-AUC in `scores()` ✅
- **File:** `studio/trainer.py` `scores()` (now ~line 257–272; spec said 201–226).
- Added `pr_auc`: standard average precision — tie-aware stepwise precision sums over distinct descending score thresholds, pure numpy, deterministic. Prevalence already co-reported. New always-present `pr_auc_unstable` boolean when positives < 20.
- **⚠ Contradiction found (reported, not forced):** the spec said "apply the **existing** small-positive-count instability flag (n_pos < 20)". **No such flag exists anywhere in this codebase** (grepped `studio/`, `libs/` for `n_pos`/instability patterns). Implemented fresh, scoped to pr_auc, noted in the code comment.
- **Tests (4):** hand-computed AP with ties (0.25·0.5 + 0.5·⅔); sklearn `average_precision_score` cross-check on tied scores; **Saito & Rehmsmeier property** with *exactly* invariant AUROC (identical class-conditional score distributions at 1% vs 20% prevalence → AUC equal, PR-AUC 0.843 vs 0.933); 5%-positives fixture → `pr_auc` present + instability flag True.

## Item 3 — Review-tier AUROC: all offenders + trainer wiring ✅
- **Files:** `libs/harness_core/sota_stats.py` (collection at line 671, finding emission ~753–810; single-best logic was at 687 as specced), `studio/trainer.py` `leakage_exclusions` (~305–317).
- (a) The review tier now reports **every** band offender (each with its AUROC, `tier`, multiplicity ledger), and **fires independently of the critical tier** — required for "0.97 + 0.92 both appear". The old `[:5]` cap removed; `offender_count` added.
- (b) Trainer excludes review-tier offenders **by default**, extending the existing `confirmed_features` escape hatch exactly like the critical screen.
- **Clean control:** platform `Encoder(target, group="customer_id")` on a 4000-row noise fixture → no critical/review finding, no exclusions of `noise_id_te`/`noise_id_count` (entity-grouped OOF stays at chance). **No name-based `_te` exemption added** — that would let real leaks hide behind a name; the FP discipline is enforced by the regression test, per spec.
- **Acceptance:** 150-row fixture with AUROC 0.9688 (critical) + 0.9061 + 0.8832 (review) → both findings fire, both review offenders listed; trainer raises for `score_mid`/`score_mid2` unless confirmed; planted leak (`leak_hi`) still raises; clean control silent.
- **Pre-flight risk verified:** the roadmap fixture's `measurement` AUROC on the trainer-screened fit partition is **0.849** — just under the 0.85 review bar — so all existing trainer/notebook tests stayed green without edits. Also probed all 48 ablation clean controls: no new review behavior on cleans.

## Item 4 — Numeric sentinel screen ✅
- **File:** `libs/harness_core/sota_stats.py` — new section 9b (helper `_numeric_column_looks_continuous` at line 309; screen ~1100–1160; `core_stat_sentinel_numeric_columns` at 1131).
- WARNING severity; fires when a single non-null value exceeds 20% share in a numeric-dtype column that is **not** target/identifier/status-role, **and** the column is monetary-tagged or continuous-looking (fractional values or >5 distinct). Value and share named in the finding text. Exact zeros stay with `core_stat_zero_inflation`; share computed over non-null values (documented).
- **FP pre-flight:** ran the planned logic over all 48 ablation **clean** controls → 0 fires (the (f) clean control column is identifier-tagged via the "number" token, so role-excluded).
- **Tests (3):** price 40% `999.99` fires (value + 40.0% share named); non-monetary `utilization_pct` 40% `999.0` fires via continuous-looking; categorical status 90% one level, numeric status code, and clean continuous spread all silent.

## Item 5 — Dependency stamping + replay warning ✅
- **Files:** `studio/trainer.py` (`_DEPENDENCIES` + `_dependency_versions()` at 55–77; stamp in report at 522; verify comparison at 618–628).
- `importlib.metadata` over numpy/pandas/duckdb/scikit-learn/lightgbm — present ones only, sorted keys, local to the trainer (no datalake changes, per parallel-agent ownership).
- `verify_training_run` now **returns** a list of environment warnings (was `None`; every existing call site ignores the return — verified by grep). Mismatch → warning naming the dep and both versions; identical env → `[]`; pre-stamp reports → no warning. Score comparison made subset-compatible (every *recorded* metric must match exactly) so pre-pr_auc-era reports still verify — with a test proving a tampered recorded metric still fails.
- **Acceptance:** monkeypatched `_dependency_versions` → warning names `numpy` + the drifted version; identical env → no warning; existing verify tests green.
- **Flag for integrator:** `studio/cli.py` is outside this ownership, so the CLI `--verify-run` path doesn't yet print the returned warnings; monitor surfaces them as `verify_warnings`.

## Item 6 — Holdout-access metering ✅
- **Files:** NEW `studio/holdout_ledger.py`; `studio/trainer.py` (wiring at 491–506, 586–588); `studio/monitor.py` (lines 28, 75–84).
- SQLite table keyed by `manifest_hash`; `record_consultation(manifest_hash, reason)` / `consultation_count` / `consultation_reasons`; no timestamps, no randomness — same sequence ⇒ same counts. Reasons: `train_final_scoring`, `verify_replay`, `monitor_rescore`. `test_consultations: N` + reason breakdown on training and monitor reports. Caution **only** for repeated `train_final_scoring` > 1 (selection-after-score); verify/monitor consults never draw it. Monitor's internal replay passes `meter_replay=False` so monitor = exactly one consult. Default location follows the repo convention (`AGENTML_CONFIG_DIR` or `~/.agentml/holdout_ledger.sqlite`); explicit `holdout_ledger=` keeps tests hermetic.
- **Tests (3):** ledger unit test; **train→verify→monitor→verify → count 4** with reasons `{train_final_scoring: 1, verify_replay: 2, monitor_rescore: 1}`, reproduced exactly on a fresh-ledger replay; repeated-final-scoring caution (verify consults never trigger it).

## Item 7 — "~90 gates" docs fix ⚠ NOT APPLICABLE (honest report)
- **No such claim exists.** Exhaustive grep of `README.md`, `docs/**`, `services/README.md`, `studio/README.md`, `benchmark/README.md`, `studio/CONTRACTS.md` (and all file types for `~90`, `ninety`, `90+`, "N gates" totals) found **zero** gate-count claims to correct. Every "~90" hit is unrelated (90% failure-mode stats, HoloClean precision, HIPAA age 90+). No claim was invented. The worktree's HEAD commit is literally *"Fact-check all user-facing docs against the code"* — the claim was likely already fixed before this batch.
- **The item's "verified count" also contradicts the code:** measured **56 unique gate ids** (54 domain + 2 core `gen_gate_*`) and **56 `QualityGate(` catalog definitions** across `services/` — not "34 unique gate ids (112 catalog definitions)" as the review panel's fact-check stated. Neither number was written into the docs.

## Deviations & honesty notes
- `verify_training_run` return type changed `None → list[str]` (backward compatible; all call sites verified).
- "Existing small-positive-count instability flag" (item 2) and the "~90 gates" claim (item 7) did not exist as described — both reported rather than forced.
- Historical benchmark JSONs containing the old SMOTE text were left as frozen run records.
- **Every item was finished**; no existing test files needed any edits (the two review-tier behavior pins in `test_swarm_core.py` pass unchanged because their fixtures have no second band feature).
