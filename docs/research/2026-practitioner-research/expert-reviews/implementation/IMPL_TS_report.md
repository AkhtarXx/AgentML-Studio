# Wave 0 TS Batch — Implementation Report
**Agent:** Timeseries implementer · **Session:** ses_d9b2a3c9effepNuzFV4Tr8RSLY
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-ts` · **Commit:** `5afc38f` (no push, no merge, main checkout untouched)
**Status:** ✅ COMPLETE — all 5 items implemented, tested, committed

---

## Test-run summary

| Run | Scope | Result |
|---|---|---|
| **Before** (baseline) | 5 relevant files (`test_swarm_timeseries`, `test_additional_lab_workflows`, `test_swarm_supply_chain`, `test_sota_timeseries_supply_chain_30`, `test_real_world_behavior_matrix`) | **148 passed, 0 failed** |
| **After** (same 5 files + `test_end_to_end`) | + 16 new tests | **172 passed, 0 failed** |
| **Full suite** (`pytest -q`, repo-documented command) | entire repo | **1196 tests, 0 failures, 0 errors, 12 skipped** (all pre-existing optional-dependency skips: torch/bigquery/snowflake/databricks — verified unrelated) |

**16 new tests:** 8 appended to `tests/test_swarm_timeseries.py`, 8 in new `tests/test_wave0_ts_upgrades.py`. Only owned files touched (`git status` verified): `services/timeseries_harness/{harness,playbooks}.py`, `studio/forecast.py`, `services/supply_chain_harness/harness.py`, the two test files.

---

## ITEM 1 — CV fold-std as a decision metric ✅

**Files:** `studio/forecast.py` (a), `services/timeseries_harness/harness.py` (b, c)
- **(a)** `_errors()` now emits `"mae_std"` (per-horizon `pstdev` of absolute errors across rolling origins) next to `mae`/`rmse`, with a comment citing the M5 winner's rule. `verify_forecast` replays it bit-identically (canonical_json round-trip tested).
- **(b)** `_build_cv_plan` gains a `fold_std_selection_rule` key (→ TS_FINDING_07 metric_value), and the finding's recommended_action gains the mandate line quoting the winner verbatim: *"using mean(cvs, public score) and std(cvs, public score) (especially, focusing on std)"* and *"the more features, the bigger std of my cvs. So, i didn't choose any of my additional feature"*.
- **(c)** New `cv_fold_scores` metadata (model→fold list, lower=better; chosen model via `selected_model`, falling back to `forecast_model` when scored) emits **two findings**: `ts_finding_cv_fold_stability` (chosen model's relative fold-std > conservative 0.10 threshold; <5 folds framed *"selection stability (only N fold(s), fewer than 5 — warn, do not block)"*) and `ts_finding_cv_submission_drift` (chosen ≠ argmin, naming the better-CV model). Both texts say **"declared fold scores"**; type-guarded parsing, sorted iteration, no timestamps.

**Acceptance:** heterogeneous wave fixture → nonzero per-horizon std ✓; high-spread chosen model → stability warning ✓; chosen≠argmin → drift warning naming `seasonal_naive` ✓; existing TS tests green ✓.

## ITEM 2 — DLinear baseline ✅

**Files:** `studio/forecast.py`
- Pure-numpy `dlinear_predictions()` (~50 lines + `_centered_moving_average`): edge-padded centered-MA trend split, then the paper's `Linear_trend` + `Linear_seasonal` solved as one joint stacked least-squares system (min-norm via `lstsq`, deterministic). Lookback pinned at `2×season_steps` (`_DLINEAR_MIN_LOOKBACK_SEASONS=2`), honestly reduced on short histories and reported as `dlinear_lookback_steps` in the report. Degenerate histories (no supervised pair formable) fall back to flat trend + repeated last seasonal residual — never fabricating data. Wired as a `dlinear` row in `benchmark_forecast` (last in the methods tuple so classic methods keep selection tie-break priority). Naive Repeat already exists as `last_value` — not duplicated.

**Acceptance:** trend+seasonal fixture → DLinear MAE **0.754** < Repeat **2.111** ✓; deterministic-LCG random walk → Repeat **0.913** ≤ DLinear **1.042** (asserted with the Zeng et al. Exchange-Rate rationale as a test comment) ✓; `dlinear` row + lookback in output ✓.

## ITEM 3 — LLM-forecaster burden-of-proof gate ✅

**Files:** `services/timeseries_harness/playbooks.py`, `.../harness.py`
- New **TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF** (severity `warning`, hard pass/fail): reuses `_detect_fm_forecast_context()` with its existing key-type guards, fails citing Tan et al. NeurIPS 2024 (26 of 26 cases improved after removing the LLM, ~12,000× fewer parameters, ~1,400× faster training) unless `baseline_skill` (or `baseline_skill_evidence`) metadata declares ≥1 numeric measure; evidence is echoed verbatim on the pass branch. Classical forecasters exempt; the family is never banned; the existing pretraining-overlap warning finding is kept untouched.

**Acceptance:** `{"forecast_model": "chronos"}` → gate fails ✓; with `baseline_skill` → passes (echoes `mase_vs_seasonal_naive=0.9`) ✓; `lightgbm`/`ets`/`arima` pass ✓; `'gpg'` does not false-positive the `gpt` token and dict-valued metadata is skipped ✓; existing fm-overlap tests stay green ✓. **Note:** the base-contract assertions in `test_swarm_timeseries.py` (gate count `== 8`) were structurally pinned and are now `== 9` (2 lines updated, mirroring the Round-3 precedent that added gates 07/08).

## ITEM 4 — K&H refined intermittency + MAAPE ✅ (with one spec contradiction — see below)

**Files:** `services/timeseries_harness/harness.py`, `services/supply_chain_harness/harness.py`, `playbooks.py`
- **K&H:** TS_FINDING_01 keeps SBC primary and gains a second line + `kh_sba_recommended`/`kh_adi_limit`/`kh_rule` metric keys: *"use SBA whenever CV² > 2 − (3/2)×ADI"* (the diagonal crosses the ADI axis at 4/3). Disagreement (the 1.32–4/3 band) is called out explicitly; nothing is reclassified. Supply-chain `_demand_pattern_stats` gains the same additive `kh_sba_recommended`; SC finding 14 interpretation mentions the rule.
- **MAAPE:** `_maape()` (Kim & Kim 2016, `mean(arctan(|e|/y|))`, bounded [0, π/2], zero-division-proof with the 0/0→0 convention) added to gate-04's runtime details, gate-04 playbook remediation, and TS_FINDING_01's intermittent action; **computed** where forecasts exist — `croston_sba_maape` scores the strictly-causal per-period Croston fitted path (`_croston_fitted_series`) against the zero-inflated series in `_demand_pattern_stats`.

**Acceptance:** band fixture (ADI=1.3261, CV²=0.0001) → both labels, SBC Intermittent + K&H "SBA not required" ✓; MAAPE finite on zeros-containing fixtures (no inf) ✓; SPARE_VALVE_77 stays Intermittent (ADI=4.0, CV²=0.375, K&H recommended — additive only) ✓; all existing intermittency tests green without text edits ✓.

## ITEM 5 — Objective↔metric compatibility ✅

**Files:** `services/timeseries_harness/harness.py`
- New finding `ts_finding_objective_metric_misalignment` (warning) comparing declared `objective`/`train_loss`/`training_objective`/`loss` vs `metric`/`eval_metric`: MSE-family objective + quantile-family eval → the exact required text *"loss-metric misalignment: quantile evaluation requires a quantile-consistent training objective"* + Gneiting (2011) citation. Tweedie↔RMSSE/MASE/WSPL never flagged (M5-winner practice); quantile/pinball objectives compatible. Emitted as a finding so **gate-07 and its tests are untouched**.

**Acceptance:** mse+pinball → warning ✓; tweedie+rmsse (and tweedie+wspl/mase, pinball+wis, mse+rmse) → silent ✓; gate-07 tests unchanged and green ✓.

---

## Line-number drift vs the spec

| Landmark | Spec | Now |
|---|---|---|
| `_build_cv_plan` (4-origin purge/embargo plan) | ~1387–1399 | def at **1418**, dict 1426–1448 |
| Gate-07 details citing "7.5%" | ~2648 | **2814 / 2832** |
| TS_FINDING_07 action citing "7.5%" | ~3445 | **3711** |
| TS_FINDING_01 SBC cutoffs (ADI 1.32 / CV² 0.49, still hardcoded) | ~2966–2993 | **~3209–3236** (K&H verdict at 3236) |
| `forecast.py` `last_value` | ~29 | `baseline_predictions` at **33** |
| `croston_sba` | ~535–536 | **592** (K&H at 597) |
| New: gate 09 runtime / findings | — | **2982–3034 / 3790, 3829, 3867** |

## Contradictions & honest deviations

1. **Item-4 acceptance example is arithmetically inconsistent with its own quoted rule.** The spec expected (ADI=1.36, CV²=0.30) → "K&H: SBA **not required**", but the primary source (Kostencko & Hyndman 2006, robjhyndman.com/papers/idcat.pdf: *"use SBA whenever v > 2 − (3/2)p"*) puts that point **above** the diagonal (0.30 > 2−1.5×1.36 = −0.04) and **beyond the 4/3 limit** (1.36 > 1.3333), where K&H prefer SBA unconditionally — verified against the paper. The true rule was implemented; the genuine "not required" disagreement band (1.32 ≤ ADI < 4/3 with CV² ≤ 2−1.5·ADI) is covered by a dedicated test at (1.3261, 0.0001), and the spec's exact point is tested with both labels reported and the honest K&H verdict ("SBA is recommended"), with the discrepancy documented in the test docstring.
2. **Gate-count assertion updates** (8→9, 2 lines in the base-contract test) were unavoidable for ITEM 3; this is a structural pin, not exact text.
3. Minor: the README badge ("1,180 collected") is now stale (1196); README isn't in this agent's ownership and was left untouched.

## Unfinished items

None — all five items implemented, tested, and committed.
