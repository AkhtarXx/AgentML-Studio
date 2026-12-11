# R7 — Independent Implementation Review (Wave 0 batches)

**Reviewer:** independent senior code reviewer (did not author any reviewed code)
**Date:** 2026-12-11
**Scope:** the three Wave 0 implementation commits, audited against `99_CONSENSUS_SLATE.md` §1 (Wave 0) and the three implementer reports.

| Worktree | Commit | Batch |
|---|---|---|
| `…\worktree\e8bf76\impl-mleval` | `07ef3a5` | ML-eval: SMOTE fix, PR-AUC, review-tier AUROC wiring, numeric sentinels, env stamping, holdout ledger |
| `…\worktree\e8bf76\impl-ts` | `5afc38f` | Timeseries: CV fold-std, DLinear baseline, TS_GATE_09, K&H+MAAPE, objective↔metric |
| `…\worktree\e8bf76\impl-lake` | `21111b0` | Lake/security: SSRF IP pinning, verify_report version param, run cards, deps fingerprint |

---

## 1. Executive summary

**VERDICT: MERGE READY WITH NOTES.**

All three commits stay inside their declared file ownership, are pairwise disjoint, implement the slate's Wave 0 items with real (non-vacuous) tests, and keep the platform's determinism contract (no wall-clock, no unseeded randomness, sorted output, no `*_at` keys in new artifacts). I ran every full suite myself and all three are green. To de-risk the cross-batch semantics I built a **simulated merged tree** in a temp directory (mleval checkout + the other two batches' disjoint changed files overlaid; no worktree file was touched) and ran the **full suite there too: 1235 collected, 1223 passed, 12 skipped, 0 failed**. The three commits can merge in any order.

The notes that keep this from an unqualified "merge ready":

1. **A pre-existing, reproducible `verify_data_integrity` false positive** on pristine `sentinel_to_null` applies (claim B.3 — confirmed) plus a second latent bug I found independently (silent sentinel no-op after CSV round-trip typing). Neither was introduced by these commits; both need an executor-side follow-up.
2. **Slate item 0.7 is half-delivered**: SSRF IP pinning is done and well tested; "publish the threat model" was not (no threat-model document exists anywhere).
3. **One implementer honesty claim is overstated** (B.5: "no n_pos<20 flag exists anywhere in this codebase" — one does exist in the healthcare harness, outside the grepped paths), and **one spec acceptance example was wrong and was correctly overridden** (B.1: the K&H point (1.36, 0.30) — the implementer's adjudication against the primary source is right).
4. Documentation/CLI follow-ups listed in §5 (README badge, CLI verify warnings, frozen benchmark JSONs).

---

## 2. Per-worktree audit

### 2.1 impl-mleval — `07ef3a5` (7 files, +824/−35)

**Scope check — PASS.** `git diff 07ef3a5^ 07ef3a5 --name-only`: `libs/harness_core/sota_stats.py`, `studio/trainer.py`, `studio/monitor.py`, new `studio/holdout_ledger.py`, new `tests/test_wave0_{holdout_ledger,mleval_screens,trainer_eval}.py`. All within the declared ownership; no foreign files.

**Item 0.1 SMOTE recommendation removal — PASS.**
`sota_stats.py` imbalance `recommended_action` now reads "resampling is NOT recommended — … (intercept <= -4.5 at 1% prevalence; Elor 2022; van den Goorbergh 2022; Blagus & Lusa 2013)… validate calibration (Brier/slope/intercept) before AND after and treat resampled CV scores as optimistic."
Test: `tests/test_wave0_mleval_screens.py::test_class_imbalance_finding_replaces_smote_with_threshold_and_calibration` asserts `"smote" not in text`, and that threshold/calibration/optimistic/PR-AUC guidance is present.
Verified no base test pinned the old text: `git grep -i smote 07ef3a5^ -- tests` → 0 hits. The old string survives in exactly the two frozen benchmark records the report named (`git grep -l -i smote 07ef3a5 -- benchmark` → `fulldetails_bank.json`, `round5_runs.json`).

**Item 0.2 PR-AUC in `scores()` — PASS.**
`trainer.scores()` computes tie-aware average precision (stepwise precision at distinct descending score thresholds, `np.diff` of recalls × precisions) plus an always-present `pr_auc_unstable = n_pos < 20` flag; prevalence already co-reported.
Tests (all run, green): `test_scores_pr_auc_is_standard_average_precision` (hand-computed `0.5*0.5 + 0.5*(2/3)` with ties — I re-derived the arithmetic myself, it is correct); `test_scores_pr_auc_matches_scikit_learn_average_precision` (sklearn cross-check, rel 1e-9, seeded rng(3)); `test_pr_auc_separates_prevalence_where_auc_does_not` (the Saito & Rehmsmeier property: identical class-conditional scores at 1% vs 20% prevalence → equal AUC, `|Δpr_auc| > 0.05`); `test_scores_report_pr_auc_with_prevalence_on_imbalanced_fixture` (5% positives → flag True; 20 positives → False).

**Item 0.8 Review-tier AUROC: all offenders + trainer wiring — PASS.**
Diff evidence: the `[:5]` cap is gone, `offender_count` added, and the old `if not leaking and best is not None` gate (review tier only fired when the critical tier was silent) is replaced with unconditional `review_offenders.extend(reviewing)` — the "0.92 hides behind a 0.97" hole is closed. `trainer.leakage_exclusions` now excludes each review-band offender by name unless `confirmed_features` — same escape hatch as the critical screen.
Tests: `test_review_tier_reports_every_offender_alongside_the_critical_screen` (fixture AUROCs 0.9688 critical + 0.9061/0.8832 review; asserts BOTH findings fire, both review offenders listed each with `tier`/`features_screened`); `test_review_tier_without_critical_still_lists_all_band_features`; `test_trainer_excludes_review_tier_features_unless_confirmed` (planted leak raises; `score_mid`/`score_mid2` each excluded by default; confirmed escape hatch trains and reports `auc`+`pr_auc`); `test_review_tier_stays_silent_on_platform_oof_target_encoding` (4000-row `Encoder(target, group="customer_id")` noise control: no critical/review finding, no exclusion of `noise_id_te`/`noise_id_count`/`customer_id`).

**Item 0.3 Numeric sentinel screen — PASS.**
New screen `core_stat_sentinel_numeric_columns` (section 9b): fires on a single non-null value > 20% share in a numeric, non-target, non-identifier/status column that is monetary-tagged or continuous-looking (fractional values or >5 distinct); exact zeros excluded; share computed over non-nulls; deterministic dominant-value tie-break `(count, repr(value))`; severity `warning`.
Tests: 999.99@40% fires with value and share named in the interpretation; non-monetary `utilization_pct` 999.0 fires via continuous-looking; 90%-one-level string category, numeric status code, and clean spread all silent.

**Item 0.4 Env stamping + replay warning — PASS.**
`_DEPENDENCIES = ("duckdb","lightgbm","numpy","pandas","scikit-learn")`; `_dependency_versions()` via `importlib.metadata`, present-ones-only, sorted keys; stamped as `report["dependencies"]`. `verify_training_run` now returns `list[str]` and warns on any add/remove/version change; score comparison made subset-compatible ("every RECORDED metric must match") while `test_verify_accepts_pre_stamp_reports_and_still_catches_tampering` proves a tampered recorded `brier` still raises. Drift test monkeypatches `_dependency_versions` and asserts the warning names `numpy` and both versions.
Backward-compat claim verified by grep: all 6 pre-existing call sites (`benchmark/run_roadmap_smoke.py:31`, `studio/cli.py:689`, `studio/workflow.py:133,189`, `benchmark/kaggle/ncaa_replay.py:71`, `tabular_portfolio.py:85`) call it in statement position and discard the return.

**Item 0.5 Holdout ledger — PASS.**
New `studio/holdout_ledger.py`: sqlite table `(manifest_hash, reason)` — no timestamps, no randomness; same sequence ⇒ same counts. `train_baseline` records `train_final_scoring`; `verify_training_run` records `verify_replay` (default `meter_replay=True`); `monitor_model` passes `meter_replay=False` and records `monitor_rescore` (monitor = exactly one consult). Caution only for repeated `train_final_scoring > 1`.
Tests: `test_ledger_counts_consultations_with_reason_tags`; `test_train_verify_monitor_verify_sequence_is_metered_and_replays` (count 4, reasons `{train_final_scoring:1, verify_replay:2, monitor_rescore:1}`, **reproduced exactly on a fresh ledger**); `test_repeated_final_scoring_of_one_manifest_draws_the_caution` (verify consults never trigger it).
Hermeticity verified: `tests/conftest.py:6-8` is a function-scoped autouse fixture redirecting `AGENTML_CONFIG_DIR` to a per-test temp dir — the ledger never touches the developer's real `~/.agentml`, and counts cannot leak across tests or runs.

**Item 0.14 "~90 gates" docs fix — PASS (honest N/A).** See claim B.2 below: the target claim does not exist; nothing to fix; no count was invented.

### 2.2 impl-ts — `5afc38f` (6 files, +1223/−23)

**Scope check — PASS with one disclosed deviation.** Files: `services/timeseries_harness/{harness,playbooks}.py`, `services/supply_chain_harness/harness.py`, `studio/forecast.py`, new `tests/test_wave0_ts_upgrades.py`, and **modified existing `tests/test_swarm_timeseries.py`** (+356 lines). The modification is disclosed in the report: 2 lines of the base-contract pin `len(payload.quality_gates) == 8 → == 9` (unavoidable when adding gate 09), plus 8 new tests. `git grep` confirms no other test pins the TS gate count. Ownership grants "ts owns timeseries_harness/supply_chain_harness/forecast.py + tests" — this is the TS test file; acceptable, disclosed.

**Item 0.10 CV fold-std — PASS.**
(a) `_errors()` emits per-horizon `mae_std` (pstdev across rolling origins) next to mae/rmse; `verify_forecast` replays it (tested). (b) `_build_cv_plan` gains `fold_std_selection_rule`; TS_FINDING_07's action quotes the M5 winner verbatim. (c) `cv_fold_scores` metadata → two findings: `ts_finding_cv_fold_stability` (relative fold-std > 0.10; <5 folds framed "selection stability (only N fold(s), fewer than 5 — warn, do not block)"; "declared fold scores" language; type-guarded parsing) and `ts_finding_cv_submission_drift` (chosen ≠ argmin, deterministic tie-break `min(key=(mean, name))`).
Tests: `test_benchmark_reports_nonzero_per_horizon_std_on_heterogeneous_origins` (nonzero std on heterogeneous origins, zero for an exact method, `verify_forecast` round-trip); `test_wave0_cv_plan_finding_carries_fold_std_mandate`; `test_wave0_high_spread_chosen_model_gets_stability_warning` (with a low-spread negative control); `test_wave0_chosen_model_not_cv_argmin_gets_drift_warning` (names `seasonal_naive`; negative control + 3 malformed-payload silence cases).

**Item 0.12 DLinear baseline — PASS.**
`dlinear_predictions()`: pure-numpy centered-MA trend split + the paper's `Linear_trend`+`Linear_seasonal` solved as one joint stacked least-squares (`lstsq`, deterministic); lookback pinned `2×season_steps`, honestly reduced on short histories and reported as `dlinear_lookback_steps`; degenerate histories fall back to flat trend + repeated seasonal residual (never fabricates). Wired last in the methods tuple so classic methods keep selection tie-break priority. Naive Repeat = existing `last_value`, not duplicated (matches the slate's own note).
Tests: `test_dlinear_is_a_benchmark_row_with_reported_lookback` (lookback 8, then 4 on a one-season history); `test_dlinear_beats_naive_repeat_on_trend_and_season` (DLinear < Repeat asserted); `test_naive_repeat_stays_competitive_on_a_random_walk` (Repeat ≤ DLinear on a deterministic-LCG walk, seed 42 — no unseeded randomness); `test_dlinear_predictions_degenerate_history_never_fabricates`.

**Item 0.11 LLM burden-of-proof gate — PASS.**
New `TS_GATE_09_LLM_FORECASTER_BURDEN_OF_PROOF` (severity `warning`, hard pass/fail) reuses the existing `_detect_fm_forecast_context()` with its key-type guards; fails citing Tan et al. NeurIPS 2024 (26/26, ~12,000× fewer parameters, ~1,400× faster) unless `baseline_skill`/`baseline_skill_evidence` declares ≥1 numeric measure (echoed verbatim, e.g. `mase_vs_seasonal_naive=0.9`); classical forecasters exempt; family never banned; the pretraining-overlap finding untouched. Typed remediation shipped in `playbooks.py`.
Tests: `test_wave0_llm_forecaster_burden_of_proof_gate` — chronos fails; chronos+evidence passes; lightgbm/ets/arima pass; `'gpg'` does not false-positive `'gpt'`, dict-valued metadata skipped; library remediation text asserted; the fm-overlap finding still fires independently.

**Item 0.9 K&H refined rule + MAAPE — PASS (acceptance example corrected — see B.1).**
`kh_sba_recommended = cv2 > 2 − 1.5·adi` added additively to TS_FINDING_01 and to supply-chain `_demand_pattern_stats`, with `kh_rule`/`kh_adi_limit`/`kh_sba_recommended` metric keys; the SBC quadrant is never reclassified; `labels_disagree` marks only the genuine band. MAAPE (Kim & Kim 2016, `mean(arctan(|e|/|y|))`, bounded [0, π/2], 0/0→0) added to gate-04 runtime details, gate-04 playbook remediation, and TS_FINDING_01's action; `croston_sba_maape` scores the strictly-causal `_croston_fitted_series`.
Tests: `test_wave0_kh_refined_intermittency_reported_alongside_sbc` (dedicated band fixture ADI=1.3261, CV²=0.0001 → SBC Intermittent + K&H "SBA is not required" + `labels_disagree`); `test_wave0_kh_rule_at_adi_136_cv2_030_reports_both_labels` (the spec's exact point, honest verdict "SBA is recommended", discrepancy documented in the docstring); `test_wave0_kh_labels_do_not_flip_existing_fixture` (SPARE_VALVE_77 stays Intermittent, ADI 4.0, K&H True; smooth panel K&H False); `test_maape_is_zero_division_proof_and_bounded`; `test_croston_fitted_series_is_strictly_causal` (fitted[0]==0.0, fitted[2]==2.5); supply-chain side in `test_wave0_ts_upgrades.py` (`test_demand_pattern_stats_reports_kh_alongside_sbc`, incl. the (1.3261, 0.0001) band and no-demand edge).

**Item 0.13 Objective↔metric compatibility — PASS.**
New finding `ts_finding_objective_metric_misalignment` (warning): point-family objective (MSE/MAE/L1/L2/huber…) × quantile-family eval (pinball/WIS/Winkler…) → the exact required text "loss-metric misalignment: quantile evaluation requires a quantile-consistent training objective" + Gneiting (2011). Compatible pairs never flagged.
Tests: `test_wave0_objective_metric_misalignment_warning` — mse+pinball fires; tweedie↔rmsse/wspl/mase, pinball↔wis, quantile↔pinball, mse↔rmse, lightgbm_tweedie↔rmsse all silent; missing declarations silent; **gate-07 and its tests untouched** (test asserts TS_GATE_07 passes on the fixture).

### 2.3 impl-lake — `21111b0` (6 files, +1228/−13)

**Scope check — PASS.** `studio/datalake.py`, `studio/mcp_server.py`, `studio/cli.py`, new `studio/run_card.py`, new `tests/test_wave0_{lake,verify_runcard}.py`. cli.py changes are strictly the `verify --version` pass-through and the new `runcard` subcommand (+docstring header). `verification.py` was deliberately NOT touched (disclosed; adding a dead schema field would advertise POST /verify behavior that doesn't exist — correct call).

**Item 0.7a SSRF IP pinning — PASS.**
`_pinned_dns()` contextmanager: the first resolution of a host inside the download window (the `check_public_url` validation call) is recorded; later resolutions of the same host are served the validated ADDRESSES with the caller's port (validation resolves portless — port 0 — so served sockaddrs are rewritten); other hosts fall through to the real resolver; the real resolver is always restored, including on exceptions. `register_url` wraps the download: `with _pinned_dns(): tabular_io.download(url, str(local_path), …)` — call shape preserved for the byte-pinned security suite (claim B.4 confirmed). Redirect hops keep per-hop re-validation (existing wiring).
Tests (5, all green): `test_dns_rebinding_connects_only_to_the_validated_ip` — resolver answers public on the validation query and private afterwards; patched `HTTPConnection.connect` resolves-then-refuses; asserts the resolver was consulted **exactly once** and every connect target was the validated public IP; plus pin/restore, per-hop revalidation + private-target refusal, restore-on-exception, unrelated-host fallthrough. The process-global scope of the patch is honestly documented in the docstring.

**Item 0.6 verify_report version parameter — PASS WITH NOTES.**
`StudioTools.verify_report(name, claims, version=None)` threads `version` into `run_harness(name, version=…)` and `get_rows(name, version)` — both already supported `version` (verified: `datalake.py:1003-1006`, `:1464`); MCP schema advertises optional `version` with `required` still `["name","claims"]`; `_tool_verify_report` maps `ValueError`→`ToolArgumentError` (-32602); CLI gains `verify --version N`.
Tests (4, all green): v3's `row_count=6` verified while the lake is at v4; `row_count=11` **rejected** against v3 (proof v3's rows were the target); no-version and `version=None` byte-equal to the old latest-version behavior; the pinned version's run is the save-seeded, engine-fingerprint-verified cache row; unknown version → argument error.
**Note:** "hash verification still applies" was implemented as the engine-fingerprint gate on the versioned runs-cache load. A live content-hash check on row loads was correctly NOT added — it would false-positive on every applied version (see B.3); the honest fix is executor-side. The report discloses this rather than papering over it.

**Item 0.15 Run cards — PASS.**
New `studio/run_card.py`; `_store_version` writes `runcard_v<N>.json/.md` sidecars after commit (wrapped in try/except — card failure can never fail the save); `append_lineage` refreshes the latest version's card when an allowed+hashed lineage entry lands (fixing the executor's save-before-lineage ordering); `studio runcard NAME [--version N]` re-prints the markdown so stdout == sidecar bytes.
Determinism verified in code and tests: sorted gate ids, severity-ranked findings with stable enumerate tie-break, lineage-order actions scoped to the version's producing entry (same (N−1)-th-allowed-entry mapping `verify_data_integrity` uses), canonical-JSON params, **no timestamps** (`test_run_cards_carry_no_timestamps` recursively asserts no `*_at` keys; docstring pins the contract). `drift_vs_previous` is honestly the producing entry's recorded `gate_diff`/`findings_diff` — the lake stores no data-level compare artifact, and the card says so instead of fabricating one. Missing/stale cached run → honest note, empty sections.
Tests (8, all green): sidecars per save with gates **verified equal to the sqlite-cached run's** pass/fail ids for that version; blocked attempts stay in action history without shifting the producing mapping; byte-identical regeneration including after the lake advances; missing-cache note; version validation; split-manifest lineage; CLI stdout == sidecar bytes (default, `--version`, `--json`).

**Item 0.4(lake half) engine_fingerprint dependency stamping — PASS.**
`_FINGERPRINT_DEPENDENCIES` = same five packages; `_dependency_versions()` present-ones-only, sorted; `_engine_fingerprint` folds `dep:{name}=={version}` into the digest; docstring documents the invalidate-**once** consequence.
Tests (4, all green): changed dep ⇒ changed fingerprint (and empty stamp ⇒ different fingerprint); present-ones sorted; absent extras skipped; the invalidation-once path exercised (cached True → dep change → False → True).

---

## 3. Claims adjudication (the 8 flagged claims)

**B.1 — TS K&H arithmetic (impl-ts claim that the SPEC was wrong): VERDICT — IMPLEMENTER CORRECT.**
(a) Primary rule verified from the source: Kostencko & Hyndman, "A note on the categorization of demand patterns" (robjhyndman.com/papers/idcat.pdf): *"In this case, the rule is to use SBA whenever v > 2 − (3/2)p"* (quote retrieved via web search of the PDF text; the PDF itself could not be fetched as text — see §6). The diagonal crosses v=0 at p=4/3.
(b) Arithmetic: at the spec's point (ADI=1.36, CV²=0.30): 2 − 1.5×1.36 = **−0.04**, and 0.30 > −0.04 → K&H says **SBA**, and 1.36 > 4/3 ≈ 1.3333 (beyond the limit, where K&H prefer SBA unconditionally). The spec's expected "SBA not required" is arithmetically inconsistent with its own quoted rule. The implementer's reading is right.
(c) Implemented logic verified: `kh_sba_recommended = cv2 > (2.0 - 1.5 * adi)` in both harnesses — faithful to the primary rule. The dedicated band test at (1.3261, 0.0001) is the true disagreement point: threshold = 2 − 1.5×1.3261 = 0.01085 > 0.0001 → "not required", while SBC says Intermittent; the test asserts `labels_disagree is True`. The spec's exact point is tested with the honest verdict ("SBA is recommended") and the discrepancy documented in the test docstring. **The implementation is faithful to the primary source; the acceptance example was corrected, not the rule.**

**B.2 — Gate-count discrepancy (impl-mleval): VERDICT — IMPLEMENTER'S NUMBERS ARE RIGHT; THE PANEL'S ARE WRONG.**
My independent recount (hyphen-aware regex over `services/`, script in temp): **56 unique gate ids** (54 domain incl. `BNK-GATE-01`…`HR-GATE-07` hyphen-style + 34 underscore-style + … = 54 domain; 2 `gen_gate_*`) and **56 `QualityGate(` catalog instantiations** (9+7+6+11+7+2+6+8 across the 8 catalog files). Exactly matches the mleval report.
The panel's "34 unique gate ids" is a **regex artifact I reproduced myself**: an underscore-only pattern finds exactly 34 domain ids and misses the 20 hyphenated `XX-GATE-NN` ids. The panel's "112 catalog definitions" matches nothing I could measure (56 catalog defs; 192 total `gate_id=` assignment mentions including runtime `GateCheckResult` emissions).
"~90 gates" docs claim: **genuinely nonexistent.** Exhaustive grep of README/docs for `~90|90+|ninety|N gates` finds only unrelated hits (90% failure-mode stats, HIPAA 90+ ages, DPD 90+ buckets). Neither number was written into the docs — the honest move.

**B.3 — verify_data_integrity false positive (impl-lake): VERDICT — CONFIRMED, reproduced.**
I reproduced it in the impl-lake worktree (script, temp dir): register 12 rows with a mixed `credit_score` column (ints + `"?"` strings) → apply `sentinel_to_null(sentinals=["?"])` via `PrepSession` (pristine, `blocked: False`, new_version 2) → `verify_data_integrity` returns **`data_valid: False`** with a problem on v2: recorded hash `994a98af…` ≠ actual `00c66b78…`. Mechanism confirmed: the executor hashes in-memory rows (strings, `"600"`), the lake stores canonical CSV, and `_coerce_cell` types the now-numeric column on read-back (`600` int) — `content_hash`'s canonical encoder is type-sensitive, so the hashes legitimately differ with zero tampering.
Pre-existing verified: the parent commit `21111b0^` already contains both the caveat ("a reported mismatch can be either tampering OR CSV-roundtrip lossiness") and the hint string, and the commit's datalake diff contains **zero** hunks touching `verify_data_integrity`.
Zero test coverage verified: `verify_data_integrity` appears in `tests/` only inside the new test file's module docstring — no test calls it.

**B.4 — Byte-pinned call shape (impl-lake): VERDICT — CONFIRMED.**
`tests/test_studio_security.py:417-436` pins, via `inspect.getsource(DataLake.register_url)`: `count("tabular_io.download(") == 1`, `"check_url=check_public_url"`, and the argument line `"\n            url, str(local_path)"` at 12-space indent; line 414-416 additionally pins that `tabular_io.download(` appears in exactly one studio file. `libs/harness_core/tabular_io.py` is outside lake ownership, so the resolver seam (`socket.getaddrinfo` during the download window) was the only reachable stdlib interception point. The justification holds.

**B.5 — "No existing n_pos<20 flag" (impl-mleval): VERDICT — CLAIM OVERSTATED, IMPLEMENTATION STILL REASONABLE.**
A pre-existing flag **does exist**: `services/healthcare_harness/harness.py:124` defines `_N_POS_RELIABLE_MIN: int = 20`, used at `:2541` (`"n_pos_lt_20": bool(n_pos < _N_POS_RELIABLE_MIN)`) in the healthcare power audit, with guidance text at `:1353` ("an n_pos<20 reliability flag") and the too-few-positives branch at `:2579`. The agent grepped `studio/` and `libs/` only — missing `services/` — so "No such flag exists anywhere in this codebase" is factually wrong.
Mitigation: the healthcare flag is a domain power-audit internal (not importable, not in the trainer path the spec pointed at); the trainer's `pr_auc_unstable` is a fresh, correctly-scoped flag in `scores()`. The spec's "apply the existing flag" was not literally satisfiable in the trainer; the fresh implementation is defensible. **But the honesty claim itself is inaccurate and the report should have said "no such flag exists in studio/ or libs/".**

**B.6 — Cross-worktree env-stamp consistency: VERDICT — CONSISTENT.**
Both implementations use the identical five-package list — trainer `_DEPENDENCIES = ("duckdb","lightgbm","numpy","pandas","scikit-learn")` (trainer.py:56) and lake `_FINGERPRINT_DEPENDENCIES` (datalake.py:154) — and identical behavior: `importlib.metadata`, present-ones-only, sorted keys, deterministic. No risk the trainer stamp and lake fingerprint disagree about what counts as "the environment": both capture the same five packages. The trainer's stamp is compared on verify (warn on drift); the lake's folds into the fingerprint hash (invalidate cache once) — different consumers, same inputs. Note: this is duplicated logic in two modules (each report says "kept LOCAL per spec") — a unification candidate, not a defect.

**B.7 — Interoperability: VERDICT — NO HIDDEN COUPLING.**
Lake's `verify_report` path calls `lake.run_harness` / `lake.get_rows` / `HarnessOrchestrator.verify_agent_report` only (verified in the diff) — it never touches `trainer.py`/`monitor.py`, the only files whose semantics mleval changed. All 6 pre-existing `verify_training_run` call sites discard the return (grep evidence in §2.1), so the `None → list[str]` change breaks nothing in either worktree. `monitor.py` was touched only by mleval. The residual risk — ts/lake NEW tests written against the base `sota_stats`/`trainer`, never run against mleval's versions — was tested empirically (see §4: simulated merged tree, full suite green).

**B.8 — Merge readiness: VERDICT — DISJOINT CONFIRMED; MERGE IN ANY ORDER.**
Changed-file lists: mleval {sota_stats.py, holdout_ledger.py, monitor.py, trainer.py, 3 new tests} ∩ ts {supply_chain harness, timeseries harness+playbooks, forecast.py, test_swarm_timeseries.py, 1 new test} ∩ lake {cli.py, datalake.py, mcp_server.py, run_card.py, 2 new tests} = **∅ pairwise** (no file changed in two worktrees). Since the batches are file-disjoint, the three commits can be merged in any order. The full suite on the union (simulated by overlaying the disjoint files onto a temp copy of the mleval checkout) is green: 1235 collected, 1223 passed, 12 skipped, 0 failed.

---

## 4. Test evidence (runs I executed)

| Run | Collected | Passed | Skipped | Failed |
|---|---|---|---|---|
| impl-mleval full suite (`python -m pytest -q`) | 1198 | **1186** | 12 | **0** |
| impl-ts full suite (`python -m pytest -q`) | 1196 | **1184** | 12 | **0** |
| impl-lake full suite (`python -m pytest -q`) | 1201 | **1189** | 12 | **0** |
| **Simulated merged tree** — full suite | **1235** | **1223** | 12 | **0** |
| Simulated merged tree — the 7 new/modified test files only | 119 | 119 | 0 | 0 |

- mleval matches the report's claim exactly (1186 passed / 1198 collected; +18 new tests = 6+9+3 across the three new files — I counted).
- ts: the report's "1196 tests, 0 failures, 12 skipped" is consistent (1184 passed + 12 skipped = 1196); +16 new tests = 8 in `test_swarm_timeseries.py` + 8 in `test_wave0_ts_upgrades.py` (read and counted).
- lake matches exactly (1189 passed / 1201 collected; +21 new tests = 9 in `test_wave0_lake.py` + 12 in `test_wave0_verify_runcard.py` — read and counted).
- 1235 = 1180 base + 18 + 16 + 21 — the union arithmetic is exact.
- **Method note (honest):** this environment's output capture drops pytest's final summary line, so counts were derived from the complete progress glyph grids (each `.` = one passed test, `s` = skip, 72-column rows to a `[100%]` line). The method is cross-validated: every derived total exactly equals the implementers' independently claimed collected counts (1198/1196/1201) and the runs exited 0.
- The first lake attempt timed out at 600 s at ~89% — three simultaneous full suites contending for CPU; a solo re-run completed cleanly. No failures either time.

---

## 5. Integration TODOs (for the integrator)

1. **CLI does not surface env-drift warnings** — `studio/cli.py:689` (`--verify-run`) calls `verify_training_run(...)` and discards the returned warnings; `monitor_model` surfaces them as `verify_warnings`. mleval flagged this (cli.py outside its ownership); wire the print.
2. **README badge is stale** — `README.md:11` still says "Tests-1,180 collected (0 failing)". Post-merge truth: 1235 collected, 0 failing. (Also noted by the ts report.)
3. **Slate 0.7's second half is missing**: "publish the threat model" — no threat-model document exists in `studio/docs/` or `docs/`; the 7 tested attack classes remain visible only in code/tests. This batch delivered the pinning half only.
4. **The verified gate count was never published**: with the "~90 gates" claim nonexistent and the panel's 34/112 wrong, the honest number (56 unique ids / 56 catalog defs at these commits; 57 after ts's gate 09) could be written into a doc — no batch did, leaving the slate's 0.14 formally unresolved as a *positive* docs statement.
5. **Frozen benchmark JSONs still contain the old SMOTE recommendation** (`benchmark/real_data/banking/results/fulldetails_bank.json:1275`, `round5_runs.json`) — deliberate (historical run records), but a changelog/release note should say the live guidance changed.
6. **Pre-existing `verify_data_integrity` false positive** (B.3): needs an executor-side fix — e.g. record `content_hash_out` over read-back rows, or make the comparison tolerant of the documented CSV-roundtrip typing — before "data_valid: False" can be presented as tamper evidence. Currently the function's own hint already hedges.
7. **Additional latent bug I found (not claimed by any implementer):** a STRING sentinel silently fails to match after the lake's CSV round-trip types the column — `sentinel_to_null(sentinals=["600"])` on a stored numeric column is a **no-op** (`_is_sentinel` requires `isinstance(value, str)` for string sentinels, but `executor.py:180` reads rows via `get_rows`, which returns typed ints), yet still produces a new version + lineage entry claiming the action. Reproduced in my first B.3 probe. Deserves its own ticket.
8. **Duplicated `_dependency_versions` helpers** (trainer.py and datalake.py): consider one shared module so the trainer stamp and lake fingerprint cannot drift apart later.
9. **Post-merge hygiene:** run the full suite once on the true git-merged tree (my merged-tree evidence is a file-overlay simulation — complete for every file any commit touched, but not a literal `git merge`), and expect every existing lake's runs cache to invalidate once (dep lines now folded into the fingerprint — documented, intended).

---

## 6. Honest limitations

- **Pytest summary lines were dropped by this environment's output capture**; counts come from complete progress-grid parsing (validated against the implementers' claimed totals and exit codes). I did not re-run any suite a second time except lake (first attempt timed out under 3-way CPU contention).
- **The K&H primary source was verified via web-search-retrieved text of the PDF** (the direct PDF fetch fails as a binary); the rule quote matched the robjhyndman.com PDF text and an independent secondary source. I did not read the full paper.
- **"48 ablation clean controls probed" (mleval) and the pre-flight AUROC-0.849 measurement are taken on trust** from the green suites — I did not re-run the ablation corpus per-control.
- **The lake agent's mid-run docstring-edit incident** (3 transient security-test failures from stale `inspect.getsource` offsets) is historically plausible but unverifiable; the final state is clean in my run.
- **The merged-tree evidence is a simulation**: a temp copy of the mleval checkout with the other two batches' 12 changed files overlaid (the three commits are file-disjoint, so the overlay is exact for every changed file), not a `git merge` — merge mechanics (conflict resolution, `.gitattributes`, etc.) were not exercised, per review rules.
- I did not audit unchanged code paths beyond what the claims required (e.g. `_select`'s tie-break internals in `forecast.py` were read but not exhaustively re-derived; the DLinear MAE numbers were accepted from the passing tests).
- **Files I wrote:** this review file only (plus scratch scripts/results under `C:\Users\hp\AppData\Local\Temp\opencode\`, including the throwaway merged-tree copy). No worktree file and no other main-checkout file was created, edited, committed, merged, or pushed.
