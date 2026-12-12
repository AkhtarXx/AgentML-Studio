# R12 — INDEPENDENT FIX-WAVE-5 REVIEW (the trainer/screens wave audit)
**Reviewer:** independent senior code reviewer (subagent; wrote none of the reviewed code) · **Date:** 2026-12-12
**Scope:** FIX-7 (`d165e47`, worktree `fix5-trainer`) and FIX-8 (`38d0c1f`, `fix5-screens`) — 11 competition-priced fixes, all on base `53945e9` — merged-tree simulation, the cross-agent handoff check, and the KC-reality regression suite.
**Method:** every suite re-run by the reviewer (`--junitxml` + XML parse, never a second `-q` — addopts already carries it); the six headline acceptance fixtures re-run individually on the union; a 24-probe scenario script + 1 supplementary probe (W3) executed by the reviewer on the union tree; both code file-sets diff-read in full. The reviewer wrote exactly one file in the main checkout (this one); no worktree file was edited; nothing committed, merged, or pushed in the user's repo (the union lives in a disposable local clone at `%TEMP%\opencode\r12\union`, merge head `46457bf`).

---

## 1. Executive summary

## VERDICT: **MERGE READY — WITH NOTES**

Both batches do what they claim, at every point I could measure:

- **Scope discipline is perfect.** The two file-sets are fully disjoint (11 files, no file touched twice; the predicted tests/docs overlap did not materialize — FIX-7's one existing-test touch is its own wave-3 actions file, see §2.1). **Both merges apply with ZERO conflicts**, any order. Both worktrees clean, one commit each on `53945e9`.
- **Every claimed count is exact.** FIX-7: 1664 → **1683 = 1671 passed + 12 skipped, 0 failed** (my run, 757.8 s). FIX-8: 1664 → **1683 = 1670 passed + 12 skipped + 1 failed** (my run, 598.9 s) — the single failure is `tests/test_wave0_verify_runcard.py::test_run_card_documents_blocked_attempts_without_shifting_versions` dying on a **Windows `os.replace` PermissionError (WinError 5)** inside `lineage.write_chain_sidecar`'s atomic sidecar replace — a transient temp-dir file-lock in code the batch never touches, **passing in isolation on the same worktree (7.6 s)** and green in both the implementer's own XML (`wave5_after_final.xml`: 1683, 0 failures) and my trainer-worktree run. Same class of methodology artifact as R11's credential race; FIX-8's "0 failures" is reproducible on a non-racing run (§2.2).
- **The union lands EXACTLY on the prediction: 1702 collected = 1690 passed + 12 skipped, 0 failed** (764.8 s solo — my run; predicted 1664+19+19 / 1652+38). Zero conflicts on merge, either order; the union's 0-failure run also settles the screens-run flake above.
- **The six headline fixtures pass on the union** (reviewer's direct run, 6/6 in 56.6 s): SF-shaped divergence→convergence, DOI adversarial string==float, Bike sum-identity CRITICAL, Descript label-map CRITICAL, TREA exclude, year proposal.
- **The KC-reality regression suite holds: 24/24 reviewer probes green on the union** — GMSC 96/98 + dup screen, Santander 60/184 + num_* storm dead, Higgs Weight oracle, Titanic Name tag, the full Otto CLI protocol (which now CONVERGES: inner lightgbm 0.45209 < naive 2.19355, sealed 0.49473, `--verify-run` verified), Ames offset=0 / HHP offset=1.
- **The cross-agent handoff is NOT-WIRED, exactly as FIX-8 disclosed** — and I measured it three ways on the union (§4): the trainer trains straight through the Bike sum-identity (sealed RMSE **0.000044** vs honest 40.23) and the Descript label-map oracle (inner logloss **0.02505** vs honest 2.20349), `check`'s `blocked` stays empty and its exit semantics unchanged, and the wave-3 datetime-identity finding shows the same findings-only pattern. Check-block does NOT change. The prep-suggest mitigation (drop proposals citing the findings) is present and pinned. Prescription in §4/§6.

The notes: the missing wiring above (wave-6, with file:line and a code sketch), **FIX-8's batch report was never delivered** (no `FIX-WAVE5_screens.md` exists anywhere — claims verified from the commit, its tests, and the tasking quote), FIX-7's wave-3 test pin-update is undisclosed in its report, and the KC11 routing artifact (crime-shaped data latched to the timeseries gates) reproduces on the union — pre-existing, open, and outside wave-5's declared scope.

---

## 2. Per-worktree verdicts

### 2.1 FIX-7 — trainer batch (`d165e47`, `fix5-trainer`) — **PASS**

**Scope** (`git diff 53945e9 d165e47 --numstat`): `studio/trainer.py` (+327/−6), `studio/actions/derive.py` (+18/−5), `studio/docs/02_actions.md` + `05_mcp_cli.md` (year + rare_class_action docs), **`tests/test_fix_wave3_actions.py` (+30/−1 — an existing-test pin update NOT called out in the report**; it is forced by the deliberate 4-part `datetime_parts` default and the new test asserts the three classic parts stay byte-identical), new `tests/test_fix_wave5_trainer.py` (18 tests). 6 files, +1004/−14 — matches the report's header exactly. Worktree clean.

**Claimed counts vs measured:** 1664 → 1683 (+19) claimed → measured **1683 = 1671 passed + 12 skipped, 0 failures** (my junit-XML run, 757.8 s; the implementer's own `wave5_after.xml` in the shared temp dir reads identically). +19 arithmetic exact: 18 tests in the new file + 1 new test (`test_year_part_honored_and_byte_identical_across_calls`) in the wave-3 file.

**All six fixes verified in code (full diff read) and by fixtures I ran green:**

| Fix | Reviewer's evidence | Verdict |
|---|---|---|
| 1. `max_delta_step=0.9` multiclass default | `_boosting_params`: the k>2 objective gains exactly `{"max_delta_step": 0.9}`; binary/regression/tweedie param dicts pinned byte-identical by `test_multiclass_boosting_params_carry_max_delta_step_others_pinned`. The SF-shaped 39-class fixture: OLD config inner > 4× prior (report: 19.10 vs 2.577), NEW default inner < prior (report: 0.325) → end-to-end run selects lightgbm, zero warnings, byte-identical replay — **re-run green by me on the union** (`test_sf_crime_shaped_divergence_old_config_vs_new_default`, `test_sf_crime_multiclass_run_selects_lightgbm_and_replays`). The n=60k "digit-for-digit" ladder (13.87 vs 13.72) is report-only (§7). | ✅ |
| 2. Divergence warning | A COMPLETED multiclass candidate with inner logloss worse than the prior → warning naming candidate, both numbers, `max_delta_step` remedy, KC11; never blocks; healthy Otto-shape run emits none (both tests ran green in my suite run). | ✅ |
| 3. Prior-ship warning | `selected == "naive"` with no other completed candidate → "degenerated to the class prior — set boosting: true or raise budget" with KC10's 1.95464; fires on the KC10-shaped fixture, silent when lightgbm completes (fix-2 fixture asserts the mutual exclusion); replay verified. | ✅ |
| 4. Derived+multiclass crash | `variants["lightgbm"] = config.derived if multiclass else []` — derived specs route through the k>2 LightGBM (recorded in `artifact.derived` and the lightgbm candidate's `features`); linear/derived/discovered report `unavailable_multiclass`; the IndexError shape completes and replays; the no-boosting variant degenerates loudly (fix-3 warning); discover+multiclass completes. All pinned. | ✅ |
| 5. Rare-class policy | `rare_class_action`/`rare_class_min_rows` config; `_rare_class_plan` counts over BOTH partitions, missing labels never counted; default `fail` keeps KC5's gate byte-for-byte (`pytest.raises` pin); `exclude` → `{'TREA': 6}` disclosed, 0 train/6 test rows; `merge` → `__OTHER__` with still-rare-bucket exclusion; regression-target guard raises loudly before pre-work; `verify_training_run` replays the drop/relabel deterministically. | ✅ |
| 6. `year` calendar part | `Feature.operation` gains `"year"`; `_derive` uses the shared `parse_datetime`; `datetime_parts` default becomes hour/dayofweek/month/**year** on BOTH vocabulary sides (derive.py `_DATETIME_PARTS`); discover proposes `discovered_year_6` only when the new 5-position spanning sample sees ≥2 years (the disclosed deviation — chronological data hides year changes from first-five-distinct); single-year snapshot proposes nothing; integer event-day keys propose nothing (wave-4 pin kept); end-to-end discover run emits year and replays. The wave-3 hand-computed-parts pin updated with `d_year` values + a byte-identity test for the classic parts. | ✅ |

**Determinism:** every new trainer test ends in `verify_training_run` replay; the divergence fixture asserts the exact report-quiet contract (`report["warnings"] == []`).

### 2.2 FIX-8 — screens batch (`38d0c1f`, `fix5-screens`) — **PASS (one delivery gap, noted)**

**Scope** (`git diff 53945e9 38d0c1f --numstat`): `libs/harness_core/sota_stats.py` (+562/−1), `studio/shift.py` (+63/−14), `studio/prep_session.py` (+59/−5), `libs/harness_core/profiler.py` (+7, docstring), new `tests/test_fix_wave5_screens.py` (19 tests). 5 files, +1216/−20. **Zero existing tests, zero docs touched** — fully inside declared ownership; the only cross-file touch is the shared metadata-channel docstring. Worktree clean.

**⚠ Delivery gap:** `FIX-WAVE5_screens.md` does not exist — not in the main checkout (unlike FIX-7's report, which is present as an untracked file), not in the worktree, not committed anywhere. The batch's claims were therefore verified against the commit, its 19 tests, and the tasking's quote of its deviation #3. All measurable claims check out; the report itself should be reconstructed and committed at merge time (§6 item 5).

**Claimed counts vs measured:** 1664 → 1683 (+19) claimed → measured **1683 = 1670 passed + 12 skipped + 1 failed** (my run, 598.9 s). +19 arithmetic exact (19 new tests, all passing). **The single failure is NOT a batch defect:** `test_wave0_verify_runcard.py::test_run_card_documents_blocked_attempts_without_shifting_versions` crashed on `PermissionError: [WinError 5]` at `lineage.py`'s `os.replace(tmp_path, path)` — the atomic sidecar replace in a pytest temp dir, a classic Windows file-lock race (Defender/indexer holding the freshly-written temp file); the lineage/executor code path is untouched by the batch. Three-way evidence: (a) the identical test **passes in isolation on the same worktree** (7.6 s, re-run by me); (b) the implementer's own full-suite XML (`wave5_after_final.xml`, same tree) reads 1683/0-fail/12-skip; (c) my trainer-worktree full run — same lineage code, different batch — finished 0-failure with this test green. Logged as test-hygiene (§6 item 4).

**All six fixes verified in code (full diff read) and by fixtures I ran green:**

| Fix | Reviewer's evidence | Verdict |
|---|---|---|
| 1. Adversarial numeric-string typing (KC10 Part 2) | `shift._adversarial` re-parses `identifier_like_skipped` columns via `pd.to_numeric` (≥90% parse bar — `_as_epoch`'s convention) and the recovered columns join BOTH the univariate and multivariate matrices; an empty matrix now emits a note surfaced by `compare()` as "adversarial validation unavailable: …" — never silent. DOI-shaped fixture: string-typed rows reproduce the float-typed AUC **exactly** (`==` assertion); sha256 digest column stays skipped WITH the note; count-valued columns (the Otto dodge) unaffected. **Re-run green on the union by me.** | ✅ |
| 2. Sum-identity leak screen (KC9) | New screen 4e `core_stat_target_identity_sum_leak` (CRITICAL): pairs+triples of the ≤24 features most |r|-ranked, ≥30 aligned rows, 1e-9 scaled tolerance, anchor-row prefilter, regression targets only (≤2-distinct targets skipped). Bike fixture fires naming `count = registered + casual` (members in |r| order, signs `[+, +]`); difference shape `net = credit - debit`; noise-added near-identity silent; the wave-3 datetime screen unshadowed; deterministic double-run pinned. **Re-run green on the union by me; also re-measured by my own W1 fixture.** | ✅ |
| 3. Train-only columns (KC11 §3.3 general catch) | Screen 4g `core_stat_train_only_columns` (WARNING) via caller metadata key `test_partition_columns` (profiler docstring documents the channel); fires naming Descript+Resolution with `targets_absent_from_test` reported; silent when every feature is declared in test. **Caveat measured in §4 (W2f): no studio caller feeds the channel — the screen is silent in every real flow today.** | ✅ |
| 4. Multiclass label-map screen (KC11 §3.3, 4th string-label instance) | Screen 4f `core_stat_target_leakage_multiclass_label_map` (CRITICAL): string target 3–100 classes × string-feature 3–500 levels, every level → exactly ONE class, ≥3 multi-row levels, n_levels < n_pairs. Descript fixture: CRITICAL, match_share 1.0, interpretation names `_binary_target_levels` + KC11; independent categoricals silent; binary targets stay with the AUROC family; **my 600-row union probe: 15 levels / 5 classes / 600 rows, `['Descript']` flagged, PdDistrict (randomized) silent.** | ✅ |
| 5. Small-n advisory (KC10 Part 2) | `core_stat_small_n_instability`: tiers labeled_support (<50) / wide_tiny (features>rows) / tiny_class (<20/class); warning for structural tiers, insight for class-only; ≥25-row fixture guard pinned (the 4-row router fixture keeps its exact finding set); extrapolation-from-sample disclosed in `class_detail`. DOI fixture: `tiers == ['wide_tiny']` + "regularized-linear-first" action. | ✅ |
| 6. Skew misfire fix + suggest wiring | Transform recommendation now gated by `abs(skew) > 1.2` alone (the old `std > 1.5*|mean|` dispersion clause fired on half of DOI's exact-N(0,1) columns); moments still recorded; Ames SalePrice (skew 2.63) and HHP zero-inflated pins survive (offset=1 clause intact — my D6 probes); `prep_session`'s `drop_leakage_columns` proposal now consumes ALL THREE new findings with reason bits citing each finding id + KC (SF + Bike end-to-end suggest tests + my W1e/W2e probes). | ✅ |

**Cross-impact check (read + measured):** the two trainer-imported sota_stats helpers (`_column_name_is_entity_like`, `detect_in_loop_target_encodings`) are untouched by the diff (verified); `_pearson_corr` pre-exists (line 433). Harness findings never surface as trainer-report warnings (only `leakage_exclusions` + the BNK-FIND-15 hint consume them) — so the new screens cannot perturb trainer behavior except through crashes/perf, and none occurred (union run below).

---

## 3. Merged-tree simulation

**Prediction:** collected = 1664 + 19 + 19 = **1702**; passed = 1652 + 38 = **1690**; skipped 12; failed 0.

**Method:** local `git clone --no-hardlinks` of the main checkout, branch `fix-wave5` at `53945e9`, merge `d165e47` → `38d0c1f` (`--no-ff`). **Both merges clean — zero conflicts, zero manual steps** (verified three ways: per-commit `--name-only` disjoint; each merge applied clean; `git diff 53945e9 HEAD --name-only` lists exactly the 11-file union, +2220/−34 = 1004+1216 / 14+20). Merge order is irrelevant.

**Result (reviewer's own run on the union clone, junit-XML parsed):**

| | collected | passed | failed | errors | skipped |
|---|---|---|---|---|---|
| Predicted | 1702 | 1690 | 0 | 0 | 12 |
| **Measured** | **1702** | **1690** | **0** | **0** | **12** |

**Reconciliation: exact, zero difference** (764.8 s solo). All 38 wave-5 testcases present in the union XML (18 trainer-file + 19 screens-file + the 1 wave-3-actions pin test — the 37 new-file tests verified 0-failed/0-skipped individually), all green. The union ran solo with **zero failures** — the file-lock flake from my screens-worktree run did not reproduce on the merged tree, closing the §2.2 question: both batches together are green on a non-racing run. The base count (1664/1652/12) is triangulated by both worktree deltas + the union arithmetic (same method as R10/R11).

---

## 4. The cross-agent handoff — **NOT-WIRED** (verdict), with the union evidence

**The disclosed contract:** FIX-8's deviation #3 (quoted in the tasking; the report file itself is missing): "trainer-level wiring of the new CRITICAL findings (auto-exclusion at intake) is FIX-7's trainer.py territory; my findings are findings-only." FIX-7's report never mentions the three new findings — its diff confirms: `leakage_exclusions` is untouched.

**Code state on the union** (`studio/trainer.py`): `leakage_exclusions` (lines 796–845) handles exactly three finding ids — `core_stat_target_leakage_auroc` (wave 1), `..._auroc_review`, `..._te_fingerprint`. None of the wave-5 ids (nor the wave-3 `core_stat_target_identity_datetime_leak`) appear. `check` (notebook.py) derives `blocked` from `leakage_exclusions` + gates + the wave-4 null-share exception only, so **check-block does not change**: the new criticals land in `issues` (sorted to the top) but never in `blocked` and never flip `ok`.

**Measured on the union (my probes):**

| # | Probe | Result |
|---|---|---|
| W1 | Bike sum-identity (count = casual + registered) through `train_baseline` with both members declared | **COMPLETES, no refusal** — config features carry casual+registered; **sealed RMSE 0.000044** vs 40.2282 honest contrast; check: critical LEADS issues, `blocked={}`, casual/registered in **safe_features**, ok=True |
| W2 | SF-Crime Descript/Resolution through `train_baseline` (600 rows, boosting) | **COMPLETES, no refusal** — **inner logloss 0.02505 vs honest 2.20349** (the oracle rides the matrix); check: label-map critical in issues, `blocked={}`, oracles in safe_features (ok=False comes from the pre-existing TS-gate router, not the finding) |
| W3 | Wave-3 datetime-identity (dropoff_datetime ≡ trip_duration) through `train_baseline` | Same pattern: COMPLETES with the leak column declared — the ENTIRE identity family is findings-only at trainer intake |
| Contrast | Higgs Weight oracle (WIRED, wave-1 AUROC) through `check` | `blocked={Weight: "alone predicts the label…"}` → **ok=False** — the wired family flips the exit, the unwired wave-5 criticals do not. The KC1-Wave-1 precedent is exactly this behavior. |
| W2f | Train-only channel | `harness_payload` passes only `{"target_column": …}` (trainer.py:773); **no studio caller anywhere supplies `test_partition_columns`** — the train-only screen is silent in every real flow (grep + runtime probe both confirm) |

**Verdict: NOT-WIRED** — disclosed by FIX-8, out of FIX-7's declared scope, non-blocking for the merge, and correctly mitigated at the prep-suggest point (my W1e/W2e + FIX-8's own test: `drop_leakage_columns` proposals cite all three findings). But KC9's headline (the 0.02206 RMSLE leak probe) is a TRAIN-time exploit, and the trainer still seals 0.000044 on it. This is the wave-6 wiring, prescribed exactly:

**Prescription (wave-6, trainer owner — the KC1-Wave-1 pattern, all four findings at once):** extend the `if/elif` chain in `leakage_exclusions` (`studio/trainer.py:816-845`, insert before `return reasons`) with exclude-unless-confirmed branches mirroring the AUROC tiers (which auto-block in `check` AND refuse at `_validate_features`, with the `confirmed_features` escape hatch intact):

```python
elif finding.finding_id == "core_stat_target_identity_datetime_leak":   # wave 3, warning tier
    for record in finding.metric_value["all_offenders"]:
        if record["column"] not in confirmed:
            reasons.setdefault(record["column"],
                               f"datetime identity {record['identity']} (KC7: trip_duration case)")
elif finding.finding_id == "core_stat_target_identity_sum_leak":        # wave 5, CRITICAL, KC9
    # every identity member is the target's definition, not a feature
    for record in finding.metric_value["all_offenders"]:
        for column in record["columns"]:
            if column not in confirmed:
                reasons.setdefault(column, f"the target IS the exact sum "
                                     f"{record['identity']} (KC9: sealed 0.02206 uncaught)")
elif finding.finding_id == "core_stat_target_leakage_multiclass_label_map":  # wave 5, CRITICAL, KC11
    for record in finding.metric_value["all_offenders"]:
        if record["feature"] not in confirmed:
            reasons.setdefault(record["feature"],
                               "deterministic label map of the multiclass target (KC11: Descript)")
elif finding.finding_id == "core_stat_train_only_columns":              # wave 5, warning tier
    for column in finding.metric_value["train_only_columns"]:
        if column not in confirmed:
            reasons.setdefault(column, "exists only in the fit partition (train-only; KC11)")
```

Two companion wirings: (a) **feed the channel** — when a test partition is registered (lake/manifest), pass its column list through `OrchestrationRequest.metadata` → `profile.metadata["test_partition_columns"]` so `check`/`train` can see the presence-based catch at all (today the screen only fires on direct harness calls, W2f); (b) pin the trainer-side behavior with a Bike fixture asserting `ValueError("…excluded by policy… casual, registered")` and a `confirmed_features=["casual","registered"]` override run — the exact shape of the wave-1 AUROC tests. Expected fallout: the new criticals then also appear in `check.blocked` → `ok=False` on general routes; wave-2/3/4 exit tests must be re-baselined in the same commit (the R11 §4.2 precedent for exit-semantics changes).

---

## 5. The KC-reality regression suite on the union (24/24 reviewer probes + headline run)

| # | Scenario | Result | Reviewer's measured evidence (union tree) |
|---|---|---|---|
| 1 | **GMSC** (wave-2 win): 96/98 sentinel + suggestion + dup screen | **PASS** | route=banking; BNK-FIND-07 names both delinquency columns with the 96/98 pair; `prep suggest` → `sentinel_to_null {"sentinals": [96, 98], "columns": [both]}`; 8 verbatim duplicate rows caught, key_mode=identifier_excluded |
| 2 | **Santander** (wave-2 win): dup catches alive + storm dead | **PASS** | 60/184 duplicates, `key_mode=identifier_excluded`; num_* storm: check ok=True, all 8 num_* columns in safe_features, blocked={} |
| 3 | **Higgs** (wave-3 win): Weight oracle on 's'/'b' | **PASS** | CRITICAL `core_stat_target_leakage_auroc`, top offender Weight **AUROC 0.0**, direction `low_feature_values_predict_positive_class`; leads check issues; **blocked={Weight} → ok=False (the wired-family contrast)**; suggest proposes `drop_leakage_columns(['EventId','Weight'])` |
| 4 | **Titanic** (wave-3 win): Name tagged + dups | **PASS** | Name → `identifier` tag on value evidence; dup screen key_excluded includes Name; exact **127 dup rows / 16 conflicting-label groups** pinned in the union suite (ran green), compact probe re-verified |
| 5 | **Otto multiclass full protocol** (the wall stays down — now converging) | **PASS** | Real CLI: ingest→check→split→train all exit 0; `selected=lightgbm`, `selection_metric=logloss`, 9 classes; **inner lightgbm 0.45209 < naive 2.19355 (CONVERGES, no divergence warning)**; sealed logloss **0.49473**; `--verify-run` exit 0, `status: verified` |
| 6 | **Ames log-target + skew offset clause** (wave-4 wiring survives wave 5) | **PASS** | Strictly-positive skewed SalePrice (skew 2.6293 measured) → `log_transform offset=0` proposal; skew finding still recommends the transform through the wave-5 |skew|>1.2 gate, offset clause present in finding text; HHP zero-inflated → `offset=1` (log1p) proposal citing KC4 |
| — | Headline fixtures (task A) | **PASS 6/6** | SF divergence→convergence, DOI string==float, Bike sum CRITICAL, Descript label-map CRITICAL, TREA exclude, year proposal — direct verbose run on the union, 56.6 s |

All 24 scenario transcripts: `%TEMP%\opencode\r12\scenario_evidence.log`.

---

## 6. Merge recipe + Fix Wave 6 list

### Merge recipe (verified end-to-end in the temp clone)

```bash
git checkout -b fix-wave5 53945e9      # common base; both worktree commits fetched from their worktree paths
git merge --no-ff d165e47               # FIX-7 trainer — clean
git merge --no-ff 38d0c1f               # FIX-8 screens — clean; ZERO conflicts (disjoint file sets)
# post-merge gate: python -m pytest --junitxml=r.xml
#   -> 1702 collected / 1690 passed / 12 skipped / 0 failed  (reviewer's measurement: exact, 764.8 s solo)
```

Order-independent. Recommended merge-commit note: the cross-agent handoff remains open by FIX-8's disclosure — see §4 and the wave-6 list; FIX-8's missing batch report should be reconstructed into `docs/.../fixes/FIX-WAVE5_screens.md` at merge time.

### Fix Wave 6 list

1. **Trainer intake wiring for the identity family** (trainer, ~30 lines + tests) — §4's prescription: four `leakage_exclusions` branches (datetime-leak w3 + sum-leak + label-map + train-only), exclude-unless-confirmed, Bike/Descript refusal + confirmed_features override pins, exit-test re-baselining. Closes the handoff; the KC1-Wave-1 precedent applied to the wave-3/5 finding family.
2. **Feed the train-only channel** (lake/CLI/orchestrator) — supply `test_partition_columns` on the metadata channel whenever a test partition is registered, so the presence-based catch actually fires in `check`/`train` flows (today: only direct harness calls, measured W2f).
3. **KC11 routing artifact** (orchestrator/routing, pre-existing, out of wave-5 scope — reproduced twice on the union): crime-shaped data (a Dates or even a DayOfWeek column) routes to TIMESERIES and TS_GATE_02 hard-blocks `check` (exit 2) while the label oracles sit in safe features — KC11's missed #2 verbatim. Priced as its own wave-6/7 item.
4. **Test hygiene: two Windows races now on record** — (a) the credential-store race (R11 §6 item 5, still open: `tests/test_practitioner_review.py` writes the fixed OS-global credential name; my three suite runs were sequenced because of it); (b) **NEW, measured in this review**: `lineage.write_chain_sidecar`'s `os.replace` can hit `WinError 5` under temp-dir contention (`tests/test_wave0_verify_runcard.py`, my screens-worktree run's single failure; passes in isolation). A short retry loop around the sidecar replace (or the `pytest.tmp_path` fixture gaining a warmer) would de-flake both suites' lineage tests.
5. **Reconstruct FIX-8's batch report** (`FIX-WAVE5_screens.md`) — the wave's only documentation gap; this review's §2.2 can serve as the base.
6. **(Observation, not a defect)** the multiclass label-map critical now fires by design on any deterministic string function of a 3–100-class target — downstream consumers of harness JSON will see new criticals (and, after wave-6 item 1, new blocked columns) on previously "clean" datasets; the wave-3 TE-fingerprint precedent says this is the intended direction.

---

## 7. Honest limitations of this review

- **The base suite (1664/1652/12 @ `53945e9`) was not re-run by me directly** — triangulated exactly as in R10/R11: both worktree deltas imply it (1683−19 twice), the wave-4 report records it, and the implementer's own `wave5_before.xml` (shared temp dir) reads 1664/0-fail/12-skip.
- **The KC11 ladder's big numbers are report-only**: the "n=60k digit-for-digit 13.87 vs 13.72" and the 878k/2.43354 headline live in FIX-7's report/docstrings, not in test pins. I verified the mechanism at suite-fixture scale (old-config inner an order of magnitude worse than the prior; new default converges below it; end-to-end selection flips to lightgbm with byte-identical replay) — I did not re-download multi-GB mirrors to chase the exact decimals, same boundary as R11.
- **FIX-8's acceptance basis is reconstructed**: the batch report is missing (§2.2), so "what FIX-8 claimed" comes from the tasking's description/deviation quote, the commit, and the 19 tests. Every measurable claim verified; unverifiable prose claims do not exist for me to check.
- **Suites ran once each** (single-run determinism not asserted by me); the in-suite determinism/replay pins — read and run green — cover the code paths. The trainer suite ran under my concurrent scenario load (757.8 s); the screens and union runs were solo. **My screens-worktree run's single failure is a methodology artifact** (§2.2's WinError 5 file-lock; isolated re-run passes; implementer's own run green) — the union run settled it: both batches' full changesets together, solo, **1690 passed / 12 skipped / 0 failed** including the very test that flaked.
- **My regression fixtures are synthetic replicas**, not the real mirrors (Titanic 127/16 exact via the suite pin; Otto 800-row replica — sealed 0.49473 vs R11's 0.5289 and KC10's real-mirror 0.50627, consistent scale band).
- **W2d oracle contrast is scale-sensitive by nature** (at 60 rows LightGBM's min_data_in_leaf makes no splits and the inner score equals the uniform prior to 13 decimals — measured); the 600-row probe shows the leak (0.02505 vs 2.20349). The W2b `ok=False` on the SF shape is the pre-existing TS router, not the wave-5 finding (§4 table).
- **The handoff verdict's negative claims** ("no wiring exists anywhere") are backed by full diff reads of the owning files + grep across the union tree + runtime probes on both the check and train paths; a wiring living in a file I did not grep would escape — though the finding-consumption surfaces (trainer.py, notebook.py) were diff-read and probed in full.
- **Side effects disclosed:** junit XMLs, the scenario scripts/probes, evidence log and the union clone live only in `%TEMP%\opencode\r12\` (and pytest's `.pytest_cache` in the union clone); no worktree file was touched; the main checkout gained exactly one file (this one). The shared temp dir also contains the implementers' own junit XMLs, which I read as corroborating evidence.
