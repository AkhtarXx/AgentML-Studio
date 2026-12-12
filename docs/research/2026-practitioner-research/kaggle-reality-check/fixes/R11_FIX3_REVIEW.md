# R11 — INDEPENDENT FIX-WAVE-3 REVIEW (the trainer/screens/actions wave audit)
**Reviewer:** independent senior code reviewer (subagent; wrote none of the reviewed code) · **Date:** 2026-12-12
**Scope:** FIX-4 (`be250d8`, worktree `fix3-trainer`), FIX-5 (`aea1941`, `fix3-screens`), FIX-6 (`dd63f65`, `fix3-actions`) — 14 fixes, all on base `9139c7b` — merged-tree simulation, the three disclosed cross-agent handoffs, and the KC-reality regression suite.
**Method:** every suite re-run by the reviewer (`--junitxml=r.xml` + XML parse, no second `-q`); every headline acceptance fixture read in the tests AND re-executed by the reviewer's own 20-probe scenario script on the union tree (incl. the full Otto CLI protocol); the three code file-sets diff-read in full. The reviewer wrote exactly one file in the main checkout (this one); no worktree file was edited; nothing committed, merged, or pushed in the user's repo (the union lives in a disposable local clone at `%TEMP%\opencode\r11\union`, merge head `9b7f9ca`).

---

## 1. Executive summary

## VERDICT: **MERGE READY — WITH NOTES**

All three batches do what their reports claim, at every point I could measure:

- **Scope discipline is perfect this wave** — cleaner than Wave 1. The three file-sets are fully disjoint (18 files total, no file touched twice; `notebook.py` is FIX-4's disclosed touch; FIX-6's `test_studio_actions.py` pin update is disclosed). **All three merges apply with ZERO conflicts** — no `.gitignore`-style asterisk this time.
- **Every claimed collected count is exact**: 1574 / 1564 / 1580 (= 1536 + 38/28/44), and the union lands on the predicted **1646 collected = 1634 passed + 12 skipped, 0 failed** — exactly 1536+38+28+44 and 1524+38+28+44. The only failed test anywhere in my four suite runs is a **pre-existing Windows-Credential-Manager race triggered by my own 4-way parallel methodology** (see §2.3), not a wave-3 defect: it passes in isolation and the union — which contains FIX-6's changes — ran solo with 0 failures.
- **The wall is down and the campaign's #1 bug is dead**, independently re-verified end-to-end on the union: the Otto 9-class protocol exits 0 through the real CLI (ingest→check→split→train→verify; `selected=lightgbm`, `selection_metric=logloss`, 9 classes, sealed logloss 0.5289 on my 800-row replica, verify replay `status: verified`); the Higgs 's'/'b' Weight-oracle fires **CRITICAL with AUROC 0.0, identical metric_value to the 0/1 counterfactual**; Titanic Name is value-tagged and the dup screen excludes it; GMSC 96/98 and Santander 60/184 (wave-2 wins) are intact; the num_* storm stays dead.
- **All three disclosed cross-agent handoffs are UNRESOLVED, exactly as both sides disclosed** — none is a surprise, none blocks the merge, and for each I verified the user-visible mitigation still holds on the union (offset:1 proposed at the suggest point; null-share critical leads the check output; datetime_parts/haversine proposed via the actions path). Prescriptions in §4/§6.

The notes: the three handoffs above (wave-4 items with file:line prescriptions), one pre-existing test-isolation weakness my parallel runs exposed (credential store), and one residual FIX-6 disclosed (chronological-split suggestion can still key on a datetime-typed code column). None is a blocker.

---

## 2. Per-worktree verdicts

### 2.1 FIX-4 — trainer core (`be250d8`, `fix3-trainer`) — **PASS**

**Scope** (`git diff be250d8^ be250d8 --name-only`): `studio/trainer.py` (+530/−54), `studio/notebook.py` (2 minimal integration points, disclosed as deviation 5), 5 new test files (38 tests, no parametrize). **Zero other files; zero existing tests modified — confirmed by diff.** Worktree clean, one commit on `9139c7b`.

**Claimed counts vs measured:** 1574 collected claimed → measured **1574 = 1562 passed + 12 skipped, 0 failures** (XML-verified, 1016 s under 3-way parallel load). 38 new tests = 38 `def test_` counted in the 5 files. (Note: my briefing's "1552 passed" parenthetical was an arithmetic slip — 1552 is FIX-5's passed count; FIX-4's is 1524+38=1562.)

**All five fixes verified in code (full diff read) and by re-executed fixtures:**

| Fix | Reviewer's evidence | Verdict |
|---|---|---|
| 1. Multiclass (KC5 §3.2) | `_target` k>2 sorted-index int64 encoding (binary branch byte-identical, refusal for k<2/unseen kept); `_boosting_params` → LightGBM softmax + `num_class` (fails loudly on bad combos pre-fit); `scores()` gains `logloss/accuracy/brier_macro/per_class_brier/class_support`; naive = class-prior vector; logistic reports `unavailable_multiclass`; `predict_with_report` emits per-row class-probability vectors. **My re-run: full Otto CLI protocol exit 0 at every step + `--verify-run` exit 0, `selected=lightgbm`, `selection_metric=logloss`, 9 classes, sealed logloss 0.5289; `test_multiclass_lightgbm_selected_replays_byte_identical` pins artifact/validation/prediction_hash replay equality.** | ✅ |
| 2. Dtype-aware categoricals (KC5 §3.7) | `_integer_nominal_codes` guards exactly as documented (all-integral, 2≤distinct≤1000, distinct<5% rows, median gap>1 ⇒ packed counts/age stay numeric); routed columns keep one-hot top-16 AND feed LightGBM natively with the `categorical` stamp so replay/monitor/notebook rebuild the exact matrix (notebook.py widths verified consistent with `_categorical_plan`). **GMSC byte-identity is a real structural test**: heuristic monkeypatch-disabled run must produce identical artifact/validation/prediction_hash; fixture pins 0.74745 raw / 0.78951 cleaned (±0.02, direction + both `verify_training_run` replays). Amazon native-vs-numeric pinned direction (0.8230/0.7790 live in comments/report). | ✅ |
| 3. selection_metric (KC4 §3.4) | `_resolve_selection_metric`: "auto" → brier/mae/logloss (byte-identical defaults), "auc" (binary), "rmse" (regression); invalid combos raise with the KC4 citation before any fit; `_SELECTION_HIGHER_IS_BETTER = {"auc"}` — the direction bug they caught mid-work is covered by the WNV pins: naive brier < lightgbm brier while lightgbm AUC ≈0.7409; default ships linear, `selection_metric="auc"` ships lightgbm with sealed auc-run > default-run. `test_default_report_records_the_resolved_metric_only` keeps pre-wave-3 report consumers unchanged. | ✅ |
| 4. boosting_objective (KC4 HHP) | L1 default unchanged; L2; tweedie with 1<p≤2 (default 1.5); classification configs carrying it fail loudly at intake before any fit; config recorded and replayed. HHP-shape pins: L1 wins inner MAE while losing inner RMSE; L2 sealed RMSE < L1 (0.92941 vs 1.03877 in comments), tweedie 0.91613, all three replay byte-identically. | ✅ |
| 5. confirmed_features escape + prework (KC5 §3.5, KC7 §2) | `leakage_exclusions` skips confirmed `what_to_ignore` matches (notebook.check passes no confirmed — `check`'s exit-2 list pinned unchanged by `test_check_exit_two_list_is_unchanged_by_the_escape`, incl. CLI exit 2); `confirmed_policy_overrides` reports each override into warnings citing the policy + KC5 + "check's exit-2 policy list is unchanged"; MGR_ID fixture: without confirmation the exact pre-fix ValueError, with `confirmed_features=["MGR_ID"]` it trains. `prework_seconds` measured before the first candidate fit, surfaced in the report, KC7-named starvation warning when pre-work alone exceeded budget; healthy-budget no-false-warning pin present. | ✅ |

**Determinism:** multiclass JSON round-trip replay (suite pin + my CLI `--verify-run`), native-categorical replay byte-identity, GMSC heuristic-off byte-identity — all pinned in the suite I ran green.

### 2.2 FIX-5 — screens (`aea1941`, `fix3-screens`) — **PASS**

**Scope:** `libs/harness_core/sota_stats.py` (+~498), `libs/harness_core/profiler.py` (+45), new `tests/test_fix_wave3_screens.py` (26 defs, one 3-case parametrize = 28 tests). **Zero other files; zero pre-existing pins changed — confirmed by diff.** Worktree clean.

**Claimed counts vs measured:** 1564 claimed → measured **1564 = 1552 passed + 12 skipped, 0 failures** (XML-verified, 774 s). +28 arithmetic exact.

**All five fixes verified in code (full diff read) and by re-executed fixtures:**

| Fix | Reviewer's evidence | Verdict |
|---|---|---|
| 1. String-label target encoding (the 3× bug) | `_binary_target_levels` + `_binary_level_polarity` + rewritten `_extract_numeric_series` (target path only): ANY 2-valued column → deterministic 0/1, sorted level order with the yes/no vocabulary as orientation hint only; {−1,1}/{0,2}/{1,2} normalized too; multi-valued targets keep the numeric-parse path (verified: only target screens pass `allow_binary_encoding=True`). **My re-run on the union: the 40-row 's'/'b' Weight oracle fires CRITICAL `core_stat_target_leakage_auroc`, top offender Weight AUROC 0.0, direction `low_feature_values_predict_positive_class`, and the finding LEADS `check`'s issues; the parametrized test asserts metric_value equality with the (1,0) counterfactual.** The mid-work polarity bug (first draft inverted) is corrected: 'b'<'s' → b=0/s=1, asserted equal to KC6's 0/1 run. GMSC 0/1 pin: int/float/'0'-'1' targets produce identical findings. | ✅ |
| 2. Value-driven identifier tagging (profiler) | String-dtype only, ≥90% distinct of ≥20 non-null values, `_identifier_shaped` shared bar, name-evidence stands below 20 values, numeric columns untouched. **My re-run: Name 100%-unique string column → `identifier` tag; dup screen's key_excluded now includes Name; Ticket/Cabin-shaped sub-90% columns stay untagged (test-pinned).** The 891-row Titanic replica pins KC6's exact measurement: **127 duplicate rows / 16 conflicting-label groups**, key_mode identifier_excluded. | ✅ |
| 3. Dup-key stability at both extremes | `_DUPLICATE_MIN_KEYED_COLUMNS=2`; below 2 surviving keyed columns → full-row-minus-target fallback, disclosed via `key_mode` + honest note. **My re-runs: order_products-shape (both ID columns excluded → 1 keyed column) → ZERO duplicate findings; Santander-shape 60/184 fires in identifier_excluded mode; fallback still catches 10 real full-row dupes with the note — all three directions re-measured.** | ✅ |
| 4. Target-identity datetime leak | `_parse_datetime_epoch` fixed-epoch (no local-tz dependence); regression targets only (binary excluded), ≥30 aligned rows, |r|≥0.999, raw value + every pair difference, later datetime named on negative r; capped at 12 columns. Taxi fixture fires `core_stat_target_identity_datetime_leak` naming dropoff_datetime (r=−1.0); controls silent. | ✅ |
| 5. Entity guard + target-null-share | `detect_entity_panel_columns` now requires ≥5 distinct entities and ≥1.2 rows/entity — **one shared rule, two consumers verified** (`sota_stats` finding + `services/orchestrator_service/verification.py` /verify split-claim + `training_split.py`); 4-entities silent / 5 fires, patient pins intact, vendor_id-2-values silent. `core_stat_target_null_share`: warning >20%, critical >50%; HHP-like 84.21%-null target fires critical naming the target with the transform-destruction message + log1p advice. | ✅ |

**Determinism:** `test_wave3_screens_are_deterministic` + no RNG in the new code (read); byte-identical replay pinned for Titanic and taxi fixtures.

### 2.3 FIX-6 — actions (`dd63f65`, `fix3-actions`) — **PASS (with one methodology artifact, see below)**

**Scope:** `studio/actions/transform.py`, `reshape.py`, new `derive.py`, `actions/__init__.py`, `studio/prep_session.py`, `studio/docs/02_actions.md`, new `tests/test_fix_wave3_actions.py` (42 defs + one 3-case parametrize = 44 tests), `tests/test_studio_actions.py` +5 (the disclosed `test_harness_guarded_flags` pin). **CONTRACTS.md untouched — confirmed.** Worktree clean.

**Claimed counts vs measured:** 1580 claimed → measured **1580 collected = 1567 passed + 12 skipped + 1 failed** (782 s). +44 arithmetic exact. **The single failure is `tests/test_practitioner_review.py::test_chunked_credential_store_round_trips_large_tokens`** — a pre-existing test untouched by this wave, which writes/reads/deletes a **fixed OS-global Windows Credential Manager entry** (`agentml-pytest`). My three worktree suites and the union suite ran concurrently for part of the window, so up to four pytest processes raced the same credential name; the actions run's read collided (`get_password` → None). Evidence it is NOT a wave-3 defect: (a) the test passes in isolation on the same worktree (1.62 s, re-run by me); (b) the identical test passed inside the screens and trainer runs; (c) the **union run — which contains FIX-6's full changeset — ran solo and finished 0-failure**. FIX-6's "0 failures" claim is therefore reproducible on a non-racing run; my measurement deviates only where my own 4-way methodology created the race. Logged as wave-4 test hygiene (§6 item 5).

**All four fixes verified in code (full diff read) and by re-executed fixtures:**

| Fix | Reviewer's evidence | Verdict |
|---|---|---|
| 1. log_transform offset (KC4 §3.3) | `offset` param, default 0 = plain log(x) **byte-identical** (offset 0 takes the untouched legacy expression path in both apply and code(); apply does no arithmetic when offset falsy); offset=1 = log1p, cells ≤ −offset become null; `HARNESS_GUARDED = True` added with the disclosed registry pin. KC4 fixture: offset=1 → zero nulls, every value `== math.log1p(v)` to 1e-15, zeros survive as 0.0; offset=0 → legacy 85 nulls preserved. **My re-run on the union (the cross-batch question): `prep suggest` on an 85%-zero DaysInHospital target proposes `{"column": "DaysInHospital", "offset": 1}` citing the skew screen + KC4 3.3, and `session.apply` keeps every target cell (FIX-6's own end-to-end test asserts the same); strictly-positive Ames-shape target → offset=0 with the KC1 citation.** | ✅ |
| 2. groupby_aggregate nunique (KC4 §3.1) | `nunique` = distinct non-null count (set semantics, deterministic); `_AGG_OPS`, schema, docstring, code() updated; HHP-claims fixture hand-computed (A→3 with P1 repeat deduped, B→1, C→1 null-excluded) with **all existing aggs asserted byte-identical next to it**. | ✅ |
| 3. Derived features (KC7 §3) | New `derive.py`: `datetime_parts` (hour/dayofweek/month; date-only columns drop hour via `_observed_datetime_parts`; collision-validated), `haversine_distance` (R=6371.0 fixed, clamped `a`, symmetric), `datetime_difference` (abs elapsed, unit-scaled, **registered but deliberately never auto-proposed** — pairs with FIX-5's target-identity screen; verified on my taxi probe: zero datetime_difference proposals). Haversine closed-form pinned: (0,0)→(0,90) = R·π/2 exact, atan2 cross-check, Times Square→JFK 21.0–22.5 km; taxi discover path proposes `datetime_parts {pickup_datetime, [hour, dayofweek, month]}` + haversine — **my union re-run confirms both proposals with exactly those params**. `datetime_difference` intentionally NOT harness-guarded. | ✅ |
| 4. Suggest-safety lint (KC5 §3.4 / KC4 WNV) | Sentinel lint (route (a) only; documented route-(b) families never linted): suppression requires flagged value = mode + ≤256 distinct + coarse code/count grid (steps 1/0.5/0.25/0.2/0.1 — 999.99 structurally off-grid) + in-band (within max(1, 10% spread)); Amazon 117961/117906 and WNV NumMosquitos=1 suppressed, HHP dsfs 0.5-mode bonus-pinned; **GMSC 96/98 via BNK-FIND-07 keeps firing verbatim — my union re-run of the real flow confirms: banking route, BNK-FIND-07 finding, `sentinel_to_null {"sentinals": [96, 98]}` proposal.** parse_dates lint: samples must parse in 1900–2100, ≥2 distinct, majority-parse — Amazon code columns and "117961" (year 1179) rejected, "Mar 15, 2020" style still proposed. Disclosed residual confirmed on the union (§6 item 4). | ✅ |

**Determinism:** `test_apply_is_deterministic_and_does_not_mutate` in all three action classes + code-emission pins; offset=0 legacy byte-identity pinned.

---

## 3. Merged-tree simulation (the critical gate)

**Prediction:** collected = 1536 + 38 + 28 + 44 = **1646**; passed = 1524 + 110 = **1634**; skipped 12; failed 0.

**Method:** local `git clone --no-hardlinks` of the main checkout, branch `fix-wave3` at `9139c7b`, merge `be250d8` → `aea1941` → `dd63f65` (all `--no-ff`). **All three merges clean — zero conflicts, zero manual steps** (the file-sets are disjoint; verified three ways: per-commit `--name-only` shows no overlap; each merge applied clean; `git diff 9139c7b 9b7f9ca --name-only` lists exactly the 18-file union, +4713/−112). Merge order is irrelevant (any pair disjoint).

**Result (reviewer's own run, junit-XML parsed):**

| | collected | passed | failed | errors | skipped |
|---|---|---|---|---|---|
| Predicted | 1646 | 1634 | 0 | 0 | 12 |
| **Measured** | **1646** | **1634** | **0** | **0** | **12** |

**Reconciliation: exact, zero difference.** All 110 wave-3 testcases present in the union XML (38 trainer + 28 screens + 44 actions), all green. The union ran solo (743 s), no credential race. The base count (1536/1524/12) is triangulated by three independent deltas + the union arithmetic (not re-run directly, same as R10).

---

## 4. The three cross-agent handoffs — status on the UNION (all disclosed, all unresolved, all mitigated)

### 4.1 FIX-6 → FIX-5: "the skew screen's recommended_action text should gain the offset clause"
**UNRESOLVED** — FIX-5 shipped no change to the skew finding's text (grep + full diff read: no `offset`, no instruction-level log1p guidance in `sota_stat_distribution_skew_and_transforms`' `recommended_action`/note). One nuance worth recording: the finding text DOES contain the literal string "log1p" — but only as the **pre-existing transform label** ("DaysInHospital (log1p / Box-Cox, skew=…)"), which is precisely KC4's trap made flesh: the label said log1p while the registered action was log(x). The label is not the fix.
**Mitigation verified on the union (the operator still sees the offset):** my KC4-shaped probe shows `prep suggest` proposing `{"column": "DaysInHospital", "offset": 1}` with the reason citing `sota_stat_distribution_skew_and_transforms` + KC4 3.3 + log1p; the action catalog carries the `offset` param (min 0) and `02_actions.md` documents it. **The suggest point is where operators act, so the hazard KC4 measured (follow the finding → destroy the target) is defused at the exact decision point — but any consumer reading the finding text directly (harness JSON, check issues) still gets no offset mention.**
**Prescription (wave-4, sota_stats owner):** append the offset clause to the skew finding's `recommended_action` and the `target_transform_recommendation.note` — e.g. "apply as log_transform with offset=1 (log1p) when the target's support contains zeros — plain log(x) nulls non-positive cells (KC4 §3.3)".

### 4.2 FIX-5 → FIX-4: "the target-null-share finding can't flip report.ok on general routes — the wiring lives in trainer.py"
**UNRESOLVED** — grep on the union: zero references to `core_stat_target_null_share` in `studio/trainer.py` or `studio/notebook.py` (FIX-4's diff never touches it). `CheckReport.ok` (notebook.py:78) keys only on `blocked` + blocker-severity issues; findings max out at critical.
**User-visible behavior verified on the union (the disclosed fallback holds):** the critical target-null-share finding **LEADS the check issues list** (`_SEVERITY_ORDER` puts critical at 1, only blockers ahead) — my probe on an ~83%-null target shows `issues[0] = core_stat_target_null_share, severity=critical` on both a neutrally-named fixture and the literal KC4 shape; `report.ok` stays True on the neutral shape (exit 0). On the KC4-named shape (member_id/DaysInHospital) `ok=False` — but only because the PHI gate blocks `member_id` (independent mechanism), while the null-share critical still leads the issues.
**Prescription (wave-4, trainer/notebook owner):** wire the finding into the exit path — minimal form: in `notebook.check()`, treat a critical `core_stat_target_null_share` on the pinned target as `blocked[target] = finding.recommended_action[:160]` (it then flows into `report.ok=False` → CLI exit 2 via cli.py:1410-1412 unchanged), or equivalently raise a synthetic blocker-severity issue keyed on the finding id. This is a deliberate exit-semantics change (today a majority-null target exits 0 on general routes) and should be made consciously, with the wave-2/3 exit tests updated in the same commit.

### 4.3 FIX-6 → FIX-4: "Feature.operation should wire hour_of_day/month/haversine/abs_datetime_difference to derive.py helpers"
**UNRESOLVED (disclosed by both sides)** — union `studio/trainer.py:33`: `operation: Literal["log_abs", "difference", "day_of_week", "lag"]` unchanged; `derive.py`'s module docstring carries the TODO. Verified programmatically: `Feature(name="t", operation="hour_of_day")` still raises ValidationError.
**Mitigation verified on the union (the suggest still proposes them via the actions path):** my taxi-shape probe gets `datetime_parts {pickup_datetime, [hour, dayofweek, month]}` + `{dropoff_datetime, …}` and `haversine_distance {dropoff lat/lon → pickup lat/lon}` proposals; `datetime_difference` correctly NOT auto-proposed.
**Prescription (wave-4, trainer owner):** extend the `Feature.operation` Literal with `hour_of_day`/`month`/`haversine`/`abs_datetime_difference`, implemented as thin wrappers over `derive.py`'s pure helpers (`haversine_km`, `parse_datetime`) so the trainer's discover path and the prep actions can never disagree about the math (mirror of the `parse_datetime` sharing FIX-6 already established for lint/action agreement); keep `datetime_difference` out of auto-discovery for the same target-identity reasons.

---

## 5. The KC-reality regression suite on the union (4 scenarios + integration bonus)

All re-executed by the reviewer's own scenario script on the union tree (20/20 probes passed):

| # | Scenario | Result | Reviewer's measured evidence |
|---|---|---|---|
| 1 | **GMSC-shape** (wave-2 win): 96/98 sentinel + suggestion + logistic direction | **PASS** | Banking route; BNK-FIND-07 fires naming both delinquency columns with the 96/98 pair; `prep suggest` → `sentinel_to_null {"sentinals": [96, 98], "columns": [both]}`; logistic validation AUC raw 0.90756 → sentinel-cleaned 0.92437 (direction preserved; the suite's GMSC byte-identity + direction pins ran green) |
| 2 | **Santander-shape** (wave-2 win): dup-screen catches + storm dead | **PASS** | 60/184 duplicates caught, `key_mode=identifier_excluded`, key excludes `['ID','TARGET']`; num_* storm fixture: `check` ok=True, blocked empty, all 8 num_* count columns in safe_features |
| 3 | **Titanic-shape** (wave-3 wins): Name tagged + Weight-oracle critical on string labels | **PASS** | Name → `identifier` tag on value evidence; dup screen's key_excluded includes Name; the 40-row 's'/'b' Weight oracle → **CRITICAL `core_stat_target_leakage_auroc`, AUROC 0.0**, leads check's issues. Full 891-row 127/16 measurement pinned in the union suite (green). **Bonus union integration:** the string-label leakage now also flows into FIX-6's suggest leakage path — `drop_leakage_columns(['EventId','Weight'])` proposed, impossible on either parent tree alone |
| 4 | **Tiny multiclass** (wave-3 wall): Otto protocol exit 0 | **PASS** | Real CLI: ingest → check → split → train all exit 0; train report: `selected=lightgbm`, `selection_metric=logloss`, 9 classes, sealed logloss 0.5289; `train --verify-run` → exit 0, `status: verified` |

Determinism spot-checks across the union: multiclass JSON round-trip replay (CLI verify + suite pins), native-categorical replay, dup-screen determinism pin, action apply determinism — all green in the union run.

---

## 6. Merge recipe + Fix Wave 4 list

### Merge recipe (verified end-to-end in the temp clone)

```bash
git checkout -b fix-wave3 9139c7b      # common base; main HEAD 8b80455 is docs-only on top (either works)
git merge --no-ff be250d8               # FIX-4 trainer — clean
git merge --no-ff aea1941               # FIX-5 screens — clean
git merge --no-ff dd63f65               # FIX-6 actions — clean; ZERO conflicts (disjoint file sets)
# post-merge gate: python -m pytest --junitxml=r.xml
#   -> 1646 collected / 1634 passed / 12 skipped / 0 failed  (reviewer's measurement, 743 s solo)
```

Order-independent. Recommended merge-commit note: all three cross-agent handoffs remain open by mutual disclosure — see §4 and the wave-4 list.

### Fix Wave 4 list

1. **Skew finding text: the offset clause** (sota_stats, ~9 lines). `libs/harness_core/sota_stats.py:1135-1148` (`recommended_action`) + `:1099-1104` (`target_recommendation.note`). Add the KC4 §3.3 clause: zero-support targets take `log_transform offset=1` (log1p); plain log(x) nulls non-positive cells. Closes handoff 4.1 — the last surface where the finding text can still send an operator into the trap.
2. **Target-null-share exit wiring** (trainer/notebook). `studio/notebook.py:163-172` (issues assembly) + `CheckReport.ok` at `:78`; consumer `studio/cli.py:1410-1412`. Map a critical `core_stat_target_null_share` on the pinned target into `blocked` (or a blocker-severity issue) so general-route `check` exits 2 — the exact KC4 "check stayed green" residual. Closes handoff 4.2.
3. **Trainer derived-feature vocabulary** (trainer). `studio/trainer.py:33` (`Feature.operation`) + the discover path; implement `hour_of_day`/`month`/`haversine`/`abs_datetime_difference` over `studio/actions/derive.py`'s pure helpers (single source of math). Closes handoff 4.3; KC7 measured +0.112 sealed RMSLE from haversine + hour-of-day alone.
4. **Chronological-split suggestion lint** (prep_session, FIX-6's disclosed residual — confirmed still present on the union). `studio/prep_session.py:1052-1062`: `time_column` takes the first datetime-dtype column with no sample check; a profiler-mistyped code column can still key the split proposal. Gate on the existing `_temporal_samples_look_like_dates` helper (same fix shape as the parse_dates lint).
5. **Test hygiene: the credential-store race** (pre-existing, exposed by parallel runs). `tests/test_practitioner_review.py:153-163` writes/reads/deletes the fixed OS-global credential name `agentml-pytest` with no per-process namespace — concurrent suites race (my actions-worktree run's single failure). Namespace per process (e.g. `agentml-pytest-<pid>`) or mark the test exclusive.
6. **(Observation, not a defect)** FIX-5's string-label fix means the AUROC/collinearity/TE-fingerprint/imbalance screen families now run on ANY two-valued target — expect the string-label critical (and its `drop_leakage_columns` suggest proposals, verified on the union) to appear in more check outputs by design; downstream consumers of harness JSON should not be surprised.

---

## 7. Honest limitations of this review

- **The base suite (1536/1524/12 @ `9139c7b`) was not re-run directly.** It is triangulated: all three worktree deltas imply it exactly (1574−38, 1564−28, 1580−44) and the union implies it (1646−110, 1634−110), matching the committed wave records.
- **The headline acceptance numbers are fixture numbers, not real-mirror numbers** — Otto sealed logloss 0.43368, Amazon 0.8230/0.7790, WNV 0.5668/0.5446, HHP 1.03877/0.92941/0.91613 are the implementers' synthetic-fixture measurements (disclosed in FIX-4's deviations 2-3); the suite pins behavior + direction, and the big numbers live in reports/comments. I reproduced the protocols and mechanisms with my own fixtures (Otto CLI exit 0 with sealed logloss 0.5289, GMSC direction, KC4 offset flow, Higgs oracle) and ran the implementers' fixtures green inside the union suite — I did not re-download the multi-GB Kaggle mirrors to chase exact decimals.
- **The FIX-6 worktree run's single failure is a methodology artifact** — my three worktree suites + union ran partly concurrent, and four pytest processes raced one OS-global credential entry. I verified it three ways (isolation pass, other suites' copies green, solo union 0-failure), but I cannot prove the implementer's own "0 failures" run conditions; if CI runs suites in parallel on one Windows host, item 5 above will bite again.
- **Suites ran once each**; single-run determinism of the suites themselves is not asserted (the in-suite determinism/replay pins — which I read and ran green — cover the code paths). The three worktree suites ran 3-way concurrent (774-1016 s); the union ran solo (743 s); durations are indicative, not benchmarks.
- **My regression fixtures are synthetic replicas**, not the real mirrors (Titanic 120-row compact probe vs KC6's 891-row 127/16 measurement — the exact 127/16 is pinned in the union suite, which I ran, not re-measured by hand; order_products probe vs KC7's 1.38M-row duckDB-verified zero-dup table).
- **The handoff verdicts in §4 are negative claims** ("no wiring exists") backed by grep across the union tree + full diff reads of the owning files; a wiring that lived somewhere I did not grep (e.g. a services/ consumer) would escape — though the handoffs' owning files (trainer.py, notebook.py, sota_stats.py) were diff-read in full.
- **Side effects disclosed:** junit XMLs, the scenario script, fixtures and the union clone live only in `%TEMP%\opencode\r11\` (and pytest's `.pytest_cache` in the union clone); no worktree file was touched; the main checkout gained exactly this file.
