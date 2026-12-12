# Fix Wave 4 — WIRED BATCH REPORT (the four R11-prescribed cross-agent wirings)
**Agent:** Fix wave 4 implementer (subagent) · **Worktree:** `fix-wave4` · **Base:** merged main @ `6e4e5d6` (1646 collected, 0 failures)
**Prescriptions:** `docs/research/2026-practitioner-research/kaggle-reality-check/fixes/R11_FIX3_REVIEW.md` §4 (handoffs 4.1/4.2/4.3) + §6 items 1-4.
**Status:** ✅ COMPLETE — suite 1646 → **1664 (+18), 0 failures**, zero regressions. No push, no merge.

---

## Fix 1 — Skew finding text: the offset clause (R11 §4.1 / §6 item 1; sota_stats owner)
**Files:** `libs/harness_core/sota_stats.py` (skew screen's `target_transform_recommendation.note` + `recommended_action`).
- The label said "log1p / Box-Cox" while the registered action was log(x) — KC4 §3.3's trap verbatim. Both text surfaces now name the `log_transform` action's **offset parameter**: `offset=1` (log1p) when the target's support contains zeros — "log1p preserves them, while plain log(x) (offset=0) nulls every non-positive cell (KC4's 84.52%-zero DaysInHospital went 84.52% null while check stayed green)" — and `offset=0` on strictly-positive targets (KC1's SalePrice shape). Citation: KC4 HHP 3.3.
- **Acceptance measured:** HHP-shaped zero-inflated target (76 rows, 84% zeros) → `recommended_action` and the note name `offset=1`, `log1p`, the zero-preservation caveat and KC4; Ames shape (strictly positive) → the clause reads sensibly naming `offset=0` as its convention, and the wave-1 pins (`log_transform` + `SalePrice` named, `registered_action`/`targets` shape) survive. No pinned test asserted the old exact text (verified by grep) — no pins forced.

## Fix 2 — Target-null-share → exit-path wiring (R11 §4.2 / §6 item 2; notebook owner)
**Files:** `studio/notebook.py` (`check()`, after the issues assembly).
- A CRITICAL `core_stat_target_null_share` finding on the pinned target now maps into `blocked[target]` (reason prefixed with the finding id), flowing into `report.ok=False` → CLI exit 2 via the unchanged `cli.py` path. **Scoping is documented in-code:** this is the ONE finding wired into the exit path; every other finding keeps the findings-only contract (reported in `issues`, never flipping `ok`), and the 20-50% warning tier of this very screen stays findings-only.
- **Acceptance measured (KC4's exact scenario):** post-log(x) 84.2%-null target → `check` exits 2 through the real CLI, the finding LEADS `issues` (`critical` severity), the target appears in `blocked` with the log1p remedy; 25%-null target → warning-tier finding, exit 0, `blocked` empty; clean target → silent, exit 0; a >20%-null FEATURE alone never touches the exit; a taxi-shaped target-identity datetime-leak finding still reports without flipping `ok` (the general contract pinned by test).

## Fix 3 — Feature.operation wiring for the derived features (R11 §4.3 / §6 item 3; trainer owner)
**Files:** `studio/trainer.py` (`Feature` Literal + `columns` max 2→4, `_derive`, `_validate_features`, `_propose_features`, new `_latlon_feature_pairs`); docs in `studio/docs/05_mcp_cli.md`; `studio/actions/derive.py` module docstring (TODO → done).
- `hour_of_day` / `month` / `haversine` / `abs_datetime_difference` are thin wrappers over derive.py's SAME pure helpers (`parse_datetime` via the `studio.actions` export, `haversine_km`), so trainer-derived features and prep actions cannot disagree about the math. Arity map: haversine 4 columns (lat_a, lon_a, lat_b, lon_b), the two difference ops 2, others 1; the datetime-sourced ops (`day_of_week` + the three new datetime ops) may read the manifest's protected time column (day_of_week's long-standing allowance, now shared).
- Discover path (`_propose_features`) now emits `discovered_hour_of_day_N` / `discovered_month_N` (from the time column when every sampled distinct value parses as a datetime spanning ≥2 distinct stamps — integer event-day or constant keys propose nothing) and `discovered_haversine_N` (from lat/lon feature-name pairs, prep_session's shared `_LAT_LON_SUFFIX_RE` rule). **`abs_datetime_difference` is deliberately never auto-proposed** (KC7: trip_duration ≡ |dropoff − pickup| — the target-identity leak; same rationale as prep's suggest).
- **Acceptance measured:** taxi-shaped manifest, `Feature(operation="hour_of_day", columns=["pickup_datetime"])` builds the exact columns `derive.datetime_parts` builds (asserted equal row-by-row, including unparseable→None); haversine and abs_datetime_difference byte-identical to the `haversine_distance` / `datetime_difference` actions (default seconds); the four pre-existing operations pinned to their pre-wave-4 values (incl. `lag`); wrong arity / target-source specs still raise the intake error; end-to-end `train_baseline` with the new derived features trains and `verify_training_run` replays byte-identically.

## Fix 4 — Chronological-split residual (R11 §6 item 4; prep_session owner)
**Files:** `studio/prep_session.py` (new `_samples_support_chronological_split` + `_YEAR_LIKE_CODE_RE`; gate in the split-suggestion column scan).
- FIX-6's disclosed residual, R11-confirmed on the union: the split suggestion keyed on a datetime-typed CODE column (the profiler types 6-digit YYYYMM codes datetime — reproduced: `role_rollup1` dtype `datetime`, samples `'117961'…`, pre-fix proposal `split_train_test(time_column='role_rollup1')`). The gate mirrors the parse_dates lint: the temporal column's samples must parse as plausible dates spanning ≥2 distinct dates, and year/period-shaped codes (`2011`, `201101`, `1179Q1`…) additionally need ≥2 distinct years; a failing candidate is skipped so a later, genuinely date-valued datetime column can still key the proposal.
- **Acceptance measured:** Amazon-like fixture (datetime-typed code column) → **no chronological split proposal** (pre-fix: keyed on `role_rollup1`); all-same-date datetime column → none; year-like period codes within one year → none (robust whether or not the quirky strptime parses fire); a real temporal column spanning dates → proposal still fires (`time_column='event_time'`); code column preceding a real temporal column → proposal keys on the real one.

---

## Pins updated (disclosed)
- `tests/test_fix_wave3_actions.py::TestTrainerDerivedVocabularyUnchanged` docstring only (the "trainer-side TODO" it carried is done; the byte-identity pin itself is unchanged and still runs green).
- No other pre-existing test was modified: grep confirmed no pinned test asserts the skew finding's exact text, and no test pins the old split-suggestion behavior on code columns.

## Deviations disclosed
- `blocked[target]` reason uses `recommended_action[:300]` (matching the issues field's action cap) instead of R11's sketch `[:160]` — the truncation at 160 cut the log1p remedy out of the message; the finding-id prefix + 300-char cap keeps the remedy readable.
- `studio/actions/derive.py` + `tests/test_fix_wave3_actions.py` docstrings updated (the trainer-side TODO they carried is resolved by this wave); `studio/docs/05_mcp_cli.md` derived-operations sentence updated to name the new vocabulary. No behavior change in any of the three.

## Tests
- New: `tests/test_fix_wave4.py` — 18 tests (2 skew text, 4 exit wiring, 6 trainer vocabulary, 6 split lint), all deterministic, no new dependencies, no parametrize.
- Suite: before **1646 collected = 1634 passed + 12 skipped, 0 failed** (clean snapshot of base `6e4e5d6`, junit-XML parsed); after **1664 collected = 1652 passed + 12 skipped, 0 failed** — exactly 1646+18.
