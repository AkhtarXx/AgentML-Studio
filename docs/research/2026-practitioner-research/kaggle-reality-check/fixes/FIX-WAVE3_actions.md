# Fix Wave 3 — ACTIONS Batch Report (log1p offset, nunique, derived features, suggest-safety lint)
**Agent:** FIX-6 implementer · **Session:** ses_d96e89dc2ffdibVcrOIsX8M6gj
**Worktree:** `fix3-actions` · **Commit:** `dd63f65` on base `9139c7b` (no push, no merge).
**Status:** ✅ COMPLETE — suite 1536 → **1580 (+44), 0 failures**, zero regressions.

---

## Fix 1 — log_transform `offset` (KC4 §3.3, the log-transform trap)
**Files:** `studio/actions/transform.py`; suggest wiring in `studio/prep_session.py` (step 1c); docs in `studio/docs/02_actions.md`.
- `offset` param, default 0 = plain `log(x)` — **byte-identical**; `offset: 1` = log1p; catalog/docstrings cite KC4 §3.3.
- **Acceptance measured:** KC4's exact scenario as a fixture (85% zero `DaysInHospital`): `offset=1` → **zero nulls created**, every value `== math.log1p(v)` to 1e-15; default offset=0 → legacy 85 nulls preserved (explicit regression test). Real flow: `prep suggest` proposes `{"column": "DaysInHospital", "offset": 1}` citing the skew screen + KC4; applying through the guarded session passes with zero target nulls. Strictly-positive skewed target (KC1 Ames shape) → `offset=0` proposed.
- **Deviation disclosed:** the skew screen's `recommended_action` text lives in sota_stats (agent FIX-5's file — untouched). The offset mention reaches operators through FIX-6's surfaces: the action catalog, the prep-suggest proposal + reason, and 02_actions.md. FIX-5 should add the offset clause to that finding's text.

## Fix 2 — groupby_aggregate `nunique` (KC4 §3.1)
**Files:** `studio/actions/reshape.py`; docs.
- `nunique` = distinct non-null count per group (set semantics, deterministic); `_AGG_OPS`, schema, docstring updated.
- **Acceptance measured:** HHP-like claims fixture — groupby member, nunique over provider: A={P1,P2,P3}→3 (P1 repeat deduped), B→1, C→1 (null excluded), hand-computed; **all existing aggs byte-identical** (sum/mean/count/min/max asserted exactly next to nunique).

## Fix 3 — Derived-feature vocabulary: haversine + datetime parts (KC7 §3)
**Files:** new `studio/actions/derive.py` (`datetime_parts`, `haversine_distance`, `datetime_difference`; `EARTH_RADIUS_KM = 6371.0` fixed); registration in `studio/actions/__init__.py`; suggest wiring; docs.
- **Acceptance measured:** taxi-like fixture: the discover path proposes `datetime_parts {pickup_datetime, [hour, dayofweek, month]}` and `haversine_distance {dropoff→pickup lat/lon}`; applied + hand-verified — 2011-01-01 → hour 0, dayofweek 5, month 1; haversine verified by closed form ((0,0)→(0,90) = `R·π/2` exact), the atan2 cross-check, and **Times Square→JFK ≈ 21.73 km sanity**. Date-only columns get parts without `hour` (constant-0 rule). Existing trainer derived ops pinned unchanged.
- **Trainer-side TODO (disclosed, not implemented — trainer.py owned by FIX-4):** `Feature.operation` still names only `log_abs/difference/day_of_week/lag`; wire `hour_of_day`/`month`/`haversine`/`abs_datetime_difference` to derive.py's pure helpers when trainer re-opens.
- **Design choice disclosed:** `datetime_difference` registered but **deliberately never auto-proposed** — suggesting it on taxi would manufacture duration ≡ |dropoff − pickup|; it pairs with FIX-5's target-identity screen.

## Fix 4 — Suggest-engine safety lint (KC5 §3.4, KC4 WNV §3.2)
**Files:** `studio/prep_session.py` (lint helpers `_dominant_value_is_legit_code`, `_values_on_code_grid`, `_temporal_samples_look_like_dates`; wiring in `_numeric_sentinel_suggestions` route (a) + suggest step 5).
- **Sentinel lint** (route (a) only; route (b) documented marker families never linted): suppression requires flagged value = true mode + small-set (≤256 distinct) + coarse code/count grid (steps 1/0.5/0.25/0.2/0.1 — 999.99 structurally off-grid) + in-band (within max(1, 10% of support-spread) of the rest).
  **Acceptance measured:** Amazon-like fixture (117961 @ 66%, 117906 @ 70%) → **no sentinel_to_null on the modes**; WNV-like (NumMosquitos mode=1 @ 23%, counts 1..46) → **no erasure proposal**; bonus: HHP dsfs_recent=0.5 mode (the other KC4 miss) also suppressed. **Kept firing (pinned): GMSC 96/98 via BNK-FIND-07 with [96, 98] pre-filled — the wave-2 win preserved; 999-capped rate, −999, 999.99, wide-support markers all still fire.**
- **parse_dates lint:** temporal dtype/tag alone insufficient — samples must actually parse inside 1900–2100, span ≥2 distinct dates, majority-parse. **Acceptance measured:** Amazon-like code column (profiler genuinely types it datetime via YYYYMM-shaped values — KC5's exact mechanism reproduced) → **no parse_dates**; "117961" parses to year 1179 → rejected; "Mar 15, 2020"-style strings still propose (pinned).
- **Residual disclosed:** the chronological-split suggestion can still key on a datetime-typed code column (seen in the Amazon-like fixture) — root cause is the profiler's dtype assignment (FIX-5's file), out of scope; suggest-side gating noted as follow-up.

## Pins updated (disclosed)
- `tests/test_studio_actions.py::test_harness_guarded_flags` — added `log_transform`, `datetime_parts`, `haversine_distance` (`datetime_difference` intentionally unguarded).
- `studio/docs/02_actions.md` — table 30 → 33 actions; lint note. CONTRACTS.md untouched.
