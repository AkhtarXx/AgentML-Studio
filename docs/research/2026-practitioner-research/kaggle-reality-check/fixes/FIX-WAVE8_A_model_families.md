# FIX-WAVE8_A — Model Families (XGBoost, Random Forest, Ensembling, TS Classics)
**Commit:** `7ff2aaa` (base 35ff135, worktree wave8-a-model-families) · **Tests:** 1764 → 1799 (+35) · Independent review: R14
**Directive source:** the product owner's explicit list — "real models — XGBoost, Random Forest, time series models, ensemble learning, bagging and boosting"

## The eight fixes, each priced by a campaign measurement

| # | Fix | Knob | Acceptance (measured) | Campaign evidence |
|---|---|---|---|---|
| 1 | **XGBoost arm** | `boosting_xgb` | Fits/competes/wins on interaction fixture; booster-JSON artifact; byte-identical replay; exact `unavailable_xgboost (extra not installed)` status (mocked, always-run); `boosting-xgb = ["xgboost>=2.7,<4"]` extra pinned | 20+ winner solutions (Allstate fair(0.7), Prudential 7×XGB) |
| 2 | **Random Forest arm** | `random_forest` | 300 trees / msl=2 / n_jobs=1, seed asserted FROM THE UNPICKLED estimator; pickle byte-deterministic cross-process; graceful sklearn-absent | CTP stack, Allstate 2nd "no innate hierarchy" |
| 3 | **Ensembling tiers** (mutually exclusive, loud) | `ensemble_bagging` (≤8 seed-list) · `ensemble_blend` (convex, pairwise coordinate descent) · `ensemble_stack` (logistic/linear/softmax level-1) | bagging=3 → genuinely seed-distinct refits averaged; blend weights w≥0/Σ1 recorded; stack coefficients recorded incl. multiclass (n,k); archived-member fallback replays; naive-degenerate skips with warning; default-off byte-identical; ensembled reports verify AFTER A JSON ROUND-TRIP | KC13b: "the remaining 0.0042 is ensembling"; Porto 6-blend; Allstate 81-stack |
| 4 | **TS classics** | `timeseries_classics` (opt-in — deviation, below) | All four arms (per-entity mean/median, seasonal-naive, drift) complete on the Rossmann shape; **`ts_entity_mean` WINS inner selection — KC15 reproduced at fixture scale**; deploy via `predict_with_report(history=…)`; honest `unavailable_ts_no_entity`/`ts_not_chronological` | KC15: per-store-mean lookup 0.2916 beat our raw 0.4102 |
| 5 | **Binary logloss** | `selection_metric="logloss"` (binary) | Joins the allowed set; shared `_picked_logloss`; conditional `include_logloss` threading keeps the wave-3 "logloss not in default binary scores" pin | KC12: "the one competition whose metric IS logloss" |
| 6 | **String code maps** | (native path, string columns) | KC12 shape pinned **469 → 79** wide (26 hex columns → sorted-level codes, top-1000 cap, tail→missing_code); raw-string-first lookup keeps int columns byte-identical | KC12: 469-col matrices killed 1M locally |
| 7 | **Capacity knobs** | `boosting_rounds` (10-2000) / `boosting_leaves` (7-255) | Defaults exactly 120/31 (byte-identical); feed the refit tiers | KC15: "fixed 120×31 single-threaded" |
| 8 | **Time-aware refit tiering** | (automatic, before any downscaling) | Full-capacity estimate (inner wall × row-ratio × **1.5×** disclosed factor); **Porto shape keeps 120/31 with `decision:"time_headroom"` recorded — the −0.0098 Gini regression disappears by construction; CTP keeps wave-7's 40/15**; jitter disclosed; "replayed, never re-decided" in artifact+report+warning with W4-B citations | W4-B: 1896s budget unused at 40/15; KC14 CTP: unrunnable at 120/31 |

## Deviations (all disclosed in-batch)
1. `timeseries_classics` is opt-in (spec named no field) — auto-join would flip pinned wave-7 Rossmann-shape selections where classics demonstrably win, violating the untouched-tests constraint; matches the pool's own `boosting`/`boosting_xgb`/`random_forest` pattern.
2. Width honesty: spec's "~66 cols" undercounted missing-flag slots; the asserted arithmetic is 469 → 79.
3. Two wave-7 tests adjusted (authorized — they pinned cell-tier-only behavior): `test_plan_boost_refit_full_vs_fallback_decision` now pins the three-way decision tree (time_headroom/cell_tier/fallback, W4-B/KC14 shapes); `test_budget_scaled_refit_disclosed_and_replayed` pins time-headroom with same-prediction-hash-as-untripped.
4. Conditional logloss (see #5).
5. **Known limitation (out of ownership):** `monitor.py` reads `artifact["model"]` member-0 — PSI on ensembled runs sees the selected member only; `verify_training_run` replays ensembles fully. One-line follow-up queued.
6. The numerai wall-clock flake fired in the after-run (38.5s prework vs 10s budget; suite 1:18 vs 0:41 baseline) — stash-proven identical on unmodified baseline; environmental.
