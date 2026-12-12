# Fix Wave 3 — TRAINER CORE Report (multiclass wall, categoricals, selection metrics, objectives, escape + budget)
**Agent:** FIX-4 implementer · **Session:** ses_d96e89dc3ffeDH7Ye3JaChfVMB
**Worktree:** `fix3-trainer` · **Commit:** `be250d8` on base `9139c7b` — tree clean, no push, no merge.
**Status:** ✅ COMPLETE — suite 1536 → **1574 (+38), 0 failures**, zero existing tests modified.

**Files:** `studio/trainer.py` (all five fixes), `studio/notebook.py` (2 minimal integration points, disclosed), 5 new test files. Untouched: sota_stats/profiler, prep_session, datalake, cli, harnesses, multiclass.py, training_split.py (see deviation 1).

---

## Fix 1 — Multiclass in the governed trainer (KC5 §3.2, THE WALL)
**Implementation:** `task="classification"` accepts 3+ classes by label-count auto-detection — `_target` maps k>2 sorted labels to int64 index codes; boosted candidate trains LightGBM `objective=multiclass` + `num_class`; selection by multiclass log loss; `scores()` gains `logloss`/`accuracy`/`brier_macro`/`per_class_brier` (+class_support); naive = class-prior vector; logistic reports `unavailable_multiclass`; constant artifacts carry the prior vector; `predict_with_report` emits per-row class-probability vectors. Binary (k=2) path byte-identical.
**Acceptance measured:** full Otto protocol through the real CLI: ingest → check (exit 0) → split → train → **exit 0, `selected=lightgbm`, `selection_metric=logloss`, 9 classes, sealed log loss 0.43368** (vs class-prior ~2.1998 — matching KC5's 1.94485 real-data shape); `train --verify-run` byte-identical JSON-round-trip replay.

## Fix 2 — Dtype-aware categorical encoding (KC5 §3.7)
**Implementation:** `_integer_nominal_codes` routes integer columns to the categorical path only when all observed values integral, 2≤distinct≤1000, distinct<5% of rows, and values NOT packed on their integer scale (median consecutive-gap ≤1 ⇒ count/ordinal stays numeric — keeps GMSC counts/age numeric). Routed columns keep one-hot top-16 AND feed LightGBM natively (`categorical_feature`, `native_categorical=True` default); artifact carries the categorical stamp so replay/monitor/notebook rebuild the exact matrix.
**Acceptance measured:** Amazon-like fixture (9 role columns, 6-digit codes): **sealed AUC native 0.8230 ≥ numeric-path 0.7790 (+0.044 — stronger than KC5's +0.016, same direction)**, native replay byte-identical. **GMSC: the run is byte-identical to the pre-fix (heuristic-disabled) encoder** — the guarantee behind KC2's 0.65040/0.80555 anchors; fixture pins reproduce the cleaning direction (0.74745 raw / 0.78951 cleaned).

## Fix 3 — Selection-metric options (KC4 §3.4)
**Implementation:** `selection_metric` ("auto" default → resolves to historical brier/mae/logloss, defaults byte-identical; report records the resolved metric); "auc" (binary), "rmse" (regression), "logloss" (multiclass); invalid combos fail loudly with the KC4 citation before any fit. AUC selects by the HIGHER score (a direction bug caught mid-implementation — first draft compared all metrics downward).
**Acceptance measured:** WNV-like temporal fixture (~5.2% prevalence): naive brier 0.0507 < lightgbm 0.0557 (KC4's exact tension) with lightgbm inner AUC 0.7409; default brier keeps current behavior (linear, 0.0502); **`selection_metric="auc"` ships lightgbm; auc-run sealed AUC 0.5668 > default-run 0.5446**. Both replay byte-identically.

## Fix 4 — Configurable regression objective (KC4 HHP §3.4)
**Implementation:** `boosting_objective` ("regression_l1" default unchanged | "regression" L2 | "tweedie" with `tweedie_variance_power`, default 1.5); classification configs fail loudly; recorded config replays exactly.
**Acceptance measured:** HHP-like zero-inflated fixture (~80.4% zeros, log1p target): L1 GBM **wins inner MAE while losing inner RMSE — KC4's exact selection mismatch** — and sealed RMSE-of-log1p: **L1 1.03877 > L2 0.92941 > tweedie 0.91613**. Direction pinned; all three replay byte-identically; default L1 unchanged.

## Fix 5 — confirmed_features escape + pre-work budget accounting (KC5 §3.5, KC7 §2)
**Implementation (a):** `leakage_exclusions` skips `what_to_ignore` domain-rule columns present in `confirmed_features`; `confirmed_policy_overrides` reports each override (column + the policy's own reason) into warnings. `notebook.check` passes no confirmed — **check's exit-2 list untouched**. **(b):** `prework_seconds` (harness payload + profiler + adversarial validation, measured before the first candidate fit) surfaced in the report + a starvation-style warning when pre-work alone exceeded budget. Design: candidate deadline always started at run start (pre-work already ate the budget); the missing pieces were the visible line item + the named warning (screens stay ungated — timing them out would break replay determinism).
**Acceptance measured:** MGR_ID fixture (17%-unique manager — only the domain rule blocks it): without confirmation the exact pre-fix ValueError; **with `confirmed_features=["MGR_ID"]` trains with MGR_ID**, warning cites the policy + KC5 + "check's exit-2 policy list is unchanged"; replay OK; check verdict ok=False, blocked=['MGR_ID'], CLI exit 2. Pre-work: wide fixture at micro budget fires the KC7-named warning; no false warnings at healthy budgets (wave-2 pin unaffected).

## Honest deviations
1. **No manifest task hint needed** — multiclass derives from observed label count; `training_split.py` untouched (KC5 anticipated a manifest change; the minimal design avoids it).
2. Otto accepted on the synthetic fixture (explicitly allowed; the fixture reproduces the protocol, the prior floor ~ln(9), and the GBM-beats-prior shape).
3. GMSC pins structural — byte-identity of GMSC-shaped runs vs the pre-fix encoder is a stronger guarantee than a sampled AUC; fixture prevalence ~30% for pin stability (documented).
4. WNV nuance: default-brier ships linear (brier 0.0502 < naive 0.0507), not literally the constant; the constant-beats-GBM tension is pinned and "auc ships the GBM" holds exactly.
5. `native_categorical` defaults True (KC5 measured native +0.016); one-hot-only opt-out implemented. `notebook.py` touched for two required integration points (native matrix flag + `_feature_blocks` widths) — outside strict ownership but outside do-not-touch; without it the notebook importance fast-path would crash on the new artifact kind.
6. One AUC direction bug caught and fixed mid-implementation; covered by the WNV pins.
