# Fix Wave 5 — TRAINER Batch Report (max_delta_step, divergence/prior warnings, derived-multiclass crash, rare-class, year)
**Agent:** FIX-7 implementer · **Session:** ses_d95b739c5ffefITu01RVoiatHv
**Worktree:** `fix5-trainer` · **Commit:** `d165e47` on base `53945e9` (no push, no merge) — 6 files, +1004/−14.
**Status:** ✅ COMPLETE — 1664 → **1683 (+19), 0 failures**; binary/regression paths byte-identical.

---

## The six fixes (each measured)
1. **max_delta_step=0.9 multiclass default (THE one-line fix):** SF-shaped 39-class fixture: old config inner **19.10 vs naive 2.577** (train loss RISING; at n=60k the KC11 ladder reproduces digit-for-digit: 13.87 vs 13.72); **new default inner 0.325 < naive → lightgbm selected end-to-end, sealed 0.367, zero warnings, byte-identical replay.** Binary/regression params byte-identical (structural pin). The multiclass LightGBM params change is the disclosed pin-break — the fix IS the point.
2. **Divergence warning:** fires on the KC11-v2 shape (completed lightgbm inner 2.932 > prior 2.662) naming the candidate, both numbers, the max_delta_step remedy, KC11 citation; never blocks; **silent on healthy runs.**
3. **Prior-ship warning:** KC10-shaped default config fires "multiclass pool degenerated to the class prior — set boosting: true or raise budget"; silent when any candidate completed.
4. **Derived+multiclass crash fixed:** the IndexError (trainer.py:1542→587) shape now completes — linear/derived report `unavailable_multiclass`; **derived specs route through the k>2 LightGBM** (recorded in the artifact); discover+multiclass reports unavailable, no crash.
5. **Rare-class policy:** default = same hard fail pinned; `exclude` → trains with `{'TREA': 6}` disclosed (0 train/6 test rows); `merge` (R1/R2/R3→`__OTHER__`) and tiny-bucket-exclusion verified; missing labels never touched.
6. **`year` calendar part:** `datetime_parts` default proposes `{col}_year` on the Bike-like fixture (2011/2012 span); trainer `year` op == action math; discover emits (span-sample rule — single-year fixtures propose nothing); end-to-end discover replays.

## Deviations (disclosed)
- Fix 4: `config.derived` rides the k>2 LightGBM candidate only; discovered proposals do NOT ride it (minimal scope, honestly reported unavailable).
- Fix 5: class counts over both partitions (the existing no-unseen-label contract already reads test labels); a still-rare merge bucket is excluded.
- Fix 6: year proposal gate uses a 5-position spanning sample (first-5-distinct can't see year changes on chronological data).
- Fixtures: divergence fixture uses a rare-floor of 8 rows/class so 39 classes survive deterministically at test scale (the true 6-row TREA exercised by fix-5's fixture).
