# Fix Wave 2 — Report (duplicate-row identifier key fix + budget-starvation warning)
**Agent:** Fix Wave 2 implementer · **Session:** ses_d98ed36d7ffeMIth4ciTDuytQO
**Worktree:** `fix-wave2` · **Commit:** `444b5f0` on `b87a391` (no push, no merge) · Files: `libs/harness_core/sota_stats.py`, `studio/trainer.py`, new `tests/test_fix_wave2.py`
**Status:** ✅ COMPLETE — 1526 → **1536 tests (+10), 0 failures**; real Santander mirror now reproduces KC3's exact numbers

---

## Suite counts
Before (clean b87a391): **1526 / 1514 / 0 / 12** (395s) → After (444b5f0): **1536 / 1524 / 0 / 12** (430s). Disclosure: first baseline attempt aborted and re-run clean (sources edited mid-run would have made it mixed); after-suite overlapped the Santander probe tail (budget-sensitive tests have 3-4 orders of magnitude margin or monkeypatched clocks).

## Bug 1 — duplicate-row screen blinded by identifiers (KC3 §3.5b)
**Fix:** the screen's row key now excludes profiler-identifier columns (dtype or tag) **and** the target; keyed groups with >1 distinct label are counted and reported in the finding's evidence (`metric_value.conflicting_label_groups`, interpretation + action text). Threshold/severity unchanged. Sibling trace: `:1395` was the **only** row-hash-for-duplication site in sota_stats; `dedupe_rows` action and `shift.py` twin screen are outside ownership, untouched.

**Tests (5):** ID-modulo detection (60/184, was 0), conflicting-label groups (20 dups + 20 conflicts), classic no-exclusion behavior byte-identical, identifier-only variance silent, GMSC/Ames shapes silent.

**Acceptance measured:**
- **Real Santander mirror (76,020×371): screen now FIRES with duplicate_rows=4,940 (6.5%), conflicting_label_groups=133, key_excluded=['ID','TARGET'] — KC3 §3.5b's exact numbers, reproduced by independent recount AND the real profiler+SOTA path** (pre-fix: silent).
- **Real Ames (1,460×81): 0 dups, silent — unchanged.**
- **Real GMSC (150,000×12): 646 ID-modulo dup rows (0.43%) + 37 conflicting groups — below the 2% threshold, screen silent exactly as before.** Honest note: not literally "single-dup" modulo row_id, but below threshold either way.

**Honest deviations:** (1) the degenerate exemption now requires variance among *keyed* columns — old code could fire on constant-features+varying-target tables; now silent (no suite test pinned the old behavior). (2) Conflict count surfaces only when the finding fires; conflicting rows count toward `duplicate_count` since the target left the key. (3) "Exact duplicates across all columns" wording retained only when nothing is excluded; otherwise the interpretation names excluded columns.

## Bug 2 — budget starvation silent (KC3 §3.4)
**Fix:** after selection, any non-naive candidate with status `timed_out` appends a deterministic warning to the report's `warnings` list: `candidate(s) timed out at budget_seconds=10 (linear) — the selected model may be a budget artifact; raise budget_seconds or reduce features`. CLI surfaces it via existing `_cmd_train` stderr printing. Never blocks, never auto-raises. `final_refit_timed_out` keeps its own dedicated fallback_warning (no double-warn); `unavailable` deliberately not warned.

**Tests (5):** exact-text warning pin (monkeypatched TimeoutError) + verify_training_run replay of the starved report; raised-budget → no warning; normal fixture → no warning; **real wall-clock timeout** (`budget_seconds=1e-6`); CLI end-to-end (stderr + JSON).

**Acceptance measured (R10's 2,000×220 wide replica, real wall clock):**
- Default budget 10s: `linear` timed_out, naive selected, test AUC 0.5000, **warning present naming `linear` + `budget_seconds=10`** (R10 pre-fix: same starvation, zero warnings).
- Raised budget 300s: `linear` completed (val AUC 0.5084 on pure-noise features), no starvation warning. Naive still won brier selection there — exactly why the warning is conditioned on `timed_out` status, not on naive being selected.
