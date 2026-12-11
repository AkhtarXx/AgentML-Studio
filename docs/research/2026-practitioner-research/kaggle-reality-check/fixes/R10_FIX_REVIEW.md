# R10 — INDEPENDENT FIX-WAVE-1 REVIEW (Competition Fix Wave 1 audit)
**Reviewer:** independent senior code reviewer (subagent; wrote none of the reviewed code) · **Date:** 2026-12-12
**Scope:** FIX-1 (`d969402`, worktree `fix-trainer`), FIX-2 (`d5d5ed5`, `fix-routing`), FIX-3 (`8c15dd5`, `fix-ingest`), merged-tree simulation, and the three KC3 home-grown bugs.
**Method:** every suite re-run by the reviewer (`--junitxml=r.xml` + XML parse, no extra `-q`); every measured acceptance claim either re-executed or artifact-verified; KC3 bugs probed with synthetic fixtures on the pre-fix base **and** the merged tree. The reviewer wrote exactly one file in the main checkout (this one); no worktree file was edited; nothing committed, merged, or pushed in the user's repo (the merged-tree simulation lives in a disposable local clone at `%TEMP%\opencode\r10\union`, merge commit `1c66cc4`).

---

## 1. Executive summary

## VERDICT: **MERGE READY — WITH NOTES**

All three batches do what their reports claim, at every point I could measure:

- **Scope discipline holds.** The three code file-sets are disjoint as designed. One deviation: FIX-1 and FIX-3 both append to `.gitignore` (undeclared in FIX-1's report, disclosed in FIX-3's item 3) — the two hunks land at the same end-of-file anchor and **will conflict textually on merge** (verified: `git merge 8c15dd5` after `d969402` conflicts in `.gitignore`). Resolution is a trivial union; see the merge recipe (§6).
- **Every claimed test count is exact** — 1507 / 1503 / 1500 collected, 0 failures, 12 skipped each — and the merged tree lands on the predicted **1526 (1514 passed + 12 skipped), 0 failures**, exactly 1492+15+11+8.
- **FIX-1's headline numbers reproduce to 5 decimals on the merged tree**, on KC1's byte-identical sealed split (manifest hash `59fa43fd…`): RidgeCV sealed log-RMSE **0.17649**, LassoCV counterfactual **0.21417**, raw-target **0.18347** (291/292, 1 negative prediction), inner val MAE **0.09178**, and KC1's "before" numbers (GD 0.41279 vs naive 0.32268) reproduce exactly. The deliberate Ridge-not-Lasso deviation is measured-justified, not aesthetic.
- **FIX-2's root cause is real and its seam is surgical**: the `dpo` ⊂ "closeDPOrch" substring misroute ablates exactly as claimed (accounting 0.2 → 0.0 when `EnclosedPorch` is dropped — re-measured live); demotion fires only below the pinned 0.50 threshold on specialized low-confidence routes; the KC2 banking-at-1.0 path is pinned untouched, and real-Ames `check` now exits 0 (verified on the merged tree with the actual mirror: `ok=True`, accounting, 79 safe features, `Id` excluded).
- **FIX-3's fixes verify synthetically (8 new tests) and its real-file acceptance is fully artifact-evidenced** in its worktree (`ames_split.json` manifest hash `59fa43fd…` = KC1's; `gmsc_split.json` 150,000 → 120,000/30,000; ingest-scan finding; lineage attribution of v2 to `sentinel_to_null`).
- **KC3 bug status on the merged tree (the Wave-2 gate): the num-token storm is DEAD (killed by FIX-3's tag rule — measured: same fixture exits 2 on base, 0 on merged); the ID-blinded duplicate screen and the budget-starvation headline both SURVIVE** and are prescribed below with file:line precision.

The notes are real but none is a blocker: the `.gitignore` conflict, a misleading commit subject on `d969402` ("LassoCV regression candidate" ships RidgeCV), headline numbers that live in docstrings/reports rather than pinned tests, and two surviving KC3 bugs that Wave 1 never claimed to fix.

---

## 2. Per-worktree verdicts

### 2.1 FIX-1 — trainer/screens (`d969402`, `fix-trainer`) — **PASS**

**Scope** (`git diff d969402^ d969402 --name-only`): `studio/trainer.py` ✓, `libs/harness_core/sota_stats.py` ✓, new `tests/test_competition_fixes_wave1.py` (15 tests) ✓, one pinned-test hunk in `tests/test_roadmap_workflows.py` ✓ (disclosed), `.gitignore` +4 (undeclared — the only scope deviation). Worktree clean.

**Claimed counts vs measured:** 1507 = 1495 passed + 12 skipped, 0 failures — **XML-verified exact** (`tests=1507 failures=0 errors=0 skipped=12`, 626 s under 3-way parallel load).

**The measured acceptance claims — re-executed on the merged tree with the real Ames mirror (460,676 B, the exact KC1-verified file):**

| Claim (FIX-1 report / docstring) | Reviewer's reproduction (merged tree) | Verdict |
|---|---|---|
| KC1 sealed split reused (1168/292, seed 0) | manifest hash `59fa43fddfb6…` — identical to KC1's recorded `59fa43fd…` | ✅ exact |
| Log-target sealed log-RMSE **0.17649**, `linear_cv` selected (val MAE 0.09178) | **0.17649**, `linear_cv`, val MAE **0.0917783** | ✅ exact |
| LassoCV on the same split/encoding: **0.21417** | **0.21417** (sklearn-default `LassoCV()` swapped in via monkeypatch; identical sealed metric) | ✅ exact |
| Raw-target sealed log-RMSE **0.18347** on 291/292 (1 negative pred disclosed) | **0.18347**, exactly 1 non-positive prediction dropped | ✅ exact |
| KC1's damning before-numbers (GD val MAE 0.41279 vs naive 0.32268) | **0.4127875** / **0.3226796** in the same validation table | ✅ exact |
| "LassoCV would WIN the inner-MAE selection and ship the worse number" | LassoCV val MAE **0.1085** beats the old pool (naive 0.3227, GD 0.4128) → would be selected → ships 0.21417 (worse than Ridge's 0.17649) | ✅ consistent |
| Real-Ames `check` exit 0, 79 safe features, `Id` excluded | `ok=True`, industry=accounting, safe_features=**79**, `Id` excluded | ✅ |
| GMSC v2 harness now 12 findings (KC2's 11 + extreme-points) | 7 BNK + **5** core/sota on the merged tree (KC2's 4 + `core_stat_extreme_points`); DebtRatio beyond-fence share **20.28%** ≈ claimed 20.3% | ✅ |

Note on evidence quality: these headline numbers are **docstring/report-evidenced, not test-pinned** — the 15 new tests use synthetic fixtures and pin behavior (determinism, replay byte-identity, pool membership, sentinel classes, outlier rows) but no test pins 0.17649/0.21417 (they need the real mirror). I closed that gap by reproducing all of them independently (above). The Ridge-not-Lasso deviation is honest and measured; the *commit subject* ("LassoCV regression candidate") is the only place that still says otherwise — worth a `--amend`-style note in the merge commit message.

**Pinned-test update:** exactly one hunk in `tests/test_roadmap_workflows.py` (`selected == "linear"` → task-conditional `"linear"`/`"linear_cv"`, with citing comment). **Zero other pinned updates** — confirmed by diff inspection. FIX-1's report claim "11 existing suite tests re-verified green" is consistent with the suite result but not separately auditable; fine.

**Code review notes (non-blocking):**
- `_fit_ridge_cv` (trainer.py, merged `:317-351`) folds `intercept_ + coef_[0]` into `weights[0]`; with the matrix's constant leading column the sklearn-centered coefficient is exactly 0, so the plain `matrix @ weights` replay is exact — confirmed by the suite's replay/byte-identity tests.
- Determinism: `RidgeCV(cv=None)` = efficient LOO-GCV over a fixed 33-point logspace grid — no RNG anywhere; verified by the in-suite double-run assertion (validation table, artifact, prediction_hash all equal).
- The extreme-points screen uses floor-index quantiles (`int(0.25*(n-1))`) rather than interpolated percentiles — deterministic and defensible, just not `np.percentile`'s convention.
- Cosmetic: `test_extreme_point_screen_flags_heavy_tail_rate_column_as_systematic` builds `rows` twice (first assignment dead).

### 2.2 FIX-2 — routing demotion (`d5d5ed5`, `fix-routing`) — **PASS**

**Scope:** `services/orchestrator_service/orchestrator.py` + new `tests/.../test_routing_confidence_demotion.py` (11 tests) — **fully inside the declared ownership, zero other files, zero existing tests touched.** Cleanest of the three.

**Claimed counts vs measured:** 1503 = 1491 + 12 skipped, 0 failures — **XML-verified exact**.

**Claim verification:**
- **Root-cause ablation, re-measured live on the merged tree**: with `EnclosedPorch` present the router scores accounting **0.2** (top route); dropping that one column drops accounting to **0.0**. The `dpo` substring inside "closeDPOrch" is confirmed as the entire signal (weight 0.20 at `services/accounting_harness/harness.py:99`, substring match at `:312`). The ablation itself is *not* a test — it is prose-evidenced in the report — but I verified it empirically, and the Ames-like fixture test does pin the resulting misroute (accounting, confidence 0.2).
- **Threshold constant**: `LOW_CONFIDENCE_DEMOTION_THRESHOLD = 0.50` at `orchestrator.py:406` in the worktree — exactly as cited; identity-at/above-threshold pinned by test (`demote_low_confidence_blockers(results, 0.5, 0.5) is results`).
- **Cited file:line map all checks out**: `demote_low_confidence_blockers` :274, `_LowConfidenceGateDemoter` :319, wrap seam :568 (report said :559-574), `classifier.py` :1499/:1523/:1533/:1566, `harness.py` :99/:312, `cli.py:1377/:1395-1397`, `notebook.py:135/:163-166/:76-78`.
- **GMSC banking-unchanged pin**: `test_gmsc_like_high_confidence_route_is_completely_unchanged` pins catalog severities, frozen live gate tuples, orchestrated == raw `BankingHarness` build for gates *and* findings; `test_gmsc_like_failing_banking_blocker_stays_blocker` pins the strong form (genuinely failing BNK-GATE-02 stays blocker → CLI exit 2).
- **Proxy design is sound**: only `evaluate_quality_gates` is intercepted; `build_harness_payload` re-binds to the base compiler with `self=proxy`, so checklist/prompt rebuild from demoted results and can never disagree with the JSON (the same sync invariant the codebase already upholds). GENERAL routes are never wrapped.
- **Real-Ames demo**: reproduced on the merged tree as part of the FIX-1 Ames probe (`check ok=True`, accounting, exit-0 behavior). KC1's pre-fix exit 2 is the acceptance basis's own measurement.
- Determinism: byte-pinned reason string (`conf={:.2f}`), `model_copy` demotion, no RNG.

**Disclosures re-verified as accurate** (uniform rule incl. forced-industry, catalog severities untouched, `check --fail-on warning` still fails on demoted gates, confident misroutes out of scope).

### 2.3 FIX-3 — intake/UX (`8c15dd5`, `fix-ingest`) — **PASS**

**Scope:** `studio/datalake.py`, `studio/prep_session.py`, `libs/harness_core/profiler.py`, `studio/cli.py`, new `tests/test_kc2_intake_fixes.py` (8 tests), `.gitignore` +6 (disclosed, item 3). All inside ownership plus the disclosed ignore-file addition.

**Claimed counts vs measured:** 1500 = 1488 + 12 skipped, 0 failures — **XML-verified exact**. No pinned updates needed — confirmed.

**Claim verification:**
- **Raw-file split exit 0**: pinned synthetically (test 1: mini-GMSC with unnamed first header cell ingests *and* splits, auto-name `row_id`, finding in ingest-scan + metadata + lineage, data bytes unchanged); real-file acceptance is artifact-evidenced in the worktree: `data/gmsc_split.json` (150,000 rows, test_fraction 0.2 → 120,000/30,000), `ingest_scan.json` carrying `ingest_unnamed_columns_auto_named` (position 1 → `'row_id'`), lineage `ingest_auto_name_columns` (no content hashes — v2 attribution still `sentinel_to_null`, exactly as claimed).
- **Manifest-hash 59fa43fd Ames byte-identity**: `data/ames_split.json` records `manifest_hash 59fa43fddfb69a77…`, row_count 1460 — identical to KC1's recorded value; and my own independent rebuild of the split from the mirror reproduces the same hash (see §2.1), so the post-fix re-ingest is byte-identical to KC1's pre-fix split.
- **Sentinel suggestion = KC2's manual apply**: pinned exactly — `{"sentinals": [96, 98], "columns": [the 3 delinquency columns]}` — both via the real-flow synthetic test (suggest → first-try apply → v2 → no re-propose) and the crafted-harness test that proves the **full-stored-version scan** recovers the 96 the 10k-sample missed (KC2 §3.1's `values=[98.0]` truncation). The real-flow acceptance script (`data/_acceptance_gmsc.py`) asserts the same params and was run against the kept lake.
- **Identifier-tag cardinality rule**: tag now requires identifier-shaped data (≥90% distinct of non-null, ≥20 values; below 20 or empty → name evidence stands) — `profiler.py:630` (`_identifier_shaped`), constants `:415/:418`, gate applied at `:727` (merged numbering). Both directions pinned by tests. Identifier **dtype** inference deliberately untouched — disclosed (item 1), and the disclosure's claim about consumers is accurate (entity-panel/PK/EDA key on dtype-or-tag, so `NumberOf*` columns keep role behavior through dtype… on the general route; see bug table for what that does and does not fix).
- Determinism: position-derived auto-names (second-lake identity test), collision suffixing (`row_id_2`), BOM/whitespace variants — all pinned.

---

## 3. Merged-tree simulation (the critical gate)

**Prediction (before running):** collected = 1492 + 15 + 11 + 8 = **1526**; failed 0.

**Method:** local `git clone --no-hardlinks` of the main checkout (all three fix commits reachable), branch `waves` at `f1076ba` (the common parent — note the fix commits' parent is `f1076ba`, while main HEAD is `7c352ad` = `f1076ba` + two docs-only commits, so code-wise identical), merge `d969402` (FF) → `d5d5ed5` (clean) → `8c15dd5` (**conflict: `.gitignore`**, both batches append at EOF; resolved as the union of both blocks). Content union verified three ways: `git diff --name-only union d969402` lists only FIX-2/FIX-3 files (+`.gitignore`), and symmetrically for the other two commits.

**Result (reviewer's own run, junit-XML parsed):**

| | collected | passed | failed | errors | skipped |
|---|---|---|---|---|---|
| Predicted | 1526 | — | 0 | 0 | 12 |
| **Measured** | **1526** | **1514** | **0** | **0** | **12** |

**Reconciliation: exact, zero difference.** The only non-automatic step in the whole merge is the `.gitignore` conflict (expected: the three *code* file-sets are disjoint; the two ignore-file hunks are not).

---

## 4. KC3's three home-grown bugs — status on the MERGED tree (Fix-Wave-2 gate)

All three were first reproduced on the pre-fix base by the reviewer (so the "before" side is my measurement, not just KC3's), then re-tested on the merged tree.

| # | KC3 bug | Merged-tree status | Reviewer's measured evidence (base → merged) | What killed / what remains |
|---|---|---|---|---|
| 1 | **num-token identifier storm** — 155 `num_*` count columns (median 5 distinct) blocked as "High-cardinality surrogate identifiers" → exit 2; 57,736-distinct `var38` passed | **FIXED** (by FIX-3) | Synthetic replica (400 rows: 8 `num_*` count columns ≤20 distinct, `var15`-style age, high-card `var38`-style float, 4%-positive TARGET): **base → exit 2, all 8 num_* blocked** (via fix-routing worktree's untouched profiler/check path); **merged → exit 0, all 8 num_* are safe features**, only the correct class-imbalance warning remains | FIX-3's tag gate (`profiler.py:727` merged): the tag now needs ≥90%-distinct data, so the name token alone can't block. The `num_*` columns get dtype `numeric` (`_infer_dtype`: bare `num` is not in the id-named token set), so the dtype path never fires for them. **Residuals:** (a) the FN side remains — anonymous high-cardinality keys (var38-class, no id token) still pass as safe; (b) a *legit* `ID` column still makes general-route `check` exit 2 (my dupes fixture: exit 2 purely from `ID`), while banking/accounting routes don't hard-block identifiers — a harness inconsistency; (c) the exit mechanism itself (`blocked` non-empty → `ok=False` → exit 2) is intact, one name-token family away from the next storm |
| 2 | **`core_stat_duplicate_rows` blinded by the ID column** — full-row hash incl. ID; KC3 measured 4,940 invisible dup rows (6.5%), 133 conflicting-label groups, 1,157 split-crossing twins | **SURVIVES** | Synthetic replica (184 rows: 60 exact twins differing only in `ID` + 2 designed conflicting-label groups): **no duplicate finding on base or merged** (screen silent: 0/184). Prescribed-fix prototype (key excludes profiler-typed identifier columns): detects **60/184 = 32.6%** duplicate rows (warning, threshold >2%) and the **2 feature-identical conflicting-label groups** | Fix prescribed in §6, Wave-2 item 1. (The cross-split twin screen in `shift.py` is separate and untouched by Wave 1 — KC3's finding is the ingest-time screen.) |
| 3 | **Default `budget_seconds=10` starves wide data** → all real candidates time out → naive constant wins; `timed_out` recorded but not surfaced in the headline | **SURVIVES** | Synthetic replica (2,000×220, classification — Santander's shape at 1/4 width): default-budget training on the merged tree → `linear` **timed_out**, `naive` selected, headline test AUC **0.500**, **zero warnings** (base run identical: same table, same empty warnings). Wall clock **35.8s** against the 10s budget (profiling/gates/encoding eat the clock; the budget gates candidates only). FIX-1's `linear_cv` is regression-only, so the classification pool is unchanged — exactly KC3's scenario | Fix prescribed in §6, Wave-2 item 2: a report-level warning whenever a candidate times out, strengthened when the pool starves down to `naive` |

**Net for Fix Wave 2:** one KC3 bug fixed as a side effect of FIX-3 (the storm), two survive with prescriptions below.

---

## 5. Test evidence table (all runs by the reviewer; `python -m pytest --tb=no --junitxml=r.xml`, XML-parsed)

| Suite | Commit | Collected | Passed | Failed | Errors | Skipped | Claimed | Verdict |
|---|---|---|---|---|---|---|---|---|
| fix-trainer | `d969402` | 1507 | 1495 | 0 | 0 | 12 | 1507 (1495+12) | ✅ exact |
| fix-routing | `d5d5ed5` | 1503 | 1491 | 0 | 0 | 12 | 1503 (1491+12) | ✅ exact |
| fix-ingest | `8c15dd5` | 1500 | 1488 | 0 | 0 | 12 | 1500 (1488+12) | ✅ exact |
| **Merged union** | `1c66cc4` (temp clone) | **1526** | **1514** | **0** | **0** | **12** | 1526, 0 failed | ✅ exact |

Runtime context: per-worktree suites 576–626 s (three ran concurrently); merged 502 s. New-test arithmetic: FIX-1 +15 (`tests/test_competition_fixes_wave1.py`), FIX-2 +11 (`services/orchestrator_service/tests/test_routing_confidence_demotion.py`), FIX-3 +8 (`tests/test_kc2_intake_fixes.py`) — file counts match the collected deltas exactly (1492 → 1507/1503/1500 → 1526).

---

## 6. Merge recipe + Fix Wave 2 list

### Merge recipe (verified end-to-end in the temp clone)

```bash
git checkout -b fix-wave-1 f1076ba      # common parent; code-identical to 7c352ad (7c352ad adds only docs)
git merge d969402                       # fast-forward (or --no-ff to keep a marker)
git merge d5d5ed5                       # clean
git merge 8c15dd5                        # CONFLICT in .gitignore — the ONLY conflict
# .gitignore resolution: union of both EOF blocks; the duplicate `data/` line
# collapses to one. Keep: data/  baseline.xml  r.xml  (+ one merged comment block)
git commit
# post-merge gate: python -m pytest --tb=no --junitxml=r.xml  -> 1526 / 0 failed / 12 skipped
```

Recommendations at merge time (non-blocking): reconcile the two `data/` entries into one; note in the merge commit that `d969402`'s subject says "LassoCV" but ships the measured-justified RidgeCV candidate (documented in the trainer docstring and FIX-1 report).

### Fix Wave 2 list (file:line on the MERGED tree)

1. **Duplicate-row screen: exclude identifier-typed columns from the row key + add a conflicting-label facet.** `libs/harness_core/sota_stats.py:1384-1413` (screen block), the full-row hash at **`:1395`** (`key = repr(sorted(row.items(), ...))`). Prescription: key over columns excluding profiler-typed identifier (dtype-or-tag) columns — prototype measured 60/124 dups + the 2 designed conflicting-label groups on my fixture (vs 0 today; KC3's real numbers: 4,940 dups / 133 conflicting groups / 1,157 twins). Second facet: group by the non-ID non-target key and report groups with >1 distinct label as the most dangerous class (these never collide with the target-in-key hash today). Keep severity warning; the recommended_action text already says "deduplicate … (or on the natural entity key)".
2. **Budget-starvation honesty in the training report.** `studio/trainer.py`: timeout recorded at **`:1058`** (`results.append({"candidate": name, "status": "timed_out"})`); `fallback_warning` only covers the final-refit case (**`:1075`-`:1090`**) and is folded into warnings at **`:1122`**; default budget at **`:50`**. Minimal honest fix: after selection, if any candidate status is `timed_out`/`final_refit_timed_out`/`unavailable`, append a report warning, e.g. `"candidates ['linear'] timed out at budget_seconds=10 — the pool raced an expired clock; raise budget_seconds or reduce features before trusting this selection"` — and strengthen it when `selected == "naive"` while non-naive candidates starved (my merged-tree run: naive at AUC 0.500, zero warnings, wall clock 3.6× the budget). (KC3 §3.4 also flags that gate screens + per-cell encoding run inside the budget; moving profiling/exclusions out of the candidate clock is the structural companion fix.)
3. **Value-signature identifier screen (the FN side of bug 1).** New screen in `libs/harness_core/sota_stats.py`: flag numeric columns with >90% within-column singletons (value-signature, not name-token) — KC3 measured it fires on 0 of 369 Santander-2016 columns (clean control) and would fire on ~all 2019-CTP columns; today 72.2%-unique `var38` and any anonymous surrogate key pass untouched. KC3 §4 supplies the scoping conditions and the kill test (2016 control / 2019 positive).
4. **General-route ID/exit-2 semantics (the storm's exit mechanism, still armed).** `check`'s `ok` is False whenever any `what_to_ignore` column exists (`studio/notebook.py:76-78`) and general-harness guidance turns every identifier-typed column into such a block (`services/orchestrator_service/orchestrator.py:55` → `:82-92`, consumed by `leakage_exclusions` — merged `studio/trainer.py:438`-`443` (the `domain rule: {guidance.reason}` mapping), base `:390`-`395`). Measured: my dupes fixture exits 2 *solely* because of a true-positive `ID` on the general route, while banking/accounting routes hard-block nothing identifier-shaped (KC2's `row_id` → exit 0). Consider: identifier-only blocks as warnings (safe-features exclusion already handles them), and/or aligning the general harness's id guidance with the domain harnesses.
5. **(Carried from FIX-2 disclosure 4, confirmed out of scope)** routing *precision* for confident misroutes (SCMS accounting@0.60) — separate bug class, deliberately untouched by Wave 1.

---

## 7. Honest limitations of this review

- **The baseline suite (f1076ba, 1492/1480/12) was not re-run a fifth time.** It is triangulated: all three worktree deltas arithmetically imply it (1507−15, 1503−11, 1500−8), the merged tree implies it (1526−34), and it matches the committed wave records and the three FIX reports. A direct base run would add ~10 minutes and no new information.
- **FIX-1's and FIX-2's headline acceptance numbers are not CI-pinned** (they require the multi-MB Kaggle mirrors). I reproduced them exactly by hand (§2.1, §2.2) — including a LassoCV counterfactual via monkeypatching the trainer in my temp tree — but the repo itself would not catch a regression of these numbers; the suite pins behavior, not the measured scores.
- **My LassoCV counterfactual used sklearn defaults** (`LassoCV()`); it lands on 0.21417 exactly, which strongly implies the implementer used defaults too, but their exact configuration is undocumented.
- **KC3 bug fixtures are synthetic replicas, not the Santander mirror** (59 MB download avoided): storm = 8 `num_*` columns vs KC3's 155; dupes = 60 twins + 2 conflicting groups vs KC3's 4,940/133/1,157; wide = 220×2,000 vs 371×76,020. They reproduce the mechanisms exactly (name-token blocking, ID-blind hashing, budget starvation) but the counts are fixture-scale, and my first storm fixture's modular arithmetic also tripped the (working-as-designed) AUROC review-tier screen — the reported storm results use the decoupled v2 fixture, identical file on base and merged.
- **FIX-3's real-file GMSC flow (ingest→suggest→apply on the 150k raw file) was accepted via its kept artifacts** (`data/acceptance_lake`, split JSONs, `_acceptance_gmsc.py`) plus the synthetic pins; I did not re-download and re-run the 150k flow end-to-end. The real *Ames* flow I did re-run end-to-end on the merged tree.
- **Side effects disclosed:** untracked `r.xml` junit files remain in `fix-trainer/` and `fix-routing/` (my test-run artifacts; `fix-ingest/` ignores `r.xml` by design). Worktree sources untouched; the merged simulation, fixtures, and probes live only in `%TEMP%\opencode\r10\` and the temp clone.
- The per-worktree suites each ran once (single-run determinism of the *suite* is not asserted); within-suite determinism is pinned by the batches' own tests, which I read and relied on.
- Timing/parallelism: the three worktree suites ran concurrently (576–626 s each), the merged suite ran partly concurrent with my probes (502 s) — durations are indicative, not benchmarks.
