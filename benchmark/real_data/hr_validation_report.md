# REAL-DATA Validation Report — HR / People (agent: `real-hr-agent`)

**Scope:** 3 public, full-size HR/people datasets through the shared runner (`benchmark/real_data/runner.py`: download → load → profile → route → gates → findings). Measurement only — no harness/service/lib/test code was modified.

**Datasets:** IBM HR Employee Attrition (1,470×35, raw GitHub mirror), UCI Adult Income (32,561×15, UCI zip, headerless — run raw AND synthetic-header variants), UCI Absenteeism at Work (740×21, UCI zip, semicolon CSV).

Raw per-run measurements: `benchmark/real_data/hr/results_*.json`. Reproduce with `python benchmark/real_data/hr/run_dataset.py <ibm|adult_raw|adult_named|absenteeism>` from repo root.

> **Round-5 update (2026-11-26):** the four HR-owned bugs documented in sections 2–3 were **fixed and re-validated on the same real datasets** — see **§4 Round 5 — fixes & revalidation** for the before/after evidence. The round-4 text below is preserved unchanged as the "before" baseline. Raw `results_*.json` files have been regenerated with the fixed harness and now hold the "after" state.

---

## 1. Scorecard

| Dataset | Rows seen/used | Routed (confidence) | Expected | Routing | Quirks caught | Seconds |
|---|---|---|---|---|---|---|
| IBM attrition | 1,470 / 1,470 | **hr** (1.00) | hr | ✅ | 4/6 | 1.45 |
| Adult (raw `col_1..15`) | 32,562 / 32,562 | general (0.15) | record honestly | ⚠️ defensible fallback | 1.5/7 | 3.50 |
| Adult (named header) | 32,562 / 32,562 | general (0.15) | record honestly | ⚠️ defensible fallback | 2/7 | 3.30 |
| Absenteeism at Work | 740 / 740 | **hr** (0.41) | hr | ✅ | 4/6 | 0.81 |

**Routing accuracy:** 0.75 — the two hr-expected datasets routed hr (2/2 strict = 100%); both Adult variants landed on `general`, which is a defensible landing for a cross-domain census dataset, but both got there via **zero-signal fallback** (all seven industry scores were 0.0 *even with a semantic header*), so each is counted half.

**Quirk recall: 0.442** (26 expected quirks; 10 fully caught, 3 partial, 13 missed — one of the misses is an actively misleading false positive). **Avg runtime: 2.27 s** (profiling sees all rows; findings input truncated at 10k for Adult, recorded in metadata).

---

## 2. Per-dataset detail

### 2.1 IBM HR Employee Attrition — the harness's home turf ✅

Routed `hr` at confidence 1.0, sub-domain `attrition_retention_and_survival`. In 1.45 s it got the important things right:

**Caught**
- **Constant columns** — `EmployeeCount`, `StandardHours`, `Over18` flagged as zero-entropy constants and matched to the `employee_count_const/over_18_const/standard_hours_const` ignore-patterns (`sota_stat_entropy_and_cardinality_audit`).
- **Surrogate ID** — `EmployeeNumber` detected as `unique_key_identifier_columns` and matched to the recommended ID-field guidance.
- **Protected attributes** — `HR-GATE-02` quarantines `Age` (despite a BOM, see below), `Gender`, `MaritalStatus`; EEOC four-fifths audit ran Gender→Attrition (DIR = 0.87).
- **OverTime driver** — `HR-FIND-STAGNATION-OVERTIME-BURNOUT` (overtime burnout attrition lift) fired; `OverTime` matched the mandatory metrics guidance.
- **Right-censored tenure** — `HR-GATE-03` correctly insists on Kaplan-Meier/Cox for active employees.
- **Collinearity & skew** — `JobLevel↔MonthlyIncome r=0.95`; log-transform advice for MonthlyIncome/PerformanceRating/tenure columns.

**Missed**
- **The 16.1 % attrition base rate** (237/1,470) — the dataset's defining property — is never named. The CORE imbalance screen fires only below 5 % minority; no HR-specific moderate-imbalance finding exists. Stratified CV appears only in passing inside a survival workflow step.
- **UTF-8 BOM** — the mirror's first header is `\ufeffAge`; no encoding-hygiene check exists anywhere. Damage was silently absorbed because substring token matching still finds `age` inside `\ufeffage` — luck, not handling.
- **Age-band disparate impact** — the four-fifths audit ran only on Gender; no age-band (ADEA-style) audit despite Age being quarantined.

Also honest: the 8-item checklist marks workflow steps `satisfied=False` where the dataset genuinely lacks the columns (no compa-ratio, no manager hierarchy) — correct capability accounting, not noise.

### 2.2 UCI Adult Income — out of vocabulary, honestly recorded ⚠️

32,561 data rows (plus a trailing blank line that the loader turns into an empty artifact row → `rows_used = 32,562`). Run twice: raw (`col_1..col_15`) and named (`age..income`).

**Where it routed:** `general` in both variants, confidence 0.15. The interesting detail is *why*: with a fully semantic header, **all seven industry scores were 0.0** — the router's keyword tables contain no census/income/fairness vocabulary at all. `general` here is a zero-signal default, not a judgment. (Arguably the right answer, reached for no reason.)

**Caught** — `capital_gain` 91.7 % / `capital_loss` 95.3 % zeros via `core_stat_zero_inflation` (on the 10k findings sample; negligible drift vs full file). On the named variant, `education_num` was told to drop — right action, **wrong reason** (labeled `high_cardinality_surrogate_ids`; it is education's ordinal encoding, not an ID).

**Missed (the dataset's real risks)**
- `'?'` missing strings (workclass 1,836; occupation 1,843; native_country 583) — invisible everywhere: strings are not nulls, so null_ratio = 0 and the whole missingness machinery is blind to the most common real-world missing marker.
- `income` target (~24.1 % ` >50K`) — never detected as a target; no imbalance or metric guidance.
- `race`/`sex` protected attributes — even with real names, no four-fifths/EEOC/fair-lending machinery exists on the general route. This is the headline capability gap for Adult.
- `fnlwgt` — census population weight; got only generic skew-transform advice, not "this is a sampling weight, exclude it from features."
- Leading-space tokens (`' >50K'`, `' Male'`) — no whitespace hygiene; exact string matching downstream will silently miss `' >50K' != '>50K'`.
- The empty artifact row from the trailing blank line — silently swallowed.

24 exact duplicate rows (0.07 %) stayed correctly below the 2 % duplicate threshold — defensible silence.

### 2.3 UCI Absenteeism at Work — right industry, name-brittle behavior ⚠️

740×21, semicolon-delimited inside the zip (the runner needed `delimiter=";"` — a loader parameter, honestly noted). Routed `hr` at 0.41 via the `absenteeism` keyword; every other industry scored 0.0.

**Caught**
- **34 exact duplicate rows (4.59 %)** — `core_stat_duplicate_rows`, exact match with ground truth.
- **Panel structure** — `HR-FIND-DUPLICATE-ENTITY-PANEL` (entity-duplicate fraction 0.951) correctly recognizes the 36-employee repeated-measures panel; `ID` excluded from numeric stats as an identifier.
- **Protected Age** — quarantined via `HR-GATE-02`.
- **Rare binary flags** — zero-inflation on `Disciplinary failure` (94.6 %), `Social smoker` (92.7 %), `Pet` (62.2 %).

**Missed / actively wrong**
- **`'Hit target'` misread as the outcome.** The column *name* contains the token `target`, so it was semantic-tagged as the dataset's target. The CORE imbalance screen then reported a degenerate binary target (`minority_share = 0.0`, `positives = 740, negatives = 0`), and the collinearity/leakage scan used it as THE target. Meanwhile the real outcome — `Absenteeism time in hours` — was treated as a feature. A name-collision false positive producing misleading guidance.
- **Absenteeism hours** (5.9 % zeros, mean 6.92 h, max 120 h, skew 5.71): no hurdle/Tweedie/zero-inflated guidance. The brief's "zero-inflated" premise is weak (only 5.9 % zeros, below the 60 % threshold — silence is defensible), but the skew screen computed its skew 5.71 and the transform-recommendation list is capped at 5 entries (`transform_candidates[:5]`) — the worst-skewed column in the dataset ranked last and was never reported.
- **Sub-domain mislabel** — `talent_acquisition_and_workforce_productivity` produced a recruiting-funnel checklist (funnel-stage integrity, offer drop-off) for an absence dataset. Industry right; playbook half-wrong.

**Finding-quality note:** `HR-FIND-BRADFORD-PANEL-EPISODES` reported `max_panel_bradford_factor = 6,154,658`. Verified exactly: that is `113² × 482 h` for employee ID=3 (113 records totaling 482 hours). Structurally correct per-employee panel Bradford logic, but it uses **hours where conventional Bradford uses days**, inflating the headline metric ~8× (≈770 k with 8 h days).

---

## 3. Verdict

The harness is **excellent on canonical, well-named HR data**: on IBM attrition it fired the right industry playbook with constant-column, surrogate-ID, protected-attribute, EEOC, overtime, survival-censoring, collinearity and skew findings in 1.45 s, with honest `satisfied=False` accounting for columns the dataset lacks. It is **solid but name-brittle on messier real panels**: Absenteeism's duplicates and panel structure were caught exactly, but a column literally named "Hit target" hijacked the target role and steered guidance wrong.

The systematic weaknesses, ranked by real-world impact:
1. **Name-collision target detection** — substring token `target` overrode the actual outcome and produced a degenerate imbalance finding.
2. **Out-of-vocabulary fallback** — Adult scored 0.0 on all industries even with semantic names; race/sex protected-attribute machinery never activates exactly where it matters.
3. **String missingness blindness** — `'?'` markers invisible; null-based missingness machinery is useless against the most common real-world convention.
4. **No encoding/whitespace hygiene** — BOM and leading-space tokens silently survive.
5. **Threshold cliff effects** — 16 % attrition imbalance gets zero guidance (screen fires <5 %); reporting caps hide the worst-skewed column.

**Bottom line:** routing 0.75 (2/2 on hr-expected), real-data quirk recall ≈ 0.44, avg 2.27 s. The HR machinery that exists is high quality and fast; the misses are dominated by vocabulary gaps, name-based guessing, and blindness to string-level data hygiene — exactly the kind of failure real public data exposes.

---

## 4. Round 5 — fixes & revalidation (agent: `hr-agent-r5`, 2026-11-26)

Round 5 changed the deal: unlike the round-4 measurement above, this round **modified the HR harness** (`services/hr_harness/harness.py` + `tests/test_swarm_hr.py`) and re-ran the same four real-dataset pipelines through the official runner (`python benchmark/real_data/hr/run_dataset.py <key>`; the four `results_*.json` artifacts were regenerated). It also consumes the Round-5 core work (resolved_target metadata, sentinel/BOM hygiene) shipped by `core-agent-r5`.

### 4.1 What was fixed (HR side)

1. **'Hit target' hijack (P0-4)** — new `_resolve_outcome_column()` consumes core `metadata['resolved_target']` (explicit `target_column`/`target` honored), with an HR heuristic fallback for hand-built profiles: among target-token candidates prefer outcome-noun columns (absent/absenteeism/leave/attrition/turnover + 'in hours' units) over KPI names containing 'target'/'score'/'rate'; a KPI-only candidate resolves to *None* (silence beats wrong guidance). **Bradford, imbalance and censoring engines consume the resolved outcome only.**
2. **Bradford units** — episode Bradfords convert hours-typed durations to **days at an 8-hour workday** (hour name token, or value-scale pattern `max > 24` when unnamed) before `B = S² × D`, and the finding **states the conversion it applied**.
3. **16% imbalance cliff** — new tiered finding `HR-FIND-TARGET-IMBALANCE-<OUTCOME>` on the resolved *binary* outcome: **critical < 5 %, warning < 15 %, info 15–25 %**, balanced > 25 % silent. Count outcomes (absence hours) are skipped, so the degenerate 'Hit target' imbalance cannot return.
4. **'?'-sentinel missingness** — `'?'` added to the HR `_DIRTY_NULL_STRINGS` (the `'NA'` family was already folded): every HR missing-value scan (EEOC DIR groups, k-anonymity micro-cells, pay-gap groups, AEDT unknown-category tallies, panel keys) now treats `'?'`/`'NA'` strings as missing instead of categories.

### 4.2 Revalidation on the same real datasets — before / after

| Check | Round 4 (before) | Round 5 (after) |
|---|---|---|
| Resolved outcome (Absenteeism) | `'Hit target'` (KPI name collision hijacks the target role) | **`'Absenteeism time in hours'`** (core resolver + HR consumption) |
| Imbalance finding on 'Hit target' | degenerate: `minority_share=0.0`, positives=740, negatives=0 — actively misleading | **gone** — count outcome skips the binary ladder instead of being misread |
| `max_panel_bradford_factor` | **6,154,658.0** = 113² × 482 **HOURS** (unit bug, ~8× inflated) | **769,332.25** = 113² × 60.25 **DAYS** (482 h ÷ 8 h workday; exactly 8× smaller) |
| Bradford unit disclosure | none — hours silently used where days are conventional | *"durations converted from HOURS to days at an 8-hour workday (`Absenteeism time in hours` / 8)"* stated in the finding |
| IBM 16.1 % attrition imbalance | no finding (the 5 % CORE threshold cliff) | **`HR-FIND-TARGET-IMBALANCE-ATTRITION`, severity=info, minority_class_share=0.1612**, with stratified-CV / class-weight / PR-AUC guidance |
| IBM UTF-8 BOM (`'\ufeffAge'`) | silently absorbed by substring-match luck | BOM **stripped by the core profiler**; gates and what_to_ignore read `Age` (handled by design; still not reported as a finding) |
| Adult `'?'` sentinels (1,836/1,843/583) | invisible everywhere (strings are not nulls) | core sentinel screen shipped, but real-file shares 5.6 %/5.7 %/1.8 % stay **below its 20 % threshold → still unreported**; HR scans now treat `'?'`/`'NA'` as missing wherever the HR route engages |
| Verification | round 4: measurement only, no code change | `python -m pytest -p no:cacheprovider -q tests/test_swarm_hr.py services/hr_harness` → **53 passed** (4 new R5 tests) |

The core leakage scan now runs against the *true* outcome and surfaces a genuine critical finding ('Reason for absence → Absenteeism time in hours', AUROC 0.982) instead of the 'Month of absence → Hit target' noise the hijack produced.

### 4.3 Honest residuals (not HR-owned, still open)

- **Adult `'?'` stays silent on the general route** — the core sentinel screen fires only above 20 % per-column share; Adult's 5.6 % workclass share is under it. Lowering the threshold (or a count-based trigger) is core ownership.
- **Absence-hours modeling guidance** — the outcome is now correctly resolved and consumed, but no hurdle/Tweedie/zero-inflated guidance exists, and the core skew screen still caps `transform_recommended_columns` at 5 so the target's skew 5.71 falls outside the reported window (core ownership).
- Adult's income target, race/sex machinery on the general route, `fnlwgt` census-weight guidance, and the Absenteeism sub-domain mislabel (talent playbook for absence data) remain unchanged.

**Re-scored quirk recall on the same 26-quirk rubric: 0.442 → 0.558** (12 full catches + 5 partials = 14.5/26; full details in `hr_validation.json` → `round5_revalidation.quirk_recall_round5_basis`).
