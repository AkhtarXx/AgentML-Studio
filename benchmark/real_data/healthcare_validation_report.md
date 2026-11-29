# REAL-DATA Validation Report — Healthcare Domain

**Agent:** `real-healthcare-agent` · **Round:** REAL-DATA validation swarm · **Repo:** `AgentML-Studio`
**Date:** 2026-11-26 · **Scope:** measurement only; no harness/service/lib/test code was modified.

Machine-readable results: [`benchmark/real_data/healthcare_validation.json`](healthcare_validation.json)
Raw per-run outputs: `benchmark/real_data/healthcare/*_result.json` · scripts + downloads: `benchmark/real_data/healthcare/`

> **Round 5 addendum (2026-11-26):** the bugs documented below were fixed in Round 5 and re-validated
> on the same real datasets — see
> [Round 5 Fix Re-Validation](#round-5-fix-re-validation-healthcare-agent-r5--2026-11-26) at the end
> of this report, the `round5_revalidation` block in the JSON, and `round5_*_result.json` raw outputs.


---

## Headline numbers

| Metric | Value |
|---|---|
| Datasets / harness runs | 4 / 5 (WDBC run as raw + named variants) |
| Routing accuracy | **4/4 = 100%** — *but see the memorization caveat below* |
| Quirk recall | **9 caught / 4 partial / 6 missed = 0.474** (0.579 counting partials at half) |
| Total harness time | 36.7 s across 5 runs (diabetes-130 alone: 33.6 s) |
| Rows processed | 102,034 (101,766 diabetes rows seen, 100,000 used) |

---

## Methodology

All four datasets downloaded directly from UCI (verified working), loaded with the shared runner
(`benchmark/real_data/runner.py`, stdlib only, no pandas), and run through the full orchestrator
pipeline (profile → route → gates → findings → directive) from the repo root. Ground-truth quirk
statistics (event rates, repeat ratios, `?`/`None` marker rates, class distributions) were computed
independently from the same rows the harness saw, then compared against harness output (routed
industry, gate failures by `gate_id`, findings by `finding_id`, ignore-guidance matches). Where the
runner's summary dict was insufficient (it exposes checklist counts only), a full-payload probe
(`probe_directive_text.py`, read-only) was used to verify checklist/directive text.

**Packaging reality check:** UCI 336's zip contains a single member, `Chronic_Kidney_Disease.rar`,
which itself contains only `.arff` files. The shared runner cannot ingest this (nested RAR, and
`.arff` is outside its csv/txt/data member filter). The RAR was extracted locally with Windows
bsdtar and converted 1:1 to CSV (`convert_ckd_arff.py`, values verbatim including `?` markers) —
a faithful ingestion of the same 400 rows. This is recorded as a finding in its own right: **UCI
packaging itself defeated the shared ingestion tooling.**

---

## Dataset results

### 1. Heart Failure Clinical Records (UCI 519) — 299 rows, 13 cols, 0.45 s

- **Routing:** healthcare, confidence 1.0, sub-domain `clinical_outcomes_and_readmission`. ✅
- **Caught:**
  - **Right-censoring** — `survival_right_censoring_analysis_mandate` gate fired on the
    `time` + `DEATH_EVENT` pair: "203/299 (67.9%) records are ongoing/lost-to-follow-up", with
    Kaplan-Meier/Cox remediation. Genuinely correct and specific.
  - **Safe Harbor PHI** — `hipaa_phi_unmasked_identifier` **blocker** on unaggregated ages 95/94/95
    (rows 26/30/55), plus the matching `hc_finding_safe_harbor_age_aggregation` finding.
  - **Sex protected attribute** — only via the static required checklist item `chk_wf_06_healthcare`
    ("Audit subgroup fairness ... across age, sex, and payer cohorts"). Caught *as a mandate*, not
    as column-aware detection (no gate/finding/guidance names the actual `sex` column).
- **Missed:**
  - **32.1% event imbalance** — DEATH_EVENT minority share is 32%; the harness's imbalance
    gate/finding only fires at ≤10% minority share, so the moderate imbalance passes silently.
- Notable extras: sota collinearity scan flagged `time → DEATH_EVENT` (r = −0.53) as the top
  feature-target pair; zero-inflation screen mislabels binary 0/1 flags (smoking, high_blood_pressure)
  as "zero-inflated".

### 2. Diabetes 130-US Hospitals (UCI 296) — 101,766 rows seen / 100,000 used (cap trimmed 1,766), 33.6 s

- **Routing:** healthcare, confidence 1.0. ✅ (The only heavyweight run: profiling saw all 100k rows;
  findings/gates computed on the orchestrator's 10k truncation, `sample_rows_truncated_to=10000`.)
- **Caught:**
  - **Repeated patients → GroupKFold** — `patient_level_group_kfold_enforcement` gate failed on
    `patient_nbr` (ground truth: 70,512 unique patient_nbr in the first 100k rows, 29.5% repeat
    overlap), plus `hc_finding_longitudinal_patient_overlap`.
  - **Post-outcome leakage** — `discharge_post_outcome_leakage` **blocker** on
    `discharge_disposition_id` (also matched by what-to-ignore guidance). Correct and important.
- **Partial:**
  - **3-class `readmitted` target** — the harness's own imbalance machinery *fired but produced
    nonsense*: `core_stat_class_imbalance` reported `minority_share=0.0, positives=0,
    negatives=5068` because '<30'/'>30'/'NO' strings don't parse as 0/1; the longitudinal finding
    reports `readmission_30d_rate_pct=None`. No 3-class-specific guidance anywhere.
  - **`max_glu_serum`/`A1Cresult` 'None' informative missingness** — `core_stat_missing_value_columns`
    flagged both as generic high-null columns (0.9467 / 0.8329 — the profiler counts 'None' as null),
    but the *informative* "lab not ordered" interpretation is absent; worse, the lab-missingness
    finding matched the wrong column entirely (`num_lab_procedures` via the `lab_` substring,
    reporting 0.0% missing).
- **Missed:**
  - **`'?'` string missingness** — `weight` 96.87% '?', `medical_specialty` 48.73%, `payer_code`
    40.01%, `race` 2.22%: treated as regular categorical values. No gate or finding in the entire
    pipeline recognizes '?', the most common UCI missing marker.
  - **Banded age >89 Safe Harbor** — age is HIPAA-banded strings ('[90-100)' present); the safe-harbor
    audit parses numeric ages only, so the >89 population (which the Safe Harbor rule exists for) is
    invisible. Banding accidentally evades the PHI screen while still encoding >89 information.
  - **`race` protected attribute** — no gate/finding/guidance/checklist text mentions race at all;
    the fairness checklist covers only "age, sex, and payer cohorts" despite race being this
    dataset's central protected attribute in the disparities literature.
- Notable extras: `patient_nbr` (an identifier) appeared in the transform-recommendation list
  (skew=1.39, "log1p/Box-Cox"); entropy audit correctly flagged `encounter_id` as a unique key.

### 3. Breast Cancer Wisconsin Diagnostic (UCI 17) — 569 rows, 32 cols, two variants

| Variant | Routed | Confidence | Seconds |
|---|---|---|---|
| raw, auto `col_1..col_32` | general | 0.15 (< 0.20 floor) | 0.60 |
| named header (documented WDBC schema) | **healthcare** | 1.0 | 0.67 |

- **Name-dependence measured directly:** identical rows flip general(0.15) → healthcare(1.0) purely
  on column names. There is **no content-based clinical signal** in anonymized data.
- **Caught:**
  - Raw routes general (predicted).
  - Named routes healthcare — but only because the WDBC schema is *hardcoded* in
    `HealthcareHarness.HEALTHCARE_KEYWORDS` (a block literally commented "UCI
    breast_cancer_wisconsin_diagnostic cytology schema": radius_mean, texture_mean, perimeter_mean,
    smoothness, compactness, concavity, fractal_dimension ...). The router's own generic classifier
    vocabulary contains no oncology/imaging terms — any *novel* oncology dataset outside this
    memorized schema would misroute.
  - **ID ignore guidance** in the named variant — `what_to_ignore` matched `ID` ("High-cardinality
    per-row surrogate identifiers (bare `id`, biopsy/image specimen keys) ..."), and the entropy
    audit independently flagged `ID` as a unique key. Genuine column-aware catches.
- **Missed:**
  - **ID handling in the raw variant** — not merely unflagged: the general harness featured
    `mean(col_1) = 30371831.43` — the patient ID column — as its "Quantitative Summary for Primary
    Metric", and `col_1` entered the skew/collinearity scans as an ordinary numeric feature.
- **Partial:**
  - **Binary `diagnosis` target** — B/M (357/212, 37.3% minority) surfaces only in the entropy
    audit (normalized entropy 0.1041); the collinearity scan ran on 30 numeric features with
    `top_feature_target_pair=None`. No target detection, imbalance screen, or modeling guidance for
    the string target.
- No healthcare-specific findings fired for either variant (only sota/core/gen findings) — the
  healthcare harness has no cytology/pathology playbook content even for its own memorized schema.

### 4. Chronic Kidney Disease (UCI 336) — 400 rows, 25 cols, 0.15 s (after local arff→csv conversion)

- **Routing:** healthcare, confidence **0.22** — **by accident**. The only scoring hit is the `wbc`
  keyword matching as a substring of `wbcc` (0.22 vs the 0.20 routing floor). The harness's own
  CKD-labeled keyword block (`blood_urea`, `hemoglobin`, `blood_pressure`, `specific_gravity` ...)
  never matches the dataset's real abbreviated columns (`bu`, `hemo`, `bp`, `sg`), because keyword
  matching runs keyword-in-column, not the reverse. A novel nephrology panel without a
  wbcc-style column would route general. Sub-domain: `icu_telemetry_and_sepsis_deterioration`
  (questionable for an outpatient CKD cohort).
- **Missed:**
  - **`'?'` missingness** — rbc 38%, rbcc 32.75%, wbcc 26.5%, pot 22%, sod 21.75%, pcv 17.75%, ...
    entirely invisible: `hc_finding_informative_missingness_labs` ran on `wbcc` and reported **0.0%
    missing** despite 26.5% '?' cells; `gate_failures: []`.
  - **Consequence chain:** '?' string-coerces numeric columns (age, bgr, sc, ...) to categorical,
    which additionally **suppressed the Safe Harbor age>89 PHI screen** — CKD contains one patient
    aged 90, yet no PHI gate fired (contrast heart failure's raw ages 95/94/95 which did). The same
    blindness that hides missingness also disables a compliance gate.
- **Partial:**
  - **Mixed categorical/numeric** — generic multi-dtype profiling works (25 cols profiled, entropy
    audit covers categoricals), but the actual mixed-type hazard — '?'-induced numeric→categorical
    coercion — is never diagnosed as such.
- Data-quality note: the source arff contains ragged rows (rows 70/73 with trailing commas, row 370
  with a doubled 'no' making class land at position 25); the runner's silent ragged-merge produced
  `class='no notckd'` for row 370 (true distribution 250 ckd / 150 notckd). Handled silently, no
  data-quality flag — the dirty label went unnoticed.

---

## The memorization caveat (why 4/4 routing is not what it looks like)

`HealthcareHarness.HEALTHCARE_KEYWORDS` contains keyword blocks whose comments name the exact
datasets under test: "UCI diabetes_130 / CMS De-SynPUF / MIMIC longitudinal EHR identifiers"
(`patient_nbr`, `time_in_hospital`), "UCI heart_failure_clinical_records cardiology schema"
(`ejection_fraction`, `death_event`, `anaemia`, `platelets`), "UCI
breast_cancer_wisconsin_diagnostic cytology schema" (`radius_mean`, `texture_mean`, ...), and
"Kaggle stroke_prediction / UCI chronic_kidney_disease clinical risk factors" (`blood_urea`,
`hemoglobin`, ...). Three of the four validation datasets are therefore **in-vocabulary by
construction**, and the fourth (CKD) routed only through an accidental substring match that its own
dedicated keyword block failed to produce. **Routing accuracy on this round measures memorization,
not generalizable healthcare detection.** The raw-WDBC variant (0.15 → general) shows what happens
when the names are stripped: zero content-based clinical signal.

## Systematic blind spots (the real deliverable)

1. **`'?'` missingness is invisible everywhere.** Neither the profiler's null strings
   (`""`, n/a, na, null, none, nan, -, --, nil) nor the harness's include '?' — the most common
   UCI/healthcare missing marker. Effects observed: 96.9% '?' in diabetes `weight` counted as a
   normal category; CKD lab-missingness analysis reports 0.0%; CKD's age>89 PHI screen disabled.
   (Ironically, 'None' *is* in the null vocabulary — so diabetes' informative 'None' is treated as
   null while its '?' is treated as signal.)
2. **String / multi-class targets are outside the outcome machinery.** `readmitted` ('<30'/'>30'/'NO')
   produced a nonsense imbalance warning (minority 0.0, 0 positives); WDBC `diagnosis` (B/M) got no
   target treatment at all. Binary-outcome detection assumes numeric 0/1.
3. **Protected-attribute vocabulary is age/sex/payer only.** 'race' never appears in any
   gate/finding/guidance/checklist — for the readmission dataset where race-disparity is the
   canonical fairness concern.
4. **Value-format blindness in compliance screens.** Banded ages ('[90-100)') and '?'-coerced
   numeric ages both evade the Safe Harbor age>89 audit, which parses floats only.
5. **Guidance is name-driven, not structure-driven.** Anonymous ID column → not only unflagged but
   *featured as the primary metric* (mean(col_1)=30,371,831); named ID → correctly ignored.
6. **Hardcoded schemas masquerade as routing skill** (see caveat above).

## Verdict

The harness's **genuine, generalizable strengths** on real healthcare data: patient-level
GroupKFold leakage detection, post-outcome leakage blocking, right-censoring detection from a
(time, event) pair, Safe Harbor age blocking on raw numeric ages, and unique-key identification —
all fired correctly on full-size public data with useful, specific remediation text, and routing +
full pipeline ran sub-second on small clinical datasets (33.6 s at 100k rows).

But the honest headline is: **routing 4/4 is inflated by memorized schemas (one of the four routes
only by accident), and quirk recall on the real-world roughness that healthcare data actually has
is 47%** — `?`-missingness, banded/protected demographics, and string/multi-class targets are
systematically invisible, and one blindness ('?') was observed to *disable a compliance gate*.
For a novel healthcare dataset outside the four memorized vocabularies, expected routing would be
general (as demonstrated by the raw-WDBC and near-threshold CKD runs).

**Recommendations implied by the misses** (for the harness team; not implemented here — measurement
only): add '?' to null vocabularies (or sniff for it), parse age bands and >89 banding explicitly,
extend binary/multi-class outcome detection to string targets, add race to the fairness checklist,
and make ID/leakage detection structural (near-unique columns) rather than name-based.

---

# Round 5 Fix Re-Validation (healthcare-agent-r5) — 2026-11-26

**Scope change vs the measurement above:** Round 5 *modified* the healthcare harness
(`services/healthcare_harness/harness.py`, `playbooks.py`) and its swarm tests to fix the bugs this
report documented. This section re-validates on the SAME cached real datasets (heart failure,
diabetes-130, WDBC raw+named, CKD via the local arff→csv conversion — reused as-is, no re-download
or re-conversion needed). Machine-readable block: `round5_revalidation` in
[`healthcare_validation.json`](healthcare_validation.json) · raw re-run outputs:
`benchmark/real_data/healthcare/round5_*_result.json` · runner:
`benchmark/real_data/healthcare/round5_revalidate.py`.

## What was implemented

1. **P0-3 FAIL-LOUD Safe Harbor age>89 gate.** The gate now parses string ages (`'48'`, `'90'`),
   `'?'`-contaminated cells (`'60?'` → 60 via leading digits; consumes the core
   `coerce_numeric_values` helper that landed concurrently), and HIPAA bands (`'[90-100)'`).
   When the age column exists but holds non-null values that cannot be parsed (`'?ty'`, `'?'`), the
   gate **FAILS** with *"age column unparseable — cannot certify Safe Harbor age>89 aggregation"*
   plus the aggregate-to-90+ remediation — it can never silently skip the >89 screen again.
   Deliberately stricter than the core's majority-unparseable floor: a compliance screen cannot
   certify aggregation while ANY age cell is unreadable (one unreadable cell can hide the >89 value).
2. **`'?'` sentinel missingness.** New `hc_finding_sentinel_marker_missingness` scan treats
   `'?'`, `'NA'`, `'None'` as missing for every column; the lab informative-missingness gate and
   finding are now sentinel-aware (CKD `wbcc` no longer reports 0.0% missing), and order-COUNT
   columns (`num_lab_procedures`) are excluded from the lab-value vocabulary that previously
   mis-matched them.
3. **Banded age >89.** A `'[90-100)'`-style top band fails the PHI gate and fires the
   `hc_finding_safe_harbor_age_aggregation` finding with collapse-to-90+ guidance (Safe Harbor
   applies to banded ages too).
4. **race/ethnicity joins sex/gender in the fairness machinery.** New
   `hc_finding_protected_attribute_fairness` finding (four-fifths / 80% disparate-impact screening
   per protected × outcome pair + subgroup calibration guidance), token-safe column matching, and
   protected-attribute field guidance; the required workflow step now mandates race/ethnicity
   cohort audits.
5. **Multi-class / string targets.** New `hc_finding_multiclass_outcome_target` finding reports the
   class distribution and mandates macro-F1 / AUC-ovr / per-class PR-AUC — never binary-only stats
   on a 3-class target; the longitudinal audit now computes the `'<30'` 30-day readmission share
   for string targets (was `None`).

## Before / after on the real data

| # | Check (dataset) | Before (REAL-DATA round) | After (Round 5) | Status |
|---|---|---|---|---|
| 1 | **CKD age gate fails loudly** | `gate_failures: []` — the `'?'`-coerced age column silently skipped the >89 PHI screen despite a 90-year-old | `hipaa_phi_unmasked_identifier` FAILS: *"age column unparseable — cannot certify Safe Harbor age>89 aggregation (9/400 sampled age values could not be parsed, e.g. row 30: age='?')"* + aggregate-to-90+ remediation | **fixed** |
| 2 | **CKD `'?'` flagged** | `hc_finding_informative_missingness_labs` ran on `wbcc` and reported **0.0% missing** despite 26.5% `'?'` cells | Sentinel scan reports all 24 contaminated columns 1:1 vs ground truth (rbc 38.0%, rbcc 32.75%, wbcc 26.5%, …, age 2.25%); the lab gate fails on rbc/hemo/wbcc/rbcc `'?'` cells | **fixed** |
| 3 | **Diabetes banded age caught** | No safe-harbor age finding/gate fired — `'[90-100)'` invisible to a float-only screen | PHI gate fails on the banded >89 top band; finding reports `bands_over_89=['[90-100)']` with collapse-to-90+ guidance | **fixed** |
| 4 | **Diabetes `readmitted` handled** | `minority_share=0.0, positives=0` nonsense; `readmission_30d_rate_pct=None`; no 3-class guidance | Multi-class finding reports `{NO: 5398, >30: 3510, <30: 1092}` (10k findings sample), adverse class `<30`, macro-F1/AUC-ovr mandate; longitudinal audit reports the `'<30'` share | **fixed** |
| 5 | **Diabetes race handled** | No gate/finding/guidance/checklist text mentioned 'race' at all | Fairness finding lists race + gender and runs four-fifths scans: race × readmitted DIR=0.294 (Other 6.15% vs Asian 20.93% `'<30'` rates — screening trigger, not proof), gender DIR=0.96; workflow step mandates race/ethnicity audits | **fixed** |
| 6 | **Diabetes `weight` `'?'` flagged** | `weight` 96.87% `'?'` counted as a regular categorical value | Sentinel scan flags weight 96.52% (10k sample; 96.87% full-data), medical_specialty 48.4%, payer_code 39.9%, race 2.1%; lab scan now covers max_glu_serum/A1Cresult `'None'` and excludes `num_lab_procedures` | **fixed** |

## Regression checks (all intact)

- **Heart failure:** the 95/94/95 blocker still fires (`rows_age_over_89=3`, `max_age=95`), the
  right-censoring mandate still fails, and no sentinel false-positive fires on the clean panel.
- **Diabetes:** patient-level GroupKFold and discharge-leakage gates still fail; routing still
  healthcare; findings still computed on the 10k truncation.
- **WDBC:** raw still routes general (0.15) and named still routes healthcare (1.0) — identical
  data, name-driven routing unchanged; the named variant's B/M `diagnosis` string target now also
  gets class-aware treatment via the multi-class finding (insight severity).
- **CKD class labels:** the ragged arff row 370 label is now *surfaced* by the multi-class detector
  as a spurious third class (`{ckd: 250, notckd: 149, 'no notckd': 1}`) — previously silent.

## Notes and remaining caveats

- The concurrent core-agent-r5 landed mid-round; this harness consumes its `coerce_numeric_values`
  (age screen), `resolved_target` metadata (multi-class target detection), and its generic
  `core_stat_sentinel_string_columns` finding now fires alongside the healthcare sentinel scan
  (which adds any-rate per-column detail and clinical MNAR remediation).
- The 90-year-old CKD patient parses to 90 — the 90+ aggregate bucket value — so the certification
  failure (correctly) comes from the 9 unparseable `'?'` ages, not from the literal 90.
- **Routing is untouched by design:** the memorization caveat (hardcoded schemas, CKD's accidental
  `wbc`⊂`wbcc` match, zero content-based clinical signal in anonymized data) still stands — routing
  was not in this round's ownership scope.
