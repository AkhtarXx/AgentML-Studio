# Healthcare / Clinical / Claims Benchmark Report (`healthcare-agent-r7`)

**Scope**: 26 benchmark datasets modeled on real famous sources (UCI, Kaggle, PhysioNet/MIMIC-IV, CMS, FDA FAERS, I-SPY 2, HHS/NHSN, Epic Sepsis Model), each 8–20 rows × 8–14 columns, with rotating flaw injection and behavioral ground truth (routing + sub-domain + detection).

**Result: 36/36 test items green (26 datasets + catalog + 4 unit-control tests), 0 xfail, 424 source-level assertions. Routing 26/26, sub-domain 26/26, flaw-detection recall 26/26. Quality-gate contract: 11 declared gates = 11 evaluated results (6 core + 3 typed promotion + 2 new Round 7 gates).**

**Round 3 mission**: implement the healthcare P1 items from the round-2 research (`docs/swarm/research/healthcare_best_practices.md`): H1 complete HIPAA Safe Harbor 18-identifier screening, H2 typed censoring/imbalance gates with semantic detection + calibration-mandate gate (Hosmer-Lemeshow removed), H3 alert-burden/net-benefit screening, H4 provider×specialty upcoding Z-scores + same-day unbundling clusters with the circular `upcoding_flag` parroting removed.

**Round 7 mission** (`docs/research/round7/IMPLEMENTATION_PLAN.md` P0.7 + P1.6-healthcare + P1.7 + lane 09 takeaways 1-6,12,13 / findings F1-F3, F10, F12, F13): honesty limits on the Safe Harbor claim (free text, MIMIC DUA, 5-digit ZIP), the temporal-validation mandate with the Safe-Harbor year-only label and the Nestor-2019 EHR system-change break, the calibration gate's power audit (bootstrap AUROC CI + n_pos flag + EPV), the Epic/Kamran clinician-action proxy gate, and the TRIPOD+AI naming fix.

## Method

- End-to-end via `HarnessOrchestrator.orchestrate()` exactly like `tests/test_sota_banking_ecommerce_30.py`, but with behavioral asserts: failed gates with exact `affected_columns`, `what_to_ignore` matches, `real_data_findings` metrics, and typed-gate `evidence` payloads (not just routing).
- Every dataset asserts healthcare affinity ≥ 0.65 **and** that the healthcare score strictly equals the max across all industries.
- Each dataset carries a per-dataset `verify` function asserting its injected flaw is actually caught, plus negative asserts (no false-positive gates/findings on clean columns).
- One additional unit-level test (`test_h1_value_scan_and_calibration_negative_controls`) proves embedded-PHI value scanning (incl. octet-invalid IPv4 rejection) and that a well-calibrated, discriminating model does **not** fire the calibration/imbalance gates.

## Datasets & injected flaws

| # | Dataset | Modeled after | Sub-domain | Injected flaw | Detection asserted |
|---|---------|---------------|------------|---------------|---------------------|
| 1 | diabetes_130_hospital_readmission | UCI Diabetes 130-US Hospitals | clinical_outcomes | repeated `patient_nbr` encounters → random split leakage | GroupKFold gate fails on `patient_nbr`; overlap ratio 0.5833 |
| 2 | mimic_icu_vitals | MIMIC-IV chartevents/icustays | icu_telemetry | SpO2=104, SBP<DBP, mixed `hospital_expire_flag` in one stay | vitals blocker gate fails on O2Sat/SBP/DBP; mixed-label finding on `icustay_id`; Shock Index 1.74 critical |
| 3 | cms_synthetic_claims | CMS DE-SynPUF / Part B | medical_claims | `allowed_amount > billed_amount` ×2, repeated beneficiary | claims gate fails on `allowed_amount`; ceiling_violation_count==2; grouping gate on `desynpuf_id`; **new** same-day unbundling cluster for D-1002 |
| 4 | heart_failure_clinical_records | UCI Heart Failure (Chicco & Jurman) | clinical_outcomes | post-outcome `discharge_disposition` in mortality model | leakage blocker gate fails; column in `what_to_ignore`; **new** censoring gate also fires on the `time`+`DEATH_EVENT` pair (7/12 censored) |
| 5 | stroke_prediction | Kaggle stroke dataset | clinical_outcomes | raw PHI (name, SSN, MRN, **dob**) + 8.3% stroke positives | HIPAA gate fails on all 4 identifiers; **new** imbalance typed gate fails from value counts |
| 6 | sepsis_early_warning | PhysioNet CiC 2019 Sepsis | icu_telemetry | HR=0 dropout, Temp=51.3°C, Age=-2, un-ordered lactate | vitals gate fails on HR/Temp/**Age**; missingness gate on Lactate; SepsisLabel time-variation NOT false-flagged |
| 7 | breast_cancer_wisconsin_diagnostic | UCI WDBC | clinical_outcomes | high-cardinality surrogate `id` | entropy audit flags unique-key `id`; **all 11 gate results pass** (clean negative control; R7: no timestamps, no sepsis/mortality target) |
| 8 | adverse_drug_events | FDA FAERS | clinical_outcomes | rare serious outcome 1/15 (6.7%) | **new** imbalance typed gate fails on `serious_outcome`; the 6 declared gates stay clean; PR-AUC mandate finding |
| 9 | clinical_lab_panels | MIMIC labevents / core lab | icu_telemetry | unit mix: mg/dL vs mmol/L glucose, mg/dL vs µmol/L creatinine | unit-of-measure-mix finding with min/max + suspected unit pair; missing-Hgb gate |
| 10 | upcoding_fraud_audit | Kaggle Provider Fraud / CMS PI | medical_claims | duplicate `claim_id` (double-billing) + ≥50% top-tier E&M + pre-labeled flags | duplicate-key finding (CLM-8847 ×2); CMS upcoding warning (50.0%); **circularity fixed**: claims gate now PASSES and reports `upcoding_flag` as an UNVERIFIED label |
| 11 | hipaa_phi_identifiers | HIPAA Safe Harbor audit archetype | clinical_outcomes | 6 raw PHI identifier columns incl. bare `dob` | HIPAA gate fails listing all 6; all 6 quarantined in `what_to_ignore` |
| 12 | clinical_trial_adaptive | I-SPY 2 adaptive trial | clinical_outcomes | right-censoring: 5/12 ongoing at data cut | **new** censoring typed GATE fails on `censored_flag`; finding (41.67%) mandates KM/Cox; 6 declared gates stay clean |
| 13 | hospital_capacity_census | HHS Protect / NHSN capacity | clinical_outcomes | occupied > licensed beds (occupancy 104%) | capacity-overflow finding: 2 overflow rows, max 104.0%; 10 gate results pass — **R7: `census_date` now also fires the temporal-validation mandate** (daily census is a time series) |
| 14 | chronic_kidney_disease | UCI CKD | icu_telemetry | negative age (-3) + informative missing creatinine | vitals gate fails on `age`; missingness gate on `serum_creatinine`; no unit-mix false positive |
| 15 | telemedicine_utilization | FAIR Health telehealth | clinical_outcomes | duplicate `encounter_id` with contradictory `no_show_flag` | duplicate/mixed-label finding; GroupKFold gate on repeat patients; HIPAA gate clean |
| 16 | **hipaa_safe_harbor_18_exhaustive** | HIPAA Safe Harbor (45 CFR §164.514(b)(2)(i)(A)–(R)) | clinical_outcomes | `ip_address`, `patient_portal_url`, `license_number` columns + embedded "SSN: 123-45-6789" and email inside `insurance_notes` + unaggregated ages 94/91 | **H1**: HIPAA gate fires on all four (10 previously-missing categories) + `hc_finding_safe_harbor_age_aggregation` (2 rows >89, max 94) |
| 17 | **ongoing_stay_censored_cohort** | MIMIC-IV admissions open-stay extract | clinical_outcomes | 6/12 stays open at data cut (`discharge_date` null) — no censor* column | **H2**: `survival_right_censoring_analysis_mandate` typed GATE fails via ongoing-stay date logic; finding `detection_method=ongoing_stay_date_logic` (50.0%) |
| 18 | **sepsis_model_calibration_audit** | Epic Sepsis Model validation (Wong, JAMA IM 2021) | icu_telemetry | miscalibrated `sepsis_pred_prob` (~0.9 for everyone) | **H2/H3**: calibration gate fails with evidence (Brier ~0.40 vs 0.25 baseline, ECE ~0.39, slope ~0) + alert-burden finding (100% alert rate, sensitivity@top-1 = 1/6) |
| 19 | **rare_sepsis_positive_cohort** | PhysioNet low-prevalence deployment cohort | icu_telemetry | 1 positive `sepsis_label` in 12 (8.3% minority) | **H2**: `class_imbalance_metric_mandate` typed gate fails from actual value counts; calibration/censoring gates asserted quiet |
| 20 | **provider_peer_upcoding_zscore** | CMS Part B provider profiling / NCCI audit | medical_claims | provider at 100% high-tier CPT share (\|Z\|=3.32 vs 12 same-specialty peers) + 3-claim same-day cluster; ceilings clean; NO flag column | **H4**: peer-group Z-score outlier + same-day unbundling cluster in the claims finding while the claims GATE passes (non-circular); duplicate-key finding asserted absent |
| 21 | **ckd_question_mark_sentinels** (R5) | UCI CKD real-data round | icu_telemetry | `'?'` sentinels + age strings `'48'/'90'/'?ty'/'60?'` | HIPAA gate FAILS LOUD (`age column unparseable — cannot certify Safe Harbor age>89 aggregation`) + sentinel-missingness finding + lab gate sees `?` |
| 22 | **diabetes130_banded_age_race_multiclass** (R5) | UCI diabetes-130 real-data round | clinical_outcomes | `[90-100)` band + race + 3-class `readmitted` + 91.7% `?` weight | banded-age 90+ guidance + four-fifths race/gender finding + macro-F1/AUC-ovr mandate + sentinel scan |
| 23 | **sepsis_deterioration_order_proxy** (R7) | Epic Sepsis Model (Wong 2021; Kamran NEJM AI 2024) | icu_telemetry | `*_order*`/`antibiotic*`/`culture*`/`lactate*`/`vasopressor*`/`iv_fluid*` features on a sepsis target | **R7**: `clinician_action_proxy_feature` WARNING gate fails — "re-score before first order; AUROC inflated (Epic 0.63 external)" — with all five order channels listed |
| 24 | **safe_harbor_year_only_admissions** (R7) | Safe Harbor year-only date extracts | clinical_outcomes | `admission_year` carries year granularity only | **R7**: `temporal_validation_mandate` gate fails with the **"no temporal validity evidence"** label + `hc_finding_no_temporal_validity_evidence`; chronological split is impossible, not merely un-done |
| 25 | **ehr_carevue_metavision_migration** (R7) | MIMIC-III CareVue→MetaVision decay (Nestor, MLHC 2019) | icu_telemetry | `fio2` missingness 88.9%→0.0% across the charttime median | **R7**: `hc_finding_ehr_system_change_break` level-shift finding citing Nestor 2019 + leave-site-out & concept-level feature remediation |
| 26 | **clinical_notes_free_text** (R7) | Clinical-notes free-text PHI screens (45 CFR 164.514) | clinical_outcomes | narrative `discharge_note` a regex screen can never certify | **R7**: HIPAA gate FAILS with **"free text NOT certified — manual review required (45 CFR 164.514)"**; categorical `chief_complaint` asserted unflagged |

## What Round 3 changed in `services/healthcare_harness/` (surgical, backward-compatible)

**H1 — Complete Safe Harbor 18** (45 CFR §164.514(b)(2)(i)(A)–(R)):
1. Added the 10 previously-missing identifier categories to `PHI_COLUMN_PATTERNS` (fax, health-plan beneficiary/member/account numbers, certificate/license, vehicle/plate, device serial, URL, IP, biometric, full-face photo); (R) unique-code category remains in the surrogate-id quarantine.
2. Value-level PHI scan extended and **unanchored**: embedded `SSN: 123-45-6789`, phone, email, and IPv4 patterns now fire inside free-text columns; IPv4 requires valid octets (0–255). Value-hit columns are also quarantined in `what_to_ignore`.
3. The age > 89 → **90+ aggregation rule is now enforced** (previously promised in remediation text only): gate 1 fails on recorded ages ≥ 91 and a new `hc_finding_safe_harbor_age_aggregation` finding mandates aggregation, with expert-determination and Limited Data Set + DUA (§164.514(e)) alternatives in the remediation text.

**H2 — Typed gates with semantic detection + calibration mandate**:
4. `survival_right_censoring_analysis_mandate` (warning): detects censoring via explicit flags, **event/time pairs** (e.g. UCI heart-failure `time` + `DEATH_EVENT`), or **ongoing-stay date logic** (admission present, discharge missing at the data cut) — no literal `censor*` name needed.
5. `class_imbalance_metric_mandate` (warning): any complete 0/1 column with n ≥ 8 and minority ≤ 10% — from actual value counts, not name triggers.
6. `outcome_calibration_metric_mandate` (warning): when a probability/risk-score column meets a binary outcome, computes **Brier score, 10-bin ECE (auto-fail n ≥ 40-guarded), and a Newton-Raphson calibration slope/intercept with a separation guard**, and requires calibration-in-the-large reporting per TRIPOD+AI / Van Calster 2019. The **Hosmer-Lemeshow recommendation was removed** from the readmission angle and replaced with slope/intercept + Brier + ECE language in the playbooks.
7. **Follow-up (integrator relaxed the frozen gate-count pins)**: the three typed gates are now **declared** `QualityGate` objects in `get_quality_gates()` — **9 declared gates matching the 9 evaluated `GateCheckResult`s**, all existing gate_ids stable — so the compiled system prompt renders their remediation through the standard QualityGate channel (previously the remediation had to be embedded in each result's `details` because cross-suite assertions pinned the declared count at 6).

**H3 — Alert-burden / net-benefit screening** (P2, done):
8. New `hc_finding_alert_burden_and_net_benefit` finding when a label + risk score coexist: alert burden % at threshold 0.5, sensitivity/PPV, **sensitivity at a top-K (10%) alert budget vs random capture**, and decision-curve net benefit vs treat-all/treat-none baselines (Vickers 2006; Epic Sepsis Model framing per Wong 2021).

**H4 — Non-circular claims upcoding detection** (P2, done):
9. Gate 6 no longer fails merely because a pre-labeled `upcoding_flag` says 1 — flags are reported as **UNVERIFIED labels** for independent verification.
10. The claims finding now computes **provider × specialty peer-group Z-scores** on high-tier CPT share (|Z| > 3 with ≥ 3 same-specialty providers) and **same-day (patient, provider, service_date) unbundling cluster scans**, both of which fire without any pre-labeled flag column and without financial-ceiling violations.

**Regression checks**: `python -m pytest -p no:cacheprovider -q tests/test_swarm_healthcare.py services/healthcare_harness` → green (44/44 in Round 7: 26 dataset cases + catalog + the four unit-control tests + 6 harness-service tests); sibling healthcare consumers (`test_sota_accounting_healthcare_30`, `test_end_to_end`, `test_real_world_behavior_matrix`, `test_review_fixes`, studio executor/lake/actions/charts/MCP-CLI, `test_swarm_core`) all green. No core files, router, orchestrator, or other domains touched.

## What Round 7 changed in `services/healthcare_harness/` (P0.7 + P1.6 + P1.7 + L09 F1-F2)

**P0.7 — Safe Harbor honesty limits** (45 CFR 164.514; lane 09 takeaways 2, 6, F12, F13):
11. **Free text is NOT certified**: columns with name tokens note/comment/desc/text or the profiler's long-string `text` dtype FAIL gate 1 with the exact detail "free text NOT certified — manual review required (45 CFR 164.514)" — a regex PHI screen cannot clear narrative text (best LLM de-id recall < 1.0; institution-specific abbreviations evade patterns).
12. **MIMIC DUA warning**: ≥2 of `subject_id`/`hadm_id`/`icustay_id`/`patientunitstayid` coexisting emit the WARNING finding `hc_finding_physionet_dua_credentialed_schema` — "PhysioNet DUA: do not route credentialed rows to third-party LLM APIs" (DUA v1.5.0, policy post 2023-04-18) — **wired into the `agent_checklist`** as an unsatisfied `chk_finding_*` warning item (a `HealthcareHarness._build_agent_checklist` override, since the base builder only auto-wires failed gates and critical findings).
13. **5-digit ZIP warning**: any column with ≥2 and ≥50% ZIP-shaped 5-digit (or ZIP+4) values emits `hc_finding_safe_harbor_zip_population_rule` — the 20,000-population ZIP-3 rule is unimplemented (no census table); use 3-digit ZIP (rule applied manually) or suppress. 3-digit ZIPs stay quiet; id/count-named columns are excluded.

**P1.6 — Temporal validation (healthcare)** (Nestor 2019; Safe-Harbor year-only tension):
14. New `temporal_validation_mandate` gate (warning): month-or-finer timestamps — detected by name tokens (date/time/timestamp/datetime/dt/year/charttime/admittime/dischtime) or `datetime` dtype, **gated on actual value parsing** so `time_in_hospital`/`ICULOS` durations never misclassify — mandate a chronological (train-earlier/test-later) split **and calibration-over-time** (Brier + slope per time slice; calibration drifts before AUROC).
15. **Year-only dates get a label, not a pass**: Safe-Harbor-stripped year-only columns fail the gate with "no temporal validity evidence" and the `hc_finding_no_temporal_validity_evidence` finding — chronological splits and calibration-over-time are impossible at year granularity, so performance claims are labeled as lacking temporal validity (Nestor 2019 needed MIMIC years under a separate DUA precisely because Safe Harbor cannot support this).
16. **EHR system-change break**: a level shift (≥30pp missingness delta, ≥8 rows per half — both labeled conventions) across the time median emits `hc_finding_ehr_system_change_break` citing Nestor et al. (MLHC 2019 — all tested models decayed across the 2008 CareVue→MetaVision migration) and recommending **leave-site-out** validation + **concept-level features** (Nestor: concept-level cut mortality AUROC loss to 0.06, LOS loss to 0.03).

**P1.7 — Calibration & power on gate 9** (Van Calster 2019; Wynants 2020/PROBAST; L15 F4):
17. When a score meets a binary outcome, the gate evidence now carries a **pure-python bootstrap AUROC with a 95% percentile CI (200 seeded resamples, deterministic)** plus an **n_pos < 20 flag** ("no CI method is safe with few positives, especially near AUROC=1").
18. **Events-per-variable screen**: n_events / n_predictors < 10 (candidate predictors = non-ID, non-free-text columns excluding the outcome and score columns) FAILS the gate with the Wynants/PROBAST basis in the text. Brier/ECE/slope computation unchanged.

**L09 F1-F2 — Clinician-action proxy gate** (Epic Sepsis Model; Kamran NEJM AI 2024):
19. New `clinician_action_proxy_feature` gate (warning): `*_order*`/`antibiotic*`/`culture*`/`lactate*`/`vasopressor*`/`iv_fluid*` columns on a sepsis/deterioration/mortality-like target fail with "clinician-action proxy features — re-score before first order; AUROC inflated (Epic 0.63 external)" plus the Kamran/Wong citations (Sepsis-3 onset is defined from culture + antibiotic orders, so order features leak by construction). Score/probability columns never masquerade as the target; readmission targets are out of scope.

**Naming fix (TRIPOD+AI)**:
20. Gate 9 renamed to "Outcome Calibration Metric Mandate Gate (calibration mandate — Van Calster 2019; TRIPOD+AI is a reporting checklist, not this gate)" — TRIPOD+AI is a 27-item reporting checklist and must not name a calibration gate; the Van Calster 2019 reference is kept.

**In-repo gate-count pins updated 9 → 11** in `tests/test_swarm_healthcare.py` and `services/healthcare_harness/tests/test_healthcare_harness.py`.

## Core change requests (logged, not implemented)

1. ~~Declared-gate count pinned at 6~~ — **resolved by the integrator**: `tests/test_sota_accounting_healthcare_30.py` now asserts `>= 6`, and the 3 typed promotion gates are declared in `get_quality_gates()` (9 total).
2. `libs/harness_core/profiler.py` — `_TARGET_TOKENS` misses `DEATH_EVENT`, `stroke`, `serious_outcome`, `event_death_flag`, `censored_flag`, so the core collinearity/leakage scanner ignores these targets.
3. `libs/harness_core/models.py` — no UCUM unit metadata on `DatasetProfile`; unit-consistency is re-invented per domain.
4. `libs/harness_core/sota_stats.py` — leakage screen is linear-|r|>0.92 only; a single-feature AUROC>0.95 screen would catch monotone post-outcome leakage (e.g. UCI heart-failure `time`).

## Top remaining gaps (honest)

1. **PHI scanning is still lexical-plus-value-regex**: free text is now honestly NOT certified (manual review mandated) but names/addresses/biometric payloads inside free-text cells are still not value-scanned — that needs NLP-grade detection.
2. **The 20,000-population ZIP-3 rule is warned but unimplemented** (no census table): a static ZIP3 population list would let 3-digit truncation be certified rather than manually verified.
3. **Leave-site-out / source-site confound detection (L09 F8-F9) is not computed**: the EHR-break finding recommends leave-site-out validation, but no `hospital_id`/`site` column target-rate variance scan exists.
4. **Subgroup fairness remains guidance-level** (per-group rates + four-fifths are computed; per-group calibration slopes, occult-hypoxemia SpO₂ (Sjoding 2020), race-free eGFR, and cost-as-target label-bias warnings are not).
5. **Still open from lane 09**: DE-SynPUF "synthetic — structure-only" notice, k-anonymity/uniqueness over quasi-identifiers (Rocher/Sweeney), and external-validation `/verify` contract fields (model version, local-validation evidence, monitoring owner).
6. **Small-sample calibration statistics**: at 8–20 rows the ECE auto-fail branch is n≥40-guarded and the slope is skipped under (quasi-)separation; the new bootstrap CI is deterministic (seeded) but inherits the small-sample caveat it itself flags.

## Files

- `tests/test_swarm_healthcare.py` — 26-dataset benchmark + catalog test + unit-control tests (424 asserts; 11 declared / 11 evaluated gates asserted; 4 new Round 7 datasets + 7 new Round 7 unit tests)
- `services/healthcare_harness/harness.py`, `services/healthcare_harness/playbooks.py`, `services/healthcare_harness/tests/test_healthcare_harness.py` — 20 cumulative fixes from Rounds 3/5 plus 10 Round 7 changes (free-text NOT-certified, MIMIC DUA finding + checklist wiring, ZIP rule warning, temporal-validation mandate gate, year-only label finding, EHR-break finding, bootstrap AUC CI + n_pos flag + EPV screen, clinician-action proxy gate, TRIPOD+AI naming fix, gate-count pins 9 → 11)
- `benchmark/results/healthcare.json`, `benchmark/results/healthcare_report.md` — this report
