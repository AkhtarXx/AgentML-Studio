# Healthcare / Clinical / Claims Harness — Best-Practices Gap Analysis

**Agent:** `healthcare-research-agent` (8-agent research swarm) · **Date:** 2026-11-25
**Scope:** fact-based gap analysis of `services/healthcare_harness/` vs. industry best practices. Research-only; no code changed.
**Method:** harness facts read directly from code (file + gate/finding ids cited); every industry claim carries a verified source URL (see §6). HHS.gov de-identification guidance page returned HTTP 403 from this environment, so the authoritative legal text (45 CFR §164.514 via eCFR) was used instead. Web search was unavailable; all sources were fetched and verified directly.

---

## 1. Executive summary (brutal honesty)

- **The harness is genuinely strong on leakage, physiological plausibility, informative missingness, duplicate/label integrity, and claims financial ceilings** — all six gates have working evaluation logic (not stubs) and 15 behavioral tests prove detection (`tests/test_swarm_healthcare.py`).
- **The "HIPAA Safe Harbor 18-Identifier" blocker gate (gate text, `harness.py:901-913`) implements only ~8 of the 18 identifier categories.** Fax, health-plan beneficiary, account, certificate/license, vehicle, device-serial, URL, IP, biometric, and photo identifiers have zero patterns (`PHI_COLUMN_PATTERNS`, `harness.py:243-259`); the Safe Harbor age->90 aggregation rule and non-DOB date elements are not checked at all.
- **Value-level PHI scanning exists only for SSNs, and the anchored regex (`^\d{3}-\d{2}-\d{4}$`, `harness.py:1003`) misses embedded SSNs** like `"SSN: 123-45-6789"`; names/phones/emails in cells of innocently-named columns pass silently.
- **Everything about model validation is guidance-only:** calibration (Brier, ECE, calibration slope), decision curve analysis, net benefit, alert burden, subgroup fairness, and k-anonymity are named in angle text and KPI lists but **nothing computes any of them**; worse, the playbooks still prescribe the Hosmer-Lemeshow test, which the calibration literature recommends against (Van Calster 2019).
- **Claims checks under-deliver vs. their own documentation:** the specialty peer-group Z-score and NCCI unbundling audits are written into angles/playbooks but the code only checks the Paid≤Allowed≤Billed ceiling and parrots pre-labeled `upcoding_flag` columns.
- **SOTA_ROADMAP healthcare items are validated** (see Appendix), but under-prioritized: promoting censoring/imbalance to typed gates is a P1, not a P3, given TRIPOD+AI (BMJ 2024) and the Epic Sepsis Model failure (Wong, JAMA Intern Med 2021: AUROC 0.63, 67% of sepsis missed, alerts on 18% of hospitalizations).

---

## 2. Current harness capabilities (facts from code)

All facts verified by reading `services/healthcare_harness/harness.py`, `services/healthcare_harness/playbooks.py`, and `tests/test_swarm_healthcare.py`. This is a *screening harness*: it profiles uploaded rows and emits guidance; it does not train models or compute metrics like calibration itself.

### 2.1 Routing & sub-domains
- `detect_affinity` (`harness.py:273-367`): ~100 weighted healthcare keywords + exact short clinical cols (`hr`, `map`, `temp`, `resp`, `dod`, `los`) + structural bonuses (patient+clinical +0.30; ≥2 vitals +0.35; claims +0.35) + cross-domain penalty ×0.20.
- `detect_sub_domain` (`harness.py:369-418`): 3 sub-domains — `clinical_outcomes_and_readmission`, `icu_telemetry_and_sepsis_deterioration`, `medical_claims_and_billing_integrity`.
- `get_field_guidance` (`harness.py:420-735`): 7 critical specs (patient/encounter keys, vitals, labs, diagnosis/procedure codes, timestamps, claims money fields, outcome targets) and 4 ignore specs (PHI, surrogate `id`s, post-outcome leakage, post-adjudication artifacts), each with reason/handling/pitfalls.

### 2.2 Quality gates (6, all with real evaluation logic in `evaluate_quality_gates`, `harness.py:982-1311`)
1. **`hipaa_phi_unmasked_identifier`** (blocker, `harness.py:900-913`, eval `1000-1039`): pattern-match on `PHHI_COLUMN_PATTERNS` + SSN value regex on sample cells.
2. **`discharge_post_outcome_leakage`** (blocker, `914-926`, eval `1041-1067`): `discharge_disposition, discharge_status, autopsy_flag, autopsy, death_date, time_of_death, morgue_transfer, post_discharge, cause_of_death` + exact `dod`.
3. **`physiological_vital_sign_impossibility`** (blocker, `927-939`, eval `1069-1153`): per-row bounds HR∈(0,300], SpO2∈(0,100], SBP>DBP>0 (SBP≤350, DBP≤250), Temp_C∈[20,46], Resp∈(0,120], age∈(0,120].
4. **`patient_level_group_kfold_enforcement`** (warning, `940-953`, eval `1155-1209`): fires when a patient id column repeats in samples or `unique_count < row_count` — mandates `GroupKFold(groups=patient_id)`.
5. **`informative_missingness_lab_orders`** (info, `954-966`, eval `1211-1250`): any missingness in lactate/WBC/creatinine/bilirubin/platelets/troponin/blood_culture/ABG/hemoglobin/glucose → mandates `_is_ordered` / `hours_since_last_lab` features before causal forward-fill.
6. **`claims_upcoding_or_allowed_exceeds_billed`** (warning, `967-979`, eval `1252-1309`): negative billed, allowed>billed, paid>allowed, and pre-labeled `upcoding_flag`/`unbundling_flag`/`drg_creep_flag` columns.

### 2.3 Quantitative findings (10, `compute_real_data_findings`, `harness.py:1313-1994`)
1. **`hc_finding_shock_index_and_acuity`** (`1344-1415`): Shock Index=HR/SBP (≥0.9 critical), MAP=(SBP+2·DBP)/3 (<65 hypotension), SBP≤100, RR≥22, SpO2<92 counts — qSOFA/Sepsis-3-consistent thresholds.
2. **`hc_finding_informative_missingness_labs`** (`1418-1482`): per-lab missing % + order-rate by outcome class (MNAR evidence).
3. **`hc_finding_longitudinal_patient_overlap`** (`1484-1528`): unique patients vs rows, repeat-encounter overlap ratio, 30-day readmission rate.
4. **`hc_finding_cms_claims_upcoding_and_integrity`** (`1530-1597`): ceiling violations, high-complexity CPT share (99215/99205/99291/99292/99285), mean billed-to-allowed markup.
5. **`hc_finding_clinical_severity_and_utilization`** (`1599-1692`): threshold breaches for LACE≥10, Charlson≥3, MME≥90, PHQ-9≥15, eGFR<60, SOFA≥2.
6. **`hc_finding_rare_outcome_class_imbalance`** (`1694-1737`): minority class ≤10% (n≥8, binary) → PR-AUC + calibration mandate (no bare ROC-AUC/accuracy).
7. **`hc_finding_lab_unit_of_measure_mix`** (`1739-1802`): separation-band detection of mg/dL-vs-SI mixing for glucose, creatinine, hemoglobin, cholesterol.
8. **`hc_finding_duplicate_records_and_mixed_outcome_labels`** (`1804-1892`): duplicate claim/encounter keys; conflicting stay-level outcome labels with stay-key priority (icustay_id > patientunitstayid > admission_id > hadm_id) and an explicit SepsisLabel exemption (time-varying label).
9. **`hc_finding_survival_censoring`** (`1894-1937`): right-censoring rate from literal `censor*` columns → Kaplan-Meier/Cox/Fine-Gray mandate.
10. **`hc_finding_capacity_occupancy_overflow`** (`1939-1992`): occupied>licensed beds and occupancy>100% detection.

### 2.4 Angles, insights, playbooks
- `get_analysis_angles` (`harness.py:737-895`): 6 angles — shock index/SOFA trajectories, informative missingness, LACE readmission, KM/Cox/Fine-Gray survival, claims upcoding/NCCI/DRG creep, and `hipaa_deidentification_and_clinical_leakage_audit` (angle text promises "HIPAA 18-Identifier Regex & Schema Scan", single-feature AUROC>0.95 screen, and "Subgroup Calibration Slope & ECE" checks — **text only; none computed here**; the single-feature AUROC screen does exist at CORE level, landed round 2 per SOTA_ROADMAP).
- `get_competition_insights` (`1996-2052`): PhysioNet sepsis winners, MIMIC readmission, CMS fraud benchmarks, Fine-Gray + calibration via isotonic/Platt.
- `playbooks.py`: `VITAL_SIGN_BOUNDS` (`14-21`), 3 sub-domain playbooks each with standards (45 CFR 164.514, HRRP, LACE/Charlson, TRIPOD+AI, Sepsis-3, NEWS2, APACHE IV, NCCI, HHS-OIG, ICD-10-CM/CPT/HCPCS/MS-DRG), invariants, formula-level clinical checks, KPIs, and 6-step workflows. Note: `playbooks.py:50` area and `harness.py:807` still prescribe **Hosmer-Lemeshow** (see §4 row 9).

### 2.5 Test-verified behavior (`tests/test_swarm_healthcare.py`)
- 15 datasets modeled on real sources (UCI diabetes-130/MIMIC-IV/CMS De-SynPUF/UCI heart failure/Kaggle stroke/PhysioNet sepsis/UCI WDBC/FDA FAERS/lab panels/Kaggle provider fraud/HIPAA discharge/I-SPY2-style trial/HHS capacity/UCI CKD/telemedicine), 8-20 rows each, ≥10 rotating flaw types; contract = 6 angles, 6 gates, ≥2 findings, 4 insights, ≥5 workflow steps, affinity ≥0.65 and routing must beat every other industry harness (`1209-1265`).
- Tests prove: PHI gate catches `{patient_name, ssn, mrn, dob}` (`374-385`); vitals gate catches O2Sat=104, SBP<DBP, HR=0, Temp=51.3, age=-2/-3 (`164-180`, `431-444`, `976-987`); UoM mix flags glucose 4.7-180 and creatinine 0.8-132 (`638-649`); duplicate claim CLM-8847 and mixed `hospital_expire_flag` within one `icustay_id` (`164-180`, `715-728`); SepsisLabel variation is *not* falsely flagged (`439-440`); censoring 41.67% (`858-866`); capacity 104% (`924-930`).

### 2.6 Mapping against the full 18 HIPAA Safe Harbor identifiers (45 CFR §164.514(b)(2)(i)(A)-(R))

| # | Safe Harbor identifier | Harness coverage | Evidence |
|---|---|---|---|
| A | Names | **PARTIAL** | patterns `patient_name, full_name, first_name, last_name` (column names only; no cell-value name detection) — `harness.py:243-259` |
| B | Geographic subdivisions < State | **PARTIAL** | `street_address, home_address` only; city/county/precinct/ZIP not screened |
| C | All date elements except year; ages >89 aggregated to 90+ | **PARTIAL** | `dob, dob_exact, date_of_birth` caught as PHI; admission/discharge/death dates not screened as PHI (death_date only as leakage); **age 90-120 passes the vitals gate (`harness.py:1123-1127`); no 90+ aggregation check anywhere** |
| D | Telephone numbers | **PARTIAL** | `phone_number` column pattern only; no value-level phone regex |
| E | Fax numbers | **MISSING** | no pattern |
| F | Email addresses | **PARTIAL** | `patient_email` only; a column named `email` would not match |
| G | Social Security numbers | **HAS** | `ssn, social_security` patterns + SSN value regex (but anchored, see §4 row 3) |
| H | Medical record numbers | **HAS** | `mrn, medical_record_number` patterns |
| I | Health plan beneficiary numbers | **MISSING** | `beneficiary_id` is instead treated as a *critical grouping key* (`harness.py:426-451`) |
| J | Account numbers | **MISSING** | `claim_id` treated as critical entity key, never screened as identifier |
| K | Certificate/license numbers | **MISSING** | no pattern |
| L | Vehicle identifiers/serials | **MISSING** | no pattern |
| M | Device identifiers/serials | **MISSING** | no pattern |
| N | Web URLs | **MISSING** | no pattern |
| O | IP addresses | **MISSING** | no pattern |
| P | Biometric identifiers (finger/voice prints) | **MISSING** | no pattern |
| Q | Full-face photos & comparable images | **MISSING** | no pattern |
| R | Any other unique identifying number/characteristic/code | **PARTIAL** | bare `id`, `biopsy_id`, `image_id`, `slide_id` quarantined as *noise* (`IGNORE_OR_DROP`), not as PHI (`harness.py:645-658`) |

**Tally: 8/18 categories with partial-or-full coverage (only G and H fully), 10/18 with zero coverage.**

---

## 3. Industry best practices (numbered, each with source)

**Privacy / de-identification**
1. De-identification must remove all 18 enumerated Safe Harbor identifiers — names, geography < State, all non-year date elements **and ages >89 aggregated to 90+**, phone, fax, email, SSN, MRN, health-plan beneficiary numbers, account numbers, certificate/license numbers, vehicle IDs, device serials, URLs, IPs, biometrics, photos, and any other unique code — or the covered entity must have no actual knowledge of re-identifiability. Source: 45 CFR §164.514(b)(2), eCFR — https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-C/part-164/subpart-E/section-164.514
2. The alternative is **expert determination**: a qualified statistician documents that re-identification risk is "very small"; results and methods must be documented (§164.514(b)(1)). Source: same eCFR section.
3. For research needing dates/town-level geography, a **Limited Data Set** (excludes 16 direct identifiers) under a Data Use Agreement is the sanctioned middle path (§164.514(e)). Source: same eCFR section.
4. Re-identification risk should be quantified (k-anonymity and successors); plain k-anonymity systematically **over-anonymizes** at small sampling fractions — hypothesis-testing-based risk estimates control risk with less information loss. Source: El Emam & Dankar, JAMIA 2008 — https://pubmed.ncbi.nlm.nih.gov/18579830/
5. Synthetic data (CMS DE-SynPUF, Synthea) is the accepted vehicle for developing claims/EHR pipelines without PHI — but CMS states SynPUFs have "**very limited inferential research value**", so results must not be presented as beneficiary estimates. Sources: https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files ; https://github.com/synthetichealth/synthea

**Clinical model validation & reporting**
6. Prediction-model studies (regression or ML) must be reported per the **TRIPOD+AI** 27-item checklist (supersedes TRIPOD 2015), covering fairness, calibration, human-AI interaction, and external validation. Source: Collins et al., BMJ 2024;385:e078378 — https://www.bmj.com/content/385/bmj-2023-078378 (PubMed: https://pubmed.ncbi.nlm.nih.gov/38626948/)
7. Calibration must be reported with **calibration-in-the-large (intercept, target 0), calibration slope (target 1), flexible calibration curves, and Brier score**; the **Hosmer-Lemeshow test should not be used** (uninformative p-value, low power). Source: Van Calster et al., BMC Medicine 2019;17:230 — https://bmcmedicine.biomedcentral.com/articles/10.1186/s12916-019-1466-7
8. Clinical usefulness must be shown via **decision curve analysis / net benefit** across decision thresholds, not AUROC alone; utility-based measures (ΔNB, relative utility) are consistent where NRI is not. Sources: Vickers & Elkin, Med Decis Making 2006 — https://pubmed.ncbi.nlm.nih.gov/17099194/ ; Van Calster et al., Med Decis Making 2013 — https://pubmed.ncbi.nlm.nih.gov/23313931/
9. EHR data quality is assessed across five dimensions — **completeness, correctness, concordance, plausibility, currency** — with validity checks and distribution comparison as methods; threshold-based plausibility is standard but longitudinal score-based QA outperforms fixed thresholds. Sources: Weiskopf & Weng, JAMIA 2013 — https://pubmed.ncbi.nlm.nih.gov/22733976/ ; Wang et al., BMC Med Inform Decis Mak 2021 — https://pubmed.ncbi.nlm.nih.gov/34670548/
10. Widely deployed vendor models can fail silently in external validation: the **Epic Sepsis Model** had hospitalization-level AUROC 0.63, missed 67% of sepsis patients, and generated alert-fatiguing alerts on 18% of hospitalizations. Source: Wong et al., JAMA Intern Med 2021;181(8):1065-1070 — https://pubmed.ncbi.nlm.nih.gov/34152373/ *(note: the swarm brief's "NEJM 2021" attribution is incorrect — the paper is JAMA Internal Medicine.)*

**Clinical prediction standards**
11. **Sepsis-3**: sepsis = life-threatening organ dysfunction (SOFA increase ≥2); septic shock = vasopressors to keep MAP ≥65 mmHg **and** lactate >2 mmol/L; qSOFA (RR≥22, altered mentation, SBP≤100) for non-ICU screening. Source: Singer et al., JAMA 2016;315(8):801-810 — https://pubmed.ncbi.nlm.nih.gov/26903338/
12. Outside the ICU, qSOFA outperformed SOFA for mortality prediction (AUROC 0.81 vs 0.79) precisely because **SOFA depends on laboratory availability** — lab-derived severity scores embed ordering-cadence bias. Source: Seymour et al., JAMA 2016;315(8):762-774 — https://pubmed.ncbi.nlm.nih.gov/26903335/ ; early-ICU mortality prediction must handle heavy first-hours lab missingness (Awad et al. 2017 — https://pubmed.ncbi.nlm.nih.gov/29132626/).
13. **NEWS2** standardizes deterioration scoring on six parameters (RR, SpO2, SBP, pulse, consciousness/new confusion, temperature; +2 for supplemental O2), endorsed by NHS England. Source: Royal College of Physicians — https://www.rcp.ac.uk/improving-care/resources/national-early-warning-score-news-2/
14. Readmission performance under **HRRP** is measured as condition-specific 30-day *risk-standardized* unplanned readmission measures (AMI, COPD, HF, pneumonia, CABG, THA/TKA), with payment penalties capped at 3% and peer-grouping by dual-eligible share — raw readmission rates are not the measure. Source: CMS — https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp

**Fairness / bias**
15. eGFR equations must be **race-free** (CKD-EPI 2021 creatinine and creatinine-cystatin C equations), per NKF/ASN-endorsed work showing removing race with re-fit is more accurate and shrinks group differences. Source: Inker et al., NEJM 2021;385(19):1737-1749 — https://pubmed.ncbi.nlm.nih.gov/34554658/
16. Pulse oximetry carries racial measurement bias: Black patients had ~3× the odds of occult hypoxemia (SaO2≤88% despite SpO2 92-96%); any SpO2-based model or gate inherits this bias. Sources: Sjoding et al., NEJM 2020 — https://pubmed.ncbi.nlm.nih.gov/33326721/ ; Valbuena et al., Chest 2022 — https://pubmed.ncbi.nlm.nih.gov/34592317/
17. Using **cost as a proxy for need** produces large racial bias in care-management algorithms (fixing the label raised Black enrollment from 17.7% to 46.5% at fixed budget); subgroup parity checks (e.g., equalized-odds/TPR-style) are required at deployment. Source: Obermeyer et al., Science 2019;366(6464):447-453 — https://pubmed.ncbi.nlm.nih.gov/31649194/
18. AI-enabled clinical software is regulated as a medical device: FDA maintains an AI-enabled device list plus **Good Machine Learning Practice, Predetermined Change Control Plan, and Transparency guiding principles**. Source: FDA — https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-and-machine-learning-aiml-enabled-medical-devices

**Claims / program integrity**
19. **NCCI** enforces correct coding through Procedure-to-Procedure (PTP) edits (preventing improper code-pair payments) and **Medically Unlikely Edits** (units-of-service ceilings), updated quarterly. Source: CMS — https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits
20. **DRG creep/upcoding is documented and quantified**: OIG chart re-abstraction found 20.8% of 1985 Medicare bills had DRG-changing coding errors, 61.6% of errors over-reimbursed hospitals (~$308M projected); coding-error-driven upcoding remains the classic PPS integrity problem. Sources: Hsia et al., JAMA 1992 — https://pubmed.ncbi.nlm.nih.gov/1640619/ ; Chulis, Med Care Rev 1991 — https://pubmed.ncbi.nlm.nih.gov/10113662/
21. Provider-fraud benchmarks (e.g., the Kaggle Healthcare Provider Fraud Detection dataset used by this harness's tests) drive the standard method stack: provider-level feature aggregation, specialty/peer normalization, and beneficiary-provider graph features. Source: https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis

**FHIR / data standards**
22. The HL7 FHIR R4 **Vital Signs profile** mandates LOINC codes (`http://loinc.org`) for the observation code and **UCUM units** (`http://unitsofmeasure.org`) for every value, plus `dataAbsentReason` when values are missing and a component structure for BP. Source: https://hl7.org/fhir/R4/vitalsigns.html (LOINC: https://loinc.org ; UCUM: https://unitsofmeasure.org)

*Note on the brief's "Launder list of impossible vitals ranges":* no canonical published list under that (or a similar) name could be located or verified; the harness's bounds are consistent with the established threshold-based plausibility literature (Weiskopf & Weng 2013; Wang et al. 2021) and with NEWS2 parameter ranges, which is the defensible sourcing.

---

## 4. Gap analysis table

Status: HAS / PARTIAL / MISSING. Priority: P1 (correctness/compliance) → P2 (major value) → P3 (nice-to-have). Effort: S/M/L.

| Best practice | Harness status | Priority | Effort | Concrete implementation note for THIS codebase |
|---|---|---|---|---|
| 1. Safe Harbor full 18-identifier screening | **PARTIAL** — 8/18 categories, column-name patterns only | P1 | M | Extend `PHI_COLUMN_PATTERNS` (`harness.py:243-259`) with fax, `beneficiary_id/plan_id`, `account_no`, `license_no`, `vin/plate`, `device_serial`, `url`, `ip_address`, `fingerprint/voiceprint`, `photo` patterns; report "N/18 covered" in gate details; also re-classify `beneficiary_id` collision (grouping key vs identifier) |
| 2. Ages >89 → 90+ aggregation; non-DOB date elements as identifiers (Safe Harbor (C)) | **MISSING** | P1 | S | In Gate 3, flag age ∈ (89, 120] as Safe-Harbor-(C) exposure (today `harness.py:1123-1127` accepts 90-120 silently, contradicting the gate's own remediation text "capped at 90+" at `harness.py:911`); in Gate 1, treat date-typed columns (`admission_date`, `death_date`, …) as requiring year-only conversion |
| 3. Value-level PHI regex scanning | **PARTIAL** — SSN only, anchored | P1 | S | Un-anchor the SSN regex (drop `^…$` or use `search`) so `"SSN: 123-45-6789"` matches (`harness.py:1003`); add phone `\(\d{3}\)\s?\d{3}[-.]\d{4}`, email, and IP value regexes to the same scan loop |
| 4. Post-outcome leakage gate | **HAS** — blocker, 9 patterns + `dod`, tested | — | — | Keep; optionally add post-discharge billing totals per blueprint doc `docs/research/additional_industries_playbooks.md` §5.2 |
| 5. Physiological plausibility gate | **HAS** — per-vital bounds + age, `VITAL_SIGN_BOUNDS` in `playbooks.py:14-21` | — | — | Matches plausibility-QA literature; consider two tiers (impossible=blocker vs implausible-but-possible=warning) |
| 6. qSOFA/Sepsis-3 deterioration scan | **HAS** — SI≥0.9, SBP≤100/MAP<65, RR≥22, SpO2<92, lactate>2 in playbooks | — | — | Thresholds exactly match Singer/Seymour JAMA 2016; delta_SOFA≥2 exists only as angle text |
| 7. Patient-grouped CV (GroupKFold) enforcement | **HAS** — gate 4 + overlap finding, tested | — | — | Screening-only by design (no split computed) — appropriate for this harness |
| 8. Informative missingness (MNAR lab orders) | **HAS** — gate 5 + outcome-conditional order rates (finding 2) | — | — | Literature-aligned (PhysioNet winners); strong |
| 9. Calibration mandate (Brier, slope/intercept, ECE) | **PARTIAL** — named in angles/KPIs, never computed; playbooks still cite **Hosmer-Lemeshow** (`harness.py:807`) | P1 | M | Promote to typed gate `outcome_calibration_metric_mandate` firing when outcome columns exist; replace H-L references in `harness.py:807` and `playbooks.py` KPI lists with calibration slope/intercept + Brier + ECE per Van Calster 2019 |
| 10. Class-imbalance PR-AUC mandate | **PARTIAL** — name-triggered finding (≤10%, n≥8) + CORE universal finding (<5%, n≥40) | P2 | S | Roadmap already proposes typed gate; detect outcome-role columns semantically rather than by name substrings (`harness.py:1697-1700`) |
| 11. Right-censoring survival mandate | **PARTIAL** — fires only on literal `censor*`-named columns (`harness.py:1897-1900`) | P1 | S | Detect (time/follow-up col + event/censor col) pairs semantically; promote to typed gate per roadmap item 2 |
| 12. Clinical utility / net benefit (DCA, alert burden) | **MISSING** — utility score appears only as KPI text | P2 | M | When a label + risk-score column (`ai_critical_prob` is already a keyword) coexist, compute alert-share, sensitivity/PPV at fixed threshold vs. treat-all/treat-none baselines (Wong 2021 benchmarks: 18% alerted, 67% missed); add net-benefit KPI to ICU playbook |
| 13. External / temporal validation mandate | **MISSING** | P2 | S | Add TRIPOD+AI-aligned angle check + workflow step requiring external-validation reporting before deployment claims |
| 14. TRIPOD+AI reporting adherence | **MISSING** (TRIPOD+AI named in playbook standards only, `playbooks.py:37`) | P2 | S | Reference the 27-item checklist in workflow steps; add a "TRIPOD+AI completeness" angle check id |
| 15. Demographic subgroup fairness audit | **PARTIAL** — angle 6 prescribes TPR parity/ECE (`harness.py:885`); nothing computed | P2 | M | When race/sex/payer columns exist, compute per-subgroup outcome rate, lab-missingness rate, and SpO2<92 rate; emit parity-gap finding (Obermeyer/Sjoding) |
| 16. SpO2 measurement-bias caveat (occult hypoxemia) | **MISSING** | P2 | S | Add pitfall text to vitals field guidance; compute subgroup hypoxemia rates when race present (Valbuena: SaO2≤88% with SpO2 92-96) |
| 17. Race-free eGFR equation guidance | **PARTIAL** — eGFR<60 threshold in finding 5; no equation guidance | P3 | S | Update `egfr` field guidance to name CKD-EPI 2021 race-free equations (Inker 2021) |
| 18. Cost-as-target label-bias warning | **MISSING** | P2 | S | Add pitfall when the outcome is cost/charges/utilization: cost proxies need, not spend (Obermeyer 2019); relevant to claims sub-domain |
| 19. Claims financial ceiling (0≤Paid≤Allowed≤Billed) | **HAS** — gate 6 + finding 4, row-level, tested | — | — | Works; note reliance on pre-labeled `upcoding_flag` is circular |
| 20. Specialty peer-group upcoding Z-score | **PARTIAL** — promised in angle 5/playbook check 1; only high-tier CPT *share* computed (finding 4) | P2 | M | Group rows by (provider_npi, specialty) and compute Z of high-tier CPT share; flag \|Z\|>3 — pure Python, fits `compute_real_data_findings` |
| 21. NCCI unbundling / same-day pair + MUE units | **PARTIAL** — duplicate claim_id exists (finding 8); same-day (patient, provider, date) pair scan and MUE units check not implemented | P2 | M | Detect same-day claim clusters by (patient_id, provider_npi, service_date); MUE units validation needs CMS tables — emit as flagged recommendation otherwise |
| 22. DRG creep / MCC-tier share | **MISSING** — DRG codes detected as keywords only | P3 | M | If `drg_code` present, compute provider-level MCC-suffixed DRG share (Hsia 1992 baseline) |
| 23. Impossible-day (>24h billed) provider capacity | **MISSING** — angle 5 text + playbook check 3 only | P3 | M | Needs CPT-duration table; start with per-NPI same-day distinct-claim counts as a proxy |
| 24. Hospital capacity overflow (>100%) | **HAS** — finding 10, tested | — | — | Genuinely novel; keep |
| 25. Lab unit-of-measure mix detection | **HAS** — separation bands for glucose/creatinine/hemoglobin/cholesterol, tested | — | — | Heuristic; principled fix = CORE roadmap UCUM unit metadata on `DatasetProfile` columns (FHIR requires UCUM) |
| 26. FHIR/LOINC/UCUM structural validation | **MISSING** | P2 | M | When `loinc_code`/unit columns exist, validate LOINC format and UCUM units per FHIR R4 Vital Signs profile |
| 27. k-anonymity / re-identification risk metric | **MISSING** — mentioned in angle 6 methodology text only | P3 | M | Compute k and uniqueness share over quasi-identifier combos (age band, ZIP3, race, sex); warn that threshold-k over-anonymizes (El Emam 2008) |
| 28. Limited Data Set / DUA pathway guidance | **MISSING** — remediation mentions only Safe Harbor | P3 | S | Add §164.514(e) LDS+DUA alternative to Gate 1 remediation text |
| 29. Synthetic-data provenance caveat | **MISSING** | P3 | S | If `desynpuf_id`/synthetic markers present, emit info finding: CMS SynPUFs have "very limited inferential research value" — no beneficiary-level conclusions |
| 30. Duplicate key + mixed stay-label integrity | **HAS** — finding 8 with icustay-priority and SepsisLabel exemption, tested | — | — | Genuinely strong (no false positives on time-varying sepsis labels) |

---

## 5. Top 5 prioritized recommendations

**R1 — Complete HIPAA Safe Harbor coverage (P1, Effort M).**
*What:* screen all 18 identifier categories, enforce age>89→90+ aggregation and date-element removal, and un-anchor value-level regexes.
*Why (fact-based):* 45 CFR §164.514(b)(2) enumerates 18 identifiers; the gate implements 8 (`harness.py:243-259`, tally in §2.6), its own remediation text promises "age capped at 90+" (`harness.py:911`) but the plausibility gate accepts ages 90-120 (`harness.py:1123-1127`), and the anchored SSN regex (`harness.py:1003`) misses `"SSN: 123-45-6789"`.
*How here:* extend `PHI_COLUMN_PATTERNS` (+10 categories), add a Safe-Harbor-(C) sub-check to gates 1 and 3, add phone/email/IP value regexes to the existing `ssn_value_cols` loop, and add a §164.514(e) LDS/DUA alternative to the remediation text. Add a 16th test dataset exercising fax/beneficiary/URL/IP columns.

**R2 — Promote censoring, class imbalance, and a calibration mandate to typed gates; drop Hosmer-Lemeshow (P1, Effort M).**
*What:* typed `survival_censoring_gate` (semantic time+event pair detection), typed `class_imbalance_pr_auc_gate`, and new `outcome_calibration_metric_mandate` gate.
*Why:* TRIPOD+AI (BMJ 2024) requires calibration and validation reporting; Van Calster 2019 shows H-L is uninformative and defines the slope/intercept/Brier standard — yet the harness prescribes H-L (`harness.py:807`) and only *names* Brier/ECE in angle text. The censoring finding fires only on literal `censor*` column names (`harness.py:1897-1900`), missing `status`/`event_flag` phrasings. This validates-and-upgrades SOTA_ROADMAP healthcare item 2 (see Appendix).
*How here:* three new `QualityGate` objects in `get_quality_gates` + detection logic in `evaluate_quality_gates`; reuse the CORE universal-imbalance machinery; replace H-L strings in `harness.py` and `playbooks.py` with "calibration slope/intercept + Brier + ECE".

**R3 — Add clinical-utility / alert-burden screening for early-warning targets (P2, Effort M).**
*What:* when an outcome label coexists with a risk-score column (`ai_critical_prob`, `sofa`, `news2`), compute alert-share, sensitivity/PPV at a fixed threshold, and net-benefit framing.
*Why:* the Epic Sepsis Model deployed nationally with AUROC 0.63, missing 67% of sepsis while alerting on 18% of hospitalizations (Wong, JAMA Intern Med 2021); discrimination-only evaluation demonstrably misleads; DCA/net-benefit is the accepted standard (Vickers 2006; Van Calster 2013). The harness already lists "PhysioNet Clinical Utility Score & PR-AUC" as a KPI (`harness.py:763`) but computes nothing.
*How here:* new finding `hc_finding_alert_burden_utility` in `compute_real_data_findings` (pure Python: threshold sweep + treat-all/treat-none baselines), plus net-benefit KPI text in the ICU playbook.

**R4 — Implement the claims peer-group Z-score and same-day unbundling scans the angles already promise (P2, Effort M).**
*What:* provider×specialty high-tier CPT share Z-scores (|Z|>3) and same-day (patient_id, provider_npi, service_date) claim-cluster detection.
*Why:* NCCI PTP/MUE edits are the CMS enforcement reality (CMS NCCI page), DRG creep is quantified since Hsia 1992 (20.8% of bills miscoded, 61.6% over-reimbursed), and the harness's own angle 5 / playbook checks 1-2 (`playbooks.py:145-155`) specify these audits — but the code only checks the financial ceiling and reads pre-labeled `upcoding_flag` columns (`harness.py:1258, 1281-1284`), which is circular.
*How here:* extend `hc_finding_cms_claims_upcoding_and_integrity` in `compute_real_data_findings` with a (provider_npi, specialty) grouping pass — pure Python, no new dependencies; document that full NCCI/MUE tables are out of scope and emit them as flagged recommendations.

**R5 — Compute the demographic fairness checks the harness already advertises, with measurement-bias caveats (P2, Effort M).**
*What:* per-subgroup outcome rate, lab-missingness rate, and SpO2<92 rate (parity gaps) when race/sex/payer columns exist; plus pitfall text for SpO2 occult hypoxemia, race-free eGFR, and cost-as-target labels.
*Why:* angle 6 already prescribes "Demographic Subgroup Calibration & Equal Opportunity TPR Parity" (`harness.py:885`) but nothing computes it; the evidence is concrete — Obermeyer 2019 (17.7%→46.5% after label fix), Sjoding 2020 (3× occult hypoxemia), Inker 2021 (race-free eGFR). The harness's playbooks even name these exact biases (`docs/research/additional_industries_playbooks.md` §5.3 angle 6).
*How here:* new finding `hc_finding_subgroup_parity` in `compute_real_data_findings` (group rates by present demographic columns); update `egfr`/`spo2`/cost-target field-guidance pitfall lists; keep severity as `warning` since small samples make parity gaps noisy at 8-20 row scale.

---

## 6. Sources

1. 45 CFR §164.514 (Safe Harbor 18 identifiers; expert determination; Limited Data Sets) — https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-C/part-164/subpart-E/section-164.514
2. Collins GS, Moons KGM, et al. TRIPOD+AI statement. BMJ 2024;385:e078378 — https://www.bmj.com/content/385/bmj-2023-078378 (PubMed: https://pubmed.ncbi.nlm.nih.gov/38626948/)
3. Van Calster B, et al. Calibration: the Achilles heel of predictive analytics. BMC Medicine 2019;17:230 — https://bmcmedicine.biomedcentral.com/articles/10.1186/s12916-019-1466-7
4. Vickers AJ, Elkin EB. Decision curve analysis. Med Decis Making 2006;26(6):565-574 — https://pubmed.ncbi.nlm.nih.gov/17099194/
5. Van Calster B, et al. NRI and decision-analytic measures. Med Decis Making 2013;33(4):490-501 — https://pubmed.ncbi.nlm.nih.gov/23313931/
6. Wong A, et al. External validation of the Epic Sepsis Model. JAMA Intern Med 2021;181(8):1065-1070 — https://pubmed.ncbi.nlm.nih.gov/34152373/
7. Singer M, et al. Sepsis-3 definitions. JAMA 2016;315(8):801-810 — https://pubmed.ncbi.nlm.nih.gov/26903338/
8. Seymour CW, et al. Assessment of clinical criteria for sepsis (Sepsis-3). JAMA 2016;315(8):762-774 — https://pubmed.ncbi.nlm.nih.gov/26903335/
9. Royal College of Physicians. National Early Warning Score (NEWS) 2 — https://www.rcp.ac.uk/improving-care/resources/national-early-warning-score-news-2/
10. Weiskopf NG, Weng C. Methods and dimensions of EHR data quality assessment. JAMIA 2013;20(1):144-151 — https://pubmed.ncbi.nlm.nih.gov/22733976/
11. Wang H, et al. Statistical quality assessment for longitudinal EHR observations. BMC Med Inform Decis Mak 2021;21:289 — https://pubmed.ncbi.nlm.nih.gov/34670548/
12. El Emam K, Dankar FK. Protecting privacy using k-anonymity. JAMIA 2008;15(5):627-637 — https://pubmed.ncbi.nlm.nih.gov/18579830/
13. CMS. Medicare Claims Synthetic Public Use Files (DE-SynPUF) — https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files
14. Synthea Synthetic Patient Generator (MITRE) — https://github.com/synthetichealth/synthea
15. CMS. Hospital Readmissions Reduction Program (HRRP) — https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp
16. CMS. National Correct Coding Initiative (NCCI) edits — https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits
17. Hsia DC, et al. Medicare reimbursement accuracy under PPS, 1985-1988. JAMA 1992;268(7):896-899 — https://pubmed.ncbi.nlm.nih.gov/1640619/
18. Chulis GS. Assessing Medicare's PPS for hospitals. Med Care Rev 1991;48(2):167-206 — https://pubmed.ncbi.nlm.nih.gov/10113662/
19. Inker LA, et al. New creatinine- and cystatin C-based equations to estimate GFR without race. NEJM 2021;385(19):1737-1749 — https://pubmed.ncbi.nlm.nih.gov/34554658/
20. Sjoding MW, et al. Racial bias in pulse oximetry measurement. NEJM 2020;383(25):2477-2478 — https://pubmed.ncbi.nlm.nih.gov/33326721/
21. Valbuena VSM, et al. Racial bias in pulse oximetry among ECMO patients. Chest 2022;161(4):971-978 — https://pubmed.ncbi.nlm.nih.gov/34592317/
22. Obermeyer Z, et al. Dissecting racial bias in an algorithm used to manage the health of populations. Science 2019;366(6464):447-453 — https://pubmed.ncbi.nlm.nih.gov/31649194/
23. FDA. AI-enabled medical devices; GMLP / PCCP / Transparency guiding principles — https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-and-machine-learning-aiml-enabled-medical-devices
24. HL7 FHIR R4 Vital Signs profile (LOINC + UCUM mandatory) — https://hl7.org/fhir/R4/vitalsigns.html (LOINC: https://loinc.org/ ; UCUM: https://unitsofmeasure.org/)
25. Kaggle. Healthcare Provider Fraud Detection Analysis dataset — https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis
26. Awad A, et al. Early hospital mortality prediction of ICU patients (EMPICU). Int J Med Inform 2017;108:185-195 — https://pubmed.ncbi.nlm.nih.gov/29132626/
27. de Kanter E, et al. Adherence to TRIPOD+AI guideline: updated reporting assessment tool. J Clin Epidemiol 2026;191:112118 — https://pubmed.ncbi.nlm.nih.gov/41448505/

---

## Appendix — SOTA_ROADMAP.md healthcare section: validation

`docs/swarm/SOTA_ROADMAP.md` lines 17-19 list two deferred healthcare items; both are **validated** by this research, with refinements:

1. **"Finer sub-domain taxonomy: pharmacovigilance, telehealth, hospital-operations, and imaging as first-class sub-domains."** — **Validated, keep as P3.** The 15-dataset test suite already routes FAERS (`adverse_drug_events`), `telemedicine_utilization`, and `hospital_capacity_census` into the three existing sub-domains with correct flaw detection (verified in `tests/test_swarm_healthcare.py:1084-1206`), and the generic findings (imbalance, duplicates, capacity) fire correctly. The refinement would improve finding *specificity* (e.g., FAERS disproportionality analysis, telehealth no-show fairness) but nothing is broken today. Imaging has no test coverage and no finding support — the most justified addition of the four.
2. **"Promote censoring, capacity-censoring(?), and class-imbalance signals from name-based findings to typed quality gates with remediation text."** — **Validated, but upgrade to P1.** These are exactly the failure modes TRIPOD+AI (source 2) and the calibration literature (source 3) treat as mandatory reporting items, not optional findings; and the current triggers are *name-based* — `hc_finding_survival_censoring` fires only on literal `censor*` columns (`harness.py:1897-1900`) and the imbalance finding only on outcome columns named `outcome/label/sepsis/mortality/readmit/fraud/stroke/flag/...` (`harness.py:1697-1700`). This is recommendation R2.
3. **Adjacent roadmap item relevant to healthcare:** CORE "UCUM unit metadata on `DatasetProfile` columns (unit, magnitude, reference range)" is **validated from the healthcare side** — it is the principled fix for the currently heuristic lab unit-of-measure mix finding (gap row 25) and matches the FHIR Vital Signs requirement for UCUM units (source 24). Prioritizing that CORE item disproportionately benefits the healthcare harness.
