"""Deep domain playbooks for Healthcare, Clinical Outcomes, ICU Telemetry, and Medical Claims analysis.

Covers three core healthcare sub-domains:
1. clinical_outcomes_and_readmission
2. icu_telemetry_and_sepsis_deterioration
3. medical_claims_and_billing_integrity
"""

from __future__ import annotations

from typing import Any

# Physiological plausibility bounds used by clinical telemetry quality gates
VITAL_SIGN_BOUNDS: dict[str, tuple[float, float]] = {
    "heart_rate": (1.0, 300.0),
    "spo2": (1.0, 100.0),
    "systolic_bp": (20.0, 350.0),
    "diastolic_bp": (10.0, 250.0),
    "resp_rate": (1.0, 120.0),
    "temp_c": (20.0, 46.0),
}

HEALTHCARE_SUB_DOMAINS: tuple[str, ...] = (
    "clinical_outcomes_and_readmission",
    "icu_telemetry_and_sepsis_deterioration",
    "medical_claims_and_billing_integrity",
)

SUB_DOMAIN_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "clinical_outcomes_and_readmission": {
        "sub_domain": "clinical_outcomes_and_readmission",
        "title": "Clinical Outcomes, 30-Day Readmission & Longitudinal EHR Analytics",
        "standards_and_frameworks": [
            "HIPAA Privacy Rule Safe Harbor 18-Identifier De-Identification Standard (45 CFR 164.514)",
            "CMS Hospital Readmissions Reduction Program (HRRP) & 30-Day Unplanned Readmission Protocol",
            "LACE Readmission Index & Charlson / Elixhauser Comorbidity Risk Adjustment",
            "TRIPOD+AI & MIMIC-IV Clinical Prediction Benchmark Best Practices",
        ],
        "core_invariants": [
            "HIPAA Safe Harbor PHI Invariant: Direct patient identifiers (SSN, full name, street address, exact DOB > 89 yrs, raw MRN) must be masked or removed prior to analysis.",
            "Patient-Level Group Split Invariant: A patient with multiple encounters (admission_id/encounter_id) must never span both train and validation splits; enforce GroupKFold(groups=patient_id).",
            "Post-Discharge Leakage Invariant: Features recorded at or after outcome determination (discharge_disposition='Expired', death_date, autopsy_flag) must be strictly excluded when predicting index-stay mortality or clinical deterioration.",
            "Competing-Risk Survival Invariant: In-hospital or post-discharge mortality is a competing risk for 30-day readmission (a deceased patient cannot be readmitted).",
        ],
        "clinical_checks": [
            {
                "check_id": "lace_and_comorbidity_scoring",
                "name": "LACE Index & Charlson/Elixhauser Comorbidity Stratification",
                "formula": "LACE = Length_of_Stay_Points + Acuity_Emergency_Admission_Points + Charlson_Comorbidity_Points + ED_Visits_Past_6m_Points",
                "clinical_signal": "LACE score >= 10 indicates high risk (>20%) of 30-day unplanned readmission or death.",
            },
            {
                "check_id": "encounter_velocity_and_recency",
                "name": "Days-Since-Last-Discharge & Prior Utilization Velocity",
                "formula": "days_since_prev_discharge = (current_admit_date - prev_discharge_date).days; inpatient_count_365d",
                "clinical_signal": "Rapid bounce-back admissions (< 14 days) and rising 6-month ED visit velocity dominate static demographic predictors.",
            },
            {
                "check_id": "competing_risk_survival",
                "name": "Kaplan-Meier & Fine-Gray Competing-Risks Time-to-Event Audit",
                "formula": "Hazard h(t|X) = h_0(t) * exp(beta * X) handling right-censoring and mortality competing risk",
                "clinical_signal": "Naive binary classification ignores right-censored patients lost to follow-up and conflates mortality with non-readmission.",
            },
        ],
        "key_kpis": [
            "30-Day Unplanned Readmission Rate (% and Risk-Standardized Readmission Ratio [RSRR])",
            "In-Hospital & 30-Day Post-Admission Mortality Rate (%)",
            "Geometric Mean Length of Stay (GMLOS) vs Expected LOS",
            "LACE Index >= 10 High-Risk Cohort Concentration (%)",
            "AUROC, PR-AUC, Calibration-in-the-Large Intercept (target 0) & Calibration Slope (target 1) + Brier Score and O/E (observed/expected) ratio with a 95% CI across Demographic Subgroups (report per Van Calster 2019 / TRIPOD+AI with the event floors: slope/intercept validated only at >=100 events AND >=100 non-events, flexible calibration curves at >=200/200; do NOT use the Hosmer-Lemeshow test)",
        ],
        "workflow_steps": [
            "Run HIPAA Safe Harbor PHI screening to quarantine unmasked SSNs, patient names, exact DOBs, and raw MRNs.",
            "Audit and drop post-outcome target leakage columns (discharge_disposition, death_date, autopsy_flag, post-discharge codes).",
            "Enforce patient-level GroupKFold(groups=patient_id) and chronological cohort validation across longitudinal encounters.",
            "Engineer LACE Index, Charlson/Elixhauser comorbidity scores, and days-since-last-discharge utilization velocity features.",
            "Evaluate 30-day readmission and mortality using competing-risk survival analysis and calibrated probability curves (Brier score).",
            "Audit subgroup fairness and calibration across age, sex, race/ethnicity, and payer cohorts before clinical decision support deployment (four-fifths 80% disparate-impact screening plus per-group calibration slopes and ECE).",
        ],
    },
    "icu_telemetry_and_sepsis_deterioration": {
        "sub_domain": "icu_telemetry_and_sepsis_deterioration",
        "title": "ICU Bedside Telemetry, Sepsis-3 Early Warning & Physiological Deterioration",
        "standards_and_frameworks": [
            "Sepsis-3 International Consensus Definitions (SOFA Score >= 2 point acute increase)",
            "National Early Warning Score 2 (NEWS2) & APACHE IV ICU Severity Framework",
            "PhysioNet / Computing in Cardiology Sepsis Prediction Challenge Winning Methodology",
        ],
        "core_invariants": [
            "Physiological Plausibility Invariant: Vital signs must obey biological bounds (0 < HR <= 300, 0 < SpO2 <= 100, Systolic_BP > Diastolic_BP > 0, 20 <= Temp_C <= 46).",
            "Informative Missingness Invariant: Clinical lab orders (lactate, blood cultures, troponin, ABG) are ordered selectively when clinicians suspect acute deterioration; missingness is non-random (MNAR) and highly predictive.",
            "Causal Forward-Fill Invariant: Vital signs and labs must only be imputed causally (carry-forward with time-since-last-measurement decay), never via bi-directional interpolation that leaks future clinical collapse.",
        ],
        "clinical_checks": [
            {
                "check_id": "hemodynamic_shock_ratios",
                "name": "Shock Index, Modified Shock Index & Mean Arterial Pressure (MAP) Audit",
                "formula": "Shock_Index = Heart_Rate / Systolic_BP (normal 0.5-0.7; > 0.9 critical); MAP = (SBP + 2 * DBP) / 3 (< 65 mmHg hypotension); Pulse_Pressure = SBP - DBP",
                "clinical_signal": "Rising Shock Index (> 0.9) with narrowing pulse pressure and MAP < 65 mmHg detects compensated septic or hemorrhagic shock hours before overt collapse.",
            },
            {
                "check_id": "clinician_suspicion_lab_frequency",
                "name": "Lab-Ordering Frequency & Time-Since-Last-Measurement Proxy",
                "formula": "lab_count_6h = sum(is_not_null(lactate, wbc, creatinine) in [t-6h, t]); time_since_last_lactate_hours",
                "clinical_signal": "In PhysioNet Sepsis winning solutions, the frequency and acceleration of lactate/WBC measurements encode bedside clinician intuition.",
            },
            {
                "check_id": "sofa_and_news2_organ_dysfunction",
                "name": "Sequential Organ Failure Assessment (SOFA) Delta Trajectory",
                "formula": "delta_SOFA = SOFA(t) - SOFA_baseline(t - 24h) across Respiratory (PaO2/FiO2), Coagulation (Platelets), Liver (Bilirubin), Cardiovascular (MAP/Vasopressors), CNS (GCS), Renal (Creatinine)",
                "clinical_signal": "An acute delta_SOFA >= 2 points in the presence of suspected infection defines clinical Sepsis-3 onset.",
            },
        ],
        "key_kpis": [
            "Early Detection Lead Time (Hours prior to Sepsis-3 / ICU Crash Onset)",
            "PhysioNet Utility Score / Clinical Net Benefit at Target False-Alarm Rate",
            "Alert Burden (% of Encounters Alerted at Threshold) & Sensitivity at Top-K Alert Budget (Epic Sepsis Model lesson: AUROC 0.63, 67% of sepsis missed, alerts on 18% of hospitalizations)",
            "Sensitivity & Positive Predictive Value (PPV / Precision) per 100 Patient-Days",
            "Shock Index (> 0.9) & Hyperlactatemia (Lactate > 2.0 mmol/L) Incidence",
            "Vital Sign Artifact & Impossible Value Rejection Rate (%)",
        ],
        "workflow_steps": [
            "Filter physiological sensor artifacts and enforce biological bounds (HR, SpO2, SBP > DBP, Temp, Resp Rate).",
            "Verify patient-stay grouping (icustay_id / patient_id) and strictly causal timestamp ordering without future interpolation.",
            "Preserve informative missingness: generate binary `_is_ordered` flags, 6h/12h order counts, and `hours_since_last_lab` features before causal forward-filling.",
            "Compute hemodynamic and organ dysfunction ratios: Shock Index (HR/SBP), Mean Arterial Pressure (MAP), Pulse Pressure, and rolling SOFA/NEWS2 deltas.",
            "Evaluate sequential predictions using patient-grouped walk-forward splits and clinical lead-time utility metrics.",
            "Calibrate alert thresholds to minimize ICU alarm fatigue while capturing early septic shock trajectories.",
        ],
    },
    "medical_claims_and_billing_integrity": {
        "sub_domain": "medical_claims_and_billing_integrity",
        "title": "Medical Claims Adjudication, Upcoding/Unbundling Fraud & Provider Integrity",
        "standards_and_frameworks": [
            "CMS Medicare Program Integrity Manual & National Correct Coding Initiative (NCCI)",
            "HHS-OIG Fraud Enforcement Framework (Upcoding, Unbundling, DRG Creep, Phantom Billing)",
            "ICD-10-CM, CPT-4 / HCPCS Level II, and MS-DRG Case-Mix Reimbursement Standards",
        ],
        "core_invariants": [
            "Claims Adjudication Ceiling Invariant: Paid_Amount <= Allowed_Amount <= Billed_Amount, and all claim line charges must be non-negative.",
            "Specialty Peer-Group Normalization Invariant: Provider billing intensity (CPT complexity, average cost per beneficiary) must be benchmarked against providers within the exact same specialty and geographic wage index.",
            "Clinical Coherence Invariant: Procedure codes (CPT/HCPCS) and prescriptions (NDC) must be medically consistent with primary/secondary diagnosis codes (ICD-10-CM) and patient age/sex.",
        ],
        "clinical_checks": [
            {
                "check_id": "upcoding_and_drg_creep_zscore",
                "name": "Provider Specialty Peer-Group Upcoding & DRG Creep Z-Score Test",
                "formula": "High_Complexity_EM_Ratio = count(CPT in {99215, 99205, 99291}) / total_EM_claims; Z_provider = (Ratio_i - Mean_specialty) / SD_specialty",
                "clinical_signal": "Providers billing > 3 SD above specialty peers for top-tier E&M codes or complication-inflated MS-DRGs (MCC/CC) indicate systematic upcoding.",
            },
            {
                "check_id": "ncci_unbundling_and_duplicate_claims",
                "name": "NCCI Procedure Unbundling & Split-Claim Audit",
                "formula": "Same (patient_id, provider_npi, service_date) billing component CPT codes separately instead of comprehensive bundled CPT code",
                "clinical_signal": "Fragmenting a single surgical or laboratory panel into separate component claims inflates reimbursement above the bundled fee schedule.",
            },
            {
                "check_id": "phantom_billing_and_impossible_hours",
                "name": "Provider Daily Capacity & Impossible Service-Hour Audit",
                "formula": "daily_billed_hours(provider_npi, service_date) = sum(cpt_rvu_time_minutes) / 60 > 24 hours",
                "clinical_signal": "Individual rendering NPIs billing > 24 hours of face-to-face timed procedures in a single calendar day signals phantom billing or incident-to abuse.",
            },
        ],
        "key_kpis": [
            "Specialty-Adjusted Upcoding Z-Score & High-Complexity E&M Share (%)",
            "NCCI Unbundling & Duplicate Claim Exposure ($ and % of Total Paid)",
            "Allowed-to-Billed & Paid-to-Allowed Realization Ratios",
            "Provider Daily Timed-Procedure Hours (> 24h Anomaly Count)",
            "Cost per Beneficiary per Month (PMPM) & Risk-Adjusted Case-Mix Index (CMI)",
        ],
        "workflow_steps": [
            "Screen claims schema for HIPAA PHI identifiers and validate monetary invariants (0 <= Paid <= Allowed <= Billed).",
            "Check diagnosis-procedure clinical coherence (ICD-10-CM vs CPT/HCPCS vs patient demographics).",
            "Group claims by (provider_npi, specialty) to compute peer-normalized Z-scores for high-tier E&M upcoding and MS-DRG complication ratios.",
            "Audit same-day (patient_id, provider_npi, service_date) claim clusters for NCCI unbundling and duplicate billing.",
            "Calculate rendering provider daily time capacity (total timed CPT hours per day) and beneficiary-provider network cliques.",
            "Rank flagged providers and claim lines by recoverable overpayment dollar exposure for Special Investigations Unit (SIU) review.",
        ],
    },
}


def get_sub_domain_playbook(sub_domain: str) -> dict[str, Any]:
    """Return the playbook dictionary for a specific healthcare sub-domain."""
    if sub_domain in SUB_DOMAIN_PLAYBOOKS:
        return SUB_DOMAIN_PLAYBOOKS[sub_domain]
    return SUB_DOMAIN_PLAYBOOKS["clinical_outcomes_and_readmission"]


def get_all_playbooks() -> dict[str, dict[str, Any]]:
    """Return all healthcare, clinical, and medical claims playbooks."""
    return dict(SUB_DOMAIN_PLAYBOOKS)
