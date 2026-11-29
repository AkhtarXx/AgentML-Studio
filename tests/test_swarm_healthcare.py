"""Swarm SOTA benchmark: 26 realistic Healthcare / Clinical / Claims datasets.

Each dataset models a real famous source (UCI, Kaggle, PhysioNet/MIMIC, CMS, FDA FAERS,
NSQIP, HHS capacity census, ...) with 8-20 rows and 8-14 realistic columns, plus a
rotating injected flaw (raw PHI, post-outcome leakage, random splits across repeated
patients, impossible vitals / negative age, lab unit-of-measure mix, class imbalance,
duplicate entity keys, mixed mortality labels, right-censoring, occupancy overflow).

Round 5 additions (real-data fixes): '?'-sentinel missingness with FAIL-LOUD
Safe Harbor age>89 certification (CKD case), banded ages ('[90-100)'),
race/ethnicity + sex/gender fairness machinery, and multi-class string targets
(diabetes-130 readmitted NO/>30/<30).

Round 7 additions (P0.7 honesty + P1.6 temporal + P1.7 calibration & power +
L09 F1-F2 Epic/Kamran): MIMIC-schema PhysioNet DUA warning wired into the
agent_checklist, free-text 'NOT certified' Safe Harbor caveat, 5-digit ZIP
population-rule warning, temporal-validation mandate gate (chronological
split + calibration-over-time; year-only dates labeled 'no temporal validity
evidence'), EHR system-change break finding (Nestor 2019), bootstrap AUC CI
+ n_pos<20 flag + events-per-variable EPV screen (Wynants/PROBAST) on the
calibration gate, and the clinician-action proxy feature gate.

Ground truth is behavioral: the orchestrator must route to HEALTHCARE, the healthcare
harness must pick the right sub_domain, and every injected flaw MUST actually be caught
(failed gate, what_to_ignore match, or a real_data_findings entry).

Run only this file (other swarm agents edit sibling files concurrently):
    python -m pytest -p no:cacheprovider -q tests/test_swarm_healthcare.py
"""

from __future__ import annotations

from typing import Any, Callable

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.healthcare_harness.harness import HealthcareHarness
from services.healthcare_harness.playbooks import HEALTHCARE_SUB_DOMAINS
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
    OrchestrationResponse,
)

CLINICAL = "clinical_outcomes_and_readmission"
ICU = "icu_telemetry_and_sepsis_deterioration"
CLAIMS = "medical_claims_and_billing_integrity"


# ---------------------------------------------------------------------------
# Small helpers shared by the per-dataset verification functions
# ---------------------------------------------------------------------------
def _gate_map(resp: OrchestrationResponse) -> dict[str, Any]:
    return {g.gate_id: g for g in resp.primary_harness.gate_results}


def _finding_map(resp: OrchestrationResponse) -> dict[str, Any]:
    return {f.finding_id: f for f in resp.primary_harness.real_data_findings}


def _ignore_cols(resp: OrchestrationResponse) -> set[str]:
    return {c for fg in resp.primary_harness.what_to_ignore for c in fg.matched_columns}


def _critical_cols(resp: OrchestrationResponse) -> set[str]:
    return {c for fg in resp.primary_harness.what_is_critical for c in fg.matched_columns}


def _assert_all_gates_pass(resp: OrchestrationResponse) -> None:
    failed = [g.gate_id for g in resp.primary_harness.gate_results if not g.passed]
    assert failed == [], f"expected all gates to pass, but failed: {failed}"


# ---------------------------------------------------------------------------
# 1) UCI diabetes_130_hospital_readmission (readmitted labels, patient_nbr repeats)
# ---------------------------------------------------------------------------
DIABETES_ROWS: list[dict[str, Any]] = [
    {"encounter_id": "ENC-6641", "patient_nbr": 8222157, "race": "Caucasian", "gender": "Female",
     "age": "[50-60)", "time_in_hospital": 3, "num_lab_procedures": 44, "num_medications": 12,
     "number_inpatient": 1, "diag_1": "250.8", "A1Cresult": None, "readmitted": "<30"},
    {"encounter_id": "ENC-6642", "patient_nbr": 8222157, "race": "Caucasian", "gender": "Female",
     "age": "[50-60)", "time_in_hospital": 7, "num_lab_procedures": 51, "num_medications": 18,
     "number_inpatient": 2, "diag_1": "428.0", "A1Cresult": ">8", "readmitted": "NO"},
    {"encounter_id": "ENC-6643", "patient_nbr": 8222157, "race": "Caucasian", "gender": "Female",
     "age": "[50-60)", "time_in_hospital": 2, "num_lab_procedures": 33, "num_medications": 9,
     "number_inpatient": 3, "diag_1": "250.8", "A1Cresult": None, "readmitted": "<30"},
    {"encounter_id": "ENC-6644", "patient_nbr": 55629181, "race": "AfricanAmerican", "gender": "Male",
     "age": "[60-70)", "time_in_hospital": 5, "num_lab_procedures": 62, "num_medications": 21,
     "number_inpatient": 0, "diag_1": "401.9", "A1Cresult": "Norm", "readmitted": "NO"},
    {"encounter_id": "ENC-6645", "patient_nbr": 55629181, "race": "AfricanAmerican", "gender": "Male",
     "age": "[60-70)", "time_in_hospital": 4, "num_lab_procedures": 47, "num_medications": 16,
     "number_inpatient": 1, "diag_1": "401.9", "A1Cresult": None, "readmitted": ">30"},
    {"encounter_id": "ENC-6646", "patient_nbr": 82242311, "race": "Caucasian", "gender": "Male",
     "age": "[70-80)", "time_in_hospital": 8, "num_lab_procedures": 70, "num_medications": 26,
     "number_inpatient": 2, "diag_1": "414.01", "A1Cresult": ">7", "readmitted": "<30"},
    {"encounter_id": "ENC-6647", "patient_nbr": 82242311, "race": "Caucasian", "gender": "Male",
     "age": "[70-80)", "time_in_hospital": 1, "num_lab_procedures": 28, "num_medications": 8,
     "number_inpatient": 3, "diag_1": "414.01", "A1Cresult": None, "readmitted": "NO"},
    {"encounter_id": "ENC-6648", "patient_nbr": 13098444, "race": "Hispanic", "gender": "Female",
     "age": "[40-50)", "time_in_hospital": 6, "num_lab_procedures": 55, "num_medications": 19,
     "number_inpatient": 0, "diag_1": "427.32", "A1Cresult": "Norm", "readmitted": "NO"},
    {"encounter_id": "ENC-6649", "patient_nbr": 13098444, "race": "Hispanic", "gender": "Female",
     "age": "[40-50)", "time_in_hospital": 3, "num_lab_procedures": 40, "num_medications": 11,
     "number_inpatient": 1, "diag_1": "427.32", "A1Cresult": None, "readmitted": "<30"},
    {"encounter_id": "ENC-6650", "patient_nbr": 90042642, "race": "Other", "gender": "Female",
     "age": "[80-90)", "time_in_hospital": 9, "num_lab_procedures": 66, "num_medications": 24,
     "number_inpatient": 4, "diag_1": "428.22", "A1Cresult": ">8", "readmitted": "<30"},
    {"encounter_id": "ENC-6651", "patient_nbr": 90042642, "race": "Other", "gender": "Female",
     "age": "[80-90)", "time_in_hospital": 5, "num_lab_procedures": 48, "num_medications": 15,
     "number_inpatient": 5, "diag_1": "428.22", "A1Cresult": None, "readmitted": "<30"},
    {"encounter_id": "ENC-6652", "patient_nbr": 90042642, "race": "Other", "gender": "Female",
     "age": "[80-90)", "time_in_hospital": 2, "num_lab_procedures": 35, "num_medications": 10,
     "number_inpatient": 6, "diag_1": "250.02", "A1Cresult": None, "readmitted": "NO"},
]


def _verify_diabetes(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    # Flaw: repeated patient_nbr across encounters -> random split is patient leakage
    assert gm["patient_level_group_kfold_enforcement"].passed is False
    assert "patient_nbr" in gm["patient_level_group_kfold_enforcement"].affected_columns
    fm = _finding_map(resp)
    ov = fm["hc_finding_longitudinal_patient_overlap"].metric_value
    assert ov["unique_patients"] == 5
    assert ov["repeat_encounter_overlap_ratio"] == pytest.approx(1.0 - 5.0 / 12.0, abs=1e-3)
    # Repeated patients must NOT be reported as duplicate-charting / mixed labels
    assert "hc_finding_duplicate_records_and_mixed_outcome_labels" not in fm
    # Critical guidance picks up the real UCI identifiers / target / duration
    crit = _critical_cols(resp)
    assert {"patient_nbr", "readmitted", "time_in_hospital"} <= crit


# ---------------------------------------------------------------------------
# 2) MIMIC-IV ICU hourly vitals (impossible SpO2/SBP-DBP + mixed expire flags)
# ---------------------------------------------------------------------------
MIMIC_ROWS: list[dict[str, Any]] = [
    {"subject_id": 100101, "hadm_id": 200101, "icustay_id": 300101, "charttime": "2026-03-10 01:00",
     "HR": 126, "O2Sat": 104.0, "Temp": 38.6, "SBP": 92, "DBP": 58, "Resp": 24, "Lactate": 4.1,
     "hospital_expire_flag": 1},
    {"subject_id": 100101, "hadm_id": 200101, "icustay_id": 300101, "charttime": "2026-03-10 02:00",
     "HR": 118, "O2Sat": 96, "Temp": 38.1, "SBP": 96, "DBP": 60, "Resp": 22, "Lactate": None,
     "hospital_expire_flag": 0},
    {"subject_id": 100101, "hadm_id": 200101, "icustay_id": 300101, "charttime": "2026-03-10 03:00",
     "HR": 112, "O2Sat": 94, "Temp": 37.9, "SBP": 101, "DBP": 64, "Resp": 20, "Lactate": 3.2,
     "hospital_expire_flag": 1},
    {"subject_id": 100101, "hadm_id": 200101, "icustay_id": 300101, "charttime": "2026-03-10 04:00",
     "HR": 104, "O2Sat": 95, "Temp": 37.6, "SBP": 108, "DBP": 68, "Resp": 18, "Lactate": 2.7,
     "hospital_expire_flag": 1},
    {"subject_id": 100101, "hadm_id": 200102, "icustay_id": 300102, "charttime": "2026-03-11 05:00",
     "HR": 88, "O2Sat": 97, "Temp": 37.2, "SBP": 122, "DBP": 76, "Resp": 16, "Lactate": 1.4,
     "hospital_expire_flag": 0},
    {"subject_id": 100101, "hadm_id": 200102, "icustay_id": 300102, "charttime": "2026-03-11 06:00",
     "HR": 84, "O2Sat": 98, "Temp": 36.9, "SBP": 118, "DBP": 74, "Resp": 15, "Lactate": 1.1,
     "hospital_expire_flag": 0},
    {"subject_id": 100202, "hadm_id": 200201, "icustay_id": 300201, "charttime": "2026-03-12 01:00",
     "HR": 132, "O2Sat": 91, "Temp": 39.2, "SBP": 76, "DBP": 88, "Resp": 28, "Lactate": 5.0,
     "hospital_expire_flag": 1},
    {"subject_id": 100202, "hadm_id": 200201, "icustay_id": 300201, "charttime": "2026-03-12 02:00",
     "HR": 128, "O2Sat": 90, "Temp": 39.0, "SBP": 82, "DBP": 52, "Resp": 26, "Lactate": 4.6,
     "hospital_expire_flag": 1},
    {"subject_id": 100202, "hadm_id": 200201, "icustay_id": 300201, "charttime": "2026-03-12 03:00",
     "HR": 122, "O2Sat": 92, "Temp": 38.7, "SBP": 88, "DBP": 54, "Resp": 24, "Lactate": 3.9,
     "hospital_expire_flag": 1},
    {"subject_id": 100202, "hadm_id": 200201, "icustay_id": 300201, "charttime": "2026-03-12 04:00",
     "HR": 116, "O2Sat": 93, "Temp": 38.3, "SBP": 92, "DBP": 58, "Resp": 22, "Lactate": 3.0,
     "hospital_expire_flag": 1},
    {"subject_id": 100202, "hadm_id": 200201, "icustay_id": 300201, "charttime": "2026-03-12 05:00",
     "HR": 108, "O2Sat": 94, "Temp": 38.0, "SBP": 98, "DBP": 62, "Resp": 20, "Lactate": 2.4,
     "hospital_expire_flag": 1},
    {"subject_id": 100202, "hadm_id": 200201, "icustay_id": 300201, "charttime": "2026-03-12 06:00",
     "HR": 100, "O2Sat": 95, "Temp": 37.7, "SBP": 104, "DBP": 66, "Resp": 19, "Lactate": 2.0,
     "hospital_expire_flag": 1},
]


def _verify_mimic(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    vit = gm["physiological_vital_sign_impossibility"]
    assert vit.passed is False  # SpO2=104 and SBP 76 <= DBP 88
    assert {"O2Sat", "SBP", "DBP"} <= set(vit.affected_columns)
    assert gm["patient_level_group_kfold_enforcement"].passed is False  # repeated subject_id
    assert gm["informative_missingness_lab_orders"].passed is False  # 1 missing Lactate
    assert "Lactate" in gm["informative_missingness_lab_orders"].affected_columns
    # Mixed hospital_expire_flag within one icustay_id = poisoned label
    dup = _finding_map(resp)["hc_finding_duplicate_records_and_mixed_outcome_labels"]
    assert {"icustay_id", "hospital_expire_flag"} <= set(dup.affected_columns)
    assert dup.metric_value["mixed_label_count"] >= 1
    # Shock Index quantitative audit must run on the MIMIC vitals
    si = _finding_map(resp)["hc_finding_shock_index_and_acuity"]
    assert si.severity == "critical"
    assert si.metric_value["max_shock_index"] >= 0.9
    # Round 7 (P0.7): subject_id/hadm_id/icustay_id coexist -> PhysioNet DUA
    # warning fires BEFORE any LLM-call guidance ("do not route credentialed
    # rows to third-party LLM APIs") and is wired into the agent_checklist.
    dua = _finding_map(resp)["hc_finding_physionet_dua_credentialed_schema"]
    assert dua.severity == "warning"
    assert {"subject_id", "hadm_id", "icustay_id"} <= set(dua.affected_columns)
    assert "third-party LLM APIs" in dua.interpretation
    dua_items = [
        i for i in resp.primary_harness.agent_checklist
        if i.item_id == "chk_finding_hc_finding_physionet_dua_credentialed_schema"
    ]
    assert len(dua_items) == 1
    assert dua_items[0].satisfied is False
    assert dua_items[0].severity == "warning"
    # Round 7 (P1.6): charttime carries month-or-finer timestamps -> the
    # temporal-validation mandate fires (chronological split + calibration-
    # over-time) on the hourly ICU telemetry.
    t_gate = gm["temporal_validation_mandate"]
    assert t_gate.passed is False
    assert "charttime" in t_gate.affected_columns


# ---------------------------------------------------------------------------
# 3) CMS De-SynPUF synthetic claims (Allowed > Billed + upcoding flags)
# ---------------------------------------------------------------------------
CMS_ROWS: list[dict[str, Any]] = [
    {"desynpuf_id": "D-1001", "claim_id": "CLM-BC-01", "provider_npi": "1093847561",
     "specialty": "Internal Medicine", "hcpcs_code": "99213", "icd10_dx": "E11.9",
     "service_date": "2026-01-08", "billed_amount": 180.00, "allowed_amount": 96.50,
     "paid_amount": 77.20, "upcoding_flag": 0},
    {"desynpuf_id": "D-1001", "claim_id": "CLM-BC-02", "provider_npi": "1093847561",
     "specialty": "Internal Medicine", "hcpcs_code": "99214", "icd10_dx": "I10",
     "service_date": "2026-01-22", "billed_amount": 240.00, "allowed_amount": 128.00,
     "paid_amount": 102.40, "upcoding_flag": 0},
    {"desynpuf_id": "D-1002", "claim_id": "CLM-BC-03", "provider_npi": "1093847561",
     "specialty": "Internal Medicine", "hcpcs_code": "99215", "icd10_dx": "E11.42",
     "service_date": "2026-02-03", "billed_amount": 1200.00, "allowed_amount": 1450.00,
     "paid_amount": 1450.00, "upcoding_flag": 1},
    {"desynpuf_id": "D-1002", "claim_id": "CLM-BC-04", "provider_npi": "1093847561",
     "specialty": "Internal Medicine", "hcpcs_code": "99291", "icd10_dx": "J96.90",
     "service_date": "2026-02-03", "billed_amount": 980.00, "allowed_amount": 402.00,
     "paid_amount": 321.60, "upcoding_flag": 1},
    {"desynpuf_id": "D-1003", "claim_id": "CLM-BC-05", "provider_npi": "1730259872",
     "specialty": "Cardiology", "hcpcs_code": "93000", "icd10_dx": "I25.10",
     "service_date": "2026-02-11", "billed_amount": 310.00, "allowed_amount": 174.00,
     "paid_amount": 139.20, "upcoding_flag": 0},
    {"desynpuf_id": "D-1003", "claim_id": "CLM-BC-06", "provider_npi": "1730259872",
     "specialty": "Cardiology", "hcpcs_code": "99215", "icd10_dx": "I50.23",
     "service_date": "2026-02-18", "billed_amount": 420.00, "allowed_amount": 226.00,
     "paid_amount": 180.80, "upcoding_flag": 1},
    {"desynpuf_id": "D-1004", "claim_id": "CLM-BC-07", "provider_npi": "1730259872",
     "specialty": "Cardiology", "hcpcs_code": "99215", "icd10_dx": "I21.4",
     "service_date": "2026-03-01", "billed_amount": 420.00, "allowed_amount": 510.00,
     "paid_amount": 510.00, "upcoding_flag": 1},
    {"desynpuf_id": "D-1004", "claim_id": "CLM-BC-08", "provider_npi": "1730259872",
     "specialty": "Cardiology", "hcpcs_code": "93458", "icd10_dx": "I25.118",
     "service_date": "2026-03-04", "billed_amount": 5600.00, "allowed_amount": 2810.00,
     "paid_amount": 2248.00, "upcoding_flag": 0},
    {"desynpuf_id": "D-1005", "claim_id": "CLM-BC-09", "provider_npi": "1669538402",
     "specialty": "Family Practice", "hcpcs_code": "99213", "icd10_dx": "J06.9",
     "service_date": "2026-03-09", "billed_amount": 165.00, "allowed_amount": 89.00,
     "paid_amount": 71.20, "upcoding_flag": 0},
    {"desynpuf_id": "D-1005", "claim_id": "CLM-BC-10", "provider_npi": "1669538402",
     "specialty": "Family Practice", "hcpcs_code": "99214", "icd10_dx": "M54.5",
     "service_date": "2026-03-15", "billed_amount": 215.00, "allowed_amount": 112.00,
     "paid_amount": 89.60, "upcoding_flag": 0},
    {"desynpuf_id": "D-1006", "claim_id": "CLM-BC-11", "provider_npi": "1669538402",
     "specialty": "Family Practice", "hcpcs_code": "99213", "icd10_dx": "Z00.00",
     "service_date": "2026-03-22", "billed_amount": 158.00, "allowed_amount": 85.00,
     "paid_amount": 68.00, "upcoding_flag": 0},
    {"desynpuf_id": "D-1006", "claim_id": "CLM-BC-12", "provider_npi": "1669538402",
     "specialty": "Family Practice", "hcpcs_code": "99214", "icd10_dx": "E78.5",
     "service_date": "2026-03-29", "billed_amount": 205.00, "allowed_amount": 108.00,
     "paid_amount": 86.40, "upcoding_flag": 0},
]


def _verify_cms(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    claims_gate = gm["claims_upcoding_or_allowed_exceeds_billed"]
    assert claims_gate.passed is False  # Allowed > Billed adjudication ceiling broken
    assert "allowed_amount" in claims_gate.affected_columns
    # Repeated beneficiary (desynpuf_id) -> GroupKFold grouping gate must fire
    assert gm["patient_level_group_kfold_enforcement"].passed is False
    assert "desynpuf_id" in gm["patient_level_group_kfold_enforcement"].affected_columns
    cms_f = _finding_map(resp)["hc_finding_cms_claims_upcoding_and_integrity"]
    assert cms_f.severity == "warning"
    assert cms_f.metric_value["ceiling_violation_count"] == 2
    # H4: same-day (patient, provider, date) unbundling cluster detected on
    # beneficiary D-1002 (two claims on 2026-02-03 from the same NPI).
    assert any("D-1002" in c and "2026-02-03" in c for c in cms_f.metric_value["same_day_unbundling_clusters"])
    assert "desynpuf_id" in _critical_cols(resp)


# ---------------------------------------------------------------------------
# 4) UCI heart_failure_clinical_records (discharge_disposition leakage)
# ---------------------------------------------------------------------------
HEART_FAILURE_ROWS: list[dict[str, Any]] = [
    {"age": 68, "anaemia": 0, "creatinine_phosphokinase": 146, "diabetes": 0,
     "ejection_fraction": 20, "high_blood_pressure": 1, "platelets": 162000,
     "serum_creatinine": 1.3, "serum_sodium": 136, "sex": 1, "smoking": 0,
     "time": 45, "DEATH_EVENT": 1, "discharge_disposition": "Expired"},
    {"age": 55, "anaemia": 1, "creatinine_phosphokinase": 231, "diabetes": 1,
     "ejection_fraction": 25, "high_blood_pressure": 0, "platelets": 265000,
     "serum_creatinine": 1.2, "serum_sodium": 137, "sex": 1, "smoking": 1,
     "time": 12, "DEATH_EVENT": 1, "discharge_disposition": "Hospice"},
    {"age": 74, "anaemia": 1, "creatinine_phosphokinase": 582, "diabetes": 0,
     "ejection_fraction": 20, "high_blood_pressure": 1, "platelets": 105000,
     "serum_creatinine": 2.1, "serum_sodium": 132, "sex": 0, "smoking": 0,
     "time": 8, "DEATH_EVENT": 1, "discharge_disposition": "Expired"},
    {"age": 50, "anaemia": 0, "creatinine_phosphokinase": 111, "diabetes": 0,
     "ejection_fraction": 45, "high_blood_pressure": 0, "platelets": 254000,
     "serum_creatinine": 0.9, "serum_sodium": 141, "sex": 1, "smoking": 0,
     "time": 275, "DEATH_EVENT": 0, "discharge_disposition": "Home"},
    {"age": 65, "anaemia": 1, "creatinine_phosphokinase": 91, "diabetes": 1,
     "ejection_fraction": 30, "high_blood_pressure": 1, "platelets": 263358,
     "serum_creatinine": 1.18, "serum_sodium": 135, "sex": 0, "smoking": 0,
     "time": 130, "DEATH_EVENT": 0, "discharge_disposition": "SNF"},
    {"age": 45, "anaemia": 0, "creatinine_phosphokinase": 7861, "diabetes": 0,
     "ejection_fraction": 24, "high_blood_pressure": 0, "platelets": 166000,
     "serum_creatinine": 0.8, "serum_sodium": 138, "sex": 0, "smoking": 1,
     "time": 152, "DEATH_EVENT": 0, "discharge_disposition": "Home"},
    {"age": 82, "anaemia": 1, "creatinine_phosphokinase": 482, "diabetes": 1,
     "ejection_fraction": 15, "high_blood_pressure": 1, "platelets": 83000,
     "serum_creatinine": 2.6, "serum_sodium": 129, "sex": 0, "smoking": 0,
     "time": 6, "DEATH_EVENT": 1, "discharge_disposition": "Expired"},
    {"age": 60, "anaemia": 0, "creatinine_phosphokinase": 351, "diabetes": 0,
     "ejection_fraction": 38, "high_blood_pressure": 0, "platelets": 270000,
     "serum_creatinine": 1.05, "serum_sodium": 140, "sex": 1, "smoking": 1,
     "time": 210, "DEATH_EVENT": 0, "discharge_disposition": "Home"},
    {"age": 72, "anaemia": 0, "creatinine_phosphokinase": 132, "diabetes": 1,
     "ejection_fraction": 35, "high_blood_pressure": 0, "platelets": 248000,
     "serum_creatinine": 0.95, "serum_sodium": 139, "sex": 1, "smoking": 0,
     "time": 178, "DEATH_EVENT": 0, "discharge_disposition": "Rehab"},
    {"age": 58, "anaemia": 1, "creatinine_phosphokinase": 324, "diabetes": 0,
     "ejection_fraction": 22, "high_blood_pressure": 0, "platelets": 134000,
     "serum_creatinine": 1.4, "serum_sodium": 134, "sex": 0, "smoking": 0,
     "time": 57, "DEATH_EVENT": 1, "discharge_disposition": "Expired"},
    {"age": 49, "anaemia": 0, "creatinine_phosphokinase": 246, "diabetes": 0,
     "ejection_fraction": 55, "high_blood_pressure": 0, "platelets": 310000,
     "serum_creatinine": 0.75, "serum_sodium": 143, "sex": 1, "smoking": 0,
     "time": 244, "DEATH_EVENT": 0, "discharge_disposition": "Home"},
    {"age": 78, "anaemia": 1, "creatinine_phosphokinase": 581, "diabetes": 1,
     "ejection_fraction": 28, "high_blood_pressure": 1, "platelets": 75000,
     "serum_creatinine": 2.4, "serum_sodium": 131, "sex": 0, "smoking": 1,
     "time": 190, "DEATH_EVENT": 0, "discharge_disposition": "SNF"},
]


def _verify_heart_failure(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    leak = gm["discharge_post_outcome_leakage"]
    assert leak.passed is False  # discharge_disposition leaks in-hospital mortality
    assert "discharge_disposition" in leak.affected_columns
    assert "discharge_disposition" in _ignore_cols(resp)
    assert gm["physiological_vital_sign_impossibility"].passed is True  # ages plausible
    assert gm["patient_level_group_kfold_enforcement"].passed is True  # one row per patient
    assert "hc_finding_rare_outcome_class_imbalance" not in _finding_map(resp)  # 4/12 deaths
    # H2: 'time' (follow-up days) + DEATH_EVENT form a semantic survival pair:
    # patients alive at the study end are right-censored (7/12).
    cen_gate = gm["survival_right_censoring_analysis_mandate"]
    assert cen_gate.passed is False
    assert {"time", "DEATH_EVENT"} <= set(cen_gate.affected_columns)
    crit = _critical_cols(resp)
    assert {"serum_creatinine", "DEATH_EVENT"} <= crit


# ---------------------------------------------------------------------------
# 5) Kaggle stroke_prediction (raw PHI: name, SSN, MRN, DOB + rare stroke label)
# ---------------------------------------------------------------------------
STROKE_ROWS: list[dict[str, Any]] = [
    {"id": 30669, "gender": "Male", "age": 61, "hypertension": 1, "heart_disease": 1,
     "avg_glucose_level": 228.7, "bmi": 32.6, "smoking_status": "formerly_smoked",
     "stroke": 1, "patient_name": "Marcus Bell", "ssn": "409-17-2836", "mrn": "MRN-100481",
     "dob": "1964-03-12"},
    {"id": 30670, "gender": "Female", "age": 52, "hypertension": 0, "heart_disease": 0,
     "avg_glucose_level": 91.4, "bmi": 27.2, "smoking_status": "never_smoked",
     "stroke": 0, "patient_name": "Diane Torres", "ssn": "218-56-4901", "mrn": "MRN-100482",
     "dob": "1974-07-08"},
    {"id": 30671, "gender": "Male", "age": 73, "hypertension": 1, "heart_disease": 0,
     "avg_glucose_level": 105.2, "bmi": 24.9, "smoking_status": "formerly_smoked",
     "stroke": 0, "patient_name": "Harold Kimura", "ssn": "512-88-2317", "mrn": "MRN-100483",
     "dob": "1953-11-22"},
    {"id": 30672, "gender": "Female", "age": 38, "hypertension": 0, "heart_disease": 0,
     "avg_glucose_level": 82.1, "bmi": 31.1, "smoking_status": "smokes",
     "stroke": 0, "patient_name": "Priya Natarajan", "ssn": "377-45-8812", "mrn": "MRN-100484",
     "dob": "1988-05-30"},
    {"id": 30673, "gender": "Male", "age": 67, "hypertension": 1, "heart_disease": 1,
     "avg_glucose_level": 245.3, "bmi": 29.4, "smoking_status": "formerly_smoked",
     "stroke": 0, "patient_name": "Walter Osei", "ssn": "604-23-7745", "mrn": "MRN-100485",
     "dob": "1959-02-17"},
    {"id": 30674, "gender": "Female", "age": 49, "hypertension": 0, "heart_disease": 0,
     "avg_glucose_level": 95.8, "bmi": None, "smoking_status": "Unknown",
     "stroke": 0, "patient_name": "Elena Vasquez", "ssn": "133-90-5628", "mrn": "MRN-100486",
     "dob": "1977-09-14"},
    {"id": 30675, "gender": "Male", "age": 82, "hypertension": 0, "heart_disease": 1,
     "avg_glucose_level": 78.9, "bmi": 22.1, "smoking_status": "never_smoked",
     "stroke": 0, "patient_name": "Bernard Aldrich", "ssn": "286-31-9047", "mrn": "MRN-100487",
     "dob": "1944-01-05"},
    {"id": 30676, "gender": "Female", "age": 44, "hypertension": 0, "heart_disease": 0,
     "avg_glucose_level": 87.3, "bmi": 26.7, "smoking_status": "smokes",
     "stroke": 0, "patient_name": "Nadia Haddad", "ssn": "518-72-3390", "mrn": "MRN-100488",
     "dob": "1982-12-03"},
    {"id": 30677, "gender": "Male", "age": 58, "hypertension": 1, "heart_disease": 0,
     "avg_glucose_level": 112.6, "bmi": 28.9, "smoking_status": "formerly_smoked",
     "stroke": 0, "patient_name": "Trevor Manning", "ssn": "447-65-1129", "mrn": "MRN-100489",
     "dob": "1968-06-27"},
    {"id": 30678, "gender": "Female", "age": 69, "hypertension": 0, "heart_disease": 0,
     "avg_glucose_level": 88.4, "bmi": 30.0, "smoking_status": "never_smoked",
     "stroke": 0, "patient_name": "Ruth Delgado", "ssn": "129-08-4763", "mrn": "MRN-100490",
     "dob": "1957-04-19"},
    {"id": 30679, "gender": "Other", "age": 35, "hypertension": 0, "heart_disease": 0,
     "avg_glucose_level": 102.5, "bmi": 23.4, "smoking_status": "smokes",
     "stroke": 0, "patient_name": "Jordan Blake", "ssn": "356-97-2814", "mrn": "MRN-100491",
     "dob": "1991-10-21"},
    {"id": 30680, "gender": "Male", "age": 56, "hypertension": 1, "heart_disease": 1,
     "avg_glucose_level": 199.1, "bmi": 33.0, "smoking_status": "smokes",
     "stroke": 0, "patient_name": "Samir Chaudhry", "ssn": "289-64-7530", "mrn": "MRN-100492",
     "dob": "1970-08-11"},
]


def _verify_stroke(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    phi = gm["hipaa_phi_unmasked_identifier"]
    assert phi.passed is False  # unmasked HIPAA Safe Harbor identifiers present
    assert {"patient_name", "ssn", "mrn", "dob"} <= set(phi.affected_columns)
    assert {"patient_name", "ssn", "mrn", "dob", "id"} <= _ignore_cols(resp)
    assert gm["physiological_vital_sign_impossibility"].passed is True  # ages 35-82 fine
    # 1/12 stroke positives (8.3%) -> rare-class imbalance with PR-AUC guidance
    imb = _finding_map(resp)["hc_finding_rare_outcome_class_imbalance"]
    assert "stroke" in imb.affected_columns
    assert "PR-AUC" in imb.recommended_action
    assert imb.metric_value["imbalanced_outcome_columns"]["stroke"]["n_positive"] == 1
    # H2: the promoted imbalance GATE fails from actual value counts
    imb_gate = gm["class_imbalance_metric_mandate"]
    assert imb_gate.passed is False
    assert "stroke" in imb_gate.affected_columns


# ---------------------------------------------------------------------------
# 6) PhysioNet sepsis_early_warning (HR=0 dropout, Temp=51.3, negative Age)
# ---------------------------------------------------------------------------
SEPSIS_ROWS: list[dict[str, Any]] = [
    {"patient_id": "SEP-01", "icustay_id": "ICU-901", "charttime": "2026-03-12 09:00",
     "ICULOS": 1, "HR": 118, "O2Sat": 92, "Temp": 38.4, "SBP": 102, "DBP": 62, "Resp": 24,
     "Age": 67, "Lactate": None, "SepsisLabel": 0},
    {"patient_id": "SEP-01", "icustay_id": "ICU-901", "charttime": "2026-03-12 10:00",
     "ICULOS": 2, "HR": 126, "O2Sat": 90, "Temp": 38.8, "SBP": 96, "DBP": 58, "Resp": 26,
     "Age": 67, "Lactate": 4.2, "SepsisLabel": 0},
    {"patient_id": "SEP-01", "icustay_id": "ICU-901", "charttime": "2026-03-12 11:00",
     "ICULOS": 3, "HR": 132, "O2Sat": 89, "Temp": 39.1, "SBP": 92, "DBP": 54, "Resp": 28,
     "Age": 67, "Lactate": 4.6, "SepsisLabel": 1},
    {"patient_id": "SEP-01", "icustay_id": "ICU-901", "charttime": "2026-03-12 12:00",
     "ICULOS": 4, "HR": 138, "O2Sat": 87, "Temp": 39.3, "SBP": 88, "DBP": 52, "Resp": 30,
     "Age": 67, "Lactate": 5.1, "SepsisLabel": 1},
    {"patient_id": "SEP-02", "icustay_id": "ICU-902", "charttime": "2026-03-12 14:00",
     "ICULOS": 1, "HR": 96, "O2Sat": 97, "Temp": 37.1, "SBP": 128, "DBP": 78, "Resp": 18,
     "Age": -2, "Lactate": 1.8, "SepsisLabel": 0},
    {"patient_id": "SEP-02", "icustay_id": "ICU-902", "charttime": "2026-03-12 15:00",
     "ICULOS": 2, "HR": 92, "O2Sat": 98, "Temp": 36.9, "SBP": 124, "DBP": 76, "Resp": 17,
     "Age": -2, "Lactate": None, "SepsisLabel": 0},
    {"patient_id": "SEP-02", "icustay_id": "ICU-902", "charttime": "2026-03-12 16:00",
     "ICULOS": 3, "HR": 88, "O2Sat": 98, "Temp": 36.8, "SBP": 122, "DBP": 75, "Resp": 16,
     "Age": -2, "Lactate": 1.3, "SepsisLabel": 0},
    {"patient_id": "SEP-02", "icustay_id": "ICU-902", "charttime": "2026-03-12 17:00",
     "ICULOS": 4, "HR": 84, "O2Sat": 99, "Temp": 36.7, "SBP": 120, "DBP": 74, "Resp": 15,
     "Age": -2, "Lactate": 1.1, "SepsisLabel": 0},
    {"patient_id": "SEP-03", "icustay_id": "ICU-903", "charttime": "2026-03-13 08:00",
     "ICULOS": 1, "HR": 0, "O2Sat": 96, "Temp": 37.4, "SBP": 118, "DBP": 72, "Resp": 16,
     "Age": 52, "Lactate": None, "SepsisLabel": 0},
    {"patient_id": "SEP-03", "icustay_id": "ICU-903", "charttime": "2026-03-13 09:00",
     "ICULOS": 2, "HR": 104, "O2Sat": 94, "Temp": 37.9, "SBP": 106, "DBP": 66, "Resp": 21,
     "Age": 52, "Lactate": 2.9, "SepsisLabel": 0},
    {"patient_id": "SEP-03", "icustay_id": "ICU-903", "charttime": "2026-03-13 10:00",
     "ICULOS": 3, "HR": 0, "O2Sat": 93, "Temp": 51.3, "SBP": 98, "DBP": 60, "Resp": 26,
     "Age": 52, "Lactate": 3.6, "SepsisLabel": 1},
    {"patient_id": "SEP-03", "icustay_id": "ICU-903", "charttime": "2026-03-13 11:00",
     "ICULOS": 4, "HR": 116, "O2Sat": 91, "Temp": 38.6, "SBP": 92, "DBP": 56, "Resp": 27,
     "Age": 52, "Lactate": 4.4, "SepsisLabel": 1},
]


def _verify_sepsis(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    vit = gm["physiological_vital_sign_impossibility"]
    assert vit.passed is False  # HR=0 sensor dropout, Temp=51.3C, negative Age
    assert {"HR", "Temp", "Age"} <= set(vit.affected_columns)
    lab_gate = gm["informative_missingness_lab_orders"]
    assert lab_gate.passed is False  # 3 un-ordered Lactate draws (clinician suspicion)
    assert "Lactate" in lab_gate.affected_columns
    # SepsisLabel legitimately varies within a stay -> must NOT be flagged as mixed labels
    assert "hc_finding_duplicate_records_and_mixed_outcome_labels" not in _finding_map(resp)
    assert gm["patient_level_group_kfold_enforcement"].passed is False  # repeated patients
    assert _finding_map(resp)["hc_finding_shock_index_and_acuity"].metric_value[
        "max_shock_index"
    ] >= 1.4  # 138/88 compensated shock


# ---------------------------------------------------------------------------
# 7) UCI breast_cancer_wisconsin_diagnostic (clean data, high-cardinality id noise)
# ---------------------------------------------------------------------------
BREAST_ROWS: list[dict[str, Any]] = [
    {"id": 842302, "diagnosis": "M", "radius_mean": 17.99, "texture_mean": 10.38,
     "perimeter_mean": 122.8, "area_mean": 1001.0, "smoothness_mean": 0.1184,
     "compactness_mean": 0.2776, "concavity_mean": 0.3001, "symmetry_mean": 0.2419,
     "fractal_dimension_mean": 0.07871},
    {"id": 842517, "diagnosis": "M", "radius_mean": 20.57, "texture_mean": 17.77,
     "perimeter_mean": 132.9, "area_mean": 1326.0, "smoothness_mean": 0.0847,
     "compactness_mean": 0.0786, "concavity_mean": 0.089, "symmetry_mean": 0.1812,
     "fractal_dimension_mean": 0.05667},
    {"id": 843009, "diagnosis": "M", "radius_mean": 19.69, "texture_mean": 21.25,
     "perimeter_mean": 130.0, "area_mean": 1203.0, "smoothness_mean": 0.1096,
     "compactness_mean": 0.1599, "concavity_mean": 0.1974, "symmetry_mean": 0.2069,
     "fractal_dimension_mean": 0.05999},
    {"id": 843483, "diagnosis": "M", "radius_mean": 21.08, "texture_mean": 25.41,
     "perimeter_mean": 138.5, "area_mean": 1400.0, "smoothness_mean": 0.0932,
     "compactness_mean": 0.1304, "concavity_mean": 0.2137, "symmetry_mean": 0.2621,
     "fractal_dimension_mean": 0.07126},
    {"id": 843581, "diagnosis": "M", "radius_mean": 14.34, "texture_mean": 13.61,
     "perimeter_mean": 92.5, "area_mean": 655.0, "smoothness_mean": 0.094,
     "compactness_mean": 0.2152, "concavity_mean": 0.2414, "symmetry_mean": 0.2149,
     "fractal_dimension_mean": 0.07678},
    {"id": 843791, "diagnosis": "B", "radius_mean": 12.45, "texture_mean": 15.7,
     "perimeter_mean": 82.6, "area_mean": 477.0, "smoothness_mean": 0.1278,
     "compactness_mean": 0.17, "concavity_mean": 0.1578, "symmetry_mean": 0.27,
     "fractal_dimension_mean": 0.08633},
    {"id": 844357, "diagnosis": "B", "radius_mean": 11.42, "texture_mean": 20.38,
     "perimeter_mean": 77.58, "area_mean": 386.1, "smoothness_mean": 0.1425,
     "compactness_mean": 0.2839, "concavity_mean": 0.2414, "symmetry_mean": 0.1807,
     "fractal_dimension_mean": 0.05688},
    {"id": 844589, "diagnosis": "B", "radius_mean": 11.21, "texture_mean": 19.35,
     "perimeter_mean": 73.1, "area_mean": 375.4, "smoothness_mean": 0.1063,
     "compactness_mean": 0.0898, "concavity_mean": 0.0726, "symmetry_mean": 0.1966,
     "fractal_dimension_mean": 0.05943},
    {"id": 845236, "diagnosis": "B", "radius_mean": 13.05, "texture_mean": 18.59,
     "perimeter_mean": 85.1, "area_mean": 527.2, "smoothness_mean": 0.0998,
     "compactness_mean": 0.1075, "concavity_mean": 0.1069, "symmetry_mean": 0.1823,
     "fractal_dimension_mean": 0.06286},
    {"id": 846022, "diagnosis": "B", "radius_mean": 12.82, "texture_mean": 17.15,
     "perimeter_mean": 83.5, "area_mean": 509.3, "smoothness_mean": 0.1043,
     "compactness_mean": 0.1147, "concavity_mean": 0.0966, "symmetry_mean": 0.2196,
     "fractal_dimension_mean": 0.06557},
    {"id": 846381, "diagnosis": "B", "radius_mean": 10.51, "texture_mean": 23.09,
     "perimeter_mean": 66.85, "area_mean": 329.6, "smoothness_mean": 0.1075,
     "compactness_mean": 0.1282, "concavity_mean": 0.1075, "symmetry_mean": 0.2346,
     "fractal_dimension_mean": 0.06222},
    {"id": 847422, "diagnosis": "B", "radius_mean": 10.6, "texture_mean": 16.03,
     "perimeter_mean": 68.6, "area_mean": 344.3, "smoothness_mean": 0.0896,
     "compactness_mean": 0.1157, "concavity_mean": 0.0912, "symmetry_mean": 0.2146,
     "fractal_dimension_mean": 0.05993},
]


def _verify_breast(resp: OrchestrationResponse) -> None:
    _assert_all_gates_pass(resp)  # clean dataset: no PHI, leakage, or impossible vitals
    fm = _finding_map(resp)
    # Per-row surrogate `id` must be flagged as high-cardinality noise
    entropy = fm["sota_stat_entropy_and_cardinality_audit"]
    assert "id" in entropy.metric_value["unique_key_identifier_columns"]
    assert "id" in _ignore_cols(resp)
    # M/B string labels are not rare binary positives -> no imbalance mandate
    assert "hc_finding_rare_outcome_class_imbalance" not in fm
    assert "hc_finding_duplicate_records_and_mixed_outcome_labels" not in fm
    assert "diagnosis" in _critical_cols(resp)


# ---------------------------------------------------------------------------
# 8) FDA FAERS adverse_drug_events (rare serious outcome 1/15 -> PR-AUC mandate)
# ---------------------------------------------------------------------------
ADE_ROWS: list[dict[str, Any]] = [
    {"safety_report_id": "AE-2026-0001", "patient_id": "PAT-AE-01", "patient_age": 64,
     "patient_sex": "M", "drug_name": "Metformin", "indication": "Type 2 Diabetes",
     "reaction_meddra": "Nausea", "onset_days": 5, "dose_mg": 1000, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0002", "patient_id": "PAT-AE-02", "patient_age": 57,
     "patient_sex": "F", "drug_name": "Lisinopril", "indication": "Hypertension",
     "reaction_meddra": "Dizziness", "onset_days": 2, "dose_mg": 10, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0003", "patient_id": "PAT-AE-03", "patient_age": 71,
     "patient_sex": "M", "drug_name": "Atorvastatin", "indication": "Hyperlipidemia",
     "reaction_meddra": "Myalgia", "onset_days": 9, "dose_mg": 40, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0004", "patient_id": "PAT-AE-04", "patient_age": 45,
     "patient_sex": "F", "drug_name": "Amoxicillin", "indication": "Bacterial Sinusitis",
     "reaction_meddra": "Rash", "onset_days": 3, "dose_mg": 500, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0005", "patient_id": "PAT-AE-05", "patient_age": 82,
     "patient_sex": "F", "drug_name": "Warfarin", "indication": "Atrial Fibrillation",
     "reaction_meddra": "Gingival bleeding", "onset_days": 14, "dose_mg": 5, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0006", "patient_id": "PAT-AE-06", "patient_age": 38,
     "patient_sex": "M", "drug_name": "Ibuprofen", "indication": "Osteoarthritis",
     "reaction_meddra": "Dyspepsia", "onset_days": 1, "dose_mg": 600, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0007", "patient_id": "PAT-AE-07", "patient_age": 29,
     "patient_sex": "F", "drug_name": "Sertraline", "indication": "Major Depressive Disorder",
     "reaction_meddra": "Insomnia", "onset_days": 6, "dose_mg": 50, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0008", "patient_id": "PAT-AE-08", "patient_age": 66,
     "patient_sex": "M", "drug_name": "Metformin", "indication": "Type 2 Diabetes",
     "reaction_meddra": "Lactic acidosis", "onset_days": 11, "dose_mg": 2000, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0009", "patient_id": "PAT-AE-09", "patient_age": 53,
     "patient_sex": "F", "drug_name": "Hydrochlorothiazide", "indication": "Hypertension",
     "reaction_meddra": "Hypokalemia", "onset_days": 8, "dose_mg": 25, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0010", "patient_id": "PAT-AE-10", "patient_age": 78,
     "patient_sex": "M", "drug_name": "Diclofenac", "indication": "Chronic Back Pain",
     "reaction_meddra": "Upper GI haemorrhage", "onset_days": 4, "dose_mg": 75, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0011", "patient_id": "PAT-AE-11", "patient_age": 61,
     "patient_sex": "F", "drug_name": "Carvedilol", "indication": "Heart Failure",
     "reaction_meddra": "Bradycardia", "onset_days": 7, "dose_mg": 12.5, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0012", "patient_id": "PAT-AE-12", "patient_age": 49,
     "patient_sex": "M", "drug_name": "Allopurinol", "indication": "Gout",
     "reaction_meddra": "Pruritus", "onset_days": 10, "dose_mg": 300, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0013", "patient_id": "PAT-AE-13", "patient_age": 88,
     "patient_sex": "F", "drug_name": "Ramipril", "indication": "Hypertension",
     "reaction_meddra": "Angioedema", "onset_days": 3, "dose_mg": 10, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0014", "patient_id": "PAT-AE-14", "patient_age": 34,
     "patient_sex": "M", "drug_name": "Omeprazole", "indication": "GERD",
     "reaction_meddra": "Headache", "onset_days": 21, "dose_mg": 20, "route": "Oral",
     "serious_outcome": 0},
    {"safety_report_id": "AE-2026-0015", "patient_id": "PAT-AE-15", "patient_age": 59,
     "patient_sex": "F", "drug_name": "Isoniazid", "indication": "Latent TB Prophylaxis",
     "reaction_meddra": "Hepatic failure", "onset_days": 26, "dose_mg": 300, "route": "Oral",
     "serious_outcome": 1},
]


def _verify_ade(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    # The six declared gates stay clean (no PHI / vitals / claims anomalies in
    # pharmacovigilance); the promoted imbalance GATE now fails on 1/15 positives.
    for gate_id in (
        "hipaa_phi_unmasked_identifier",
        "discharge_post_outcome_leakage",
        "physiological_vital_sign_impossibility",
        "patient_level_group_kfold_enforcement",
        "informative_missingness_lab_orders",
        "claims_upcoding_or_allowed_exceeds_billed",
    ):
        assert gm[gate_id].passed is True, gate_id
    imb_gate = gm["class_imbalance_metric_mandate"]
    assert imb_gate.passed is False
    assert "serious_outcome" in imb_gate.affected_columns
    fm = _finding_map(resp)
    imb = fm["hc_finding_rare_outcome_class_imbalance"]
    assert "serious_outcome" in imb.affected_columns
    det = imb.metric_value["imbalanced_outcome_columns"]["serious_outcome"]
    assert det["n_positive"] == 1
    assert det["positive_rate_pct"] == pytest.approx(100.0 / 15.0, abs=0.05)
    assert "PR-AUC" in imb.recommended_action  # rare-event metric mandate
    assert "hc_finding_duplicate_records_and_mixed_outcome_labels" not in fm
    assert "serious_outcome" in _critical_cols(resp)


# ---------------------------------------------------------------------------
# 9) clinical_lab_panels (glucose/creatinine unit-of-measure mix + missing Hgb)
# ---------------------------------------------------------------------------
LAB_ROWS: list[dict[str, Any]] = [
    {"specimen_id": "SPEC-73001", "patient_id": "PAT-LP-01", "panel_name": "CMP",
     "collected_time": "2026-04-02 07:30", "glucose": 95, "creatinine": 0.9, "sodium": 139,
     "potassium": 4.2, "hemoglobin": 14.1, "critical_flag": 0},
    {"specimen_id": "SPEC-73002", "patient_id": "PAT-LP-02", "panel_name": "CMP",
     "collected_time": "2026-04-02 07:45", "glucose": 4.7, "creatinine": 1.1, "sodium": 141,
     "potassium": 4.0, "hemoglobin": None, "critical_flag": 0},
    {"specimen_id": "SPEC-73003", "patient_id": "PAT-LP-01", "panel_name": "CMP",
     "collected_time": "2026-04-02 08:10", "glucose": 132, "creatinine": 98.0, "sodium": 138,
     "potassium": 4.5, "hemoglobin": 13.6, "critical_flag": 0},
    {"specimen_id": "SPEC-73004", "patient_id": "PAT-LP-03", "panel_name": "CBC",
     "collected_time": "2026-04-02 08:30", "glucose": 5.2, "creatinine": 1.4, "sodium": 140,
     "potassium": 4.1, "hemoglobin": 15.0, "critical_flag": 0},
    {"specimen_id": "SPEC-73005", "patient_id": "PAT-LP-02", "panel_name": "CMP",
     "collected_time": "2026-04-02 09:05", "glucose": 110, "creatinine": 132.0, "sodium": 137,
     "potassium": 3.9, "hemoglobin": 12.2, "critical_flag": 0},
    {"specimen_id": "SPEC-73006", "patient_id": "PAT-LP-04", "panel_name": "CMP",
     "collected_time": "2026-04-02 09:40", "glucose": 88, "creatinine": 0.8, "sodium": 142,
     "potassium": 3.6, "hemoglobin": None, "critical_flag": 0},
    {"specimen_id": "SPEC-73007", "patient_id": "PAT-LP-05", "panel_name": "CMP",
     "collected_time": "2026-04-02 10:15", "glucose": 180, "creatinine": 2.1, "sodium": 136,
     "potassium": 5.1, "hemoglobin": 10.8, "critical_flag": 1},
    {"specimen_id": "SPEC-73008", "patient_id": "PAT-LP-03", "panel_name": "CBC",
     "collected_time": "2026-04-02 10:50", "glucose": 5.8, "creatinine": 1.0, "sodium": 139,
     "potassium": 4.3, "hemoglobin": 9.7, "critical_flag": 0},
    {"specimen_id": "SPEC-73009", "patient_id": "PAT-LP-06", "panel_name": "CMP",
     "collected_time": "2026-04-02 11:20", "glucose": 122, "creatinine": 115.0, "sodium": 138,
     "potassium": 4.4, "hemoglobin": 7.2, "critical_flag": 1},
    {"specimen_id": "SPEC-73010", "patient_id": "PAT-LP-07", "panel_name": "CMP",
     "collected_time": "2026-04-02 12:00", "glucose": 76, "creatinine": 0.9, "sodium": 145,
     "potassium": 3.8, "hemoglobin": 13.9, "critical_flag": 0},
    {"specimen_id": "SPEC-73011", "patient_id": "PAT-LP-05", "panel_name": "CMP",
     "collected_time": "2026-04-02 12:35", "glucose": 140, "creatinine": 1.6, "sodium": 134,
     "potassium": 5.3, "hemoglobin": 11.5, "critical_flag": 0},
    {"specimen_id": "SPEC-73012", "patient_id": "PAT-LP-08", "panel_name": "CMP",
     "collected_time": "2026-04-02 13:10", "glucose": 101, "creatinine": 1.2, "sodium": 141,
     "potassium": 4.2, "hemoglobin": 12.8, "critical_flag": 0},
]


def _verify_labs(resp: OrchestrationResponse) -> None:
    fm = _finding_map(resp)
    unit_mix = fm["hc_finding_lab_unit_of_measure_mix"]
    assert {"glucose", "creatinine"} <= set(unit_mix.affected_columns)
    flagged = unit_mix.metric_value["unit_mix_suspected_columns"]
    assert flagged["glucose"]["min_value"] == pytest.approx(4.7)
    assert flagged["creatinine"]["max_value"] == pytest.approx(132.0)
    assert flagged["glucose"]["suspected_unit_mix"] == "mg/dL vs mmol/L"
    lab_gate = _gate_map(resp)["informative_missingness_lab_orders"]
    assert lab_gate.passed is False  # un-ordered hemoglobin draws are informative
    assert "hemoglobin" in lab_gate.affected_columns
    assert "hc_finding_duplicate_records_and_mixed_outcome_labels" not in fm  # unique specimen_id


# ---------------------------------------------------------------------------
# 10) upcoding_fraud_audit (duplicate claim_id double-billing + 99215 share >= 50%)
# ---------------------------------------------------------------------------
UPCODING_ROWS: list[dict[str, Any]] = [
    {"claim_id": "CLM-8841", "patient_id": "PAT-UF-01", "provider_npi": "1447582901",
     "specialty": "Cardiology", "cpt_code": "99215", "icd10_dx": "I20.9", "drg_code": "247",
     "service_date": "2026-02-02", "billed_amount": 480.00, "allowed_amount": 265.00,
     "paid_amount": 212.00, "upcoding_flag": 1},
    {"claim_id": "CLM-8842", "patient_id": "PAT-UF-02", "provider_npi": "1447582901",
     "specialty": "Cardiology", "cpt_code": "99215", "icd10_dx": "I50.33", "drg_code": "291",
     "service_date": "2026-02-02", "billed_amount": 510.00, "allowed_amount": 288.00,
     "paid_amount": 230.40, "upcoding_flag": 1},
    {"claim_id": "CLM-8843", "patient_id": "PAT-UF-03", "provider_npi": "1447582901",
     "specialty": "Cardiology", "cpt_code": "99291", "icd10_dx": "J96.90", "drg_code": "871",
     "service_date": "2026-02-03", "billed_amount": 990.00, "allowed_amount": 412.00,
     "paid_amount": 329.60, "upcoding_flag": 1},
    {"claim_id": "CLM-8844", "patient_id": "PAT-UF-04", "provider_npi": "1447582901",
     "specialty": "Cardiology", "cpt_code": "99215", "icd10_dx": "I21.4", "drg_code": "280",
     "service_date": "2026-02-04", "billed_amount": 495.00, "allowed_amount": 270.00,
     "paid_amount": 216.00, "upcoding_flag": 1},
    {"claim_id": "CLM-8845", "patient_id": "PAT-UF-05", "provider_npi": "1447582901",
     "specialty": "Cardiology", "cpt_code": "99292", "icd10_dx": "J80.9", "drg_code": "872",
     "service_date": "2026-02-04", "billed_amount": 1450.00, "allowed_amount": 602.00,
     "paid_amount": 481.60, "upcoding_flag": 1},
    {"claim_id": "CLM-8847", "patient_id": "PAT-UF-06", "provider_npi": "1447582901",
     "specialty": "Cardiology", "cpt_code": "93458", "icd10_dx": "I25.118", "drg_code": "249",
     "service_date": "2026-02-05", "billed_amount": 5600.00, "allowed_amount": 2810.00,
     "paid_amount": 2248.00, "upcoding_flag": 0},
    {"claim_id": "CLM-8847", "patient_id": "PAT-UF-06", "provider_npi": "1447582901",
     "specialty": "Cardiology", "cpt_code": "93458", "icd10_dx": "I25.118", "drg_code": "249",
     "service_date": "2026-02-05", "billed_amount": 5600.00, "allowed_amount": 2810.00,
     "paid_amount": 1124.00, "upcoding_flag": 0},
    {"claim_id": "CLM-8848", "patient_id": "PAT-UF-07", "provider_npi": "1447582901",
     "specialty": "Cardiology", "cpt_code": "99215", "icd10_dx": "I48.91", "drg_code": "309",
     "service_date": "2026-02-06", "billed_amount": 470.00, "allowed_amount": 258.00,
     "paid_amount": 206.40, "upcoding_flag": 1},
    {"claim_id": "CLM-8849", "patient_id": "PAT-UF-08", "provider_npi": "1568394017",
     "specialty": "Cardiology", "cpt_code": "99215", "icd10_dx": "I10", "drg_code": "308",
     "service_date": "2026-02-06", "billed_amount": 460.00, "allowed_amount": 252.00,
     "paid_amount": 201.60, "upcoding_flag": 0},
    {"claim_id": "CLM-8850", "patient_id": "PAT-UF-09", "provider_npi": "1568394017",
     "specialty": "Cardiology", "cpt_code": "99214", "icd10_dx": "E78.5", "drg_code": "304",
     "service_date": "2026-02-07", "billed_amount": 220.00, "allowed_amount": 118.00,
     "paid_amount": 94.40, "upcoding_flag": 0},
    {"claim_id": "CLM-8851", "patient_id": "PAT-UF-10", "provider_npi": "1568394017",
     "specialty": "Cardiology", "cpt_code": "93000", "icd10_dx": "R07.9", "drg_code": "302",
     "service_date": "2026-02-10", "billed_amount": 310.00, "allowed_amount": 174.00,
     "paid_amount": 139.20, "upcoding_flag": 0},
    {"claim_id": "CLM-8852", "patient_id": "PAT-UF-11", "provider_npi": "1740285936",
     "specialty": "Family Practice", "cpt_code": "99213", "icd10_dx": "J06.9", "drg_code": "313",
     "service_date": "2026-02-12", "billed_amount": 165.00, "allowed_amount": 89.00,
     "paid_amount": 71.20, "upcoding_flag": 0},
    {"claim_id": "CLM-8853", "patient_id": "PAT-UF-12", "provider_npi": "1740285936",
     "specialty": "Family Practice", "cpt_code": "99213", "icd10_dx": "Z00.00", "drg_code": "313",
     "service_date": "2026-02-14", "billed_amount": 158.00, "allowed_amount": 85.00,
     "paid_amount": 68.00, "upcoding_flag": 0},
    {"claim_id": "CLM-8854", "patient_id": "PAT-UF-13", "provider_npi": "1740285936",
     "specialty": "Family Practice", "cpt_code": "99214", "icd10_dx": "M54.5", "drg_code": "305",
     "service_date": "2026-02-18", "billed_amount": 205.00, "allowed_amount": 108.00,
     "paid_amount": 86.40, "upcoding_flag": 0},
]


def _verify_upcoding(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    claims_gate = gm["claims_upcoding_or_allowed_exceeds_billed"]
    # H4 circularity fix: financial ceilings are deliberately clean here, so the
    # gate PASSES; the pre-labeled upcoding_flag column is reported as an
    # UNVERIFIED annotation instead of being parroted as a detection.
    assert claims_gate.passed is True
    assert "upcoding_flag" in claims_gate.affected_columns
    assert "UNVERIFIED" in claims_gate.details
    # Duplicate claim_id = double-billed catheterization claim (independent signal)
    dup = _finding_map(resp)["hc_finding_duplicate_records_and_mixed_outcome_labels"]
    assert "claim_id" in dup.affected_columns
    assert dup.metric_value["duplicate_key_count"] >= 1
    assert any("CLM-8847" in d for d in dup.metric_value["duplicate_key_violations"])
    # High-complexity E&M share >= 50% -> CMS upcoding scan escalates to warning
    cms_f = _finding_map(resp)["hc_finding_cms_claims_upcoding_and_integrity"]
    assert cms_f.severity == "warning"
    assert cms_f.metric_value["high_complexity_cpt_pct"] == pytest.approx(50.0)
    # Pre-labeled flags are listed for verification, not trusted as ground truth
    assert cms_f.metric_value["pre_labeled_flag_columns"] == ["upcoding_flag"]


# ---------------------------------------------------------------------------
# 11) hipaa_phi_identifiers (hospital discharge extract full of unmasked PHI)
# ---------------------------------------------------------------------------
HIPAA_ROWS: list[dict[str, Any]] = [
    {"patient_id": "PAT-94001", "patient_name": "Edna Whitfield", "ssn": "412-88-7091",
     "dob": "1941-02-14", "mrn": "MRN-770211",
     "street_address": "482 Larkspur Lane, Dayton, OH", "phone_number": "(937) 555-0148",
     "admission_date": "2026-01-03", "length_of_stay": 6, "icd10_code": "I50.9",
     "readmission_30d": 1, "payer": "Medicare"},
    {"patient_id": "PAT-94002", "patient_name": "Curtis Boone", "ssn": "318-60-2245",
     "dob": "1953-08-30", "mrn": "MRN-770212",
     "street_address": "77 Faxon Ave, Dayton, OH", "phone_number": "(937) 555-0197",
     "admission_date": "2026-01-05", "length_of_stay": 3, "icd10_code": "E11.9",
     "readmission_30d": 0, "payer": "Commercial"},
    {"patient_id": "PAT-94003", "patient_name": "Marguerite Huang", "ssn": "562-09-1183",
     "dob": "1948-11-02", "mrn": "MRN-770213",
     "street_address": "905 Sunset Blvd, Dayton, OH", "phone_number": "(937) 555-0232",
     "admission_date": "2026-01-09", "length_of_stay": 8, "icd10_code": "J18.9",
     "readmission_30d": 1, "payer": "Medicare"},
    {"patient_id": "PAT-94004", "patient_name": "Doyle Prescott", "ssn": "277-31-9864",
     "dob": "1965-05-19", "mrn": "MRN-770214",
     "street_address": "112 Bond St, Dayton, OH", "phone_number": "(937) 555-0275",
     "admission_date": "2026-01-12", "length_of_stay": 2, "icd10_code": "K57.32",
     "readmission_30d": 0, "payer": "Medicaid"},
    {"patient_id": "PAT-94005", "patient_name": "Sonya Delacroix", "ssn": "480-77-3251",
     "dob": "1972-10-07", "mrn": "MRN-770215",
     "street_address": "33 Ridgeway Ct, Dayton, OH", "phone_number": "(937) 555-0311",
     "admission_date": "2026-01-14", "length_of_stay": 5, "icd10_code": "N39.0",
     "readmission_30d": 1, "payer": "Commercial"},
    {"patient_id": "PAT-94006", "patient_name": "Ahmed Karim", "ssn": "509-42-6678",
     "dob": "1988-03-26", "mrn": "MRN-770216",
     "street_address": "5 Twain Way, Dayton, OH", "phone_number": "(937) 555-0348",
     "admission_date": "2026-01-17", "length_of_stay": 1, "icd10_code": "J45.909",
     "readmission_30d": 0, "payer": "Commercial"},
    {"patient_id": "PAT-94007", "patient_name": "Bonnie Voskuijl", "ssn": "615-90-2374",
     "dob": "1939-12-01", "mrn": "MRN-770217",
     "street_address": "740 Grand Ave, Dayton, OH", "phone_number": "(937) 555-0389",
     "admission_date": "2026-01-20", "length_of_stay": 9, "icd10_code": "I63.9",
     "readmission_30d": 1, "payer": "Medicare"},
    {"patient_id": "PAT-94008", "patient_name": "Terrence Gunn", "ssn": "734-15-8802",
     "dob": "1959-07-08", "mrn": "MRN-770218",
     "street_address": "218 Signal Hill, Dayton, OH", "phone_number": "(937) 555-0420",
     "admission_date": "2026-01-23", "length_of_stay": 4, "icd10_code": "E66.9",
     "readmission_30d": 0, "payer": "Medicaid"},
    {"patient_id": "PAT-94009", "patient_name": "Odette Marchetti", "ssn": "826-47-5319",
     "dob": "1946-09-15", "mrn": "MRN-770219",
     "street_address": "655 Vine St, Dayton, OH", "phone_number": "(937) 555-0457",
     "admission_date": "2026-01-27", "length_of_stay": 7, "icd10_code": "M17.11",
     "readmission_30d": 1, "payer": "Medicare"},
    {"patient_id": "PAT-94010", "patient_name": "Lucius Ferreira", "ssn": "297-83-1490",
     "dob": "1977-01-21", "mrn": "MRN-770220",
     "street_address": "41 Delacroix Rd, Dayton, OH", "phone_number": "(937) 555-0493",
     "admission_date": "2026-01-29", "length_of_stay": 2, "icd10_code": "R07.9",
     "readmission_30d": 0, "payer": "Commercial"},
]


def _verify_hipaa(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    phi = gm["hipaa_phi_unmasked_identifier"]
    assert phi.passed is False  # full unmasked PHI panel
    expected_phi = {"patient_name", "ssn", "dob", "mrn", "street_address", "phone_number"}
    assert expected_phi <= set(phi.affected_columns)
    assert expected_phi <= _ignore_cols(resp)
    assert gm["discharge_post_outcome_leakage"].passed is True  # no leakage columns here
    assert gm["patient_level_group_kfold_enforcement"].passed is True  # unique patients
    fm = _finding_map(resp)
    assert "hc_finding_rare_outcome_class_imbalance" not in fm  # 4/10 readmissions
    crit = _critical_cols(resp)
    assert {"patient_id", "length_of_stay", "readmission_30d", "icd10_code"} <= crit


# ---------------------------------------------------------------------------
# 12) clinical_trial_adaptive (I-SPY2-style; 41.7% right-censored ongoing patients)
# ---------------------------------------------------------------------------
TRIAL_ROWS: list[dict[str, Any]] = [
    {"patient_id": "CT-01", "site_id": "SITE-A", "treatment_arm": "Experimental-A",
     "ecog_status": 1, "tumor_stage": "III", "biomarker_pdl1_tps": 45,
     "randomization_date": "2026-01-06", "survival_months": 18.4, "event_death_flag": 1,
     "censored_flag": 0, "prior_therapy_count": 1, "response_category": "PR"},
    {"patient_id": "CT-02", "site_id": "SITE-A", "treatment_arm": "Standard",
     "ecog_status": 2, "tumor_stage": "IV", "biomarker_pdl1_tps": 10,
     "randomization_date": "2026-01-06", "survival_months": 6.2, "event_death_flag": 1,
     "censored_flag": 0, "prior_therapy_count": 2, "response_category": "PD"},
    {"patient_id": "CT-03", "site_id": "SITE-A", "treatment_arm": "Experimental-B",
     "ecog_status": 0, "tumor_stage": "II", "biomarker_pdl1_tps": 80,
     "randomization_date": "2026-01-09", "survival_months": 22.0, "event_death_flag": 0,
     "censored_flag": 1, "prior_therapy_count": 0, "response_category": "CR"},
    {"patient_id": "CT-04", "site_id": "SITE-B", "treatment_arm": "Experimental-A",
     "ecog_status": 1, "tumor_stage": "III", "biomarker_pdl1_tps": 55,
     "randomization_date": "2026-01-13", "survival_months": 15.7, "event_death_flag": 1,
     "censored_flag": 0, "prior_therapy_count": 1, "response_category": "SD"},
    {"patient_id": "CT-05", "site_id": "SITE-B", "treatment_arm": "Standard",
     "ecog_status": 3, "tumor_stage": "IV", "biomarker_pdl1_tps": 5,
     "randomization_date": "2026-01-13", "survival_months": 3.8, "event_death_flag": 1,
     "censored_flag": 0, "prior_therapy_count": 2, "response_category": "PD"},
    {"patient_id": "CT-06", "site_id": "SITE-B", "treatment_arm": "Experimental-B",
     "ecog_status": 1, "tumor_stage": "III", "biomarker_pdl1_tps": 70,
     "randomization_date": "2026-01-16", "survival_months": 20.3, "event_death_flag": 0,
     "censored_flag": 1, "prior_therapy_count": 0, "response_category": "PR"},
    {"patient_id": "CT-07", "site_id": "SITE-C", "treatment_arm": "Experimental-A",
     "ecog_status": 2, "tumor_stage": "IV", "biomarker_pdl1_tps": 25,
     "randomization_date": "2026-01-20", "survival_months": 9.1, "event_death_flag": 1,
     "censored_flag": 0, "prior_therapy_count": 1, "response_category": "PD"},
    {"patient_id": "CT-08", "site_id": "SITE-C", "treatment_arm": "Standard",
     "ecog_status": 1, "tumor_stage": "III", "biomarker_pdl1_tps": 15,
     "randomization_date": "2026-01-20", "survival_months": 11.6, "event_death_flag": 1,
     "censored_flag": 0, "prior_therapy_count": 2, "response_category": "SD"},
    {"patient_id": "CT-09", "site_id": "SITE-C", "treatment_arm": "Experimental-B",
     "ecog_status": 0, "tumor_stage": "II", "biomarker_pdl1_tps": 90,
     "randomization_date": "2026-01-23", "survival_months": 24.5, "event_death_flag": 0,
     "censored_flag": 1, "prior_therapy_count": 0, "response_category": "CR"},
    {"patient_id": "CT-10", "site_id": "SITE-A", "treatment_arm": "Experimental-A",
     "ecog_status": 1, "tumor_stage": "III", "biomarker_pdl1_tps": 60,
     "randomization_date": "2026-01-27", "survival_months": 13.2, "event_death_flag": 0,
     "censored_flag": 1, "prior_therapy_count": 1, "response_category": "PR"},
    {"patient_id": "CT-11", "site_id": "SITE-B", "treatment_arm": "Standard",
     "ecog_status": 2, "tumor_stage": "IV", "biomarker_pdl1_tps": 8,
     "randomization_date": "2026-01-27", "survival_months": 5.4, "event_death_flag": 1,
     "censored_flag": 0, "prior_therapy_count": 2, "response_category": "PD"},
    {"patient_id": "CT-12", "site_id": "SITE-C", "treatment_arm": "Experimental-B",
     "ecog_status": 1, "tumor_stage": "III", "biomarker_pdl1_tps": 40,
     "randomization_date": "2026-01-30", "survival_months": 16.8, "event_death_flag": 0,
     "censored_flag": 1, "prior_therapy_count": 0, "response_category": "SD"},
]


def _verify_trial(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    # The six declared gates stay clean on the trial CRF; the promoted censoring
    # gate now FAILS (5/12 censored is a data-integrity mandate, not just a finding).
    for gate_id in (
        "hipaa_phi_unmasked_identifier",
        "discharge_post_outcome_leakage",
        "physiological_vital_sign_impossibility",
        "patient_level_group_kfold_enforcement",
        "informative_missingness_lab_orders",
        "claims_upcoding_or_allowed_exceeds_billed",
    ):
        assert gm[gate_id].passed is True, gate_id
    cen_gate = gm["survival_right_censoring_analysis_mandate"]
    assert cen_gate.passed is False
    assert "censored_flag" in cen_gate.affected_columns
    assert "Kaplan-Meier" in cen_gate.details
    cen = _finding_map(resp)["hc_finding_survival_censoring"]
    assert {"censored_flag", "survival_months"} <= set(cen.affected_columns)
    assert cen.metric_value["detection_method"] == "censor_flag_column"
    assert cen.metric_value["censored_row_count"] == 5
    assert cen.metric_value["censored_rate_pct"] == pytest.approx(41.67, abs=0.02)
    assert "Cox" in cen.recommended_action  # survival analysis mandated
    crit = _critical_cols(resp)
    assert {"patient_id", "survival_months"} <= crit


# ---------------------------------------------------------------------------
# 13) hospital_capacity_census (occupied > licensed beds: occupancy > 100%)
# ---------------------------------------------------------------------------
CAPACITY_ROWS: list[dict[str, Any]] = [
    {"hospital_id": "H-1023", "census_date": "2026-01-05", "licensed_beds": 300,
     "staffed_beds": 280, "occupied_beds": 271, "occupancy_rate": 90.3, "ed_visits": 142,
     "ed_boarding_hours": 18.5, "icu_beds_available": 9, "admissions": 38,
     "discharges": 41, "avg_los_days": 5.2},
    {"hospital_id": "H-1023", "census_date": "2026-01-06", "licensed_beds": 300,
     "staffed_beds": 282, "occupied_beds": 285, "occupancy_rate": 95.0, "ed_visits": 156,
     "ed_boarding_hours": 22.0, "icu_beds_available": 7, "admissions": 42,
     "discharges": 39, "avg_los_days": 5.4},
    {"hospital_id": "H-1023", "census_date": "2026-01-07", "licensed_beds": 300,
     "staffed_beds": 279, "occupied_beds": 268, "occupancy_rate": 89.3, "ed_visits": 149,
     "ed_boarding_hours": 19.2, "icu_beds_available": 10, "admissions": 36,
     "discharges": 44, "avg_los_days": 5.1},
    {"hospital_id": "H-1024", "census_date": "2026-01-05", "licensed_beds": 150,
     "staffed_beds": 140, "occupied_beds": 128, "occupancy_rate": 85.3, "ed_visits": 87,
     "ed_boarding_hours": 9.4, "icu_beds_available": 4, "admissions": 21,
     "discharges": 23, "avg_los_days": 4.3},
    {"hospital_id": "H-1024", "census_date": "2026-01-06", "licensed_beds": 150,
     "staffed_beds": 142, "occupied_beds": 133, "occupancy_rate": 88.7, "ed_visits": 92,
     "ed_boarding_hours": 11.6, "icu_beds_available": 3, "admissions": 19,
     "discharges": 20, "avg_los_days": 4.5},
    {"hospital_id": "H-1024", "census_date": "2026-01-07", "licensed_beds": 150,
     "staffed_beds": 138, "occupied_beds": 131, "occupancy_rate": 87.3, "ed_visits": 90,
     "ed_boarding_hours": 10.8, "icu_beds_available": 5, "admissions": 22,
     "discharges": 21, "avg_los_days": 4.4},
    {"hospital_id": "H-1030", "census_date": "2026-01-05", "licensed_beds": 300,
     "staffed_beds": 295, "occupied_beds": 312, "occupancy_rate": 104.0, "ed_visits": 178,
     "ed_boarding_hours": 31.4, "icu_beds_available": 2, "admissions": 51,
     "discharges": 37, "avg_los_days": 6.8},
    {"hospital_id": "H-1030", "census_date": "2026-01-06", "licensed_beds": 300,
     "staffed_beds": 296, "occupied_beds": 296, "occupancy_rate": 98.7, "ed_visits": 171,
     "ed_boarding_hours": 29.8, "icu_beds_available": 3, "admissions": 47,
     "discharges": 42, "avg_los_days": 6.5},
    {"hospital_id": "H-1030", "census_date": "2026-01-07", "licensed_beds": 300,
     "staffed_beds": 294, "occupied_beds": 288, "occupancy_rate": 96.0, "ed_visits": 168,
     "ed_boarding_hours": 27.1, "icu_beds_available": 4, "admissions": 44,
     "discharges": 45, "avg_los_days": 6.3},
    {"hospital_id": "H-1044", "census_date": "2026-01-05", "licensed_beds": 150,
     "staffed_beds": 145, "occupied_beds": 156, "occupancy_rate": 104.0, "ed_visits": 121,
     "ed_boarding_hours": 24.3, "icu_beds_available": 1, "admissions": 34,
     "discharges": 19, "avg_los_days": 7.4},
    {"hospital_id": "H-1044", "census_date": "2026-01-06", "licensed_beds": 150,
     "staffed_beds": 146, "occupied_beds": 141, "occupancy_rate": 94.0, "ed_visits": 114,
     "ed_boarding_hours": 20.6, "icu_beds_available": 2, "admissions": 28,
     "discharges": 26, "avg_los_days": 7.0},
    {"hospital_id": "H-1044", "census_date": "2026-01-07", "licensed_beds": 150,
     "staffed_beds": 144, "occupied_beds": 137, "occupancy_rate": 91.3, "ed_visits": 118,
     "ed_boarding_hours": 22.9, "icu_beds_available": 2, "admissions": 30,
     "discharges": 28, "avg_los_days": 7.2},
]


def _verify_capacity(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    # Standard gates clean; flaw needs the domain finding. Round 7 (P1.6):
    # census_date makes the daily capacity census a TIME SERIES, so the new
    # temporal-validation mandate gate now fires (chronological split +
    # calibration-over-time) - the previously "all 9 gates pass" fixture
    # honestly reports the temporal mandate alongside the overflow finding.
    assert gm["hipaa_phi_unmasked_identifier"].passed is True
    assert gm["discharge_post_outcome_leakage"].passed is True
    assert gm["physiological_vital_sign_impossibility"].passed is True
    assert gm["patient_level_group_kfold_enforcement"].passed is True
    assert gm["informative_missingness_lab_orders"].passed is True
    assert gm["claims_upcoding_or_allowed_exceeds_billed"].passed is True
    assert gm["survival_right_censoring_analysis_mandate"].passed is True
    assert gm["class_imbalance_metric_mandate"].passed is True
    assert gm["outcome_calibration_metric_mandate"].passed is True
    t_gate = gm["temporal_validation_mandate"]
    assert t_gate.passed is False
    assert "census_date" in t_gate.affected_columns
    assert gm["clinician_action_proxy_feature"].passed is True  # no sepsis/mortality target
    cap = _finding_map(resp)["hc_finding_capacity_occupancy_overflow"]
    assert {"occupied_beds", "licensed_beds", "occupancy_rate"} <= set(cap.affected_columns)
    assert cap.metric_value["occupied_exceeds_licensed_rows"] == 2
    assert cap.metric_value["occupancy_rate_over_100_rows"] == 2
    assert cap.metric_value["max_occupancy_rate_pct"] == pytest.approx(104.0)


# ---------------------------------------------------------------------------
# 14) UCI chronic_kidney_disease (negative age entry + informative missing labs)
# ---------------------------------------------------------------------------
CKD_ROWS: list[dict[str, Any]] = [
    {"id": 3, "age": 48, "blood_pressure": 80, "specific_gravity": 1.020, "albumin": 1,
     "sugar": 0, "red_blood_cells": "normal", "blood_urea": 36, "serum_creatinine": 1.4,
     "hemoglobin": 12.4, "white_blood_cell_count": 7800, "classification": "ckd"},
    {"id": 8, "age": 60, "blood_pressure": 90, "specific_gravity": 1.010, "albumin": 2,
     "sugar": 0, "red_blood_cells": "abnormal", "blood_urea": 48, "serum_creatinine": 3.9,
     "hemoglobin": 9.8, "white_blood_cell_count": 9100, "classification": "ckd"},
    {"id": 14, "age": -3, "blood_pressure": 70, "specific_gravity": 1.015, "albumin": 1,
     "sugar": 0, "red_blood_cells": "normal", "blood_urea": 44, "serum_creatinine": 2.7,
     "hemoglobin": 10.6, "white_blood_cell_count": 8400, "classification": "ckd"},
    {"id": 23, "age": 72, "blood_pressure": 85, "specific_gravity": 1.005, "albumin": 3,
     "sugar": 1, "red_blood_cells": "abnormal", "blood_urea": 66, "serum_creatinine": 6.8,
     "hemoglobin": 8.2, "white_blood_cell_count": 10500, "classification": "ckd"},
    {"id": 37, "age": 55, "blood_pressure": 75, "specific_gravity": 1.020, "albumin": 0,
     "sugar": 0, "red_blood_cells": "normal", "blood_urea": 28, "serum_creatinine": 1.1,
     "hemoglobin": 13.8, "white_blood_cell_count": 7200, "classification": "notckd"},
    {"id": 45, "age": 64, "blood_pressure": 78, "specific_gravity": 1.015, "albumin": 0,
     "sugar": 0, "red_blood_cells": "normal", "blood_urea": 32, "serum_creatinine": 1.3,
     "hemoglobin": 13.1, "white_blood_cell_count": 6900, "classification": "notckd"},
    {"id": 52, "age": 69, "blood_pressure": 88, "specific_gravity": 1.010, "albumin": 1,
     "sugar": 0, "red_blood_cells": None, "blood_urea": 41, "serum_creatinine": None,
     "hemoglobin": 9.4, "white_blood_cell_count": 8800, "classification": "ckd"},
    {"id": 61, "age": 34, "blood_pressure": 72, "specific_gravity": 1.020, "albumin": 0,
     "sugar": 0, "red_blood_cells": "normal", "blood_urea": 22, "serum_creatinine": 0.9,
     "hemoglobin": 14.6, "white_blood_cell_count": 6100, "classification": "notckd"},
    {"id": 74, "age": 78, "blood_pressure": 95, "specific_gravity": 1.005, "albumin": 4,
     "sugar": 1, "red_blood_cells": "abnormal", "blood_urea": 78, "serum_creatinine": 9.5,
     "hemoglobin": 7.2, "white_blood_cell_count": 11800, "classification": "ckd"},
    {"id": 86, "age": 29, "blood_pressure": 68, "specific_gravity": 1.020, "albumin": 0,
     "sugar": 0, "red_blood_cells": "normal", "blood_urea": 19, "serum_creatinine": 0.8,
     "hemoglobin": 15.1, "white_blood_cell_count": 5800, "classification": "notckd"},
    {"id": 92, "age": 58, "blood_pressure": 82, "specific_gravity": 1.010, "albumin": 2,
     "sugar": 1, "red_blood_cells": "abnormal", "blood_urea": 52, "serum_creatinine": None,
     "hemoglobin": 10.1, "white_blood_cell_count": 9600, "classification": "ckd"},
    {"id": 101, "age": 44, "blood_pressure": 74, "specific_gravity": 1.020, "albumin": 0,
     "sugar": 0, "red_blood_cells": "normal", "blood_urea": 26, "serum_creatinine": 1.0,
     "hemoglobin": 14.2, "white_blood_cell_count": 6700, "classification": "notckd"},
]


def _verify_ckd(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    vit = gm["physiological_vital_sign_impossibility"]
    assert vit.passed is False  # age = -3 is physiologically impossible
    assert "age" in vit.affected_columns
    lab_gate = gm["informative_missingness_lab_orders"]
    assert lab_gate.passed is False  # 2 un-ordered serum_creatinine panels
    assert "serum_creatinine" in lab_gate.affected_columns
    # Pure mg/dL creatinine scale (max 9.5) must NOT be flagged as a unit mix
    assert "hc_finding_lab_unit_of_measure_mix" not in _finding_map(resp)
    assert "serum_creatinine" in _critical_cols(resp)
    assert "id" in _ignore_cols(resp)  # bare UCI id -> surrogate noise


# ---------------------------------------------------------------------------
# 15) telemedicine_utilization (duplicate encounter_id w/ contradictory labels)
# ---------------------------------------------------------------------------
TELEMED_ROWS: list[dict[str, Any]] = [
    {"encounter_id": "ENC-2201", "patient_id": "PT-305", "visit_date": "2026-03-02",
     "modality": "video", "duration_minutes": 22, "specialty": "Endocrinology",
     "chief_complaint_icd10": "E11.9", "no_show_flag": 0, "followup_within_30d": 1,
     "patient_satisfaction_score": 4.2, "visit_charge": 45.00, "wait_time_min": 6},
    {"encounter_id": "ENC-2202", "patient_id": "PT-311", "visit_date": "2026-03-02",
     "modality": "phone", "duration_minutes": 15, "specialty": "Family Medicine",
     "chief_complaint_icd10": "J06.9", "no_show_flag": 0, "followup_within_30d": 0,
     "patient_satisfaction_score": 4.0, "visit_charge": 35.00, "wait_time_min": 4},
    {"encounter_id": "ENC-2203", "patient_id": "PT-318", "visit_date": "2026-03-03",
     "modality": "video", "duration_minutes": 28, "specialty": "Cardiology",
     "chief_complaint_icd10": "I10", "no_show_flag": 0, "followup_within_30d": 1,
     "patient_satisfaction_score": 4.8, "visit_charge": 55.00, "wait_time_min": 9},
    {"encounter_id": "ENC-2204", "patient_id": "PT-305", "visit_date": "2026-03-05",
     "modality": "video", "duration_minutes": 19, "specialty": "Endocrinology",
     "chief_complaint_icd10": "E11.42", "no_show_flag": 0, "followup_within_30d": 1,
     "patient_satisfaction_score": 4.5, "visit_charge": 45.00, "wait_time_min": 5},
    {"encounter_id": "ENC-2205", "patient_id": "PT-322", "visit_date": "2026-03-06",
     "modality": "portal", "duration_minutes": None, "specialty": "Dermatology",
     "chief_complaint_icd10": "L30.9", "no_show_flag": 1, "followup_within_30d": 0,
     "patient_satisfaction_score": None, "visit_charge": 0.00, "wait_time_min": 12},
    {"encounter_id": "ENC-2206", "patient_id": "PT-327", "visit_date": "2026-03-06",
     "modality": "video", "duration_minutes": 24, "specialty": "Behavioral Health",
     "chief_complaint_icd10": "F41.1", "no_show_flag": 0, "followup_within_30d": 1,
     "patient_satisfaction_score": 4.9, "visit_charge": 60.00, "wait_time_min": 7},
    {"encounter_id": "ENC-2207", "patient_id": "PT-331", "visit_date": "2026-03-09",
     "modality": "video", "duration_minutes": 26, "specialty": "Family Medicine",
     "chief_complaint_icd10": "M54.5", "no_show_flag": 1, "followup_within_30d": 0,
     "patient_satisfaction_score": None, "visit_charge": 0.00, "wait_time_min": 14},
    {"encounter_id": "ENC-2207", "patient_id": "PT-331", "visit_date": "2026-03-09",
     "modality": "video", "duration_minutes": 31, "specialty": "Family Medicine",
     "chief_complaint_icd10": "M54.5", "no_show_flag": 0, "followup_within_30d": 0,
     "patient_satisfaction_score": 4.1, "visit_charge": 55.00, "wait_time_min": 14},
    {"encounter_id": "ENC-2208", "patient_id": "PT-305", "visit_date": "2026-03-12",
     "modality": "phone", "duration_minutes": 12, "specialty": "Endocrinology",
     "chief_complaint_icd10": "E11.9", "no_show_flag": 0, "followup_within_30d": 0,
     "patient_satisfaction_score": 3.9, "visit_charge": 35.00, "wait_time_min": 3},
    {"encounter_id": "ENC-2209", "patient_id": "PT-340", "visit_date": "2026-03-13",
     "modality": "video", "duration_minutes": 21, "specialty": "Cardiology",
     "chief_complaint_icd10": "I50.9", "no_show_flag": 0, "followup_within_30d": 1,
     "patient_satisfaction_score": 4.6, "visit_charge": 55.00, "wait_time_min": 8},
    {"encounter_id": "ENC-2210", "patient_id": "PT-345", "visit_date": "2026-03-16",
     "modality": "video", "duration_minutes": 17, "specialty": "Family Medicine",
     "chief_complaint_icd10": "Z00.00", "no_show_flag": 0, "followup_within_30d": 0,
     "patient_satisfaction_score": 4.3, "visit_charge": 40.00, "wait_time_min": 4},
    {"encounter_id": "ENC-2211", "patient_id": "PT-331", "visit_date": "2026-03-18",
     "modality": "phone", "duration_minutes": 14, "specialty": "Family Medicine",
     "chief_complaint_icd10": "M54.5", "no_show_flag": 0, "followup_within_30d": 0,
     "patient_satisfaction_score": 4.0, "visit_charge": 35.00, "wait_time_min": 5},
]


def _verify_telemed(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    dup = _finding_map(resp)["hc_finding_duplicate_records_and_mixed_outcome_labels"]
    # ENC-2207 double-charted with contradictory no_show labels
    assert {"encounter_id", "no_show_flag"} <= set(dup.affected_columns)
    assert any("ENC-2207" in d for d in dup.metric_value["duplicate_key_violations"])
    assert dup.metric_value["mixed_label_count"] >= 1
    assert gm["patient_level_group_kfold_enforcement"].passed is False  # repeat telehealth patients
    assert gm["hipaa_phi_unmasked_identifier"].passed is True  # de-identified ids only
    crit = _critical_cols(resp)
    assert {"patient_id", "encounter_id"} <= crit


# ---------------------------------------------------------------------------
# 16) hipaa_safe_harbor_18_exhaustive (H1: 10 previously-missing Safe Harbor
#     categories + embedded-SSN value scan + age>89 aggregation rule)
# ---------------------------------------------------------------------------
HIPAA18_ROWS: list[dict[str, Any]] = [
    {"encounter_id": "ENC-SH-01", "patient_id": "PT-SH-01", "age": 61,
     "ip_address": "192.168.44.17",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-01",
     "license_number": "OH-DL-4471938",
     "insurance_notes": "SSN: 123-45-6789 provided for billing verification.",
     "icd10_code": "E11.9", "length_of_stay": 4, "readmission_30d": 1},
    {"encounter_id": "ENC-SH-02", "patient_id": "PT-SH-02", "age": 47,
     "ip_address": "10.0.44.128",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-02",
     "license_number": "OH-DL-8812204",
     "insurance_notes": "Emailed forms to marla.j@example.com.",
     "icd10_code": "I50.9", "length_of_stay": 6, "readmission_30d": 0},
    {"encounter_id": "ENC-SH-03", "patient_id": "PT-SH-03", "age": 94,
     "ip_address": "172.16.9.54",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-03",
     "license_number": "OH-DL-3029187",
     "insurance_notes": "Verbal consent recorded; guardis on file.",
     "icd10_code": "J18.9", "length_of_stay": 8, "readmission_30d": 1},
    {"encounter_id": "ENC-SH-04", "patient_id": "PT-SH-04", "age": 58,
     "ip_address": "192.168.44.201",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-04",
     "license_number": "OH-DL-5541029",
     "insurance_notes": "Interpreter requested for discharge instructions.",
     "icd10_code": "K57.32", "length_of_stay": 2, "readmission_30d": 0},
    {"encounter_id": "ENC-SH-05", "patient_id": "PT-SH-05", "age": 72,
     "ip_address": "10.0.44.63",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-05",
     "license_number": "OH-DL-1902388",
     "insurance_notes": "Follow-up call logged with guarantor.",
     "icd10_code": "N39.0", "length_of_stay": 5, "readmission_30d": 1},
    {"encounter_id": "ENC-SH-06", "patient_id": "PT-SH-06", "age": 66,
     "ip_address": "172.16.9.77",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-06",
     "license_number": "OH-DL-7200653",
     "insurance_notes": "Prior authorization pending review.",
     "icd10_code": "I63.9", "length_of_stay": 9, "readmission_30d": 0},
    {"encounter_id": "ENC-SH-07", "patient_id": "PT-SH-07", "age": 55,
     "ip_address": "192.168.44.88",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-07",
     "license_number": "OH-DL-4410927",
     "insurance_notes": "No billing exceptions on file.",
     "icd10_code": "E66.9", "length_of_stay": 1, "readmission_30d": 0},
    {"encounter_id": "ENC-SH-08", "patient_id": "PT-SH-08", "age": 91,
     "ip_address": "10.0.44.140",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-08",
     "license_number": "OH-DL-6673140",
     "insurance_notes": "Skilled-nursing transfer arranged.",
     "icd10_code": "M17.11", "length_of_stay": 7, "readmission_30d": 1},
    {"encounter_id": "ENC-SH-09", "patient_id": "PT-SH-09", "age": 63,
     "ip_address": "172.16.9.11",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-09",
     "license_number": "OH-DL-2388451",
     "insurance_notes": "Copay collected at registration.",
     "icd10_code": "R07.9", "length_of_stay": 3, "readmission_30d": 0},
    {"encounter_id": "ENC-SH-10", "patient_id": "PT-SH-10", "age": 49,
     "ip_address": "192.168.44.23",
     "patient_portal_url": "https://portal.example.org/summary/PT-SH-10",
     "license_number": "OH-DL-9045662",
     "insurance_notes": "Standard discharge workflow completed.",
     "icd10_code": "J45.909", "length_of_stay": 2, "readmission_30d": 1},
]


def _verify_hipaa18(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    phi = gm["hipaa_phi_unmasked_identifier"]
    # H1: the 10 previously-missing Safe Harbor categories now fire
    assert phi.passed is False
    expected_phi = {"ip_address", "patient_portal_url", "license_number", "insurance_notes"}
    assert expected_phi <= set(phi.affected_columns)
    # Embedded "SSN: 123-45-6789" + email in an innocently-named string column
    assert "insurance_notes" in _ignore_cols(resp)
    # Safe Harbor (C): ages 94 and 91 must be aggregated into 90+
    agef = _finding_map(resp)["hc_finding_safe_harbor_age_aggregation"]
    assert agef.metric_value["rows_age_over_89"] == 2
    assert agef.metric_value["max_age"] == pytest.approx(94.0)
    assert agef.affected_columns == ["age"]
    assert "90+" in agef.recommended_action
    # Negative controls: no false imbalance / censoring / calibration fire
    assert gm["class_imbalance_metric_mandate"].passed is True  # 4/10 readmissions
    assert gm["survival_right_censoring_analysis_mandate"].passed is True
    assert gm["outcome_calibration_metric_mandate"].passed is True


# ---------------------------------------------------------------------------
# 17) ongoing_stay_censored_cohort (H2: semantic censoring gate from date logic)
# ---------------------------------------------------------------------------
ONGOING_STAY_ROWS: list[dict[str, Any]] = [
    {"patient_id": "PT-OS-01", "encounter_id": "ENC-OS-01", "admission_date": "2026-05-02",
     "discharge_date": "2026-05-08", "length_of_stay_days": 6, "charlson_comorbidity_index": 4,
     "icd10_code": "I50.9", "primary_diagnosis": "Heart failure", "age": 72,
     "in_hospital_mortality": 1},
    {"patient_id": "PT-OS-02", "encounter_id": "ENC-OS-02", "admission_date": "2026-05-03",
     "discharge_date": "2026-05-06", "length_of_stay_days": 3, "charlson_comorbidity_index": 1,
     "icd10_code": "J18.9", "primary_diagnosis": "Pneumonia", "age": 58,
     "in_hospital_mortality": 0},
    {"patient_id": "PT-OS-03", "encounter_id": "ENC-OS-03", "admission_date": "2026-05-04",
     "discharge_date": None, "length_of_stay_days": None, "charlson_comorbidity_index": 5,
     "icd10_code": "I21.4", "primary_diagnosis": "Acute MI", "age": 77,
     "in_hospital_mortality": None},
    {"patient_id": "PT-OS-04", "encounter_id": "ENC-OS-04", "admission_date": "2026-05-05",
     "discharge_date": "2026-05-09", "length_of_stay_days": 4, "charlson_comorbidity_index": 2,
     "icd10_code": "K57.32", "primary_diagnosis": "Diverticulitis", "age": 64,
     "in_hospital_mortality": 0},
    {"patient_id": "PT-OS-05", "encounter_id": "ENC-OS-05", "admission_date": "2026-05-06",
     "discharge_date": None, "length_of_stay_days": None, "charlson_comorbidity_index": 3,
     "icd10_code": "N39.0", "primary_diagnosis": "UTI with sepsis", "age": 81,
     "in_hospital_mortality": None},
    {"patient_id": "PT-OS-06", "encounter_id": "ENC-OS-06", "admission_date": "2026-05-07",
     "discharge_date": "2026-05-15", "length_of_stay_days": 8, "charlson_comorbidity_index": 6,
     "icd10_code": "I63.9", "primary_diagnosis": "Stroke", "age": 69,
     "in_hospital_mortality": 1},
    {"patient_id": "PT-OS-07", "encounter_id": "ENC-OS-07", "admission_date": "2026-05-08",
     "discharge_date": None, "length_of_stay_days": None, "charlson_comorbidity_index": 0,
     "icd10_code": "R07.9", "primary_diagnosis": "Chest pain rule-out", "age": 45,
     "in_hospital_mortality": None},
    {"patient_id": "PT-OS-08", "encounter_id": "ENC-OS-08", "admission_date": "2026-05-09",
     "discharge_date": "2026-05-12", "length_of_stay_days": 3, "charlson_comorbidity_index": 2,
     "icd10_code": "E11.9", "primary_diagnosis": "Diabetes decompensation", "age": 61,
     "in_hospital_mortality": 0},
    {"patient_id": "PT-OS-09", "encounter_id": "ENC-OS-09", "admission_date": "2026-05-10",
     "discharge_date": None, "length_of_stay_days": None, "charlson_comorbidity_index": 4,
     "icd10_code": "J44.1", "primary_diagnosis": "COPD exacerbation", "age": 74,
     "in_hospital_mortality": None},
    {"patient_id": "PT-OS-10", "encounter_id": "ENC-OS-10", "admission_date": "2026-05-11",
     "discharge_date": "2026-05-13", "length_of_stay_days": 2, "charlson_comorbidity_index": 1,
     "icd10_code": "M17.11", "primary_diagnosis": "Knee replacement", "age": 67,
     "in_hospital_mortality": 0},
    {"patient_id": "PT-OS-11", "encounter_id": "ENC-OS-11", "admission_date": "2026-05-12",
     "discharge_date": None, "length_of_stay_days": None, "charlson_comorbidity_index": 5,
     "icd10_code": "I50.23", "primary_diagnosis": "Chronic heart failure", "age": 79,
     "in_hospital_mortality": None},
    {"patient_id": "PT-OS-12", "encounter_id": "ENC-OS-12", "admission_date": "2026-05-13",
     "discharge_date": None, "length_of_stay_days": None, "charlson_comorbidity_index": 2,
     "icd10_code": "A41.9", "primary_diagnosis": "Sepsis workup", "age": 56,
     "in_hospital_mortality": None},
]


def _verify_ongoing_stay(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    # H2: censoring is now a typed GATE (not just a finding), detected from
    # date logic (discharge missing while admission exists) with NO censor* column.
    cen_gate = gm["survival_right_censoring_analysis_mandate"]
    assert cen_gate.passed is False
    assert {"admission_date", "discharge_date"} <= set(cen_gate.affected_columns)
    assert "Kaplan-Meier" in cen_gate.details
    cen = _finding_map(resp)["hc_finding_survival_censoring"]
    assert cen.metric_value["detection_method"] == "ongoing_stay_date_logic"
    assert cen.metric_value["censored_row_count"] == 6
    assert cen.metric_value["censored_rate_pct"] == pytest.approx(50.0, abs=0.02)
    # Round 7 (P1.6): admission/discharge dates exist -> the temporal-
    # validation mandate gate fires (chronological split + calibration-over-
    # time) alongside the censoring mandate.
    t_gate = gm["temporal_validation_mandate"]
    assert t_gate.passed is False
    assert {"admission_date", "discharge_date"} & set(t_gate.affected_columns)
    # Negative controls: no PHI, no impossible vitals, no complete binary target
    assert gm["hipaa_phi_unmasked_identifier"].passed is True
    assert gm["physiological_vital_sign_impossibility"].passed is True
    assert gm["class_imbalance_metric_mandate"].passed is True  # mortality col has nulls
    assert "hc_finding_safe_harbor_age_aggregation" not in _finding_map(resp)  # ages <= 81


# ---------------------------------------------------------------------------
# 18) sepsis_model_calibration_audit (H2 calibration gate + H3 alert burden)
# ---------------------------------------------------------------------------
CALIBRATION_ROWS: list[dict[str, Any]] = [
    {"patient_id": "PT-CX-01", "icustay_id": "ICU-CX-01", "hr": 138, "sbp": 88, "dbp": 52,
     "spo2": 89, "resp_rate": 30, "lactate": 4.6, "sofa_score": 7,
     "sepsis_pred_prob": 0.95, "sepsis_label": 1},
    {"patient_id": "PT-CX-02", "icustay_id": "ICU-CX-02", "hr": 126, "sbp": 96, "dbp": 58,
     "spo2": 91, "resp_rate": 26, "lactate": 4.2, "sofa_score": 5,
     "sepsis_pred_prob": 0.92, "sepsis_label": 1},
    {"patient_id": "PT-CX-03", "icustay_id": "ICU-CX-03", "hr": 118, "sbp": 102, "dbp": 62,
     "spo2": 93, "resp_rate": 24, "lactate": 2.8, "sofa_score": 4,
     "sepsis_pred_prob": 0.90, "sepsis_label": 1},
    {"patient_id": "PT-CX-04", "icustay_id": "ICU-CX-04", "hr": 112, "sbp": 108, "dbp": 66,
     "spo2": 94, "resp_rate": 22, "lactate": 2.1, "sofa_score": 3,
     "sepsis_pred_prob": 0.91, "sepsis_label": 1},
    {"patient_id": "PT-CX-05", "icustay_id": "ICU-CX-05", "hr": 104, "sbp": 112, "dbp": 68,
     "spo2": 95, "resp_rate": 20, "lactate": 1.8, "sofa_score": 2,
     "sepsis_pred_prob": 0.88, "sepsis_label": 1},
    {"patient_id": "PT-CX-06", "icustay_id": "ICU-CX-06", "hr": 98, "sbp": 118, "dbp": 72,
     "spo2": 96, "resp_rate": 18, "lactate": 1.4, "sofa_score": 1,
     "sepsis_pred_prob": 0.86, "sepsis_label": 1},
    {"patient_id": "PT-CX-07", "icustay_id": "ICU-CX-07", "hr": 88, "sbp": 124, "dbp": 78,
     "spo2": 98, "resp_rate": 16, "lactate": 1.1, "sofa_score": 0,
     "sepsis_pred_prob": 0.89, "sepsis_label": 0},
    {"patient_id": "PT-CX-08", "icustay_id": "ICU-CX-08", "hr": 84, "sbp": 128, "dbp": 80,
     "spo2": 98, "resp_rate": 15, "lactate": 0.9, "sofa_score": 0,
     "sepsis_pred_prob": 0.87, "sepsis_label": 0},
    {"patient_id": "PT-CX-09", "icustay_id": "ICU-CX-09", "hr": 92, "sbp": 122, "dbp": 76,
     "spo2": 97, "resp_rate": 17, "lactate": 1.2, "sofa_score": 0,
     "sepsis_pred_prob": 0.93, "sepsis_label": 0},
    {"patient_id": "PT-CX-10", "icustay_id": "ICU-CX-10", "hr": 78, "sbp": 132, "dbp": 84,
     "spo2": 99, "resp_rate": 14, "lactate": 0.8, "sofa_score": 0,
     "sepsis_pred_prob": 0.88, "sepsis_label": 0},
    {"patient_id": "PT-CX-11", "icustay_id": "ICU-CX-11", "hr": 74, "sbp": 134, "dbp": 85,
     "spo2": 99, "resp_rate": 13, "lactate": 0.7, "sofa_score": 0,
     "sepsis_pred_prob": 0.86, "sepsis_label": 0},
    {"patient_id": "PT-CX-12", "icustay_id": "ICU-CX-12", "hr": 70, "sbp": 135, "dbp": 86,
     "spo2": 99, "resp_rate": 12, "lactate": 0.6, "sofa_score": 0,
     "sepsis_pred_prob": 0.90, "sepsis_label": 0},
]


def _verify_calibration(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    # H2: calibration-mandate gate fires on a miscalibrated probability column
    cal = gm["outcome_calibration_metric_mandate"]
    assert cal.passed is False
    assert {"sepsis_pred_prob", "sepsis_label"} <= set(cal.affected_columns)
    assert "Brier" in cal.details
    ev = cal.evidence["miscalibrated_pairs"][0]
    assert ev["brier_score"] > 0.35  # ~0.40 vs prevalence-only baseline 0.25
    assert ev["expected_calibration_error"] > 0.10
    assert ev["calibration_slope"] is not None and abs(ev["calibration_slope"] - 1.0) > 0.5
    assert "Hosmer-Lemeshow" in cal.details  # literature-based anti-recommendation stated
    # Round 7 (P1.7): the power audit rides along on the same evidence dict -
    # pure-python bootstrap AUROC CI (200 resamples), n_pos<20 flag, and the
    # events-per-variable (EPV) overfitting screen (Wynants/PROBAST).
    pa = cal.evidence["power_audit"]
    assert pa["n_positive"] == 6
    assert pa["n_pos_lt_20"] is True  # 6 positives -> CI flagged unreliable
    assert pa["n_predictors"] == 7  # hr, sbp, dbp, spo2, resp_rate, lactate, sofa_score
    assert pa["events_per_variable"] == pytest.approx(6.0 / 7.0, abs=0.01)
    assert pa["epv_lt_10"] is True  # EPV 0.86 << 10 -> underpowered warning
    auc_b = pa["auc_bootstrap_by_column"]["sepsis_pred_prob"]
    assert auc_b["bootstrap_resamples"] == 200
    assert auc_b["auc"] is not None
    assert auc_b["auc_ci_low"] <= auc_b["auc"] <= auc_b["auc_ci_high"]
    assert "Wynants" in cal.details  # EPV basis cited in the gate text
    assert "events per variable" in cal.details
    # 6/12 positives -> balanced: imbalance gate must NOT fire
    assert gm["class_imbalance_metric_mandate"].passed is True
    assert gm["physiological_vital_sign_impossibility"].passed is True
    # H3: alert-burden / net-benefit screening fires alongside the gate
    alert = _finding_map(resp)["hc_finding_alert_burden_and_net_benefit"]
    assert alert.severity == "warning"  # alerts on 100% of encounters at threshold 0.5
    assert alert.metric_value["alert_burden_pct_at_threshold_0_5"] == pytest.approx(100.0)
    assert alert.metric_value["top_k_alert_budget"] == 1  # round(0.1 * 12)
    # top-1 alert is the 0.95 positive -> 1/6 sensitivity within budget
    assert alert.metric_value["sensitivity_at_top_10pct_alerts"] == pytest.approx(1.0 / 6.0, abs=1e-3)
    assert alert.metric_value["best_net_benefit"] is not None


# ---------------------------------------------------------------------------
# 19) rare_sepsis_positive_cohort (H2: imbalance gate from value counts)
# ---------------------------------------------------------------------------
RARE_SEPSIS_ROWS: list[dict[str, Any]] = [
    {"patient_id": "PT-RS-01", "icustay_id": "ICU-RS-01", "hr": 138, "sbp": 88, "dbp": 52,
     "spo2": 89, "resp_rate": 30, "lactate": 4.6, "sofa_score": 7, "sepsis_label": 1},
    {"patient_id": "PT-RS-02", "icustay_id": "ICU-RS-02", "hr": 96, "sbp": 128, "dbp": 78,
     "spo2": 97, "resp_rate": 18, "lactate": 1.8, "sofa_score": 1, "sepsis_label": 0},
    {"patient_id": "PT-RS-03", "icustay_id": "ICU-RS-03", "hr": 88, "sbp": 124, "dbp": 76,
     "spo2": 98, "resp_rate": 16, "lactate": 1.2, "sofa_score": 0, "sepsis_label": 0},
    {"patient_id": "PT-RS-04", "icustay_id": "ICU-RS-04", "hr": 92, "sbp": 122, "dbp": 75,
     "spo2": 97, "resp_rate": 17, "lactate": 1.4, "sofa_score": 1, "sepsis_label": 0},
    {"patient_id": "PT-RS-05", "icustay_id": "ICU-RS-05", "hr": 84, "sbp": 130, "dbp": 82,
     "spo2": 98, "resp_rate": 15, "lactate": 1.0, "sofa_score": 0, "sepsis_label": 0},
    {"patient_id": "PT-RS-06", "icustay_id": "ICU-RS-06", "hr": 78, "sbp": 132, "dbp": 84,
     "spo2": 99, "resp_rate": 14, "lactate": 0.9, "sofa_score": 0, "sepsis_label": 0},
    {"patient_id": "PT-RS-07", "icustay_id": "ICU-RS-07", "hr": 74, "sbp": 134, "dbp": 85,
     "spo2": 99, "resp_rate": 13, "lactate": 0.8, "sofa_score": 0, "sepsis_label": 0},
    {"patient_id": "PT-RS-08", "icustay_id": "ICU-RS-08", "hr": 90, "sbp": 126, "dbp": 78,
     "spo2": 97, "resp_rate": 16, "lactate": 1.3, "sofa_score": 1, "sepsis_label": 0},
    {"patient_id": "PT-RS-09", "icustay_id": "ICU-RS-09", "hr": 86, "sbp": 120, "dbp": 74,
     "spo2": 98, "resp_rate": 15, "lactate": 1.1, "sofa_score": 0, "sepsis_label": 0},
    {"patient_id": "PT-RS-10", "icustay_id": "ICU-RS-10", "hr": 82, "sbp": 128, "dbp": 80,
     "spo2": 98, "resp_rate": 14, "lactate": 1.0, "sofa_score": 0, "sepsis_label": 0},
    {"patient_id": "PT-RS-11", "icustay_id": "ICU-RS-11", "hr": 94, "sbp": 118, "dbp": 72,
     "spo2": 96, "resp_rate": 18, "lactate": 1.6, "sofa_score": 1, "sepsis_label": 0},
    {"patient_id": "PT-RS-12", "icustay_id": "ICU-RS-12", "hr": 80, "sbp": 130, "dbp": 82,
     "spo2": 99, "resp_rate": 13, "lactate": 0.9, "sofa_score": 0, "sepsis_label": 0},
]


def _verify_rare_sepsis(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    # H2: imbalance detected from ACTUAL value counts (1/12 = 8.3% positives)
    imb_gate = gm["class_imbalance_metric_mandate"]
    assert imb_gate.passed is False
    assert "sepsis_label" in imb_gate.affected_columns
    assert "PR-AUC" in imb_gate.details
    imb = _finding_map(resp)["hc_finding_rare_outcome_class_imbalance"]
    assert imb.metric_value["imbalanced_outcome_columns"]["sepsis_label"]["n_positive"] == 1
    # Negative controls: no probability column -> calibration gate quiet; vitals clean
    assert gm["outcome_calibration_metric_mandate"].passed is True
    assert gm["physiological_vital_sign_impossibility"].passed is True
    assert gm["survival_right_censoring_analysis_mandate"].passed is True


# ---------------------------------------------------------------------------
# 20) provider_peer_upcoding_zscore (H4: specialty peer-group |Z|>3 + same-day
#     unbundling clusters, no pre-labeled flags, clean financial ceilings)
# ---------------------------------------------------------------------------
PEER_UPCODING_ROWS: list[dict[str, Any]] = [
    {"claim_id": "CLM-Z-01", "patient_id": "PAT-IM-07", "provider_npi": "1730259871",
     "specialty": "Internal Medicine", "cpt_code": "99215", "icd10_dx": "E11.42",
     "service_date": "2026-05-10", "billed_amount": 480.00, "allowed_amount": 265.00,
     "paid_amount": 212.00},
    {"claim_id": "CLM-Z-02", "patient_id": "PAT-IM-07", "provider_npi": "1730259871",
     "specialty": "Internal Medicine", "cpt_code": "99215", "icd10_dx": "I10",
     "service_date": "2026-05-10", "billed_amount": 510.00, "allowed_amount": 288.00,
     "paid_amount": 230.40},
    {"claim_id": "CLM-Z-03", "patient_id": "PAT-IM-07", "provider_npi": "1730259871",
     "specialty": "Internal Medicine", "cpt_code": "99291", "icd10_dx": "J96.90",
     "service_date": "2026-05-10", "billed_amount": 990.00, "allowed_amount": 412.00,
     "paid_amount": 329.60},
    {"claim_id": "CLM-Z-04", "patient_id": "PAT-IM-08", "provider_npi": "1730259871",
     "specialty": "Internal Medicine", "cpt_code": "99215", "icd10_dx": "I50.23",
     "service_date": "2026-05-24", "billed_amount": 470.00, "allowed_amount": 258.00,
     "paid_amount": 206.40},
    {"claim_id": "CLM-Z-05", "patient_id": "PAT-IM-01", "provider_npi": "1093847561",
     "specialty": "Internal Medicine", "cpt_code": "99213", "icd10_dx": "J06.9",
     "service_date": "2026-05-02", "billed_amount": 165.00, "allowed_amount": 89.00,
     "paid_amount": 71.20},
    {"claim_id": "CLM-Z-06", "patient_id": "PAT-IM-02", "provider_npi": "1669538402",
     "specialty": "Internal Medicine", "cpt_code": "99214", "icd10_dx": "M54.5",
     "service_date": "2026-05-03", "billed_amount": 215.00, "allowed_amount": 112.00,
     "paid_amount": 89.60},
    {"claim_id": "CLM-Z-07", "patient_id": "PAT-IM-03", "provider_npi": "1447582901",
     "specialty": "Internal Medicine", "cpt_code": "99213", "icd10_dx": "Z00.00",
     "service_date": "2026-05-05", "billed_amount": 158.00, "allowed_amount": 85.00,
     "paid_amount": 68.00},
    {"claim_id": "CLM-Z-08", "patient_id": "PAT-IM-04", "provider_npi": "1568394017",
     "specialty": "Internal Medicine", "cpt_code": "99214", "icd10_dx": "E78.5",
     "service_date": "2026-05-06", "billed_amount": 205.00, "allowed_amount": 108.00,
     "paid_amount": 86.40},
    {"claim_id": "CLM-Z-09", "patient_id": "PAT-IM-09", "provider_npi": "1740285936",
     "specialty": "Internal Medicine", "cpt_code": "99213", "icd10_dx": "R05.9",
     "service_date": "2026-05-07", "billed_amount": 160.00, "allowed_amount": 88.00,
     "paid_amount": 70.40},
    {"claim_id": "CLM-Z-10", "patient_id": "PAT-IM-10", "provider_npi": "1992837465",
     "specialty": "Internal Medicine", "cpt_code": "99213", "icd10_dx": "K21.9",
     "service_date": "2026-05-11", "billed_amount": 162.00, "allowed_amount": 90.00,
     "paid_amount": 72.00},
    {"claim_id": "CLM-Z-11", "patient_id": "PAT-IM-11", "provider_npi": "1234567890",
     "specialty": "Internal Medicine", "cpt_code": "99214", "icd10_dx": "F41.1",
     "service_date": "2026-05-12", "billed_amount": 208.00, "allowed_amount": 110.00,
     "paid_amount": 88.00},
    {"claim_id": "CLM-Z-12", "patient_id": "PAT-IM-12", "provider_npi": "1876543210",
     "specialty": "Internal Medicine", "cpt_code": "99213", "icd10_dx": "H66.90",
     "service_date": "2026-05-14", "billed_amount": 159.00, "allowed_amount": 87.00,
     "paid_amount": 69.60},
    {"claim_id": "CLM-Z-13", "patient_id": "PAT-IM-13", "provider_npi": "1555555555",
     "specialty": "Internal Medicine", "cpt_code": "99214", "icd10_dx": "M79.1",
     "service_date": "2026-05-15", "billed_amount": 210.00, "allowed_amount": 111.00,
     "paid_amount": 88.80},
    {"claim_id": "CLM-Z-14", "patient_id": "PAT-IM-14", "provider_npi": "1043259876",
     "specialty": "Internal Medicine", "cpt_code": "99213", "icd10_dx": "D64.9",
     "service_date": "2026-05-18", "billed_amount": 157.00, "allowed_amount": 86.00,
     "paid_amount": 68.80},
    {"claim_id": "CLM-Z-15", "patient_id": "PAT-IM-15", "provider_npi": "1698765432",
     "specialty": "Internal Medicine", "cpt_code": "99214", "icd10_dx": "R51.9",
     "service_date": "2026-05-19", "billed_amount": 206.00, "allowed_amount": 109.00,
     "paid_amount": 87.20},
]


def _verify_peer_zscore(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    fm = _finding_map(resp)
    # Financial ceilings are clean and there is NO upcoding_flag column: the
    # claims gate passes (circular flag-parroting removed) ...
    assert "upcoding_flag" not in {c for r in PEER_UPCODING_ROWS for c in r}
    claims_gate = gm["claims_upcoding_or_allowed_exceeds_billed"]
    assert claims_gate.passed is True
    # ... yet upcoding is still caught independently: |Z| = 3.32 > 3
    cms_f = fm["hc_finding_cms_claims_upcoding_and_integrity"]
    assert cms_f.severity == "warning"
    zs = cms_f.metric_value["provider_specialty_zscore_outliers"]
    outlier = [o for o in zs if o["provider"] == "1730259871"]
    assert outlier and outlier[0]["z_score"] > 3.0
    assert outlier[0]["high_tier_cpt_pct"] == pytest.approx(100.0)
    assert outlier[0]["peer_group_providers"] == 12
    # Same-day (patient, provider, date) unbundling cluster: 3 claims
    clusters = cms_f.metric_value["same_day_unbundling_clusters"]
    assert any("PAT-IM-07" in c and "2026-05-10" in c for c in clusters)
    # Unbundling is NOT duplicate billing: all claim ids unique
    assert "hc_finding_duplicate_records_and_mixed_outcome_labels" not in fm


# ---------------------------------------------------------------------------
# 21) UCI chronic_kidney_disease REAL-DATA shape (R5): string-coerced clinical
#     columns with '?' sentinels + a '?ty'-contaminated age column that used to
#     silently skip the Safe Harbor age>89 PHI screen despite a 90-year-old.
# ---------------------------------------------------------------------------
CKD_SENTINEL_ROWS: list[dict[str, Any]] = [
    {"id": 3, "age": "48", "blood_pressure": "80", "blood_glucose_random": "121",
     "blood_urea": "36", "serum_creatinine": "1.4", "red_blood_cells": "normal",
     "hemoglobin": "12.4", "white_blood_cell_count": "7800", "classification": "ckd"},
    {"id": 8, "age": "90", "blood_pressure": "90", "blood_glucose_random": "99",
     "blood_urea": "48", "serum_creatinine": "3.9", "red_blood_cells": "abnormal",
     "hemoglobin": "9.8", "white_blood_cell_count": "9100", "classification": "ckd"},
    {"id": 14, "age": "?ty", "blood_pressure": "70", "blood_glucose_random": "140",
     "blood_urea": "44", "serum_creatinine": "2.7", "red_blood_cells": "?",
     "hemoglobin": "10.6", "white_blood_cell_count": "8400", "classification": "ckd"},
    {"id": 23, "age": "60?", "blood_pressure": "85", "blood_glucose_random": "155",
     "blood_urea": "66", "serum_creatinine": "6.8", "red_blood_cells": "abnormal",
     "hemoglobin": "8.2", "white_blood_cell_count": "10500", "classification": "ckd"},
    {"id": 37, "age": "55", "blood_pressure": "75", "blood_glucose_random": "163",
     "blood_urea": "28", "serum_creatinine": "1.1", "red_blood_cells": "normal",
     "hemoglobin": "13.8", "white_blood_cell_count": "7200", "classification": "notckd"},
    {"id": 45, "age": "64", "blood_pressure": "78", "blood_glucose_random": "98",
     "blood_urea": "32", "serum_creatinine": "1.3", "red_blood_cells": "?",
     "hemoglobin": "13.1", "white_blood_cell_count": "6900", "classification": "notckd"},
    {"id": 52, "age": "69", "blood_pressure": "88", "blood_glucose_random": "132",
     "blood_urea": "41", "serum_creatinine": "?", "red_blood_cells": "normal",
     "hemoglobin": "9.4", "white_blood_cell_count": "8800", "classification": "ckd"},
    {"id": 61, "age": "34", "blood_pressure": "72", "blood_glucose_random": "93",
     "blood_urea": "22", "serum_creatinine": "0.9", "red_blood_cells": "normal",
     "hemoglobin": "14.6", "white_blood_cell_count": "6100", "classification": "notckd"},
    {"id": 74, "age": "78", "blood_pressure": "95", "blood_glucose_random": "148",
     "blood_urea": "78", "serum_creatinine": "9.5", "red_blood_cells": "abnormal",
     "hemoglobin": "?", "white_blood_cell_count": "11800", "classification": "ckd"},
    {"id": 86, "age": "29", "blood_pressure": "68", "blood_glucose_random": "89",
     "blood_urea": "19", "serum_creatinine": "0.8", "red_blood_cells": "normal",
     "hemoglobin": "15.1", "white_blood_cell_count": "5800", "classification": "notckd"},
    {"id": 92, "age": "58", "blood_pressure": "82", "blood_glucose_random": "126",
     "blood_urea": "52", "serum_creatinine": "?", "red_blood_cells": "abnormal",
     "hemoglobin": "10.1", "white_blood_cell_count": "9600", "classification": "ckd"},
    {"id": 101, "age": "44", "blood_pressure": "74", "blood_glucose_random": "104",
     "blood_urea": "26", "serum_creatinine": "1.0", "red_blood_cells": "?",
     "hemoglobin": "14.2", "white_blood_cell_count": "6700", "classification": "notckd"},
]


def _verify_ckd_sentinels(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    fm = _finding_map(resp)
    # P0-3 FAIL-LOUD: the '?'-contaminated age column must make the Safe Harbor
    # age>89 screen FAIL with the certification message - NEVER skip silently
    # (the real-CKD bug: a 90-year-old hid behind '?'-coerced strings and
    # gate_failures was empty).
    phi = gm["hipaa_phi_unmasked_identifier"]
    assert phi.passed is False
    assert "age" in phi.affected_columns
    assert "age column unparseable" in phi.details
    assert "cannot certify Safe Harbor age>89 aggregation" in phi.details
    assert "aggregate ages >89 into 90+" in phi.details  # remediation present
    # '90' and '60?' defensively coerce to numbers (90 == the 90+ bucket, 60
    # from leading digits) so only the truly unparseable '?ty' fails loudly.
    agef = fm["hc_finding_safe_harbor_age_aggregation"]
    assert agef.metric_value["rows_age_unparseable"] == 1
    assert agef.metric_value["rows_age_over_89"] == 0
    assert agef.metric_value["rows_age_band_over_89"] == 0
    assert agef.metric_value["age_column_format"] == "numeric"
    # '?' sentinel missingness is now visible (rbc 25%, sc 16.7%, hemo 8.3%).
    sent = fm["hc_finding_sentinel_marker_missingness"]
    flagged = sent.metric_value["sentinel_marker_pct_by_column"]
    assert flagged["red_blood_cells"] == pytest.approx(25.0)
    assert flagged["serum_creatinine"] == pytest.approx(16.67, abs=0.01)
    assert sent.severity == "warning"
    # The informative-missingness lab gate now sees the '?' cells (previously
    # reported 0.0% missing on wbcc-style panels despite 26.5% '?' in real CKD).
    lab_gate = gm["informative_missingness_lab_orders"]
    assert lab_gate.passed is False
    assert {"red_blood_cells", "serum_creatinine", "hemoglobin"} <= set(lab_gate.affected_columns)
    lab_f = fm["hc_finding_informative_missingness_labs"]
    assert lab_f.metric_value["lab_missing_pct"]["red_blood_cells"] == pytest.approx(25.0)
    assert lab_f.metric_value["lab_missing_pct"]["white_blood_cell_count"] == pytest.approx(0.0)
    # String classification target gets class-aware treatment (not binary-only).
    mc = fm["hc_finding_multiclass_outcome_target"]
    dist = mc.metric_value["targets"]["classification"]["class_distribution"]
    assert dist == {"ckd": 7, "notckd": 5}
    # Negative control: no protected attributes in this panel -> no fairness finding.
    assert "hc_finding_protected_attribute_fairness" not in fm


# ---------------------------------------------------------------------------
# 22) UCI diabetes_130 REAL-DATA shape (R5): banded ages with a '[90-100)'
#     top band, race + gender protected attributes, a 3-class string
#     `readmitted` target, and 91.7% '?' sentinel weight.
# ---------------------------------------------------------------------------
DIABETES_BANDS_ROWS: list[dict[str, Any]] = [
    {"encounter_id": "ENC-9101", "patient_nbr": 8222157, "race": "Caucasian", "gender": "Female",
     "age": "[50-60)", "weight": "?", "time_in_hospital": 3, "num_lab_procedures": 44,
     "A1Cresult": None, "max_glu_serum": "None", "readmitted": "NO"},
    {"encounter_id": "ENC-9102", "patient_nbr": 8222157, "race": "Caucasian", "gender": "Female",
     "age": "[60-70)", "weight": "?", "time_in_hospital": 7, "num_lab_procedures": 51,
     "A1Cresult": ">8", "max_glu_serum": "None", "readmitted": ">30"},
    {"encounter_id": "ENC-9103", "patient_nbr": 55629181, "race": "AfricanAmerican", "gender": "Male",
     "age": "[70-80)", "weight": "?", "time_in_hospital": 5, "num_lab_procedures": 62,
     "A1Cresult": "Norm", "max_glu_serum": "None", "readmitted": "NO"},
    {"encounter_id": "ENC-9104", "patient_nbr": 55629181, "race": "AfricanAmerican", "gender": "Male",
     "age": "[40-50)", "weight": 70.5, "time_in_hospital": 4, "num_lab_procedures": 47,
     "A1Cresult": None, "max_glu_serum": ">200", "readmitted": ">30"},
    {"encounter_id": "ENC-9105", "patient_nbr": 82242311, "race": "Hispanic", "gender": "Male",
     "age": "[80-90)", "weight": "?", "time_in_hospital": 8, "num_lab_procedures": 70,
     "A1Cresult": ">7", "max_glu_serum": "None", "readmitted": "NO"},
    {"encounter_id": "ENC-9106", "patient_nbr": 82242311, "race": "Hispanic", "gender": "Male",
     "age": "[90-100)", "weight": "?", "time_in_hospital": 1, "num_lab_procedures": 28,
     "A1Cresult": None, "max_glu_serum": "None", "readmitted": "<30"},
    {"encounter_id": "ENC-9107", "patient_nbr": 13098444, "race": "Other", "gender": "Female",
     "age": "[40-50)", "weight": "?", "time_in_hospital": 6, "num_lab_procedures": 55,
     "A1Cresult": None, "max_glu_serum": "None", "readmitted": "NO"},
    {"encounter_id": "ENC-9108", "patient_nbr": 13098444, "race": "Other", "gender": "Female",
     "age": "[90-100)", "weight": "?", "time_in_hospital": 3, "num_lab_procedures": 40,
     "A1Cresult": "Norm", "max_glu_serum": "None", "readmitted": "<30"},
    {"encounter_id": "ENC-9109", "patient_nbr": 90042642, "race": "Caucasian", "gender": "Female",
     "age": "[60-70)", "weight": "?", "time_in_hospital": 9, "num_lab_procedures": 66,
     "A1Cresult": None, "max_glu_serum": "None", "readmitted": ">30"},
    {"encounter_id": "ENC-9110", "patient_nbr": 90042642, "race": "Caucasian", "gender": "Female",
     "age": "[90-100)", "weight": "?", "time_in_hospital": 5, "num_lab_procedures": 48,
     "A1Cresult": None, "max_glu_serum": "None", "readmitted": "<30"},
    {"encounter_id": "ENC-9111", "patient_nbr": 90042642, "race": "AfricanAmerican", "gender": "Male",
     "age": "[50-60)", "weight": "?", "time_in_hospital": 2, "num_lab_procedures": 35,
     "A1Cresult": ">7", "max_glu_serum": "None", "readmitted": "<30"},
    {"encounter_id": "ENC-9112", "patient_nbr": 82242311, "race": "Hispanic", "gender": "Female",
     "age": "[70-80)", "weight": "?", "time_in_hospital": 6, "num_lab_procedures": 59,
     "A1Cresult": None, "max_glu_serum": "Norm", "readmitted": "NO"},
]


def _verify_diabetes_bands(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    fm = _finding_map(resp)
    # Banded age >89: the '[90-100)' top band encodes >89 patients and must
    # trigger the 90+ aggregation guidance (Safe Harbor applies to banded ages).
    phi = gm["hipaa_phi_unmasked_identifier"]
    assert phi.passed is False
    assert "age" in phi.affected_columns
    assert "banded" in phi.details.lower()
    assert "[90-100)" in phi.details
    agef = fm["hc_finding_safe_harbor_age_aggregation"]
    assert agef.metric_value["age_column_format"] == "banded"
    assert agef.metric_value["rows_age_band_over_89"] == 3
    assert agef.metric_value["bands_over_89"] == ["[90-100)"]
    assert "90+" in agef.recommended_action
    # race enters the fairness machinery alongside sex/gender (four-fifths).
    fair = fm["hc_finding_protected_attribute_fairness"]
    assert set(fair.metric_value["protected_columns"]) == {"race", "gender"}
    scans = fair.metric_value["disparity_scans"]
    assert any(s["protected_column"] == "race" and s["outcome_column"] == "readmitted" for s in scans)
    assert any(s["protected_column"] == "gender" and s["outcome_column"] == "readmitted" for s in scans)
    race_scan = next(s for s in scans if s["protected_column"] == "race")
    assert "four-fifths" in fair.interpretation or "four-fifths" in fair.recommended_action
    assert set(race_scan["per_group_positive_rate_pct"]) == {
        "Caucasian", "AfricanAmerican", "Hispanic", "Other",
    }
    # 3-class string target: class distribution reported, never binary-only stats.
    mc = fm["hc_finding_multiclass_outcome_target"]
    t = mc.metric_value["targets"]["readmitted"]
    assert t["n_classes"] == 3
    assert t["class_distribution"] == {"NO": 5, "<30": 4, ">30": 3}
    assert t["adverse_class"] == "<30"
    assert "macro-F1" in mc.recommended_action
    assert "AUC-ovr" in mc.recommended_action
    # The longitudinal audit now reports the '<30' readmission share instead of None.
    ov = fm["hc_finding_longitudinal_patient_overlap"].metric_value
    assert ov["readmitted_class_distribution"]["<30"] == 4
    assert ov["readmission_30d_rate_pct"] == pytest.approx(33.33, abs=0.01)
    # '?' sentinel missingness: weight 11/12 '?' must flag.
    sent = fm["hc_finding_sentinel_marker_missingness"]
    flagged = sent.metric_value["sentinel_marker_pct_by_column"]
    assert flagged["weight"] == pytest.approx(91.67, abs=0.01)
    assert sent.severity == "warning"
    # max_glu_serum 'None' is a sentinel too (not-ordered informative missingness).
    assert flagged["max_glu_serum"] == pytest.approx(83.33, abs=0.01)
    # num_lab_procedures is an order-COUNT column: excluded from the lab-value
    # missingness scan (the old 'lab_' substring matched it and reported 0.0%).
    lab_f = fm["hc_finding_informative_missingness_labs"]
    assert "num_lab_procedures" not in lab_f.metric_value["lab_missing_pct"]
    assert lab_f.metric_value["lab_missing_pct"]["A1Cresult"] == pytest.approx(58.33, abs=0.01)
    assert lab_f.metric_value["lab_missing_pct"]["max_glu_serum"] == pytest.approx(83.33, abs=0.01)
    assert lab_f.severity == "warning"


# ---------------------------------------------------------------------------
# 23) sepsis_deterioration_order_proxy (R7 / L09 F1-F2: Epic Sepsis Model
#     clinician-action proxy leakage - order/treatment-derived features)
# ---------------------------------------------------------------------------
ORDER_PROXY_ROWS: list[dict[str, Any]] = [
    {"patient_id": "PT-OP-01", "icustay_id": "ICU-OP-01", "charttime": "2026-03-12 08:00",
     "hr": 118, "spo2": 93, "temp": 38.2, "antibiotic_order": 1, "blood_culture_ordered": 1,
     "lactate_ordered": 1, "vasopressor_started": 1, "iv_fluid_ml": 1500.0, "sepsis_label": 1},
    {"patient_id": "PT-OP-02", "icustay_id": "ICU-OP-02", "charttime": "2026-03-12 08:30",
     "hr": 104, "spo2": 95, "temp": 37.8, "antibiotic_order": 1, "blood_culture_ordered": 1,
     "lactate_ordered": 1, "vasopressor_started": 0, "iv_fluid_ml": 1000.0, "sepsis_label": 1},
    {"patient_id": "PT-OP-03", "icustay_id": "ICU-OP-03", "charttime": "2026-03-12 09:00",
     "hr": 96, "spo2": 96, "temp": 37.4, "antibiotic_order": 0, "blood_culture_ordered": 1,
     "lactate_ordered": 1, "vasopressor_started": 0, "iv_fluid_ml": 500.0, "sepsis_label": 1},
    {"patient_id": "PT-OP-04", "icustay_id": "ICU-OP-04", "charttime": "2026-03-12 09:30",
     "hr": 128, "spo2": 91, "temp": 38.8, "antibiotic_order": 1, "blood_culture_ordered": 1,
     "lactate_ordered": 1, "vasopressor_started": 1, "iv_fluid_ml": 2000.0, "sepsis_label": 1},
    {"patient_id": "PT-OP-05", "icustay_id": "ICU-OP-05", "charttime": "2026-03-12 10:00",
     "hr": 92, "spo2": 97, "temp": 37.1, "antibiotic_order": 0, "blood_culture_ordered": 0,
     "lactate_ordered": 1, "vasopressor_started": 0, "iv_fluid_ml": 250.0, "sepsis_label": 1},
    {"patient_id": "PT-OP-06", "icustay_id": "ICU-OP-06", "charttime": "2026-03-12 10:30",
     "hr": 88, "spo2": 98, "temp": 36.9, "antibiotic_order": 0, "blood_culture_ordered": 0,
     "lactate_ordered": 0, "vasopressor_started": 0, "iv_fluid_ml": 0.0, "sepsis_label": 0},
    {"patient_id": "PT-OP-07", "icustay_id": "ICU-OP-07", "charttime": "2026-03-12 11:00",
     "hr": 84, "spo2": 98, "temp": 36.8, "antibiotic_order": 0, "blood_culture_ordered": 0,
     "lactate_ordered": 0, "vasopressor_started": 0, "iv_fluid_ml": 0.0, "sepsis_label": 0},
    {"patient_id": "PT-OP-08", "icustay_id": "ICU-OP-08", "charttime": "2026-03-12 11:30",
     "hr": 90, "spo2": 97, "temp": 37.0, "antibiotic_order": 1, "blood_culture_ordered": 0,
     "lactate_ordered": 0, "vasopressor_started": 0, "iv_fluid_ml": 100.0, "sepsis_label": 0},
    {"patient_id": "PT-OP-09", "icustay_id": "ICU-OP-09", "charttime": "2026-03-12 12:00",
     "hr": 78, "spo2": 98, "temp": 36.7, "antibiotic_order": 0, "blood_culture_ordered": 0,
     "lactate_ordered": 0, "vasopressor_started": 1, "iv_fluid_ml": 0.0, "sepsis_label": 0},
    {"patient_id": "PT-OP-10", "icustay_id": "ICU-OP-10", "charttime": "2026-03-12 12:30",
     "hr": 82, "spo2": 97, "temp": 36.9, "antibiotic_order": 0, "blood_culture_ordered": 0,
     "lactate_ordered": 0, "vasopressor_started": 0, "iv_fluid_ml": 0.0, "sepsis_label": 0},
    {"patient_id": "PT-OP-11", "icustay_id": "ICU-OP-11", "charttime": "2026-03-12 13:00",
     "hr": 94, "spo2": 96, "temp": 37.2, "antibiotic_order": 1, "blood_culture_ordered": 1,
     "lactate_ordered": 0, "vasopressor_started": 0, "iv_fluid_ml": 300.0, "sepsis_label": 0},
    {"patient_id": "PT-OP-12", "icustay_id": "ICU-OP-12", "charttime": "2026-03-12 13:30",
     "hr": 86, "spo2": 97, "temp": 37.0, "antibiotic_order": 0, "blood_culture_ordered": 0,
     "lactate_ordered": 0, "vasopressor_started": 0, "iv_fluid_ml": 0.0, "sepsis_label": 0},
]


def _verify_order_proxy(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    # R7 gate: order/treatment-derived columns on a sepsis target are
    # clinician-action proxies -> warning fires with the Epic external numbers.
    proxy = gm["clinician_action_proxy_feature"]
    assert proxy.passed is False
    assert "sepsis_label" in proxy.affected_columns
    assert {
        "antibiotic_order", "blood_culture_ordered", "lactate_ordered",
        "vasopressor_started", "iv_fluid_ml",
    } <= set(proxy.affected_columns)
    assert "re-score before first order" in proxy.details
    assert "0.63" in proxy.details  # Epic Sepsis Model external AUROC (Wong 2021)
    # Vitals stay plausible and patients are unique: the proxy warning is the
    # ONLY newly firing gate besides the timestamped-telemetry temporal mandate.
    assert gm["physiological_vital_sign_impossibility"].passed is True
    assert gm["patient_level_group_kfold_enforcement"].passed is True
    assert gm["informative_missingness_lab_orders"].passed is True  # lactate_ordered is 0/1, never null
    assert gm["class_imbalance_metric_mandate"].passed is True  # 5/12 positives
    t_gate = gm["temporal_validation_mandate"]
    assert t_gate.passed is False  # hourly charttime -> chronological split mandated
    assert "charttime" in t_gate.affected_columns


# ---------------------------------------------------------------------------
# 24) safe_harbor_year_only_admissions (R7 / P1.6: Safe-Harbor year-only
#     dates -> 'no temporal validity evidence' label, never a pass)
# ---------------------------------------------------------------------------
YEAR_ONLY_ROWS: list[dict[str, Any]] = [
    {"patient_id": "PT-YO-01", "encounter_id": "ENC-YO-01", "admission_year": "2021",
     "length_of_stay": 5, "icd10_code": "I50.9", "charlson_comorbidity_index": 4,
     "readmission_30d": 1, "payer": "Medicare"},
    {"patient_id": "PT-YO-02", "encounter_id": "ENC-YO-02", "admission_year": "2021",
     "length_of_stay": 3, "icd10_code": "J18.9", "charlson_comorbidity_index": 1,
     "readmission_30d": 0, "payer": "Commercial"},
    {"patient_id": "PT-YO-03", "encounter_id": "ENC-YO-03", "admission_year": "2021",
     "length_of_stay": 8, "icd10_code": "I21.4", "charlson_comorbidity_index": 5,
     "readmission_30d": 1, "payer": "Medicaid"},
    {"patient_id": "PT-YO-04", "encounter_id": "ENC-YO-04", "admission_year": "2022",
     "length_of_stay": 4, "icd10_code": "K57.32", "charlson_comorbidity_index": 2,
     "readmission_30d": 0, "payer": "Medicare"},
    {"patient_id": "PT-YO-05", "encounter_id": "ENC-YO-05", "admission_year": "2022",
     "length_of_stay": 6, "icd10_code": "E11.9", "charlson_comorbidity_index": 3,
     "readmission_30d": 1, "payer": "Commercial"},
    {"patient_id": "PT-YO-06", "encounter_id": "ENC-YO-06", "admission_year": "2022",
     "length_of_stay": 2, "icd10_code": "N39.0", "charlson_comorbidity_index": 0,
     "readmission_30d": 0, "payer": "Medicaid"},
    {"patient_id": "PT-YO-07", "encounter_id": "ENC-YO-07", "admission_year": "2023",
     "length_of_stay": 7, "icd10_code": "I63.9", "charlson_comorbidity_index": 6,
     "readmission_30d": 0, "payer": "Medicare"},
    {"patient_id": "PT-YO-08", "encounter_id": "ENC-YO-08", "admission_year": "2023",
     "length_of_stay": 3, "icd10_code": "J44.1", "charlson_comorbidity_index": 4,
     "readmission_30d": 1, "payer": "Commercial"},
    {"patient_id": "PT-YO-09", "encounter_id": "ENC-YO-09", "admission_year": "2023",
     "length_of_stay": 5, "icd10_code": "M17.11", "charlson_comorbidity_index": 2,
     "readmission_30d": 0, "payer": "Medicare"},
    {"patient_id": "PT-YO-10", "encounter_id": "ENC-YO-10", "admission_year": "2024",
     "length_of_stay": 4, "icd10_code": "R07.9", "charlson_comorbidity_index": 1,
     "readmission_30d": 0, "payer": "Medicaid"},
    {"patient_id": "PT-YO-11", "encounter_id": "ENC-YO-11", "admission_year": "2024",
     "length_of_stay": 6, "icd10_code": "I50.23", "charlson_comorbidity_index": 5,
     "readmission_30d": 1, "payer": "Medicare"},
    {"patient_id": "PT-YO-12", "encounter_id": "ENC-YO-12", "admission_year": "2024",
     "length_of_stay": 2, "icd10_code": "E66.9", "charlson_comorbidity_index": 0,
     "readmission_30d": 0, "payer": "Commercial"},
]


def _verify_year_only(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    fm = _finding_map(resp)
    # R7 (P1.6): Safe-Harbor year-only dates -> the temporal gate does NOT
    # pass; it labels the dataset as carrying no temporal validity evidence.
    t_gate = gm["temporal_validation_mandate"]
    assert t_gate.passed is False
    assert "admission_year" in t_gate.affected_columns
    assert "no temporal validity evidence" in t_gate.details
    # The explicit LABEL finding (not a pass): year granularity cannot
    # support chronological splits or calibration-over-time.
    lab = fm["hc_finding_no_temporal_validity_evidence"]
    assert lab.severity == "warning"
    assert lab.affected_columns == ["admission_year"]
    assert lab.metric_value["distinct_year_values_by_column"]["admission_year"] == 4
    assert "no temporal validity evidence" in lab.interpretation
    # No full timestamps -> the full-dates mandate wording is absent and no
    # EHR-break scan ran (a chronological split is impossible, not mandated).
    assert "temporal validation is mandated" not in t_gate.details
    assert "hc_finding_ehr_system_change_break" not in fm
    # Negative controls: year-only values are Safe-Harbor compliant (no PHI),
    # 4/12 readmissions is not imbalanced, and unique patients group cleanly.
    assert gm["hipaa_phi_unmasked_identifier"].passed is True
    assert gm["class_imbalance_metric_mandate"].passed is True
    assert gm["patient_level_group_kfold_enforcement"].passed is True
    assert gm["clinician_action_proxy_feature"].passed is True  # readmission is not a sepsis/mortality target


# ---------------------------------------------------------------------------
# 25) ehr_carevue_metavision_migration (R7 / P1.6 L09 F10: level shift in
#     column missingness across the time median -> EHR system-change break)
# ---------------------------------------------------------------------------
EHR_MIGRATION_ROWS: list[dict[str, Any]] = []
for _i in range(9):  # CareVue era (2005): fio2 almost never recorded
    EHR_MIGRATION_ROWS.append(
        {"patient_id": f"PT-CV-{_i:02d}", "charttime": f"2005-03-{_i + 1:02d} 04:00",
         "spo2": 93, "fio2": None if _i < 8 else 0.40, "wbc": 9.0 + _i,
         "creatinine": 1.0 + _i * 0.1, "sofa_score": _i % 5, "sepsis_label": 1 if _i % 3 == 0 else 0}
    )
for _i in range(9):  # MetaVision era (2012): fio2 systematically captured
    EHR_MIGRATION_ROWS.append(
        {"patient_id": f"PT-MV-{_i:02d}", "charttime": f"2012-06-{_i + 1:02d} 04:00",
         "spo2": 96, "fio2": 0.21 + _i * 0.05, "wbc": 8.0 + _i,
         "creatinine": 0.9 + _i * 0.1, "sofa_score": _i % 4, "sepsis_label": 1 if _i % 2 == 0 else 0}
    )


def _verify_ehr_migration(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    fm = _finding_map(resp)
    # R7 (P1.6): fio2 missingness 88.9% (CareVue) -> 0.0% (MetaVision) across
    # the charttime median: the EHR system-change break finding fires with the
    # Nestor 2019 citation and the leave-site-out + concept-level remediation.
    eb = fm["hc_finding_ehr_system_change_break"]
    assert eb.severity == "warning"
    assert eb.affected_columns == ["fio2"]
    assert eb.metric_value["time_column"] == "charttime"
    assert eb.metric_value["rows_before_median"] == 9
    assert eb.metric_value["rows_after_median"] == 9
    shift = eb.metric_value["level_shift_columns"][0]
    assert shift["column"] == "fio2"
    assert shift["missing_rate_before_median_pct"] == pytest.approx(88.89, abs=0.02)
    assert shift["missing_rate_after_median_pct"] == pytest.approx(0.0)
    assert shift["abs_missing_rate_delta_pct"] >= 30.0
    assert "Nestor" in eb.interpretation  # Nestor et al., MLHC 2019
    assert "leave-site-out" in eb.recommended_action
    assert "concept-level" in eb.recommended_action
    assert "2008 CareVue" in eb.interpretation or "CareVue" in eb.interpretation
    # Full timestamps -> the chronological-split mandate fires alongside.
    t_gate = gm["temporal_validation_mandate"]
    assert t_gate.passed is False
    assert "charttime" in t_gate.affected_columns
    # Negative controls: 8/18 sepsis positives are not imbalanced; wbc and
    # creatinine are complete, so the lab gate stays quiet; vitals plausible.
    assert gm["class_imbalance_metric_mandate"].passed is True
    assert gm["informative_missingness_lab_orders"].passed is True
    assert gm["physiological_vital_sign_impossibility"].passed is True


# ---------------------------------------------------------------------------
# 26) clinical_notes_free_text (R7 / P0.7a: free-text/notes columns make the
#     Safe Harbor claim explicitly NOT certified - manual review required)
# ---------------------------------------------------------------------------
NOTES_ROWS: list[dict[str, Any]] = [
    {"patient_id": "PT-NT-01", "encounter_id": "ENC-NT-01", "age": 68,
     "length_of_stay": 5, "icd10_code": "I50.9", "readmission_30d": 1,
     "chief_complaint": "shortness of breath",
     "discharge_note": "Discharged home in stable condition after diuresis; daily weights and medication titration reviewed with the patient and spouse at the bedside before departure."},
    {"patient_id": "PT-NT-02", "encounter_id": "ENC-NT-02", "age": 54,
     "length_of_stay": 3, "icd10_code": "J18.9", "readmission_30d": 0,
     "chief_complaint": "cough and fever",
     "discharge_note": "Completed five days of antibiotics for community-acquired pneumonia; follow-up chest imaging scheduled with pulmonology in six weeks per protocol."},
    {"patient_id": "PT-NT-03", "encounter_id": "ENC-NT-03", "age": 77,
     "length_of_stay": 8, "icd10_code": "I21.4", "readmission_30d": 1,
     "chief_complaint": "crushing chest pain",
     "discharge_note": "Transferred to inpatient cardiac rehabilitation after successful reperfusion; bilingual discharge instructions provided and teach-back confirmed with the interpreter."},
    {"patient_id": "PT-NT-04", "encounter_id": "ENC-NT-04", "age": 49,
     "length_of_stay": 2, "icd10_code": "K57.32", "readmission_30d": 0,
     "chief_complaint": "left lower abdominal pain",
     "discharge_note": "Tolerating clear fluids after diverticulitis admission; outpatient antibiotic course and a low-residue diet handout were given with return precautions explained."},
    {"patient_id": "PT-NT-05", "encounter_id": "ENC-NT-05", "age": 61,
     "length_of_stay": 6, "icd10_code": "E11.9", "readmission_30d": 1,
     "chief_complaint": "polyuria and fatigue",
     "discharge_note": "Glycemic regimen intensified after hyperosmolar admission; diabetes educator consultation completed and a glucometer was supplied prior to discharge."},
    {"patient_id": "PT-NT-06", "encounter_id": "ENC-NT-06", "age": 72,
     "length_of_stay": 4, "icd10_code": "N39.0", "readmission_30d": 0,
     "chief_complaint": "burning urination",
     "discharge_note": "Afebrile for 24 hours on culture-directed therapy; urine culture sensitivities were reviewed and the urology appointment was arranged by the case manager."},
    {"patient_id": "PT-NT-07", "encounter_id": "ENC-NT-07", "age": 58,
     "length_of_stay": 7, "icd10_code": "I63.9", "readmission_30d": 0,
     "chief_complaint": "sudden right arm weakness",
     "discharge_note": "Discharged to skilled nursing facility after stroke workup; aspirin and statin therapy were started and swallow screening results were communicated to the receiving nurse."},
    {"patient_id": "PT-NT-08", "encounter_id": "ENC-NT-08", "age": 66,
     "length_of_stay": 3, "icd10_code": "J44.1", "readmission_30d": 1,
     "chief_complaint": "worsening wheeze",
     "discharge_note": "COPD exacerbation resolved with nebulizers and steroids; inhaler technique was re-demonstrated in clinic and a smoking-cessation referral was placed."},
    {"patient_id": "PT-NT-09", "encounter_id": "ENC-NT-09", "age": 45,
     "length_of_stay": 5, "icd10_code": "M17.11", "readmission_30d": 0,
     "chief_complaint": "right knee pain",
     "discharge_note": "Postoperative day three after knee replacement; physical therapy progressed to 90-degree flexion and home-health services were verified with the insurance coordinator."},
    {"patient_id": "PT-NT-10", "encounter_id": "ENC-NT-10", "age": 73,
     "length_of_stay": 4, "icd10_code": "R07.9", "readmission_30d": 0,
     "chief_complaint": "atypical chest discomfort",
     "discharge_note": "Negative cardiac workup; stress test scheduled as an outpatient and the patient was counseled on warning signs requiring immediate return to the emergency department."},
]


def _verify_notes(resp: OrchestrationResponse) -> None:
    gm = _gate_map(resp)
    # R7 (P0.7a): the free-text notes column makes the Safe Harbor claim
    # explicitly NOT certified - the HIPAA gate FAILS with the mandated text.
    phi = gm["hipaa_phi_unmasked_identifier"]
    assert phi.passed is False
    assert "discharge_note" in phi.affected_columns
    assert "free text NOT certified" in phi.details
    assert "manual review required (45 CFR 164.514)" in phi.details
    # The short categorical chief_complaint column is NOT free text and must
    # not be dragged into the PHI affected set.
    assert "chief_complaint" not in set(phi.affected_columns)
    # No other PHI/vitals/leakage signal: the notes caveat is the sole blocker.
    assert gm["discharge_post_outcome_leakage"].passed is True
    assert gm["physiological_vital_sign_impossibility"].passed is True
    assert gm["patient_level_group_kfold_enforcement"].passed is True
    assert gm["class_imbalance_metric_mandate"].passed is True  # 4/10 readmissions
    assert gm["clinician_action_proxy_feature"].passed is True  # no sepsis/mortality target


# ---------------------------------------------------------------------------
# Dataset catalog: 22 distinct real-source benchmarks with rotating flaw injections
# ---------------------------------------------------------------------------
def _make_dataset(
    dataset_name: str,
    expected_sub_domain: str,
    description: str,
    modeled_after: str,
    flaw_injected: str,
    expected_detection: str,
    rows: list[dict[str, Any]],
    verify: Callable[[OrchestrationResponse], None],
) -> dict[str, Any]:
    return {
        "dataset_name": dataset_name,
        "expected_industry": IndustryType.HEALTHCARE,
        "expected_sub_domain": expected_sub_domain,
        "description": description,
        "modeled_after": modeled_after,
        "flaw_injected": flaw_injected,
        "expected_detection": expected_detection,
        "rows": rows,
        "verify": verify,
    }


HEALTHCARE_SWARM_DATASETS: list[dict[str, Any]] = [
    _make_dataset(
        "diabetes_130_hospital_readmission", CLINICAL,
        "UCI Diabetes 130-US Hospitals readmission cohort (patient_nbr repeats, A1C gaps)",
        "UCI diabetes_130_hospital_readmission (Strack et al., 130 US hospitals, 1999-2008)",
        "random train/test splits across repeated patient_nbr encounters",
        "patient_level_group_kfold_enforcement gate fails on patient_nbr + longitudinal overlap finding",
        DIABETES_ROWS, _verify_diabetes,
    ),
    _make_dataset(
        "mimic_icu_vitals", ICU,
        "MIMIC-IV chartevents hourly ICU vitals + admissions mortality join",
        "MIT-LCP MIMIC-IV chartevents / icustays",
        "impossible vitals (SpO2=104, SBP 76<DBP 88) + mixed hospital_expire_flag within one icustay_id",
        "physiological plausibility blocker gate fails + mixed stay-label integrity finding",
        MIMIC_ROWS, _verify_mimic,
    ),
    _make_dataset(
        "cms_synthetic_claims", CLAIMS,
        "CMS De-SynPUF-style carrier claims with adjudication amounts and upcoding flags",
        "CMS DE-SynPUF / Medicare Part B claims",
        "allowed_amount > billed_amount adjudication ceiling violations + repeated beneficiary",
        "claims integrity gate fails (allowed_amount) + CMS ceiling_violation_count finding",
        CMS_ROWS, _verify_cms,
    ),
    _make_dataset(
        "heart_failure_clinical_records", CLINICAL,
        "UCI heart failure cardiology cohort with follow-up time and DEATH_EVENT",
        "UCI heart_failure_clinical_records (299 patients, Chicco & Jurman)",
        "post-outcome discharge_disposition ('Expired'/'Hospice') in a mortality model",
        "discharge_post_outcome_leakage blocker gate fails + column quarantined in what_to_ignore",
        HEART_FAILURE_ROWS, _verify_heart_failure,
    ),
    _make_dataset(
        "stroke_prediction", CLINICAL,
        "Kaggle stroke dataset with demographics, glucose, BMI and stroke label",
        "Kaggle stroke_prediction_dataset (Fedesoriano)",
        "raw PHI (patient_name, ssn, mrn, dob) + rare stroke positives (1/12 = 8.3%)",
        "HIPAA blocker gate fails on all four identifiers + rare-class PR-AUC mandate finding",
        STROKE_ROWS, _verify_stroke,
    ),
    _make_dataset(
        "sepsis_early_warning", ICU,
        "PhysioNet-style hourly ICU telemetry with ICULOS, vitals, lactate and SepsisLabel",
        "PhysioNet Computing in Cardiology Challenge 2019 Early Sepsis Prediction",
        "sensor-dropout HR=0, Temp=51.3C, negative Age=-2 + un-ordered lactate draws",
        "vitals gate fails on HR/Temp/Age + informative-missingness lab gate fails; SepsisLabel "
        "variation within a stay is NOT a false-positive mixed-label flag",
        SEPSIS_ROWS, _verify_sepsis,
    ),
    _make_dataset(
        "breast_cancer_wisconsin_diagnostic", CLINICAL,
        "UCI WDBC fine-needle-aspirate cytology features with M/B diagnosis",
        "UCI breast_cancer_wisconsin_diagnostic (Wolberg, Street, Mangasarian)",
        "high-cardinality per-row surrogate id column (biopsy/specimen key noise)",
        "unique-key identifier flagged by entropy audit + id quarantined in what_to_ignore",
        BREAST_ROWS, _verify_breast,
    ),
    _make_dataset(
        "adverse_drug_events", CLINICAL,
        "FDA FAERS-style spontaneous adverse drug event safety reports",
        "FDA FAERS (FDA Adverse Event Reporting System)",
        "rare serious_outcome class (1/15 = 6.7%) - PR-AUC guidance required",
        "rare_outcome_class_imbalance finding mandates PR-AUC + calibration",
        ADE_ROWS, _verify_ade,
    ),
    _make_dataset(
        "clinical_lab_panels", ICU,
        "Core-lab CMP/CBC panels with glucose, creatinine, hemoglobin and critical flags",
        "MIMIC-IV labevents / Ortho core-lab panel schema",
        "lab unit-of-measure mix: mg/dL and mmol/L glucose, mg/dL and umol/L creatinine in one column",
        "lab_unit_of_measure_mix finding flags glucose & creatinine + missing Hgb informative gate",
        LAB_ROWS, _verify_labs,
    ),
    _make_dataset(
        "upcoding_fraud_audit", CLAIMS,
        "Provider fraud detection claims (E&M CPTs, DRGs, upcoding flags, duplicate billing)",
        "Kaggle Healthcare Provider Fraud Detection Analysis / CMS Program Integrity",
        "duplicate claim_id (double-billed claim) + >=50% high-complexity E&M share + upcoding flags",
        "duplicate-key finding + CMS upcoding warning (high_complexity_cpt_pct = 50%) + claims gate",
        UPCODING_ROWS, _verify_upcoding,
    ),
    _make_dataset(
        "hipaa_phi_identifiers", CLINICAL,
        "Hospital discharge extract with unmasked names, SSNs, DOBs, MRNs, addresses, phones",
        "HIPAA Safe Harbor audit archetype (45 CFR 164.514)",
        "raw PHI panel across 6 direct-identifier columns including bare dob",
        "HIPAA blocker gate fails listing all 6 identifiers; all quarantined in what_to_ignore",
        HIPAA_ROWS, _verify_hipaa,
    ),
    _make_dataset(
        "clinical_trial_adaptive", CLINICAL,
        "I-SPY2-style adaptive-randomization oncology trial with survival and censoring",
        "I-SPY 2 / NCIMP adaptive clinical trial CRF schema",
        "right-censoring: 5/12 patients still on study at data cut (censored_flag=1)",
        "survival_censoring finding mandates Kaplan-Meier/Cox instead of binary labels",
        TRIAL_ROWS, _verify_trial,
    ),
    _make_dataset(
        "hospital_capacity_census", CLINICAL,
        "HHS-style daily hospital bed capacity, ED boarding and utilization census",
        "HHS Protect / NHSN hospital utilization capacity time series",
        "occupied_beds > licensed_beds with occupancy_rate 104% (physically impossible)",
        "capacity_occupancy_overflow finding flags the two overflow rows",
        CAPACITY_ROWS, _verify_capacity,
    ),
    _make_dataset(
        "chronic_kidney_disease", ICU,
        "UCI CKD nephrology cohort: eGFR trajectory labs, urinalysis, ckd/notckd label",
        "UCI chronic_kidney_disease (Rubini, Soundarapandian)",
        "negative age (-3) entry + informative missing serum_creatinine/red_blood_cells",
        "vitals gate fails on age + informative-missingness lab gate fails on serum_creatinine",
        CKD_ROWS, _verify_ckd,
    ),
    _make_dataset(
        "telemedicine_utilization", CLINICAL,
        "Telehealth encounter utilization: modality, duration, no-shows, satisfaction",
        "FAIR Health telehealth utilization tracker archetype",
        "duplicate encounter_id ENC-2207 with contradictory no_show_flag (mixed outcome labels)",
        "duplicate_records_and_mixed_outcome_labels finding + GroupKFold gate on repeat patients",
        TELEMED_ROWS, _verify_telemed,
    ),
    _make_dataset(
        "hipaa_safe_harbor_18_exhaustive", CLINICAL,
        "Hospital discharge extract exercising all 18 HIPAA Safe Harbor identifier categories",
        "HIPAA Safe Harbor audit archetype (45 CFR 164.514(b)(2)(i)(A)-(R))",
        "ip_address, patient_portal_url, license_number columns + embedded SSN/email values + unaggregated ages 94/91",
        "HIPAA blocker gate fires on all 10 newly covered categories + age>89 aggregation finding",
        HIPAA18_ROWS, _verify_hipaa18,
    ),
    _make_dataset(
        "ongoing_stay_censored_cohort", CLINICAL,
        "Inpatient census with ongoing stays (admission present, discharge missing at data cut)",
        "MIMIC-IV admissions open-stay extract / hospital census at data cut",
        "5/12 stays still open (discharge_date null): right-censoring with NO censor* column",
        "survival_right_censoring typed GATE fails via ongoing-stay date logic + censoring finding",
        ONGOING_STAY_ROWS, _verify_ongoing_stay,
    ),
    _make_dataset(
        "sepsis_model_calibration_audit", ICU,
        "Deployed sepsis early-warning model audit: predicted probabilities vs realized labels",
        "Epic Sepsis Model external validation (Wong, JAMA Intern Med 2021)",
        "miscalibrated sepsis_pred_prob (~0.9 for every patient regardless of outcome)",
        "outcome_calibration_metric_mandate gate fails (Brier ~0.40, ECE ~0.39, slope ~0) + alert-burden finding (100% alert rate)",
        CALIBRATION_ROWS, _verify_calibration,
    ),
    _make_dataset(
        "rare_sepsis_positive_cohort", ICU,
        "ICU telemetry cohort with an extremely rare sepsis-positive class (1/12)",
        "PhysioNet Early Sepsis Prediction low-prevalence deployment cohort",
        "1 positive sepsis_label out of 12 (8.3% minority class)",
        "class_imbalance_metric_mandate typed gate fails from value counts + PR-AUC mandate",
        RARE_SEPSIS_ROWS, _verify_rare_sepsis,
    ),
    _make_dataset(
        "provider_peer_upcoding_zscore", CLAIMS,
        "Internal-medicine peer group where one provider bills only top-tier E&M codes",
        "CMS Medicare Part B provider behavioral profiling / NCCI program-integrity audit",
        "provider 1730259871 at 100% high-tier CPT share (|Z|=3.32 vs 12 same-specialty peers) + 3-claim same-day cluster",
        "specialty peer-group Z-score outlier + same-day unbundling cluster finding with clean ceilings and NO flag column",
        PEER_UPCODING_ROWS, _verify_peer_zscore,
    ),
    _make_dataset(
        "ckd_question_mark_sentinels", ICU,
        "UCI CKD nephrology panel with string-coerced labs, '?' sentinels and a '?ty'-contaminated age column",
        "UCI chronic_kidney_disease real-data validation round (arff->csv ingestion, 400-row panel)",
        "'?' missingness (rbc 25%) + age strings '48'/'90'/'?ty'/'60?' that used to silently skip the age>89 PHI screen",
        "hipaa gate FAILS LOUD ('age column unparseable - cannot certify Safe Harbor age>89 aggregation') + sentinel-missingness finding + lab gate sees '?'",
        CKD_SENTINEL_ROWS, _verify_ckd_sentinels,
    ),
    _make_dataset(
        "diabetes130_banded_age_race_multiclass", CLINICAL,
        "UCI diabetes-130 readmission shape: HIPAA-banded ages, race/gender, 3-class readmitted, '?' weight",
        "UCI diabetes_130_us_hospitals real-data validation round (100k encounters)",
        "'[90-100)' age band evading the >89 screen + race outside the fairness vocabulary + '<30'/'>30'/'NO' 3-class target + weight 91.7% '?'",
        "banded-age 90+ aggregation guidance + protected-attribute four-fifths finding on race/gender + multi-class macro-F1/AUC-ovr mandate + sentinel scan flags weight",
        DIABETES_BANDS_ROWS, _verify_diabetes_bands,
    ),
    _make_dataset(
        "sepsis_deterioration_order_proxy", ICU,
        "ICU deterioration cohort whose features are the clinicians' own orders (antibiotics, cultures, lactate, vasopressors, fluids)",
        "Epic Sepsis Model external validation (Wong, JAMA IM 2021; Kamran, NEJM AI 2024)",
        "order/treatment-derived features (*_order*, antibiotic*, culture*, lactate*, vasopressor*, iv_fluid*) on a sepsis target",
        "clinician_action_proxy_feature WARNING gate fails ('re-score before first order; AUROC inflated (Epic 0.63 external)') with all five order channels listed",
        ORDER_PROXY_ROWS, _verify_order_proxy,
    ),
    _make_dataset(
        "safe_harbor_year_only_admissions", CLINICAL,
        "De-identified discharge extract whose dates were Safe-Harbor-stripped to bare years",
        "HIPAA Safe Harbor year-only date extracts (45 CFR 164.514(b)(2)(i)(C))",
        "admission_year carries year granularity only - chronological splits and calibration-over-time are impossible",
        "temporal_validation_mandate gate fails with the 'no temporal validity evidence' label + hc_finding_no_temporal_validity_evidence",
        YEAR_ONLY_ROWS, _verify_year_only,
    ),
    _make_dataset(
        "ehr_carevue_metavision_migration", ICU,
        "MIMIC-style telemetry spanning an EHR system migration (CareVue 2005 -> MetaVision 2012)",
        "MIMIC-III CareVue-to-MetaVision benchmark decay study (Nestor et al., MLHC 2019)",
        "fio2 missingness collapses 88.9% -> 0.0% across the charttime median (recording practice changed with the EHR)",
        "hc_finding_ehr_system_change_break level-shift finding citing Nestor 2019 + leave-site-out and concept-level feature remediation",
        EHR_MIGRATION_ROWS, _verify_ehr_migration,
    ),
    _make_dataset(
        "clinical_notes_free_text", CLINICAL,
        "Readmission cohort with a narrative discharge-note column (de-identified, no embedded identifiers)",
        "Clinical notes free-text PHI screens (LLM de-id recall < 1.0; 45 CFR 164.514)",
        "free-text discharge_note column that a regex PHI screen can never certify",
        "HIPAA gate FAILS with 'free text NOT certified - manual review required (45 CFR 164.514)' while the categorical chief_complaint stays unflagged",
        NOTES_ROWS, _verify_notes,
    ),
]


def test_healthcare_swarm_catalog_completeness() -> None:
    """26 distinct datasets, 8-20 rows, 8-14 columns, >=3 sub-domains, >=10 flaw types."""
    assert len(HEALTHCARE_SWARM_DATASETS) == 26
    names = [d["dataset_name"] for d in HEALTHCARE_SWARM_DATASETS]
    assert len(set(names)) == 26
    sub_domains = set()
    flaws = set()
    for spec in HEALTHCARE_SWARM_DATASETS:
        assert 8 <= len(spec["rows"]) <= 20, spec["dataset_name"]
        col_counts = {len(r) for r in spec["rows"]}
        assert all(8 <= c <= 14 for c in col_counts), spec["dataset_name"]
        assert spec["expected_sub_domain"] in HEALTHCARE_SUB_DOMAINS
        assert spec["modeled_after"] and spec["flaw_injected"] and spec["expected_detection"]
        sub_domains.add(spec["expected_sub_domain"])
        flaws.add(spec["flaw_injected"])
    assert sub_domains == {CLINICAL, ICU, CLAIMS}
    assert len(flaws) >= 10  # rotating flaw-injection coverage


@pytest.mark.parametrize(
    "spec",
    HEALTHCARE_SWARM_DATASETS,
    ids=[d["dataset_name"] for d in HEALTHCARE_SWARM_DATASETS],
)
def test_healthcare_swarm_end_to_end(spec: dict[str, Any]) -> None:
    """Route to HEALTHCARE, detect the right sub_domain, and catch the injected flaw."""
    harness = HealthcareHarness()
    orchestrator = HarnessOrchestrator()

    rows = spec["rows"]
    profile = profile_tabular_data(spec["dataset_name"], rows)

    # Routing: healthcare affinity must be strong and beat every other industry.
    assert harness.detect_affinity(profile) >= 0.65
    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name=spec["dataset_name"], rows=rows)
    )
    assert resp.routing_decision.primary_industry == IndustryType.HEALTHCARE
    hc_score = resp.routing_decision.scores.get("healthcare", 0.0)
    assert hc_score == max(resp.routing_decision.scores.values())
    assert resp.primary_harness.industry == IndustryType.HEALTHCARE

    # Sub-domain detection must match ground truth exactly.
    assert resp.primary_harness.sub_domain == spec["expected_sub_domain"]
    assert resp.primary_harness.sub_domain in HEALTHCARE_SUB_DOMAINS

    # Payload structure: full 6-angle / 11-gate contract with quantitative findings.
    # The 6 core gates, the 3 typed promotion gates (censoring, imbalance,
    # calibration), and the 2 Round 7 gates (temporal-validation mandate,
    # clinician-action proxy) are declared AND evaluated: 11 declared gates,
    # 11 gate results.
    assert len(resp.primary_harness.analysis_angles) == 6
    assert len(resp.primary_harness.quality_gates) == 11
    assert len(resp.primary_harness.gate_results) == 11
    assert len(resp.primary_harness.real_data_findings) >= 2
    assert len(resp.primary_harness.competition_insights) == 4
    assert len(resp.primary_harness.step_by_step_workflow) >= 5
    assert "HEALTHCARE" in resp.primary_harness.system_prompt_directive

    # Dataset-specific behavioral assertions (flaw MUST be detected).
    spec["verify"](resp)


def test_h1_value_scan_and_calibration_negative_controls() -> None:
    """Unit-level H1/H2/H3 checks: embedded-PHI value scanning (with octet-invalid
    IPv4 rejected) and a well-calibrated risk model that must NOT fire gates."""
    harness = HealthcareHarness()

    # --- H1: embedded SSN / phone / IPv4 values in innocently-named columns ---
    phi_rows: list[dict[str, Any]] = [
        {"patient_id": "PT-V1", "triage_note": "SSN: 123-45-6789 on file; verify at registration",
         "callback_contact": "reached at (937) 555-0148", "portal_ip": "10.0.44.9",
         "build_tag": "build 999.999.999.999"},
        {"patient_id": "PT-V2", "triage_note": "bedside note only", "callback_contact": "left voicemail",
         "portal_ip": "10.0.44.10", "build_tag": "b-2.1.1"},
    ]
    profile = profile_tabular_data("phi_value_scan_unit", phi_rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=phi_rows)}
    phi = gates["hipaa_phi_unmasked_identifier"]
    assert phi.passed is False  # unanchored embedded-SSN scan fires without an ssn column
    assert {"triage_note", "callback_contact", "portal_ip"} <= set(phi.affected_columns)
    # 999.999.999.999 is not a valid IPv4 (octets > 255) -> must NOT be flagged
    assert "build_tag" not in set(phi.affected_columns)

    # --- H2/H3 negative control: well-calibrated, discriminating sepsis model ---
    calibrated_rows: list[dict[str, Any]] = []
    calibrated_probs = [0.65, 0.58, 0.55, 0.48] + [0.28, 0.22, 0.18, 0.15, 0.12, 0.10, 0.07, 0.05]
    for i, p in enumerate(calibrated_probs):
        calibrated_rows.append(
            {
                "patient_id": f"PT-CC-{i:02d}",
                "sepsis_pred_prob": p,
                "sepsis_label": 1 if i < 4 else 0,
            }
        )
    cprofile = profile_tabular_data("calibrated_sepsis_model", calibrated_rows)
    cgates = {g.gate_id: g for g in harness.evaluate_quality_gates(cprofile, sample_rows=calibrated_rows)}
    cal = cgates["outcome_calibration_metric_mandate"]
    assert cal.passed is True  # slope ~1, Brier well under the prevalence-only baseline
    assert "Brier" in cal.details
    assert cgates["class_imbalance_metric_mandate"].passed is True  # 4/12 positives
    assert cgates["survival_right_censoring_analysis_mandate"].passed is True
    cfindings = {
        f.finding_id: f
        for f in harness.compute_real_data_findings(cprofile, sample_rows=calibrated_rows)
    }
    alert = cfindings["hc_finding_alert_burden_and_net_benefit"]
    # Sensible alert budget: 25% burden, top-1 alert captures a positive -> insight only
    assert alert.severity == "insight"
    assert alert.metric_value["alert_burden_pct_at_threshold_0_5"] == pytest.approx(25.0)
    assert alert.metric_value["sensitivity_at_top_10pct_alerts"] == pytest.approx(0.25, abs=1e-3)
    assert alert.metric_value["best_net_benefit"] > 0  # model beats treat-none at its best threshold
    # No age >89 -> no Safe Harbor age-aggregation finding
    assert "hc_finding_safe_harbor_age_aggregation" not in cfindings


def _age_gate(rows: list[dict[str, Any]]) -> Any:
    """Evaluate only the HIPAA gate on a mini fixture (bypasses the orchestrator)."""
    harness = HealthcareHarness()
    profile = profile_tabular_data("round5_age_probe", rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}
    findings = {
        f.finding_id: f
        for f in harness.compute_real_data_findings(profile, sample_rows=rows)
    }
    return gates["hipaa_phi_unmasked_identifier"], findings


def test_round5_fail_loud_safe_harbor_age_gates() -> None:
    """P0-3 (the CKD case): the age>89 Safe Harbor screen must survive string
    coercion and FAIL LOUD when the age column cannot be certified — never skip
    silently; clean numeric 95/94/95 must keep firing the blocker as before."""
    # (1) CKD-like fixture: age strings '48', '90', '?ty', '60?' — the screen
    # used to see a string column and silently skip (a 90-year-old went
    # unflagged on the real UCI CKD data). Now it FAILS with the certification
    # message + remediation.
    ckd_rows: list[dict[str, Any]] = [
        {"patient_id": f"PT-CK-{i}", "age": a, "length_of_stay": 3 + i}
        for i, a in enumerate(["48", "90", "?ty", "60?", "55", "64", "69", "34"])
    ]
    phi, findings = _age_gate(ckd_rows)
    assert phi.passed is False
    assert phi.affected_columns == ["age"]
    assert "age column unparseable" in phi.details
    assert "cannot certify Safe Harbor age>89 aggregation" in phi.details
    assert "aggregate ages >89 into 90+" in phi.details  # remediation text
    agef = findings["hc_finding_safe_harbor_age_aggregation"]
    assert agef.metric_value["rows_age_unparseable"] == 1
    assert agef.metric_value["rows_age_over_89"] == 0  # '90' == the 90+ bucket, not a violation
    assert agef.metric_value["age_column_format"] == "numeric"

    # (2) Clean numeric ages 95/94/95 -> the blocker fires exactly as before.
    clean_rows: list[dict[str, Any]] = [
        {"patient_id": f"PT-CN-{i}", "age": a, "length_of_stay": 2 + i}
        for i, a in enumerate([95, 94, 95, 60, 72, 58, 66, 81])
    ]
    phi2, findings2 = _age_gate(clean_rows)
    assert phi2.passed is False
    assert phi2.affected_columns == ["age"]
    assert "unaggregated age(s) >89" in phi2.details
    assert "?ty" not in phi2.details and "unparseable" not in phi2.details
    agef2 = findings2["hc_finding_safe_harbor_age_aggregation"]
    assert agef2.metric_value["rows_age_over_89"] == 3
    assert agef2.metric_value["max_age"] == pytest.approx(95.0)
    assert agef2.metric_value["rows_age_unparseable"] == 0
    assert agef2.metric_value["rows_age_band_over_89"] == 0

    # (3) HIPAA-banded ages: the '[90-100)' top band encodes >89 patients and
    # must trigger the 90+ aggregation guidance (Safe Harbor applies to banded
    # ages too); bands capped at '[80-90)' stay silent.
    banded_rows: list[dict[str, Any]] = [
        {"patient_id": f"PT-BD-{i}", "age": a, "length_of_stay": 3 + i}
        for i, a in enumerate(
            ["[50-60)", "[60-70)", "[70-80)", "[80-90)", "[40-50)", "[90-100)", "[90-100)", "[60-70)"]
        )
    ]
    phi3, findings3 = _age_gate(banded_rows)
    assert phi3.passed is False
    assert phi3.affected_columns == ["age"]
    assert "banded" in phi3.details.lower()
    assert "[90-100)" in phi3.details
    agef3 = findings3["hc_finding_safe_harbor_age_aggregation"]
    assert agef3.metric_value["age_column_format"] == "banded"
    assert agef3.metric_value["bands_over_89"] == ["[90-100)"]
    assert agef3.metric_value["rows_age_band_over_89"] == 2
    assert "90+" in agef3.recommended_action

    # (4) Negative control: parseable numeric ages <= 89 and bands capped at
    # '[80-90)' -> the age screen certifies and no finding fires.
    ok_rows: list[dict[str, Any]] = [
        {"patient_id": f"PT-OK-{i}", "age": a, "length_of_stay": 3 + i}
        for i, a in enumerate(["48", "90", "60?", 81, 66, "[80-90)", "[70-80)", "[40-50)"])
    ]
    phi4, findings4 = _age_gate(ok_rows)
    assert phi4.passed is True
    assert "certified" in phi4.details
    assert "hc_finding_safe_harbor_age_aggregation" not in findings4


# ---------------------------------------------------------------------------
# Round 7 unit tests (P0.7 honesty + P1.6 temporal + P1.7 power + L09 F1-F2)
# ---------------------------------------------------------------------------
def _gates_and_findings(harness: HealthcareHarness, name: str, rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    profile = profile_tabular_data(name, rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}
    findings = {f.finding_id: f for f in harness.compute_real_data_findings(profile, sample_rows=rows)}
    return gates, findings


def test_round7_mimic_dua_warning_wired_into_agent_checklist() -> None:
    """P0.7(b): subject_id/hadm_id/icustay_id coexisting is a credentialed
    MIMIC/eICU schema -> WARNING finding ('PhysioNet DUA: do not route
    credentialed rows to third-party LLM APIs') AND an unsatisfied
    agent_checklist item, so any agent about to call an LLM sees it."""
    harness = HealthcareHarness()
    rows = [
        {"subject_id": 10001 + i, "hadm_id": 20001, "icustay_id": 30001,
         "hr": 90 + i, "spo2": 95, "lactate": 1.5, "sepsis_label": i % 2}
        for i in range(10)
    ]
    resp = HarnessOrchestrator().orchestrate(OrchestrationRequest(dataset_name="mimic_iv_extract", rows=rows))
    fm = _finding_map(resp)
    dua = fm["hc_finding_physionet_dua_credentialed_schema"]
    assert dua.severity == "warning"
    assert "PhysioNet DUA" in dua.interpretation
    assert "do not route credentialed rows to third-party LLM APIs" in dua.interpretation
    assert dua.metric_value["coexisting_id_column_count"] == 3
    # wired into the machine-verifiable checklist (unsatisfied warning item)
    items = {i.item_id: i for i in resp.primary_harness.agent_checklist}
    dua_item = items["chk_finding_hc_finding_physionet_dua_credentialed_schema"]
    assert dua_item.satisfied is False
    assert dua_item.severity == "warning"
    assert "third-party LLM APIs" in dua_item.directive
    assert dua_item.item_id in resp.primary_harness.system_prompt_directive

    # Negative control: a plain patient_id-only schema is NOT credentialed ->
    # no DUA finding, no checklist item.
    plain = [
        {"patient_id": f"PT-{i}", "hr": 90 + i, "spo2": 95, "sepsis_label": i % 2}
        for i in range(10)
    ]
    resp2 = HarnessOrchestrator().orchestrate(OrchestrationRequest(dataset_name="plain_icu", rows=plain))
    assert "hc_finding_physionet_dua_credentialed_schema" not in _finding_map(resp2)
    assert all(
        i.item_id != "chk_finding_hc_finding_physionet_dua_credentialed_schema"
        for i in resp2.primary_harness.agent_checklist
    )


def test_round7_free_text_phi_not_certified() -> None:
    """P0.7(a): free-text/notes columns (name tokens note/comment/desc/text or
    long-string dtype) make the PHI gate details say 'free text NOT certified
    - manual review required (45 CFR 164.514)'; without them the gate certifies."""
    harness = HealthcareHarness()
    rows = [
        {"patient_id": f"PT-FT-{i}", "age": 50 + i, "length_of_stay": 2 + i,
         "readmission_30d": i % 2,
         "clinical_note": f"Bedside note for encounter {i}: patient stable, continue current management plan and reassess pain control in the morning."}
        for i in range(10)
    ]
    gates, _ = _gates_and_findings(harness, "free_text_probe", rows)
    phi = gates["hipaa_phi_unmasked_identifier"]
    assert phi.passed is False
    assert "clinical_note" in phi.affected_columns
    assert "free text NOT certified" in phi.details
    assert "manual review required (45 CFR 164.514)" in phi.details

    # Negative control: the same rows without the notes column certify cleanly.
    clean_rows = [{k: v for k, v in r.items() if k != "clinical_note"} for r in rows]
    gates2, _ = _gates_and_findings(harness, "free_text_clean", clean_rows)
    phi2 = gates2["hipaa_phi_unmasked_identifier"]
    assert phi2.passed is True
    assert "certified" in phi2.details
    assert "free text" not in phi2.details.lower()


def test_round7_zip5_population_rule_warning() -> None:
    """P0.7(c): any 5-digit ZIP column -> warning finding (the 20,000-population
    ZIP-3 rule is unimplemented; use 3-digit or suppress); 3-digit ZIPs stay quiet."""
    harness = HealthcareHarness()
    zip5_rows = [
        {"patient_id": f"PT-Z5-{i}", "age": 50 + i, "zip_code": f"453{i % 10}{i % 7}",
         "length_of_stay": 2 + i, "readmission_30d": i % 2}
        for i in range(10)
    ]
    gates, findings = _gates_and_findings(harness, "zip5_probe", zip5_rows)
    z = findings["hc_finding_safe_harbor_zip_population_rule"]
    assert z.severity == "warning"
    assert "zip_code" in z.affected_columns
    assert "20,000-population ZIP-3 rule is unimplemented" in z.interpretation
    assert "use 3-digit ZIP" in z.recommended_action or "3-digit ZIP" in z.recommended_action
    # the named zip_code column also stays in the blocker's PHI column set
    assert "zip_code" in gates["hipaa_phi_unmasked_identifier"].affected_columns

    # 3-digit ZIP values are the Safe-Harbor-compliant shape -> no warning.
    zip3_rows = [
        {"patient_id": f"PT-Z3-{i}", "age": 50 + i, "zip_code": f"45{i % 10}",
         "length_of_stay": 2 + i, "readmission_30d": i % 2}
        for i in range(10)
    ]
    _, findings3 = _gates_and_findings(harness, "zip3_probe", zip3_rows)
    assert "hc_finding_safe_harbor_zip_population_rule" not in findings3


def test_round7_temporal_gate_dates_year_only_and_negative_controls() -> None:
    """P1.6: full timestamps -> temporal-validation mandate fires (chronological
    split + calibration-over-time); year-only dates -> 'no temporal validity
    evidence' label (the gate does NOT pass); no timestamps -> not triggered."""
    harness = HealthcareHarness()

    # (1) Full admission/discharge dates: chronological split + calibration-
    # over-time mandated; the label wording must NOT appear.
    full_rows = [
        {"patient_id": f"PT-TF-{i}", "admission_date": f"2026-02-{i + 1:02d}",
         "discharge_date": f"2026-02-{i + 3:02d}", "length_of_stay": 2 + i,
         "readmission_30d": i % 2}
        for i in range(10)
    ]
    gates, findings = _gates_and_findings(harness, "temporal_full_probe", full_rows)
    t = gates["temporal_validation_mandate"]
    assert t.passed is False
    assert {"admission_date", "discharge_date"} <= set(t.affected_columns)
    assert "chronological" in t.details
    assert "calibration-over-time" in t.details
    assert "no temporal validity evidence" not in t.details
    # duration column is NOT misread as a timestamp
    assert "length_of_stay" not in t.affected_columns

    # (2) Year-only dates (Safe-Harbor-stripped): label, not pass.
    year_rows = [
        {"patient_id": f"PT-TY-{i}", "admission_year": str(2020 + i % 5),
         "length_of_stay": 2 + i, "readmission_30d": i % 2}
        for i in range(10)
    ]
    gates2, findings2 = _gates_and_findings(harness, "temporal_year_probe", year_rows)
    t2 = gates2["temporal_validation_mandate"]
    assert t2.passed is False
    assert "admission_year" in t2.affected_columns
    assert "no temporal validity evidence" in t2.details
    label = findings2["hc_finding_no_temporal_validity_evidence"]
    assert label.severity == "warning"
    assert "no temporal validity evidence" in label.interpretation
    assert label.metric_value["distinct_year_values_by_column"]["admission_year"] == 5

    # (3) No timestamp columns at all -> mandate not triggered, gate passes.
    none_rows = [
        {"patient_id": f"PT-TN-{i}", "time_in_hospital": 1 + i % 5,
         "num_lab_procedures": 10 + i, "readmission_30d": i % 2}
        for i in range(10)
    ]
    gates3, _ = _gates_and_findings(harness, "temporal_none_probe", none_rows)
    assert gates3["temporal_validation_mandate"].passed is True
    # duration/count names never qualify as timestamps
    assert "time_in_hospital" not in gates3["temporal_validation_mandate"].affected_columns


def test_round7_calibration_power_auc_ci_npos_flag_and_epv() -> None:
    """P1.7 on gate 9: bootstrap AUROC with 95% CI (200 resamples, pure python,
    deterministic), the n_pos<20 reliability flag, and the events-per-variable
    screen (n_events/n_predictors < 10 -> Wynants/PROBAST warning)."""
    harness = HealthcareHarness()

    # Underpowered: 6 positives, 6 candidate predictors -> EPV 1.0 < 10.
    under_rows = [
        {"patient_id": f"PT-PU-{i:02d}", "hr": 130 - i * 4, "sbp": 115 - i * 3,
         "spo2": 94, "resp_rate": 20, "lactate": 1.2 + i * 0.2, "sofa_score": i % 6,
         "sepsis_pred_prob": 0.95 if i < 6 else 0.90, "sepsis_label": 1 if i < 6 else 0}
        for i in range(12)
    ]
    gates, _ = _gates_and_findings(harness, "power_under", under_rows)
    cal = gates["outcome_calibration_metric_mandate"]
    assert cal.passed is False  # miscalibrated AND underpowered
    pa = cal.evidence["power_audit"]
    assert pa["n_positive"] == 6
    assert pa["n_pos_lt_20"] is True
    assert pa["n_predictors"] == 6  # hr, sbp, spo2, resp_rate, lactate, sofa_score
    assert pa["events_per_variable"] == pytest.approx(1.0)
    assert pa["epv_lt_10"] is True
    auc = pa["auc_bootstrap_by_column"]["sepsis_pred_prob"]
    assert auc["bootstrap_resamples"] == 200
    assert auc["auc"] is not None
    assert auc["auc_ci_low"] is not None and auc["auc_ci_high"] is not None
    assert auc["auc_ci_low"] <= auc["auc"] <= auc["auc_ci_high"]
    assert "Wynants" in cal.details  # PROBAST basis cited in the gate text
    assert "events per variable" in cal.details
    assert "too few positives" in cal.details  # n_pos<20 flag spelled out

    # Determinism: identical inputs -> identical bootstrap CI.
    probs = [0.95] * 6 + [0.9] * 6
    outcomes = [1.0] * 6 + [0.0] * 6
    a = HealthcareHarness._auc_bootstrap_ci(probs, outcomes)
    b = HealthcareHarness._auc_bootstrap_ci(probs, outcomes)
    assert a == b

    # Well-powered: 10 events over 1 predictor (EPV = 10) and a calibrated
    # score -> the gate passes, but the power audit is still reported.
    ok_rows = [
        {"patient_id": f"PT-PO-{i:03d}", "heart_rate": 80 + i,
         "sepsis_pred_prob": 0.7 if i < 10 else 0.3, "sepsis_label": 1 if i < 10 else 0}
        for i in range(20)
    ]
    gates2, _ = _gates_and_findings(harness, "power_ok", ok_rows)
    cal2 = gates2["outcome_calibration_metric_mandate"]
    assert cal2.passed is True
    pa2 = cal2.evidence["power_audit"]
    assert pa2["epv_lt_10"] is False
    assert pa2["events_per_variable"] == pytest.approx(10.0)
    assert pa2["n_pos_lt_20"] is True  # still flagged: 10 positives < 20
    assert "events per variable" in cal2.details

    # Pure-python AUROC sanity: perfect separation -> 1.0, reversed -> 0.0,
    # ties handled by midranks (constant score -> 0.5).
    assert HealthcareHarness._auc_mann_whitney([0.9, 0.8, 0.7], [1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert HealthcareHarness._auc_mann_whitney([0.1, 0.2, 0.3], [1.0, 0.0, 0.0]) == pytest.approx(0.0)
    assert HealthcareHarness._auc_mann_whitney([0.5, 0.5, 0.5, 0.5], [1.0, 0.0, 1.0, 0.0]) == pytest.approx(0.5)


def test_round7_clinician_action_proxy_gate() -> None:
    """L09 F1-F2 (Epic/Kamran): sepsis/deterioration/mortality-like target AND
    order/treatment columns -> WARNING 'clinician-action proxy features - re-
    score before first order; AUROC inflated (Epic 0.63 external)'; quiet
    otherwise."""
    harness = HealthcareHarness()

    sepsis_proxy_rows = [
        {"patient_id": f"PT-PX-{i}", "hr": 95 + i, "spo2": 96, "temp": 37.0,
         "antibiotic_order": i % 3 == 0, "culture_ordered": i % 4 == 0,
         "lactate_ordered": i % 2 == 0, "vasopressor_started": i % 5 == 0,
         "iv_fluid_ml": 50.0 * (i + 1), "sepsis_label": i % 3 == 0}
        for i in range(12)
    ]
    gates, _ = _gates_and_findings(harness, "proxy_probe", sepsis_proxy_rows)
    proxy = gates["clinician_action_proxy_feature"]
    assert proxy.passed is False
    assert "sepsis_label" in proxy.affected_columns
    assert {"antibiotic_order", "culture_ordered", "lactate_ordered", "vasopressor_started", "iv_fluid_ml"} <= set(proxy.affected_columns)
    assert "clinician-action proxy features" in proxy.details
    assert "re-score before first order" in proxy.details
    assert "AUROC inflated" in proxy.details
    assert "0.63" in proxy.details
    assert "Kamran" in proxy.details  # NEJM AI 2024 basis cited

    # Negative 1: mortality-like target with NO order/treatment columns -> pass.
    clean_rows = [
        {"patient_id": f"PT-PC-{i}", "hr": 95 + i, "spo2": 96, "DEATH_EVENT": i % 3 == 0}
        for i in range(12)
    ]
    gates2, _ = _gates_and_findings(harness, "proxy_clean", clean_rows)
    assert gates2["clinician_action_proxy_feature"].passed is True

    # Negative 2: order columns with a NON sepsis/deterioration/mortality
    # target (readmission) -> the proxy screen is not applicable.
    readm_rows = [
        {"patient_id": f"PT-PR-{i}", "antibiotic_order": i % 3 == 0,
         "lactate_ordered": i % 2 == 0, "readmission_30d": i % 3 == 0}
        for i in range(12)
    ]
    gates3, _ = _gates_and_findings(harness, "proxy_readmission", readm_rows)
    assert gates3["clinician_action_proxy_feature"].passed is True

    # Negative 3: probability columns never masquerade as the target.
    prob_rows = [
        {"patient_id": f"PT-PP-{i}", "sepsis_pred_prob": 0.2 + i * 0.05,
         "antibiotic_order": i % 3 == 0, "sepsis_label": i % 3 == 0}
        for i in range(12)
    ]
    gates4, _ = _gates_and_findings(harness, "proxy_prob_target", prob_rows)
    proxy4 = gates4["clinician_action_proxy_feature"]
    assert proxy4.passed is False
    assert "sepsis_label" in proxy4.affected_columns
    assert "sepsis_pred_prob" not in proxy4.affected_columns


def test_round7_ehr_system_change_level_shift_negative_control() -> None:
    """P1.6: a flat (no-shift) missingness profile across the time median must
    NOT produce an EHR system-change break finding."""
    harness = HealthcareHarness()
    steady_rows = []
    for i in range(18):
        era = 2005 + (i // 9) * 7
        steady_rows.append(
            {"patient_id": f"PT-SN-{i:02d}", "charttime": f"{era}-03-{i % 9 + 1:02d} 04:00",
             "spo2": 95, "fio2": 0.3, "wbc": 9.0, "creatinine": 1.0,
             "sofa_score": i % 5, "sepsis_label": i % 2 == 0}
        )
    _, findings = _gates_and_findings(harness, "ehr_steady_probe", steady_rows)
    assert "hc_finding_ehr_system_change_break" not in findings
