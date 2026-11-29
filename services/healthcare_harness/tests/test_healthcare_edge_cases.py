"""Edge-case and real-data quantitative findings tests for the Healthcare, Clinical & Medical Claims Harness."""

from __future__ import annotations

from typing import Any

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.healthcare_harness.harness import HealthcareHarness


@pytest.fixture
def harness() -> HealthcareHarness:
    return HealthcareHarness()


def test_physionet_mimic_schema_shock_index_and_lab_missingness(harness: HealthcareHarness) -> None:
    """Verify PhysioNet/MIMIC-IV schema (subject_id, hadm_id, icustay_id, charttime, HR, O2Sat, Temp, SBP, MAP, DBP, Resp, Lactate, SepsisLabel, dod) and quantitative Shock Index execution."""
    mimic_rows: list[dict[str, Any]] = [
        {
            "subject_id": 10001,
            "hadm_id": 20001,
            "icustay_id": 30001,
            "charttime": "2026-03-10T01:00:00",
            "HR": 126,
            "SBP": 90,  # Shock Index = 126 / 90 = 1.40 (>= 0.90) + Hypotension (SBP <= 100)
            "DBP": 55,
            "MAP": 66.7,
            "O2Sat": 89,  # Hypoxia (< 92)
            "Temp": 38.8,
            "Resp": 26,  # Tachypnea (>= 22)
            "Lactate": 4.2,
            "Creatinine": 2.1,
            "WBC": 18.5,
            "SepsisLabel": 1,
            "hospital_expire_flag": 1,
            "dod": "2026-03-12",  # Post-outcome mortality leakage column!
        },
        {
            "subject_id": 10001,  # Repeated subject_id across hourly ICU telemetry rows
            "hadm_id": 20001,
            "icustay_id": 30001,
            "charttime": "2026-03-10T02:00:00",
            "HR": 82,
            "SBP": 122,  # Shock Index = 82 / 122 = 0.6721
            "DBP": 78,
            "MAP": 92.7,
            "O2Sat": 98,
            "Temp": 37.0,
            "Resp": 16,
            "Lactate": "N/A",  # Informative missingness in lab order
            "Creatinine": None,
            "WBC": 9.2,
            "SepsisLabel": 0,
            "hospital_expire_flag": 0,
            "dod": None,
        },
    ]

    profile = profile_tabular_data("physionet_mimic_icu_cohort", mimic_rows)
    assert harness.detect_affinity(profile) >= 0.85
    assert harness.detect_sub_domain(profile) == "icu_telemetry_and_sepsis_deterioration"

    payload = harness.build_harness_payload(profile, sample_rows=mimic_rows)
    assert payload.industry == IndustryType.HEALTHCARE

    # Verify `dod` is quarantined in what_to_ignore and triggers discharge_post_outcome_leakage gate
    ignore_cols = {c for fg in payload.what_to_ignore for c in fg.matched_columns}
    assert "dod" in ignore_cols
    gate_map = {g.gate_id: g for g in payload.gate_results}
    assert gate_map["discharge_post_outcome_leakage"].passed is False
    assert "dod" in gate_map["discharge_post_outcome_leakage"].affected_columns
    assert gate_map["patient_level_group_kfold_enforcement"].passed is False

    # Verify quantitative real_data_findings
    f_map = {f.finding_id: f for f in payload.real_data_findings}
    assert "hc_finding_shock_index_and_acuity" in f_map
    si_f = f_map["hc_finding_shock_index_and_acuity"]
    assert si_f.severity == "critical"
    assert si_f.metric_value["max_shock_index"] == pytest.approx(1.40, rel=1e-3)
    assert si_f.metric_value["shock_index_ge_0_90_count"] == 1
    assert si_f.metric_value["hypotension_sbp_le_100_count"] == 1
    assert si_f.metric_value["tachypnea_resp_ge_22_count"] == 1
    assert si_f.metric_value["hypoxia_spo2_lt_92_count"] == 1

    # Verify Informative Missingness finding
    assert "hc_finding_informative_missingness_labs" in f_map
    lab_f = f_map["hc_finding_informative_missingness_labs"]
    assert lab_f.metric_value["lab_missing_pct"]["Lactate"] == 50.0
    assert lab_f.metric_value["outcome_positive_order_rate_pct"]["Lactate"] == 100.0
    assert lab_f.metric_value["outcome_negative_order_rate_pct"]["Lactate"] == 0.0

    # Verify Longitudinal patient overlap finding
    assert "hc_finding_longitudinal_patient_overlap" in f_map
    ov_f = f_map["hc_finding_longitudinal_patient_overlap"]
    assert ov_f.metric_value["unique_patients"] == 1
    assert ov_f.metric_value["repeat_encounter_overlap_ratio"] == pytest.approx(0.5)


def test_cms_claims_upcoding_and_phi_ssn_regex_edge_cases(harness: HealthcareHarness) -> None:
    """Verify CMS claims upcoding quantitative finding and SSN regex detection in arbitrary columns."""
    claims_rows: list[dict[str, Any]] = [
        {
            "claim_id": "CLM-1",
            "subject_id": "BEN-101",
            "npi": "1992837465",
            "hcpcs_code": "99215",
            "drg_code": "871",
            "billed_amount": "$1,200.00",
            "allowed_amount": "$1,500.00",  # Allowed > Billed violation!
            "paid_amount": "$1,500.00",
            "notes_field": "987-65-4321",  # Unmasked SSN inside arbitrary column!
        },
        {
            "claim_id": "CLM-2",
            "subject_id": "BEN-102",
            "npi": "1992837465",
            "hcpcs_code": "99291",
            "drg_code": "871",
            "billed_amount": "$900.00",
            "allowed_amount": "$300.00",
            "paid_amount": "$240.00",
            "notes_field": "clean",
        },
    ]

    profile = profile_tabular_data("cms_provider_audit", claims_rows)
    payload = harness.build_harness_payload(profile, sample_rows=claims_rows)

    gate_map = {g.gate_id: g for g in payload.gate_results}
    assert gate_map["hipaa_phi_unmasked_identifier"].passed is False
    assert "notes_field" in gate_map["hipaa_phi_unmasked_identifier"].affected_columns
    assert gate_map["claims_upcoding_or_allowed_exceeds_billed"].passed is False

    f_map = {f.finding_id: f for f in payload.real_data_findings}
    assert "hc_finding_cms_claims_upcoding_and_integrity" in f_map
    cf = f_map["hc_finding_cms_claims_upcoding_and_integrity"]
    assert cf.severity == "warning"
    assert cf.metric_value["ceiling_violation_count"] == 1
    assert cf.metric_value["high_complexity_cpt_pct"] == 100.0
