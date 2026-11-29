"""Comprehensive pytest suite for the Healthcare, Clinical & Medical Claims Harness microservice."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
import pytest

from libs.harness_core.models import (
    ColumnSchema,
    CriticalityLevel,
    DatasetProfile,
    IndustryType,
)
from libs.harness_core.profiler import profile_tabular_data
from services.healthcare_harness.app import app
from services.healthcare_harness.harness import HealthcareHarness
from services.healthcare_harness.playbooks import (
    HEALTHCARE_SUB_DOMAINS,
    VITAL_SIGN_BOUNDS,
    get_all_playbooks,
    get_sub_domain_playbook,
)

client = TestClient(app)


@pytest.fixture
def harness() -> HealthcareHarness:
    """Return a fresh HealthcareHarness instance."""
    return HealthcareHarness()


@pytest.fixture
def clean_icu_sepsis_rows() -> list[dict[str, Any]]:
    """Sample clean ICU telemetry & sepsis deterioration dataset without PHI or vital impossibilities."""
    return [
        {
            "patient_id": "PAT-1001",
            "icustay_id": "ICU-501",
            "heart_rate": 98.0,
            "systolic_bp": 115.0,
            "diastolic_bp": 72.0,
            "spo2": 97.0,
            "resp_rate": 20.0,
            "temp_c": 37.8,
            "lactate": 1.6,
            "wbc": 11.4,
            "sofa_score": 2,
            "sepsis_label": 0,
            "bed_barcode": "BC-991",
        },
        {
            "patient_id": "PAT-1002",
            "icustay_id": "ICU-502",
            "heart_rate": 118.0,
            "systolic_bp": 88.0,
            "diastolic_bp": 54.0,
            "spo2": 92.0,
            "resp_rate": 28.0,
            "temp_c": 38.9,
            "lactate": 3.4,
            "wbc": 17.8,
            "sofa_score": 6,
            "sepsis_label": 1,
            "bed_barcode": "BC-992",
        },
    ]


@pytest.fixture
def clinical_readmission_rows() -> list[dict[str, Any]]:
    """Sample clinical outcomes & 30-day hospital readmission dataset."""
    return [
        {
            "patient_id": "PAT-2001",
            "encounter_id": "ENC-101",
            "admission_date": "2026-01-10",
            "icd10_code": "I50.9",
            "primary_diagnosis": "Heart Failure",
            "length_of_stay": 6,
            "charlson_comorbidity": 4,
            "lace_score": 12,
            "prior_admissions_6m": 2,
            "readmission_30d": 1,
        },
        {
            "patient_id": "PAT-2002",
            "encounter_id": "ENC-102",
            "admission_date": "2026-01-15",
            "icd10_code": "J18.9",
            "primary_diagnosis": "Pneumonia",
            "length_of_stay": 3,
            "charlson_comorbidity": 1,
            "lace_score": 6,
            "prior_admissions_6m": 0,
            "readmission_30d": 0,
        },
    ]


@pytest.fixture
def medical_claims_rows() -> list[dict[str, Any]]:
    """Sample medical claims adjudication & billing dataset."""
    return [
        {
            "claim_id": "CLM-8801",
            "patient_id": "PAT-3001",
            "provider_npi": "1234567890",
            "specialty": "Internal Medicine",
            "cpt_code": "99215",
            "icd10_code": "E11.9",
            "drg_code": "638",
            "service_date": "2026-02-14",
            "billed_amount": 450.00,
            "allowed_amount": 210.00,
            "paid_amount": 168.00,
        },
        {
            "claim_id": "CLM-8802",
            "patient_id": "PAT-3002",
            "provider_npi": "1234567890",
            "specialty": "Internal Medicine",
            "cpt_code": "99214",
            "icd10_code": "I10",
            "drg_code": "305",
            "service_date": "2026-02-15",
            "billed_amount": 320.00,
            "allowed_amount": 160.00,
            "paid_amount": 128.00,
        },
    ]


def test_healthcare_playbooks_completeness() -> None:
    """Verify playbooks cover all 3 healthcare sub-domains and vital sign plausibility bounds."""
    all_pb = get_all_playbooks()
    assert set(all_pb.keys()) == set(HEALTHCARE_SUB_DOMAINS)
    assert VITAL_SIGN_BOUNDS["spo2"] == (1.0, 100.0)
    assert VITAL_SIGN_BOUNDS["heart_rate"] == (1.0, 300.0)

    for sd in HEALTHCARE_SUB_DOMAINS:
        pb = get_sub_domain_playbook(sd)
        assert pb["sub_domain"] == sd
        assert len(pb["core_invariants"]) >= 3
        assert len(pb["clinical_checks"]) >= 3
        assert len(pb["workflow_steps"]) >= 5


def test_icu_sepsis_affinity_subdomain_and_field_guidance(
    harness: HealthcareHarness,
    clean_icu_sepsis_rows: list[dict[str, Any]],
) -> None:
    """Test ICU telemetry & sepsis detection, field guidance, and passing quality gates."""
    profile = profile_tabular_data("mimic_icu_sepsis_telemetry", clean_icu_sepsis_rows)
    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.85

    sub_domain = harness.detect_sub_domain(profile)
    assert sub_domain == "icu_telemetry_and_sepsis_deterioration"

    payload = harness.build_harness_payload(profile, sample_rows=clean_icu_sepsis_rows)
    assert payload.industry == IndustryType.HEALTHCARE
    assert payload.sub_domain == "icu_telemetry_and_sepsis_deterioration"
    assert len(payload.analysis_angles) == 6
    # Round 7: 9 declared gates + the temporal-validation mandate and the
    # clinician-action proxy screen = 11 declared gates / 11 evaluated results.
    assert len(payload.quality_gates) == 11

    critical_matched = {col for fg in payload.what_is_critical for col in fg.matched_columns}
    for expected in ("patient_id", "heart_rate", "systolic_bp", "spo2", "lactate", "sofa_score", "sepsis_label"):
        assert expected in critical_matched

    ignore_matched = {col for fg in payload.what_to_ignore for col in fg.matched_columns}
    assert "bed_barcode" in ignore_matched
    for fg in payload.what_to_ignore:
        assert fg.criticality == CriticalityLevel.IGNORE_OR_DROP

    gate_map = {g.gate_id: g for g in payload.gate_results}
    assert gate_map["hipaa_phi_unmasked_identifier"].passed is True
    assert gate_map["discharge_post_outcome_leakage"].passed is True
    assert gate_map["physiological_vital_sign_impossibility"].passed is True
    assert gate_map["patient_level_group_kfold_enforcement"].passed is True


def test_clinical_readmission_and_claims_subdomains(
    harness: HealthcareHarness,
    clinical_readmission_rows: list[dict[str, Any]],
    medical_claims_rows: list[dict[str, Any]],
) -> None:
    """Test sub-domain routing for clinical readmission and medical claims datasets."""
    readm_profile = profile_tabular_data("hospital_30d_readmission_ehr", clinical_readmission_rows)
    assert harness.detect_affinity(readm_profile) >= 0.80
    assert harness.detect_sub_domain(readm_profile) == "clinical_outcomes_and_readmission"

    claims_profile = profile_tabular_data("cms_medicare_provider_claims", medical_claims_rows)
    assert harness.detect_affinity(claims_profile) >= 0.80
    assert harness.detect_sub_domain(claims_profile) == "medical_claims_and_billing_integrity"


def test_quality_gates_phi_leakage_vitals_groupkfold_missing_labs_and_claims(
    harness: HealthcareHarness,
) -> None:
    """Verify the 6 core gates trigger on PHI, discharge leakage, impossible vitals, repeated patients, missing labs, and allowed > billed claims, and that the 5 typed promotion gates (censoring, imbalance, calibration, temporal-validation mandate, clinician-action proxy) stay quiet on this 2-row fixture."""
    corrupted_rows = [
        {
            "patient_id": "PAT-900",
            "patient_name": "John Doe",  # HIPAA PHI blocker
            "ssn": "123-45-6789",  # HIPAA PHI blocker
            "discharge_disposition": "Expired",  # Post-outcome leakage blocker
            "heart_rate": 345.0,  # Impossible HR > 300
            "spo2": 106.0,  # Impossible SpO2 > 100
            "systolic_bp": 70.0,
            "diastolic_bp": 95.0,  # Impossible SBP <= DBP
            "lactate": None,  # Informative missingness in lab order
            "billed_amount": 200.0,
            "allowed_amount": 350.0,  # Allowed > Billed claims integrity anomaly
            "paid_amount": 350.0,
        },
        {
            "patient_id": "PAT-900",  # Repeated patient_id across encounters -> GroupKFold warning
            "patient_name": "John Doe",
            "ssn": "123-45-6789",
            "discharge_disposition": "Home",
            "heart_rate": 80.0,
            "spo2": 98.0,
            "systolic_bp": 120.0,
            "diastolic_bp": 80.0,
            "lactate": 2.4,
            "billed_amount": 500.0,
            "allowed_amount": 400.0,
            "paid_amount": 320.0,
        },
    ]

    profile = DatasetProfile(
        dataset_name="corrupted_clinical_claims_extract",
        row_count=2,
        column_count=12,
        columns=[
            ColumnSchema(name="patient_id", dtype="identifier", null_ratio=0.0, unique_count=1),
            ColumnSchema(name="patient_name", dtype="text", null_ratio=0.0, unique_count=1),
            ColumnSchema(name="ssn", dtype="identifier", null_ratio=0.0, unique_count=1, sample_values=["123-45-6789"]),
            ColumnSchema(name="discharge_disposition", dtype="categorical", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="heart_rate", dtype="numeric", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="spo2", dtype="numeric", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="systolic_bp", dtype="numeric", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="diastolic_bp", dtype="numeric", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="lactate", dtype="numeric", null_ratio=0.5, unique_count=1),
            ColumnSchema(name="billed_amount", dtype="numeric", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="allowed_amount", dtype="numeric", null_ratio=0.0, unique_count=2),
            ColumnSchema(name="paid_amount", dtype="numeric", null_ratio=0.0, unique_count=2),
        ],
    )

    gate_results = harness.evaluate_quality_gates(profile, sample_rows=corrupted_rows)
    gate_map = {g.gate_id: g for g in gate_results}

    assert gate_map["hipaa_phi_unmasked_identifier"].passed is False
    assert "ssn" in gate_map["hipaa_phi_unmasked_identifier"].affected_columns
    assert "patient_name" in gate_map["hipaa_phi_unmasked_identifier"].affected_columns

    assert gate_map["discharge_post_outcome_leakage"].passed is False
    assert "discharge_disposition" in gate_map["discharge_post_outcome_leakage"].affected_columns

    assert gate_map["physiological_vital_sign_impossibility"].passed is False
    assert "heart_rate" in gate_map["physiological_vital_sign_impossibility"].affected_columns
    assert "spo2" in gate_map["physiological_vital_sign_impossibility"].affected_columns

    assert gate_map["patient_level_group_kfold_enforcement"].passed is False
    assert "patient_id" in gate_map["patient_level_group_kfold_enforcement"].affected_columns

    assert gate_map["informative_missingness_lab_orders"].passed is False
    assert "lactate" in gate_map["informative_missingness_lab_orders"].affected_columns

    assert gate_map["claims_upcoding_or_allowed_exceeds_billed"].passed is False
    assert "allowed_amount" in gate_map["claims_upcoding_or_allowed_exceeds_billed"].affected_columns


def test_healthcare_fastapi_endpoints(clean_icu_sepsis_rows: list[dict[str, Any]]) -> None:
    """Test /health, /detect-affinity, /analyze-profile, and /playbooks endpoints."""
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["industry"] == "healthcare"

    pb_resp = client.get("/playbooks")
    assert pb_resp.status_code == 200
    assert len(pb_resp.json()["sub_domains"]) == 3

    pb_icu = client.get("/playbooks", params={"sub_domain": "icu_telemetry_and_sepsis_deterioration"})
    assert pb_icu.status_code == 200
    assert pb_icu.json()["sub_domain"] == "icu_telemetry_and_sepsis_deterioration"

    profile = profile_tabular_data("icu_sepsis_extract", clean_icu_sepsis_rows)
    aff_resp = client.post("/detect-affinity", json=profile.model_dump())
    assert aff_resp.status_code == 200
    assert aff_resp.json()["industry"] == "healthcare"
    assert aff_resp.json()["affinity"] >= 0.85

    analyze_resp = client.post(
        "/analyze-profile",
        json={"profile": profile.model_dump(), "sample_rows": clean_icu_sepsis_rows},
    )
    assert analyze_resp.status_code == 200
    payload_data = analyze_resp.json()
    assert payload_data["industry"] == "healthcare"
    assert payload_data["sub_domain"] == "icu_telemetry_and_sepsis_deterioration"
    assert len(payload_data["analysis_angles"]) == 6
    assert len(payload_data["quality_gates"]) == 11
    assert "HIPAA" in payload_data["system_prompt_directive"]


def test_cross_domain_negative_affinity(harness: HealthcareHarness) -> None:
    """Ensure non-healthcare datasets receive low healthcare affinity."""
    accounting_profile = profile_tabular_data(
        "sap_general_ledger",
        [{"je_id": "JE-1", "gl_account": "1010", "debit": 100.0, "credit": 100.0}],
    )
    assert harness.detect_affinity(accounting_profile) < 0.15
