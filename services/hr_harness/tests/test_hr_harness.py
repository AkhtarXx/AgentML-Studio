"""Unit and integration tests for the HR, Workforce & People Analytics Data Analysis Harness microservice."""

from __future__ import annotations

from fastapi.testclient import TestClient

from libs.harness_core.models import (
    ColumnSchema,
    CriticalityLevel,
    DatasetProfile,
    IndustryType,
)
from libs.harness_core.profiler import profile_tabular_data
from services.hr_harness.app import app
from services.hr_harness.harness import HRHarness
from services.hr_harness.playbooks import SUB_DOMAINS

client = TestClient(app)


def _build_attrition_profile(include_leakage: bool = False) -> DatasetProfile:
    cols = [
        ColumnSchema(name="employee_id", dtype="identifier", unique_count=400, sample_values=["E001", "E002"]),
        ColumnSchema(name="manager_id", dtype="identifier", unique_count=45, sample_values=["M010", "M012"]),
        ColumnSchema(name="department", dtype="categorical", unique_count=6, sample_values=["Engineering", "Sales"]),
        ColumnSchema(name="job_level", dtype="categorical", unique_count=5, sample_values=["L3", "L4", "L5"]),
        ColumnSchema(name="job_role", dtype="categorical", unique_count=12, sample_values=["Data Scientist", "AE"]),
        ColumnSchema(name="years_at_company", dtype="numeric", unique_count=20, sample_values=[2.5, 5.0, 1.2]),
        ColumnSchema(name="years_in_current_role", dtype="numeric", unique_count=15, sample_values=[2.0, 4.0, 1.2]),
        ColumnSchema(name="years_since_last_promotion", dtype="numeric", unique_count=10, sample_values=[1.5, 3.5, 0.0]),
        ColumnSchema(name="years_with_curr_manager", dtype="numeric", unique_count=12, sample_values=[1.0, 2.5, 1.2]),
        ColumnSchema(name="base_pay", dtype="numeric", unique_count=220, sample_values=[125000.0, 98000.0]),
        ColumnSchema(name="compa_ratio", dtype="numeric", unique_count=85, sample_values=[0.96, 1.04]),
        ColumnSchema(name="performance_rating", dtype="numeric", unique_count=5, sample_values=[3, 4, 5]),
        ColumnSchema(name="overtime", dtype="categorical", unique_count=2, sample_values=["Yes", "No"]),
        ColumnSchema(name="job_satisfaction", dtype="numeric", unique_count=4, sample_values=[2, 4]),
        ColumnSchema(name="gender", dtype="categorical", unique_count=2, sample_values=["Female", "Male"]),
        ColumnSchema(name="ssn", dtype="identifier", unique_count=400, sample_values=["123-45-6789"]),
        ColumnSchema(name="over_18", dtype="categorical", unique_count=1, sample_values=["Y"]),
        ColumnSchema(name="attrition", dtype="categorical", unique_count=2, sample_values=["No", "Yes", "No"]),
    ]
    if include_leakage:
        cols.extend(
            [
                ColumnSchema(
                    name="termination_date",
                    dtype="datetime",
                    null_ratio=0.84,
                    unique_count=30,
                    sample_values=[None, "2025-04-15"],
                ),
                ColumnSchema(
                    name="exit_interview_score",
                    dtype="numeric",
                    null_ratio=0.84,
                    unique_count=5,
                    sample_values=[None, 2.1],
                ),
                ColumnSchema(
                    name="termination_reason",
                    dtype="categorical",
                    null_ratio=0.84,
                    unique_count=4,
                    sample_values=[None, "Better Compensation"],
                ),
                ColumnSchema(
                    name="severance_amount",
                    dtype="numeric",
                    null_ratio=0.90,
                    unique_count=12,
                    sample_values=[0.0, 15000.0],
                ),
            ]
        )
    return DatasetProfile(
        dataset_name="ibm_hr_employee_attrition_survival_panel",
        row_count=400,
        column_count=len(cols),
        columns=cols,
    )


def _build_pay_equity_profile() -> DatasetProfile:
    cols = [
        ColumnSchema(name="employee_id", dtype="identifier", unique_count=500, sample_values=["E101", "E102"]),
        ColumnSchema(name="job_family", dtype="categorical", unique_count=8, sample_values=["SWE", "Product"]),
        ColumnSchema(name="job_level", dtype="categorical", unique_count=6, sample_values=["IC3", "IC4", "IC5"]),
        ColumnSchema(name="pay_grade", dtype="categorical", unique_count=6, sample_values=["G7", "G8"]),
        ColumnSchema(name="pay_band", dtype="categorical", unique_count=6, sample_values=["Band_B", "Band_C"]),
        ColumnSchema(name="base_pay", dtype="numeric", unique_count=350, sample_values=[145000.0, 162000.0]),
        ColumnSchema(name="total_comp", dtype="numeric", unique_count=410, sample_values=[185000.0, 210000.0]),
        ColumnSchema(name="compa_ratio", dtype="numeric", unique_count=90, sample_values=[0.91, 1.08]),
        ColumnSchema(name="merit_increase", dtype="numeric", unique_count=40, sample_values=[0.035, 0.05]),
        ColumnSchema(name="bonus", dtype="numeric", unique_count=180, sample_values=[15000.0, 22000.0]),
        ColumnSchema(name="equity_grant", dtype="numeric", unique_count=120, sample_values=[25000.0, 40000.0]),
        ColumnSchema(name="gender", dtype="categorical", unique_count=2, sample_values=["Female", "Male"]),
        ColumnSchema(name="ethnicity", dtype="categorical", unique_count=5, sample_values=["Asian", "Hispanic"]),
    ]
    return DatasetProfile(
        dataset_name="annual_compensation_pay_equity_audit",
        row_count=500,
        column_count=len(cols),
        columns=cols,
    )


def _build_recruiting_productivity_profile() -> DatasetProfile:
    cols = [
        ColumnSchema(name="requisition_id", dtype="identifier", unique_count=120, sample_values=["REQ-1", "REQ-2"]),
        ColumnSchema(name="candidate_id", dtype="identifier", unique_count=1500, sample_values=["CAND-1", "CAND-2"]),
        ColumnSchema(name="time_to_fill", dtype="numeric", unique_count=65, sample_values=[34, 48, 21]),
        ColumnSchema(name="time_to_hire", dtype="numeric", unique_count=50, sample_values=[22, 31, 14]),
        ColumnSchema(name="offer_accepted", dtype="categorical", unique_count=2, sample_values=["Yes", "No"]),
        ColumnSchema(name="absence_spells", dtype="numeric", unique_count=8, sample_values=[0, 3, 6]),
        ColumnSchema(name="sick_days", dtype="numeric", unique_count=15, sample_values=[0, 4, 11]),
        ColumnSchema(name="bradford_score", dtype="numeric", unique_count=40, sample_values=[0, 36, 396]),
        ColumnSchema(name="span_of_control", dtype="numeric", unique_count=18, sample_values=[6, 8, 17]),
    ]
    return DatasetProfile(
        dataset_name="talent_acquisition_recruiting_and_bradford_absenteeism",
        row_count=1500,
        column_count=len(cols),
        columns=cols,
    )


def test_detect_affinity_and_sub_domains() -> None:
    harness = HRHarness()

    attrition_profile = _build_attrition_profile()
    attrition_score = harness.detect_affinity(attrition_profile)
    assert attrition_score >= 0.80
    assert harness.detect_sub_domain(attrition_profile) == "attrition_retention_and_survival"

    pay_profile = _build_pay_equity_profile()
    pay_score = harness.detect_affinity(pay_profile)
    assert pay_score >= 0.80
    assert harness.detect_sub_domain(pay_profile) == "compensation_pay_equity_and_rewards"

    recruiting_profile = _build_recruiting_productivity_profile()
    recruiting_score = harness.detect_affinity(recruiting_profile)
    assert recruiting_score >= 0.75
    assert harness.detect_sub_domain(recruiting_profile) == "talent_acquisition_and_workforce_productivity"

    # Non-HR accounting general ledger dataset should score very low
    gl_profile = DatasetProfile(
        dataset_name="sap_general_ledger_journal_entries",
        row_count=100,
        column_count=5,
        columns=[
            ColumnSchema(name="journal_id", dtype="identifier"),
            ColumnSchema(name="gl_account", dtype="categorical"),
            ColumnSchema(name="debit_amount", dtype="numeric"),
            ColumnSchema(name="credit_amount", dtype="numeric"),
            ColumnSchema(name="posting_date", dtype="datetime"),
        ],
    )
    assert harness.detect_affinity(gl_profile) < 0.25


def test_field_guidance_quarantines_post_termination_leakage_pii_and_protected_attributes() -> None:
    harness = HRHarness()
    profile = _build_attrition_profile(include_leakage=True)

    critical, ignore = harness.get_field_guidance(profile)
    assert len(critical) >= 5
    assert len(ignore) >= 3

    critical_matched = {col for fg in critical for col in fg.matched_columns}
    ignore_matched = {col for fg in ignore for col in fg.matched_columns}

    # Core HR predictors must be in what_is_critical
    assert "years_at_company" in critical_matched
    assert "years_in_current_role" in critical_matched
    assert "base_pay" in critical_matched
    assert "compa_ratio" in critical_matched
    assert "performance_rating" in critical_matched
    assert "attrition" in critical_matched
    assert "employee_id" in critical_matched
    assert "manager_id" in critical_matched

    # Post-termination leakage, direct SSN, and constant Over18 must be in what_to_ignore and NOT in what_is_critical
    for leaked in (
        "termination_date",
        "exit_interview_score",
        "termination_reason",
        "severance_amount",
        "ssn",
        "over_18",
    ):
        assert leaked in ignore_matched
        assert leaked not in critical_matched

    # Protected attribute `gender` must also be flagged in what_to_ignore for direct model input prohibition
    assert "gender" in ignore_matched


def test_quality_gates_detect_all_six_hr_domain_violations() -> None:
    harness = HRHarness()
    profile = _build_attrition_profile(include_leakage=True)
    profile.columns.append(ColumnSchema(name="promoted", dtype="numeric", unique_count=2, sample_values=[0, 1]))

    # Construct sample rows that trigger all 6 HR quality gates:
    # 1. Post-termination leakage columns in profile (HR-GATE-01)
    # 2. Protected attribute gender + EEOC <80% disparate impact on `promoted` (HR-GATE-02)
    # 3. Right-censored active employees (`attrition="No"`) paired with `years_at_company` (HR-GATE-03)
    # 4. Negative base_pay and out-of-bounds compa_ratio=0.15 / 4.20 (HR-GATE-04)
    # 5. Micro-department `Legal` with only 2 employees (< 5 k-anonymity) (HR-GATE-05)
    # 6. Self-reporting `E001 -> E001` and cycle `E002 -> E003 -> E002` (HR-GATE-06)
    sample_rows = [
        {
            "employee_id": "E001",
            "manager_id": "E001",  # Self-reporting loop!
            "department": "Legal",  # Small cell (2 employees)
            "years_at_company": 3.0,
            "base_pay": -5000.0,  # Negative salary anomaly!
            "compa_ratio": 0.15,  # Out-of-bounds compa-ratio (< 0.30)!
            "gender": "Female",
            "promoted": 0,
            "attrition": "No",
        },
        {
            "employee_id": "E002",
            "manager_id": "E003",  # Cycle E002 -> E003 -> E002!
            "department": "Legal",
            "years_at_company": 4.0,
            "base_pay": 110000.0,
            "compa_ratio": 4.20,  # Out-of-bounds compa-ratio (> 3.00)!
            "gender": "Female",
            "promoted": 0,
            "attrition": "No",
        },
        {
            "employee_id": "E003",
            "manager_id": "E002",
            "department": "Engineering",
            "years_at_company": 5.0,
            "base_pay": 130000.0,
            "compa_ratio": 1.00,
            "gender": "Female",
            "promoted": 0,
            "attrition": "Yes",
        },
        {
            "employee_id": "E004",
            "manager_id": "M010",
            "department": "Engineering",
            "years_at_company": 2.0,
            "base_pay": 125000.0,
            "compa_ratio": 0.98,
            "gender": "Male",
            "promoted": 1,
            "attrition": "No",
        },
        {
            "employee_id": "E005",
            "manager_id": "M010",
            "department": "Engineering",
            "years_at_company": 6.0,
            "base_pay": 140000.0,
            "compa_ratio": 1.05,
            "gender": "Male",
            "promoted": 1,
            "attrition": "No",
        },
        {
            "employee_id": "E006",
            "manager_id": "M010",
            "department": "Engineering",
            "years_at_company": 3.5,
            "base_pay": 135000.0,
            "compa_ratio": 1.02,
            "gender": "Male",
            "promoted": 1,
            "attrition": "No",
        },
        {
            "employee_id": "E007",
            "manager_id": "M010",
            "department": "Engineering",
            "years_at_company": 4.5,
            "base_pay": 138000.0,
            "compa_ratio": 1.03,
            "gender": "Male",
            "promoted": 1,
            "attrition": "No",
        },
    ]

    results = {r.gate_id: r for r in harness.evaluate_quality_gates(profile, sample_rows=sample_rows)}

    # HR-GATE-01: Post-Termination Target Leakage blocker
    assert results["HR-GATE-01"].passed is False
    assert results["HR-GATE-01"].severity == "blocker"
    assert set(results["HR-GATE-01"].affected_columns) >= {
        "termination_date",
        "exit_interview_score",
        "termination_reason",
        "severance_amount",
    }

    # HR-GATE-02: Protected Attribute & EEOC Four-Fifths (80%) Disparate Impact gate
    assert results["HR-GATE-02"].passed is False
    assert "gender" in results["HR-GATE-02"].affected_columns
    assert "Disparate Impact Ratio" in results["HR-GATE-02"].details

    # HR-GATE-03: Right-Censored Tenure Survival Bias warning
    assert results["HR-GATE-03"].passed is False
    assert "years_at_company" in results["HR-GATE-03"].affected_columns
    assert "right-censored" in results["HR-GATE-03"].details.lower()

    # HR-GATE-04: Compensation Outliers & Negative/Zero Salary or Compa-Ratio blocker
    assert results["HR-GATE-04"].passed is False
    assert results["HR-GATE-04"].severity == "blocker"
    assert set(results["HR-GATE-04"].affected_columns) == {"base_pay", "compa_ratio"}

    # HR-GATE-05: Small-Cell Anonymity / k-Anonymity (< 5 employees) warning
    assert results["HR-GATE-05"].passed is False
    assert "department" in results["HR-GATE-05"].affected_columns
    assert "Legal" in results["HR-GATE-05"].details

    # HR-GATE-06: Span-of-Control / Organizational Hierarchy cycle check blocker
    assert results["HR-GATE-06"].passed is False
    assert results["HR-GATE-06"].severity == "blocker"
    assert set(results["HR-GATE-06"].affected_columns) == {"employee_id", "manager_id"}


def test_build_harness_payload_and_competition_insights() -> None:
    harness = HRHarness()
    profile = _build_pay_equity_profile()
    payload = harness.build_harness_payload(profile)

    assert payload.industry == IndustryType.HR
    assert payload.sub_domain == "compensation_pay_equity_and_rewards"
    assert len(payload.analysis_angles) == 6
    # Static catalog declares 7 gates (HR-GATE-07 funnel-timestamp monotonicity included);
    # it evaluates to PASSED / not-applicable when no multi-stage funnel schema exists.
    assert len(payload.quality_gates) == 7
    assert len(payload.competition_insights) == 4
    assert len(payload.step_by_step_workflow) >= 5

    # Oaxaca-Blinder / Mincer should be prioritized first for compensation_pay_equity_and_rewards
    assert "Oaxaca-Blinder" in payload.competition_insights[0].source_competition_or_benchmark
    all_sources = " ".join(c.source_competition_or_benchmark for c in payload.competition_insights)
    assert "Cox Proportional Hazards" in all_sources
    assert "Bradford Factor" in all_sources

    prompt = payload.system_prompt_directive
    assert "HR (compensation_pay_equity_and_rewards)" in prompt
    assert "What Is Critical" in prompt
    assert "What To Ignore or Drop" in prompt
    assert "HR-GATE-01" in prompt


def test_fastapi_endpoints() -> None:
    # 1. GET /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "healthy"
    assert health_data["industry"] == "hr"
    assert set(health_data["sub_domains"]) == set(SUB_DOMAINS)

    # 2. GET /playbooks
    pb_resp = client.get("/playbooks")
    assert pb_resp.status_code == 200
    pb_data = pb_resp.json()
    assert len(pb_data["playbooks"]) == 3
    assert len(pb_data["analysis_angles"]) == 6
    assert len(pb_data["quality_gates"]) == 7

    pb_filtered = client.get("/playbooks", params={"sub_domain": "attrition_retention_and_survival"})
    assert pb_filtered.status_code == 200
    assert list(pb_filtered.json()["playbooks"].keys()) == ["attrition_retention_and_survival"]

    pb_invalid = client.get("/playbooks", params={"sub_domain": "unknown_hr_domain"})
    assert pb_invalid.status_code == 404

    # 3. POST /detect-affinity
    profile = _build_attrition_profile()
    aff_resp = client.post("/detect-affinity", json=profile.model_dump())
    assert aff_resp.status_code == 200
    aff_data = aff_resp.json()
    assert aff_data["industry"] == "hr"
    assert aff_data["affinity_score"] >= 0.80
    assert aff_data["sub_domain"] == "attrition_retention_and_survival"

    # 4. POST /analyze-profile with clean raw rows
    raw_rows = [
        {
            "employee_id": f"E{i:03d}",
            "manager_id": "M001",
            "department": "Engineering",
            "job_level": "L4",
            "years_at_company": 3.0 + (i * 0.5),
            "years_in_current_role": 1.5,
            "base_pay": 135000.0 + (i * 2000.0),
            "compa_ratio": 1.01,
            "performance_rating": 4,
            "attrition": "No" if i % 3 != 0 else "Yes",
        }
        for i in range(1, 8)
    ]
    profiled = profile_tabular_data(
        "clean_hr_workforce_sample",
        raw_rows,
        metadata={"right_censoring_handled": True, "protected_attributes_quarantined": True},
    )
    analyze_resp = client.post(
        "/analyze-profile",
        json={"profile": profiled.model_dump(), "sample_rows": raw_rows},
    )
    assert analyze_resp.status_code == 200
    payload_dict = analyze_resp.json()
    assert payload_dict["industry"] == "hr"
    assert payload_dict["sub_domain"] == "attrition_retention_and_survival"
    assert all(g["passed"] is True for g in payload_dict["gate_results"])
