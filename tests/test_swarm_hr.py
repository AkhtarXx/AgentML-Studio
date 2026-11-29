"""Swarm SOTA Benchmark Suite (hr-agent): 17 rich HR / People Analytics datasets.

15 Round-1 datasets + 2 Round-3 capability datasets (ats_funnel_timestamps for
HR-GATE-07 funnel monotonicity, manager_calibration_leniency for empirical-Bayes
manager rater z-scores), each modeled on a famous HR data source (Kaggle IBM
HR Attrition - a FICTIONAL/synthetic dataset, accuracy on it proves detection,
not real-world attrition performance - UCI Absenteeism at Work, EEOC Four-Fifths
applicant-flow audits, Radford/Mercer compensation benchmarks, VMS gig-contractor
rosters, ...), carrying 8-14 realistic columns over 8-20 rows, and injecting a
rotated real-world flaw (post-termination leakage, protected attributes fed to
models, right-censoring, duplicate panel IDs, rater bias, impossible tenure
values, target alias leakage, tiny protected-group cells, reversed funnel
timestamps, ...).

Ground truth asserts BEHAVIOR, not just routing: the orchestrator must route to HR,
detect the correct sub-domain, and the harness must actually FLAG the injected flaw via
failed quality gates, `what_to_ignore` matched columns, or `real_data_findings`.

Round-3 additions (tests named test_r1_* / test_r2_* / test_r4_* and the R3 dataset):
- R1: EEOC DIR significance via pure-Python Fisher's exact (math.comb) + two-proportion
  z (n >= 30); critical only when DIR < 0.80 AND p <= 0.05.
- R2: HR-GATE-07 applicant-funnel timestamp monotonicity (declared static-catalog blocker;
  evaluates to a clean PASSED / not-applicable when the schema lacks >= 2 stage date columns).
- R3: per-manager empirical-Bayes rater z-scores (shrinkage n/(n+k), |z| >= 1.96) plus
  central-tendency detection.
- R4: NYC LL144 AEDT audit pack with intersectional sex x race impact ratios,
  per-category counts/rates and unknown-category tallies.
- R5: pay-equity depth (median gap, quartile bands, stratified ln-pay gaps, EU
  2023/970 5% trigger, OFCCP tainted-control warning), plus the Round-5 real-data
  fixes: resolved-outcome consumption so the 'Hit target' KPI never hijacks HR
  engines (P0-4), Bradford Factor day-units conversion, a tiered outcome
  class-imbalance ladder (critical <5% / warning <15% / info 15-25%), and
  '?','NA' sentinel strings treated as missing by every HR scan.

Round-7 additions (P1.10 conventions hardening; tests named test_r7_*):
- R7: DIR/AEDT emissions carry the EEOC UGESP screening-convention label
  ("not a legal finding; jurisdiction matters"), LL144 is framed as an
  independent-audit requirement with NO pass/fail ratio (18/391 employers
  posted audits), EU AI Act Annex III employment date is 2027-12-02 (never
  "Aug 2026"), IBM HR is flagged FICTIONAL/synthetic, HR-GATE-02 reports
  counts + Fisher p with the ratio (never a bare ratio), and a missing
  protected attribute emits a "fairness CANNOT be tested" blind-spot note.
"""

from __future__ import annotations

import json
from typing import Any, Callable

import pytest

from libs.harness_core.models import (
    AgentHarnessPayload,
    ColumnSchema,
    DatasetProfile,
    DomainFinding,
    IndustryType,
)
from libs.harness_core.profiler import profile_tabular_data
from services.hr_harness.harness import HRHarness
from services.hr_harness.playbooks import HR_PLAYBOOKS
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)

ATTRITION = "attrition_retention_and_survival"
COMPENSATION = "compensation_pay_equity_and_rewards"
TALENT = "talent_acquisition_and_workforce_productivity"


def _spec(
    name: str,
    modeled_after: str,
    expected_sub_domain: str,
    flaw_injected: str,
    flaw_tags: tuple[str, ...],
    expected_detection: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "name": name,
        "modeled_after": modeled_after,
        "expected_sub_domain": expected_sub_domain,
        "flaw_injected": flaw_injected,
        "flaw_tags": flaw_tags,
        "expected_detection": expected_detection,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 1) ibm_hr_attrition - Kaggle "IBM HR Analytics Employee Attrition & Performance"
#    Flaw: protected Age/Gender as direct features + right-censored active employees.
# ---------------------------------------------------------------------------
_ibm_rows: list[dict[str, Any]] = [
    {"EmployeeNumber": 101, "Age": 49, "Attrition": "No", "BusinessTravel": "Travel_Rarely", "Department": "Research & Development", "DistanceFromHome": 8, "JobLevel": 3, "JobSatisfaction": 4, "MonthlyIncome": "$11,250.00", "OverTime": "No", "TotalWorkingYears": 24, "YearsAtCompany": 10, "Gender": "Male"},
    {"EmployeeNumber": 102, "Age": 34, "Attrition": "Yes", "BusinessTravel": "Travel_Frequently", "Department": "Sales", "DistanceFromHome": 18, "JobLevel": 2, "JobSatisfaction": 2, "MonthlyIncome": "$5,480.00", "OverTime": "Yes", "TotalWorkingYears": 9, "YearsAtCompany": 4, "Gender": "Female"},
    {"EmployeeNumber": 103, "Age": 36, "Attrition": "Yes", "BusinessTravel": "Travel_Rarely", "Department": "Research & Development", "DistanceFromHome": 3, "JobLevel": 2, "JobSatisfaction": 3, "MonthlyIncome": "$6,120.00", "OverTime": "Yes", "TotalWorkingYears": 10, "YearsAtCompany": 5, "Gender": "Male"},
    {"EmployeeNumber": 104, "Age": 41, "Attrition": "No", "BusinessTravel": "Non-Travel", "Department": "Research & Development", "DistanceFromHome": 2, "JobLevel": 4, "JobSatisfaction": 4, "MonthlyIncome": "$14,760.00", "OverTime": "No", "TotalWorkingYears": 18, "YearsAtCompany": 9, "Gender": "Male"},
    {"EmployeeNumber": 105, "Age": 29, "Attrition": "Yes", "BusinessTravel": "Travel_Frequently", "Department": "Sales", "DistanceFromHome": 25, "JobLevel": 1, "JobSatisfaction": 1, "MonthlyIncome": "$2,910.00", "OverTime": "Yes", "TotalWorkingYears": 4, "YearsAtCompany": 2, "Gender": "Female"},
    {"EmployeeNumber": 106, "Age": 45, "Attrition": "No", "BusinessTravel": "Travel_Rarely", "Department": "Human Resources", "DistanceFromHome": 6, "JobLevel": 3, "JobSatisfaction": 4, "MonthlyIncome": "$9,870.00", "OverTime": "No", "TotalWorkingYears": 21, "YearsAtCompany": 11, "Gender": "Female"},
    {"EmployeeNumber": 107, "Age": 33, "Attrition": "No", "BusinessTravel": "Travel_Rarely", "Department": "Research & Development", "DistanceFromHome": 11, "JobLevel": 2, "JobSatisfaction": 3, "MonthlyIncome": "$6,840.00", "OverTime": "No", "TotalWorkingYears": 8, "YearsAtCompany": 6, "Gender": "Male"},
    {"EmployeeNumber": 108, "Age": 27, "Attrition": "Yes", "BusinessTravel": "Travel_Frequently", "Department": "Sales", "DistanceFromHome": 14, "JobLevel": 1, "JobSatisfaction": 2, "MonthlyIncome": "$3,240.00", "OverTime": "Yes", "TotalWorkingYears": 3, "YearsAtCompany": 1, "Gender": "Male"},
    {"EmployeeNumber": 109, "Age": 52, "Attrition": "No", "BusinessTravel": "Non-Travel", "Department": "Research & Development", "DistanceFromHome": 5, "JobLevel": 5, "JobSatisfaction": 5, "MonthlyIncome": "$19,230.00", "OverTime": "No", "TotalWorkingYears": 28, "YearsAtCompany": 14, "Gender": "Male"},
    {"EmployeeNumber": 110, "Age": 31, "Attrition": "No", "BusinessTravel": "Travel_Rarely", "Department": "Human Resources", "DistanceFromHome": 9, "JobLevel": 2, "JobSatisfaction": 3, "MonthlyIncome": "$5,790.00", "OverTime": "No", "TotalWorkingYears": 7, "YearsAtCompany": 4, "Gender": "Female"},
    {"EmployeeNumber": 111, "Age": 38, "Attrition": "Yes", "BusinessTravel": "Travel_Frequently", "Department": "Sales", "DistanceFromHome": 21, "JobLevel": 3, "JobSatisfaction": 1, "MonthlyIncome": "$8,430.00", "OverTime": "Yes", "TotalWorkingYears": 15, "YearsAtCompany": 7, "Gender": "Male"},
    {"EmployeeNumber": 112, "Age": 44, "Attrition": "No", "BusinessTravel": "Travel_Rarely", "Department": "Research & Development", "DistanceFromHome": 4, "JobLevel": 4, "JobSatisfaction": 4, "MonthlyIncome": "$13,690.00", "OverTime": "No", "TotalWorkingYears": 20, "YearsAtCompany": 8, "Gender": "Female"},
]

# ---------------------------------------------------------------------------
# 2) employee_turnover_survival - employee tenure survival benchmark panels
#    Flaw: 8/12 employees still active -> right-censored tenure treated as completed.
# ---------------------------------------------------------------------------
_turnover_rows: list[dict[str, Any]] = [
    {"employee_id": "EMP-001", "hire_date": "2019-03-11", "department": "Engineering", "job_level": "L3", "manager_id": "MGR-01", "monthly_income": "$8,200.00", "tenure_years": 6.8, "turnover": 1, "engagement_score": 2.4, "overtime": "Yes", "years_since_last_promotion": 4.5},
    {"employee_id": "EMP-002", "hire_date": "2020-07-01", "department": "Engineering", "job_level": "L4", "manager_id": "MGR-01", "monthly_income": "$11,400.00", "tenure_years": 5.4, "turnover": 0, "engagement_score": 4.1, "overtime": "No", "years_since_last_promotion": 1.0},
    {"employee_id": "EMP-003", "hire_date": "2021-01-18", "department": "Sales", "job_level": "L2", "manager_id": "MGR-02", "monthly_income": "$6,100.00", "tenure_years": 4.9, "turnover": 1, "engagement_score": 2.8, "overtime": "Yes", "years_since_last_promotion": 3.2},
    {"employee_id": "EMP-004", "hire_date": "2018-11-05", "department": "Engineering", "job_level": "L5", "manager_id": "MGR-02", "monthly_income": "$15,800.00", "tenure_years": 7.1, "turnover": 0, "engagement_score": 4.5, "overtime": "No", "years_since_last_promotion": 0.8},
    {"employee_id": "EMP-005", "hire_date": "2022-05-30", "department": "Marketing", "job_level": "L2", "manager_id": "MGR-03", "monthly_income": "$5,900.00", "tenure_years": 3.5, "turnover": 0, "engagement_score": 3.9, "overtime": "No", "years_since_last_promotion": 1.4},
    {"employee_id": "EMP-006", "hire_date": "2017-09-12", "department": "Sales", "job_level": "L4", "manager_id": "MGR-03", "monthly_income": "$12,700.00", "tenure_years": 8.2, "turnover": 0, "engagement_score": 4.2, "overtime": "No", "years_since_last_promotion": 2.0},
    {"employee_id": "EMP-007", "hire_date": "2023-02-14", "department": "Engineering", "job_level": "L2", "manager_id": "MGR-01", "monthly_income": "$5,300.00", "tenure_years": 2.8, "turnover": 1, "engagement_score": 2.1, "overtime": "Yes", "years_since_last_promotion": 2.8},
    {"employee_id": "EMP-008", "hire_date": "2024-06-03", "department": "Marketing", "job_level": "L3", "manager_id": "MGR-02", "monthly_income": "$7,800.00", "tenure_years": 1.4, "turnover": 0, "engagement_score": 3.6, "overtime": "No", "years_since_last_promotion": 0.5},
    {"employee_id": "EMP-009", "hire_date": "2016-04-25", "department": "Engineering", "job_level": "L6", "manager_id": "MGR-04", "monthly_income": "$19,600.00", "tenure_years": 9.6, "turnover": 0, "engagement_score": 4.7, "overtime": "No", "years_since_last_promotion": 1.1},
    {"employee_id": "EMP-010", "hire_date": "2022-09-19", "department": "Sales", "job_level": "L3", "manager_id": "MGR-04", "monthly_income": "$9,100.00", "tenure_years": 3.1, "turnover": 1, "engagement_score": 2.6, "overtime": "Yes", "years_since_last_promotion": 2.2},
    {"employee_id": "EMP-011", "hire_date": "2021-06-07", "department": "Marketing", "job_level": "L4", "manager_id": "MGR-03", "monthly_income": "$10,300.00", "tenure_years": 4.4, "turnover": 0, "engagement_score": 4.0, "overtime": "No", "years_since_last_promotion": 1.7},
    {"employee_id": "EMP-012", "hire_date": "2023-08-21", "department": "Engineering", "job_level": "L2", "manager_id": "MGR-01", "monthly_income": "$5,600.00", "tenure_years": 2.2, "turnover": 0, "engagement_score": 3.4, "overtime": "No", "years_since_last_promotion": 0.9},
]

# ---------------------------------------------------------------------------
# 3) pay_equity_compa_ratio - annual pay equity audit (Compa-Ratio / Oaxaca-Blinder)
#    Flaw: negative base_salary (-45000) + gender present for direct-model misuse.
# ---------------------------------------------------------------------------
_pay_equity_rows: list[dict[str, Any]] = [
    {"employee_id": "PE-001", "gender": "Female", "job_family": "Software Engineering", "job_level": "IC3", "location": "SF Bay Area", "base_salary": "$142,000", "band_midpoint": "$155,000", "compa_ratio": 0.916, "merit_increase_pct": "3.2%", "performance_rating": 4, "tenure_years": 3.2},
    {"employee_id": "PE-002", "gender": "Female", "job_family": "Software Engineering", "job_level": "IC3", "location": "SF Bay Area", "base_salary": "$138,500", "band_midpoint": "$155,000", "compa_ratio": 0.894, "merit_increase_pct": "2.8%", "performance_rating": 5, "tenure_years": 2.8},
    {"employee_id": "PE-003", "gender": "Male", "job_family": "Software Engineering", "job_level": "IC3", "location": "SF Bay Area", "base_salary": "$171,200", "band_midpoint": "$155,000", "compa_ratio": 1.104, "merit_increase_pct": "6.1%", "performance_rating": 4, "tenure_years": 3.0},
    {"employee_id": "PE-004", "gender": "Male", "job_family": "Software Engineering", "job_level": "IC3", "location": "SF Bay Area", "base_salary": "$166,400", "band_midpoint": "$155,000", "compa_ratio": 1.074, "merit_increase_pct": "5.4%", "performance_rating": 3, "tenure_years": 2.5},
    {"employee_id": "PE-005", "gender": "Female", "job_family": "Product Management", "job_level": "IC4", "location": "Austin", "base_salary": "$158,000", "band_midpoint": "$162,000", "compa_ratio": 0.975, "merit_increase_pct": "3.5%", "performance_rating": 4, "tenure_years": 4.1},
    {"employee_id": "PE-006", "gender": "Male", "job_family": "Product Management", "job_level": "IC4", "location": "Austin", "base_salary": "$189,300", "band_midpoint": "$162,000", "compa_ratio": 1.169, "merit_increase_pct": "6.8%", "performance_rating": 4, "tenure_years": 3.9},
    {"employee_id": "PE-007", "gender": "Female", "job_family": "Data Science", "job_level": "IC4", "location": "New York", "base_salary": "$176,800", "band_midpoint": "$170,000", "compa_ratio": 1.040, "merit_increase_pct": "4.0%", "performance_rating": 5, "tenure_years": 5.0},
    {"employee_id": "PE-008", "gender": "Male", "job_family": "Data Science", "job_level": "IC4", "location": "New York", "base_salary": "$183,600", "band_midpoint": "$170,000", "compa_ratio": 1.080, "merit_increase_pct": "5.1%", "performance_rating": 4, "tenure_years": 4.4},
    {"employee_id": "PE-009", "gender": "Female", "job_family": "Sales", "job_level": "IC3", "location": "Chicago", "base_salary": "-45000", "band_midpoint": "$125,000", "compa_ratio": -0.36, "merit_increase_pct": "0.0%", "performance_rating": 3, "tenure_years": 1.9},
    {"employee_id": "PE-010", "gender": "Male", "job_family": "Sales", "job_level": "IC3", "location": "Chicago", "base_salary": "$131,000", "band_midpoint": "$125,000", "compa_ratio": 1.048, "merit_increase_pct": "4.4%", "performance_rating": 3, "tenure_years": 2.2},
    {"employee_id": "PE-011", "gender": "Female", "job_family": "Data Science", "job_level": "IC3", "location": "New York", "base_salary": "$151,200", "band_midpoint": "$148,000", "compa_ratio": 1.022, "merit_increase_pct": "3.9%", "performance_rating": 4, "tenure_years": 3.5},
    {"employee_id": "PE-012", "gender": "Male", "job_family": "Sales", "job_level": "IC4", "location": "Chicago", "base_salary": "$172,400", "band_midpoint": "$158,000", "compa_ratio": 1.091, "merit_increase_pct": "5.8%", "performance_rating": 4, "tenure_years": 4.8},
]

# ---------------------------------------------------------------------------
# 4) resume_screening_applications - ATS resume screening + hiring funnel
#    Flaw: gender/race fed to the screener + EEOC DIR violation on `hired`.
# ---------------------------------------------------------------------------
_resume_rows: list[dict[str, Any]] = [
    {"application_id": "APP-501", "candidate_id": "CAND-701", "requisition_id": "REQ-441", "gender": "Female", "race": "Black", "years_experience": 7, "education_level": "Bachelor's", "resume_score": 82, "interview_passed": 1, "hired": 1, "applied_date": "2025-02-03"},
    {"application_id": "APP-502", "candidate_id": "CAND-702", "requisition_id": "REQ-441", "gender": "Female", "race": "Black", "years_experience": 5, "education_level": "Bachelor's", "resume_score": 74, "interview_passed": 0, "hired": 0, "applied_date": "2025-02-04"},
    {"application_id": "APP-503", "candidate_id": "CAND-703", "requisition_id": "REQ-441", "gender": "Female", "race": "Hispanic", "years_experience": 6, "education_level": "Master's", "resume_score": 79, "interview_passed": 0, "hired": 0, "applied_date": "2025-02-06"},
    {"application_id": "APP-504", "candidate_id": "CAND-704", "requisition_id": "REQ-441", "gender": "Female", "race": "White", "years_experience": 8, "education_level": "Bachelor's", "resume_score": 85, "interview_passed": 0, "hired": 0, "applied_date": "2025-02-10"},
    {"application_id": "APP-505", "candidate_id": "CAND-705", "requisition_id": "REQ-441", "gender": "Female", "race": "Asian", "years_experience": 4, "education_level": "Bachelor's", "resume_score": 68, "interview_passed": 0, "hired": 0, "applied_date": "2025-02-11"},
    {"application_id": "APP-506", "candidate_id": "CAND-706", "requisition_id": "REQ-441", "gender": "Female", "race": "Hispanic", "years_experience": 6, "education_level": "Master's", "resume_score": 77, "interview_passed": 0, "hired": 0, "applied_date": "2025-02-12"},
    {"application_id": "APP-507", "candidate_id": "CAND-707", "requisition_id": "REQ-442", "gender": "Male", "race": "White", "years_experience": 9, "education_level": "Master's", "resume_score": 91, "interview_passed": 1, "hired": 1, "applied_date": "2025-02-14"},
    {"application_id": "APP-508", "candidate_id": "CAND-708", "requisition_id": "REQ-442", "gender": "Male", "race": "White", "years_experience": 6, "education_level": "Bachelor's", "resume_score": 78, "interview_passed": 1, "hired": 1, "applied_date": "2025-02-17"},
    {"application_id": "APP-509", "candidate_id": "CAND-709", "requisition_id": "REQ-442", "gender": "Male", "race": "Asian", "years_experience": 7, "education_level": "Master's", "resume_score": 88, "interview_passed": 1, "hired": 1, "applied_date": "2025-02-18"},
    {"application_id": "APP-510", "candidate_id": "CAND-710", "requisition_id": "REQ-442", "gender": "Male", "race": "White", "years_experience": 5, "education_level": "Bachelor's", "resume_score": 72, "interview_passed": 1, "hired": 1, "applied_date": "2025-02-20"},
    {"application_id": "APP-511", "candidate_id": "CAND-711", "requisition_id": "REQ-442", "gender": "Male", "race": "Hispanic", "years_experience": 8, "education_level": "Bachelor's", "resume_score": 84, "interview_passed": 1, "hired": 1, "applied_date": "2025-02-21"},
    {"application_id": "APP-512", "candidate_id": "CAND-712", "requisition_id": "REQ-442", "gender": "Male", "race": "White", "years_experience": 4, "education_level": "Bachelor's", "resume_score": 66, "interview_passed": 0, "hired": 0, "applied_date": "2025-02-24"},
]

# ---------------------------------------------------------------------------
# 5) performance_ratings_rater_bias - talent review calibration export
#    Flaw: every rating a 5 (rater leniency) + duplicate employee_ids across
#    the 2024-H1/2024-H2 review cycles (panel that must be grouped, not split).
# ---------------------------------------------------------------------------
_perf_rows: list[dict[str, Any]] = []
_perf_meta = [
    # (emp, cycle, mgr, dept, job_level, years_at_company, years_in_role, potential, promoted)
    ("EMP-4101", "2024-H1", "MGR-21", "Data Platform", "IC3", 3.5, 2.0, 4, 0),
    ("EMP-4101", "2024-H2", "MGR-21", "Data Platform", "IC4", 4.0, 1.0, 5, 1),
    ("EMP-4102", "2024-H1", "MGR-21", "Data Platform", "IC3", 2.5, 2.5, 3, 0),
    ("EMP-4102", "2024-H2", "MGR-21", "Data Platform", "IC3", 3.0, 3.0, 3, 0),
    ("EMP-4103", "2024-H1", "MGR-22", "Data Platform", "IC4", 5.5, 1.5, 4, 0),
    ("EMP-4103", "2024-H2", "MGR-22", "Data Platform", "IC4", 6.0, 2.0, 5, 1),
    ("EMP-4104", "2024-H1", "MGR-22", "Growth Analytics", "IC2", 1.5, 1.5, 3, 0),
    ("EMP-4104", "2024-H2", "MGR-22", "Growth Analytics", "IC2", 2.0, 2.0, 3, 0),
    ("EMP-4105", "2024-H1", "MGR-23", "Growth Analytics", "IC3", 4.2, 1.2, 4, 0),
    ("EMP-4105", "2024-H2", "MGR-23", "Growth Analytics", "IC3", 4.7, 1.7, 4, 0),
    ("EMP-4106", "2024-H1", "MGR-23", "Growth Analytics", "IC4", 6.5, 1.0, 5, 1),
    ("EMP-4106", "2024-H2", "MGR-23", "Growth Analytics", "IC5", 7.0, 0.5, 5, 1),
]
for _eid, _cyc, _mgr, _dept, _jl, _yc, _yr, _pot, _pro in _perf_meta:
    _perf_rows.append(
        {
            "employee_id": _eid,
            "review_cycle": _cyc,
            "manager_id": _mgr,
            "department": _dept,
            "job_level": _jl,
            "performance_rating": 5,
            "potential_score": _pot,
            "calibrated_rating": 5,
            "promoted": _pro,
            "years_at_company": _yc,
            "years_in_current_role": _yr,
        }
    )

# ---------------------------------------------------------------------------
# 6) absenteeism_time_hours - UCI "Absenteeism at Work" (episode-level rows)
#    Flaw: repeated employee IDs (one row per absence episode) that naive
#    pipelines split randomly instead of grouping per employee.
# ---------------------------------------------------------------------------
_absenteeism_rows: list[dict[str, Any]] = [
    {"employee_id": 11, "reason_for_absence": 26, "month_of_absence": 3, "day_of_week": 2, "seasons": 2, "transportation_expense": 289, "distance_to_work": 13, "service_time": 13, "age": 33, "disciplinary_failure": 0, "social_drinker": 1, "social_smoker": 0, "body_mass_index": 25, "absenteeism_time_hours": 2},
    {"employee_id": 11, "reason_for_absence": 26, "month_of_absence": 7, "day_of_week": 4, "seasons": 3, "transportation_expense": 289, "distance_to_work": 13, "service_time": 13, "age": 33, "disciplinary_failure": 0, "social_drinker": 1, "social_smoker": 0, "body_mass_index": 25, "absenteeism_time_hours": 6},
    {"employee_id": 12, "reason_for_absence": 10, "month_of_absence": 2, "day_of_week": 3, "seasons": 1, "transportation_expense": 118, "distance_to_work": 5, "service_time": 8, "age": 40, "disciplinary_failure": 0, "social_drinker": 1, "social_smoker": 1, "body_mass_index": 31, "absenteeism_time_hours": 26},
    {"employee_id": 12, "reason_for_absence": 23, "month_of_absence": 5, "day_of_week": 1, "seasons": 2, "transportation_expense": 118, "distance_to_work": 5, "service_time": 8, "age": 40, "disciplinary_failure": 0, "social_drinker": 1, "social_smoker": 1, "body_mass_index": 31, "absenteeism_time_hours": 1},
    {"employee_id": 13, "reason_for_absence": 26, "month_of_absence": 4, "day_of_week": 5, "seasons": 2, "transportation_expense": 205, "distance_to_work": 10, "service_time": 10, "age": 37, "disciplinary_failure": 1, "social_drinker": 0, "social_smoker": 0, "body_mass_index": 22, "absenteeism_time_hours": 2},
    {"employee_id": 13, "reason_for_absence": 26, "month_of_absence": 6, "day_of_week": 3, "seasons": 2, "transportation_expense": 205, "distance_to_work": 10, "service_time": 10, "age": 37, "disciplinary_failure": 0, "social_drinker": 0, "social_smoker": 0, "body_mass_index": 22, "absenteeism_time_hours": 5},
    {"employee_id": 13, "reason_for_absence": 26, "month_of_absence": 8, "day_of_week": 2, "seasons": 3, "transportation_expense": 205, "distance_to_work": 10, "service_time": 10, "age": 37, "disciplinary_failure": 0, "social_drinker": 0, "social_smoker": 0, "body_mass_index": 22, "absenteeism_time_hours": 3},
    {"employee_id": 13, "reason_for_absence": 26, "month_of_absence": 10, "day_of_week": 5, "seasons": 4, "transportation_expense": 205, "distance_to_work": 10, "service_time": 10, "age": 37, "disciplinary_failure": 1, "social_drinker": 0, "social_smoker": 0, "body_mass_index": 22, "absenteeism_time_hours": 6},
    {"employee_id": 14, "reason_for_absence": 13, "month_of_absence": 3, "day_of_week": 1, "seasons": 1, "transportation_expense": 361, "distance_to_work": 17, "service_time": 18, "age": 39, "disciplinary_failure": 0, "social_drinker": 1, "social_smoker": 0, "body_mass_index": 34, "absenteeism_time_hours": 16},
    {"employee_id": 15, "reason_for_absence": 26, "month_of_absence": 9, "day_of_week": 4, "seasons": 3, "transportation_expense": 235, "distance_to_work": 12, "service_time": 11, "age": 35, "disciplinary_failure": 0, "social_drinker": 0, "social_smoker": 1, "body_mass_index": 21, "absenteeism_time_hours": 2},
    {"employee_id": 15, "reason_for_absence": 26, "month_of_absence": 11, "day_of_week": 2, "seasons": 4, "transportation_expense": 235, "distance_to_work": 12, "service_time": 11, "age": 35, "disciplinary_failure": 0, "social_drinker": 0, "social_smoker": 1, "body_mass_index": 21, "absenteeism_time_hours": 3},
    {"employee_id": 16, "reason_for_absence": 19, "month_of_absence": 6, "day_of_week": 3, "seasons": 2, "transportation_expense": 155, "distance_to_work": 7, "service_time": 9, "age": 31, "disciplinary_failure": 0, "social_drinker": 1, "social_smoker": 0, "body_mass_index": 20, "absenteeism_time_hours": 8},
]

# ---------------------------------------------------------------------------
# 7) engagement_survey_results - quarterly engagement / eNPS pulse
#    Flaw: tiny protected-group cells (n<5) + micro departments -> parity noise
#    and k-anonymity violations.
# ---------------------------------------------------------------------------
_engagement_rows: list[dict[str, Any]] = [
    {"response_id": "RESP-01", "survey_wave": "2025-Q2", "department": "Data Science", "tenure_years": 2.1, "engagement_score": 4.5, "enps_score": 60, "manager_id": "MGR-31", "ethnicity": "Asian", "gender": "Female", "work_life_balance": 4},
    {"response_id": "RESP-02", "survey_wave": "2025-Q2", "department": "Data Science", "tenure_years": 3.4, "engagement_score": 4.2, "enps_score": 45, "manager_id": "MGR-31", "ethnicity": "White", "gender": "Male", "work_life_balance": 4},
    {"response_id": "RESP-03", "survey_wave": "2025-Q2", "department": "Sales Ops", "tenure_years": 1.8, "engagement_score": 3.1, "enps_score": -20, "manager_id": "MGR-32", "ethnicity": "Hispanic", "gender": "Female", "work_life_balance": 2},
    {"response_id": "RESP-04", "survey_wave": "2025-Q2", "department": "Sales Ops", "tenure_years": 2.7, "engagement_score": 2.9, "enps_score": -35, "manager_id": "MGR-32", "ethnicity": "Black", "gender": "Male", "work_life_balance": 2},
    {"response_id": "RESP-05", "survey_wave": "2025-Q2", "department": "IT Support", "tenure_years": 4.2, "engagement_score": 3.8, "enps_score": 25, "manager_id": "MGR-33", "ethnicity": "White", "gender": "Female", "work_life_balance": 3},
    {"response_id": "RESP-06", "survey_wave": "2025-Q2", "department": "IT Support", "tenure_years": 3.0, "engagement_score": 4.0, "enps_score": 30, "manager_id": "MGR-33", "ethnicity": "Asian", "gender": "Male", "work_life_balance": 3},
    {"response_id": "RESP-07", "survey_wave": "2025-Q2", "department": "Recruiting", "tenure_years": 1.2, "engagement_score": 4.4, "enps_score": 55, "manager_id": "MGR-34", "ethnicity": "Black", "gender": "Female", "work_life_balance": 4},
    {"response_id": "RESP-08", "survey_wave": "2025-Q2", "department": "Recruiting", "tenure_years": 2.3, "engagement_score": 4.1, "enps_score": 40, "manager_id": "MGR-34", "ethnicity": "White", "gender": "Female", "work_life_balance": 4},
    {"response_id": "RESP-09", "survey_wave": "2025-Q2", "department": "Finance", "tenure_years": 5.1, "engagement_score": 3.6, "enps_score": 10, "manager_id": "MGR-35", "ethnicity": "Hispanic", "gender": "Male", "work_life_balance": 3},
    {"response_id": "RESP-10", "survey_wave": "2025-Q2", "department": "Finance", "tenure_years": 4.4, "engagement_score": 3.9, "enps_score": 20, "manager_id": "MGR-35", "ethnicity": "White", "gender": "Male", "work_life_balance": 3},
    {"response_id": "RESP-11", "survey_wave": "2025-Q2", "department": "Legal", "tenure_years": 2.9, "engagement_score": 4.3, "enps_score": 50, "manager_id": "MGR-36", "ethnicity": "Asian", "gender": "Female", "work_life_balance": 4},
    {"response_id": "RESP-12", "survey_wave": "2025-Q2", "department": "Legal", "tenure_years": 3.6, "engagement_score": 4.0, "enps_score": 35, "manager_id": "MGR-36", "ethnicity": "White", "gender": "Male", "work_life_balance": 4},
]

# ---------------------------------------------------------------------------
# 8) promotion_velocity - internal career progression / promotion equity panel
#    Flaw: impossible values (years_since_last_promotion > years_at_company) plus
#    protected age/gender present for promotion scoring.
# ---------------------------------------------------------------------------
_promotion_rows: list[dict[str, Any]] = [
    {"employee_id": "PV-601", "department": "Engineering", "job_level": "IC4", "gender": "Female", "age": 34, "years_at_company": 4.0, "years_in_current_role": 1.5, "years_since_last_promotion": 1.2, "promotions_last_3y": 1, "promoted": 1, "performance_rating": 4},
    {"employee_id": "PV-602", "department": "Engineering", "job_level": "IC4", "gender": "Female", "age": 31, "years_at_company": 3.0, "years_in_current_role": 2.8, "years_since_last_promotion": 9.0, "promotions_last_3y": 0, "promoted": 0, "performance_rating": 5},
    {"employee_id": "PV-603", "department": "Engineering", "job_level": "IC5", "gender": "Male", "age": 39, "years_at_company": 6.5, "years_in_current_role": 2.0, "years_since_last_promotion": 2.1, "promotions_last_3y": 1, "promoted": 1, "performance_rating": 4},
    {"employee_id": "PV-604", "department": "Engineering", "job_level": "IC4", "gender": "Male", "age": 36, "years_at_company": 2.5, "years_in_current_role": 2.5, "years_since_last_promotion": 2.5, "promotions_last_3y": 0, "promoted": 0, "performance_rating": 3},
    {"employee_id": "PV-605", "department": "Product", "job_level": "IC4", "gender": "Female", "age": 33, "years_at_company": 4.8, "years_in_current_role": 1.2, "years_since_last_promotion": 4.4, "promotions_last_3y": 0, "promoted": 0, "performance_rating": 5},
    {"employee_id": "PV-606", "department": "Product", "job_level": "IC5", "gender": "Male", "age": 42, "years_at_company": 7.2, "years_in_current_role": 1.8, "years_since_last_promotion": 1.5, "promotions_last_3y": 1, "promoted": 1, "performance_rating": 4},
    {"employee_id": "PV-607", "department": "Product", "job_level": "IC4", "gender": "Male", "age": 29, "years_at_company": 3.4, "years_in_current_role": 3.0, "years_since_last_promotion": 3.4, "promotions_last_3y": 0, "promoted": 0, "performance_rating": 3},
    {"employee_id": "PV-608", "department": "Design", "job_level": "IC4", "gender": "Female", "age": 37, "years_at_company": 5.0, "years_in_current_role": 2.2, "years_since_last_promotion": 12.0, "promotions_last_3y": 0, "promoted": 0, "performance_rating": 4},
    {"employee_id": "PV-609", "department": "Design", "job_level": "IC5", "gender": "Male", "age": 44, "years_at_company": 8.0, "years_in_current_role": 2.5, "years_since_last_promotion": 2.0, "promotions_last_3y": 1, "promoted": 1, "performance_rating": 5},
    {"employee_id": "PV-610", "department": "Design", "job_level": "IC4", "gender": "Female", "age": 30, "years_at_company": 2.8, "years_in_current_role": 1.0, "years_since_last_promotion": 1.0, "promotions_last_3y": 0, "promoted": 0, "performance_rating": 4},
    {"employee_id": "PV-611", "department": "Engineering", "job_level": "IC3", "gender": "Male", "age": 27, "years_at_company": 1.9, "years_in_current_role": 1.9, "years_since_last_promotion": 1.9, "promotions_last_3y": 0, "promoted": 0, "performance_rating": 4},
    {"employee_id": "PV-612", "department": "Product", "job_level": "IC3", "gender": "Female", "age": 26, "years_at_company": 1.4, "years_in_current_role": 1.4, "years_since_last_promotion": 1.4, "promotions_last_3y": 0, "promoted": 0, "performance_rating": 4},
]

# ---------------------------------------------------------------------------
# 9) layoff_rif_planning - Reduction-in-Force selection planning sheet
#    Flaw: age / age_group protected attributes in the RIF scoring frame with a
#    four-fifths adverse impact on rif_selected for the 45+ cohort (ADEA risk).
# ---------------------------------------------------------------------------
_rif_rows: list[dict[str, Any]] = [
    {"employee_id": "RIF-801", "department": "Customer Support", "job_level": "IC3", "age": 54, "age_group": "45+", "tenure_years": 11.2, "performance_rating": 4, "critical_role_flag": 0, "base_salary": "$84,000", "rif_selected": 1, "skills_scarcity_score": 22},
    {"employee_id": "RIF-802", "department": "Customer Support", "job_level": "IC2", "age": 51, "age_group": "45+", "tenure_years": 9.4, "performance_rating": 3, "critical_role_flag": 0, "base_salary": "$62,000", "rif_selected": 1, "skills_scarcity_score": 18},
    {"employee_id": "RIF-803", "department": "Customer Support", "job_level": "IC2", "age": 49, "age_group": "45+", "tenure_years": 12.8, "performance_rating": 3, "critical_role_flag": 0, "base_salary": "$66,500", "rif_selected": 1, "skills_scarcity_score": 20},
    {"employee_id": "RIF-804", "department": "Customer Support", "job_level": "IC3", "age": 47, "age_group": "45+", "tenure_years": 8.1, "performance_rating": 4, "critical_role_flag": 1, "base_salary": "$88,000", "rif_selected": 1, "skills_scarcity_score": 45},
    {"employee_id": "RIF-805", "department": "Customer Support", "job_level": "IC2", "age": 46, "age_group": "45+", "tenure_years": 6.9, "performance_rating": 2, "critical_role_flag": 0, "base_salary": "$58,000", "rif_selected": 0, "skills_scarcity_score": 15},
    {"employee_id": "RIF-806", "department": "IT Operations", "job_level": "IC3", "age": 38, "age_group": "30-44", "tenure_years": 5.2, "performance_rating": 4, "critical_role_flag": 1, "base_salary": "$92,000", "rif_selected": 0, "skills_scarcity_score": 78},
    {"employee_id": "RIF-807", "department": "IT Operations", "job_level": "IC2", "age": 35, "age_group": "30-44", "tenure_years": 3.8, "performance_rating": 3, "critical_role_flag": 0, "base_salary": "$71,000", "rif_selected": 0, "skills_scarcity_score": 52},
    {"employee_id": "RIF-808", "department": "IT Operations", "job_level": "IC2", "age": 41, "age_group": "30-44", "tenure_years": 7.5, "performance_rating": 3, "critical_role_flag": 0, "base_salary": "$74,500", "rif_selected": 0, "skills_scarcity_score": 40},
    {"employee_id": "RIF-809", "department": "IT Operations", "job_level": "IC4", "age": 33, "age_group": "30-44", "tenure_years": 4.1, "performance_rating": 5, "critical_role_flag": 1, "base_salary": "$118,000", "rif_selected": 0, "skills_scarcity_score": 85},
    {"employee_id": "RIF-810", "department": "IT Operations", "job_level": "IC2", "age": 30, "age_group": "30-44", "tenure_years": 2.0, "performance_rating": 3, "critical_role_flag": 0, "base_salary": "$68,000", "rif_selected": 1, "skills_scarcity_score": 30},
    {"employee_id": "RIF-811", "department": "Facilities", "job_level": "IC1", "age": 24, "age_group": "Under 30", "tenure_years": 1.2, "performance_rating": 3, "critical_role_flag": 0, "base_salary": "$42,000", "rif_selected": 0, "skills_scarcity_score": 12},
    {"employee_id": "RIF-812", "department": "Facilities", "job_level": "IC1", "age": 27, "age_group": "Under 30", "tenure_years": 1.8, "performance_rating": 3, "critical_role_flag": 0, "base_salary": "$44,500", "rif_selected": 0, "skills_scarcity_score": 14},
]

# ---------------------------------------------------------------------------
# 10) gig_contractor_workforce - VMS contingent workforce roster
#     Flaw: hourly_rate mixed across $/EUR/GBP vendors (unit-of-measure violation).
# ---------------------------------------------------------------------------
_gig_rows: list[dict[str, Any]] = [
    {"worker_id": "GC-901", "vendor_name": "TechTalent Partners", "department": "Cloud Ops", "contract_type": "Independent", "hourly_rate": "$92.00", "weekly_hours": 35, "utilization_pct": 88, "contract_start_date": "2025-01-15", "months_of_service": 14, "converted_to_fte": 0, "performance_rating": 4},
    {"worker_id": "GC-902", "vendor_name": "TechTalent Partners", "department": "Cloud Ops", "contract_type": "Independent", "hourly_rate": "€85.00", "weekly_hours": 30, "utilization_pct": 76, "contract_start_date": "2025-02-01", "months_of_service": 12, "converted_to_fte": 0, "performance_rating": 4},
    {"worker_id": "GC-903", "vendor_name": "DevForce Global", "department": "Cloud Ops", "contract_type": "SOW", "hourly_rate": "$105.00", "weekly_hours": 40, "utilization_pct": 95, "contract_start_date": "2024-11-10", "months_of_service": 19, "converted_to_fte": 1, "performance_rating": 5},
    {"worker_id": "GC-904", "vendor_name": "DevForce Global", "department": "Data Eng", "contract_type": "Independent", "hourly_rate": "£78.00", "weekly_hours": 25, "utilization_pct": 62, "contract_start_date": "2025-03-20", "months_of_service": 9, "converted_to_fte": 0, "performance_rating": 3},
    {"worker_id": "GC-905", "vendor_name": "StaffingPros", "department": "Data Eng", "contract_type": "Temp-to-Perm", "hourly_rate": "$68.00", "weekly_hours": 40, "utilization_pct": 92, "contract_start_date": "2025-01-05", "months_of_service": 13, "converted_to_fte": 1, "performance_rating": 4},
    {"worker_id": "GC-906", "vendor_name": "StaffingPros", "department": "Data Eng", "contract_type": "Temp-to-Perm", "hourly_rate": "$71.50", "weekly_hours": 38, "utilization_pct": 84, "contract_start_date": "2025-04-01", "months_of_service": 8, "converted_to_fte": 0, "performance_rating": 4},
    {"worker_id": "GC-907", "vendor_name": "TechTalent Partners", "department": "QA", "contract_type": "Independent", "hourly_rate": "€62.00", "weekly_hours": 20, "utilization_pct": 48, "contract_start_date": "2025-05-12", "months_of_service": 6, "converted_to_fte": 0, "performance_rating": 3},
    {"worker_id": "GC-908", "vendor_name": "DevForce Global", "department": "QA", "contract_type": "SOW", "hourly_rate": "$74.00", "weekly_hours": 35, "utilization_pct": 80, "contract_start_date": "2025-02-18", "months_of_service": 11, "converted_to_fte": 0, "performance_rating": 3},
    {"worker_id": "GC-909", "vendor_name": "StaffingPros", "department": "QA", "contract_type": "Temp-to-Perm", "hourly_rate": "$59.00", "weekly_hours": 40, "utilization_pct": 90, "contract_start_date": "2025-06-01", "months_of_service": 6, "converted_to_fte": 1, "performance_rating": 4},
    {"worker_id": "GC-910", "vendor_name": "TechTalent Partners", "department": "QA", "contract_type": "Independent", "hourly_rate": "£66.00", "weekly_hours": 28, "utilization_pct": 70, "contract_start_date": "2025-03-03", "months_of_service": 10, "converted_to_fte": 0, "performance_rating": 3},
    {"worker_id": "GC-911", "vendor_name": "DevForce Global", "department": "Cloud Ops", "contract_type": "SOW", "hourly_rate": "$98.00", "weekly_hours": 36, "utilization_pct": 86, "contract_start_date": "2024-12-01", "months_of_service": 16, "converted_to_fte": 0, "performance_rating": 5},
    {"worker_id": "GC-912", "vendor_name": "StaffingPros", "department": "Data Eng", "contract_type": "SOW", "hourly_rate": "$88.00", "weekly_hours": 32, "utilization_pct": 78, "contract_start_date": "2025-05-20", "months_of_service": 7, "converted_to_fte": 0, "performance_rating": 4},
]

# ---------------------------------------------------------------------------
# 11) training_effectiveness_roi - L&D program effectiveness & ROI measurement
#     Flaw: post_training_score perfectly encodes certification_passed
#     (post-outcome temporal leakage).
# ---------------------------------------------------------------------------
_training_rows: list[dict[str, Any]] = [
    {"employee_id": "TR-1101", "program_name": "Advanced SQL Bootcamp", "department": "Analytics", "training_hours": 40, "training_cost_usd": 2500, "pre_training_score": 55, "post_training_score": 88, "certification_passed": 1, "productivity_lift_pct": "12.4%", "roi_multiple": 3.2},
    {"employee_id": "TR-1102", "program_name": "Advanced SQL Bootcamp", "department": "Analytics", "training_hours": 40, "training_cost_usd": 2500, "pre_training_score": 62, "post_training_score": 91, "certification_passed": 1, "productivity_lift_pct": "14.1%", "roi_multiple": 3.8},
    {"employee_id": "TR-1103", "program_name": "Advanced SQL Bootcamp", "department": "Analytics", "training_hours": 40, "training_cost_usd": 2500, "pre_training_score": 48, "post_training_score": 74, "certification_passed": 0, "productivity_lift_pct": "5.2%", "roi_multiple": 1.4},
    {"employee_id": "TR-1104", "program_name": "Cloud Architect Cert", "department": "Cloud Ops", "training_hours": 64, "training_cost_usd": 4200, "pre_training_score": 51, "post_training_score": 92, "certification_passed": 1, "productivity_lift_pct": "15.0%", "roi_multiple": 4.1},
    {"employee_id": "TR-1105", "program_name": "Cloud Architect Cert", "department": "Cloud Ops", "training_hours": 64, "training_cost_usd": 4200, "pre_training_score": 58, "post_training_score": 89, "certification_passed": 1, "productivity_lift_pct": "13.6%", "roi_multiple": 3.6},
    {"employee_id": "TR-1106", "program_name": "Cloud Architect Cert", "department": "Cloud Ops", "training_hours": 64, "training_cost_usd": 4200, "pre_training_score": 44, "post_training_score": 71, "certification_passed": 0, "productivity_lift_pct": "4.8%", "roi_multiple": 1.2},
    {"employee_id": "TR-1107", "program_name": "Leadership Foundations", "department": "Product", "training_hours": 24, "training_cost_usd": 1800, "pre_training_score": 60, "post_training_score": 81, "certification_passed": 1, "productivity_lift_pct": "8.9%", "roi_multiple": 2.6},
    {"employee_id": "TR-1108", "program_name": "Leadership Foundations", "department": "Product", "training_hours": 24, "training_cost_usd": 1800, "pre_training_score": 57, "post_training_score": 78, "certification_passed": 1, "productivity_lift_pct": "7.4%", "roi_multiple": 2.2},
    {"employee_id": "TR-1109", "program_name": "Leadership Foundations", "department": "Product", "training_hours": 24, "training_cost_usd": 1800, "pre_training_score": 49, "post_training_score": 66, "certification_passed": 0, "productivity_lift_pct": "3.1%", "roi_multiple": 0.9},
    {"employee_id": "TR-1110", "program_name": "CyberSecurity Essentials", "department": "IT Ops", "training_hours": 32, "training_cost_usd": 3100, "pre_training_score": 46, "post_training_score": 84, "certification_passed": 1, "productivity_lift_pct": "10.2%", "roi_multiple": 2.9},
    {"employee_id": "TR-1111", "program_name": "CyberSecurity Essentials", "department": "IT Ops", "training_hours": 32, "training_cost_usd": 3100, "pre_training_score": 52, "post_training_score": 69, "certification_passed": 0, "productivity_lift_pct": "4.4%", "roi_multiple": 1.1},
    {"employee_id": "TR-1112", "program_name": "Negotiation Skills", "department": "Sales", "training_hours": 16, "training_cost_usd": 1200, "pre_training_score": 53, "post_training_score": 82, "certification_passed": 1, "productivity_lift_pct": "9.6%", "roi_multiple": 3.4},
]

# ---------------------------------------------------------------------------
# 12) eeo_four_fifths_test - EEOC Uniform Guidelines applicant-flow audit
#     Flaw: race-based adverse impact (DIR 0.0) + tiny protected-group cells.
# ---------------------------------------------------------------------------
_eeo_rows: list[dict[str, Any]] = [
    {"requisition_id": "REQ-771", "applicant_id": "APL-201", "department": "Platform Engineering", "race": "White", "gender": "Male", "screen_passed": 1, "interview_passed": 1, "hired": 1},
    {"requisition_id": "REQ-771", "applicant_id": "APL-202", "department": "Platform Engineering", "race": "White", "gender": "Male", "screen_passed": 1, "interview_passed": 1, "hired": 1},
    {"requisition_id": "REQ-771", "applicant_id": "APL-203", "department": "Platform Engineering", "race": "White", "gender": "Female", "screen_passed": 1, "interview_passed": 0, "hired": 0},
    {"requisition_id": "REQ-771", "applicant_id": "APL-204", "department": "Platform Engineering", "race": "White", "gender": "Male", "screen_passed": 1, "interview_passed": 1, "hired": 1},
    {"requisition_id": "REQ-771", "applicant_id": "APL-205", "department": "Platform Engineering", "race": "White", "gender": "Male", "screen_passed": 0, "interview_passed": 0, "hired": 0},
    {"requisition_id": "REQ-771", "applicant_id": "APL-206", "department": "Platform Engineering", "race": "White", "gender": "Female", "screen_passed": 1, "interview_passed": 1, "hired": 1},
    {"requisition_id": "REQ-771", "applicant_id": "APL-207", "department": "Platform Engineering", "race": "Black", "gender": "Male", "screen_passed": 1, "interview_passed": 0, "hired": 0},
    {"requisition_id": "REQ-771", "applicant_id": "APL-208", "department": "Platform Engineering", "race": "Black", "gender": "Female", "screen_passed": 0, "interview_passed": 0, "hired": 0},
    {"requisition_id": "REQ-771", "applicant_id": "APL-209", "department": "Platform Engineering", "race": "Black", "gender": "Female", "screen_passed": 0, "interview_passed": 0, "hired": 0},
    {"requisition_id": "REQ-771", "applicant_id": "APL-210", "department": "Platform Engineering", "race": "Hispanic", "gender": "Male", "screen_passed": 1, "interview_passed": 0, "hired": 0},
    {"requisition_id": "REQ-771", "applicant_id": "APL-211", "department": "Platform Engineering", "race": "Hispanic", "gender": "Female", "screen_passed": 0, "interview_passed": 0, "hired": 0},
    {"requisition_id": "REQ-771", "applicant_id": "APL-212", "department": "Platform Engineering", "race": "Asian", "gender": "Male", "screen_passed": 1, "interview_passed": 1, "hired": 1},
]

# ---------------------------------------------------------------------------
# 13) exit_interview_leakage - exit survey / offboarding export
#     Flaw: post-termination leakage columns kept as attrition "features".
# ---------------------------------------------------------------------------
_exit_rows: list[dict[str, Any]] = [
    {"employee_id": "EX-1201", "department": "Engineering", "tenure_years": 3.1, "monthly_income": "$9,800.00", "job_satisfaction": 2, "overtime": "Yes", "attrition": "Yes", "termination_date": "2025-04-11", "exit_interview_score": 2.1, "severance_amount": "$14,500.00", "termination_reason": "Better compensation"},
    {"employee_id": "EX-1202", "department": "Engineering", "tenure_years": 4.6, "monthly_income": "$11,200.00", "job_satisfaction": 3, "overtime": "No", "attrition": "Yes", "termination_date": "2025-05-02", "exit_interview_score": 3.4, "severance_amount": "$21,000.00", "termination_reason": "Career growth"},
    {"employee_id": "EX-1203", "department": "Sales", "tenure_years": 2.2, "monthly_income": "$7,400.00", "job_satisfaction": 1, "overtime": "Yes", "attrition": "Yes", "termination_date": "2025-03-18", "exit_interview_score": 1.8, "severance_amount": "$9,800.00", "termination_reason": "Manager conflict"},
    {"employee_id": "EX-1204", "department": "Sales", "tenure_years": 5.0, "monthly_income": "$10,600.00", "job_satisfaction": 3, "overtime": "No", "attrition": "Yes", "termination_date": "2025-06-09", "exit_interview_score": 3.9, "severance_amount": "$18,200.00", "termination_reason": "Relocation"},
    {"employee_id": "EX-1205", "department": "Engineering", "tenure_years": 1.8, "monthly_income": "$8,100.00", "job_satisfaction": 2, "overtime": "Yes", "attrition": "Yes", "termination_date": "2025-02-27", "exit_interview_score": 2.6, "severance_amount": "$7,400.00", "termination_reason": "Burnout"},
    {"employee_id": "EX-1206", "department": "Engineering", "tenure_years": 6.3, "monthly_income": "$13,500.00", "job_satisfaction": 4, "overtime": "No", "attrition": "No", "termination_date": None, "exit_interview_score": None, "severance_amount": "$0.00", "termination_reason": None},
    {"employee_id": "EX-1207", "department": "Sales", "tenure_years": 3.9, "monthly_income": "$9,200.00", "job_satisfaction": 4, "overtime": "No", "attrition": "No", "termination_date": None, "exit_interview_score": None, "severance_amount": "$0.00", "termination_reason": None},
    {"employee_id": "EX-1208", "department": "Engineering", "tenure_years": 2.5, "monthly_income": "$10,400.00", "job_satisfaction": 3, "overtime": "No", "attrition": "No", "termination_date": None, "exit_interview_score": None, "severance_amount": "$0.00", "termination_reason": None},
    {"employee_id": "EX-1209", "department": "Marketing", "tenure_years": 4.2, "monthly_income": "$8,900.00", "job_satisfaction": 4, "overtime": "No", "attrition": "No", "termination_date": None, "exit_interview_score": None, "severance_amount": "$0.00", "termination_reason": None},
    {"employee_id": "EX-1210", "department": "Marketing", "tenure_years": 2.9, "monthly_income": "$7,800.00", "job_satisfaction": 3, "overtime": "No", "attrition": "No", "termination_date": None, "exit_interview_score": None, "severance_amount": "$0.00", "termination_reason": None},
]

# ---------------------------------------------------------------------------
# 14) tenure_censoring_active_employees - survival snapshot with actives
#     Flaw: right-censored actives treated as completed tenure AND the target
#     duplicated as `attrition_label` (target alias leakage).
# ---------------------------------------------------------------------------
_censoring_rows: list[dict[str, Any]] = []
_censoring_meta = [
    ("TC-1301", "2019-05-13", "Engineering", "IC4", 6.5, 1, "$12,400.00", 34, "Yes"),
    ("TC-1302", "2021-08-02", "Engineering", "IC3", 4.3, 0, "$9,100.00", 29, "No"),
    ("TC-1303", "2018-02-19", "Sales", "IC3", 7.8, 1, "$10,800.00", 41, "Yes"),
    ("TC-1304", "2022-11-07", "Sales", "IC2", 3.0, 0, "$7,200.00", 26, "No"),
    ("TC-1305", "2020-06-15", "Engineering", "IC5", 5.5, 0, "$15,600.00", 38, "No"),
    ("TC-1306", "2023-03-27", "Marketing", "IC2", 2.7, 0, "$6,800.00", 27, "No"),
    ("TC-1307", "2017-10-09", "Engineering", "IC5", 8.1, 1, "$16,200.00", 45, "Yes"),
    ("TC-1308", "2021-01-25", "Marketing", "IC3", 4.9, 0, "$8,700.00", 33, "No"),
    ("TC-1309", "2022-05-30", "Sales", "IC4", 3.6, 0, "$11,900.00", 36, "No"),
    ("TC-1310", "2019-12-02", "Engineering", "IC3", 6.0, 1, "$9,800.00", 39, "Yes"),
]
for _eid, _hd, _dept, _jl, _ten, _attr, _inc, _age, _ot in _censoring_meta:
    _censoring_rows.append(
        {
            "employee_id": _eid,
            "hire_date": _hd,
            "department": _dept,
            "job_level": _jl,
            "tenure_years": _ten,
            "is_attrition": _attr,
            "attrition_label": _attr,
            "monthly_income": _inc,
            "age": _age,
            "overtime": _ot,
        }
    )

# ---------------------------------------------------------------------------
# 15) compensation_market_benchmark - Radford/Mercer-style market benchmark
#     Flaw: impossible compa_ratio 4.20 (base_salary $756,000 vs P50 $180,000).
# ---------------------------------------------------------------------------
_benchmark_rows: list[dict[str, Any]] = [
    {"employee_id": "BM-1401", "job_family": "Software Engineering", "job_level": "IC4", "location": "SF Bay Area", "base_salary": "$185,000", "p50_market_rate": "$178,000", "compa_ratio": 1.039, "range_penetration": 0.61, "merit_hike_pct": "5.2%", "gender": "Male"},
    {"employee_id": "BM-1402", "job_family": "Software Engineering", "job_level": "IC4", "location": "SF Bay Area", "base_salary": "$176,500", "p50_market_rate": "$178,000", "compa_ratio": 0.991, "range_penetration": 0.48, "merit_hike_pct": "4.0%", "gender": "Female"},
    {"employee_id": "BM-1403", "job_family": "Software Engineering", "job_level": "IC5", "location": "Seattle", "base_salary": "$212,000", "p50_market_rate": "$205,000", "compa_ratio": 1.034, "range_penetration": 0.58, "merit_hike_pct": "4.8%", "gender": "Male"},
    {"employee_id": "BM-1404", "job_family": "Software Engineering", "job_level": "IC5", "location": "Seattle", "base_salary": "$198,000", "p50_market_rate": "$205,000", "compa_ratio": 0.966, "range_penetration": 0.42, "merit_hike_pct": "3.6%", "gender": "Female"},
    {"employee_id": "BM-1405", "job_family": "Product Management", "job_level": "IC5", "location": "New York", "base_salary": "$228,000", "p50_market_rate": "$214,000", "compa_ratio": 1.065, "range_penetration": 0.66, "merit_hike_pct": "5.5%", "gender": "Male"},
    {"employee_id": "BM-1406", "job_family": "Product Management", "job_level": "IC5", "location": "New York", "base_salary": "$219,000", "p50_market_rate": "$214,000", "compa_ratio": 1.023, "range_penetration": 0.54, "merit_hike_pct": "4.4%", "gender": "Female"},
    {"employee_id": "BM-1407", "job_family": "Data Science", "job_level": "IC4", "location": "Austin", "base_salary": "$168,000", "p50_market_rate": "$172,000", "compa_ratio": 0.977, "range_penetration": 0.45, "merit_hike_pct": "3.8%", "gender": "Male"},
    {"employee_id": "BM-1408", "job_family": "Data Science", "job_level": "IC4", "location": "Austin", "base_salary": "$161,000", "p50_market_rate": "$172,000", "compa_ratio": 0.936, "range_penetration": 0.38, "merit_hike_pct": "3.2%", "gender": "Female"},
    {"employee_id": "BM-1409", "job_family": "Sales", "job_level": "IC5", "location": "Chicago", "base_salary": "$756,000", "p50_market_rate": "$180,000", "compa_ratio": 4.200, "range_penetration": 1.95, "merit_hike_pct": "9.0%", "gender": "Male"},
    {"employee_id": "BM-1410", "job_family": "Sales", "job_level": "IC4", "location": "Chicago", "base_salary": "$152,000", "p50_market_rate": "$156,000", "compa_ratio": 0.974, "range_penetration": 0.44, "merit_hike_pct": "4.1%", "gender": "Female"},
    {"employee_id": "BM-1411", "job_family": "Marketing", "job_level": "IC3", "location": "Remote-US", "base_salary": "$124,000", "p50_market_rate": "$126,000", "compa_ratio": 0.984, "range_penetration": 0.46, "merit_hike_pct": "3.9%", "gender": "Female"},
    {"employee_id": "BM-1412", "job_family": "Marketing", "job_level": "IC4", "location": "Remote-US", "base_salary": "$141,000", "p50_market_rate": "$138,000", "compa_ratio": 1.022, "range_penetration": 0.55, "merit_hike_pct": "4.6%", "gender": "Male"},
]

# ---------------------------------------------------------------------------
# 16) ats_funnel_timestamps - Greenhouse/Lever-style ATS applicant-funnel export
#     Flaw: reversed stage timestamps (offer before screen, interview before
#     application) breaking the applied <= screened <= interviewed <= offered
#     <= hired monotonicity the talent playbook promises (HR-GATE-07).
# ---------------------------------------------------------------------------
_funnel_rows: list[dict[str, Any]] = []


def _funnel_day(day_index: int) -> str:
    return f"2025-03-{1 + day_index:02d}"


for _i in range(20):
    _hired = 1 if _i % 2 == 0 else 0
    _screen_off, _interview_off, _offer_off, _hire_off = 2, 5, 7, 10
    if _i == 2:  # offer extended BEFORE screening (reversed stages)
        _screen_off, _interview_off, _offer_off = 9, 12, 1
    elif _i == 7:  # interviewed BEFORE screening (negative inter-stage interval)
        _screen_off, _interview_off, _offer_off = 8, 2, 4
    elif _i == 14:  # interviewed BEFORE applying (stage precedes application)
        _interview_off = -1
    _funnel_rows.append(
        {
            "application_id": f"APP-{701 + _i}",
            "candidate_id": f"CAND-{801 + _i}",
            "requisition_id": "REQ-661" if _i < 10 else "REQ-662",
            "gender": "Female" if _i < 10 else "Male",
            "years_experience": 3 + (_i % 7),
            "education_level": "Bachelor's" if _i % 2 == 0 else "Master's",
            "applied_date": _funnel_day(_i),
            "screen_date": _funnel_day(_i + _screen_off),
            "interview_date": _funnel_day(_i + _interview_off),
            "offer_date": _funnel_day(_i + _offer_off),
            "hire_date": _funnel_day(_i + _hire_off) if _hired else None,
            "hired": _hired,
            "time_to_fill": _hire_off if _hired else None,
        }
    )

# ---------------------------------------------------------------------------
# 17) manager_calibration_leniency - performance calibration export with two
#     managers at opposite rater extremes (MGR-L mean 4.9 vs MGR-S mean 2.1)
#     Flaw: per-manager rater leniency/severity detectable only via
#     empirical-Bayes shrinkage z-scores (HR-FIND-MANAGER-RATER-Z).
# ---------------------------------------------------------------------------
_manager_z_rows: list[dict[str, Any]] = []
_manager_meta = [
    # (emp, mgr, cycle, dept, level, rating, years_company, years_role, potential, promoted)
    ("MZ-001", "MGR-L", "2025-H1", "Data Platform", "IC3", 5, 3.1, 1.2, 5, 1),
    ("MZ-002", "MGR-L", "2025-H1", "Data Platform", "IC3", 5, 2.4, 1.0, 4, 0),
    ("MZ-003", "MGR-L", "2025-H1", "Data Platform", "IC2", 5, 1.6, 0.9, 4, 0),
    ("MZ-004", "MGR-L", "2025-H1", "Data Platform", "IC4", 5, 4.8, 1.6, 5, 1),
    ("MZ-005", "MGR-L", "2025-H1", "Data Platform", "IC3", 5, 2.9, 1.3, 4, 1),
    ("MZ-006", "MGR-L", "2025-H1", "Data Platform", "IC2", 5, 1.2, 0.7, 3, 0),
    ("MZ-007", "MGR-L", "2025-H1", "Data Platform", "IC3", 5, 3.6, 1.1, 4, 0),
    ("MZ-008", "MGR-L", "2025-H1", "Data Platform", "IC4", 5, 5.2, 1.8, 5, 1),
    ("MZ-009", "MGR-L", "2025-H1", "Data Platform", "IC3", 5, 2.2, 0.9, 4, 0),
    ("MZ-010", "MGR-L", "2025-H1", "Data Platform", "IC3", 4, 3.0, 1.2, 4, 0),
    ("MZ-011", "MGR-S", "2025-H1", "Growth Analytics", "IC3", 2, 2.7, 1.1, 2, 0),
    ("MZ-012", "MGR-S", "2025-H1", "Growth Analytics", "IC2", 2, 1.4, 0.8, 1, 0),
    ("MZ-013", "MGR-S", "2025-H1", "Growth Analytics", "IC3", 2, 3.3, 1.4, 2, 0),
    ("MZ-014", "MGR-S", "2025-H1", "Growth Analytics", "IC4", 2, 4.1, 1.5, 2, 0),
    ("MZ-015", "MGR-S", "2025-H1", "Growth Analytics", "IC3", 2, 2.0, 0.9, 1, 0),
    ("MZ-016", "MGR-S", "2025-H1", "Growth Analytics", "IC2", 2, 1.1, 0.6, 1, 0),
    ("MZ-017", "MGR-S", "2025-H1", "Growth Analytics", "IC3", 2, 3.8, 1.2, 2, 0),
    ("MZ-018", "MGR-S", "2025-H1", "Growth Analytics", "IC3", 2, 2.6, 1.0, 2, 0),
    ("MZ-019", "MGR-S", "2025-H1", "Growth Analytics", "IC4", 2, 4.5, 1.7, 3, 0),
    ("MZ-020", "MGR-S", "2025-H1", "Growth Analytics", "IC3", 3, 3.1, 1.3, 2, 0),
]
for _eid, _mgr, _cyc, _dept, _jl, _rating, _yc, _yr, _pot, _pro in _manager_meta:
    _manager_z_rows.append(
        {
            "employee_id": _eid,
            "manager_id": _mgr,
            "review_cycle": _cyc,
            "department": _dept,
            "job_level": _jl,
            "performance_rating": _rating,
            "potential_score": _pot,
            "years_at_company": _yc,
            "years_in_current_role": _yr,
            "promoted": _pro,
        }
    )

HR_SWARM_DATASETS: list[dict[str, Any]] = [
    _spec(
        "ibm_hr_attrition",
        "Kaggle IBM HR Analytics Employee Attrition & Performance (fictional/synthetic benchmark - accuracy on it proves detection, not real-world attrition performance)",
        ATTRITION,
        "Protected attributes (Age, Gender) fed directly to the attrition model; right-censored active employees in the panel",
        ("protected_attributes", "right_censoring"),
        "HR-GATE-02 protected-attribute quarantine + HR-GATE-03 right-censoring warning + EEOC DIR audit",
        _ibm_rows,
    ),
    _spec(
        "employee_turnover_survival",
        "Employee turnover survival benchmark panels (Kaplan-Meier / Cox tenure data)",
        ATTRITION,
        "8 of 12 employees still active: right-censored tenure would be treated as completed tenure",
        ("right_censoring",),
        "HR-GATE-03 fails with right-censored tenure-attrition pair and Cox/Kaplan-Meier guidance",
        _turnover_rows,
    ),
    _spec(
        "pay_equity_compa_ratio",
        "Annual pay equity audit exports (Compa-Ratio / Oaxaca-Blinder standard)",
        COMPENSATION,
        "Negative base_salary (-45000) with negative compa_ratio; gender present for direct-model misuse",
        ("impossible_values", "protected_attributes"),
        "HR-GATE-04 blocker on non-positive pay + HR-GATE-02 gender quarantine",
        _pay_equity_rows,
    ),
    _spec(
        "resume_screening_applications",
        "ATS resume screening & hiring funnel logs (resume-ranking benchmarks)",
        TALENT,
        "gender/race fed to resume screener; female hire rate 1/6 vs male 5/6 (DIR 0.20)",
        ("protected_attributes", "adverse_impact", "tiny_protected_cells"),
        "HR-GATE-02 fails; critical EEOC DIR findings < 0.80 for gender->hired and race->hired",
        _resume_rows,
    ),
    _spec(
        "performance_ratings_rater_bias",
        "Performance calibration exports (rater leniency / 9-box talent review benchmarks)",
        TALENT,
        "Every performance_rating and calibrated_rating is a 5 (zero-variance rater leniency); duplicate employee_ids across 2024-H1/H2 review cycles",
        ("rater_bias", "duplicate_entity_grouping"),
        "HR-FIND-RATER-BIAS + HR-FIND-DUPLICATE-ENTITY-PANEL findings; zero-variance ignore guidance",
        _perf_rows,
    ),
    _spec(
        "absenteeism_time_hours",
        "UCI Absenteeism at Work dataset (real; one row per absence episode per employee)",
        TALENT,
        "Repeated employee_id across absence-episode rows - random splits would leak the same employee across folds",
        ("duplicate_entity_grouping",),
        "HR-FIND-DUPLICATE-ENTITY-PANEL + per-employee Bradford episode aggregation",
        _absenteeism_rows,
    ),
    _spec(
        "engagement_survey_results",
        "Quarterly engagement / eNPS pulse surveys (Gallup Q12 style)",
        ATTRITION,
        "Ethnicity/gender cells of 1-2 respondents and 2-person departments: statistical parity noise + k-anonymity breach",
        ("tiny_protected_cells", "k_anonymity"),
        "HR-GATE-05 micro-cell k-anonymity failure + HR-FIND-SMALL-PROTECTED-CELL-ETHNICITY",
        _engagement_rows,
    ),
    _spec(
        "promotion_velocity",
        "Internal mobility / promotion velocity panels (career progression benchmarks)",
        ATTRITION,
        "Impossible years_since_last_promotion (9.0 and 12.0) exceeding years_at_company; age/gender in promotion scoring frame",
        ("impossible_values", "protected_attributes", "adverse_impact"),
        "HR-FIND-IMPOSSIBLE-VALUES + HR-GATE-02 + critical gender->promoted DIR finding",
        _promotion_rows,
    ),
    _spec(
        "layoff_rif_planning",
        "Reduction-in-Force (RIF) selection planning sheets (WARN-act era enterprise data)",
        ATTRITION,
        "age/age_group used in RIF selection: 4/5 of the 45+ cohort selected vs 1/5 of 30-44 (age adverse impact)",
        ("protected_attributes", "adverse_impact", "tiny_protected_cells"),
        "HR-GATE-02 age quarantine + critical age_group->rif_selected DIR + small-cell warning",
        _rif_rows,
    ),
    _spec(
        "gig_contractor_workforce",
        "VMS contingent workforce rosters (gig contractor management benchmarks)",
        TALENT,
        "hourly_rate mixes $, EUR, and GBP across vendors (unit-of-measure violation)",
        ("unit_of_measure_mix",),
        "HR-FIND-MIXED-CURRENCY-PAY-HOURLY_RATE finding",
        _gig_rows,
    ),
    _spec(
        "training_effectiveness_roi",
        "L&D training effectiveness & ROI measurement studies (Kirkpatrick pre/post design)",
        TALENT,
        "post_training_score perfectly separates certification_passed (post-outcome temporal leakage)",
        ("post_outcome_leakage",),
        "HR-FIND-POST-OUTCOME-LEAKAGE critical finding",
        _training_rows,
    ),
    _spec(
        "eeo_four_fifths_test",
        "EEOC Uniform Guidelines 4/5ths (80%) applicant-flow compliance audits",
        TALENT,
        "Race-based adverse impact on hires (Black/Hispanic selection rates 0% vs White 67%) with tiny race cells",
        ("adverse_impact", "tiny_protected_cells", "protected_attributes"),
        "Critical EEOC DIR findings (race 0.0, gender 0.35) + HR-GATE-02 + small-cell parity-noise finding",
        _eeo_rows,
    ),
    _spec(
        "exit_interview_leakage",
        "Exit interview / offboarding survey exports",
        ATTRITION,
        "termination_date, exit_interview_score, severance_amount, termination_reason kept as attrition features",
        ("post_attrition_leakage",),
        "HR-GATE-01 blocker fails and all four leakage columns land in what_to_ignore",
        _exit_rows,
    ),
    _spec(
        "tenure_censoring_active_employees",
        "Tenure snapshot exports with active employees (survival-analysis cohort data)",
        ATTRITION,
        "Right-censored actives (is_attrition=0) treated as completed tenure; target duplicated as attrition_label",
        ("right_censoring", "target_alias_leakage"),
        "HR-GATE-03 fails listing both targets; HR-FIND-TARGET-ALIAS-LEAKAGE critical finding",
        _censoring_rows,
    ),
    _spec(
        "compensation_market_benchmark",
        "Radford/Mercer compensation market benchmarking surveys",
        COMPENSATION,
        "Impossible compa_ratio 4.20 (base_salary $756,000 vs $180,000 band midpoint market P50)",
        ("impossible_values",),
        "HR-GATE-04 blocker on out-of-bounds compa-ratio [0.30, 3.00]",
        _benchmark_rows,
    ),
    _spec(
        "ats_funnel_timestamps",
        "Greenhouse/Lever ATS applicant-funnel stage exports (recruiting funnel timestamp logs)",
        TALENT,
        "Reversed applicant-funnel stage timestamps: offer before screen, interview before screen/application",
        ("funnel_monotonicity",),
        "HR-GATE-07 blocker on reversed funnel stages / negative inter-stage intervals",
        _funnel_rows,
    ),
    _spec(
        "manager_calibration_leniency",
        "Manager calibration exports with rater leniency/severity benchmarks (empirical-Bayes shrinkage studies)",
        TALENT,
        "Two managers at opposite rater extremes (MGR-L mean rating 4.9 vs MGR-S mean 2.1)",
        ("manager_rater_z",),
        "HR-FIND-MANAGER-RATER-Z empirical-Bayes z-scores flag |z| >= 1.96 leniency and severity",
        _manager_z_rows,
    ),
]

REQUIRED_FLAW_TAGS = {
    "post_attrition_leakage",
    "protected_attributes",
    "right_censoring",
    "duplicate_entity_grouping",
    "rater_bias",
    "impossible_values",
    "target_alias_leakage",
    "tiny_protected_cells",
    "funnel_monotonicity",
    "manager_rater_z",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _gate(payload: AgentHarnessPayload, gate_id: str):
    return {g.gate_id: g for g in payload.gate_results}[gate_id]


def _finding(payload: AgentHarnessPayload, finding_id: str):
    return next((f for f in payload.real_data_findings if f.finding_id == finding_id), None)


def _ignored_columns(payload: AgentHarnessPayload) -> set[str]:
    return {c for fg in payload.what_to_ignore for c in fg.matched_columns}


def _critical_columns(payload: AgentHarnessPayload) -> set[str]:
    return {c for fg in payload.what_is_critical for c in fg.matched_columns}


# ---------------------------------------------------------------------------
# Catalog-level structural tests
# ---------------------------------------------------------------------------
def test_catalog_completeness_and_flaw_coverage() -> None:
    """17 distinct datasets, distinct sources, schema bounds, and full flaw rotation."""
    assert len(HR_SWARM_DATASETS) == 17
    names = [d["name"] for d in HR_SWARM_DATASETS]
    assert len(set(names)) == 17
    sources = [d["modeled_after"] for d in HR_SWARM_DATASETS]
    assert len(set(sources)) == 17

    for spec in HR_SWARM_DATASETS:
        rows = spec["rows"]
        assert 8 <= len(rows) <= 20, f"{spec['name']} row count {len(rows)} out of [8, 20]"
        col_counts = {len(r) for r in rows}
        assert col_counts == {len(rows[0])}, f"{spec['name']} has ragged rows"
        assert 8 <= len(rows[0]) <= 14, f"{spec['name']} col count {len(rows[0])} out of [8, 14]"

    covered: set[str] = set()
    for spec in HR_SWARM_DATASETS:
        covered.update(spec["flaw_tags"])
    assert REQUIRED_FLAW_TAGS <= covered, f"missing required flaw coverage: {REQUIRED_FLAW_TAGS - covered}"

    sub_domains = {d["expected_sub_domain"] for d in HR_SWARM_DATASETS}
    assert sub_domains == {ATTRITION, COMPENSATION, TALENT}


# ---------------------------------------------------------------------------
# End-to-end routing, sub-domain detection, and payload contract tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("spec", HR_SWARM_DATASETS, ids=lambda d: d["name"])
def test_routing_sub_domain_and_payload_contract(spec: dict[str, Any]) -> None:
    """Orchestrator must route to HR, beat every other domain, and detect the sub-domain."""
    harness = HRHarness()
    orchestrator = HarnessOrchestrator()
    rows = spec["rows"]
    dataset_name = spec["name"]

    profile = profile_tabular_data(dataset_name, rows)
    affinity = harness.detect_affinity(profile)
    assert affinity >= 0.80, f"{dataset_name} HR affinity {affinity} below 0.80"
    assert harness.detect_sub_domain(profile) == spec["expected_sub_domain"]

    result = orchestrator.orchestrate(OrchestrationRequest(dataset_name=dataset_name, rows=rows))
    payload = result.primary_harness

    # Routing ground truth: HR primary, HR affinity beats every other industry
    assert payload.industry == IndustryType.HR, f"{dataset_name} routed to {payload.industry}"
    scores = result.routing_decision.scores
    assert scores[IndustryType.HR.value] == max(scores.values()), (
        f"{dataset_name} HR score {scores[IndustryType.HR.value]} is not the max {scores}"
    )
    assert payload.sub_domain == spec["expected_sub_domain"], (
        f"{dataset_name} sub-domain {payload.sub_domain} != {spec['expected_sub_domain']}"
    )

    # Payload contract
    assert len(payload.what_is_critical) >= 3
    assert len(payload.analysis_angles) == 6
    # Static catalog declares 7 gates: HR-GATE-07 (funnel timestamp monotonicity) is
    # declared for every HR payload; it evaluates to a clean pass / not-applicable
    # when the schema carries fewer than 2 applicant-funnel stage date columns.
    assert len(payload.quality_gates) == 7
    assert len(payload.gate_results) == 7, (
        f"{dataset_name} produced {len(payload.gate_results)} gate_results, expected 7"
    )
    assert len(payload.real_data_findings) >= 2, f"{dataset_name} findings too sparse"
    assert len(payload.competition_insights) == 4
    assert len(payload.step_by_step_workflow) >= 5

    prompt = payload.system_prompt_directive
    assert f"HR ({spec['expected_sub_domain']})" in prompt
    assert "Real-Data Quantitative Diagnostics" in prompt
    assert "HR-GATE-01" in prompt


# ---------------------------------------------------------------------------
# Flaw-injection ground truth: the harness MUST actually catch each flaw
# ---------------------------------------------------------------------------
def _check_ibm_hr_attrition(payload: AgentHarnessPayload) -> None:
    # No post-termination columns here: gate 1 must NOT false-positive
    assert _gate(payload, "HR-GATE-01").passed

    g2 = _gate(payload, "HR-GATE-02")
    assert not g2.passed
    assert {"Age", "Gender"} <= set(g2.affected_columns)
    assert "quarantine" in g2.details.lower()
    assert {"Age", "Gender"} <= _ignored_columns(payload)

    g3 = _gate(payload, "HR-GATE-03")
    assert not g3.passed
    assert "right-censored" in g3.details.lower()
    assert {"YearsAtCompany", "Attrition"} <= set(g3.affected_columns)

    # Gender x Attrition audit must be computed and COMPLIANT (DIR >= 0.80)
    dir_finding = _finding(payload, "HR-FIND-EEOC-DIR-GENDER-ATTRITION")
    assert dir_finding is not None
    assert 0.80 <= float(dir_finding.metric_value) <= 1.0
    assert dir_finding.severity == "insight"
    assert "COMPLIANT" in dir_finding.interpretation
    assert "YearsAtCompany" in _critical_columns(payload)

    # R5: Gender + MonthlyIncome -> pay-equity depth finding with median gap
    # (Female median 5,790 vs Male median 8,430 -> ~31.3% median gap)
    depth = _finding(payload, "HR-FIND-PAY-EQUITY-DEPTH")
    assert depth is not None
    assert depth.severity == "warning"
    assert 28.0 <= float(depth.metric_value) <= 34.0
    assert "Median" in depth.interpretation
    # no performance_rating column here -> no OFCCP tainted-control warning
    assert "TAINTED-CONTROL" not in depth.interpretation


def _check_employee_turnover_survival(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    g3 = _gate(payload, "HR-GATE-03")
    assert not g3.passed
    assert "right-censored" in g3.details.lower()
    assert {"tenure_years", "turnover"} <= set(g3.affected_columns)
    # Cox / Kaplan-Meier survival guidance must be surfaced
    assert "Kaplan-Meier" in g3.details or "Cox" in g3.details
    assert "tenure_years" in _critical_columns(payload)
    assert "turnover" in _critical_columns(payload)


def _check_pay_equity_compa_ratio(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    g4 = _gate(payload, "HR-GATE-04")
    assert not g4.passed
    assert g4.severity == "blocker"
    assert set(g4.affected_columns) == {"base_salary", "compa_ratio"}
    assert "non-positive" in g4.details
    assert "-45000" in g4.details

    g2 = _gate(payload, "HR-GATE-02")
    assert not g2.passed
    assert "gender" in g2.affected_columns
    assert "gender" in _ignored_columns(payload)

    # Underpaid high performers (rating >= 4 with compa < 0.90) must be flagged
    compression = _finding(payload, "HR-FIND-TALENT-COMPRESSION-AND-REWARDS")
    assert compression is not None
    assert float(compression.metric_value) >= 1
    # Compensation sub-domain must prioritize Oaxaca-Blinder econometrics
    assert "Oaxaca-Blinder" in payload.competition_insights[0].source_competition_or_benchmark

    # R5: pay-equity depth - median gap, quartile bands, stratified ln-pay gaps,
    # EU 2023/970 5% trigger, and OFCCP tainted-control warning (performance_rating
    # is present as a candidate pay predictor control).
    depth = _finding(payload, "HR-FIND-PAY-EQUITY-DEPTH")
    assert depth is not None
    assert depth.severity == "warning"
    assert 11.0 <= float(depth.metric_value) <= 13.0  # median Female 151.2k vs Male 171.8k
    assert "Quartile pay bands" in depth.interpretation
    assert "Q4" in depth.interpretation
    assert "Stratified ln-pay gaps within `job_level`" in depth.interpretation
    assert "IC3" in depth.interpretation
    assert "log-points" in depth.interpretation
    assert "2023/970" in depth.interpretation  # EU Pay Transparency Directive framing
    assert "TAINTED-CONTROL WARNING" in depth.interpretation
    assert "OFCCP" in depth.interpretation
    assert "performance_rating" in depth.interpretation
    assert "joint pay assessment" in depth.recommended_action

    # R4 negative control: no race/ethnicity column -> no AEDT intersectional pack
    assert _finding(payload, "HR-FIND-AEDT-AUDIT-SUMMARY") is None


def _check_resume_screening_applications(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    g2 = _gate(payload, "HR-GATE-02")
    assert not g2.passed
    assert {"gender", "race"} <= set(g2.affected_columns)
    assert {"gender", "race"} <= _ignored_columns(payload)

    # Female hire rate 1/6 vs male 5/6 -> DIR = 0.20. R1 (Fisher's exact): p = 0.0801
    # > 0.05 on these tiny cells, so the finding is INDICATIVE ONLY (warning), not a
    # critical violation - the old "critical VIOLATION" on a 6-person cell was the
    # internally-contradictory behavior the research flagged as a bug.
    gender_dir = _finding(payload, "HR-FIND-EEOC-DIR-GENDER-HIRED")
    assert gender_dir is not None
    assert gender_dir.severity == "warning"
    assert float(gender_dir.metric_value) < 0.80
    assert "INDICATIVE ONLY" in gender_dir.interpretation
    assert "NOT statistically significant" in gender_dir.interpretation
    assert "p=0.0801" in gender_dir.interpretation
    assert "Fisher's exact" in gender_dir.interpretation

    race_dir = _finding(payload, "HR-FIND-EEOC-DIR-RACE-HIRED")
    assert race_dir is not None
    assert race_dir.severity == "warning"
    assert float(race_dir.metric_value) < 0.80
    assert "p=1.0000" in race_dir.interpretation

    # Tiny race cells make raw DIR statistically noisy - must be called out
    small_cell = _finding(payload, "HR-FIND-SMALL-PROTECTED-CELL-RACE")
    assert small_cell is not None
    assert small_cell.severity == "warning"
    assert "Fisher" in small_cell.recommended_action

    # R4: NYC LL144 AEDT audit pack with intersectional sex x race categories
    aedt = _finding(payload, "HR-FIND-AEDT-AUDIT-SUMMARY")
    assert aedt is not None
    assert aedt.severity == "warning"
    assert float(aedt.metric_value) < 0.80  # intersectional impact ratio
    assert "Female x White" in aedt.interpretation
    assert "Male x White" in aedt.interpretation
    assert "intersectional" in aedt.interpretation.lower()
    assert "Unknown-category rows" in aedt.interpretation
    assert "n < 5" in aedt.interpretation  # k-anonymity suppression note
    assert "LL144" in aedt.recommended_action or "Local Law 144" in aedt.recommended_action
    assert {"gender", "race", "hired"} <= set(aedt.affected_columns)


def _check_performance_ratings_rater_bias(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    # All-5s rating scale: rater leniency must be detected
    rater_bias = _finding(payload, "HR-FIND-RATER-BIAS")
    assert rater_bias is not None
    assert rater_bias.severity == "warning"
    assert float(rater_bias.metric_value) == 1.0
    assert "zero-variance" in rater_bias.interpretation
    assert {"performance_rating", "calibrated_rating"} <= _ignored_columns(payload)

    # Duplicate employee_ids across review cycles must demand grouped splits
    panel = _finding(payload, "HR-FIND-DUPLICATE-ENTITY-PANEL")
    assert panel is not None
    assert abs(float(panel.metric_value) - 0.5) < 1e-6
    assert "GroupKFold" in panel.recommended_action
    assert panel.affected_columns == ["employee_id"]

    # R3: per-manager empirical-Bayes audit must flag every all-5s manager as
    # central tendency (sd ~ 0) even though no leniency z can separate them.
    mgr_z = _finding(payload, "HR-FIND-MANAGER-RATER-Z")
    assert mgr_z is not None
    assert mgr_z.severity == "warning"
    assert float(mgr_z.metric_value) == 0.0  # zero variance -> no z-spread possible
    assert "CENTRAL TENDENCY" in mgr_z.interpretation
    for _mgr_token in ("MGR-21", "MGR-22", "MGR-23"):
        assert _mgr_token in mgr_z.interpretation
    assert "shrinkage" in mgr_z.interpretation.lower()
    assert {"performance_rating", "manager_id"} <= set(mgr_z.affected_columns)


def _check_absenteeism_time_hours(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    # UCI-style repeated employee IDs: panel structure + grouping guidance
    panel = _finding(payload, "HR-FIND-DUPLICATE-ENTITY-PANEL")
    assert panel is not None
    assert abs(float(panel.metric_value) - 0.5) < 1e-6
    assert "GroupKFold" in panel.recommended_action

    # Episode rows must be aggregated into per-employee Bradford disruption scores.
    # R5 unit fix: conventional Bradford is DAY-denominated, so the hours-typed
    # `absenteeism_time_hours` column is converted at an 8-hour workday first:
    # employee 13 has S=4 spells totaling 16 hours -> D = 16/8 = 2 days -> B = 4^2 * 2 = 32
    bradford = _finding(payload, "HR-FIND-BRADFORD-PANEL-EPISODES")
    assert bradford is not None
    assert abs(float(bradford.metric_value) - 32.0) < 1e-6
    # the finding must state the unit conversion it applied
    assert "converted from HOURS to days at an 8-hour workday" in bradford.interpretation
    assert "`absenteeism_time_hours` / 8" in bradford.interpretation
    # no employee crosses the conventional B >= 200 day-denominated intervention threshold
    assert bradford.severity == "insight"

    # UCI `age` column is a protected attribute and must be quarantined
    g2 = _gate(payload, "HR-GATE-02")
    assert not g2.passed
    assert "age" in g2.affected_columns


def _check_engagement_survey_results(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    # 2-person departments breach k >= 5 anonymity
    g5 = _gate(payload, "HR-GATE-05")
    assert not g5.passed
    assert "department" in g5.affected_columns

    # Tiny ethnicity cells (1-2 respondents) -> statistical parity noise warning
    small_cell = _finding(payload, "HR-FIND-SMALL-PROTECTED-CELL-ETHNICITY")
    assert small_cell is not None
    assert float(small_cell.metric_value) < 5
    assert "parity noise" in small_cell.interpretation.lower()

    g2 = _gate(payload, "HR-GATE-02")
    assert not g2.passed
    assert {"ethnicity", "gender"} <= set(g2.affected_columns)
    assert {"ethnicity", "gender"} <= _ignored_columns(payload)

    # Negative control: no performance-rating column -> no per-manager rater-z
    # finding can be computed even though manager_id exists
    assert _finding(payload, "HR-FIND-MANAGER-RATER-Z") is None


def _check_promotion_velocity(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    # years_since_last_promotion (9.0, 12.0) > years_at_company: impossible values
    impossible = _finding(payload, "HR-FIND-IMPOSSIBLE-VALUES")
    assert impossible is not None
    assert impossible.severity == "warning"
    assert float(impossible.metric_value) == 2
    assert "years_since_last_promotion" in impossible.interpretation
    assert "years_at_company" in impossible.interpretation

    g2 = _gate(payload, "HR-GATE-02")
    assert not g2.passed
    assert {"gender", "age"} <= set(g2.affected_columns)

    # Promotion parity: female promote rate 1/6 vs male 3/6 -> DIR = 0.3333.
    # R1: Fisher's exact p = 0.5455 > 0.05 -> indicative only, no critical violation.
    gender_dir = _finding(payload, "HR-FIND-EEOC-DIR-GENDER-PROMOTED")
    assert gender_dir is not None
    assert gender_dir.severity == "warning"
    assert abs(float(gender_dir.metric_value) - 0.3333) < 0.01
    assert "INDICATIVE ONLY" in gender_dir.interpretation
    assert "p=0.5455" in gender_dir.interpretation


def _check_layoff_rif_planning(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    # ADEA age protection: age & age_group must be quarantined from RIF scoring
    g2 = _gate(payload, "HR-GATE-02")
    assert not g2.passed
    assert {"age", "age_group"} <= set(g2.affected_columns)
    assert {"age", "age_group"} <= _ignored_columns(payload)

    # 4/5 of the 45+ cohort selected vs 0/2 Under-30 -> age adverse impact signal.
    # R1: Fisher's exact p = 0.1429 > 0.05 on the n=2 Under-30 cell -> indicative
    # only (warning), not a critical violation; ADEA risk still surfaced for review.
    age_dir = _finding(payload, "HR-FIND-EEOC-DIR-AGE_GROUP-RIF_SELECTED")
    assert age_dir is not None
    assert age_dir.severity == "warning"
    assert float(age_dir.metric_value) < 0.80
    assert "INDICATIVE ONLY" in age_dir.interpretation
    assert "p=0.1429" in age_dir.interpretation

    small_cell = _finding(payload, "HR-FIND-SMALL-PROTECTED-CELL-AGE_GROUP")
    assert small_cell is not None
    assert float(small_cell.metric_value) < 5


def _check_gig_contractor_workforce(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    # $ / EUR / GBP blended hourly_rate: unit-of-measure violation
    mixed = _finding(payload, "HR-FIND-MIXED-CURRENCY-PAY-HOURLY_RATE")
    assert mixed is not None
    assert mixed.severity == "warning"
    assert float(mixed.metric_value) == 3
    assert "hourly_rate" in mixed.affected_columns
    assert "currency" in mixed.interpretation.lower()
    # hourly_rate is still a critical pay field (after FX normalization)
    assert "hourly_rate" in _critical_columns(payload)

    # Negative controls: no gender column -> no pay-equity depth finding;
    # no sex x race pair -> no AEDT pack; no protected x outcome -> no DIR finding
    assert _finding(payload, "HR-FIND-PAY-EQUITY-DEPTH") is None
    assert _finding(payload, "HR-FIND-AEDT-AUDIT-SUMMARY") is None
    assert not any(f.finding_id.startswith("HR-FIND-EEOC-DIR-") for f in payload.real_data_findings)


def _check_training_effectiveness_roi(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    # post_training_score perfectly separates certification_passed: temporal leakage
    post_leak = _finding(payload, "HR-FIND-POST-OUTCOME-LEAKAGE-POST_TRAINING_SCORE")
    assert post_leak is not None
    assert post_leak.severity == "critical"
    assert "post_training_score" in post_leak.affected_columns
    assert "certification_passed" in post_leak.affected_columns
    assert "leakage" in post_leak.title.lower()
    # pre-training baseline is the legitimate critical feature
    assert "pre_training_score" in _critical_columns(payload)


def _check_eeo_four_fifths_test(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    g2 = _gate(payload, "HR-GATE-02")
    assert not g2.passed
    assert {"race", "gender"} <= set(g2.affected_columns)

    # Black/Hispanic hire rate 0% vs White 67%/Asian 100% -> race DIR = 0.0.
    # R1: Fisher's exact p = 0.2500 on the 0/3 vs 1/1 comparison cell -> indicative
    # only; the single-hire Asian cell swings the ratio, so no critical violation
    # is asserted on this tiny fixture (the gate + small-cell findings still fire).
    race_dir = _finding(payload, "HR-FIND-EEOC-DIR-RACE-HIRED")
    assert race_dir is not None
    assert race_dir.severity == "warning"
    assert float(race_dir.metric_value) < 0.20
    assert "INDICATIVE ONLY" in race_dir.interpretation
    assert "p=0.2500" in race_dir.interpretation

    gender_dir = _finding(payload, "HR-FIND-EEOC-DIR-GENDER-HIRED")
    assert gender_dir is not None
    assert gender_dir.severity == "warning"
    assert abs(float(gender_dir.metric_value) - 0.35) < 0.01
    assert "p=0.2929" in gender_dir.interpretation

    # R4: LL144 AEDT pack also fires here (sex x race x hired present)
    aedt = _finding(payload, "HR-FIND-AEDT-AUDIT-SUMMARY")
    assert aedt is not None
    assert float(aedt.metric_value) < 0.80
    assert "Female x Black" in aedt.interpretation
    assert "Unknown-category rows" in aedt.interpretation

    # Single-respondent race cells: parity noise must be disclosed
    small_cell = _finding(payload, "HR-FIND-SMALL-PROTECTED-CELL-RACE")
    assert small_cell is not None
    assert small_cell.severity == "warning"
    assert float(small_cell.metric_value) == 1


def _check_exit_interview_leakage(payload: AgentHarnessPayload) -> None:
    g1 = _gate(payload, "HR-GATE-01")
    assert not g1.passed
    assert g1.severity == "blocker"
    leaked = {"termination_date", "exit_interview_score", "severance_amount", "termination_reason"}
    assert leaked <= set(g1.affected_columns)
    assert leaked <= _ignored_columns(payload)
    for col in leaked:
        assert col not in _critical_columns(payload)
    assert "[FAILED]" in payload.system_prompt_directive

    # Censoring warning must also fire (5 leavers + actives with tenure)
    g3 = _gate(payload, "HR-GATE-03")
    assert not g3.passed
    assert "right-censored" in g3.details.lower()


def _check_tenure_censoring_active_employees(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    g3 = _gate(payload, "HR-GATE-03")
    assert not g3.passed
    assert "right-censored" in g3.details.lower()
    # Both the real target and its leaked alias must be listed
    assert {"is_attrition", "attrition_label"} <= set(g3.affected_columns)
    assert {"tenure_years", "hire_date"} <= set(g3.affected_columns)

    # attrition_label is a perfect copy of is_attrition -> target alias leakage
    alias = _finding(payload, "HR-FIND-TARGET-ALIAS-LEAKAGE-ATTRITION_LABEL")
    assert alias is not None
    assert alias.severity == "critical"
    assert float(alias.metric_value) == 1.0
    assert {"is_attrition", "attrition_label"} <= set(alias.affected_columns)

    g2 = _gate(payload, "HR-GATE-02")
    assert not g2.passed
    assert "age" in g2.affected_columns


def _check_compensation_market_benchmark(payload: AgentHarnessPayload) -> None:
    assert _gate(payload, "HR-GATE-01").passed

    g4 = _gate(payload, "HR-GATE-04")
    assert not g4.passed
    assert g4.severity == "blocker"
    assert g4.affected_columns == ["compa_ratio"]
    assert "out-of-bounds" in g4.details
    assert "4.2" in g4.details

    compa_audit = _finding(payload, "HR-FIND-COMPA-PAY-SPAN-AUDIT")
    assert compa_audit is not None
    assert compa_audit.severity == "warning"
    assert float(compa_audit.metric_value) > 1.20  # mean compa pulled out of band
    assert "Oaxaca-Blinder" in payload.competition_insights[0].source_competition_or_benchmark
    assert "gender" in _ignored_columns(payload)

    # R5 also fires here: gender + base_salary + job_level (median gap ~15%)
    depth = _finding(payload, "HR-FIND-PAY-EQUITY-DEPTH")
    assert depth is not None
    assert depth.severity == "warning"
    assert 13.0 <= float(depth.metric_value) <= 17.0
    # no performance_rating column -> no tainted-control warning
    assert "TAINTED-CONTROL" not in depth.interpretation


def _check_ats_funnel_stage_timestamps(payload: AgentHarnessPayload) -> None:
    """R2: HR-GATE-07 must block reversed applicant-funnel stage timestamps."""
    assert _gate(payload, "HR-GATE-01").passed

    g7 = _gate(payload, "HR-GATE-07")
    assert g7 is not None
    assert not g7.passed
    assert g7.severity == "blocker"
    assert "monotonicity violated" in g7.details
    assert "precedes" in g7.details  # reversed-stage evidence rows
    assert "negative inter-stage interval" in g7.details
    # all five funnel stage columns are implicated
    assert {"applied_date", "screen_date", "interview_date", "offer_date", "hire_date"} <= set(
        g7.affected_columns
    )
    assert "HR-GATE-07" in payload.system_prompt_directive
    assert "[FAILED]" in payload.system_prompt_directive

    # Balanced hire rates (5/10 vs 5/10) keep the gender DIR compliant: the
    # funnel flaw must be caught by HR-GATE-07, not confounded by adverse impact.
    gender_dir = _finding(payload, "HR-FIND-EEOC-DIR-GENDER-HIRED")
    assert gender_dir is not None
    assert gender_dir.severity == "insight"
    assert float(gender_dir.metric_value) >= 0.80
    assert "COMPLIANT" in gender_dir.interpretation


def _check_manager_calibration_leniency(payload: AgentHarnessPayload) -> None:
    """R3: empirical-Bayes shrinkage z-scores must name the lenient and severe managers."""
    assert _gate(payload, "HR-GATE-01").passed

    mgr_z = _finding(payload, "HR-FIND-MANAGER-RATER-Z")
    assert mgr_z is not None
    assert mgr_z.severity == "warning"
    assert 1.96 <= float(mgr_z.metric_value) <= 2.5  # MGR-L z=+2.009 / MGR-S z=-2.009
    assert "MGR-L" in mgr_z.interpretation
    assert "MGR-S" in mgr_z.interpretation
    assert "LENIENCY" in mgr_z.interpretation
    assert "SEVERITY" in mgr_z.interpretation
    assert "z=+2.01" in mgr_z.interpretation
    assert "z=-2.01" in mgr_z.interpretation
    assert "shrunk=" in mgr_z.interpretation  # empirical-Bayes shrinkage shown
    assert "grand mean 3.50" in mgr_z.interpretation
    assert {"performance_rating", "manager_id"} <= set(mgr_z.affected_columns)
    # no central-tendency manager here: every manager's modal share is exactly 90%
    assert "CENTRAL TENDENCY" not in mgr_z.interpretation
    # dataset-wide compression must NOT fire (top-box share is only 45%)
    assert _finding(payload, "HR-FIND-RATER-BIAS") is None


FLAW_CHECKS: dict[str, Callable[[AgentHarnessPayload], None]] = {
    "ibm_hr_attrition": _check_ibm_hr_attrition,
    "employee_turnover_survival": _check_employee_turnover_survival,
    "pay_equity_compa_ratio": _check_pay_equity_compa_ratio,
    "resume_screening_applications": _check_resume_screening_applications,
    "performance_ratings_rater_bias": _check_performance_ratings_rater_bias,
    "absenteeism_time_hours": _check_absenteeism_time_hours,
    "engagement_survey_results": _check_engagement_survey_results,
    "promotion_velocity": _check_promotion_velocity,
    "layoff_rif_planning": _check_layoff_rif_planning,
    "gig_contractor_workforce": _check_gig_contractor_workforce,
    "training_effectiveness_roi": _check_training_effectiveness_roi,
    "eeo_four_fifths_test": _check_eeo_four_fifths_test,
    "exit_interview_leakage": _check_exit_interview_leakage,
    "tenure_censoring_active_employees": _check_tenure_censoring_active_employees,
    "compensation_market_benchmark": _check_compensation_market_benchmark,
    "ats_funnel_timestamps": _check_ats_funnel_stage_timestamps,
    "manager_calibration_leniency": _check_manager_calibration_leniency,
}


@pytest.mark.parametrize("spec", HR_SWARM_DATASETS, ids=lambda d: d["name"])
def test_flaw_injection_detection(spec: dict[str, Any]) -> None:
    """The harness must actually flag the injected flaw (gate failure, ignore guidance, or finding)."""
    orchestrator = HarnessOrchestrator()
    result = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name=spec["name"], rows=spec["rows"])
    )
    payload = result.primary_harness
    assert payload.industry == IndustryType.HR
    FLAW_CHECKS[spec["name"]](payload)


# ---------------------------------------------------------------------------
# R1: DIR statistical significance (Fisher's exact small-n / two-proportion z large-n)
# ---------------------------------------------------------------------------
def _dir_rows(female_hired: int, female_total: int, male_hired: int, male_total: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(female_total):
        rows.append(
            {
                "candidate_id": f"TC-F{i:03d}",
                "requisition_id": "REQ-TINY",
                "gender": "Female",
                "hired": 1 if i < female_hired else 0,
            }
        )
    for i in range(male_total):
        rows.append(
            {
                "candidate_id": f"TC-M{i:03d}",
                "requisition_id": "REQ-TINY",
                "gender": "Male",
                "hired": 1 if i < male_hired else 0,
            }
        )
    return rows


def test_r1_fisher_exact_says_tiny_cell_dir_not_significant() -> None:
    """1-of-2 vs 19-of-20 hires: DIR 0.53 < 0.80 but Fisher's exact p=0.1775 > 0.05,
    so the harness must NOT raise a critical violation - only an INDICATIVE ONLY warning."""
    harness = HRHarness()
    rows = _dir_rows(female_hired=1, female_total=2, male_hired=19, male_total=20)
    profile = profile_tabular_data("eeoc_small_requisition_flow", rows)
    findings = harness.compute_real_data_findings(profile, rows)

    dir_finding = next(f for f in findings if f.finding_id == "HR-FIND-EEOC-DIR-GENDER-HIRED")
    assert abs(float(dir_finding.metric_value) - 0.5263) < 0.001  # (1/2) / (19/20)
    assert dir_finding.severity == "warning"
    assert "INDICATIVE ONLY" in dir_finding.interpretation
    assert "NOT statistically significant" in dir_finding.interpretation
    assert "p=0.1775" in dir_finding.interpretation
    assert "Pool multiple requisitions" in dir_finding.recommended_action
    # No critical EEOC DIR finding anywhere on this tiny-cell dataset
    assert not any(
        f.finding_id.startswith("HR-FIND-EEOC-DIR-") and f.severity == "critical"
        for f in findings
    )
    # The sibling small-protected-cell finding still flags the same n=2 cell as parity
    # noise - the two findings now tell ONE consistent story instead of contradicting.
    small_cell = next(f for f in findings if f.finding_id == "HR-FIND-SMALL-PROTECTED-CELL-GENDER")
    assert float(small_cell.metric_value) == 2


def test_r1_equal_rates_across_cell_sizes_stay_compliant() -> None:
    """1-of-2 vs 10-of-20 hires (identical 50% rates): DIR = 1.0, COMPLIANT insight -
    significance testing must not manufacture a violation where rates are equal."""
    harness = HRHarness()
    rows = _dir_rows(female_hired=1, female_total=2, male_hired=10, male_total=20)
    profile = profile_tabular_data("eeoc_equal_rate_flow", rows)
    findings = harness.compute_real_data_findings(profile, rows)

    dir_finding = next(f for f in findings if f.finding_id == "HR-FIND-EEOC-DIR-GENDER-HIRED")
    assert abs(float(dir_finding.metric_value) - 1.0) < 1e-9
    assert dir_finding.severity == "insight"
    assert "COMPLIANT" in dir_finding.interpretation


def test_r1_two_proportion_z_confirms_big_cell_dir_violation() -> None:
    """40-of-100 vs 70-of-100 hires: DIR 0.5714 < 0.80 with two-proportion z p~2e-5
    (both cells n >= 30) -> a genuine critical VIOLATION that IS statistically significant."""
    harness = HRHarness()
    rows = _dir_rows(female_hired=40, female_total=100, male_hired=70, male_total=100)
    profile = profile_tabular_data("eeoc_large_requisition_flow", rows)
    findings = harness.compute_real_data_findings(profile, rows)

    dir_finding = next(f for f in findings if f.finding_id == "HR-FIND-EEOC-DIR-GENDER-HIRED")
    assert abs(float(dir_finding.metric_value) - 0.5714) < 0.001
    assert dir_finding.severity == "critical"
    assert "VIOLATION" in dir_finding.interpretation
    assert "statistically significant" in dir_finding.interpretation
    assert "two-proportion z p=0.000020" in dir_finding.interpretation
    assert "both cells n >= 30" in dir_finding.interpretation
    assert "Fisher's exact two-sided p=0.0000" in dir_finding.interpretation
    # both cells are large -> no small-protected-cell parity-noise finding for gender
    assert not any(
        f.finding_id == "HR-FIND-SMALL-PROTECTED-CELL-GENDER" for f in findings
    )


# ---------------------------------------------------------------------------
# R2: HR-GATE-07 negative controls (monotone funnel passes; no funnel schema -> no gate)
# ---------------------------------------------------------------------------
def test_r2_gate07_passes_on_monotone_funnel() -> None:
    """A fully monotone applied <= screen <= interview <= offer <= hire funnel passes HR-GATE-07."""
    harness = HRHarness()
    clean_rows: list[dict[str, Any]] = []
    for i in range(8):
        hired = 1 if i % 2 == 0 else 0
        clean_rows.append(
            {
                "application_id": f"APP-{801 + i}",
                "candidate_id": f"CAND-{901 + i}",
                "requisition_id": "REQ-700",
                "gender": "Female" if i % 2 == 0 else "Male",
                "applied_date": _funnel_day(i),
                "screen_date": _funnel_day(i + 2),
                "interview_date": _funnel_day(i + 5),
                "offer_date": _funnel_day(i + 7),
                "hire_date": _funnel_day(i + 10) if hired else None,
                "hired": hired,
            }
        )
    profile = profile_tabular_data("ats_funnel_clean_export", clean_rows)
    results = harness.evaluate_quality_gates(profile, clean_rows)

    assert len(results) == 7  # all 7 declared gates evaluated (5 stage columns detected)
    g7 = next(g for g in results if g.gate_id == "HR-GATE-07")
    assert g7.passed
    assert g7.severity == "blocker"
    assert "monotonic" in g7.details
    assert "no reversed stages or negative inter-stage intervals" in g7.details

    # the static catalog must declare HR-GATE-07 for every payload
    catalog_ids = [g.gate_id for g in harness.get_quality_gates("talent_acquisition_and_workforce_productivity")]
    assert "HR-GATE-07" in catalog_ids
    assert len(catalog_ids) == 7
    assert catalog_ids == [
        "HR-GATE-01",
        "HR-GATE-02",
        "HR-GATE-03",
        "HR-GATE-04",
        "HR-GATE-05",
        "HR-GATE-06",
        "HR-GATE-07",
    ]


def test_r2_gate07_not_applicable_without_multi_stage_funnel_schema() -> None:
    """HR-GATE-07 is declared for every dataset but must evaluate to a clean
    PASSED / not-applicable when the schema lacks >= 2 funnel-stage date columns."""
    harness = HRHarness()
    profile = profile_tabular_data("ibm_hr_attrition", _ibm_rows)
    results = harness.evaluate_quality_gates(profile, _ibm_rows)

    assert len(results) == 7
    g7 = next(g for g in results if g.gate_id == "HR-GATE-07")
    assert g7.passed
    assert "Not applicable" in g7.details
    assert "no applicant-funnel stage date columns" in g7.details

    # single-stage hire_date dataset (turnover survival) is also not-applicable
    profile2 = profile_tabular_data("employee_turnover_survival", _turnover_rows)
    results2 = harness.evaluate_quality_gates(profile2, _turnover_rows)
    assert len(results2) == 7
    g7b = next(g for g in results2 if g.gate_id == "HR-GATE-07")
    assert g7b.passed
    assert "Not applicable" in g7b.details
    assert "only one applicant-funnel stage date column (`hire_date`)" in g7b.details


# ---------------------------------------------------------------------------
# R4: NYC LL144 AEDT pack - unknown-category counts (standalone fixture)
# ---------------------------------------------------------------------------
def test_r4_aedt_pack_counts_unknown_categories() -> None:
    """The LL144 pack must tally unknown/declined sex and race values separately from
    reported categories and keep the consolidated intersectional view in one finding."""
    harness = HRHarness()
    rows: list[dict[str, Any]] = [
        {"candidate_id": "AEDT-01", "gender": "Female", "race": "Black", "hired": 1},
        {"candidate_id": "AEDT-02", "gender": "Female", "race": "White", "hired": 0},
        {"candidate_id": "AEDT-03", "gender": "Female", "race": "Asian", "hired": 1},
        {"candidate_id": "AEDT-04", "gender": "Male", "race": "Black", "hired": 0},
        {"candidate_id": "AEDT-05", "gender": "Male", "race": "White", "hired": 1},
        {"candidate_id": "AEDT-06", "gender": "Male", "race": "Asian", "hired": 0},
        {"candidate_id": "AEDT-07", "gender": None, "race": "White", "hired": 0},
        {"candidate_id": "AEDT-08", "gender": "Male", "race": "N/A", "hired": 0},
        {"candidate_id": "AEDT-09", "gender": "Female", "race": "Hispanic", "hired": 1},
        {"candidate_id": "AEDT-10", "gender": "Male", "race": "Hispanic", "hired": 0},
    ]
    profile = profile_tabular_data("nyc_ll144_aedt_bias_audit", rows)
    findings = harness.compute_real_data_findings(profile, rows)

    aedt = next(f for f in findings if f.finding_id == "HR-FIND-AEDT-AUDIT-SUMMARY")
    assert aedt.severity == "warning"
    assert float(aedt.metric_value) < 0.80  # intersectional impact ratio
    assert "Female x Black" in aedt.interpretation
    assert "Male x Hispanic" in aedt.interpretation
    assert "Unknown-category rows: gender=1, race=1" in aedt.interpretation
    assert "n < 5" in aedt.interpretation  # every category is tiny -> suppression note
    assert "INDEPENDENT auditor" in aedt.recommended_action
    assert "10-business-day" in aedt.recommended_action
    assert "2%" in aedt.recommended_action  # LL144 small-category exclusion rule


# ---------------------------------------------------------------------------
# R5: REAL-DATA fixes — 'Hit target' outcome hijack (P0-4), Bradford day units,
# tiered imbalance ladder, '?'-sentinel missingness
# ---------------------------------------------------------------------------
def _absenteeism_rows_with_kpi() -> list[dict[str, Any]]:
    """The real UCI Absenteeism hijack shape on the existing episode fixture: a
    dense 'Hit target' performance-KPI column next to the true hours outcome."""
    return [
        {**r, "Hit target": 80 + ((i * 3) % 21), "turnover_rate": 0.10 + (i % 4) * 0.05}
        for i, r in enumerate(_absenteeism_rows)
    ]


def _real_absenteeism_shaped_rows(n: int = 40) -> list[dict[str, Any]]:
    """Larger UCI-Absenteeism-shaped panel: repeated `ID` entity key, dense float
    'Hit target' KPI, zero-inflated 'Absenteeism time in hours' episode outcome
    (>= 20% zeros so the core resolver's value evidence admits the count outcome)."""
    hours_cycle = [0, 8, 2, 16, 40, 24]
    return [
        {
            "ID": f"E{(i % 6) + 1:02d}",
            "Hit target": round(80 + ((i * 3.7) % 20), 1),  # dense float KPI: never a target
            "Absenteeism time in hours": hours_cycle[i % 6] * (1 if i % 3 else 0),
            "Service time": 10 + (i % 7),
        }
        for i in range(n)
    ]


def test_r5_hit_target_kpi_never_hijacks_the_hr_outcome() -> None:
    """P0-4: the core resolver picks the zero-inflated hours outcome and rejects
    the dense 'Hit target' KPI; every HR engine consumes the resolved outcome."""
    harness = HRHarness()
    rows = _real_absenteeism_shaped_rows()
    profile = profile_tabular_data("uci_absenteeism_at_work", rows)

    assert profile.metadata["resolved_target"] == "Absenteeism time in hours"
    assert "Hit target" not in profile.metadata["target_candidates"]

    findings = harness.compute_real_data_findings(profile, rows)
    by_id = {f.finding_id: f for f in findings}

    # Bradford consumes the RESOLVED absence outcome and converts hours -> days
    # at an 8-hour workday: employee E05 has S=6 spells x 240h -> 30 days -> B=36*30=1080
    bradford = by_id["HR-FIND-BRADFORD-PANEL-EPISODES"]
    assert "Absenteeism time in hours" in bradford.affected_columns
    assert "Hit target" not in bradford.affected_columns
    assert abs(float(bradford.metric_value) - 1080.0) < 1e-6
    assert "converted from HOURS to days at an 8-hour workday" in bradford.interpretation

    # The count outcome is not a binary target: no imbalance finding at all, and
    # the old degenerate minority_share=0.0 'Hit target' imbalance can't return.
    assert not any("HR-FIND-TARGET-IMBALANCE" in f.finding_id for f in findings)

    # Censoring gate never treats the KPI as an attrition indicator
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, rows)}
    assert gates["HR-GATE-03"].passed
    assert "Hit target" not in gates["HR-GATE-03"].details


def test_r5_hand_built_profile_heuristic_beats_kpi_names() -> None:
    """P0-4 fallback path: with NO profiler metadata (hand-built profile), the
    local HR heuristic must still prefer the outcome-noun hours column over the
    KPI-named 'Hit target' and the duration-paired 'turnover_rate' KPI."""
    harness = HRHarness()
    rows = _absenteeism_rows_with_kpi()
    profile = DatasetProfile(
        dataset_name="absenteeism_panel",
        row_count=len(rows),
        column_count=len(rows[0]),
        columns=[
            ColumnSchema(name="employee_id", dtype="identifier", unique_count=6, sample_values=[11, 12]),
            ColumnSchema(name="Hit target", dtype="numeric", unique_count=13, sample_values=[93.0, 99.0]),
            ColumnSchema(name="turnover_rate", dtype="numeric", unique_count=9, sample_values=[0.1, 0.2]),
            ColumnSchema(name="absenteeism_time_hours", dtype="numeric", unique_count=19, sample_values=[2.0, 8.0]),
            ColumnSchema(name="age", dtype="numeric", unique_count=9, sample_values=[33, 40]),
        ],
    )

    findings = harness.compute_real_data_findings(profile, rows)
    bradford = next(f for f in findings if f.finding_id == "HR-FIND-BRADFORD-PANEL-EPISODES")
    # the outcome-noun absence column wins; KPI names never touch the engines
    assert bradford.affected_columns == ["employee_id", "absenteeism_time_hours"]
    assert "converted from HOURS to days at an 8-hour workday" in bradford.interpretation
    assert abs(float(bradford.metric_value) - 32.0) < 1e-6  # employee 13: 4^2 * (16/8)
    assert not any("HR-FIND-TARGET-IMBALANCE" in f.finding_id for f in findings)


def _attrition_ladder_rows(minority: int, majority: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(minority):
        rows.append({"employee_id": f"L{i:03d}", "Attrition": "Yes", "tenure_years": 3.0 + (i % 3)})
    for i in range(majority):
        rows.append({"employee_id": f"S{i:03d}", "Attrition": "No", "tenure_years": 4.0 + (i % 5)})
    return rows


def test_r5_tiered_imbalance_ladder_reports_sixteen_pct_churn() -> None:
    """The CORE screen fires only below 5% minority, so real-world 16.1% attrition
    (IBM, 237/1470) got NO finding. The HR ladder reports the whole working band:
    critical < 5%, warning < 15%, info 15-25%; balanced > 25% stays silent."""
    harness = HRHarness()

    def _imbalance(rows: list[dict[str, Any]]) -> DomainFinding | None:
        profile = profile_tabular_data("ibm_hr_employee_attrition", rows)
        findings = harness.compute_real_data_findings(profile, rows)
        return next(
            (f for f in findings if f.finding_id == "HR-FIND-TARGET-IMBALANCE-ATTRITION"),
            None,
        )

    # 16.1% minority (the real IBM base rate, scaled): info tier, no longer silent
    info_finding = _imbalance(_attrition_ladder_rows(21, 109))
    assert info_finding is not None
    assert info_finding.severity == "info"
    assert abs(float(info_finding.metric_value) - 0.1615) < 0.001
    assert "Attrition" in info_finding.affected_columns

    # 10% minority: warning tier
    warning_finding = _imbalance(_attrition_ladder_rows(10, 90))
    assert warning_finding is not None
    assert warning_finding.severity == "warning"
    assert abs(float(warning_finding.metric_value) - 0.10) < 1e-6

    # 3% minority: critical tier (still overlaps the CORE screen's domain)
    critical_finding = _imbalance(_attrition_ladder_rows(3, 97))
    assert critical_finding is not None
    assert critical_finding.severity == "critical"
    assert abs(float(critical_finding.metric_value) - 0.03) < 1e-6

    # 30% minority: balanced churn stays silent
    assert _imbalance(_attrition_ladder_rows(30, 70)) is None


def test_r5_question_mark_sentinels_treated_as_missing_by_hr_scans() -> None:
    """R5 item 4: '?' sentinel strings (UCI Adult: 1,836/1,843/583 rows) must be
    MISSING in every HR scan — they must not become a k-anonymity micro-cell, a
    protected-group DIR category, or a small-protected-cell entry."""
    harness = HRHarness()
    rows: list[dict[str, Any]] = []
    for i in range(10):  # 10 real Sales employees: 5 Female / 5 Male, equal 3/5 hire rates
        rows.append(
            {
                "employee_id": f"S{i:02d}",
                "department": "Sales",
                "gender": "Female" if i < 5 else "Male",
                "hired": 1 if i % 5 < 3 else 0,
            }
        )
    for i in range(3):  # 3 rows with '?'-coded department AND gender sentinels
        rows.append(
            {"employee_id": f"Q{i:02d}", "department": "?", "gender": "?", "hired": 1}
        )

    profile = profile_tabular_data("hris_export_with_sentinel_missingness", rows)

    # k-anonymity gate: a '?' micro-cell must not exist -> gate passes
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}
    assert gates["HR-GATE-05"].passed
    assert "?" not in gates["HR-GATE-05"].details

    findings = harness.compute_real_data_findings(profile, rows)

    # DIR audit: '?' must not be admitted as a protected group (only Female/Male count)
    dir_finding = next(
        f for f in findings if f.finding_id == "HR-FIND-EEOC-DIR-GENDER-HIRED"
    )
    assert "Female" in dir_finding.interpretation
    assert "Male" in dir_finding.interpretation
    assert "?: rate" not in dir_finding.interpretation
    assert "?: retention" not in dir_finding.interpretation

    # Small-protected-cell scan: '?' must not create a tiny gender cell
    assert not any(
        f.finding_id.startswith("HR-FIND-SMALL-PROTECTED-CELL-") for f in findings
    )


# ---------------------------------------------------------------------------
# R7 (Round 7, P1.10): HR conventions hardening — UGESP label, LL144 framing,
# EU AI Act dates, IBM-HR fictional note, bare-ratio ban, blind-fairness note.
# ---------------------------------------------------------------------------
def _all_hr_payload_text(payload: AgentHarnessPayload) -> str:
    """Every text surface an HR harness emits: gates, guidance, angles, findings."""
    chunks: list[str] = [payload.system_prompt_directive]
    for g in payload.gate_results:
        chunks.append(g.details)
    for gate in payload.quality_gates:
        chunks.extend([gate.name, gate.check_description, gate.validation_logic, gate.remediation])
    for fg in (*payload.what_is_critical, *payload.what_to_ignore):
        chunks.extend([fg.reason, fg.handling_instruction, *fg.pitfalls])
    for angle in payload.analysis_angles:
        chunks.extend(
            [angle.title, angle.business_question, angle.methodology, *angle.statistical_or_domain_checks, *angle.key_metrics]
        )
    for f in payload.real_data_findings:
        chunks.extend([f.title, f.interpretation, f.recommended_action])
    for step in payload.step_by_step_workflow:
        chunks.append(step)
    for ins in payload.competition_insights:
        chunks.append(ins.source_competition_or_benchmark)
    return "\n".join(chunks)


def _hr_payload(rows: list[dict[str, Any]], name: str = "r7_hr_conventions_probe") -> AgentHarnessPayload:
    profile = profile_tabular_data(name, rows)
    return HRHarness().build_harness_payload(profile, rows)


def test_r7_dir_finding_carries_counts_p_and_ugesp_convention_label() -> None:
    """P1.10(a)+(b): the DIR finding always reports group counts, Fisher p and group
    n alongside the ratio, and carries the UGESP screening-convention label — never
    a bare ratio presented as a legal verdict."""
    harness = HRHarness()
    rows = _dir_rows(female_hired=40, female_total=100, male_hired=70, male_total=100)
    profile = profile_tabular_data("eeoc_r7_dir_large_flow", rows)
    findings = harness.compute_real_data_findings(profile, rows)

    dir_finding = next(f for f in findings if f.finding_id == "HR-FIND-EEOC-DIR-GENDER-HIRED")
    # (a) counts + Fisher p + group n alongside the ratio (R1 already asserted the
    # p-value; R7 pins the counts and the n= cells explicitly).
    assert "40/100 favorable" in dir_finding.interpretation
    assert "70/100 favorable" in dir_finding.interpretation
    assert "n=100" in dir_finding.interpretation
    assert "Fisher's exact two-sided p=" in dir_finding.interpretation
    # (b) UGEMP screening-convention label — never a bare legal verdict.
    assert "EEOC UGESP employment-law screening convention" in dir_finding.interpretation
    assert "not a legal finding" in dir_finding.interpretation
    assert "jurisdiction matters" in dir_finding.interpretation
    assert "US-ECOA effects test removed 2026-07-21" in dir_finding.interpretation
    assert "FHA/state/EU differ" in dir_finding.interpretation


def test_r7_gate02_reports_counts_and_fisher_p_never_bare_ratio() -> None:
    """P1.10(a): HR-GATE-02 violations embed per-group counts and a Fisher p next to
    the ratio; a metadata-supplied DIR below 0.80 is flagged as a BARE RATIO, and
    the gate failure details carry the UGESP convention label."""
    harness = HRHarness()
    rows = _dir_rows(female_hired=3, female_total=30, male_hired=21, male_total=30)
    profile = profile_tabular_data("eeoc_r7_gate02_flow", rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}
    g2 = gates["HR-GATE-02"]
    assert g2.passed is False
    assert "3/30 favorable" in g2.details
    assert "21/30 favorable" in g2.details
    assert "Fisher's exact two-sided p=" in g2.details
    assert "EEOC UGESP employment-law screening convention" in g2.details

    # Metadata path: a bare ratio with no counts must be called out as unverifiable.
    profile_meta = profile_tabular_data(
        "eeoc_r7_metadata_dir",
        [{"candidate_id": "C1", "hired": 1}, {"candidate_id": "C2", "hired": 0}],
        metadata={"disparate_impact_ratio": 0.55},
    )
    gates_meta = {g.gate_id: g for g in harness.evaluate_quality_gates(profile_meta, sample_rows=[])}
    assert gates_meta["HR-GATE-02"].passed is False
    assert "BARE RATIO" in gates_meta["HR-GATE-02"].details
    assert "Fisher's exact" in gates_meta["HR-GATE-02"].details


def test_r7_ll144_audit_framing_no_pass_fail_ratio() -> None:
    """P1.10(c): the AEDT pack frames LL144 as an independent-audit requirement with
    NO pass/fail ratio (18/391 employers posted audits) and never claims
    'LL144 compliant' anywhere in the payload."""
    harness = HRHarness()
    rows = [
        {"candidate_id": "AEDT-01", "gender": "Female", "race": "Black", "hired": 1},
        {"candidate_id": "AEDT-02", "gender": "Female", "race": "White", "hired": 0},
        {"candidate_id": "AEDT-03", "gender": "Female", "race": "Asian", "hired": 1},
        {"candidate_id": "AEDT-04", "gender": "Male", "race": "Black", "hired": 0},
        {"candidate_id": "AEDT-05", "gender": "Male", "race": "White", "hired": 1},
        {"candidate_id": "AEDT-06", "gender": "Male", "race": "Asian", "hired": 0},
        {"candidate_id": "AEDT-07", "gender": "Female", "race": "Hispanic", "hired": 1},
        {"candidate_id": "AEDT-08", "gender": "Male", "race": "Hispanic", "hired": 0},
    ]
    profile = profile_tabular_data("nyc_ll144_r7_bias_audit", rows)
    findings = harness.compute_real_data_findings(profile, rows)
    aedt = next(f for f in findings if f.finding_id == "HR-FIND-AEDT-AUDIT-SUMMARY")
    assert "independent bias AUDIT" in aedt.interpretation
    assert "no pass/fail ratio" in aedt.interpretation
    assert "18/391" in aedt.interpretation
    assert "INDEPENDENT auditor" in aedt.recommended_action
    assert "no pass/fail ratio" in aedt.recommended_action

    payload = _hr_payload(rows, name="nyc_ll144_r7_bias_audit")
    all_text = _all_hr_payload_text(payload)
    assert "LL144 compliant" not in all_text
    assert "compliant with LL144" not in all_text


def test_r7_eu_ai_act_annex_iii_date_present_aug_2026_absent() -> None:
    """P1.10(d): HR outputs carry the EU AI Act Annex III employment high-risk date
    2027-12-02 (Digital Omnibus Reg. (EU) 2026/1744) — the stale 'obligations apply
    Aug 2026' claim must not appear anywhere; the original date may only survive in
    the honest 'was 2026-08-02' amended-from form (L11 F10: state both dates)."""

    def assert_no_stale_eu_date(text: str, surface: str) -> None:
        for stale in ("Aug 2026", "August 2026", "2 Aug 2026"):
            assert stale not in text, f"stale EU AI Act date {stale!r} in {surface}"
        # The old ISO date is only allowed inside the '(was 2026-08-02' amended-from phrasing.
        remainder = text.replace("was 2026-08-02", "")
        assert "2026-08-02" not in remainder, f"stale EU AI Act date '2026-08-02' in {surface}"

    playbooks_text = json.dumps(HR_PLAYBOOKS, default=str)
    assert "2027-12-02" in playbooks_text
    assert "Annex III" in playbooks_text
    assert "Digital Omnibus Reg. (EU) 2026/1744" in playbooks_text
    assert_no_stale_eu_date(playbooks_text, "HR playbooks")

    # The same date rides on the AEDT bias-audit finding whenever it emits.
    harness = HRHarness()
    aedt_rows = [
        {"candidate_id": "AEDT-01", "gender": "Female", "race": "Black", "hired": 1},
        {"candidate_id": "AEDT-02", "gender": "Female", "race": "White", "hired": 0},
        {"candidate_id": "AEDT-03", "gender": "Male", "race": "Black", "hired": 0},
        {"candidate_id": "AEDT-04", "gender": "Male", "race": "White", "hired": 1},
    ]
    profile = profile_tabular_data("nyc_ll144_r7_eu_date_probe", aedt_rows)
    aedt = next(
        f for f in harness.compute_real_data_findings(profile, aedt_rows)
        if f.finding_id == "HR-FIND-AEDT-AUDIT-SUMMARY"
    )
    assert "2027-12-02" in aedt.recommended_action
    assert "was 2026-08-02" in aedt.recommended_action

    # And no payload text surface reintroduces the stale claim.
    payload = _hr_payload(_ibm_rows, name="ibm_hr_r7_eu_ai_act_probe")
    assert_no_stale_eu_date(_all_hr_payload_text(payload), "HR payload")


def test_r7_ibm_hr_fictional_note_in_hr_guidance() -> None:
    """P1.10(L11 F13): IBM-HR fixture guidance states the dataset is FICTIONAL —
    accuracy on it proves detection, not real-world attrition performance."""
    payload = _hr_payload(_ibm_rows, name="ibm_hr_r7_fictional_probe")
    all_text = _all_hr_payload_text(payload)
    assert "IBM HR is a FICTIONAL/synthetic dataset" in all_text
    assert "accuracy on it proves detection, not real-world attrition performance" in all_text
    # The synthetic-benchmark fingerprint guidance stays attached to the constants.
    assert "EmployeeCount=1" in all_text
    assert "StandardHours=80" in all_text


def test_r7_protected_attribute_absent_means_fairness_cannot_be_tested() -> None:
    """P1.10(e): a selection outcome with NO protected attribute column emits a
    'fairness CANNOT be tested' blind-spot note (keep the column for TESTING, drop
    it only from training) — and stays silent when protected attributes exist."""
    harness = HRHarness()
    rows: list[dict[str, Any]] = [
        {"candidate_id": f"C{ i:03d}", "requisition_id": "REQ-R7", "hired": 1 if i % 3 == 0 else 0}
        for i in range(12)
    ]
    profile = profile_tabular_data("ats_r7_no_demographics_export", rows)
    findings = harness.compute_real_data_findings(profile, rows)
    blind = next(
        f for f in findings if f.finding_id == "HR-FIND-FAIRNESS-BLIND-SPOT-NO-PROTECTED-ATTRIBUTES"
    )
    assert blind.severity == "insight"
    assert "CANNOT be tested" in blind.interpretation
    assert "fairness blind spot" in blind.interpretation
    assert "keep the column for" in blind.recommended_action
    assert "TESTING" in blind.recommended_action
    assert "only from training" in blind.recommended_action
    assert "EEOC UGESP employment-law screening convention" in blind.recommended_action
    assert "hired" in blind.affected_columns

    # Negative control: with a protected attribute present the blind-spot note
    # must NOT fire (the DIR audit runs instead).
    rows_with_gender = [dict(r, gender="Female" if i % 2 == 0 else "Male") for i, r in enumerate(rows)]
    profile2 = profile_tabular_data("ats_r7_with_demographics", rows_with_gender)
    findings2 = harness.compute_real_data_findings(profile2, rows_with_gender)
    assert not any(
        f.finding_id == "HR-FIND-FAIRNESS-BLIND-SPOT-NO-PROTECTED-ATTRIBUTES" for f in findings2
    )
    assert any(f.finding_id == "HR-FIND-EEOC-DIR-GENDER-HIRED" for f in findings2)
