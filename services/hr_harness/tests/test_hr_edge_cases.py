"""Real-world behavioral and adversarial edge-case tests for the HR & People Analytics Harness."""

from __future__ import annotations

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.hr_harness.harness import HRHarness


def test_ibm_hr_schema_affinity_and_real_data_findings() -> None:
    """Verify full support for Kaggle IBM HR Analytics Employee Attrition CamelCase schema and quantitative findings."""
    harness = HRHarness()
    ibm_rows = [
        {
            "EmployeeNumber": 101,
            "Attrition": "Yes",
            "MonthlyIncome": "$5,200.00",
            "OverTime": "Yes",
            "PercentSalaryHike": "11%",
            "YearsAtCompany": 4,
            "YearsInCurrentRole": 4,
            "YearsSinceLastPromotion": 4,
            "YearsWithCurrManager": 3,
            "JobLevel": 2,
            "Department": "Sales",
            "Gender": "Female",
            "EmployeeCount": 1,
            "Over18": "Y",
            "StandardHours": 80,
        },
        {
            "EmployeeNumber": 102,
            "Attrition": "Yes",
            "MonthlyIncome": "$4,800.00",
            "OverTime": "Yes",
            "PercentSalaryHike": "12%",
            "YearsAtCompany": 3,
            "YearsInCurrentRole": 3,
            "YearsSinceLastPromotion": 3,
            "YearsWithCurrManager": 2,
            "JobLevel": 2,
            "Department": "Sales",
            "Gender": "Female",
            "EmployeeCount": 1,
            "Over18": "Y",
            "StandardHours": 80,
        },
        {
            "EmployeeNumber": 103,
            "Attrition": "No",
            "MonthlyIncome": "$9,500.00",
            "OverTime": "No",
            "PercentSalaryHike": "18%",
            "YearsAtCompany": 6,
            "YearsInCurrentRole": 2,
            "YearsSinceLastPromotion": 1,
            "YearsWithCurrManager": 4,
            "JobLevel": 3,
            "Department": "Research & Development",
            "Gender": "Male",
            "EmployeeCount": 1,
            "Over18": "Y",
            "StandardHours": 80,
        },
        {
            "EmployeeNumber": 104,
            "Attrition": "No",
            "MonthlyIncome": "$10,200.00",
            "OverTime": "No",
            "PercentSalaryHike": "15%",
            "YearsAtCompany": 5,
            "YearsInCurrentRole": 1,
            "YearsSinceLastPromotion": 1,
            "YearsWithCurrManager": 3,
            "JobLevel": 3,
            "Department": "Research & Development",
            "Gender": "Male",
            "EmployeeCount": 1,
            "Over18": "Y",
            "StandardHours": 80,
        },
        {
            "EmployeeNumber": 105,
            "Attrition": "No",
            "MonthlyIncome": "$8,900.00",
            "OverTime": "No",
            "PercentSalaryHike": "14%",
            "YearsAtCompany": 4,
            "YearsInCurrentRole": 1,
            "YearsSinceLastPromotion": 0,
            "YearsWithCurrManager": 2,
            "JobLevel": 3,
            "Department": "Research & Development",
            "Gender": "Male",
            "EmployeeCount": 1,
            "Over18": "Y",
            "StandardHours": 80,
        },
    ]

    profile = profile_tabular_data("ibm_hr_employee_attrition", ibm_rows)
    assert harness.detect_affinity(profile) >= 0.85
    assert harness.detect_sub_domain(profile) == "attrition_retention_and_survival"

    payload = harness.build_harness_payload(profile, sample_rows=ibm_rows)
    assert payload.industry == IndustryType.HR
    assert len(payload.real_data_findings) >= 3

    finding_ids = {f.finding_id for f in payload.real_data_findings}
    assert any(fid.startswith("HR-FIND-EEOC-DIR-") for fid in finding_ids)
    assert "HR-FIND-STAGNATION-OVERTIME-BURNOUT" in finding_ids
    assert "HR-FIND-COMPA-PAY-SPAN-AUDIT" in finding_ids

    # Verify Career Stagnation Ratio:
    # Ratios: 4/4=1.0, 3/3=1.0, 2/6=0.3333, 1/5=0.2, 1/4=0.25 -> mean = 2.7833 / 5 = 0.5567
    stag_finding = next(f for f in payload.real_data_findings if f.finding_id == "HR-FIND-STAGNATION-OVERTIME-BURNOUT")
    assert abs(float(stag_finding.metric_value) - 0.5567) < 0.01
    assert "Overtime" in stag_finding.interpretation
    assert "100.0%" in stag_finding.interpretation

    # Zero-variance IBM HR constants must be quarantined in what_to_ignore
    ignored_cols = {c for fg in payload.what_to_ignore for c in fg.matched_columns}
    assert {"EmployeeCount", "Over18", "StandardHours"} <= ignored_cols


def test_eeoc_four_fifths_disparate_impact_and_bradford_factor_calculations() -> None:
    """Verify exact EEOC 80% Disparate Impact Ratio (DIR) and Bradford Factor (B = S^2 * D) calculations."""
    harness = HRHarness()
    rows = [
        # Female candidates: 1 of 4 hired (25% selection rate)
        {"employee_id": "E1", "gender": "Female", "hired": 1, "absence_spells": 1, "absence_days": 10},  # B = 1*10 = 10
        {"employee_id": "E2", "gender": "Female", "hired": 0, "absence_spells": 6, "absence_days": 6},   # B = 36*6 = 216 (High risk >= 200!)
        {"employee_id": "E3", "gender": "Female", "hired": 0, "absence_spells": 8, "absence_days": 10},  # B = 64*10 = 640 (High risk >= 200!)
        {"employee_id": "E4", "gender": "Female", "hired": 0, "absence_spells": 0, "absence_days": 0},   # B = 0
        # Male candidates: 4 of 5 hired (80% selection rate) -> DIR = 0.25 / 0.80 = 0.3125 (< 0.80 violation!)
        {"employee_id": "E5", "gender": "Male", "hired": 1, "absence_spells": 2, "absence_days": 3},     # B = 4*3 = 12
        {"employee_id": "E6", "gender": "Male", "hired": 1, "absence_spells": 1, "absence_days": 2},     # B = 2
        {"employee_id": "E7", "gender": "Male", "hired": 1, "absence_spells": 0, "absence_days": 0},     # B = 0
        {"employee_id": "E8", "gender": "Male", "hired": 1, "absence_spells": 2, "absence_days": 2},     # B = 8
        {"employee_id": "E9", "gender": "Male", "hired": 0, "absence_spells": 1, "absence_days": 1},     # B = 1
    ]

    profile = profile_tabular_data("recruiting_and_absenteeism_audit", rows)
    findings = harness.compute_real_data_findings(profile, sample_rows=rows)
    by_id = {f.finding_id: f for f in findings}

    # 1. Check EEOC DIR finding: 0.25 / 0.80 = 0.3125. R1 (Round-3): the comparison
    # cell is tiny (1/4 vs 4/5 hires) and Fisher's exact two-sided p=0.2063 > 0.05,
    # so the correct severity is now a warning ("INDICATIVE ONLY"), NOT a critical
    # violation - the old critical-on-tiny-cells behavior contradicted the sibling
    # small-protected-cell parity-noise finding and was fixed via significance testing.
    dir_finding = by_id["HR-FIND-EEOC-DIR-GENDER-HIRED"]
    assert dir_finding.severity == "warning"
    assert abs(float(dir_finding.metric_value) - 0.3125) < 1e-4
    assert "INDICATIVE ONLY" in dir_finding.interpretation
    assert "NOT statistically significant" in dir_finding.interpretation
    assert "p=0.2063" in dir_finding.interpretation
    assert "Fisher's exact" in dir_finding.interpretation

    # 2. Check Bradford Factor finding: max B = 8^2 * 10 = 640.0, 2 high-risk employees (E2=216, E3=640)
    bradford_finding = by_id["HR-FIND-BRADFORD-FACTOR"]
    assert bradford_finding.severity == "warning"
    assert float(bradford_finding.metric_value) == 640.0
    assert "2/9 employees" in bradford_finding.interpretation
    assert "E3 (B=640" in bradford_finding.interpretation


def test_compa_ratio_from_band_midpoint_and_hierarchy_cycle_edge_cases() -> None:
    """Verify Compa-Ratio calculation from base_pay / band_midpoint, dirty currency strings, and cycle detection."""
    harness = HRHarness()
    rows = [
        {
            "employee_id": "EMP_1",
            "manager_id": "EMP_2",
            "base_pay": "$72,000.00",
            "band_midpoint": "$100,000.00",  # compa_ratio = 0.72 (< 0.80 green-circle outlier)
            "gender": "Female",
        },
        {
            "employee_id": "EMP_2",
            "manager_id": "EMP_3",
            "base_pay": "$135,000.00",
            "band_midpoint": "$100,000.00",  # compa_ratio = 1.35 (> 1.20 red-circle outlier)
            "gender": "Male",
        },
        {
            "employee_id": "EMP_3",
            "manager_id": "EMP_1",  # 3-way cycle EMP_1 -> EMP_2 -> EMP_3 -> EMP_1!
            "base_pay": "($5,000.00)",  # Accounting parenthesis negative pay!
            "band_midpoint": "$100,000.00",
            "gender": "Male",
        },
    ]

    profile = profile_tabular_data("workday_compensation_hierarchy_extract", rows)
    gates = {g.gate_id: g for g in harness.evaluate_quality_gates(profile, sample_rows=rows)}
    assert gates["HR-GATE-04"].passed is False  # Negative base_pay ($5,000.00) in parentheses caught!
    assert gates["HR-GATE-06"].passed is False  # 3-hop cycle EMP_1 -> EMP_2 -> EMP_3 -> EMP_1 caught!

    findings = harness.compute_real_data_findings(profile, sample_rows=rows)
    compa_finding = next(f for f in findings if f.finding_id == "HR-FIND-COMPA-PAY-SPAN-AUDIT")
    assert compa_finding.severity == "critical"
    assert "outside [0.80, 1.20]" in compa_finding.interpretation
    assert "hierarchy cycle errors=" in compa_finding.interpretation

    # Also verify degenerate empty sample_rows does not crash
    empty_findings = harness.compute_real_data_findings(profile, sample_rows=[])
    assert len(empty_findings) == 1
    assert empty_findings[0].finding_id == "HR-FIND-SCHEMA-READINESS"
