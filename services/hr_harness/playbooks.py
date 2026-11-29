"""Deep domain knowledge playbooks for HR, Workforce & People Analytics data analysis.

Inspired by winning benchmarks on IBM HR Analytics Employee Attrition (IBM HR is a
FICTIONAL/synthetic dataset - accuracy on it proves detection, not real-world attrition
performance), Cox Proportional Hazards survival modeling, Mincer / Oaxaca-Blinder pay
equity audits, EEOC Uniform Guidelines (Four-Fifths / 80% Disparate Impact Rule), and
Bradford Factor workforce analytics.
"""

from __future__ import annotations

from typing import Any

from libs.harness_core.models import (
    AnalysisAngle,
    CompetitionInsight,
    CriticalityLevel,
    QualityGate,
)

SUB_DOMAINS: tuple[str, ...] = (
    "attrition_retention_and_survival",
    "compensation_pay_equity_and_rewards",
    "talent_acquisition_and_workforce_productivity",
)

# Keywords and weights for overall HR & People Analytics affinity detection
HR_AFFINITY_KEYWORDS: dict[str, float] = {
    "employee": 1.3,
    "employee_id": 1.5,
    "employee_number": 1.5,
    "employeenumber": 1.5,
    "attrition": 1.5,
    "turnover": 1.4,
    "tenure": 1.2,
    "tenure_years": 1.4,
    "years_in_role": 1.4,
    "salary": 1.2,
    "base_salary": 1.4,
    "salary_offered": 1.4,
    "monthly_income": 1.4,
    "monthlyincome": 1.4,
    "percent_salary_hike": 1.5,
    "percentsalaryhike": 1.5,
    "merit_hike_pct": 1.5,
    "compa_ratio": 1.6,
    "compensation": 1.3,
    "base_pay": 1.3,
    "band_midpoint": 1.4,
    "grade_midpoint": 1.5,
    "unvested_equity_usd": 1.5,
    "retention_bonus_usd": 1.5,
    "bonus": 1.0,
    "equity_grant": 1.2,
    "stock_option_level": 1.3,
    "promotion": 1.3,
    "promoted": 1.4,
    "years_at_company": 1.5,
    "yearsatcompany": 1.5,
    "years_in_current_role": 1.5,
    "yearsincurrentrole": 1.5,
    "years_since_last_promotion": 1.5,
    "yearssincelastpromotion": 1.5,
    "years_with_curr_manager": 1.5,
    "yearswithcurrmanager": 1.5,
    "total_working_years": 1.4,
    "performance_rating": 1.4,
    "potential_score": 1.4,
    "quota_attainment_pct": 1.4,
    "training_hours": 1.3,
    "manager_id": 1.3,
    "department": 1.1,
    "job_level": 1.3,
    "joblevel": 1.3,
    "job_family": 1.3,
    "job_role": 1.2,
    "jobrole": 1.2,
    "job_satisfaction": 1.4,
    "environment_satisfaction": 1.4,
    "work_life_balance": 1.4,
    "pay_grade": 1.4,
    "pay_band": 1.4,
    "headcount": 1.3,
    "hire_date": 1.3,
    "hired": 1.3,
    "stage_onsite_pass": 1.5,
    "offer_extended": 1.4,
    "termination": 1.3,
    "absenteeism": 1.4,
    "absence_spells": 1.5,
    "absence_days": 1.5,
    "bradford": 1.5,
    "overtime": 1.2,
    "safety_incident_flag": 1.2,
    "engagement": 1.1,
    "engagement_score": 1.4,
    "enps": 1.4,
    "enps_score": 1.5,
    "recruiting": 1.3,
    "applicant": 1.2,
    "candidate": 1.2,
    "candidate_id": 1.4,
    "requisition": 1.3,
    "requisition_id": 1.5,
    "time_to_fill": 1.5,
    "time_to_hire": 1.5,
    "offer_accepted": 1.4,
    "span_of_control": 1.5,
    "workforce": 1.3,
    "hris": 1.5,
    "workday": 1.4,
    "successfactors": 1.4,
    "hourly_rate": 1.3,
    "contractor": 1.2,
    "gig": 1.2,
    "worker_id": 1.3,
}

# Sub-domain keyword signatures
SUB_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "attrition_retention_and_survival": (
        "attrition",
        "turnover",
        "voluntary_turnover",
        "regrettable_loss",
        "retention",
        "retention_bonus_usd",
        "unvested_equity_usd",
        "tenure",
        "tenure_years",
        "years_in_role",
        "years_at_company",
        "yearsatcompany",
        "years_in_current_role",
        "yearsincurrentrole",
        "years_since_last_promotion",
        "yearssincelastpromotion",
        "years_with_curr_manager",
        "yearswithcurrmanager",
        "total_working_years",
        "overtime",
        "burnout",
        "engagement",
        "engagement_score",
        "job_satisfaction",
        "environment_satisfaction",
        "work_life_balance",
        "distance_from_home",
        "enps",
        "enps_score",
        "flight_risk",
        "survival",
        "termination",
        "layoff",
        "rif",
        "reduction_in_force",
        "involuntary_termination",
        "workforce_reduction",
    ),
    "compensation_pay_equity_and_rewards": (
        "salary",
        "base_pay",
        "base_salary",
        "salary_offered",
        "monthly_income",
        "monthlyincome",
        "percent_salary_hike",
        "percentsalaryhike",
        "merit_hike_pct",
        "total_comp",
        "compensation",
        "compa_ratio",
        "band_midpoint",
        "grade_midpoint",
        "range_penetration",
        "pay_grade",
        "pay_band",
        "pay_equity",
        "merit_increase",
        "bonus",
        "stock_option",
        "stock_option_level",
        "rsu",
        "equity_grant",
        "mincer",
        "oaxaca",
        "gender_pay_gap",
        "hourly_rate",
        "daily_rate",
        "wage",
    ),
    "talent_acquisition_and_workforce_productivity": (
        "requisition",
        "requisition_id",
        "applicant",
        "candidate",
        "candidate_id",
        "recruiting",
        "stage_onsite_pass",
        "offer_extended",
        "hired",
        "time_to_fill",
        "time_to_hire",
        "offer_accepted",
        "offer_accept_rate",
        "interview",
        "selection_rate",
        "funnel",
        "quality_of_hire",
        "absenteeism",
        "bradford",
        "sick_days",
        "absence_days",
        "absence_spells",
        "safety_incident_flag",
        "training_hours",
        "quota_attainment_pct",
        "potential_score",
        "utilization",
        "span_of_control",
        "productivity",
        "revenue_per_employee",
        "gig",
        "contractor",
        "converted_to_fte",
        "performance_rating",
        "performancerating",
        "calibrated_rating",
        "review_cycle",
    ),
}

# Critical field pattern templates matched dynamically against DatasetProfile columns
CRITICAL_FIELD_PATTERNS: list[dict[str, Any]] = [
    {
        "field_pattern": r"(tenure|tenure_years|years_in_role|years_at_company|years_in_current_role|years_since_last_promotion|years_with_curr_manager|total_working_years|hire_date|service_months)",
        "keywords": (
            "tenure",
            "tenure_years",
            "years_in_role",
            "years_at_company",
            "yearsatcompany",
            "years_in_current_role",
            "yearsincurrentrole",
            "years_since_last_promotion",
            "yearssincelastpromotion",
            "years_with_curr_manager",
            "yearswithcurrmanager",
            "total_working_years",
            "totalworkingyears",
            "hire_date",
            "service_months",
            "months_of_service",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Tenure trajectory and career velocity metrics capture onboarding shock (0-12m), role stagnation "
            "(`years_in_current_role / years_at_company`), and promotion drought—the strongest drivers of voluntary attrition."
        ),
        "handling_instruction": (
            "Model tenure as right-censored survival data (`duration = tenure`, `event = is_attrition`) using Kaplan-Meier "
            "and Cox Proportional Hazards; engineer role stagnation ratio (`years_in_current_role / NullIf(years_at_company, 0)`) "
            "and manager stability ratio (`years_with_curr_manager / NullIf(years_at_company, 0)`)."
        ),
        "pitfalls": [
            "Treating active employees' current tenure as completed lifetime tenure (right-censoring survival bias).",
            "Using linear tenure terms without capturing the non-linear hazard peaks at months 6, 12, 24, and cliff-vesting milestones.",
        ],
    },
    {
        "field_pattern": r"(salary|base_pay|base_salary|salary_offered|monthly_income|percent_salary_hike|merit_hike_pct|total_comp|compensation|compa_ratio|band_midpoint|grade_midpoint|unvested_equity_usd|retention_bonus_usd|pay_grade|pay_band|merit_increase|bonus|stock_option|rsu|hourly_rate|wage)",
        "keywords": (
            "salary",
            "base_pay",
            "base_salary",
            "salary_offered",
            "monthly_income",
            "monthlyincome",
            "percent_salary_hike",
            "percentsalaryhike",
            "merit_hike_pct",
            "total_comp",
            "compensation",
            "compa_ratio",
            "band_midpoint",
            "grade_midpoint",
            "unvested_equity_usd",
            "retention_bonus_usd",
            "pay_grade",
            "pay_band",
            "merit_increase",
            "bonus",
            "stock_option",
            "stock_option_level",
            "rsu",
            "hourly_rate",
            "daily_rate",
            "wage",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Compensation structure and internal band alignment (`compa_ratio = base_pay / band_midpoint`) govern pay equity "
            "compliance, external market competitiveness, and compensation-driven turnover."
        ),
        "handling_instruction": (
            "Apply natural log transformation (`ln(base_pay)`) for Mincer / Oaxaca-Blinder pay equity regressions; compute "
            "`compa_ratio = base_pay / pay_band_midpoint`, range penetration `(pay - min) / (max - min)`, and peer-group "
            "salary z-score within `(job_family, job_level, geo_tier)` cells."
        ),
        "pitfalls": [
            "Comparing raw dollar salaries across levels, job families, or countries without normalizing via Compa-Ratio or fixed effects.",
            "Allowing zero or negative base salary data corruption to break log-wage regressions.",
        ],
    },
    {
        "field_pattern": r"(job_level|job_family|job_role|department|business_unit|location|geo_tier|work_mode|remote|exempt_status|business_travel)",
        "keywords": (
            "job_level",
            "joblevel",
            "job_family",
            "job_role",
            "jobrole",
            "department",
            "business_unit",
            "location",
            "geo_tier",
            "work_mode",
            "remote",
            "exempt_status",
            "business_travel",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Structural legitimate business factors required as conditioning strata for pay equity audits, promotion velocity "
            "benchmarks, and cohort attrition baselines."
        ),
        "handling_instruction": (
            "Use `(job_family, job_level, location)` as conditioning strata in pay equity models and compute cohort-relative "
            "features (e.g., employee overtime or salary relative to role-level median). Enforce k-anonymity (n >= 5) before "
            "reporting departmental slices."
        ),
        "pitfalls": [
            "Reporting engagement or attrition metrics on micro-teams (< 5 employees), breaching employee anonymity.",
            "Omitting job level and job family controls in pay gap regressions (Simpson's Paradox).",
        ],
    },
    {
        "field_pattern": r"(performance_rating|potential_score|quota_attainment_pct|training_hours|safety_incident_flag|nine_box|promotion|overtime|engagement|engagement_score|job_satisfaction|environment_satisfaction|work_life_balance|enps|enps_score|absenteeism|sick_days|absence_days|absence_spells|bradford|pre_training_score|pre_assessment_score|baseline_score)",
        "keywords": (
            "performance_rating",
            "performancerating",
            "potential_rating",
            "potential_score",
            "quota_attainment_pct",
            "training_hours",
            "safety_incident_flag",
            "nine_box",
            "promotion",
            "overtime",
            "engagement",
            "engagement_score",
            "job_satisfaction",
            "jobsatisfaction",
            "environment_satisfaction",
            "work_life_balance",
            "enps",
            "enps_score",
            "absenteeism",
            "sick_days",
            "absence_days",
            "absence_spells",
            "bradford",
            "pre_training_score",
            "pre_assessment_score",
            "baseline_score",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Behavioral, workload, and performance signals separate regrettable high-performer attrition from low-performer "
            "turnover and quantify burnout (`overtime` + `Bradford Factor B = S^2 * D`)."
        ),
        "handling_instruction": (
            "Interact `performance_rating` with `compa_ratio` to flag underpaid high-performers (critical flight risk); "
            "compute Bradford Factor `B = (absence_spells ** 2) * total_days_absent` and rolling overtime intensity."
        ),
        "pitfalls": [
            "Treating all attrition equally without stratifying by `Regrettable High-Performer` vs `Non-Regrettable` turnover.",
            "Ignoring manager rater-leniency bias across departments when comparing raw performance scores.",
        ],
    },
    {
        "field_pattern": r"(attrition|is_attrition|turnover|voluntary_turnover|left_company|event_observed|stage_onsite_pass|offer_extended|offer_accepted|hired|promoted|selected|target|certification_passed|passed_certification|course_completed)",
        "keywords": (
            "attrition",
            "is_attrition",
            "turnover",
            "voluntary_turnover",
            "left_company",
            "event_observed",
            "stage_onsite_pass",
            "offer_extended",
            "offer_accepted",
            "hired",
            "promoted",
            "selected",
            "target",
            "certification_passed",
            "passed_certification",
            "course_completed",
        ),
        "criticality": CriticalityLevel.MANDATORY,
        "reason": (
            "Primary outcome indicator for employee turnover/survival modeling, promotion equity, or talent acquisition funnel conversion."
        ),
        "handling_instruction": (
            "Separate Voluntary vs Involuntary attrition (predict only Voluntary turnover for retention interventions); "
            "pair binary event flag with `tenure` duration for Cox Proportional Hazards modeling and evaluate PR-AUC & C-index."
        ),
        "pitfalls": [
            "Mixing involuntary layoffs/terminations-for-cause with voluntary resignations in the same predictive target.",
        ],
    },
    {
        "field_pattern": r"(employee_id|employee_number|emp_id|worker_id|person_id|manager_id|supervisor_id|requisition_id|candidate_id)",
        "keywords": (
            "employee_id",
            "employee_number",
            "employeenumber",
            "emp_id",
            "worker_id",
            "person_id",
            "manager_id",
            "supervisor_id",
            "requisition_id",
            "candidate_id",
        ),
        "criticality": CriticalityLevel.RECOMMENDED,
        "reason": (
            "Entity and organizational hierarchy keys required for longitudinal worker panel grouping (`GroupKFold`), "
            "manager span-of-control calculation, and reporting-tree depth/cycle audits."
        ),
        "handling_instruction": (
            "Use `manager_id` to compute manager span-of-control (direct report count) and manager-level historical attrition "
            "rates (out-of-fold); use `employee_id`/`EmployeeNumber` strictly for longitudinal `GroupKFold` splitting. NEVER pass raw "
            "employee IDs into predictive models."
        ),
        "pitfalls": [
            "Allowing self-reporting loops (`employee_id == manager_id`) or cyclic manager chains to crash hierarchy traversals.",
            "Passing raw `employee_id` or `EmployeeNumber` integers as model features, leaking hire-date ordering.",
        ],
    },
    {
        "field_pattern": r"(gender|sex|race|ethnicity|age|age_group|disability|veteran_status)",
        "keywords": ("gender", "sex", "race", "ethnicity", "age", "age_group", "disability", "veteran_status"),
        "criticality": CriticalityLevel.RECOMMENDED,
        "reason": (
            "EEOC / OFCCP protected demographic attributes essential for Disparate Impact (Four-Fifths / 80% rule) and "
            "Adjusted Pay Equity auditing, but prohibited as direct scoring inputs in automated talent decisions. If "
            "protected attributes are absent from the extract, four-fifths / LL144 / pay-equity audits CANNOT be "
            "tested - an absent protected attribute is a fairness blind spot, not fairness."
        ),
        "handling_instruction": (
            "QUARANTINE from predictive attrition/hiring/promotion feature matrices (`X_train`); retain EXCLUSIVELY in an "
            "audit slice frame (`df_fairness_audit`) to test the EEOC 80% Disparate Impact Ratio and Oaxaca-Blinder pay equity gaps."
        ),
        "pitfalls": [
            "Feeding `gender`, `race`, or `age` directly into automated screening, promotion, or flight-risk scoring models.",
        ],
    },
]

# Fields that MUST be ignored, dropped, or quarantined due to post-termination leakage, PII, or noise
IGNORE_FIELD_PATTERNS: list[dict[str, Any]] = [
    {
        "field_pattern": r"(termination_date|termination_reason|exit_interview|exit_interview_score|severance|severance_amount|offboarding_status|rehire_eligibility|cobra_enrolled|last_working_day|notice_period_status)",
        "keywords": (
            "termination_date",
            "termination_reason",
            "exit_interview",
            "exit_interview_score",
            "severance",
            "severance_amount",
            "offboarding_status",
            "rehire_eligibility",
            "cobra_enrolled",
            "last_working_day",
            "notice_period_status",
        ),
        "criticality": CriticalityLevel.IGNORE_OR_DROP,
        "reason": (
            "100% POST-ATTRITION TARGET LEAKAGE: Exit interview scores, termination reasons, severance amounts, and "
            "offboarding dates only exist AFTER an employee has already resigned or been terminated."
        ),
        "handling_instruction": (
            "DROP IMMEDIATELY from all attrition/retention predictive models. Analyze only in retrospective post-exit "
            "descriptive root-cause summaries on the departed cohort."
        ),
        "pitfalls": [
            "Including `exit_interview_score`, `termination_reason`, or `severance_amount` yields fake 1.00 AUC in offline "
            "cross-validation because non-null values perfectly identify departed employees.",
        ],
    },
    {
        "field_pattern": r"(ssn|social_security|national_id|tax_id|passport_number|bank_account|iban|home_address|personal_phone|personal_email|full_name|employee_name|dob_exact|birth_date)",
        "keywords": (
            "ssn",
            "social_security",
            "national_id",
            "tax_id",
            "passport_number",
            "bank_account",
            "iban",
            "home_address",
            "personal_phone",
            "personal_email",
            "full_name",
            "employee_name",
            "dob_exact",
            "birth_date",
        ),
        "criticality": CriticalityLevel.IGNORE_OR_DROP,
        "reason": (
            "Highly sensitive employee PII (SSN, tax ID, payroll bank account, home address, full name) carries zero "
            "generalizable analytical value and creates severe GDPR / CCPA / HR privacy liability."
        ),
        "handling_instruction": (
            "Drop or cryptographic-hash all direct employee PII before analysis; convert exact `birth_date` to coarse "
            "`age_band` if required for fairness auditing, then drop raw dates."
        ),
        "pitfalls": [
            "Exposing unmasked employee names or SSNs in LLM prompts or individual-level risk tables.",
        ],
    },
    {
        "field_pattern": r"(employee_count_const|over_18_const|standard_hours_const|badge_uuid|row_id|record_id|hris_sync_ts|workday_row_guid)",
        "keywords": (
            "employee_count",
            "employeecount",
            "over18",
            "over_18",
            "standard_hours",
            "standardhours",
            "badge_uuid",
            "row_id",
            "record_id",
            "hris_sync_ts",
            "workday_row_guid",
        ),
        "criticality": CriticalityLevel.IGNORE_OR_DROP,
        "reason": (
            "Known zero-variance HRIS constants (e.g., IBM HR dataset `EmployeeCount=1`, `Over18='Y'`, `StandardHours=80`) "
            "and database surrogate UUIDs add noise without predictive signal. NOTE: IBM HR is a FICTIONAL/synthetic "
            "dataset - accuracy on it proves detection, not real-world attrition performance; these constant columns are "
            "its synthetic-benchmark fingerprint."
        ),
        "handling_instruction": (
            "Drop zero-variance administrative constants and HRIS export audit timestamps prior to feature engineering. "
            "When the IBM HR fingerprint (`EmployeeCount=1`, `StandardHours=80`, `Over18='Y'`) is present, label results "
            "as synthetic-benchmark validation only - IBM HR is FICTIONAL, so accuracy on it says nothing about "
            "real-world attrition."
        ),
        "pitfalls": [
            "Retaining IBM HR constant columns (`EmployeeCount`, `Over18`, `StandardHours`) without variance screening.",
        ],
    },
]

# Deep domain playbooks keyed by sub-domain
HR_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "attrition_retention_and_survival": {
        "title": "Workforce Attrition, Regrettable Turnover & Cox Tenure Survival Analytics",
        "description": (
            "End-to-end playbook for modeling voluntary employee turnover, handling right-censored active employee tenures "
            "via Kaplan-Meier and Cox Proportional Hazards, isolating career stagnation and manager span-of-control effects, "
            "and preventing post-termination target leakage."
        ),
        "core_kpis": [
            "Annualized Voluntary & Regrettable High-Performer Attrition Rate (%)",
            "Kaplan-Meier Survival Probability S(t) @ 6m, 12m, 24m, 36m & Cox Concordance Index (C-Index)",
            "Role Stagnation Ratio (`years_in_current_role / years_at_company`) & Promotion Velocity",
            "PR-AUC & Top-Decile Regrettable Flight-Risk Capture Rate",
            "Early Turnover / First-Year Onboarding Failure Rate (< 12 Months Tenure)",
        ],
        "regulatory_invariants": [
            "Strict quarantine of post-termination fields (`termination_date`, `exit_interview`, `severance_amount`, `termination_reason`).",
            "Protected demographic attributes (`gender`, `race`, `ethnicity`, `age`, `disability`) must NOT be used as direct inputs to individual flight-risk scores.",
            "Active employees must be treated as right-censored observations (`event = 0` at `t = current_tenure`), never as completed tenures.",
        ],
        "workflow": [
            "Post-Termination Leakage Quarantine: Scan and drop `termination_date`, `termination_reason`, `exit_interview_score`, `severance_amount`, and `offboarding_status`.",
            "Target Stratification & Right-Censoring Setup: Separate Voluntary vs Involuntary turnover; define survival tuple `(duration = tenure, event = is_voluntary_attrition)` so active employees are properly right-censored.",
            "Career Velocity & Stagnation Engineering: Compute role stagnation ratio (`years_in_current_role / NullIf(years_at_company, 0)`), promotion drought (`years_since_last_promotion`), and manager stability ratio (`years_with_curr_manager / NullIf(years_at_company, 0)`).",
            "Compensation & Burnout Interaction Features: Compute peer-relative `compa_ratio`, flag underpaid high-performers (`performance_rating >= 4` and `compa_ratio < 0.90`), and interact `overtime` with commute/remote status and Bradford absenteeism.",
            "Manager & Organizational Hierarchy Audit: Validate manager reporting tree for self-loops/cycles, compute manager span-of-control, and estimate out-of-fold manager historical attrition rate.",
            "Survival & Calibrated Flight-Risk Modeling: Fit Kaplan-Meier curves by cohort and Cox Proportional Hazards / monotonic GBDT models using `StratifiedGroupKFold`; audit predictions for EEOC 80% disparate impact across demographic groups.",
        ],
    },
    "compensation_pay_equity_and_rewards": {
        "title": "Compensation Architecture, Mincer / Oaxaca-Blinder Pay Equity & Total Rewards Audit",
        "description": (
            "Rigorous econometrics and people-analytics playbook for statutory and internal pay equity audits, "
            "Compa-Ratio and Range Penetration analysis, and Oaxaca-Blinder decomposition of unadjusted vs adjusted pay gaps."
        ),
        "core_kpis": [
            "Compa-Ratio (`base_pay / pay_band_midpoint`) & Range Penetration (`(pay - band_min) / (band_max - band_min)`)",
            "Unadjusted vs Adjusted Log-Pay Gap (%) & Statistical Significance (p-value / t-stat)",
            "Oaxaca-Blinder Explained (Endowments: Level/Role/Tenure/Geo) vs Unexplained Pay Gap Share",
            "Pay-for-Performance Elasticity (Merit/Bonus Lift per Performance Rating Tier)",
            "Out-of-Band Red-Circle (> Band Max) & Green-Circle (< Band Min) Headcount %",
        ],
        "regulatory_invariants": [
            "Base salary, hourly rate, and total compensation must be strictly positive (> 0); Compa-Ratio must reside within plausible band bounds [0.30, 3.00].",
            "Pay equity regressions must control for legitimate business factors (`job_level`, `job_family`, `location/geo_tier`, `tenure`, `performance_rating`) before testing protected group indicators - and every control (especially `performance_rating`) must itself be tested for neutrality before inclusion (OFCCP Directive 2018-05 tainted-control rule).",
            "EU Pay Transparency Directive 2023/970: report the gender pay gap, MEDIAN gap, and proportions in each quartile pay band per category of workers; any gap >= 5% in a category that cannot be justified by objective gender-neutral criteria and is not remedied within 6 months triggers a joint pay assessment with worker representatives. Transposition deadlines differ per member state (most missed the 7 Jun 2026 deadline) - treat the 5% trigger and reporting dates as directive text to be confirmed per country, never hard-coded.",
            "Small-cell k-anonymity enforcement: suppress raw compensation averages for any demographic or department cell with `< 5` employees.",
        ],
        "workflow": [
            "Compensation Hygiene & Currency/FTE Normalization: Verify positive non-zero `base_pay`/`total_comp`, normalize part-time salaries to 1.0 FTE annual equivalent, and validate `compa_ratio` bounds.",
            "Band Alignment & Green/Red Circle Audit: Compute `compa_ratio = base_pay / band_midpoint` and `range_penetration`; flag under-band (< 0.80 Compa-Ratio) and over-band (> 1.20 Compa-Ratio) outliers.",
            "Mincer Log-Salary Regression: Estimate `ln(base_pay) ~ job_level + job_family + geo_tier + tenure + performance_rating + protected_group` with heteroskedasticity-robust (HC3) standard errors.",
            "Oaxaca-Blinder Two-Fold Decomposition: Partition raw pay differences into the Explained structural component (differences in level, role, tenure, location) and the Unexplained residual component requiring remediation.",
            "Individual Remediation Identification: Flag employees with negative studentized residuals exceeding `-1.96 SD` below their `(job_family, job_level, geo_tier)` peer predicted pay and calculate budget-to-cure.",
            "k-Anonymity & Governance Reporting: Mask summary cells with `< 5` employees and verify total rewards parity across base, bonus, and equity grants.",
        ],
    },
    "talent_acquisition_and_workforce_productivity": {
        "title": "Talent Acquisition Funnel, EEOC Adverse Impact & Workforce Productivity / Absenteeism",
        "description": (
            "Recruiting pipeline efficiency, EEOC Uniform Guidelines Four-Fifths (80%) adverse impact testing across selection "
            "stages, Bradford Factor absenteeism disruption scoring, and organizational span-of-control optimization."
        ),
        "core_kpis": [
            "EEOC Disparate Impact Ratio (`DIR = min_group_selection_rate / max_group_selection_rate`, threshold >= 0.80 - an UGESP employment-law screening convention, not a legal finding)",
            "Time-to-Fill / Time-to-Hire (Days), Pass-Through Conversion Rate & Offer Acceptance Rate (%)",
            "First-Year Quality-of-Hire (90-Day / 1-Year Retention & First-Cycle Performance Rating)",
            "Bradford Factor Absenteeism Score (`B = S^2 * D`) & Lost Workday Rate (%)",
            "Manager Span-of-Control (Direct Reports per Manager) & Organizational Layer Depth",
        ],
        "regulatory_invariants": [
            "EEOC Four-Fifths (80%) Rule: selection rate for any protected group across application -> interview -> offer -> hire stages must be at least 80% of the highest-selected group, paired with a significance test (Fisher's exact for small cells; two-proportion z / 2-SD for large samples) before any finding is treated as a violation. Report DIR with per-group counts and the test p-value - never a bare ratio; the 0.80 cut is an UGESP employment-law screening convention, not a legal finding, and jurisdiction matters (US-ECOA effects test removed 2026-07-21; FHA/state/EU differ - EU indirect-discrimination case law has no 0.80 rule).",
            "NYC Local Law 144 (AEDT): annual bias audit by an INDEPENDENT auditor computing selection/scoring rates and impact ratios separately for sex, race/ethnicity, and intersectional sex x race categories, with per-category counts and unknown-category tallies; categories < 2% of data may be excluded only with justification. LL144 requires an independent bias AUDIT - there is no pass/fail ratio in the law (the 0.80 cut is borrowed UGESP convention); 18/391 in-scope employers posted audits (FAccT 2024) - analysis output is evidence for the audit, never an LL144 compliance statement.",
            "EU AI Act: employment/worker-management AI (recruitment, evaluation, promotion, termination, monitoring) is Annex III high-risk; obligations apply from 2027-12-02 (was 2026-08-02; Digital Omnibus Reg. (EU) 2026/1744 - verify in the Official Journal). Art. 10(2)(f)-(g) requires examination of possible biases in training/validation/testing data; GDPR Art. 9 / Art. 4a permit processing special-category data strictly for bias detection/correction under safeguards - hold protected attributes in a segregated audit frame.",
            "Organizational reporting hierarchy (`employee_id -> manager_id`) must form a valid Directed Acyclic Graph (DAG) with zero self-loops or cycles.",
        ],
        "workflow": [
            "Funnel Stage & Timestamp Integrity Check (HR-GATE-07): Validate monotonic progression across `applied_date <= screen_date <= interview_date <= offer_date <= hire_date`; flag reversed stages, negative inter-stage intervals, and hires with missing earlier stages before any funnel metric is computed.",
            "EEOC Four-Fifths (80%) Adverse Impact Audit: Compute stage-by-stage selection rates by demographic group, flag any stage where `SelectionRate_minority / SelectionRate_majority < 0.80`, and confirm with Fisher's exact (small cells) / two-proportion z (n >= 30) significance tests - an insignificant ratio on tiny cells is parity noise, not a violation. Report DIR with group counts and the p-value (never a bare ratio); the 0.80 threshold is an UGESP screening convention, not a legal finding. If protected attributes are absent from the extract, four-fifths/LL144 audits CANNOT be tested - collect them for the audit frame rather than concluding 'fair'.",
            "Recruiting Bottleneck & Offer Drop-Off Analysis: Model Time-to-Fill drivers and offer decline probability as a function of compensation delta (`offered_compa_ratio`), stage latency, and work mode.",
            "Bradford Factor Absenteeism & Burnout Scoring: Compute `Bradford_Factor = (absence_spells ** 2) * total_days_absent` per employee to distinguish frequent short-term disruptive absences from single long-term medical leaves.",
            "Organizational Span-of-Control & Hierarchy DAG Audit: Traverse `employee_id -> manager_id` graph to detect cycles, flag micro-managers (span < 3) or overloaded managers (span > 15), and measure org depth.",
        ],
    },
}

# 6 High-impact HR & People Analytics analysis angles
HR_ANALYSIS_ANGLES: list[AnalysisAngle] = [
    AnalysisAngle(
        angle_id="HR-ANG-01",
        title="Cox Proportional Hazards Tenure Survival & Right-Censored Attrition Analysis",
        business_question=(
            "At what tenure milestones (6m, 12m, 24m, 36m+) does voluntary attrition hazard peak, and which career "
            "stagnation or workload factors accelerate regrettable high-performer turnover?"
        ),
        methodology=(
            "Formulate retention as a right-censored survival problem `(duration = tenure, event = is_voluntary_attrition)`; "
            "estimate non-parametric Kaplan-Meier survival curves across job families and fit a semi-parametric Cox "
            "Proportional Hazards model incorporating role stagnation (`years_in_current_role / tenure`), promotion drought, "
            "and overtime intensity."
        ),
        statistical_or_domain_checks=[
            "Verify active employees are coded as right-censored (`event = 0`), never dropped or treated as completed tenure.",
            "Test proportional hazards assumption via Schoenfeld residuals.",
            "Stratify hazard ratios by Regrettable High-Performer (`performance_rating >= 4`) vs overall workforce.",
        ],
        key_metrics=[
            "Kaplan-Meier Survival Rate S(t) @ 12m, 24m, 36m",
            "Cox Hazard Ratios (HR) & Concordance Index (C-Index)",
            "Regrettable High-Performer Annualized Turnover Rate",
            "Median Survival Tenure by Cohort",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="HR-ANG-02",
        title="Mincer Log-Wage & Oaxaca-Blinder Pay Equity Decomposition",
        business_question=(
            "Do statistically significant compensation disparities exist across gender, race/ethnicity, or age cohorts "
            "after controlling for legitimate business factors (job level, job family, location, tenure, performance)?"
        ),
        methodology=(
            "Fit a Mincer log-salary model `ln(base_pay) ~ job_level + job_family + location + tenure + performance_rating + protected_group` "
            "with HC3 robust standard errors, and apply Oaxaca-Blinder two-fold decomposition to separate the raw pay gap "
            "into structural Endowment effects (explained) vs Coefficient/unexplained pay equity gaps."
        ),
        statistical_or_domain_checks=[
            "Check covariate balance and common support across `(job_family, job_level, location)` strata.",
            "Identify employees with studentized residuals < -1.96 SD for targeted equity remediation adjustments.",
            "Verify k-anonymity (cell size >= 5) before publishing any sub-group pay gap.",
        ],
        key_metrics=[
            "Unadjusted vs Adjusted Pay Gap (%) & Robust p-value",
            "Oaxaca-Blinder Explained vs Unexplained Gap Share (%)",
            "Mean & Median Compa-Ratio by Cohort",
            "Remediation Headcount & Total Budget-to-Cure ($)",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="HR-ANG-03",
        title="EEOC Four-Fifths (80%) Disparate Impact Audit in Hiring & Promotion Funnels",
        business_question=(
            "Do talent acquisition selection rates or internal promotion rates exhibit adverse impact against any protected "
            "demographic group under the EEOC Uniform Guidelines Four-Fifths (80%) Rule?"
        ),
        methodology=(
            "Calculate selection/pass-through rates `SR_g = Passed_g / Applied_g` for each demographic group `g` at every "
            "funnel stage (Application -> Screen -> Interview -> Offer -> Hire, or Eligible -> Promoted); compute the "
            "Disparate Impact Ratio `DIR = SR_protected / SR_highest` and two-proportion z-test / Fisher's exact p-value."
        ),
        statistical_or_domain_checks=[
            "Flag any funnel stage or promotion cycle where `DIR < 0.80` and the difference exceeds 2.0 standard deviations.",
            "Confirm protected attributes are excluded from automated resume/promotion scoring model inputs.",
            "Report DIR with group n, favorable counts and the Fisher's exact / two-proportion z p-value - never a bare ratio; the 0.80 threshold is an EEOC UGESP employment-law screening convention, not a legal finding (jurisdiction matters: US-ECOA effects test removed 2026-07-21; FHA/state/EU differ - EU indirect discrimination uses case-law tests with no 0.80 rule).",
            "If protected attributes are absent from the extract, state that four-fifths / LL144 audits CANNOT be tested - keep the column for TESTING (audit frame), drop it only from training.",
        ],
        key_metrics=[
            "Disparate Impact Ratio (DIR vs 0.80 UGESP screening convention)",
            "Two-Standard-Deviation Z-Score & Fisher's Exact p-value",
            "Stage-by-Stage Funnel Pass-Through Conversion Rate",
            "Controlled Promotion Velocity Parity Ratio",
        ],
        priority=1,
    ),
    AnalysisAngle(
        angle_id="HR-ANG-04",
        title="Career Stagnation, Compa-Ratio Compression & High-Performer Flight Risk Matrix",
        business_question=(
            "Where is wage compression (`compa_ratio < 0.90` despite high tenure/performance) or promotion stagnation "
            "(`years_in_current_role / total_tenure > 0.75`) putting top talent at immediate risk of departure?"
        ),
        methodology=(
            "Cross-tabulate employees across a 9-Box Performance/Potential or Performance-by-Compa-Ratio matrix; compute "
            "`stagnation_ratio = years_in_current_role / NullIf(years_at_company, 0)` and `promotion_lag = years_since_last_promotion`, "
            "and rank active high-performers by out-of-fold predicted attrition hazard."
        ),
        statistical_or_domain_checks=[
            "Test for salary compression where new hires enter at higher Compa-Ratios than tenured incumbents in the same grade.",
            "Audit performance rating distributions across managers for rater inflation/deflation.",
        ],
        key_metrics=[
            "High-Performer Under-Market Compression Rate (% with Rating >= 4 & Compa-Ratio < 0.90)",
            "Role Stagnation Ratio & Mean Years Since Last Promotion",
            "Pay-for-Performance Slope (Compa-Ratio & Merit Lift per Rating Point)",
            "Top-Decile Flight Risk Concentration in Critical Roles",
        ],
        priority=2,
    ),
    AnalysisAngle(
        angle_id="HR-ANG-05",
        title="Bradford Factor Absenteeism, Overtime Burnout & Workload Sustainability",
        business_question=(
            "Are frequent short-duration unplanned absences and sustained overtime hours signaling team burnout and "
            "preceding voluntary resignation?"
        ),
        methodology=(
            "Compute the Bradford Factor `B = S^2 * D` (where `S` = number of distinct absence spells/instances and `D` = "
            "total days absent over 52 weeks) alongside rolling overtime hours/pct; correlate burnout clusters with "
            "subsequent 6-month voluntary turnover and eNPS drops."
        ),
        statistical_or_domain_checks=[
            "Apply standard Bradford action thresholds (`B >= 50` formal review flag, `B >= 200` high disruption, `B >= 500` critical).",
            "Distinguish protected FMLA/medical/parental leave from unplanned short-spell absenteeism.",
        ],
        key_metrics=[
            "Bradford Factor Score (`B = S^2 * D`) Distribution",
            "Overtime Participation Rate & Hours per FTE",
            "Burnout-Driven Turnover Lift (High Overtime + High Bradford vs Baseline)",
            "Employee Net Promoter Score (eNPS) & Engagement Delta",
        ],
        priority=2,
    ),
    AnalysisAngle(
        angle_id="HR-ANG-06",
        title="Manager Span-of-Control, Reporting Hierarchy Health & Micro-Team Privacy Audit",
        business_question=(
            "How does manager span-of-control and leadership stability impact team retention, and is the organizational "
            "reporting hierarchy free of structural cycles and k-anonymity violations?"
        ),
        methodology=(
            "Construct the organizational directed graph `employee_id -> manager_id`; verify acyclic tree topology, compute "
            "direct report `span_of_control` and hierarchy depth per manager, segment retention by span buckets "
            "(<3 under-utilized, 5-10 optimal, >15 over-stretched), and audit team sizes for `k >= 5` reporting anonymity."
        ),
        statistical_or_domain_checks=[
            "Check for self-loops (`employee_id == manager_id`) and cycle paths (`A -> B -> A`).",
            "Verify all department/manager reporting slices have `n >= 5` respondents before surfacing engagement or turnover scores.",
        ],
        key_metrics=[
            "Manager Span-of-Control (Median, % < 3, % > 15 Direct Reports)",
            "Manager-Level Attrition Variance (ICC / Random-Effects Share)",
            "Organizational Layer Depth & Cycle Error Count",
            "k-Anonymity Compliant Reporting Coverage (%)",
        ],
        priority=2,
    ),
]

# 6 Mandatory Quality Gates for automated HR dataset validation
HR_QUALITY_GATES: list[QualityGate] = [
    QualityGate(
        gate_id="HR-GATE-01",
        name="Post-Termination Target Leakage Blocker Gate",
        severity="blocker",
        check_description=(
            "Scans dataset schema for post-attrition or offboarding columns (`termination_date`, `termination_reason`, "
            "`exit_interview`, `exit_interview_score`, `severance`, `severance_amount`, `offboarding_status`, "
            "`rehire_eligibility`, `cobra_enrolled`) that are only populated after an employee leaves."
        ),
        validation_logic=(
            "Fail if any column name matches post-termination offboarding, exit interview, or severance tokens."
        ),
        remediation=(
            "Drop all post-termination columns (`termination_date`, `exit_interview_score`, `termination_reason`, "
            "`severance_amount`, `offboarding_status`) from predictive attrition feature matrices immediately."
        ),
    ),
    QualityGate(
        gate_id="HR-GATE-02",
        name="Protected Attribute Direct Feature & EEOC Four-Fifths (80%) Disparate Impact Gate",
        severity="warning",
        check_description=(
            "Detects protected demographic attributes (`gender`, `sex`, `race`, `ethnicity`, `age`, `disability`, "
            "`veteran_status`) to prevent direct usage as predictive model inputs AND checks sample selection/promotion/attrition "
            "rates for EEOC Four-Fifths (< 80%) disparate impact."
        ),
        validation_logic=(
            "Flag if protected demographic columns are present without fairness quarantine or if sample selection/outcome "
            "rates across protected groups fall below the EEOC UGESP 0.80 four-fifths screening convention - an "
            "employment-law screening convention, not a legal finding (jurisdiction matters: US-ECOA effects test "
            "removed 2026-07-21; FHA/state/EU differ) - with group counts and the significance p-value reported "
            "alongside the ratio, never a bare ratio."
        ),
        remediation=(
            "Remove protected attributes from predictive model inputs (`X`), hold them in an audit-only dataframe, and "
            "enforce EEOC Four-Fifths (`DIR >= 0.80`) disparate impact testing on model predictions and funnel stages, "
            "reporting per-group counts and Fisher's exact / two-proportion z p-values with every DIR. If protected "
            "attributes are absent, four-fifths/LL144 audits cannot be tested - collect them for the audit frame."
        ),
    ),
    QualityGate(
        gate_id="HR-GATE-03",
        name="Right-Censored Tenure Survival Bias Warning Gate",
        severity="warning",
        check_description=(
            "Checks whether the dataset pairs a tenure/service-duration column with both active (`attrition=0`) and departed "
            "(`attrition=1`) employees, warning against naive OLS regressions on tenure or ignoring right-censoring."
        ),
        validation_logic=(
            "Detect presence of both tenure (`tenure`, `years_at_company`, `hire_date`) and attrition/turnover target where "
            "active censored employees (`attrition == 0`) are present without explicit survival censoring specification."
        ),
        remediation=(
            "Treat active employees (`attrition == 0`) as right-censored observations in Kaplan-Meier and Cox Proportional "
            "Hazards survival models; never compute 'average completed tenure' by averaging active and terminated employees together."
        ),
    ),
    QualityGate(
        gate_id="HR-GATE-04",
        name="Compensation Outliers & Non-Positive Salary / Compa-Ratio Blocker Gate",
        severity="blocker",
        check_description=(
            "Verifies that salary, base pay, total compensation, hourly wage, and compa-ratio columns contain strictly "
            "positive values (`> 0`) and that compa-ratios reside within valid `[0.30, 3.00]` bounds."
        ),
        validation_logic=(
            "Inspect numeric values in `salary`, `base_pay`, `total_comp`, `hourly_rate`, `wage`, and `compa_ratio` columns; "
            "fail if any pay/compa value `<= 0` or if `compa_ratio < 0.30` or `> 3.00`."
        ),
        remediation=(
            "Quarantine records with zero or negative base pay/salary; normalize part-time FTE and currency scales before "
            "computing `ln(base_pay)` or `compa_ratio = base_pay / band_midpoint`."
        ),
    ),
    QualityGate(
        gate_id="HR-GATE-05",
        name="Small-Cell Anonymity / k-Anonymity (< 5 Employees) Privacy Gate",
        severity="warning",
        check_description=(
            "Audits dataset row count, metadata `min_cell_size`, and department/group sample counts to warn when cell sizes "
            "fall below the `k = 5` employee anonymity threshold."
        ),
        validation_logic=(
            "Warn if `0 < profile.row_count < 5`, `metadata.get('min_cell_size', 5) < 5`, or any department/role group in "
            "`sample_rows` (when `len(sample_rows) >= 5`) has fewer than 5 employees in aggregated reporting slices."
        ),
        remediation=(
            "Enforce k-anonymity (`k >= 5`): suppress or roll up any department, manager, or demographic slice containing "
            "fewer than 5 employees before surfacing engagement, compensation, or attrition metrics."
        ),
    ),
    QualityGate(
        gate_id="HR-GATE-06",
        name="Span-of-Control & Organizational Hierarchy Cycle Check Gate",
        severity="blocker",
        check_description=(
            "Validates the `employee_id -> manager_id` reporting hierarchy in `sample_rows` for self-reporting loops "
            "(`employee_id == manager_id`) and cyclic reporting chains (`A -> B -> A`)."
        ),
        validation_logic=(
            "Build directed reporting graph `manager_map[employee_id] = manager_id` from `sample_rows`; fail if any "
            "employee reports to themselves or belongs to a cycle."
        ),
        remediation=(
            "Break self-reporting loops (set CEO/root node `manager_id = None`) and resolve circular manager assignments "
            "in HRIS master data before computing span-of-control or org-tree rollups."
        ),
    ),
    QualityGate(
        gate_id="HR-GATE-07",
        name="Applicant Funnel Timestamp Monotonicity Gate",
        severity="blocker",
        check_description=(
            "Enforces monotonic progression across applicant-funnel stage timestamps: "
            "`applied_date <= screen_date <= interview_date <= offer_date <= hire_date` (or whichever stage "
            "columns the schema names). Detects reversed stages, negative inter-stage intervals, and "
            "records with a hire date but a missing/unparseable earlier stage. Declared for every HR "
            "payload; evaluated as a clean pass / not-applicable when the schema carries fewer than "
            "two funnel-stage date columns."
        ),
        validation_logic=(
            "Detect funnel-stage date columns (applied/screen/interview/offer/hire); with >= 2 stages, parse ISO "
            "(YYYY-MM-DD) and US (MM/DD/YYYY) values per row and fail on any later stage dated before an earlier "
            "stage; with < 2 stage columns, report PASSED / not-applicable (no multi-stage funnel to validate)."
        ),
        remediation=(
            "Reconcile ATS stage timestamps against the applicant-flow log before computing time-to-fill or "
            "stage-conversion metrics; out-of-order funnels are inadmissible as EEOC four-fifths / NYC LL144 "
            "applicant-flow evidence."
        ),
    ),
]

# Competition-proven and econometric benchmark insights for HR & People Analytics
HR_COMPETITION_INSIGHTS: list[CompetitionInsight] = [
    CompetitionInsight(
        source_competition_or_benchmark="Cox Proportional Hazards Survival Analysis vs. Naive Binary Attrition (IBM HR & Survival Benchmarks - IBM HR is FICTIONAL/synthetic: accuracy on it proves detection, not real-world attrition performance)",
        winning_technique=(
            "Formulate employee retention as right-censored time-to-event survival modeling `(duration = tenure, event = is_voluntary_attrition)` "
            "using Cox Proportional Hazards (`lifelines.CoxPHFitter`) or Accelerated Failure Time (XGBoost `survival:cox` / `survival:aft`), "
            "producing time-dependent survival curves S(t) at 6m, 12m, and 24m horizons."
        ),
        when_to_apply=(
            "Any workforce attrition or retention analysis where employees have varying hire dates and active employees are right-censored."
        ),
        anti_pattern_to_avoid=(
            "Treating binary `Attrition (Yes/No)` as a static time-agnostic label or comparing mean tenure of active vs terminated "
            "employees without right-censoring adjustment."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Oaxaca-Blinder & Mincer Log-Pay Equity Decomposition (OFCCP / EU Pay Transparency Econometric Standard)",
        winning_technique=(
            "Model `ln(base_pay)` controlling for legitimate structural factors (`job_level`, `job_family`, `geo_tier`, `tenure`, "
            "`performance_rating`) and apply two-fold Oaxaca-Blinder decomposition to isolate the structural Explained endowment effect "
            "from the Unexplained adjusted pay gap, flagging individuals with studentized residuals < -1.96 SD."
        ),
        when_to_apply=(
            "Annual compensation audits, gender/racial pay equity certifications, merit cycle calibration, and M&A band harmonization."
        ),
        anti_pattern_to_avoid=(
            "Reporting raw unadjusted median pay gaps without controlling for job level and job family (Simpson's Paradox) "
            "or including tainted post-discrimination variables without auditing promotion velocity parity."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Bradford Factor Absenteeism Disruption Scoring (Industrial Workforce & Operations Benchmarks)",
        winning_technique=(
            "Compute the Bradford Factor `B = S^2 * D`, where `S` is the total number of separate absence spells/instances and "
            "`D` is the total number of days of absence over a rolling 52-week window, interacting `B` with overtime hours "
            "to detect acute burnout prior to resignation."
        ),
        when_to_apply=(
            "Workforce scheduling, manufacturing/contact-center/healthcare shift reliability, and burnout-driven turnover early warning."
        ),
        anti_pattern_to_avoid=(
            "Summing total sick days `D` alone without counting spell frequency `S`, which falsely penalizes a single recovered "
            "10-day surgical leave (`B = 1^2 * 10 = 10`) equally to ten disruptive 1-day Monday/Friday absences (`B = 10^2 * 10 = 1000`)."
        ),
    ),
    CompetitionInsight(
        source_competition_or_benchmark="Kaggle IBM HR Analytics Employee Attrition Top Solutions (Career Stagnation & Relative Compa Features) - IBM HR is a FICTIONAL/synthetic dataset: accuracy on it proves detection, not real-world attrition performance",
        winning_technique=(
            "Engineer career velocity ratios: `stagnation_ratio = years_in_current_role / (years_at_company + 1e-5)`, "
            "`promotion_lag_ratio = years_since_last_promotion / (years_at_company + 1e-5)`, `manager_churn_velocity = "
            "years_with_curr_manager / (years_in_current_role + 1e-5)`, and role-level relative income (`monthly_income / median_income_by_job_level`), "
            "while dropping zero-variance constants (`Over18`, `EmployeeCount`, `StandardHours`)."
        ),
        when_to_apply=(
            "Tabular HRIS employee attrition prediction, high-performer flight-risk scoring, and talent review 9-Box calibration."
        ),
        anti_pattern_to_avoid=(
            "Feeding raw collinear year counts (`YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`) without "
            "ratio normalization, or leaking post-exit fields (`exit_interview_score`, `termination_reason`, `severance`)."
        ),
    ),
]
