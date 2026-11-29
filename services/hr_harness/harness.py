"""HR, Workforce & People Analytics Data Analysis Harness implementation."""

from __future__ import annotations

import math
import re
from typing import Any

from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.models import (
    AnalysisAngle,
    ColumnSchema,
    CompetitionInsight,
    CriticalityLevel,
    DatasetProfile,
    DomainFinding,
    FieldGuidance,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from services.hr_harness.playbooks import (
    CRITICAL_FIELD_PATTERNS,
    HR_AFFINITY_KEYWORDS,
    HR_ANALYSIS_ANGLES,
    HR_COMPETITION_INSIGHTS,
    HR_PLAYBOOKS,
    HR_QUALITY_GATES,
    IGNORE_FIELD_PATTERNS,
    SUB_DOMAIN_KEYWORDS,
    SUB_DOMAINS,
)

_POST_TERMINATION_LEAKAGE_TOKENS: tuple[str, ...] = (
    "termination_date",
    "termination_reason",
    "term_reason",
    "term_date",
    "exit_interview",
    "exit_interview_score",
    "exit_survey",
    "severance",
    "severance_amount",
    "severance_pay",
    "offboarding_status",
    "offboarding",
    "rehire_eligibility",
    "cobra_enrolled",
    "last_working_day",
    "notice_period_status",
)

_PROTECTED_ATTRIBUTE_TOKENS: tuple[str, ...] = (
    "gender",
    "sex",
    "race",
    "ethnicity",
    "age_group",
    "age_band",
    "disability",
    "disability_status",
    "veteran_status",
    "veteran",
    "marital_status",
    "maritalstatus",
    "religion",
    "sexual_orientation",
    "pregnancy",
    "national_origin",
    "age",
)

_TENURE_TOKENS: tuple[str, ...] = (
    "tenure",
    "tenure_years",
    "years_at_company",
    "yearsatcompany",
    "years_in_current_role",
    "yearsincurrentrole",
    "years_in_role",
    "service_years",
    "service_months",
    "months_of_service",
    "hire_date",
)

_ATTRITION_TARGET_TOKENS: tuple[str, ...] = (
    "attrition",
    "is_attrition",
    "turnover",
    "voluntary_turnover",
    "left_company",
    "is_terminated",
    "churned",
)

_SELECTION_OUTCOME_TOKENS: tuple[str, ...] = (
    "hired",
    "is_hired",
    "offer_accepted",
    "offer_extended",
    "stage_onsite_pass",
    "promoted",
    "is_promoted",
    "selected",
    "passed_screen",
    "shortlisted",
)

_SALARY_AND_PAY_TOKENS: tuple[str, ...] = (
    "salary",
    "base_pay",
    "base_salary",
    "salary_offered",
    "annual_salary",
    "monthly_income",
    "monthlyincome",
    "total_comp",
    "compensation",
    "hourly_rate",
    "hourlyrate",
    "daily_rate",
    "dailyrate",
    "monthly_rate",
    "monthlyrate",
    "wage",
)

_BAND_MIDPOINT_TOKENS: tuple[str, ...] = (
    "band_midpoint",
    "grade_midpoint",
    "pay_band_midpoint",
    "midpoint",
    "market_midpoint",
)

_COMPA_RATIO_TOKENS: tuple[str, ...] = (
    "compa_ratio",
    "comparatio",
)

_EMPLOYEE_ID_TOKENS: tuple[str, ...] = (
    "employee_id",
    "employee_number",
    "employeenumber",
    "emp_id",
    "worker_id",
    "person_id",
    "staff_id",
    "candidate_id",
)

_MANAGER_ID_TOKENS: tuple[str, ...] = (
    "manager_id",
    "supervisor_id",
    "reports_to",
    "reports_to_id",
    "mgr_id",
)

_ENTITY_AND_HIERARCHY_TOKENS: tuple[str, ...] = (
    *_EMPLOYEE_ID_TOKENS,
    *_MANAGER_ID_TOKENS,
    "requisition_id",
    "applicant_id",
)

_GROUP_SLICE_TOKENS: tuple[str, ...] = (
    "department",
    "dept",
    "team",
    "business_unit",
    "job_role",
    "jobrole",
    "job_family",
    "sup_org",
)

_ABSENCE_SPELLS_TOKENS: tuple[str, ...] = (
    "absence_spells",
    "absence_instances",
    "sick_spells",
    "unplanned_spells",
    "spells_count",
    "spells",
)

_ABSENCE_DAYS_TOKENS: tuple[str, ...] = (
    "absence_days",
    "sick_days",
    "days_absent",
    "total_days_absent",
    "unplanned_absence_days",
    "absent_days",
)

_OVERTIME_TOKENS: tuple[str, ...] = (
    "overtime",
    "over_time",
    "ot_flag",
    "is_overtime",
)

# Panel/longitudinal entity keys whose repeated values reveal multi-record employees
_PANEL_ENTITY_TOKENS: tuple[str, ...] = (
    *_EMPLOYEE_ID_TOKENS,
    "applicant_id",
)

# Episode-level absence duration columns (e.g., UCI `Absenteeism time in hours`)
_ABSENCE_HOURS_TOKENS: tuple[str, ...] = (
    "absenteeism_time_hours",
    "absenteeism_hours",
    "absence_hours",
    "hours_absent",
    "absent_hours",
    "lost_hours",
    "absenteeism_time",
)

# Performance / potential rating columns audited for manager rater-bias compression
_RATING_BIAS_TOKENS: tuple[str, ...] = (
    "performance_rating",
    "performancerating",
    "calibrated_rating",
    "potential_score",
    "potential_rating",
)

# Categorical-only protected attributes (numeric raw `age` excluded to avoid 1-row-per-age noise)
_CATEGORICAL_PROTECTED_TOKENS: tuple[str, ...] = (
    "gender",
    "sex",
    "race",
    "ethnicity",
    "age_group",
    "age_band",
    "disability",
    "disability_status",
    "veteran_status",
    "religion",
    "marital_status",
    "sexual_orientation",
    "national_origin",
)

# Candidate exact names for employee age used in impossible-value cross-checks
_AGE_EXACT_NAMES: tuple[str, ...] = ("age", "employee_age", "worker_age", "current_age")

# --- Round 5 (P0-4 HR side): outcome-column resolution ---------------------------------
# The core profiler (libs/harness_core/profiler.py) disambiguates the target from
# name tokens + VALUE evidence and publishes metadata['resolved_target'] (explicit
# 'target_column'/'target' metadata wins). HR engines consume that first; the
# local heuristic below is the fallback for hand-built profiles without profiler
# metadata, encoding the HR domain knowledge that resolved the real-data hijack:
# among target-token candidates prefer OUTCOME-NOUN columns (absent/absenteeism/
# leave/attrition/turnover/... + 'in hours' units) over KPI names containing
# 'target'/'score'/'rate' ('rate' is KPI-ish whenever a separate duration column
# exists). 'Hit target' (UCI Absenteeism performance KPI) must never win.

_HR_OUTCOME_NOUN_TOKENS: tuple[str, ...] = (
    *_ATTRITION_TARGET_TOKENS,
    "absent",
    "absenteeism",
    "absence",
    "leave",
    "sick",
    "separation",
    "resignation",
)

_HR_OUTCOME_HOURS_UNIT_TOKENS: tuple[str, ...] = ("hours", "hour", "hrs")

# KPI-flavored name tokens that make a 'target'-ish column a feature, not an outcome.
_HR_KPI_NOUN_TOKENS: tuple[str, ...] = ("target", "score", "rate", "kpi", "quota", "attainment")

# Exact ML target designators: 'target'/'y'/'label' alone name THE outcome; the KPI
# penalty above applies only to compound names like 'hit_target'/'sales_target'.
_HR_OUTCOME_EXACT_NAMES: frozenset[str] = frozenset({"target", "y", "label", "outcome"})

# Name-token candidate pool for the local heuristic (core resolution preferred).
_HR_TARGET_CANDIDATE_TOKENS: tuple[str, ...] = (
    *_ATTRITION_TARGET_TOKENS,
    *_ABSENCE_HOURS_TOKENS,
    *_ABSENCE_DAYS_TOKENS,
    *_ABSENCE_SPELLS_TOKENS,
    "target",
    "label",
    "y",
    "outcome",
    "class",
    "status",
    "absent",
    "absenteeism",
    "absence",
    "leave",
)

_CURRENCY_SYMBOLS: tuple[str, ...] = ("$", "€", "£", "¥", "₹")

# Post-outcome measurement columns (e.g., `post_training_score`) that only exist AFTER the event
_POST_OUTCOME_PREFIXES: tuple[str, ...] = ("post_", "follow_up_")

_POST_OUTCOME_EVENT_TOKENS: tuple[str, ...] = (
    *_SELECTION_OUTCOME_TOKENS,
    *_ATTRITION_TARGET_TOKENS,
    "certification_passed",
    "passed_certification",
    "course_completed",
    "training_effective",
    "is_effective",
)

# R5 (P1-6 HR side): '?' is the most common real-world sentinel for missingness
# (UCI Adult workclass 1,836 / occupation 1,843 / native_country 583 rows) but it
# is a plain string, not a null. Every HR missing-value scan must treat it (and
# the 'NA' family) as missing so sentinel cells never masquerade as categories,
# protected groups, or k-anonymity micro-cells.
_DIRTY_NULL_STRINGS: frozenset[str] = frozenset(
    {"", "?", "na", "n/a", "null", "none", "nan", "-", "--", "undefined", "missing"}
)

# Applicant-funnel stage ordering enforced by HR-GATE-07 (timestamp monotonicity):
# applied <= screened <= interviewed <= offered <= hired.
_FUNNEL_STAGE_TOKENS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("applied", ("applied_date", "application_date", "applied_at", "date_applied")),
    ("screened", ("screen_date", "screened_date", "screening_date", "phone_screen_date")),
    ("interviewed", ("interview_date", "interviewed_date", "interview_completed_date", "onsite_date")),
    ("offered", ("offer_date", "offered_date", "offer_extended_date", "offer_made_date")),
    ("hired", ("hire_date", "hired_date", "hired_on", "start_date", "onboarding_date")),
)

# EEOC four-fifths significance testing: Fisher's exact for small cells,
# two-proportion pooled z-test once both comparison cells reach n >= 30.
_DIR_SIGNIFICANCE_ALPHA = 0.05
_TWO_PROPORTION_Z_MIN_N = 30

# Round 7 (P1.10 / L11 F4-F6, F23; L07 F3-F4): the four-fifths (80%) rule is an
# EEOC UGESP employment-law SCREENING CONVENTION, not a legal finding, and
# jurisdiction matters. Attached to every DIR / AEDT emission so a bare 0.80
# ratio can never read as a verdict or a compliance claim.
_UGESP_CONVENTION_LABEL = (
    "EEOC UGESP employment-law screening convention - not a legal finding; jurisdiction "
    "matters (US-ECOA effects test removed 2026-07-21; FHA/state/EU differ)"
)

# Round 7 (P1.10 / L11 F7, F24; master-report section 3): NYC LL144 requires an
# INDEPENDENT bias audit and sets NO pass/fail ratio in the law - the 0.80 cut
# is borrowed UGESP convention. 18 of 391 in-scope employers posted audits
# (FAccT 2024), so this harness never markets its output as LL144 compliance.
_LL144_AUDIT_FRAMING = (
    "LL144 requires an independent bias AUDIT - there is no pass/fail ratio in the law "
    "(the 0.80 cut is borrowed EEOC UGESP convention); 18/391 in-scope employers posted "
    "audits (FAccT 2024) - this output is evidence for such an audit, not an LL144 "
    "compliance statement"
)

# Round 7 (P1.10 / L11 F10; L14 F16): EU AI Act employment/worker-management AI
# is Annex III high-risk; obligations apply from 2027-12-02 (amended from
# 2026-08-02 by the Digital Omnibus, Reg. (EU) 2026/1744 - verify EUR-Lex).
_EU_AI_ACT_ANNEX_III_NOTE = (
    "EU AI Act: employment/worker-management AI (recruitment, evaluation, promotion, "
    "termination, monitoring) is Annex III high-risk; obligations apply from 2027-12-02 "
    "(was 2026-08-02; Digital Omnibus Reg. (EU) 2026/1744 - verify in the Official Journal)"
)

# Empirical-Bayes shrinkage prior (pseudo-count k) and flag threshold for per-manager rater z-scores.
_RATER_SHRINKAGE_K = 5.0
_RATER_Z_FLAG = 1.96
_RATER_CENTRAL_MODAL_SHARE = 0.90


def _tokenize_identifier(name: str) -> set[str]:
    """Split a column or dataset identifier into normalized lowercase tokens and n-grams."""
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower().strip("_")
    parts = [p for p in re.split(r"[^a-z0-9]+", snake) if p]
    tokens = set(parts)
    tokens.add(snake)
    tokens.add(name.lower())
    for i in range(len(parts) - 1):
        tokens.add(f"{parts[i]}_{parts[i + 1]}")
    for i in range(len(parts) - 2):
        tokens.add(f"{parts[i]}_{parts[i + 1]}_{parts[i + 2]}")
    return tokens


def _matches_any_token(col_name: str, candidates: tuple[str, ...]) -> bool:
    """Return True if column name matches any candidate token or substring."""
    lower = col_name.lower()
    tokens = _tokenize_identifier(col_name)
    for cand in candidates:
        if cand in tokens:
            return True
        if len(cand) >= 5 and cand in lower:
            return True
    return False


def _parse_dirty_number(val: Any) -> float | None:
    """Parse clean or dirty numeric values including '$125,000.00', '(450.00)', and '14.5%'."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if isinstance(val, str):
        raw = val.strip()
        if raw.lower() in _DIRTY_NULL_STRINGS:
            return None
        is_paren_negative = raw.startswith("(") and raw.endswith(")")
        if is_paren_negative:
            raw = raw[1:-1].strip()
        cleaned = (
            raw.replace(",", "")
            .replace("$", "")
            .replace("€", "")
            .replace("£", "")
            .replace("%", "")
            .strip()
        )
        if not cleaned or cleaned.lower() in _DIRTY_NULL_STRINGS:
            return None
        try:
            fval = float(cleaned)
            if not math.isfinite(fval):
                return None
            return -abs(fval) if is_paren_negative else fval
        except ValueError:
            return None
    return None


def _extract_numeric_values(
    col: ColumnSchema,
    sample_rows: list[dict[str, Any]] | None = None,
) -> list[float]:
    """Collect finite numeric values for a column from sample_rows and col.sample_values."""
    raw_values: list[Any] = list(col.sample_values or [])
    if sample_rows:
        for row in sample_rows:
            if col.name in row:
                raw_values.append(row[col.name])

    nums: list[float] = []
    for val in raw_values:
        parsed = _parse_dirty_number(val)
        if parsed is not None:
            nums.append(parsed)
    return nums


def _normalize_binary_flag(val: Any) -> int | None:
    """Convert common binary representations (0/1, True/False, 'Yes'/'No') to 0 or 1."""
    if val is None:
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if val in (0, 1, 0.0, 1.0):
            return int(val)
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in ("1", "yes", "y", "true", "terminated", "left", "hired", "promoted", "accepted", "selected", "passed"):
            return 1
        if norm in ("0", "no", "n", "false", "active", "stayed", "rejected", "declined", "not_selected", "failed"):
            return 0
    return None


def _find_matching_column(
    row_keys: list[str],
    candidates: tuple[str, ...],
) -> str | None:
    """Return the first column key from row_keys matching candidates in priority order."""
    for cand in candidates:
        for key in row_keys:
            tokens = _tokenize_identifier(key)
            if cand in tokens or (len(cand) >= 5 and cand in key.lower()):
                return key
    return None


def _fisher_exact_two_sided_p(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact p-value for the 2x2 table [[a, b], [c, d]].

    Pure-stdlib hypergeometric tail sum via ``math.comb`` (no scipy):
    P(X=i) = C(k, i) * C(N-k, n1-i) / C(N, n1) with k = total successes and
    n1 = first-row (group) size; the two-sided p-value sums every outcome whose
    probability does not exceed the observed one (plus a tiny relative epsilon
    for float safety). Table orientation (which row is group 1) is irrelevant.
    """
    n1 = a + b
    n_total = a + b + c + d
    k = a + c
    if n1 <= 0 or n_total <= 0 or k <= 0 or k >= n_total:
        return 1.0
    denom = math.comb(n_total, n1)
    p_obs = math.comb(k, a) * math.comb(n_total - k, n1 - a) / denom
    eps = p_obs * 1e-9
    lo = max(0, n1 - (n_total - k))
    hi = min(n1, k)
    p_two = 0.0
    for i in range(lo, hi + 1):
        p_i = math.comb(k, i) * math.comb(n_total - k, n1 - i) / denom
        if p_i <= p_obs + eps:
            p_two += p_i
    return min(1.0, max(0.0, p_two))


def _two_proportion_z_p(x1: int, n1: int, x2: int, n2: int) -> float:
    """Two-sided pooled two-proportion z-test p-value (large-n companion to the 80% rule)."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    p_pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se <= 0.0:
        return 1.0
    z = abs(x1 / n1 - x2 / n2) / se
    return math.erfc(z / math.sqrt(2.0))


_DATE_ISO_RE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T ].*)?$")
_DATE_US_RE = re.compile(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})(?:[T ].*)?$")


def _parse_date_value(val: Any) -> tuple[int, int, int] | None:
    """Parse ISO (YYYY-MM-DD) or US (MM/DD/YYYY) date-like values into a comparable (y, m, d) tuple."""
    if val is None or isinstance(val, bool) or isinstance(val, (int, float)):
        return None
    s = str(val).strip()
    if not s or s.lower() in _DIRTY_NULL_STRINGS:
        return None
    m = _DATE_ISO_RE.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = _DATE_US_RE.match(s)
        if not m:
            return None
        mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31 and 1900 <= y <= 2100):
        return None
    return (y, mo, d)


def _median_presorted(sorted_vals: list[float]) -> float | None:
    """Median of an already-sorted list of values."""
    if not sorted_vals:
        return None
    m = len(sorted_vals)
    mid = m // 2
    if m % 2 == 1:
        return sorted_vals[mid]
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0


def _sample_sd(vals: list[float]) -> float:
    """Sample standard deviation (ddof=1); 0.0 for fewer than 2 values."""
    n = len(vals)
    if n < 2:
        return 0.0
    mean = sum(vals) / n
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))


def _resolve_outcome_column(
    profile: DatasetProfile,
    row_keys: list[str] | None = None,
) -> str | None:
    """P0-4 (HR side): resolve THE outcome column for HR engines (Bradford / imbalance / censoring).

    Resolution order:

    1. **Core disambiguation** — ``profile.metadata['resolved_target']`` (or the
       ``target_column`` / ``target`` aliases), published by the Round-5 profiler
       which combines name tokens with VALUE evidence: on the real UCI Absenteeism
       file it resolves 'Absenteeism time in hours' and rejects the KPI-named
       'Hit target'; on the (fictional/synthetic) IBM HR benchmark file it
       resolves 'Attrition'.
    2. **Local HR heuristic** (hand-built profiles without profiler metadata):
       among target-token candidates prefer outcome-noun columns
       (absent/absenteeism/leave/attrition/turnover/... + 'in hours' units) over
       KPI names containing 'target'/'score'/'rate'. Protected demographic
       columns are never candidates, exact designators ('target'/'y'/'label') get
       a bonus, and binary value shape adds evidence. A KPI-named column with no
       outcome-noun alternative resolves to None (silence over wrong guidance).
    """
    known = set(row_keys or [])
    known.update(col.name for col in profile.columns)
    meta = profile.metadata or {}
    for key in ("resolved_target", "target_column", "target"):
        val = meta.get(key)
        if isinstance(val, str) and val in known:
            return val

    best_col: str | None = None
    best_score = 0
    for col in profile.columns:
        tokens = _tokenize_identifier(col.name)
        if not tokens.intersection(_HR_TARGET_CANDIDATE_TOKENS):
            continue
        if _matches_any_token(col.name, _CATEGORICAL_PROTECTED_TOKENS):
            continue  # protected demographics are audit dimensions, never the modeled outcome
        score = 1
        if tokens.intersection(_HR_OUTCOME_NOUN_TOKENS):
            score += 2
        if tokens.intersection(_HR_OUTCOME_HOURS_UNIT_TOKENS):
            score += 1  # absence-duration outcome denominated in hours ('in hours' units)
        if col.name.strip().lower() in _HR_OUTCOME_EXACT_NAMES:
            score += 2  # exact ML target designator, not a KPI name collision
        elif tokens.intersection(_HR_KPI_NOUN_TOKENS):
            score -= 3  # 'Hit target'-style KPI names lose to outcome nouns
        if col.unique_count == 2:
            score += 1  # binary value shape: plausible event indicator
        if score > best_score:
            best_col, best_score = col.name, score
    return best_col


# Conventional Bradford Factor is day-denominated (B = S^2 * DAYS). Computing it on
# raw HOURS inflates the headline ~8x (real UCI Absenteeism: 6,154,658 = 113^2 x 482
# hours vs ~769,332 = 113^2 x 60.25 days at an 8-hour workday).
_BRADFORD_HOURS_PER_DAY = 8.0


def _absence_duration_unit(col_name: str, values: list[float]) -> tuple[str, float]:
    """Return (unit_label, units_per_workday) for an absence-duration column.

    A column is hours-typed when its NAME carries an hour token, or — for unnamed
    durations — when its VALUE scale exceeds a plausible single-episode day range
    (max > 24); day-tokened names are day-denominated. The returned divisor
    converts durations to days (hours / 8 at the standard workday; days / 1).
    """
    tokens = _tokenize_identifier(col_name)
    if tokens.intersection(("days", "day")):
        return ("days", 1.0)
    if tokens.intersection(_HR_OUTCOME_HOURS_UNIT_TOKENS):
        return ("hours", _BRADFORD_HOURS_PER_DAY)
    if values and max(values) > 24.0:
        return ("hours", _BRADFORD_HOURS_PER_DAY)  # value-scale pattern: hours, not days
    return ("days", 1.0)


class HRHarness(BaseIndustryHarness):
    """Domain-specific harness for HR, Workforce, Compensation Pay Equity & People Analytics."""

    industry = getattr(IndustryType, "HR", IndustryType.GENERAL)

    def __init__(self) -> None:
        if hasattr(IndustryType, "HR"):
            self.industry = IndustryType.HR

    def detect_affinity(self, profile: DatasetProfile) -> float:
        """Compute HR & People Analytics affinity score in [0.0, 1.0] based on schema keywords and semantics."""
        if hasattr(IndustryType, "HR"):
            self.industry = IndustryType.HR

        if not profile.columns and not profile.dataset_name:
            return 0.0

        col_names_lower = [c.name.lower() for c in profile.columns]

        has_banking_credit = any(
            any(k in c for k in ("fico", "days_past_due", "dpd", "credit_limit", "loan_amount", "chargeback"))
            for c in col_names_lower
        )
        has_accounting_gl = any("debit" in c for c in col_names_lower) and any(
            any(k in c for k in ("gl_account", "journal", "ledger", "voucher", "trial_balance"))
            for c in col_names_lower
        )
        has_clinical_ehr = any(
            any(k in c for k in ("icd10", "drg", "sofa_score", "sepsis", "patient_id", "spo2", "readmission"))
            for c in col_names_lower
        )
        has_supply_chain = any(
            any(k in c for k in ("sku", "on_hand_inventory", "reorder_point", "safety_stock", "otif", "lead_time"))
            for c in col_names_lower
        )
        has_ecommerce = any(
            any(k in c for k in ("cart", "checkout", "order_id", "gmv", "add_to_cart", "product_id"))
            for c in col_names_lower
        )

        raw_score = 0.0
        ds_tokens = _tokenize_identifier(profile.dataset_name)
        ds_lower = profile.dataset_name.lower()

        for kw, weight in HR_AFFINITY_KEYWORDS.items():
            if kw in ds_tokens or (len(kw) >= 5 and kw in ds_lower):
                if kw == "tenure" and has_banking_credit:
                    continue
                raw_score += 0.11 * weight

        if "hr" in ds_tokens or "people_analytics" in ds_tokens or "workforce" in ds_tokens:
            raw_score += 0.18

        matched_col_count = 0
        strong_hr_hits = 0
        strong_tokens = {
            "employee",
            "employee_id",
            "employee_number",
            "employeenumber",
            "attrition",
            "turnover",
            "tenure_years",
            "years_in_role",
            "salary",
            "base_salary",
            "salary_offered",
            "monthly_income",
            "monthlyincome",
            "percent_salary_hike",
            "percentsalaryhike",
            "merit_hike_pct",
            "compa_ratio",
            "compensation",
            "base_pay",
            "band_midpoint",
            "grade_midpoint",
            "unvested_equity_usd",
            "retention_bonus_usd",
            "promotion",
            "promoted",
            "years_at_company",
            "yearsatcompany",
            "years_in_current_role",
            "yearsincurrentrole",
            "years_since_last_promotion",
            "yearssincelastpromotion",
            "years_with_curr_manager",
            "yearswithcurrmanager",
            "performance_rating",
            "potential_score",
            "quota_attainment_pct",
            "training_hours",
            "manager_id",
            "job_level",
            "joblevel",
            "job_family",
            "job_role",
            "jobrole",
            "job_satisfaction",
            "pay_grade",
            "pay_band",
            "headcount",
            "hire_date",
            "hired",
            "stage_onsite_pass",
            "offer_extended",
            "termination",
            "absenteeism",
            "absence_spells",
            "absence_days",
            "bradford",
            "enps",
            "enps_score",
            "engagement_score",
            "recruiting",
            "candidate_id",
            "requisition",
            "requisition_id",
            "time_to_fill",
            "time_to_hire",
            "offer_accepted",
            "span_of_control",
            "hris",
            "workday",
            "successfactors",
        }

        for col in profile.columns:
            col_lower = col.name.lower()
            col_tokens = _tokenize_identifier(col.name)
            best_weight = 0.0
            best_kw = ""
            for kw, weight in HR_AFFINITY_KEYWORDS.items():
                if kw in col_tokens or (len(kw) >= 5 and kw in col_lower):
                    if kw == "tenure" and has_banking_credit and not any("employee" in c for c in col_names_lower):
                        continue
                    if kw == "utilization" and has_banking_credit:
                        continue
                    if weight > best_weight:
                        best_weight = weight
                        best_kw = kw

            if best_weight > 0.0:
                matched_col_count += 1
                raw_score += 0.18 * best_weight
                if best_kw in strong_tokens:
                    strong_hr_hits += 1

        if strong_hr_hits >= 2:
            raw_score += 0.22
        if strong_hr_hits >= 4:
            raw_score += 0.15

        if (
            has_banking_credit
            or has_accounting_gl
            or has_clinical_ehr
            or has_supply_chain
            or has_ecommerce
        ) and strong_hr_hits <= 1:
            raw_score *= 0.20

        return round(min(1.0, max(0.0, raw_score)), 4)

    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        """Classify the dataset into attrition_retention_and_survival, compensation_pay_equity_and_rewards, or talent_acquisition_and_workforce_productivity."""
        scores: dict[str, float] = {sd: 0.0 for sd in SUB_DOMAINS}
        ds_lower = profile.dataset_name.lower()
        ds_tokens = _tokenize_identifier(profile.dataset_name)

        for sd, kws in SUB_DOMAIN_KEYWORDS.items():
            for kw in kws:
                if kw in ds_tokens or (len(kw) >= 5 and kw in ds_lower):
                    scores[sd] += 1.5

        for col in profile.columns:
            col_lower = col.name.lower()
            col_tokens = _tokenize_identifier(col.name)
            for sd, kws in SUB_DOMAIN_KEYWORDS.items():
                for kw in kws:
                    if kw in col_tokens or (len(kw) >= 5 and kw in col_lower):
                        scores[sd] += 1.0

        best_sd = max(SUB_DOMAINS, key=lambda sd: scores[sd])
        if scores[best_sd] == 0.0:
            return "attrition_retention_and_survival"
        return best_sd

    def get_field_guidance(
        self, profile: DatasetProfile
    ) -> tuple[list[FieldGuidance], list[FieldGuidance]]:
        """Dynamically match dataset columns and return (what_is_critical, what_to_ignore) guidance."""
        what_to_ignore: list[FieldGuidance] = []
        ignored_column_names: set[str] = set()

        for spec in IGNORE_FIELD_PATTERNS:
            keywords: tuple[str, ...] = spec["keywords"]
            matched: list[str] = []
            for col in profile.columns:
                if _matches_any_token(col.name, keywords):
                    if _matches_any_token(col.name, _ENTITY_AND_HIERARCHY_TOKENS) and not _matches_any_token(
                        col.name, _POST_TERMINATION_LEAKAGE_TOKENS
                    ):
                        continue
                    matched.append(col.name)
                    ignored_column_names.add(col.name)

            what_to_ignore.append(
                FieldGuidance(
                    field_pattern=spec["field_pattern"],
                    matched_columns=matched,
                    criticality=spec["criticality"],
                    reason=spec["reason"],
                    handling_instruction=spec["handling_instruction"],
                    pitfalls=list(spec["pitfalls"]),
                )
            )

        protected_cols = [
            col.name
            for col in profile.columns
            if col.name not in ignored_column_names and _matches_any_token(col.name, _PROTECTED_ATTRIBUTE_TOKENS)
        ]
        if protected_cols:
            what_to_ignore.append(
                FieldGuidance(
                    field_pattern=r"(protected_attributes_direct_model_input_prohibition)",
                    matched_columns=protected_cols,
                    criticality=CriticalityLevel.IGNORE_OR_DROP,
                    reason=(
                        "Protected demographic attributes (gender, race, ethnicity, age, disability, veteran status) "
                        "must NOT be fed directly into predictive attrition, hiring, or promotion scoring models (Title VII / EEOC disparate treatment)."
                    ),
                    handling_instruction=(
                        "Drop from predictive feature matrix `X_train`; retain strictly in an off-model fairness audit frame "
                        "to evaluate EEOC Four-Fifths (80%) Disparate Impact and Oaxaca-Blinder pay equity."
                    ),
                    pitfalls=[
                        "Including protected attributes or close demographic proxies directly in automated talent decision models.",
                    ],
                )
            )

        constant_cols = [
            col.name
            for col in profile.columns
            if profile.row_count > 1 and col.unique_count == 1 and col.name not in ignored_column_names
        ]
        if constant_cols:
            ignored_column_names.update(constant_cols)
            what_to_ignore.append(
                FieldGuidance(
                    field_pattern=r"(zero_variance_hris_constants)",
                    matched_columns=constant_cols,
                    criticality=CriticalityLevel.IGNORE_OR_DROP,
                    reason="Zero-variance HRIS administrative columns (e.g. Over18='Y', StandardHours=80) carry zero information gain.",
                    handling_instruction="Drop constant columns before modeling or regression.",
                    pitfalls=["Retaining collinear constant fields in Mincer or Cox regressions."],
                )
            )

        what_is_critical: list[FieldGuidance] = []
        for spec in CRITICAL_FIELD_PATTERNS:
            keywords = spec["keywords"]
            matched = [
                col.name
                for col in profile.columns
                if col.name not in ignored_column_names and _matches_any_token(col.name, keywords)
            ]
            if matched or spec["criticality"] == CriticalityLevel.MANDATORY:
                what_is_critical.append(
                    FieldGuidance(
                        field_pattern=spec["field_pattern"],
                        matched_columns=matched,
                        criticality=spec["criticality"],
                        reason=spec["reason"],
                        handling_instruction=spec["handling_instruction"],
                        pitfalls=list(spec["pitfalls"]),
                    )
                )

        what_is_critical.sort(
            key=lambda fg: (len(fg.matched_columns) == 0, fg.criticality != CriticalityLevel.MANDATORY)
        )
        what_to_ignore.sort(key=lambda fg: len(fg.matched_columns) == 0)

        return what_is_critical, what_to_ignore

    def get_analysis_angles(
        self, profile: DatasetProfile, sub_domain: str
    ) -> list[AnalysisAngle]:
        """Return 6 high-impact HR & People Analytics analysis angles prioritized for the detected sub-domain."""
        angles: list[AnalysisAngle] = []
        for base_angle in HR_ANALYSIS_ANGLES:
            priority = base_angle.priority
            if sub_domain == "compensation_pay_equity_and_rewards":
                if base_angle.angle_id in ("HR-ANG-02", "HR-ANG-04"):
                    priority = 1
                elif base_angle.angle_id == "HR-ANG-01":
                    priority = 2
            elif sub_domain == "talent_acquisition_and_workforce_productivity":
                if base_angle.angle_id in ("HR-ANG-03", "HR-ANG-05", "HR-ANG-06"):
                    priority = 1
            angles.append(base_angle.model_copy(update={"priority": priority}))

        return sorted(angles, key=lambda a: (a.priority, a.angle_id))

    def get_quality_gates(self, sub_domain: str) -> list[QualityGate]:
        """Return mandatory HR & People Analytics quality gates."""
        return list(HR_QUALITY_GATES)

    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        """Evaluate all 7 automated HR quality gates on DatasetProfile and optional sample_rows."""
        results: list[GateCheckResult] = []

        # Gate 1: Post-Termination Target Leakage Blocker Gate (HR-GATE-01)
        leaked_cols = [
            col.name
            for col in profile.columns
            if _matches_any_token(col.name, _POST_TERMINATION_LEAKAGE_TOKENS)
        ]
        if leaked_cols:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-01",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"Detected post-termination target leakage columns: {leaked_cols}. "
                        "Exit interview scores, termination dates/reasons, severance amounts, and offboarding status "
                        "are only populated after departure and must be dropped from predictive attrition models."
                    ),
                    affected_columns=leaked_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-01",
                    passed=True,
                    severity="blocker",
                    details="No post-termination exit interview, termination reason, or severance leakage columns detected.",
                    affected_columns=[],
                )
            )

        # Gate 2: Protected Attribute Direct Feature & EEOC Four-Fifths (80%) Disparate Impact Gate (HR-GATE-02)
        protected_cols = [
            col.name for col in profile.columns if _matches_any_token(col.name, _PROTECTED_ATTRIBUTE_TOKENS)
        ]
        selection_cols = [
            col.name
            for col in profile.columns
            if _matches_any_token(col.name, _SELECTION_OUTCOME_TOKENS)
        ]
        disparate_impact_violations: list[str] = []

        if sample_rows and protected_cols and selection_cols:
            for p_col in protected_cols:
                for s_col in selection_cols:
                    group_outcomes: dict[str, list[int]] = {}
                    for row in sample_rows:
                        g_val = row.get(p_col)
                        s_val = _normalize_binary_flag(row.get(s_col))
                        if g_val is not None and str(g_val).strip().lower() not in _DIRTY_NULL_STRINGS and s_val is not None:
                            group_outcomes.setdefault(str(g_val).strip(), []).append(s_val)
                    group_rates = {
                        g: sum(vals) / len(vals)
                        for g, vals in group_outcomes.items()
                        if len(vals) >= 2
                    }
                    if len(group_rates) >= 2:
                        max_rate = max(group_rates.values())
                        min_rate = min(group_rates.values())
                        if max_rate > 0:
                            dir_ratio = min_rate / max_rate
                            if dir_ratio < 0.80:
                                # Round 7 (P1.10): counts + significance travel WITH
                                # the ratio - a bare ratio is never a finding.
                                g_max = max(group_rates, key=group_rates.get)
                                g_min = min(group_rates, key=group_rates.get)
                                n_min, x_min = len(group_outcomes[g_min]), sum(group_outcomes[g_min])
                                n_max, x_max = len(group_outcomes[g_max]), sum(group_outcomes[g_max])
                                cell_fisher_p = _fisher_exact_two_sided_p(
                                    x_min, n_min - x_min, x_max, n_max - x_max
                                )
                                disparate_impact_violations.append(
                                    f"{p_col} -> {s_col} Disparate Impact Ratio={dir_ratio:.2f} "
                                    f"(`{g_min}` {x_min}/{n_min} favorable vs `{g_max}` {x_max}/{n_max} favorable; "
                                    f"Fisher's exact two-sided p={cell_fisher_p:.4f}) "
                                    "(< 0.80 EEOC four-fifths screening threshold)"
                                )

        meta_dir = profile.metadata.get("disparate_impact_ratio")
        if isinstance(meta_dir, (int, float)) and float(meta_dir) < 0.80:
            disparate_impact_violations.append(
                f"metadata disparate_impact_ratio={float(meta_dir):.2f} (< 0.80) is a BARE RATIO without group "
                "counts or a significance test - supply per-group counts and a Fisher's exact / "
                "two-proportion z p-value before treating it as adverse-impact evidence"
            )

        fairness_quarantined = bool(profile.metadata.get("protected_attributes_quarantined", False))
        if disparate_impact_violations or (protected_cols and not fairness_quarantined):
            reasons: list[str] = []
            if protected_cols and not fairness_quarantined:
                reasons.append(
                    f"Protected demographic attributes present ({protected_cols}): quarantine from direct model features `X` "
                    "and use strictly for EEOC Four-Fifths (80%) & Oaxaca-Blinder fairness auditing"
                )
            if disparate_impact_violations:
                reasons.append(f"EEOC Four-Fifths (80%) adverse impact detected: {'; '.join(disparate_impact_violations)}")
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-02",
                    passed=False,
                    severity="warning",
                    details=". ".join(reasons) + f". {_UGESP_CONVENTION_LABEL}.",
                    affected_columns=list(dict.fromkeys(protected_cols + selection_cols)),
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-02",
                    passed=True,
                    severity="warning",
                    details="Protected attributes are properly quarantined or absent, and no EEOC Four-Fifths (<0.80) screening breach detected (UGESP screening convention, not a legal finding).",
                    affected_columns=protected_cols,
                )
            )

        # Gate 3: Right-Censored Tenure Survival Bias Warning Gate (HR-GATE-03)
        tenure_cols = [col.name for col in profile.columns if _matches_any_token(col.name, _TENURE_TOKENS)]
        attrition_cols = [
            col.name for col in profile.columns if _matches_any_token(col.name, _ATTRITION_TARGET_TOKENS)
        ]
        # P0-4 (HR side): censoring is evaluated on the RESOLVED outcome only when
        # core resolution (or the HR heuristic) picked one of the attrition-like
        # candidates; name-matched siblings (e.g. `attrition_label` aliases) are
        # still listed as affected columns below so alias leakage stays visible.
        resolved_outcome = _resolve_outcome_column(profile)
        censor_eval_cols = (
            [resolved_outcome]
            if resolved_outcome is not None and resolved_outcome in attrition_cols
            else list(attrition_cols)
        )
        has_active_censored = False
        if tenure_cols and attrition_cols:
            for acol in censor_eval_cols:
                c_obj = profile.get_column(acol)
                raw_vals: list[Any] = list(c_obj.sample_values if c_obj else [])
                if sample_rows:
                    raw_vals.extend(r.get(acol) for r in sample_rows if acol in r)
                norm_flags = [_normalize_binary_flag(v) for v in raw_vals]
                if 0 in norm_flags or not raw_vals:
                    has_active_censored = True
                    break

        survival_configured = bool(profile.metadata.get("right_censoring_handled", False))
        if tenure_cols and attrition_cols and has_active_censored and not survival_configured:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-03",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Tenure columns {tenure_cols} paired with attrition indicator {attrition_cols} containing active "
                        "(event=0) employees. Active employees have right-censored tenure; use Kaplan-Meier / Cox Proportional "
                        "Hazards survival modeling rather than treating current tenure as completed tenure."
                    ),
                    affected_columns=list(dict.fromkeys(tenure_cols + attrition_cols)),
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-03",
                    passed=True,
                    severity="warning",
                    details="Right-censored tenure survival handling is configured or no uncensored tenure-attrition conflict detected.",
                    affected_columns=list(dict.fromkeys(tenure_cols + attrition_cols)),
                )
            )

        # Gate 4: Compensation Outliers & Non-Positive Salary / Compa-Ratio Blocker Gate (HR-GATE-04)
        bad_comp_cols: list[str] = []
        comp_issues: list[str] = []
        for col in profile.columns:
            if _matches_any_token(col.name, _COMPA_RATIO_TOKENS):
                nums = _extract_numeric_values(col, sample_rows)
                invalid_compa = [v for v in nums if v <= 0.0 or v < 0.30 or v > 3.00]
                if invalid_compa:
                    bad_comp_cols.append(col.name)
                    comp_issues.append(
                        f"{col.name} contains invalid/out-of-bounds compa-ratios {invalid_compa[:3]} (expected in [0.30, 3.00])"
                    )
            elif _matches_any_token(col.name, _SALARY_AND_PAY_TOKENS):
                nums = _extract_numeric_values(col, sample_rows)
                non_pos = [v for v in nums if v <= 0.0]
                if non_pos:
                    bad_comp_cols.append(col.name)
                    comp_issues.append(f"{col.name} contains non-positive pay values {non_pos[:3]} (must be > 0)")

        if bad_comp_cols:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-04",
                    passed=False,
                    severity="blocker",
                    details=f"Compensation / Compa-Ratio integrity violations detected: {'; '.join(comp_issues)}.",
                    affected_columns=bad_comp_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-04",
                    passed=True,
                    severity="blocker",
                    details="All inspected salary, base pay, and compa-ratio columns contain valid positive values within bounds.",
                    affected_columns=[],
                )
            )

        # Gate 5: Small-Cell Anonymity / k-Anonymity (< 5 Employees) Privacy Gate (HR-GATE-05)
        small_cell_cols: list[str] = []
        small_cell_notes: list[str] = []

        meta_min_cell = profile.metadata.get("min_cell_size")
        if isinstance(meta_min_cell, (int, float)) and int(meta_min_cell) < 5:
            small_cell_notes.append(f"metadata min_cell_size={int(meta_min_cell)} (< 5 k-anonymity minimum)")

        if 0 < profile.row_count < 5:
            small_cell_notes.append(f"dataset row_count={profile.row_count} (< 5 employees)")

        group_cols = [col.name for col in profile.columns if _matches_any_token(col.name, _GROUP_SLICE_TOKENS)]
        if sample_rows and len(sample_rows) >= 5 and group_cols:
            for gcol in group_cols:
                counts: dict[str, int] = {}
                for row in sample_rows:
                    val = row.get(gcol)
                    if val is not None and str(val).strip().lower() not in _DIRTY_NULL_STRINGS:
                        counts[str(val).strip()] = counts.get(str(val).strip(), 0) + 1
                under_k = {k: v for k, v in counts.items() if 0 < v < 5}
                if under_k and len(counts) >= 2:
                    small_cell_cols.append(gcol)
                    small_cell_notes.append(f"{gcol} has micro-cells with < 5 employees: {under_k}")

        if small_cell_notes:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-05",
                    passed=False,
                    severity="warning",
                    details=(
                        f"k-Anonymity (< 5 employees) privacy risk detected: {'; '.join(small_cell_notes)}. "
                        "Suppress or roll up any organizational/demographic cell with fewer than 5 employees."
                    ),
                    affected_columns=small_cell_cols or group_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-05",
                    passed=True,
                    severity="warning",
                    details="Dataset and sample reporting slices satisfy k >= 5 employee anonymity threshold.",
                    affected_columns=group_cols,
                )
            )

        # Gate 6: Span-of-Control & Organizational Hierarchy Cycle Check Gate (HR-GATE-06)
        emp_id_cols = [col.name for col in profile.columns if _matches_any_token(col.name, _EMPLOYEE_ID_TOKENS)]
        mgr_id_cols = [col.name for col in profile.columns if _matches_any_token(col.name, _MANAGER_ID_TOKENS)]
        cycle_errors: list[str] = []

        if sample_rows and emp_id_cols and mgr_id_cols:
            e_col = emp_id_cols[0]
            m_col = mgr_id_cols[0]
            parent_map: dict[str, str] = {}
            for row in sample_rows:
                e_val = row.get(e_col)
                m_val = row.get(m_col)
                if e_val is not None and m_val is not None:
                    e_str = str(e_val).strip()
                    m_str = str(m_val).strip()
                    if not e_str or not m_str or m_str.lower() in _DIRTY_NULL_STRINGS:
                        continue
                    if e_str == m_str:
                        cycle_errors.append(f"Self-reporting loop: {e_col}={e_str} == {m_col}={m_str}")
                    else:
                        parent_map[e_str] = m_str

            for node in list(parent_map.keys()):
                visited: list[str] = [node]
                curr = parent_map.get(node)
                steps = 0
                while curr is not None and steps <= len(parent_map) + 1:
                    if curr in visited:
                        cycle_path = " -> ".join(visited[visited.index(curr) :] + [curr])
                        msg = f"Reporting hierarchy cycle: {cycle_path}"
                        if msg not in cycle_errors:
                            cycle_errors.append(msg)
                        break
                    visited.append(curr)
                    curr = parent_map.get(curr)
                    steps += 1

        if cycle_errors:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-06",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"Organizational hierarchy cycle / self-reporting violations detected: {'; '.join(cycle_errors[:3])}."
                    ),
                    affected_columns=list(dict.fromkeys(emp_id_cols + mgr_id_cols)),
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-06",
                    passed=True,
                    severity="blocker",
                    details="Organizational reporting hierarchy (`employee_id -> manager_id`) is acyclic with no self-loops.",
                    affected_columns=list(dict.fromkeys(emp_id_cols + mgr_id_cols)),
                )
            )

        # Gate 7: Applicant Funnel Timestamp Monotonicity (HR-GATE-07)
        # Declared in the static catalog for every HR payload. Actively validated when the
        # schema carries >= 2 applicant-funnel stage date columns (applied/screened/
        # interviewed/offered/hired), enforcing the talent playbook's
        # `applied_date <= screen_date <= interview_date <= offer_date <= hire_date` promise;
        # otherwise reported as PASSED / not-applicable.
        funnel_stage_cols: list[tuple[str, str]] = []
        for stage_name, stage_tokens in _FUNNEL_STAGE_TOKENS:
            stage_col = next(
                (col.name for col in profile.columns if _matches_any_token(col.name, stage_tokens)),
                None,
            )
            if stage_col is not None:
                funnel_stage_cols.append((stage_name, stage_col))

        if len(funnel_stage_cols) >= 2:
            funnel_violations: list[str] = []
            funnel_rows_checked = 0
            stage_sequence = " <= ".join(f"{stage}[`{col}`]" for stage, col in funnel_stage_cols)
            for row_idx, r in enumerate(sample_rows or []):
                parsed_stages = [
                    (stage, col, _parse_date_value(r.get(col))) for stage, col in funnel_stage_cols
                ]
                if any(d is not None for _s, _c, d in parsed_stages):
                    funnel_rows_checked += 1
                row_key = str(
                    r.get("candidate_id")
                    or r.get("application_id")
                    or r.get("applicant_id")
                    or r.get("employee_id")
                    or r.get("requisition_id")
                    or f"row_{row_idx}"
                )
                for i in range(len(parsed_stages)):
                    for j in range(i + 1, len(parsed_stages)):
                        stage_i, col_i, date_i = parsed_stages[i]
                        stage_j, col_j, date_j = parsed_stages[j]
                        if date_i is not None and date_j is not None and date_j < date_i:
                            funnel_violations.append(
                                f"{row_key}: `{col_j}`={date_j[0]}-{date_j[1]:02d}-{date_j[2]:02d} precedes "
                                f"`{col_i}`={date_i[0]}-{date_i[1]:02d}-{date_i[2]:02d} "
                                f"({stage_j} before {stage_i}; negative inter-stage interval)"
                            )
                final_stage, final_col, final_date = parsed_stages[-1]
                if final_date is not None:
                    for stage_i, col_i, date_i in parsed_stages[:-1]:
                        if date_i is None:
                            raw_val = r.get(col_i)
                            missing_kind = (
                                "missing"
                                if raw_val is None or str(raw_val).strip().lower() in _DIRTY_NULL_STRINGS
                                else "unparseable"
                            )
                            funnel_violations.append(
                                f"{row_key}: `{final_col}` present but earlier stage `{col_i}` is {missing_kind}"
                            )

            funnel_cols = list(dict.fromkeys(col for _stage, col in funnel_stage_cols))
            if funnel_violations:
                results.append(
                    GateCheckResult(
                        gate_id="HR-GATE-07",
                        passed=False,
                        severity="blocker",
                        details=(
                            f"Applicant funnel timestamp monotonicity violated: {len(funnel_violations)} reversed-stage / "
                            f"negative-interval / missing-stage issues across {funnel_rows_checked} rows, e.g. "
                            f"{'; '.join(funnel_violations[:4])}. Funnel stages must progress monotonically: {stage_sequence}. "
                            "Out-of-order stage timestamps corrupt time-to-fill and stage-conversion analytics and are "
                            "inadmissible as EEOC/LL144 applicant-flow evidence."
                        ),
                        affected_columns=funnel_cols,
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="HR-GATE-07",
                        passed=True,
                        severity="blocker",
                        details=(
                            f"Applicant funnel timestamps are monotonic ({stage_sequence}) across "
                            f"{funnel_rows_checked} rows; no reversed stages or negative inter-stage intervals detected."
                        ),
                        affected_columns=[col for _stage, col in funnel_stage_cols],
                    )
                )
        elif len(funnel_stage_cols) == 1:
            _only_stage, only_col = funnel_stage_cols[0]
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-07",
                    passed=True,
                    severity="blocker",
                    details=(
                        f"Not applicable: only one applicant-funnel stage date column (`{only_col}`) detected - "
                        "funnel timestamp monotonicity requires >= 2 stage columns to compare. No violation possible "
                        "on this schema."
                    ),
                    affected_columns=[only_col],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="HR-GATE-07",
                    passed=True,
                    severity="blocker",
                    details=(
                        "Not applicable: no applicant-funnel stage date columns (applied/screen/interview/offer/hire) "
                        "detected in the schema; there is no multi-stage funnel to validate for timestamp monotonicity."
                    ),
                    affected_columns=[],
                )
            )

        return results

    def compute_real_data_findings(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[DomainFinding]:
        """Execute quantitative people-analytics & econometric checks on sample_rows."""
        findings: list[DomainFinding] = []
        rows = [r for r in (sample_rows or []) if isinstance(r, dict) and r]

        row_keys: list[str] = list(profile.column_names)
        for r in rows:
            for k in r.keys():
                if k not in row_keys:
                    row_keys.append(k)

        # P0-4 (HR side): the disambiguated outcome column — core resolved_target
        # first ('Hit target' KPI never wins), HR heuristic only as a fallback.
        outcome_col = _resolve_outcome_column(profile, row_keys)

        # -------------------------------------------------------------------------
        # 1. EEOC Four-Fifths (80%) Disparate Impact Ratio (DIR) Calculation
        # -------------------------------------------------------------------------
        protected_candidates = [
            k for k in row_keys if _matches_any_token(k, ("gender", "sex", "ethnicity", "race", "age_group", "age_band"))
        ]
        outcome_candidates = [
            k
            for k in row_keys
            if _matches_any_token(
                k,
                (
                    "promoted",
                    "is_promoted",
                    "hired",
                    "is_hired",
                    "offer_accepted",
                    "offer_extended",
                    "stage_onsite_pass",
                    "selected",
                    "passed_screen",
                    "shortlisted",
                    "attrition",
                    "is_attrition",
                    "turnover",
                ),
            )
        ]

        if rows and protected_candidates and outcome_candidates:
            for p_col in protected_candidates:
                for o_col in outcome_candidates:
                    is_attrition_outcome = _matches_any_token(o_col, _ATTRITION_TARGET_TOKENS)
                    group_favorable: dict[str, list[int]] = {}
                    group_adverse: dict[str, list[int]] = {}
                    for r in rows:
                        g_raw = r.get(p_col)
                        if g_raw is None or str(g_raw).strip().lower() in _DIRTY_NULL_STRINGS:
                            continue
                        flag = _normalize_binary_flag(r.get(o_col))
                        if flag is None:
                            continue
                        g_str = str(g_raw).strip()
                        if is_attrition_outcome:
                            group_favorable.setdefault(g_str, []).append(1 - flag)
                            group_adverse.setdefault(g_str, []).append(flag)
                        else:
                            group_favorable.setdefault(g_str, []).append(flag)

                    if len(group_favorable) >= 2:
                        fav_rates = {g: sum(v) / len(v) for g, v in group_favorable.items() if len(v) >= 1}
                        max_fav = max(fav_rates.values()) if fav_rates else 0.0
                        min_fav = min(fav_rates.values()) if fav_rates else 0.0
                        dir_ratio = round(min_fav / max_fav, 4) if max_fav > 0 else 0.0

                        if is_attrition_outcome and group_adverse:
                            attr_rates = {g: sum(v) / len(v) for g, v in group_adverse.items() if len(v) >= 1}
                            max_attr = max(attr_rates.values()) if attr_rates else 0.0
                            min_attr = min(attr_rates.values()) if attr_rates else 0.0
                            inv_attr_dir = round(min_attr / max_attr, 4) if max_attr > 0 else 1.0
                            effective_dir = min(dir_ratio, inv_attr_dir) if max_attr > 0 else dir_ratio
                            rate_summary = ", ".join(
                                f"{g}: retention={fav_rates[g]:.1%} (attrition={attr_rates[g]:.1%}, n={len(group_favorable[g])})"
                                for g in sorted(fav_rates.keys())
                            )
                        else:
                            effective_dir = dir_ratio
                            rate_summary = ", ".join(
                                f"{g}: rate={fav_rates[g]:.1%} (n={len(group_favorable[g])})"
                                for g in sorted(fav_rates.keys())
                            )

                        # --- R1: statistical significance for the DIR point estimate -------------
                        # Compare the lowest-rate group against the highest-rate group (the same
                        # 2x2 table that drives the four-fifths ratio). Fisher's exact for small
                        # cells (pure math.comb hypergeometric tail); pooled two-proportion z once
                        # both comparison cells reach n >= 30.
                        g_max = max(fav_rates, key=fav_rates.get)
                        g_min = min(fav_rates, key=fav_rates.get)
                        n_min, x_min = len(group_favorable[g_min]), sum(group_favorable[g_min])
                        n_max, x_max = len(group_favorable[g_max]), sum(group_favorable[g_max])
                        fisher_p = _fisher_exact_two_sided_p(
                            x_min, n_min - x_min, x_max, n_max - x_max
                        )
                        large_cells = n_min >= _TWO_PROPORTION_Z_MIN_N and n_max >= _TWO_PROPORTION_Z_MIN_N
                        z_p = (
                            _two_proportion_z_p(x_min, n_min, x_max, n_max)
                            if large_cells
                            else None
                        )
                        chosen_p = z_p if large_cells else fisher_p
                        significant = chosen_p <= _DIR_SIGNIFICANCE_ALPHA
                        chosen_test_name = "two-proportion z" if large_cells else "Fisher's exact"

                        cell_summary = (
                            f"Comparison cell: `{g_min}` {x_min}/{n_min} favorable vs `{g_max}` "
                            f"{x_max}/{n_max} favorable. Fisher's exact two-sided p={fisher_p:.4f}"
                            + (
                                f", two-proportion z p={z_p:.6f} (both cells n >= {_TWO_PROPORTION_Z_MIN_N})"
                                if large_cells
                                else ""
                            )
                            + f" (significance ruled by {chosen_test_name} "
                            f"at alpha={_DIR_SIGNIFICANCE_ALPHA}). "
                        )

                        if effective_dir < 0.80 and significant:
                            severity = "critical"
                            verdict = (
                                "VIOLATION: DIR < 0.80 with a statistically significant adverse impact "
                                "(p <= 0.05) under EEOC Uniform Guidelines - treat as presumptive adverse "
                                "impact requiring job-relatedness/validation evidence."
                            )
                            action = (
                                f"Quarantine `{p_col}` from predictive feature matrices (`X`), preserve "
                                f"per-stage applicant-flow evidence (Mobley v. Workday), and remediate the "
                                f"`{o_col}` selection criteria with job-relatedness / validation evidence."
                            )
                        elif effective_dir < 0.80:
                            severity = "warning"
                            verdict = (
                                "INDICATIVE ONLY: DIR < 0.80 but the group difference is NOT statistically "
                                "significant (p > 0.05) - this ratio is small-sample parity noise, not a proven "
                                "violation; pool requisitions/review cycles and re-test before concluding adverse impact."
                            )
                            action = (
                                f"Pool multiple requisitions/review cycles before judging adverse impact on "
                                f"`{o_col}`; re-run Fisher's exact / two-proportion z on pooled counts and "
                                f"suppress any protected cell with n < 5 - do not escalate this noise to a violation."
                            )
                        else:
                            severity = "insight"
                            verdict = (
                                "COMPLIANT: DIR >= 0.80 satisfies the EEOC Four-Fifths selection/retention "
                                "parity threshold."
                            )
                            action = (
                                f"Quarantine `{p_col}` from predictive feature matrices (`X`), audit selection/retention "
                                f"criteria for `{o_col}` using Fisher's exact / two-proportion z-test, and review job-level controls."
                            )

                        findings.append(
                            DomainFinding(
                                finding_id=f"HR-FIND-EEOC-DIR-{p_col.upper()}-{o_col.upper()}",
                                title=f"EEOC Four-Fifths (80%) Disparate Impact Audit ({p_col} -> {o_col})",
                                severity=severity,
                                metric_name="disparate_impact_ratio",
                                metric_value=round(effective_dir, 4),
                                interpretation=(
                                    f"Computed EEOC Four-Fifths Disparate Impact Ratio DIR={effective_dir:.4f} across `{p_col}` "
                                    f"for outcome `{o_col}` ({rate_summary}). {cell_summary}{verdict} "
                                    f"{_UGESP_CONVENTION_LABEL}."
                                ),
                                recommended_action=action,
                                affected_columns=[p_col, o_col],
                            )
                        )

        # -------------------------------------------------------------------------
        # 1a-ALT (Round 7, P1.10): protected attribute absent -> fairness CANNOT
        # be tested. The blind-fairness trap (L07 F8 lineage): dropping/never
        # collecting protected attributes makes every fairness screen pass
        # vacuously. Keep the column for TESTING (audit frame), drop it only
        # from training.
        # -------------------------------------------------------------------------
        if rows and outcome_candidates and not protected_candidates:
            findings.append(
                DomainFinding(
                    finding_id="HR-FIND-FAIRNESS-BLIND-SPOT-NO-PROTECTED-ATTRIBUTES",
                    title="Protected Attributes Absent - Four-Fifths / LL144 Audits Cannot Be Tested",
                    severity="insight",
                    metric_name="protected_attribute_columns_present",
                    metric_value=0,
                    interpretation=(
                        f"Selection/attrition outcome column(s) {outcome_candidates} detected but NO protected "
                        "attribute columns (gender/sex/race/ethnicity/age/...) present: the EEOC four-fifths "
                        "(DIR) and NYC LL144 AEDT bias audits CANNOT be tested on this extract - a protected "
                        "attribute absent is a fairness blind spot, not fairness (the blind-fairness trap)."
                    ),
                    recommended_action=(
                        "Collect protected attributes into a segregated audit frame and keep the column for "
                        "TESTING (four-fifths / LL144 / pay-equity audits), dropping it only from training "
                        f"feature matrices; if it cannot be collected, state explicitly that fairness was NOT "
                        f"tested for {outcome_candidates}. {_UGESP_CONVENTION_LABEL}."
                    ),
                    affected_columns=list(outcome_candidates),
                )
            )

        # -------------------------------------------------------------------------
        # 1b. NYC Local Law 144 AEDT Bias-Audit Pack (intersectional sex x race)
        # -------------------------------------------------------------------------
        aedt_sex_col = _find_matching_column(row_keys, ("gender", "sex"))
        aedt_race_col = _find_matching_column(row_keys, ("race", "ethnicity"))
        aedt_outcome_col = _find_matching_column(row_keys, _SELECTION_OUTCOME_TOKENS)
        if (
            rows
            and aedt_sex_col
            and aedt_race_col
            and aedt_sex_col != aedt_race_col
            and aedt_outcome_col
        ):
            aedt_category_stats: dict[str, tuple[int, int]] = {}  # label -> (n, selected)
            unknown_sex_rows = 0
            unknown_race_rows = 0

            def _aedt_clean_category(raw: Any) -> str | None:
                if raw is None or str(raw).strip().lower() in _DIRTY_NULL_STRINGS:
                    return None
                return str(raw).strip()

            def _aedt_bump(label: str, selected: int) -> None:
                n_prev, sel_prev = aedt_category_stats.get(label, (0, 0))
                aedt_category_stats[label] = (n_prev + 1, sel_prev + selected)

            for r in rows:
                sex_val = _aedt_clean_category(r.get(aedt_sex_col))
                race_val = _aedt_clean_category(r.get(aedt_race_col))
                if sex_val is None:
                    unknown_sex_rows += 1
                if race_val is None:
                    unknown_race_rows += 1
                sel_flag = _normalize_binary_flag(r.get(aedt_outcome_col))
                if sel_flag is None:
                    continue
                if sex_val is not None:
                    _aedt_bump(f"{aedt_sex_col}={sex_val}", sel_flag)
                if race_val is not None:
                    _aedt_bump(f"{aedt_race_col}={race_val}", sel_flag)
                if sex_val is not None and race_val is not None:
                    _aedt_bump(f"{sex_val} x {race_val}", sel_flag)

            def _aedt_dir(prefix: str) -> float:
                rates = {
                    label: sel / n
                    for label, (n, sel) in aedt_category_stats.items()
                    if label.startswith(prefix) and n >= 1
                }
                if not rates:
                    return 1.0
                max_rate = max(rates.values())
                return round(min(rates.values()) / max_rate, 4) if max_rate > 0 else 1.0

            sex_dir = _aedt_dir(f"{aedt_sex_col}=")
            race_dir = _aedt_dir(f"{aedt_race_col}=")
            # intersectional labels are "<sex> x <race>": match them explicitly
            inter_labels = {
                label: sel / n
                for label, (n, sel) in aedt_category_stats.items()
                if " x " in label and n >= 1
            }
            if inter_labels:
                max_inter = max(inter_labels.values())
                inter_dir = round(min(inter_labels.values()) / max_inter, 4) if max_inter > 0 else 1.0
            suppressed_categories = sorted(
                label for label, (n, _) in aedt_category_stats.items() if 0 < n < 5
            )
            category_lines = ", ".join(
                f"{label}: n={n}, rate={sel / n:.1%}"
                for label, (n, sel) in sorted(aedt_category_stats.items())
            )[:900]

            aedt_worst = min(sex_dir, race_dir, inter_dir)
            findings.append(
                DomainFinding(
                    finding_id="HR-FIND-AEDT-AUDIT-SUMMARY",
                    title=(
                        f"NYC Local Law 144 AEDT Bias-Audit Pack (intersectional {aedt_sex_col} x {aedt_race_col} "
                        f"vs {aedt_outcome_col})"
                    ),
                    severity="warning" if aedt_worst < 0.80 else "insight",
                    metric_name="intersectional_impact_ratio",
                    metric_value=inter_dir,
                    interpretation=(
                        f"LL144-style per-category applicant counts and selection rates on `{aedt_outcome_col}`: "
                        f"{category_lines}. Impact ratios - {aedt_sex_col}={sex_dir:.4f}, {aedt_race_col}={race_dir:.4f}, "
                        f"intersectional ({aedt_sex_col} x {aedt_race_col})={inter_dir:.4f}. "
                        f"Unknown-category rows: {aedt_sex_col}={unknown_sex_rows}, {aedt_race_col}={unknown_race_rows}. "
                        f"{len(suppressed_categories)} categories have n < 5 and must be suppressed / pooled "
                        f"(k-anonymity) rather than reported. {_LL144_AUDIT_FRAMING}."
                    ),
                    recommended_action=(
                        "Publish the annual NYC LL144 AEDT bias audit through an INDEPENDENT auditor: selection or "
                        "scoring rates and impact ratios computed separately for sex, race/ethnicity AND intersectional "
                        "sex x race categories, with per-category counts and unknown-category tallies; categories "
                        "under 2% of the dataset may be excluded only with documented justification; give candidates "
                        "10-business-day notice before AEDT use and retain per-stage applicant-flow logs as evidence "
                        "(Mobley v. Workday). This LL144-STYLE pack is supporting evidence, not an LL144 audit or a "
                        f"compliance statement. {_LL144_AUDIT_FRAMING}. For EU deployments: {_EU_AI_ACT_ANNEX_III_NOTE}."
                    ),
                    affected_columns=[aedt_sex_col, aedt_race_col, aedt_outcome_col],
                )
            )

        # -------------------------------------------------------------------------
        # 1c. Tiered Outcome Class-Imbalance Ladder (R5)
        # -------------------------------------------------------------------------
        # The CORE screen (core_stat_class_imbalance) fires only below 5% minority,
        # which left the IBM HR benchmark attrition base rate (16.1%, 237/1,470 - a
        # FICTIONAL/synthetic dataset, so the rate itself proves nothing about real
        # workforces) with NO finding at all — the defining property of the dataset.
        # HR churn lives in the 5-30% band, so the HR ladder reports it: critical
        # < 5%, warning < 15%, info 15-25%; balanced > 25% stays silent. Only the
        # RESOLVED binary outcome is evaluated (count outcomes like absence hours
        # are skipped, so the old 'Hit target' degenerate-target path cannot
        # reappear here).
        if rows and outcome_col is not None:
            outcome_value_counts: dict[str, int] = {}
            outcome_flag_counts = {0: 0, 1: 0}
            all_outcome_values_flaggable = True
            for r in rows:
                raw_outcome = r.get(outcome_col)
                if raw_outcome is None or str(raw_outcome).strip().lower() in _DIRTY_NULL_STRINGS:
                    continue
                outcome_key = str(raw_outcome).strip()
                outcome_value_counts[outcome_key] = outcome_value_counts.get(outcome_key, 0) + 1
                outcome_flag = _normalize_binary_flag(raw_outcome)
                if outcome_flag is None:
                    all_outcome_values_flaggable = False
                    break
                outcome_flag_counts[outcome_flag] += 1

            positives = outcome_flag_counts[1]
            negatives = outcome_flag_counts[0]
            total_flagged = positives + negatives
            if (
                all_outcome_values_flaggable
                and len(outcome_value_counts) == 2
                and total_flagged >= 10
            ):
                minority_share = min(positives, negatives) / total_flagged
                if minority_share <= 0.25:
                    if minority_share < 0.05:
                        imbalance_severity = "critical"
                        imbalance_tier = "severe (< 5%)"
                    elif minority_share < 0.15:
                        imbalance_severity = "warning"
                        imbalance_tier = "moderate (< 15%)"
                    else:
                        imbalance_severity = "info"
                        imbalance_tier = "mild (15-25%)"
                    minority_label = "positives" if positives <= negatives else "negatives"
                    findings.append(
                        DomainFinding(
                            finding_id=f"HR-FIND-TARGET-IMBALANCE-{outcome_col.upper()}",
                            title=f"Tiered Outcome Class-Imbalance Ladder on `{outcome_col}`",
                            severity=imbalance_severity,
                            metric_name="minority_class_share",
                            metric_value=round(minority_share, 4),
                            interpretation=(
                                f"Resolved outcome `{outcome_col}` carries a {minority_share:.2%} minority class "
                                f"({min(positives, negatives)} {minority_label} / {total_flagged} rows; "
                                f"{imbalance_tier} tier). The CORE imbalance screen reports only minorities below "
                                "5%, which left real-world ~16% attrition churn silent; this HR ladder covers the "
                                "working band: critical < 5%, warning < 15%, info 15-25%, balanced > 25% silent."
                            ),
                            recommended_action=(
                                "Stratify CV folds and train/test splits on the outcome, pair with class weights / "
                                "resampling, and score with precision-recall AUC and calibration rather than "
                                "accuracy; always report the base rate next to every model metric so a 16% churn "
                                "problem is never mistaken for a balanced one."
                            ),
                            affected_columns=[outcome_col],
                        )
                    )

        # -------------------------------------------------------------------------
        # 2. Bradford Factor Absenteeism Score (B = S^2 * D) Calculation
        # -------------------------------------------------------------------------
        spells_col = _find_matching_column(row_keys, _ABSENCE_SPELLS_TOKENS)
        days_col = _find_matching_column(row_keys, _ABSENCE_DAYS_TOKENS)
        emp_col = _find_matching_column(row_keys, _EMPLOYEE_ID_TOKENS)

        if rows and spells_col and days_col:
            bradford_scores: list[tuple[str, float, float, float]] = []
            for idx, r in enumerate(rows):
                s_val = _parse_dirty_number(r.get(spells_col))
                d_val = _parse_dirty_number(r.get(days_col))
                if s_val is not None and d_val is not None and s_val >= 0 and d_val >= 0:
                    b_score = (s_val**2) * d_val
                    emp_id = str(r.get(emp_col, f"row_{idx}"))
                    bradford_scores.append((emp_id, b_score, s_val, d_val))

            if bradford_scores:
                high_risk = [item for item in bradford_scores if item[1] >= 200.0]
                max_b = max(item[1] for item in bradford_scores)
                mean_b = sum(item[1] for item in bradford_scores) / len(bradford_scores)
                high_risk_summary = ", ".join(
                    f"{eid} (B={b:.0f}, S={s:.0f}, D={d:.0f})" for eid, b, s, d in high_risk[:5]
                )
                findings.append(
                    DomainFinding(
                        finding_id="HR-FIND-BRADFORD-FACTOR",
                        title="Bradford Factor Absenteeism Disruption Score (B = S^2 * D)",
                        severity="warning" if high_risk else "insight",
                        metric_name="max_bradford_factor",
                        metric_value=round(max_b, 2),
                        interpretation=(
                            f"Computed Bradford Factor B = S^2 * D across {len(bradford_scores)} employees "
                            f"(mean B={mean_b:.1f}, max B={max_b:.1f}; high-disruption threshold B >= 200 flagged "
                            f"{len(high_risk)}/{len(bradford_scores)} employees"
                            + (f": {high_risk_summary}" if high_risk_summary else "")
                            + "). D is day-denominated (no unit conversion applied)."
                        ),
                        recommended_action=(
                            "Review employees with Bradford Factor B >= 200 for acute burnout, schedule friction, or "
                            "unplanned short-spell absence patterns while screening out protected FMLA/medical leave."
                        ),
                        affected_columns=[c for c in [emp_col, spells_col, days_col] if c is not None],
                    )
                )

        # -------------------------------------------------------------------------
        # 3. Career Stagnation Ratio (YearsInCurrentRole / YearsAtCompany) & Overtime Burnout Lift
        # -------------------------------------------------------------------------
        role_years_col = _find_matching_column(
            row_keys, ("years_in_current_role", "yearsincurrentrole", "years_in_role", "role_tenure")
        )
        company_years_col = _find_matching_column(
            row_keys, ("years_at_company", "yearsatcompany", "tenure_years", "tenure", "service_years")
        )
        promo_years_col = _find_matching_column(
            row_keys, ("years_since_last_promotion", "yearssincelastpromotion", "promotion_lag")
        )
        ot_col = _find_matching_column(row_keys, _OVERTIME_TOKENS)
        attr_col = _find_matching_column(row_keys, _ATTRITION_TARGET_TOKENS)

        if rows and (role_years_col or company_years_col or ot_col):
            stagnation_ratios: list[float] = []
            stagnant_count = 0
            if role_years_col and company_years_col:
                for r in rows:
                    ry = _parse_dirty_number(r.get(role_years_col))
                    cy = _parse_dirty_number(r.get(company_years_col))
                    if ry is not None and cy is not None and cy > 0:
                        ratio = min(1.5, max(0.0, ry / cy))
                        stagnation_ratios.append(ratio)
                        if ratio >= 0.75 and cy >= 2.0:
                            stagnant_count += 1

            ot_yes_attr: list[int] = []
            ot_no_attr: list[int] = []
            if ot_col and attr_col:
                for r in rows:
                    ot_flag = _normalize_binary_flag(r.get(ot_col))
                    at_flag = _normalize_binary_flag(r.get(attr_col))
                    if ot_flag is not None and at_flag is not None:
                        if ot_flag == 1:
                            ot_yes_attr.append(at_flag)
                        else:
                            ot_no_attr.append(at_flag)

            if stagnation_ratios or (ot_yes_attr and ot_no_attr):
                mean_stag = (
                    round(sum(stagnation_ratios) / len(stagnation_ratios), 4) if stagnation_ratios else 0.0
                )
                ot_yes_rate = (sum(ot_yes_attr) / len(ot_yes_attr)) if ot_yes_attr else 0.0
                ot_no_rate = (sum(ot_no_attr) / len(ot_no_attr)) if ot_no_attr else 0.0
                ot_lift = (
                    round(ot_yes_rate / ot_no_rate, 2)
                    if ot_no_rate > 0
                    else (round(ot_yes_rate, 4) if ot_yes_rate > 0 else 1.0)
                )

                interp_parts: list[str] = []
                if stagnation_ratios:
                    interp_parts.append(
                        f"Mean career stagnation ratio (`{role_years_col} / {company_years_col}`) is {mean_stag:.2f} "
                        f"with {stagnant_count}/{len(stagnation_ratios)} tenured employees stagnant (>= 0.75)"
                    )
                if ot_yes_attr and ot_no_attr:
                    interp_parts.append(
                        f"Overtime (`{ot_col}`) attrition rate is {ot_yes_rate:.1%} (n={len(ot_yes_attr)}) vs "
                        f"non-overtime {ot_no_rate:.1%} (n={len(ot_no_attr)}), a {ot_lift:.2f}x burnout turnover lift"
                    )

                is_high_burnout = (ot_yes_rate - ot_no_rate >= 0.15) or (mean_stag >= 0.75)
                affected = [
                    c
                    for c in [role_years_col, company_years_col, promo_years_col, ot_col, attr_col]
                    if c is not None
                ]
                findings.append(
                    DomainFinding(
                        finding_id="HR-FIND-STAGNATION-OVERTIME-BURNOUT",
                        title="Career Stagnation Ratio & Overtime Burnout Attrition Lift",
                        severity="warning" if is_high_burnout else "insight",
                        metric_name="mean_stagnation_ratio" if stagnation_ratios else "overtime_attrition_lift",
                        metric_value=mean_stag if stagnation_ratios else ot_lift,
                        interpretation=". ".join(interp_parts) + ".",
                        recommended_action=(
                            "Include `stagnation_ratio = YearsInCurrentRole / YearsAtCompany` and `OverTime x CompaRatio` "
                            "interaction terms in Cox Proportional Hazards survival modeling to target retention interventions."
                        ),
                        affected_columns=affected,
                    )
                )

        # -------------------------------------------------------------------------
        # 4. Compa-Ratio (salary / midpoint), Group Pay Gap & Manager Span-of-Control / Cycle Audit
        # -------------------------------------------------------------------------
        pay_col = _find_matching_column(row_keys, _SALARY_AND_PAY_TOKENS)
        midpoint_col = _find_matching_column(row_keys, _BAND_MIDPOINT_TOKENS)
        compa_col = _find_matching_column(row_keys, _COMPA_RATIO_TOKENS)
        mgr_col = _find_matching_column(row_keys, _MANAGER_ID_TOKENS)
        gender_col = _find_matching_column(row_keys, ("gender", "sex"))

        if rows and (pay_col or compa_col or mgr_col):
            compa_values: list[float] = []
            pay_values: list[float] = []
            group_pays: dict[str, list[float]] = {}

            for r in rows:
                p_val = _parse_dirty_number(r.get(pay_col)) if pay_col else None
                if p_val is not None and p_val > 0:
                    pay_values.append(p_val)
                    if gender_col:
                        g_raw = r.get(gender_col)
                        if g_raw is not None and str(g_raw).strip().lower() not in _DIRTY_NULL_STRINGS:
                            group_pays.setdefault(str(g_raw).strip(), []).append(p_val)

                c_val = _parse_dirty_number(r.get(compa_col)) if compa_col else None
                if c_val is None and p_val is not None and midpoint_col:
                    m_val = _parse_dirty_number(r.get(midpoint_col))
                    if m_val is not None and m_val > 0:
                        c_val = p_val / m_val
                if c_val is not None and c_val > 0:
                    compa_values.append(c_val)

            mgr_counts: dict[str, int] = {}
            cycle_count = 0
            if mgr_col:
                parent_map: dict[str, str] = {}
                for r in rows:
                    m_raw = r.get(mgr_col)
                    if m_raw is not None and str(m_raw).strip().lower() not in _DIRTY_NULL_STRINGS:
                        m_str = str(m_raw).strip()
                        mgr_counts[m_str] = mgr_counts.get(m_str, 0) + 1
                        if emp_col and r.get(emp_col) is not None:
                            e_str = str(r.get(emp_col)).strip()
                            if e_str == m_str:
                                cycle_count += 1
                            elif e_str:
                                parent_map[e_str] = m_str

                for node in list(parent_map.keys()):
                    visited = [node]
                    curr = parent_map.get(node)
                    steps = 0
                    while curr is not None and steps <= len(parent_map) + 1:
                        if curr in visited:
                            cycle_count += 1
                            break
                        visited.append(curr)
                        curr = parent_map.get(curr)
                        steps += 1

            if compa_values or pay_values or mgr_counts:
                outliers = [c for c in compa_values if c < 0.80 or c > 1.20]
                mean_compa = round(sum(compa_values) / len(compa_values), 4) if compa_values else None
                mean_pay = round(sum(pay_values) / len(pay_values), 2) if pay_values else None
                max_span = max(mgr_counts.values()) if mgr_counts else 0

                pay_gap_pct = 0.0
                if len(group_pays) >= 2:
                    group_means = {g: sum(v) / len(v) for g, v in group_pays.items() if v}
                    max_gm = max(group_means.values())
                    min_gm = min(group_means.values())
                    if max_gm > 0:
                        pay_gap_pct = round((max_gm - min_gm) / max_gm * 100.0, 2)

                diag_parts: list[str] = []
                if mean_compa is not None:
                    diag_parts.append(
                        f"Mean Compa-Ratio={mean_compa:.3f} with {len(outliers)}/{len(compa_values)} employees outside [0.80, 1.20] band bounds"
                    )
                if mean_pay is not None:
                    diag_parts.append(
                        f"Mean pay={mean_pay:,.2f} (unadjusted group pay gap={pay_gap_pct:.1f}%)"
                    )
                if mgr_counts:
                    diag_parts.append(
                        f"Max manager span-of-control={max_span} direct reports across {len(mgr_counts)} managers (hierarchy cycle errors={cycle_count})"
                    )

                has_issue = bool(outliers) or cycle_count > 0 or pay_gap_pct >= 10.0
                findings.append(
                    DomainFinding(
                        finding_id="HR-FIND-COMPA-PAY-SPAN-AUDIT",
                        title="Compa-Ratio Band Alignment, Group Pay Gap & Manager Span-of-Control Audit",
                        severity="critical" if cycle_count > 0 else ("warning" if has_issue else "insight"),
                        metric_name="mean_compa_ratio" if mean_compa is not None else "unadjusted_pay_gap_pct",
                        metric_value=mean_compa if mean_compa is not None else pay_gap_pct,
                        interpretation="; ".join(diag_parts) + ".",
                        recommended_action=(
                            "Run Mincer log-pay regression (`ln(pay) ~ job_level + job_family + tenure + performance_rating`) "
                            "with Oaxaca-Blinder decomposition to separate structural level effects from unexplained pay equity gaps, "
                            "and remediate Green-Circle (<0.80 Compa-Ratio) high performers."
                        ),
                        affected_columns=[
                            c for c in [pay_col, midpoint_col, compa_col, gender_col, emp_col, mgr_col] if c is not None
                        ],
                    )
                )

        # -------------------------------------------------------------------------
        # 4b. Pay-Equity Depth: median gap, quartile bands, stratified ln-pay gap,
        #     EU 2023/970 5%-per-category trigger, OFCCP tainted-control warning
        # -------------------------------------------------------------------------
        if rows and pay_col and gender_col:
            gender_pays: dict[str, list[float]] = {}
            for r in rows:
                p_val = _parse_dirty_number(r.get(pay_col))
                g_raw = r.get(gender_col)
                if (
                    p_val is not None
                    and p_val > 0
                    and g_raw is not None
                    and str(g_raw).strip().lower() not in _DIRTY_NULL_STRINGS
                ):
                    gender_pays.setdefault(str(g_raw).strip(), []).append(p_val)

            if len(gender_pays) >= 2 and sum(1 for v in gender_pays.values() if v) >= 2:
                group_medians = {
                    g: _median_presorted(sorted(vals)) for g, vals in gender_pays.items() if vals
                }
                med_max_g = max(group_medians, key=group_medians.get)
                med_min_g = min(group_medians, key=group_medians.get)
                median_gap_pct = (
                    (group_medians[med_max_g] - group_medians[med_min_g]) / group_medians[med_max_g] * 100.0
                )

                pay_records = sorted(
                    ((p, g) for g, vals in gender_pays.items() for p in vals),
                    key=lambda t: t[0],
                )
                m_all = len(pay_records)
                band_counts: dict[str, list[int]] = {g: [0, 0, 0, 0] for g in gender_pays}
                for pos, (_p, g) in enumerate(pay_records):
                    band_counts[g][min(3, (4 * pos) // m_all)] += 1
                quartile_parts: list[str] = []
                for g in sorted(gender_pays):
                    n_g = len(gender_pays[g])
                    if n_g < 5:
                        quartile_parts.append(f"{g}: n={n_g} < 5 suppressed (k-anonymity)")
                    else:
                        shares = [c / n_g for c in band_counts[g]]
                        quartile_parts.append(
                            f"{g}: Q1 {shares[0]:.0%} / Q2 {shares[1]:.0%} / Q3 {shares[2]:.0%} / Q4 {shares[3]:.0%}"
                        )

                stratum_col = _find_matching_column(
                    row_keys,
                    ("job_level", "joblevel", "job_grade", "grade", "pay_grade", "pay_band", "job_family"),
                ) or _find_matching_column(row_keys, _GROUP_SLICE_TOKENS)
                stratum_gaps: list[tuple[str, str, str, float, int]] = []
                if stratum_col:
                    strat_ln_pays: dict[tuple[str, str], list[float]] = {}
                    for r in rows:
                        s_raw = r.get(stratum_col)
                        g_raw = r.get(gender_col)
                        p_val = _parse_dirty_number(r.get(pay_col))
                        if (
                            s_raw is not None
                            and str(s_raw).strip().lower() not in _DIRTY_NULL_STRINGS
                            and g_raw is not None
                            and str(g_raw).strip().lower() not in _DIRTY_NULL_STRINGS
                            and p_val is not None
                            and p_val > 0
                        ):
                            strat_ln_pays.setdefault(
                                (str(s_raw).strip(), str(g_raw).strip()), []
                            ).append(math.log(p_val))
                    strata_seen = sorted({s for s, _ in strat_ln_pays})
                    for s in strata_seen:
                        g_keys = sorted({g for (s2, g) in strat_ln_pays if s2 == s})
                        if len(g_keys) != 2:
                            continue
                        lists_a, lists_b = strat_ln_pays[(s, g_keys[0])], strat_ln_pays[(s, g_keys[1])]
                        if len(lists_a) < 2 or len(lists_b) < 2:
                            continue
                        mean_a = sum(lists_a) / len(lists_a)
                        mean_b = sum(lists_b) / len(lists_b)
                        gap_log_points = (mean_a - mean_b) * 100.0
                        stratum_gaps.append(
                            (s, g_keys[0], g_keys[1], gap_log_points, min(len(lists_a), len(lists_b)))
                        )

                max_stratum_gap = max(
                    (abs(gap) for _s, _ga, _gb, gap, _n in stratum_gaps), default=0.0
                )
                eu_triggered = median_gap_pct >= 5.0 or max_stratum_gap >= 5.0
                rating_control_col = _find_matching_column(row_keys, _RATING_BIAS_TOKENS)

                stratum_text = (
                    "; ".join(
                        f"{s}: {g_a} vs {g_b} = {gap:+.1f} log-points (min cell n={n})"
                        for s, g_a, g_b, gap, n in stratum_gaps[:6]
                    )
                    if stratum_gaps
                    else ""
                )
                interpretation = (
                    f"Median `{gender_col}` pay gap on `{pay_col}` is {median_gap_pct:.1f}% "
                    f"(median {group_medians[med_min_g]:,.0f} for `{med_min_g}` vs {group_medians[med_max_g]:,.0f} "
                    f"for `{med_max_g}`). Quartile pay bands: {'; '.join(quartile_parts)}. "
                    + (
                        f"Stratified ln-pay gaps within `{stratum_col}` cells (n >= 2 per group): "
                        f"{len(stratum_gaps)} strata measured - {stratum_text}. "
                        if stratum_col and stratum_gaps
                        else "No stratum had at least 2 employees per group, so no stratified ln-pay gap could be computed. "
                    )
                    + (
                        "EU Pay Transparency Directive 2023/970: a gap of 5% or more in any category of workers "
                        "triggers a joint pay assessment with worker representatives unless remedied within 6 months. "
                        if eu_triggered
                        else ""
                    )
                    + (
                        f"TAINTED-CONTROL WARNING (OFCCP Directive 2018-05): `{rating_control_col}` is available as a "
                        "pay-predictor control but must first be tested for neutrality - a rating that itself carries "
                        "pay or discrimination effects taints the regression and can mask the very gap being measured."
                        if rating_control_col
                        else ""
                    )
                )
                findings.append(
                    DomainFinding(
                        finding_id="HR-FIND-PAY-EQUITY-DEPTH",
                        title=(
                            f"Pay-Equity Depth: Median {gender_col} Gap, Quartile Bands & Stratified ln-Pay Gaps "
                            f"(EU 2023/970 / OFCCP framing)"
                        ),
                        severity="warning" if eu_triggered else "insight",
                        metric_name="median_gender_pay_gap_pct",
                        metric_value=round(median_gap_pct, 2),
                        interpretation=interpretation,
                        recommended_action=(
                            "Run the Mincer ln-pay regression with HC3 errors inside similarly-sited Pay Analysis "
                            "Groupings and split raw gaps via Oaxaca-Blinder (explained vs unexplained); test every "
                            "control (especially performance_rating) for neutrality before inclusion; report median "
                            "gap and quartile-band proportions per category (EU 2023/970) and remediate any >= 5% "
                            "category gap within 6 months via a joint pay assessment."
                        ),
                        affected_columns=[
                            c
                            for c in [pay_col, gender_col, stratum_col, rating_control_col]
                            if c is not None
                        ],
                    )
                )

        # -------------------------------------------------------------------------
        # 5. High-Performer Pay Compression, Oaxaca-Blinder Subgroup Parity & Talent/Engagement Audit
        # -------------------------------------------------------------------------
        perf_col = _find_matching_column(row_keys, ("performance_rating", "performancerating", "potential_score"))
        eth_col = _find_matching_column(row_keys, ("ethnicity", "race"))
        enps_col = _find_matching_column(row_keys, ("enps_score", "enps", "engagement_score", "job_satisfaction"))
        equity_col = _find_matching_column(
            row_keys,
            ("unvested_equity_usd", "retention_bonus_usd", "merit_hike_pct", "percent_salary_hike", "training_hours", "quota_attainment_pct"),
        )

        if rows and (perf_col or eth_col or enps_col or equity_col or mgr_col):
            underpaid_hi_perf = 0
            hi_perf_total = 0
            for r in rows:
                p_rating = _parse_dirty_number(r.get(perf_col)) if perf_col else None
                c_val = _parse_dirty_number(r.get(compa_col)) if compa_col else None
                if c_val is None and pay_col and midpoint_col:
                    pv = _parse_dirty_number(r.get(pay_col))
                    mv = _parse_dirty_number(r.get(midpoint_col))
                    if pv and mv and mv > 0:
                        c_val = pv / mv
                if p_rating is not None and p_rating >= 4.0:
                    hi_perf_total += 1
                    if c_val is not None and c_val < 0.90:
                        underpaid_hi_perf += 1

            eth_compa: dict[str, list[float]] = {}
            if eth_col and (compa_col or (pay_col and midpoint_col)):
                for r in rows:
                    e_raw = r.get(eth_col)
                    if e_raw is None or str(e_raw).strip().lower() in _DIRTY_NULL_STRINGS:
                        continue
                    c_val = _parse_dirty_number(r.get(compa_col)) if compa_col else None
                    if c_val is None and pay_col and midpoint_col:
                        pv = _parse_dirty_number(r.get(pay_col))
                        mv = _parse_dirty_number(r.get(midpoint_col))
                        if pv and mv and mv > 0:
                            c_val = pv / mv
                    if c_val is not None and c_val > 0:
                        eth_compa.setdefault(str(e_raw).strip(), []).append(c_val)

            enps_vals = [
                v for v in (_parse_dirty_number(r.get(enps_col)) for r in rows) if v is not None
            ] if enps_col else []
            eq_vals = [
                v for v in (_parse_dirty_number(r.get(equity_col)) for r in rows) if v is not None
            ] if equity_col else []

            talent_parts: list[str] = []
            primary_metric_name = "underpaid_high_performer_count"
            primary_metric_val: float = float(underpaid_hi_perf)

            if hi_perf_total > 0:
                talent_parts.append(
                    f"High-performer (`{perf_col} >= 4`) pay compression scan flagged {underpaid_hi_perf}/{hi_perf_total} "
                    "top performers with Compa-Ratio < 0.90 (regrettable flight risk)"
                )
            if len(eth_compa) >= 2:
                eth_means = {k: sum(v) / len(v) for k, v in eth_compa.items() if v}
                min_eth = min(eth_means.values())
                max_eth = max(eth_means.values())
                eth_ratio = round(min_eth / max_eth, 4) if max_eth > 0 else 1.0
                talent_parts.append(
                    f"Multi-group `{eth_col}` Compa-Ratio parity ratio={eth_ratio:.3f} (min={min_eth:.3f}, max={max_eth:.3f})"
                )
                if hi_perf_total == 0:
                    primary_metric_name = "ethnicity_compa_parity_ratio"
                    primary_metric_val = eth_ratio
            if enps_vals:
                mean_enps = round(sum(enps_vals) / len(enps_vals), 2)
                talent_parts.append(f"Mean `{enps_col}`={mean_enps:.2f} across {len(enps_vals)} responses")
                if hi_perf_total == 0 and len(eth_compa) < 2:
                    primary_metric_name = f"mean_{enps_col}"
                    primary_metric_val = mean_enps
            if eq_vals:
                mean_eq = round(sum(eq_vals) / len(eq_vals), 2)
                talent_parts.append(f"Mean `{equity_col}`={mean_eq:,.2f}")
                if hi_perf_total == 0 and len(eth_compa) < 2 and not enps_vals:
                    primary_metric_name = f"mean_{equity_col}"
                    primary_metric_val = mean_eq

            if talent_parts:
                findings.append(
                    DomainFinding(
                        finding_id="HR-FIND-TALENT-COMPRESSION-AND-REWARDS",
                        title="High-Performer Pay Compression, Subgroup Compa Parity & Rewards Diagnostic",
                        severity="warning" if underpaid_hi_perf > 0 else "insight",
                        metric_name=primary_metric_name,
                        metric_value=primary_metric_val,
                        interpretation="; ".join(talent_parts) + ".",
                        recommended_action=(
                            "Prioritize market-adjustment grants for under-band high performers (`rating >= 4` and "
                            "`compa_ratio < 0.90`) and include multi-group ethnicity/gender interactions in Oaxaca-Blinder pay audits."
                        ),
                        affected_columns=[
                            c for c in [perf_col, eth_col, compa_col, pay_col, enps_col, equity_col] if c is not None
                        ],
                    )
                )

        # -------------------------------------------------------------------------
        # 6. Duplicate Entity Panel: repeated employee/candidate keys across rows
        # -------------------------------------------------------------------------
        panel_col: str | None = None
        for k in row_keys:
            if _matches_any_token(k, _PANEL_ENTITY_TOKENS) or k.strip().lower() in ("id", "worker"):
                panel_col = k
                break

        if rows and panel_col:
            entity_counts: dict[str, int] = {}
            for r in rows:
                v = r.get(panel_col)
                if v is None or str(v).strip().lower() in _DIRTY_NULL_STRINGS:
                    continue
                key = str(v).strip()
                entity_counts[key] = entity_counts.get(key, 0) + 1

            total_entity_rows = sum(entity_counts.values())
            repeated_entities = {k: v for k, v in entity_counts.items() if v > 1}
            if (
                total_entity_rows >= 6
                and len(entity_counts) >= 2
                and repeated_entities
                and (total_entity_rows - len(entity_counts)) / total_entity_rows >= 0.15
            ):
                findings.append(
                    DomainFinding(
                        finding_id="HR-FIND-DUPLICATE-ENTITY-PANEL",
                        title="Duplicate Employee/Candidate Records (Longitudinal Panel Structure)",
                        severity="warning",
                        metric_name="duplicate_entity_row_fraction",
                        metric_value=round((total_entity_rows - len(entity_counts)) / total_entity_rows, 4),
                        interpretation=(
                            f"`{panel_col}` contains {len(repeated_entities)}/{len(entity_counts)} entities with multiple "
                            f"records ({total_entity_rows} rows collapse to {len(entity_counts)} unique employees), e.g. "
                            f"{dict(list(repeated_entities.items())[:3])}. This is a multi-record-per-employee panel "
                            "(repeated review cycles, absence episodes, or snapshot waves), not one-row-per-employee data."
                        ),
                        recommended_action=(
                            "Split with `GroupKFold`/`StratifiedGroupKFold` grouped by `employee_id` (never random splits "
                            "that leak the same employee across train and test folds), and aggregate repeated records into "
                            "per-employee features (counts, trends, lag windows) before predictive modeling."
                        ),
                        affected_columns=[panel_col],
                    )
                )

                # 6b. Episode-level absence aggregation -> per-employee Bradford disruption score
                # R5 unit fix: conventional Bradford is DAY-denominated (B = S^2 * DAYS).
                # The real UCI Absenteeism column is HOURS-typed, and computing B on raw
                # hours inflated the headline 8x (6,154,658 = 113^2 x 482 hours vs ~769,332
                # = 113^2 x 60.25 days). Durations are converted to days when the column is
                # hours-typed (hour name token or value-scale pattern), and the finding
                # states the conversion it applied. The RESOLVED outcome (P0-4) wins as the
                # authoritative absence-duration column when it is hours-typed.
                absence_hours_col = _find_matching_column(row_keys, _ABSENCE_HOURS_TOKENS)
                if outcome_col is not None and _matches_any_token(outcome_col, _ABSENCE_HOURS_TOKENS):
                    absence_hours_col = outcome_col
                if absence_hours_col and spells_col is None and days_col is None:
                    episode_durations = [
                        v
                        for v in (_parse_dirty_number(r.get(absence_hours_col)) for r in rows)
                        if v is not None and v >= 0
                    ]
                    unit_label, units_per_workday = _absence_duration_unit(
                        absence_hours_col, episode_durations
                    )
                    per_emp_durations: dict[str, list[float]] = {}
                    for r in rows:
                        d_val = _parse_dirty_number(r.get(absence_hours_col))
                        e_val = r.get(panel_col)
                        if d_val is not None and d_val >= 0 and e_val is not None:
                            per_emp_durations.setdefault(str(e_val).strip(), []).append(d_val)
                    if len(per_emp_durations) >= 2:
                        # durations -> days (hours divided by the 8-hour workday)
                        panel_bradford = {
                            eid: (len(durations) ** 2) * (sum(durations) / units_per_workday)
                            for eid, durations in per_emp_durations.items()
                        }
                        high_disruption = {e: b for e, b in panel_bradford.items() if b >= 200.0}
                        max_panel_b = max(panel_bradford.values()) if panel_bradford else 0.0
                        unit_conversion_note = (
                            f"durations converted from HOURS to days at an 8-hour workday "
                            f"(`{absence_hours_col}` / 8)"
                            if unit_label == "hours"
                            else "day-denominated durations (no unit conversion applied)"
                        )
                        findings.append(
                            DomainFinding(
                                finding_id="HR-FIND-BRADFORD-PANEL-EPISODES",
                                title="Per-Employee Bradford Disruption Score from Repeated Absence Episodes",
                                severity="warning" if high_disruption else "insight",
                                metric_name="max_panel_bradford_factor",
                                metric_value=round(max_panel_b, 2),
                                interpretation=(
                                    f"Aggregated `{absence_hours_col}` episode rows per employee into spells S and "
                                    f"total duration D; {unit_conversion_note}. Bradford B = S^2 * D (D in DAYS) "
                                    f"peaks at {max_panel_b:.0f} across {len(per_emp_durations)} employees; "
                                    f"{len(high_disruption)} exceed the B >= 200 high-disruption threshold"
                                    + (
                                        f" ({list(high_disruption.items())[:3]})"
                                        if high_disruption
                                        else ""
                                    )
                                    + ". Frequent short spells dominate B while a single long medical leave stays "
                                    "low. Hours-denominated Bradfords would inflate these scores ~8x."
                                ),
                                recommended_action=(
                                    "Convert episode rows to per-employee `(absence_spells, total_days)` panels, apply "
                                    "Bradford thresholds (B >= 51 advisory, >= 200 intervention), and screen out "
                                    "protected FMLA/medical leaves before absence-based performance actions."
                                ),
                                affected_columns=[panel_col, absence_hours_col],
                            )
                        )

        # -------------------------------------------------------------------------
        # 7. Manager Rater Bias: zero-variance or top-box compressed rating scales
        # -------------------------------------------------------------------------
        rating_bias_col = _find_matching_column(row_keys, _RATING_BIAS_TOKENS)
        if rows and rating_bias_col:
            rating_vals = [
                v for v in (_parse_dirty_number(r.get(rating_bias_col)) for r in rows) if v is not None
            ]
            if len(rating_vals) >= 6:
                max_rating = max(rating_vals)
                min_rating = min(rating_vals)
                share_top = sum(1 for v in rating_vals if v == max_rating) / len(rating_vals)
                share_bottom = sum(1 for v in rating_vals if v == min_rating) / len(rating_vals)
                bias_kind = ""
                if max_rating == min_rating:
                    bias_kind = "zero-variance (identical rating for every employee and cycle)"
                elif share_top >= 0.7:
                    bias_kind = f"top-box compression ({share_top:.0%} of ratings equal the maximum {max_rating:g})"
                elif share_bottom >= 0.7:
                    bias_kind = f"bottom-box severity ({share_bottom:.0%} of ratings equal the minimum {min_rating:g})"
                if bias_kind:
                    findings.append(
                        DomainFinding(
                            finding_id="HR-FIND-RATER-BIAS",
                            title="Manager Rater Leniency/Severity Bias in Performance Ratings",
                            severity="warning",
                            metric_name="top_box_rating_share",
                            metric_value=round(share_top, 4),
                            interpretation=(
                                f"`{rating_bias_col}` distribution is {bias_kind} across {len(rating_vals)} observations. "
                                "Ratings without variance cannot discriminate performance, inflate everyone into the top "
                                "calibration box, and destroy pay-for-performance and promotion parity analytics."
                            ),
                            recommended_action=(
                                "Force manager rating distributions via calibration sessions (post-hoc z-score within "
                                "manager, winsorized at manager level), require written evidence for top-box ratings, and "
                                "audit rating distributions per manager before computing merit or promotion decisions."
                            ),
                            affected_columns=[rating_bias_col],
                        )
                    )

        # -------------------------------------------------------------------------
        # 7b. Per-Manager Empirical-Bayes Rater z-Scores (leniency / severity /
        #     central tendency) - shrinkage toward the grand mean by n/(n+k)
        # -------------------------------------------------------------------------
        if rows and rating_bias_col and mgr_col:
            manager_ratings: dict[str, list[float]] = {}
            for r in rows:
                m_raw = r.get(mgr_col)
                if m_raw is None or str(m_raw).strip().lower() in _DIRTY_NULL_STRINGS:
                    continue
                rating_val = _parse_dirty_number(r.get(rating_bias_col))
                if rating_val is not None:
                    manager_ratings.setdefault(str(m_raw).strip(), []).append(rating_val)

            qualifying_managers = {m: vals for m, vals in manager_ratings.items() if len(vals) >= 3}
            if len(qualifying_managers) >= 2:
                all_rating_vals = [v for vals in manager_ratings.values() for v in vals]
                grand_mean = sum(all_rating_vals) / len(all_rating_vals)
                sd_all = _sample_sd(all_rating_vals)

                rater_z_flags: list[tuple[str, float, float, float, int]] = []
                central_tendency_flags: list[tuple[str, int, float]] = []
                for m_id, vals in sorted(qualifying_managers.items()):
                    n_m = len(vals)
                    mean_m = sum(vals) / n_m
                    shrunk_mean = grand_mean + (n_m / (n_m + _RATER_SHRINKAGE_K)) * (mean_m - grand_mean)
                    se_m = sd_all / math.sqrt(n_m) if sd_all > 0 else 0.0
                    z_m = (shrunk_mean - grand_mean) / se_m if se_m > 0 else 0.0
                    modal_share = max(vals.count(v) for v in set(vals)) / n_m
                    sd_m = _sample_sd(vals)
                    if abs(z_m) >= _RATER_Z_FLAG:
                        rater_z_flags.append((m_id, mean_m, shrunk_mean, z_m, n_m))
                    if sd_m < 1e-9 or modal_share > _RATER_CENTRAL_MODAL_SHARE:
                        central_tendency_flags.append((m_id, n_m, modal_share))

                if rater_z_flags or central_tendency_flags:
                    rater_parts: list[str] = []
                    for m_id, mean_m, shrunk_mean, z_m, n_m in rater_z_flags[:5]:
                        bias_kind = "LENIENCY" if z_m > 0 else "SEVERITY"
                        rater_parts.append(
                            f"{m_id}: mean={mean_m:.2f} (n={n_m}, shrunk={shrunk_mean:.2f}, z={z_m:+.2f} {bias_kind})"
                        )
                    for m_id, n_m, modal_share in central_tendency_flags[:5]:
                        rater_parts.append(
                            f"{m_id}: CENTRAL TENDENCY (n={n_m}, {modal_share:.0%} identical ratings, sd ~ 0)"
                        )
                    max_abs_z = max((abs(z) for _m, _mean, _shrunk, z, _n in rater_z_flags), default=0.0)
                    findings.append(
                        DomainFinding(
                            finding_id="HR-FIND-MANAGER-RATER-Z",
                            title="Per-Manager Empirical-Bayes Rater Leniency/Severity z-Scores",
                            severity="warning",
                            metric_name="max_abs_manager_rater_z",
                            metric_value=round(max_abs_z, 4),
                            interpretation=(
                                f"Empirical-Bayes rater audit of `{rating_bias_col}` grouped by `{mgr_col}` "
                                f"(grand mean {grand_mean:.2f}, shrinkage k={_RATER_SHRINKAGE_K:.0f} via "
                                f"n/(n+k), flag |z| >= {_RATER_Z_FLAG}): " + "; ".join(rater_parts) + ". "
                                "Shrinkage stops small-n managers from being falsely flagged, and calibration "
                                "committees correct leniency but tend to WORSEN central tendency - both rater "
                                "errors must be monitored per manager, not just dataset-wide."
                            ),
                            recommended_action=(
                                "Calibrate ratings with shrinkage-adjusted per-manager z-scores rather than forced "
                                "distributions; require written evidence for extreme-box ratings, use "
                                "dimension-separated scoring and evidence collected across the full period to break "
                                "central tendency, and audit merit / promotion decisions against these z-scores."
                            ),
                            affected_columns=[rating_bias_col, mgr_col],
                        )
                    )

        # -------------------------------------------------------------------------
        # 8. Impossible HR Values: tenure > age, role/promotion years > company tenure
        # -------------------------------------------------------------------------
        age_col = next((k for k in row_keys if k.strip().lower() in _AGE_EXACT_NAMES), None)
        impossible_violations: list[str] = []
        if rows:
            company_years_for_check = company_years_col
            if age_col:
                for r in rows:
                    a_val = _parse_dirty_number(r.get(age_col))
                    if a_val is None or a_val <= 0:
                        continue
                    for label, t_col in (
                        ("company tenure", company_years_for_check),
                        ("current-role tenure", role_years_col),
                        ("promotion lag", promo_years_col),
                    ):
                        if t_col is None:
                            continue
                        t_val = _parse_dirty_number(r.get(t_col))
                        if t_val is not None and t_val > a_val:
                            impossible_violations.append(
                                f"`{t_col}`={t_val:g} exceeds `{age_col}`={a_val:g} ({label} before birth/hire)"
                            )
            if role_years_col and company_years_for_check:
                for r in rows:
                    ry = _parse_dirty_number(r.get(role_years_col))
                    cy = _parse_dirty_number(r.get(company_years_for_check))
                    if ry is not None and cy is not None and ry > cy:
                        impossible_violations.append(
                            f"`{role_years_col}`={ry:g} exceeds `{company_years_for_check}`={cy:g}"
                        )
            if promo_years_col and company_years_for_check:
                for r in rows:
                    py = _parse_dirty_number(r.get(promo_years_col))
                    cy = _parse_dirty_number(r.get(company_years_for_check))
                    if py is not None and cy is not None and py > cy:
                        impossible_violations.append(
                            f"`{promo_years_col}`={py:g} exceeds `{company_years_for_check}`={cy:g}"
                        )
            if company_years_for_check:
                for r in rows:
                    cy = _parse_dirty_number(r.get(company_years_for_check))
                    if cy is not None and cy < 0:
                        impossible_violations.append(
                            f"`{company_years_for_check}`={cy:g} is negative"
                        )
        if impossible_violations:
            findings.append(
                DomainFinding(
                    finding_id="HR-FIND-IMPOSSIBLE-VALUES",
                    title="Impossible HR Value Violations (Tenure/Promotion Windows Exceed Age or Company Tenure)",
                    severity="warning",
                    metric_name="impossible_value_violation_count",
                    metric_value=len(impossible_violations),
                    interpretation=(
                        f"{len(impossible_violations)} impossible tenure/career values detected: "
                        f"{impossible_violations[:3]}. An employee cannot spend more years in a role, since last "
                        "promotion, or at the company than their total age or company tenure."
                    ),
                    recommended_action=(
                        "Quarantine the violating records, reconcile HRIS hire/promotion dates, and add hard validation "
                        "constraints (`years_in_current_role <= years_at_company <= age - 16`) before survival modeling."
                    ),
                    affected_columns=[
                        c
                        for c in (age_col, company_years_col, role_years_col, promo_years_col)
                        if c is not None
                    ],
                )
            )

        # -------------------------------------------------------------------------
        # 9. Duplicate Attrition Target Alias Leakage (e.g., attrition + attrition_label)
        # -------------------------------------------------------------------------
        attrition_like_cols = [k for k in row_keys if _matches_any_token(k, _ATTRITION_TARGET_TOKENS)]
        if rows and len(attrition_like_cols) >= 2:
            primary_attr_col = attrition_like_cols[0]
            for alias_col in attrition_like_cols[1:]:
                matched = 0
                mismatched = 0
                for r in rows:
                    f1 = _normalize_binary_flag(r.get(primary_attr_col))
                    f2 = _normalize_binary_flag(r.get(alias_col))
                    if f1 is None or f2 is None:
                        continue
                    if f1 == f2:
                        matched += 1
                    else:
                        mismatched += 1
                if matched >= 3 and mismatched == 0:
                    findings.append(
                        DomainFinding(
                            finding_id=f"HR-FIND-TARGET-ALIAS-LEAKAGE-{alias_col.upper()}",
                            title="Duplicate Attrition Target Alias Column (Redundant Label Copy)",
                            severity="critical",
                            metric_name="target_alias_concordance",
                            metric_value=1.0,
                            interpretation=(
                                f"`{alias_col}` is a perfectly concordant copy of `{primary_attr_col}` "
                                f"({matched}/{matched + mismatched} rows identical). A renamed duplicate of the label "
                                "left in the feature matrix trivially leaks the target and yields fake 1.00 AUC."
                            ),
                            recommended_action=(
                                f"Drop `{alias_col}` from the feature matrix immediately; keep exactly one attrition "
                                "target column and split with GroupKFold by employee."
                            ),
                            affected_columns=[primary_attr_col, alias_col],
                        )
                    )
                elif matched + mismatched >= 3:
                    findings.append(
                        DomainFinding(
                            finding_id=f"HR-FIND-MULTI-ATTRITION-TARGETS-{alias_col.upper()}",
                            title="Multiple Attrition/Turnover Outcome Columns Detected",
                            severity="warning",
                            metric_name="target_alias_mismatch_count",
                            metric_value=mismatched,
                            interpretation=(
                                f"Both `{primary_attr_col}` and `{alias_col}` look like attrition/turnover outcomes but "
                                f"disagree on {mismatched} rows - likely voluntary vs involuntary turnover or different "
                                "observation windows."
                            ),
                            recommended_action=(
                                "Designate one primary target (voluntary attrition only), stratify involuntary "
                                "terminations as a separate class, and never feed the other outcome column as a feature."
                            ),
                            affected_columns=[primary_attr_col, alias_col],
                        )
                    )

        # -------------------------------------------------------------------------
        # 10. Tiny Protected-Group Cells: statistical parity noise & re-identification
        # -------------------------------------------------------------------------
        has_outcome_col = any(
            _matches_any_token(k, (*_SELECTION_OUTCOME_TOKENS, *_ATTRITION_TARGET_TOKENS)) for k in row_keys
        )
        for p_col in row_keys:
            if not _matches_any_token(p_col, _CATEGORICAL_PROTECTED_TOKENS):
                continue
            group_cell_counts: dict[str, int] = {}
            for r in rows:
                g_raw = r.get(p_col)
                if g_raw is None or str(g_raw).strip().lower() in _DIRTY_NULL_STRINGS:
                    continue
                key = str(g_raw).strip()
                group_cell_counts[key] = group_cell_counts.get(key, 0) + 1
            tiny_cells = {g: n for g, n in group_cell_counts.items() if 0 < n < 5}
            if tiny_cells and len(group_cell_counts) >= 2:
                findings.append(
                    DomainFinding(
                        finding_id=f"HR-FIND-SMALL-PROTECTED-CELL-{p_col.upper()}",
                        title=f"Tiny Protected-Group Cells in `{p_col}` (Statistical Parity Noise)",
                        severity="warning" if has_outcome_col else "insight",
                        metric_name="min_protected_group_cell_size",
                        metric_value=min(tiny_cells.values()),
                        interpretation=(
                            f"Protected attribute `{p_col}` contains cells with fewer than 5 members: {tiny_cells}. "
                            "Selection-rate or pay-gap comparisons on such cells are statistical parity noise "
                            "(a single hire swings a group's rate by 25%+), and reporting them breaches k >= 5 anonymity."
                            + (
                                " Outcome columns detected - EEOC Four-Fifths DIR estimates here are unreliable without "
                                "Fisher's exact tests and pooled multi-cycle data. "
                                f"{_UGESP_CONVENTION_LABEL}."
                                if has_outcome_col
                                else ""
                            )
                        ),
                        recommended_action=(
                            "Pool multiple requisitions/review cycles before computing disparate impact ratios, use "
                            "Fisher's exact / two-proportion z-tests for small cells, and suppress any reported "
                            "demographic slice with n < 5."
                        ),
                        affected_columns=[p_col],
                    )
                )

        # -------------------------------------------------------------------------
        # 11. Mixed-Currency Compensation (unit-of-measure violation)
        # -------------------------------------------------------------------------
        for pay_col_candidate in row_keys:
            if not _matches_any_token(pay_col_candidate, _SALARY_AND_PAY_TOKENS):
                continue
            currency_symbols_seen: set[str] = set()
            for r in rows:
                v = r.get(pay_col_candidate)
                if isinstance(v, str):
                    for sym in _CURRENCY_SYMBOLS:
                        if sym in v:
                            currency_symbols_seen.add(sym)
            if len(currency_symbols_seen) >= 2:
                findings.append(
                    DomainFinding(
                        finding_id=f"HR-FIND-MIXED-CURRENCY-PAY-{pay_col_candidate.upper()}",
                        title=f"Mixed-Currency Compensation Column `{pay_col_candidate}`",
                        severity="warning",
                        metric_name="distinct_currency_symbols",
                        metric_value=len(currency_symbols_seen),
                        interpretation=(
                            f"`{pay_col_candidate}` mixes multiple currency symbols "
                            f"({', '.join(sorted(currency_symbols_seen))}). Comparing or regressing raw values across "
                            "currencies corrupts compa-ratio and pay-equity math (EUR != USD != GBP)."
                        ),
                        recommended_action=(
                            "Normalize all pay to a single reporting currency (e.g., USD) using period-average FX rates "
                            "with a `currency_code` column, and normalize part-time rates to 1.0 FTE before Mincer "
                            "log-wage regressions."
                        ),
                        affected_columns=[pay_col_candidate],
                    )
                )

        # -------------------------------------------------------------------------
        # 12. Post-Outcome Measurement Leakage (e.g., post_training_score -> certification)
        # -------------------------------------------------------------------------
        post_measurement_cols = [
            k for k in row_keys if k.strip().lower().startswith(_POST_OUTCOME_PREFIXES)
        ]
        event_cols = [k for k in row_keys if _matches_any_token(k, _POST_OUTCOME_EVENT_TOKENS)]
        if rows and post_measurement_cols and event_cols:
            for pm_col in post_measurement_cols:
                for ev_col in event_cols:
                    pos_vals: list[float] = []
                    neg_vals: list[float] = []
                    for r in rows:
                        flag = _normalize_binary_flag(r.get(ev_col))
                        pm_val = _parse_dirty_number(r.get(pm_col))
                        if flag is None or pm_val is None:
                            continue
                        if flag == 1:
                            pos_vals.append(pm_val)
                        else:
                            neg_vals.append(pm_val)
                    if len(pos_vals) >= 2 and len(neg_vals) >= 2 and min(pos_vals) > max(neg_vals):
                        findings.append(
                            DomainFinding(
                                finding_id=f"HR-FIND-POST-OUTCOME-LEAKAGE-{pm_col.upper()}",
                                title=f"Post-Outcome Measurement Leakage via `{pm_col}`",
                                severity="critical",
                                metric_name="outcome_class_separation_gap",
                                metric_value=round(min(pos_vals) - max(neg_vals), 4),
                                interpretation=(
                                    f"`{pm_col}` perfectly separates `{ev_col}`: every event row scores >= {min(pos_vals):g} "
                                    f"and every non-event row scores <= {max(neg_vals):g}. Measurements taken AFTER the "
                                    "outcome cannot serve as predictors - this is temporal target leakage."
                                ),
                                recommended_action=(
                                    f"Drop `{pm_col}` from any predictive feature matrix for `{ev_col}`; use only "
                                    "pre-program measurements as baseline features and treat post measurements as "
                                    "evaluation outcomes."
                                ),
                                affected_columns=[pm_col, ev_col],
                            )
                        )

        # Fallback profile-level quantitative summary if sample_rows was empty
        if not findings:
            if rows:
                findings.append(
                    DomainFinding(
                        finding_id="HR-FIND-SCHEMA-READINESS",
                        title="HR Schema & Sub-Domain Quantitative Readiness Profile",
                        severity="insight",
                        metric_name="profiled_hr_column_count",
                        metric_value=profile.column_count,
                        interpretation=(
                            f"Profiled {profile.column_count} columns ({profile.row_count} rows) for sub-domain "
                            f"`{self.detect_sub_domain(profile)}`. Sample rows were provided but no HR-specific "
                            "quantitative pattern matched; rely on the generic SOTA statistical findings."
                        ),
                        recommended_action=(
                            "Add HR signal columns (tenure, compensation, ratings, absence, funnel outcomes) to enable "
                            "EEOC 80% DIR, Bradford Factor, survival, and pay equity diagnostics."
                        ),
                        affected_columns=profile.column_names[:6],
                    )
                )
            else:
                findings.append(
                    DomainFinding(
                        finding_id="HR-FIND-SCHEMA-READINESS",
                        title="HR Schema & Sub-Domain Quantitative Readiness Profile",
                        severity="insight",
                        metric_name="profiled_hr_column_count",
                        metric_value=profile.column_count,
                        interpretation=(
                            f"Profiled {profile.column_count} columns ({profile.row_count} rows) for sub-domain "
                            f"`{self.detect_sub_domain(profile)}`. Provide sample_rows to execute row-level EEOC 80% DIR, "
                            "Bradford Factor, Career Stagnation, and Compa-Ratio pay equity diagnostics."
                        ),
                        recommended_action=(
                            "Supply sample employee records to compute empirical EEOC Four-Fifths Disparate Impact Ratios, "
                            "Bradford absenteeism scores, and Compa-Ratio distributions."
                        ),
                        affected_columns=profile.column_names[:6],
                    )
                )

        return findings

    def get_competition_insights(self, sub_domain: str) -> list[CompetitionInsight]:
        """Return benchmark and econometric insights prioritized for the active HR sub-domain."""
        insights = list(HR_COMPETITION_INSIGHTS)
        if sub_domain == "compensation_pay_equity_and_rewards":
            insights.sort(key=lambda item: 0 if "Oaxaca-Blinder" in item.source_competition_or_benchmark else 1)
        elif sub_domain == "talent_acquisition_and_workforce_productivity":
            insights.sort(key=lambda item: 0 if "Bradford" in item.source_competition_or_benchmark else 1)
        return insights

    def get_step_by_step_workflow(self, sub_domain: str) -> list[str]:
        """Return step-by-step execution workflow for the sub-domain."""
        playbook = HR_PLAYBOOKS.get(sub_domain) or HR_PLAYBOOKS["attrition_retention_and_survival"]
        return list(playbook["workflow"])
