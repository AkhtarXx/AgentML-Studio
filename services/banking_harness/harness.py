"""Banking Industry Data Analysis Harness implementation."""

from __future__ import annotations

import bisect
import math
import re
import statistics
from datetime import date as _date_cls
from datetime import datetime as _dt_cls
from typing import Any, Literal

# Wave 2, Item 3: the B4a calibration slope/intercept is a healthcare-parity
# port (same pure-NumPy Newton-Raphson as healthcare_harness's calibration
# audit). NumPy is a core dependency (studio/trainer.py imports it
# unconditionally), so this adds no new dependency.
import numpy as np

from pydantic import BaseModel, ConfigDict, Field

import libs.harness_core.models as _core_models
from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.models import (
    AnalysisAngle,
    ColumnSchema,
    CompetitionInsight,
    CriticalityLevel,
    DatasetProfile,
    FieldGuidance,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from services.banking_harness.playbooks import (
    BANKING_AFFINITY_KEYWORDS,
    BANKING_ANALYSIS_ANGLES,
    BANKING_COMPETITION_INSIGHTS,
    BANKING_PLAYBOOKS,
    BANKING_QUALITY_GATES,
    CRITICAL_FIELD_PATTERNS,
    IGNORE_FIELD_PATTERNS,
    SUB_DOMAIN_KEYWORDS,
    SUB_DOMAINS,
)


class _FallbackDomainFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    finding_id: str
    title: str
    severity: Literal["critical", "warning", "insight"]
    metric_name: str
    metric_value: Any
    interpretation: str
    recommended_action: str
    affected_columns: list[str] = Field(default_factory=list)


def _create_domain_finding(**kwargs: Any) -> Any:
    cls = getattr(_core_models, "DomainFinding", _FallbackDomainFinding)
    return cls(**kwargs)


_NULL_STRINGS: frozenset[str] = frozenset(
    {"", "n/a", "na", "null", "none", "nan", "-", "--", "nil", "undefined"}
)

_LEAKAGE_TOKENS: tuple[str, ...] = (
    "charge_off_date",
    "charge_off_amt",
    "charge_off",
    "chargeoff",
    "recovery_amount",
    "recovery_amt",
    "recovery_rate",
    "recoveries",
    "recovery",
    "collection_fee",
    "collection_status",
    "collection_amt",
    "write_off",
    "writeoff",
    "foreclosure",
    "settlement_amt",
    "legal_action",
    "post_default",
    "chargeback_date",
    "repo_date",
    "auction_proceeds",
    # Post-outcome / next-window fields only knowable after the label is decided.
    "next_payment_status",
    "next_statement_status",
    "next_period_status",
    "next_cycle_status",
    "fraud_confirmed_after_review",
    "fraud_confirmed",
    "after_review",
    "post_outcome",
    "post_decision",
    "post_disbursal",
    "post_approval",
    "post_chargeback",
)

_PRINCIPAL_AND_LIMIT_TOKENS: tuple[str, ...] = (
    "principal",
    "credit_limit",
    "limit_bal",
    "overdraft_limit",
    "loan_amount",
    "loan_amt",
    "loan_amnt",
    "credit_amount",
    "amt_credit",
    "amt_goods_price",
    "limit",
    "ead",
    "ead_drawn",
    "orig_upb",
    "curr_upb",
    "disbursed",
    "disbursement",
    "original_balance",
    "orig_amt",
)

_INTEREST_RATE_TOKENS: tuple[str, ...] = (
    "interest_rate",
    "orig_interest_rate",
    "int_rate",
    "apr",
    "coupon",
    "nominal_rate",
    "loan_rate",
)

_KEY_RISK_COMPLETENESS_TOKENS: tuple[str, ...] = (
    "dpd",
    "days_past_due",
    "days_overdrawn",
    "delinquen",
    "d_39",
    "pay_0",
    "pay_2",
    "numberoftime30_59dayspastduenotworse",
    "numberoftimes90dayslate",
    "utilization",
    "revolvingutilizationofunsecuredlines",
    "b_1",
    "balance",
    "casa_balance",
    "drawn_balance",
    "oldbalanceorg",
    "credit_limit",
    "limit_bal",
    "overdraft_limit",
    "fico",
    "fico_range_low",
    "fico_orig",
    "credit_score",
    "bureau",
    "ext_source",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "p_2",
    "principal",
    "loan_amount",
    "loan_amnt",
    "credit_amount",
    "amt_credit",
    "amt_annuity",
    "installment",
    "dti",
    "debtratio",
    "debt_to_income",
    "transaction_amt",
    "transactionamt",
    "wire_amount_usd",
    "txn_amt",
    "amount",
)

_TARGET_TOKENS: tuple[str, ...] = (
    "is_default",
    "default_flag",
    "default_payment_next_month",
    "npl_default_flag",
    "default",
    "is_fraud",
    "isfraud",
    "fraud_flag",
    "fraud",
    "target",
    "chargeback",
    "bad_flag",
    "npl_flag",
    "seriousdlqin2yrs",
    "credit_risk",
    "loan_status",
    "class",
    "structuring_alert",
    "sar_filed",
    "deposit_churn_flag",
    "charged_off",
    "ifrs9_stage",
    "zero_bal_code",
    "riskperformance",
    "risk_performance",
    "claim_class",
    "application_denied",
    "loan_denied",
    "is_denied",
)

# Observation-point (application/scoring time) date columns.
_OBSERVATION_POINT_TOKENS: tuple[str, ...] = (
    "application_date",
    "app_date",
    "applied_date",
    "observation_date",
    "obs_date",
)

# Post-funding date columns populated only AFTER the observation point.
_POST_FUNDING_TOKENS: tuple[str, ...] = (
    "disbursement_date",
    "disbursed_date",
    "first_disbursement_date",
    "disbursement",
    "disbursed",
    "funding_date",
    "funded_date",
)

# Probability-of-default / loss-given-default style columns for [0, 1] bounds checks.
_PROBABILITY_TOKENS: tuple[str, ...] = (
    "pd",
    "pd_1yr",
    "prob_default",
    "probability_of_default",
    "lgd",
    "lgd_downturn",
    "loss_given_default",
)

_CURRENCY_SYMBOLS: tuple[str, ...] = ("$", "€", "£", "¥", "₹", "₩")

# Columns that unambiguously represent borrower age (exclude loan_age / months_on_book).
_BORROWER_AGE_COLUMNS: frozenset[str] = frozenset(
    {"age", "borrower_age", "customer_age", "applicant_age", "age_years"}
)

_ENTITY_ID_TOKENS: tuple[str, ...] = (
    "customer_id",
    "sme_customer_id",
    "client_id",
    "borrower_id",
    "obligor_id",
    "sk_id_curr",
    "user_id",
    "account_id",
    "loan_id",
    "loan_seq_num",
    "wire_id",
    "nameorig",
    "namedest",
    "remitter_bic",
    "card_id",
    "card1",
    "card2",
    "entity_id",
    "member_id",
)

_TEMPORAL_TOKENS: tuple[str, ...] = (
    "timestamp",
    "txn_date",
    "transaction_dt",
    "transactiondt",
    "transaction_date",
    "statement_date",
    "origination_date",
    "as_of_date",
    "reporting_date",
    "month",
    "vintage",
    "s_2",
    "time",
    "step",
)

# ECOA / Regulation B prohibited bases (12 CFR 1002.5). Token-ONLY matching:
# never substring-match (e.g. "trace_id" contains "race") to avoid false hits.
_PROTECTED_CLASS_TOKENS: tuple[str, ...] = (
    "race",
    "ethnicity",
    "ethnic",
    "sex",
    "gender",
    "marital_status",
    "marital",
    "marriage",
    "married",
    "nationality",
    "national_origin",
    "religion",
)

# Geographic / BISG-style proxies for protected classes (zip3 proxy methodology).
_GEO_PROXY_TOKENS: tuple[str, ...] = (
    "zip",
    "zip3",
    "zip5",
    "zip_code",
    "postal_code",
    "postcode",
    "census_tract",
)

# Age is an ECOA permitted-but-restricted characteristic (12 CFR 1002.12), not a
# prohibited class: flag with guidance rather than a hard gate failure. Loan-age
# style columns are NOT borrower age.
_AGE_PROXY_EXCLUDE_TOKENS: frozenset[str] = frozenset(
    {"loan", "account", "credit", "book", "mob", "vintage", "tenure", "employment"}
)

# Exact PD-column names eligible for the calibration (Brier/reliability) check.
_PD_COLUMN_NAMES: tuple[str, ...] = (
    "pd",
    "pd_1yr",
    "pd_model",
    "model_pd",
    "prob_default",
    "probability_of_default",
)

# Undrawn commitment columns enabling EAD = drawn + CCF * undrawn (Basel IRB).
_UNDRAWN_TOKENS: tuple[str, ...] = ("undrawn_commitment", "undrawn_amount", "unused_commitment")

# Long, unambiguous temporal tokens are safe for substring matching; short stems
# ("month", "time", "step") collide with ordinary features ("monthly_income",
# "NumberOfTime30_59DaysPastDueNotWorse") and must match as exact tokens only.
_TEMPORAL_LONG_TOKENS: tuple[str, ...] = (
    "timestamp",
    "txn_date",
    "transaction_dt",
    "transactiondt",
    "transaction_date",
    "statement_date",
    "origination_date",
    "as_of_date",
    "reporting_date",
)
_TEMPORAL_SHORT_TOKENS: tuple[str, ...] = ("month", "time", "step", "s_2", "vintage")

# AML originator/remitter columns used to group multi-day structuring windows.
_AML_GROUP_TOKENS: tuple[str, ...] = ("remitter_bic", "nameorig", "originator_account", "sender_account")

# --- Round-5 real-data fixes (banking-agent-r5) ---------------------------------
#
# P0-4 target hijack (Bank Marketing): the credit-status FEATURE column `default`
# captured every target-anchored engine (WoE/IV, EL/Brier, imbalance, AIR) and
# produced IV=13.18 nonsense plus 7 false-criticals. The core profiler now
# publishes a disambiguated ``resolved_target`` on DatasetProfile.metadata; the
# banking engines below consume it, VETO leakage-named resolutions, and refuse
# feature-like targets (numeric-continuous / high-cardinality) outright with a
# 'target ambiguous' insight instead of computing nonsense.

# Metadata keys the core layer may publish the resolved label under.
_RESOLVED_TARGET_META_KEYS: tuple[str, ...] = (
    "resolved_target",
    "resolved_target_column",
    "target_column",
)
# Tolerant name extraction keys when the metadata value is a mapping.
_RESOLVED_TARGET_NAME_KEYS: tuple[str, ...] = ("column", "name", "target", "column_name")

# A supervised label is binary / low-cardinality by construction; beyond this many
# distinct values the "target" is a plausible FEATURE and every engine anchored on
# it produces nonsense (HR 'Hit target', any count/amount column).
_MAX_TARGET_CARDINALITY = 10

# IV sanity bound (Siddiqi already treats IV > 0.5 as suspicious): IV beyond this
# ceiling is target contamination (a feature picked as target, a post-outcome
# field, or a label proxy) and is flagged as such, never silently accepted.
_IV_CONTAMINATION_CEILING = 3.0

# Day-offset columns ("days since X" / pdays-style counters) whose impossible
# values are structural missing markers: Bank Marketing pdays=999 ("not
# previously contacted", 96.3% of the file), the old bank.csv pdays=-1 encoding,
# and 9999/99999-style caps.
_DAY_OFFSET_TOKENS: tuple[str, ...] = (
    "pdays",
    "days_past_due",
    "days_since",
    "dpd",
    "months_since",
    "days_last",
)
_DAY_OFFSET_SENTINELS: frozenset[float] = frozenset({-1.0, 999.0, 9999.0, 99999.0})

# Coded-categorical domain audit (Taiwan UCI 350: EDUCATION 0/4/5/6, MARRIAGE 0,
# PAY_* -2/-1): scan low-cardinality integer-coded columns for category codes
# outside the documented/1-based range and list them as 'undocumented category
# value' warnings.
_CODED_CATEGORY_MAX_DISTINCT = 12
_CODED_RARE_CODE_SHARE = 0.01
_CODED_ZERO_CODE_SHARE = 0.05
_CODED_NEGATIVE_CODE_SHARE = 0.50
_CODED_COUNT_LIKE_MODAL_SHARE = 0.80
_CODED_COUNT_LIKE_TOKENS: frozenset[str] = frozenset(
    {
        "number", "num", "count", "cnt", "times", "qty", "quantity",
        "amount", "amt", "balance", "bal", "rate", "ratio", "score",
        "income", "salary", "wage", "age", "days", "months", "year", "years",
        "dependents", "term", "tenure", "duration", "fico",
    }
)

# Moderate missingness band: below BNK-GATE-04's 50% bureau blocker, above the
# noise floor. GMSC MonthlyIncome 'NA' sits at 19.8% — invisible before.
_MODERATE_MISSINGNESS_SHARE = 0.05
_MODERATE_MISSINGNESS_WARNING_SHARE = 0.10

# --- Round-7 (P1.11) banking blind-spot constants --------------------------------
#
# PaySim-class leakage (L07 F8/F18): the simulator writes fraud as a full-balance
# drain, so `amount == oldbalanceOrg` and `newbalanceOrig == 0` encode the label.
# Fraud-like targets only; balance columns must be PaySim-style org/dest pairs.
_FRAUD_TARGET_TOKENS: tuple[str, ...] = (
    "is_fraud",
    "isfraud",
    "fraud_flag",
    "fraud",
    "chargeback",
    "sar_filed",
    "structuring_alert",
)
# Shares computed on event (label==1) vs non-event rows: the label is encoded
# when the pattern fires on events but rarely on non-events.
_PAYSIM_EVENT_SHARE_MIN = 0.60
_PAYSIM_CONTRAST_MIN = 0.30
_PAYSIM_AMOUNT_TOL = 0.005  # relative tolerance on |amount - oldbalanceOrg|

# Generic near-perfect-separation screen: single-feature event separation (KS
# from the existing WoE/IV bin machinery) at/above this is a leakage smell, not
# skill (Wynants et al. BMJ 2020 "too good to be true" basis; L07 F8/F18).
_KS_NEAR_PERFECT = 0.95
_KS_MIN_EVENTS = 3
_KS_MIN_GOODS = 3

# Selection-bias (accepted-only population) signature (L07 F15): an
# application-outcome column whose values are single-class accepted, alongside a
# default/fraud-style target. Reject inference does NOT reliably fix this
# (Ehrhardt et al. 2021; "Illusion of Improvement", arXiv 2606.18479).
_DECISION_OUTCOME_TOKENS: tuple[str, ...] = (
    "accepted",
    "approved",
    "approval",
    "application_outcome",
    "application_status",
    "app_outcome",
    "credit_decision",
    "underwriting_decision",
    "decision_outcome",
)
_DECISION_MAX_DISTINCT = 4

# Label-maturity signature (L07 F20): origination/disbursement date + an
# observation/performance-window column -> recent vintages' defaults may not
# have matured (right-censoring); vintage analysis required.
_ORIGINATION_DATE_TOKENS: tuple[str, ...] = (
    "origination_date",
    "orig_date",
    "vintage_date",
    "disbursement_date",
    "disbursed_date",
    "first_disbursement_date",
    "funding_date",
    "funded_date",
)
_OBSERVATION_WINDOW_TOKENS: tuple[str, ...] = (
    "observation_window",
    "obs_window",
    "performance_window",
    "window_months",
    "horizon",
    "horizon_months",
    "months_on_book",
    "mob",
    "loan_age",
    "loan_term",
    "orig_term",
    "term_months",
)

# Wave 2 (BNK-FIND-15 structured upgrade, R1 item 8 / R2 item 11): the
# recommended maturation window by label style. Fraud-style labels carry the
# measured chargeback delay (Report 11 F8: median 7-day delay, 15% never
# mature; naive training on labels-known-today measured AUC-PR 0.158 vs
# 0.930 with 14-day-matured labels - the strongest measured label-maturity
# case in the corpus); credit-style defaults mature over the 90+ DPD
# definition. Both are provisional defaults - confirm the profile (the OTIF
# pattern: a named profile is a benchmark, a default is a placeholder).
_FRAUD_STYLE_TARGET_TOKENS: tuple[str, ...] = _FRAUD_TARGET_TOKENS
_MATURATION_DAYS_BY_LABEL_STYLE: dict[str, int | None] = {"fraud": 14, "credit": 90, "unresolved": None}
_MATURATION_PROFILE = "provisional_default"
_MATURATION_SOURCE_BY_STYLE: dict[str, str] = {
    "fraud": (
        "fraud chargeback maturation window (median 7-day chargeback delay, 15% never mature; "
        "Report 11 F8) - provisional, confirm profile"
    ),
    "credit": "credit default maturation window (90+ days-past-due default definition) - provisional, confirm profile",
}
# Split metadata keys that declare the as-of time for the matured-share
# cross-check (the split manifest's cutoff / snapshot date).
_MATURITY_AS_OF_METADATA_KEYS: tuple[str, ...] = ("split_cutoff", "cutoff", "snapshot_date", "as_of_date")
# Recent-vintage (immature) share tolerance for the cross-check; mirrors the
# split audit's quarter-of-rows convention in training_split.split_warnings.
_IMMATURE_VINTAGE_SHARE_MAX = 0.25

# GMSC/Taiwan sentinel family (L07 F14): 96 AND 98 both present on a
# past-due/delinquency count column is the named Give-Me-Some-Credit sentinel
# pair, independent of the legacy 'number*-in-name' heuristic.
_DELINQUENCY_COUNT_KEY_TOKENS: tuple[str, ...] = (
    "pastdue",
    "past_due",
    "dayslate",
    "days_late",
    "delinquen",
    "90dayslate",
    "60_89",
)


def _is_day_offset_column(col_name: str) -> bool:
    """True for pdays-style day-offset counters ('pdays', '*_days', 'days_since_*')."""
    lower = col_name.lower()
    return lower.endswith("_days") or lower == "pdays" or _matches_token_only(col_name, _DAY_OFFSET_TOKENS)


def _is_delinquency_count_column(col_name: str) -> bool:
    """True for past-due / delinquency count columns (GMSC 96/98 sentinel family).

    Matches the legacy 'number-of-*' heuristic plus the wider *_past_due /
    delinquency-count naming family (L07 F14): NumberOfTime30_59DaysPastDueNotWorse,
    NumberOfTimes90DaysLate, times_past_due_90d, delinquency_count_60d, ...
    """
    lower = col_name.lower()
    tokens = _tokenize_identifier(col_name)
    if not any(k in lower for k in _DELINQUENCY_COUNT_KEY_TOKENS):
        return False
    return (
        bool(tokens & {"number", "num", "count", "cnt", "times", "n"})
        or "past_due" in lower
        or "pastdue" in lower
        or "delinquen" in lower
        or "days_late" in lower
        or "dayslate" in lower
    )


def _paysim_balance_role(col_name: str) -> str | None:
    """Classify a PaySim-style balance column into old/new x org/dest roles.

    Matches 'oldbalanceOrg' / 'newbalanceOrig' / 'oldbalanceDest' /
    'newbalanceDest' and their snake_case variants; generic 'balance' columns
    (drawn_balance, casa_balance) never match.
    """
    flat = re.sub(r"[^a-z0-9]", "", col_name.lower())
    for prefix, role in (
        ("oldbalanceorg", "old_org"),
        ("newbalanceorig", "new_org"),
        ("oldbalancedest", "old_dest"),
        ("newbalancedest", "new_dest"),
    ):
        if flat.startswith(prefix) or prefix in flat:
            return role
    return None


def _ks_from_pairs(
    pairs: list[tuple[float | None, int]],
    total_goods: int,
    total_bads: int,
) -> float:
    """Kolmogorov-Smirnov separation (max |F_bads - F_goods|) for one feature.

    Exact univariate KS on the sorted value/label pairs the WoE/IV engine already
    extracts: the running cumulative event-rate gap evaluated at each distinct
    value boundary (ties grouped). This is the classic scorecard KS screening
    statistic; a value near 1.0 means one feature alone separates the classes.
    """
    if total_goods <= 0 or total_bads <= 0:
        return 0.0
    vals = sorted((v, t) for v, t in pairs if v is not None)
    ks = 0.0
    g = b = 0
    i = 0
    n = len(vals)
    while i < n:
        v = vals[i][0]
        while i < n and vals[i][0] == v:
            if vals[i][1] == 1:
                b += 1
            else:
                g += 1
            i += 1
        ks = max(ks, abs(b / total_bads - g / total_goods))
    return ks


def _chi2_sf(stat: float, df: int) -> float:
    """Upper-tail p-value of a chi-square statistic with ``df`` degrees of freedom.

    Regularized incomplete gamma Q(df/2, stat/2) via the classic
    series/continued-fraction pair (pure stdlib; Numerical Recipes gser/gcf).
    """
    if df <= 0:
        return 0.0
    if stat <= 0.0:
        return 1.0
    half_df = df / 2.0
    half_x = stat / 2.0
    log_norm = -half_x + half_df * math.log(half_x) - math.lgamma(half_df)

    def _series(s: float, x: float) -> float:
        term = 1.0 / s
        total = term
        a = s
        for _ in range(500):
            a += 1.0
            term *= x / a
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        return total * math.exp(log_norm)

    def _continued_fraction(s: float, x: float) -> float:
        tiny = 1e-300
        b = x + 1.0 - s
        c = 1.0 / tiny
        d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
        h = d
        for i in range(1, 500):
            an = -float(i) * (float(i) - s)
            b += 2.0
            d = an * d + b
            if abs(d) < tiny:
                d = tiny
            c = b + an / c
            if abs(c) < tiny:
                c = tiny
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-14:
                break
        return math.exp(log_norm) * h

    if half_x < half_df + 1.0:
        return max(0.0, min(1.0, 1.0 - _series(half_df, half_x)))
    return max(0.0, min(1.0, _continued_fraction(half_df, half_x)))


def _column_name_from_resolved_target(raw: Any) -> str | None:
    """Tolerantly extract a column name from a resolved-target metadata value.

    Accepts a bare column-name string or a mapping carrying the name under
    'column'/'name'/'target' (the core profiler publishes a plain string).
    """
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if isinstance(raw, dict):
        for key in _RESOLVED_TARGET_NAME_KEYS:
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _target_looks_like_feature(
    col_name: str,
    profile: DatasetProfile,
    rows: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Guard (P0-4): True when the proposed target column is a plausible FEATURE.

    Numeric-continuous or high-cardinality columns (more than
    ``_MAX_TARGET_CARDINALITY`` distinct values) are features, not labels — HR's
    'Hit target' performance metric, any count/amount column, a 30-category
    string field. Engines must refuse them rather than compute nonsense
    IV/EL/imbalance statistics against them.
    """
    seen: set[Any] = set()
    numeric_seen = 0
    value_rows = 0
    for r in rows[:500]:
        if not isinstance(r, dict):
            continue
        v = r.get(col_name)
        if v is None or (isinstance(v, str) and v.strip().lower() in _NULL_STRINGS):
            continue
        value_rows += 1
        if _parse_dirty_number(v) is not None:
            numeric_seen += 1
        if len(seen) <= _MAX_TARGET_CARDINALITY:
            seen.add(v if isinstance(v, (int, float, bool)) else str(v))
        if len(seen) > _MAX_TARGET_CARDINALITY:
            break
    col = profile.get_column(col_name)
    for v in (col.sample_values if col is not None else []) or []:
        if v is None or (isinstance(v, str) and v.strip().lower() in _NULL_STRINGS):
            continue
        seen.add(v if isinstance(v, (int, float, bool)) else str(v))
    distinct = max(len(seen), col.unique_count if col is not None else 0)
    if distinct <= _MAX_TARGET_CARDINALITY:
        return False, ""
    mostly_numeric = numeric_seen >= max(0.8 * value_rows, 1.0) or (
        col is not None and col.dtype == "numeric" and value_rows == 0
    )
    if mostly_numeric:
        reason = f"numeric-continuous ({distinct}+ distinct values)"
    else:
        reason = f"high-cardinality ({distinct}+ distinct categories)"
    return True, reason


def _resolve_target_column(
    profile: DatasetProfile,
    col_names: list[str],
    rows: list[dict[str, Any]],
) -> tuple[str | None, str | None, str]:
    """Resolve the supervised label column for the target-anchored banking engines.

    Authority order (P0-4 fix):
    1. Core-layer disambiguation: ``profile.metadata['resolved_target']`` (or
       ``resolved_target_column``/``target_column``) — consumed when it names a
       real column. Leakage-named columns are VETOED: banking treats
       post-default fields (recoveries, next_payment_status, ...) as features
       to drop, never as labels.
    2. Historic fallback: the first schema column matching the banking target
       lexicon (skipping leakage-named columns).

    A candidate that is actually a plausible FEATURE (numeric-continuous or
    high-cardinality) is refused: returns ``(None, candidate, reason)`` so the
    caller emits a 'target ambiguous' insight instead of computing nonsense
    IV/EL/imbalance numbers.
    """
    meta = getattr(profile, "metadata", None) or {}
    for key in _RESOLVED_TARGET_META_KEYS:
        if key not in meta:
            continue
        resolved_name = _column_name_from_resolved_target(meta[key])
        if resolved_name is None:
            continue
        if profile.get_column(resolved_name) is None and resolved_name not in col_names:
            continue  # names an unknown column -> try the next metadata key
        if _matches_any_token(resolved_name, _LEAKAGE_TOKENS):
            break  # post-outcome column: veto as a label, fall back to the lexicon
        refused, why = _target_looks_like_feature(resolved_name, profile, rows)
        if refused:
            return None, resolved_name, why
        return resolved_name, None, ""

    for cname in col_names:
        if _matches_any_token(cname, _TARGET_TOKENS) and not _matches_any_token(cname, _LEAKAGE_TOKENS):
            refused, why = _target_looks_like_feature(cname, profile, rows)
            if refused:
                return None, cname, why
            return cname, None, ""
    return None, None, ""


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
        if cand in tokens or (len(cand) >= 4 and cand in lower):
            return True
    return False


def _parse_dirty_number(val: Any) -> float | None:
    """Parse numbers from raw scalars or dirty currency/parenthesis/percent strings."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if isinstance(val, str):
        s = val.strip()
        if s.lower() in _NULL_STRINGS:
            return None
        is_neg_paren = s.startswith("(") and s.endswith(")")
        if is_neg_paren:
            s = s[1:-1].strip()
        # Mixed European ("1.234,56") vs US ("1,234.56") separators: the
        # rightmost separator is the decimal mark when both are present.
        if "," in s and "." in s:
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", "")
        cleaned = (
            s.replace(",", "")
            .replace("$", "")
            .replace("€", "")
            .replace("£", "")
            .replace("¥", "")
            .replace("₹", "")
            .replace("₩", "")
            .replace("%", "")
            .strip()
        )
        if not cleaned or cleaned.lower() in _NULL_STRINGS:
            return None
        try:
            fval = float(cleaned)
            if is_neg_paren:
                fval = -abs(fval)
            return fval if math.isfinite(fval) else None
        except ValueError:
            return None
    return None


def _parse_binary_target(val: Any, one_two_coding: bool = False) -> int | None:
    """Coerce numeric or categorical target values (0/1, Fully Paid/Charged Off, stage 1..3) to binary 0/1.

    When ``one_two_coding`` is True (UCI German Credit style `class` targets coded
    1=good, 2=bad with no zeros), 2 maps to 1 (bad) and 1 maps to 0 (good).
    """
    num = _parse_dirty_number(val)
    if num is not None:
        if one_two_coding:
            if num in (1.0, 2.0):
                return int(num == 2.0)
            return 1 if num > 0 else 0
        if num in (0.0, 1.0):
            return int(num)
        if num in (2.0, 3.0):  # e.g. IFRS9 Stage 2/3 or German Credit 1/2
            return 1
        return 1 if num > 0 else 0
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "default", "charged off", "charged_off", "bad", "fraud", "late", "npl"):
            return 1
        if s in ("0", "false", "no", "fully paid", "current", "good", "legit", "performing"):
            return 0
    return None


def _detect_one_two_target_coding(target_col: str | None, rows: list[dict[str, Any]]) -> bool:
    """Return True when the target column is coded as UCI German `class` 1=good / 2=bad (no zeros).

    Guards against silently mapping *both* classes to the positive event, which
    would corrupt event-rate gates and WoE/IV screening.
    """
    if not target_col or not rows:
        return False
    distinct: set[float] = set()
    for r in rows:
        if not isinstance(r, dict):
            continue
        val = r.get(target_col)
        if isinstance(val, bool):
            return False
        if isinstance(val, str):
            if val.strip().lower() in _NULL_STRINGS:
                continue
            num = _parse_dirty_number(val)
            if num is None:
                return False  # categorical labels use the string mapping
        else:
            num = _parse_dirty_number(val)
            if num is None:
                continue
        if num not in (1.0, 2.0):
            return False
        distinct.add(num)
    return distinct == {1.0, 2.0}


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


def _matches_token_only(col_name: str, candidates: tuple[str, ...]) -> bool:
    """Token-set-only matcher (no substring fallback) for lexicons with collision-prone stems."""
    tokens = _tokenize_identifier(col_name)
    return any(cand in tokens for cand in candidates)


def _is_borrower_age_column(col_name: str) -> bool:
    """True for borrower-age columns (ECOA permitted-but-restricted characteristic).

    Excludes loan_age / months_on_book / vintage style account-age columns so that
    e.g. Freddie Mac's `loan_age` is never mistaken for a protected-class proxy.
    """
    lower = col_name.lower()
    if lower in _BORROWER_AGE_COLUMNS or lower in ("dob", "date_of_birth", "birth_date"):
        return True
    tokens = _tokenize_identifier(col_name)
    if "days_birth" in tokens:
        return True
    return "age" in tokens and not (_AGE_PROXY_EXCLUDE_TOKENS & tokens)


def _parse_temporal_value(val: Any) -> tuple[float | None, bool]:
    """Parse a cell into a sortable temporal key.

    Returns (key, is_calendar): ISO date/datetime strings and date objects parse to
    epoch seconds (is_calendar=True, window math in days); plain numerics pass
    through unchanged (is_calendar=False, window math in the column's own units).
    """
    if val is None or isinstance(val, bool):
        return None, False
    if isinstance(val, _dt_cls):
        try:
            return val.timestamp(), True
        except (OSError, OverflowError, ValueError):
            return None, False
    if isinstance(val, _date_cls):
        return float(val.toordinal()) * 86400.0, True
    if isinstance(val, (int, float)):
        f = float(val)
        return (f, False) if math.isfinite(f) else (None, False)
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in _NULL_STRINGS:
            return None, False
        try:
            return _dt_cls.fromisoformat(s).timestamp(), True
        except ValueError:
            num = _parse_dirty_number(s)
            return (num, False) if num is not None else (None, False)
    return None, False


def _find_temporal_column(
    profile: DatasetProfile,
    rows: list[dict[str, Any]],
    col_names: list[str],
    exclude: str | None = None,
) -> tuple[str | None, list[float | None], bool]:
    """Locate the best temporal key column and parse per-row sortable keys.

    Returns (column, parsed_values, is_calendar). A column qualifies when it matches
    the temporal lexicon / datetime dtype and parses in >= 80% of rows with >= 2
    distinct keys.
    """
    for cname in col_names:
        if cname == exclude or _matches_any_token(cname, _TARGET_TOKENS):
            continue
        col_obj = profile.get_column(cname)
        if not (
            _matches_any_token(cname, _TEMPORAL_LONG_TOKENS)
            or _matches_token_only(cname, _TEMPORAL_SHORT_TOKENS)
            or (col_obj is not None and col_obj.dtype == "datetime")
            or (col_obj is not None and "temporal" in col_obj.semantic_tags)
        ):
            continue
        parsed: list[float | None] = []
        is_calendar = False
        ok = 0
        for r in rows:
            v, cal = _parse_temporal_value(r.get(cname))
            parsed.append(v)
            if v is not None:
                ok += 1
                if cal:
                    is_calendar = True
        distinct = {p for p in parsed if p is not None}
        if len(rows) > 0 and ok >= max(1, int(0.8 * len(rows))) and len(distinct) >= 2:
            return cname, parsed, is_calendar
    return None, [], False


def _quantile_edges(sorted_vals: list[float], n_bins: int) -> list[float]:
    """Interior quantile cut points (linear interpolation) over sorted sample values."""
    if n_bins <= 1 or len(sorted_vals) < 2:
        return []
    n = len(sorted_vals)
    edges: list[float] = []
    for k in range(1, n_bins):
        pos = k * n / n_bins
        idx = min(int(pos), n - 1)
        frac = pos - int(pos)
        lo = sorted_vals[max(idx - 1, 0)]
        hi = sorted_vals[idx]
        val = lo + (hi - lo) * frac
        if not edges or val > edges[-1] + 1e-12:
            edges.append(val)
    return edges


def _woe_iv_from_counts(
    bin_counts: list[list[int]],
    total_goods: int,
    total_bads: int,
) -> tuple[list[float], float]:
    """Laplace-smoothed Weight of Evidence per bin plus total Information Value."""
    woes: list[float] = []
    iv_total = 0.0
    # Laplace: +0.5 per bin in the numerator needs +0.5*k in the denominator, so
    # the smoothed distributions still sum to 1 (else a no-signal feature gets IV > 0).
    denom_g = float(total_goods) + 0.5 * len(bin_counts)
    denom_b = float(total_bads) + 0.5 * len(bin_counts)
    for g, b in bin_counts:
        dist_g = (g + 0.5) / denom_g
        dist_b = (b + 0.5) / denom_b
        woe = math.log(dist_g / dist_b)
        woes.append(woe)
        iv_total += (dist_g - dist_b) * woe
    return woes, iv_total


def _pool_adjacent_violators(
    woes: list[float], weights: list[int], decreasing: bool
) -> list[list[int]]:
    """PAVA coarse-classing: group consecutive bin indices into monotone blocks.

    Returns [start, end) index ranges whose pooled WoE is monotone (non-increasing
    when ``decreasing`` else non-decreasing), weighted by bin populations.
    """
    blocks: list[tuple[float, float, int, int]] = []  # (pooled_woe, weight, start, span)
    for i, (v, w) in enumerate(zip(woes, weights)):
        blocks.append((v, float(w), i, 1))
        while len(blocks) >= 2:
            v1, w1, s1, c1 = blocks[-2]
            v2, w2, _, _ = blocks[-1]
            if (decreasing and v1 < v2) or ((not decreasing) and v1 > v2):
                blocks[-2:] = [((v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, s1, c1 + 1)]
            else:
                break
    return [[s, s + c] for _, _, s, c in blocks]


_MIN_WOE_REVERSAL_MAGNITUDE = 1.25


def _numeric_woe_iv(
    pairs: list[tuple[float | None, int]],
    total_goods: int,
    total_bads: int,
) -> dict[str, Any] | None:
    """Monotonic quantile WoE/IV engine for one numeric feature.

    Bins the feature into 5-10 quantile bins (auto-capped by sample size and event
    scarcity), merges under-populated bins, computes Laplace-smoothed per-bin WoE and
    IV (missing values kept as an explicit bin), coarse-classes adjacent violators
    (PAVA) to a monotone WoE sequence, and derives a LightGBM/XGBoost-style
    ``monotone_constraints`` direction hint (+1: event rate rises with value,
    -1: falls, 0: flat / strongly non-monotone).
    """
    valid = [(v, t) for v, t in pairs if v is not None]
    if len(valid) < 2:
        return None
    distinct = sorted({v for v, _ in valid})
    if len(distinct) < 2:
        return None
    n_bins = min(10, max(5, len(valid) // 4))
    # Event-scarcity cap: ~5 events per bin kills fake IV from fine binning
    # of noisy CONTINUOUS features on small n (Round 5 self-fix). Discrete
    # features (<= 10 distinct levels, the standard discrete/continuous
    # cutoff in binning libraries) are exempt and binned per level instead —
    # scorecard practice bins discrete levels directly, and level-merging
    # destroys real W-shapes (0-inquiries thin-file risk vs 1-2 safe vs
    # 6-9 credit-hungry must stay distinct levels to show 2 reversals).
    # Laplace smoothing + the IV>3 contamination check guard the discrete case.
    if len(distinct) <= 10:
        n_bins = len(distinct)
    else:
        n_bins = min(n_bins, max(3, min(total_goods, total_bads) // 5))
        n_bins = min(n_bins, len(distinct))
    if n_bins < 2:
        return None
    edges = _quantile_edges(sorted(v for v, _ in valid), n_bins)
    if not edges:
        return None

    k = len(edges) + 1
    # per-bin [goods, bads, min_val, max_val]
    bins0: list[list[float]] = [[0, 0, math.inf, -math.inf] for _ in range(k)]
    for v, t in valid:
        i = bisect.bisect_left(edges, v)
        bins0[i][t] += 1
        if v < bins0[i][2]:
            bins0[i][2] = v
        if v > bins0[i][3]:
            bins0[i][3] = v
    merged = [c for c in bins0 if c[0] + c[1] > 0]
    # min bin population: merge under-populated bins into their neighbor
    min_bin = 2
    squeezed: list[list[float]] = []
    for c in merged:
        if squeezed and c[0] + c[1] < min_bin:
            squeezed[-1][0] += c[0]
            squeezed[-1][1] += c[1]
            squeezed[-1][2] = min(squeezed[-1][2], c[2])
            squeezed[-1][3] = max(squeezed[-1][3], c[3])
        else:
            squeezed.append([c[0], c[1], c[2], c[3]])
    if len(squeezed) > 1 and squeezed[0][0] + squeezed[0][1] < min_bin:
        head = squeezed.pop(0)
        squeezed[0][0] += head[0]
        squeezed[0][1] += head[1]
        squeezed[0][2] = min(squeezed[0][2], head[2])
        squeezed[0][3] = max(squeezed[0][3], head[3])
    if len(squeezed) < 2:
        return None

    counts = [[int(c[0]), int(c[1])] for c in squeezed]
    raw_woes, iv_value_bins = _woe_iv_from_counts(counts, total_goods, total_bads)
    iv_total = iv_value_bins
    bin_rows: list[dict[str, Any]] = []
    for (g, b), c, woe in zip(counts, squeezed, raw_woes):
        lo, hi = c[2], c[3]
        label = f"[{lo:g}, {hi:g}]" if lo != hi else f"= {lo:g}"
        bin_rows.append({"bin": label, "n": g + b, "goods": g, "bads": b, "woe": round(woe, 4)})
    missing_g = sum(1 for v, t in pairs if v is None and t == 0)
    missing_b = sum(1 for v, t in pairs if v is None and t == 1)
    if missing_g or missing_b:
        _, miss_iv = _woe_iv_from_counts([[missing_g, missing_b]], total_goods, total_bads)
        iv_total += miss_iv
        miss_woe = math.log(((missing_g + 0.5) / (total_goods + 1.0)) / ((missing_b + 0.5) / (total_bads + 1.0)))
        bin_rows.append(
            {
                "bin": "missing",
                "n": missing_g + missing_b,
                "goods": missing_g,
                "bads": missing_b,
                "woe": round(miss_woe, 4),
            }
        )

    # Monotonicity diagnostics on the raw (pre-pooling) WoE sequence. "Strongly
    # non-monotone" = a W-shaped sequence: >= 2 direction reversals with cumulative
    # wrong-direction movement >= 1.25 WoE units. A single reversal (U-shape) on a
    # tiny sample is usually binning noise (e.g. German Credit duration_months) and
    # is left at insight severity.
    deltas = [raw_woes[i + 1] - raw_woes[i] for i in range(len(raw_woes) - 1)]
    reversal_count = 0
    reversal_magnitude = 0.0
    prev_sign = 0
    for d in deltas:
        sign = 1 if d > 1e-9 else (-1 if d < -1e-9 else 0)
        if sign != 0 and prev_sign != 0 and sign != prev_sign:
            reversal_count += 1
            reversal_magnitude += abs(d)
        if sign != 0:
            prev_sign = sign
    strongly_non_monotone = (
        reversal_count >= 2 and reversal_magnitude >= _MIN_WOE_REVERSAL_MAGNITUDE
    )

    # coarse-class both directions, keep the monotone fit with the higher pooled IV
    weights = [g + b for g, b in counts]

    def _pooled_iv(blocks: list[list[int]]) -> float:
        grouped = [
            [sum(counts[i][0] for i in range(a, b)), sum(counts[i][1] for i in range(a, b))]
            for a, b in blocks
        ]
        _, piv = _woe_iv_from_counts(grouped, total_goods, total_bads)
        return piv

    inc_blocks = _pool_adjacent_violators(raw_woes, weights, decreasing=False)
    dec_blocks = _pool_adjacent_violators(raw_woes, weights, decreasing=True)
    if _pooled_iv(dec_blocks) >= _pooled_iv(inc_blocks):
        direction, coarse_blocks = 1, dec_blocks  # WoE falls as value rises -> event rate up
    else:
        direction, coarse_blocks = -1, inc_blocks  # WoE rises as value rises -> event rate down
    if strongly_non_monotone or len(coarse_blocks) <= 1:
        constraint = 0
    else:
        constraint = direction

    return {
        "iv": iv_total,
        "n_bins": len(counts) + (1 if (missing_g or missing_b) else 0),
        "bins": bin_rows,
        "reversal_count": reversal_count,
        "reversal_magnitude": round(reversal_magnitude, 4),
        "strongly_non_monotone": strongly_non_monotone,
        "monotone_constraint": constraint,
    }


def _psi_parts(
    ref_vals: list[float], act_vals: list[float]
) -> tuple[float, list[int], list[int]] | None:
    """PSI plus the raw reference/actual bin counts behind it.

    Bin edges come from the reference window's quantiles (10 deciles at n>=50,
    5 bins at n>=20, else 3); proportions are 0.5-smoothed so empty bins stay finite.
    The raw counts feed the chi-square homogeneity companion (sample-size-aware,
    unlike the conventional Lewis-1994 PSI bands — du Pisanie et al. 2023).
    """
    if len(ref_vals) < 2 or len(act_vals) < 2:
        return None
    n_bins = 10 if len(ref_vals) >= 50 else (5 if len(ref_vals) >= 20 else 3)
    n_bins = min(n_bins, len(set(ref_vals)))
    if n_bins < 2:
        return None
    edges = _quantile_edges(sorted(ref_vals), n_bins)
    if not edges:
        return None
    k = len(edges) + 1
    ref_counts = [0] * k
    act_counts = [0] * k
    for v in ref_vals:
        ref_counts[bisect.bisect_left(edges, v)] += 1
    for v in act_vals:
        act_counts[bisect.bisect_left(edges, v)] += 1
    psi = 0.0
    for i in range(k):
        if ref_counts[i] == 0 and act_counts[i] == 0:
            continue
        e = (ref_counts[i] + 0.5) / (len(ref_vals) + 0.5 * k)
        a = (act_counts[i] + 0.5) / (len(act_vals) + 0.5 * k)
        psi += (a - e) * math.log(a / e)
    return psi, ref_counts, act_counts


def _psi_score(ref_vals: list[float], act_vals: list[float]) -> float | None:
    """Population Stability Index of ``act_vals`` against ``ref_vals``."""
    parts = _psi_parts(ref_vals, act_vals)
    return parts[0] if parts is not None else None


def _psi_chi_square_p(ref_counts: list[int], act_counts: list[int]) -> tuple[int, float]:
    """Chi-square homogeneity companion for a PSI bin table -> (bins_used, p-value).

    Pearson statistic on the 2 x k reference/actual bin table with pooled
    expected counts (bins empty in both windows excluded). Unlike the
    Lewis-1994 PSI bands this p-value scales with sample size and bin count
    (Yurdakul & Naranjo; du Pisanie & Visagie 2023), so report both.
    """
    n_ref = sum(ref_counts)
    n_act = sum(act_counts)
    if n_ref <= 0 or n_act <= 0:
        return 0, 1.0
    n_tot = n_ref + n_act
    chi2 = 0.0
    bins_used = 0
    for rc, ac in zip(ref_counts, act_counts):
        col_tot = rc + ac
        if col_tot <= 0:
            continue
        bins_used += 1
        exp_r = n_ref * col_tot / n_tot
        exp_a = n_act * col_tot / n_tot
        chi2 += (rc - exp_r) ** 2 / exp_r + (ac - exp_a) ** 2 / exp_a
    if bins_used < 2:
        return bins_used, 1.0
    return bins_used, round(_chi2_sf(chi2, bins_used - 1), 6)


def _coalesce_rows(
    profile: DatasetProfile,
    sample_rows: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Return sample_rows if non-empty, otherwise reconstruct rows from ColumnSchema.sample_values."""
    if sample_rows:
        return [r for r in sample_rows if isinstance(r, dict) and r]
    max_len = max((len(c.sample_values) for c in profile.columns), default=0)
    if max_len == 0:
        return []
    reconstructed: list[dict[str, Any]] = []
    for idx in range(max_len):
        row: dict[str, Any] = {}
        for col in profile.columns:
            if idx < len(col.sample_values):
                row[col.name] = col.sample_values[idx]
        if row:
            reconstructed.append(row)
    return reconstructed


class BankingHarness(BaseIndustryHarness):
    """Domain-specific harness for Banking, Credit Risk, Fraud Detection & Loan Portfolio analytics."""

    industry = IndustryType.BANKING

    def detect_affinity(self, profile: DatasetProfile) -> float:
        """Compute banking affinity score in [0.0, 1.0] based on schema keywords and semantics."""
        if not profile.columns and not profile.dataset_name:
            return 0.0

        col_names_lower = {c.name.lower() for c in profile.columns}

        # Check for European Cardholder PCA Fraud signature (Time, V1..V28, Amount, Class)
        pca_v_cols = {c for c in col_names_lower if re.fullmatch(r"v([1-9]|1[0-9]|2[0-8])", c)}
        if len(pca_v_cols) >= 3 and ("amount" in col_names_lower or "class" in col_names_lower):
            return 0.96

        # Kaggle Santander Customer Transaction Prediction signature (ID_code, target, var_0..var_N)
        santander_var_cols = {c for c in col_names_lower if re.fullmatch(r"var_\d+", c)}
        if len(santander_var_cols) >= 5 and (
            "id_code" in col_names_lower or "target" in col_names_lower
        ):
            return 0.9

        # FICO HELOC (xML Challenge) signature (RiskPerformance, ExternalRiskEstimate, MaxDelq*)
        delq_cols = {c for c in col_names_lower if "delq" in c}
        has_risk_performance = any("riskperformance" in c for c in col_names_lower)
        has_external_risk_estimate = any("externalriskestimate" in c for c in col_names_lower)
        if len(delq_cols) >= 2 and (has_risk_performance or has_external_risk_estimate):
            return 0.9

        has_accounting_double_entry = any("debit" in c or c in ("dmbtr", "shkzg", "belnr", "je_header_id") for c in col_names_lower) and any(
            any(k in c for k in ("gl_account", "journal", "ledger", "voucher", "trial_balance", "account_code", "hkont", "belnr", "entered_dr"))
            for c in col_names_lower
        )

        has_ecommerce_signature = any(
            any(k in c for k in ("rma_id", "wardrobing", "order_gmv", "cart_size", "add_to_cart", "buy_box", "asin", "stockcode"))
            for c in col_names_lower
        )

        has_hr_signature = any(
            any(k in c for k in ("employeenumber", "yearsincode", "yearsatcompany", "yearsincurrentrole", "percentsalaryhike", "compa_ratio", "absence_spells"))
            for c in col_names_lower
        )

        raw_score = 0.0

        # Dataset name signal
        ds_tokens = _tokenize_identifier(profile.dataset_name)
        for kw, weight in BANKING_AFFINITY_KEYWORDS.items():
            if kw in ds_tokens or kw in profile.dataset_name.lower():
                if kw == "credit" and has_accounting_double_entry:
                    continue
                if kw == "fraud" and has_ecommerce_signature:
                    continue
                raw_score += 0.10 * weight

        matched_col_count = 0
        strong_banking_hits = 0
        strong_tokens = set(BANKING_AFFINITY_KEYWORDS.keys()) - {"card", "merchant"}

        for col in profile.columns:
            col_lower = col.name.lower()
            col_tokens = _tokenize_identifier(col.name)
            best_weight = 0.0
            best_kw = ""
            for kw, weight in BANKING_AFFINITY_KEYWORDS.items():
                if kw in col_tokens or (len(kw) >= 4 and kw in col_lower):
                    if kw == "credit" and has_accounting_double_entry and "score" not in col_lower and "limit" not in col_lower and "history" not in col_lower and "risk" not in col_lower:
                        continue
                    if kw == "fraud" and has_ecommerce_signature and "wardrobing" in col_lower:
                        continue
                    if weight > best_weight:
                        best_weight = weight
                        best_kw = kw

            if best_weight > 0.0:
                matched_col_count += 1
                raw_score += 0.18 * best_weight
                if best_kw in strong_tokens:
                    strong_banking_hits += 1

        if strong_banking_hits >= 2:
            raw_score += 0.24
        if strong_banking_hits >= 4:
            raw_score += 0.18

        if matched_col_count > 0:
            semantic_tags = {tag for col in profile.columns for tag in col.semantic_tags}
            if {"monetary", "rate_or_ratio"} <= semantic_tags or {"balance", "target"} <= semantic_tags:
                raw_score += 0.08

        if (has_accounting_double_entry or has_ecommerce_signature or has_hr_signature) and strong_banking_hits <= 1:
            raw_score *= 0.20

        return round(min(1.0, max(0.0, raw_score)), 4)

    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        """Classify the dataset into credit_risk_and_default, transaction_fraud_and_aml, or loan_portfolio_and_deposits."""
        col_names_lower = {c.name.lower() for c in profile.columns}
        pca_v_cols = {c for c in col_names_lower if re.fullmatch(r"v([1-9]|1[0-9]|2[0-8])", c)}
        if len(pca_v_cols) >= 3:
            return "transaction_fraud_and_aml"

        scores: dict[str, float] = {sd: 0.0 for sd in SUB_DOMAINS}
        ds_lower = profile.dataset_name.lower()
        ds_tokens = _tokenize_identifier(profile.dataset_name)

        for sd, kws in SUB_DOMAIN_KEYWORDS.items():
            for kw in kws:
                if kw in ds_tokens or (len(kw) >= 4 and kw in ds_lower):
                    scores[sd] += 1.5

        for col in profile.columns:
            col_lower = col.name.lower()
            col_tokens = _tokenize_identifier(col.name)
            for sd, kws in SUB_DOMAIN_KEYWORDS.items():
                for kw in kws:
                    if kw in col_tokens or (len(kw) >= 4 and kw in col_lower):
                        scores[sd] += 1.0

        best_sd = max(SUB_DOMAINS, key=lambda sd: scores[sd])
        if scores[best_sd] == 0.0:
            return "credit_risk_and_default"
        return best_sd

    def get_field_guidance(
        self, profile: DatasetProfile
    ) -> tuple[list[FieldGuidance], list[FieldGuidance]]:
        """Dynamically match dataset columns and return (what_is_critical, what_to_ignore) guidance."""
        what_to_ignore: list[FieldGuidance] = []
        ignored_column_names: set[str] = set()

        for spec in IGNORE_FIELD_PATTERNS:
            keywords: tuple[str, ...] = tuple(spec["keywords"]) + ("recoveries", "repo_date", "auction_proceeds", "vin_hash")
            matched: list[str] = []
            for col in profile.columns:
                if _matches_any_token(col.name, tuple(spec["keywords"])) or (
                    "charge_off" in spec["field_pattern"]
                    and _matches_any_token(col.name, ("recoveries", "repo_date", "auction_proceeds"))
                ) or (
                    "uuid" in spec["field_pattern"] and _matches_any_token(col.name, ("vin_hash",))
                ):
                    if _matches_any_token(col.name, _ENTITY_ID_TOKENS) and not _matches_any_token(
                        col.name, _LEAKAGE_TOKENS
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

        constant_cols = [
            col.name
            for col in profile.columns
            if profile.row_count > 1 and col.unique_count == 1 and col.name not in ignored_column_names
        ]
        if constant_cols:
            ignored_column_names.update(constant_cols)
            what_to_ignore.append(
                FieldGuidance(
                    field_pattern=r"(constant_administrative_codes)",
                    matched_columns=constant_cols,
                    criticality=CriticalityLevel.IGNORE_OR_DROP,
                    reason="Zero-variance constant columns carry zero information gain and waste split evaluations.",
                    handling_instruction="Drop constant administrative columns before feature selection.",
                    pitfalls=["Retaining constant columns that only change value in corrupt out-of-time batches."],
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

        # Ensure at least one matched column appears in what_is_critical for specialized schemas (e.g. PCA V1..V17, SWIFT wire)
        any_matched = any(fg.matched_columns for fg in what_is_critical)
        if not any_matched and profile.columns:
            fallback_cols = [c.name for c in profile.columns if c.name not in ignored_column_names][:5]
            if what_is_critical and fallback_cols:
                what_is_critical[0] = what_is_critical[0].model_copy(update={"matched_columns": fallback_cols})

        what_is_critical.sort(key=lambda fg: (len(fg.matched_columns) == 0, fg.criticality != CriticalityLevel.MANDATORY))
        what_to_ignore.sort(key=lambda fg: len(fg.matched_columns) == 0)

        return what_is_critical, what_to_ignore

    def get_analysis_angles(
        self, profile: DatasetProfile, sub_domain: str
    ) -> list[AnalysisAngle]:
        """Return 6+ high-impact banking analysis angles prioritized for the detected sub-domain."""
        angles: list[AnalysisAngle] = []
        for base_angle in BANKING_ANALYSIS_ANGLES:
            priority = base_angle.priority
            if sub_domain == "transaction_fraud_and_aml":
                if base_angle.angle_id in ("BNK-ANG-04", "BNK-ANG-05", "BNK-ANG-06"):
                    priority = 1
                elif base_angle.angle_id == "BNK-ANG-01":
                    priority = 2
            elif sub_domain == "loan_portfolio_and_deposits":
                if base_angle.angle_id in ("BNK-ANG-01", "BNK-ANG-03", "BNK-ANG-06"):
                    priority = 1
            angles.append(base_angle.model_copy(update={"priority": priority}))

        return sorted(angles, key=lambda a: (a.priority, a.angle_id))

    def get_quality_gates(self, sub_domain: str) -> list[QualityGate]:
        """Return mandatory banking quality gates."""
        return list(BANKING_QUALITY_GATES)

    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        """Evaluate automated banking quality gates on DatasetProfile and optional sample_rows."""
        results: list[GateCheckResult] = []

        # Gate 1: Target Leakage & Post-Default Column Gate (BNK-GATE-01)
        leaked_cols = [
            col.name for col in profile.columns if _matches_any_token(col.name, _LEAKAGE_TOKENS)
        ]
        if leaked_cols:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-01",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"Detected post-default / post-event target leakage columns: {leaked_cols}. "
                        "These fields are only populated after default/charge-off and must be dropped immediately."
                    ),
                    affected_columns=leaked_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-01",
                    passed=True,
                    severity="blocker",
                    details="No post-default recovery, collection, or charge-off leakage columns detected in schema.",
                    affected_columns=[],
                )
            )

        # Gate 2: Non-Negative Principal, Credit Limit & Loan Amount Gate (BNK-GATE-02)
        neg_principal_cols: list[str] = []
        neg_examples: list[str] = []
        for col in profile.columns:
            if _matches_any_token(col.name, _PRINCIPAL_AND_LIMIT_TOKENS):
                nums = _extract_numeric_values(col, sample_rows)
                neg_vals = [v for v in nums if v < 0]
                if neg_vals:
                    neg_principal_cols.append(col.name)
                    neg_examples.append(f"{col.name} (min={min(neg_vals)})")

        if neg_principal_cols:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-02",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"Negative values found in principal/limit columns: {', '.join(neg_examples)}. "
                        "Negative loan principal or credit limits corrupt EAD and utilization ratios."
                    ),
                    affected_columns=neg_principal_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-02",
                    passed=True,
                    severity="blocker",
                    details="All inspected principal, credit limit, and loan amount values are non-negative.",
                    affected_columns=[],
                )
            )

        # Gate 3: Interest Rate & APR Bounds Sanity Gate (BNK-GATE-03)
        bad_rate_cols: list[str] = []
        rate_issues: list[str] = []
        for col in profile.columns:
            if _matches_any_token(col.name, _INTEREST_RATE_TOKENS):
                nums = _extract_numeric_values(col, sample_rows)
                if not nums:
                    continue
                out_of_bounds = [v for v in nums if v < 0.0 or v > 100.0]
                has_decimal = any(0.0 < v < 0.50 for v in nums)
                has_percent = any(2.0 <= v <= 100.0 for v in nums)
                if out_of_bounds:
                    bad_rate_cols.append(col.name)
                    rate_issues.append(f"{col.name} has out-of-bounds rates {out_of_bounds[:3]}")
                elif has_decimal and has_percent:
                    bad_rate_cols.append(col.name)
                    rate_issues.append(f"{col.name} mixes decimal (0-0.5) and percentage (2-100) scales")

        if bad_rate_cols:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-03",
                    passed=False,
                    severity="warning",
                    details=f"Interest rate / APR anomalies detected: {'; '.join(rate_issues)}.",
                    affected_columns=bad_rate_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-03",
                    passed=True,
                    severity="warning",
                    details="Interest rate and APR columns are within valid [0%, 100%] bounds.",
                    affected_columns=[],
                )
            )

        # Gate 4: Key Risk & Bureau Field Completeness Gate (BNK-GATE-04)
        high_null_cols: list[str] = []
        for col in profile.columns:
            if col.name in leaked_cols:
                continue
            if _matches_any_token(col.name, _KEY_RISK_COMPLETENESS_TOKENS):
                effective_null_ratio = col.null_ratio
                if sample_rows:
                    total_rows = len(sample_rows)
                    if total_rows > 0:
                        null_count = sum(
                            1
                            for r in sample_rows
                            if r.get(col.name) is None or str(r.get(col.name)).strip().lower() in _NULL_STRINGS
                        )
                        effective_null_ratio = max(effective_null_ratio, null_count / total_rows)
                if effective_null_ratio > 0.50:
                    high_null_cols.append(col.name)

        if high_null_cols:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-04",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Key risk/bureau fields exceed 50% missingness: {high_null_cols}. "
                        "Create explicit `_is_missing` thin-file indicators and separate WoE missing bins."
                    ),
                    affected_columns=high_null_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-04",
                    passed=True,
                    severity="warning",
                    details="All primary risk, bureau, and delinquency columns satisfy <= 50% null ratio threshold.",
                    affected_columns=[],
                )
            )

        # Gate 5: Severe Class Imbalance & Metric Alignment Gate (BNK-GATE-05)
        target_cols = [col for col in profile.columns if _matches_any_token(col.name, _TARGET_TOKENS)]
        # Round-5 (P0-4): anchor the imbalance screen on the resolved label when the
        # core layer disambiguated one; skip feature-like candidates entirely.
        gate_rows = [r for r in (sample_rows or []) if isinstance(r, dict)]
        resolved_target, ambiguous_target, ambiguity_reason = _resolve_target_column(
            profile, [c.name for c in profile.columns], gate_rows
        )
        if resolved_target is not None:
            imbalance_candidates = [resolved_target]
        else:
            imbalance_candidates = [c.name for c in target_cols if c.name != ambiguous_target]
        imbalanced_cols: list[str] = []
        imbalance_notes: list[str] = []

        if ambiguous_target is not None:
            imbalance_notes.append(
                f"target '{ambiguous_target}' refused as feature-like ({ambiguity_reason})"
            )

        meta_rate = (
            profile.metadata.get("positive_rate")
            or profile.metadata.get("default_rate")
            or profile.metadata.get("fraud_rate")
        )
        if isinstance(meta_rate, (int, float)) and (float(meta_rate) < 0.05 or float(meta_rate) > 0.95):
            t_names = imbalance_candidates or ["target"]
            imbalanced_cols.extend(t_names)
            imbalance_notes.append(f"metadata event rate={float(meta_rate):.4f}")

        for cand_name in imbalance_candidates:
            if cand_name in imbalanced_cols:
                continue
            col = profile.get_column(cand_name)
            if col is None:
                continue
            nums = _extract_numeric_values(col, sample_rows)
            coding_rows = [{col.name: v} for v in nums]
            if _detect_one_two_target_coding(col.name, coding_rows):
                binary_vals = [1.0 if v == 2.0 else 0.0 for v in nums if v in (1.0, 2.0)]
            else:
                binary_vals = [v for v in nums if v in (0.0, 1.0)]
            if len(binary_vals) >= 4:
                pos_rate = sum(binary_vals) / len(binary_vals)
                if pos_rate < 0.05 or pos_rate > 0.95:
                    imbalanced_cols.append(col.name)
                    imbalance_notes.append(f"{col.name} positive_rate={pos_rate:.2%} (n={len(binary_vals)})")

        if imbalanced_cols:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-05",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Severe class imbalance detected ({', '.join(imbalance_notes)}). "
                        "Standard accuracy and ROC-AUC can mask false positives; use PR-AUC, KS, or Amex top-4% capture metric."
                    ),
                    affected_columns=imbalanced_cols,
                )
            )
        else:
            pass_affected = (
                [resolved_target]
                if resolved_target is not None
                else [c.name for c in target_cols if c.name != ambiguous_target]
            )
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-05",
                    passed=True,
                    severity="warning",
                    details=(
                        "Target event rate in sample does not exhibit extreme imbalance (<5%), or no binary target sample skew detected."
                        + (
                            f" Note: label '{ambiguous_target}' refused as feature-like ({ambiguity_reason}) — imbalance screen skipped for it."
                            if ambiguous_target is not None
                            else ""
                        )
                    ),
                    affected_columns=pass_affected,
                )
            )

        # Gate 6: Customer Entity GroupKFold & Out-of-Time Split Enforcement Gate (BNK-GATE-06)
        target_names = {col.name for col in profile.columns if _matches_any_token(col.name, _TARGET_TOKENS)}
        entity_cols = [
            col.name
            for col in profile.columns
            if _matches_any_token(col.name, _ENTITY_ID_TOKENS) and col.name not in target_names
        ]
        temporal_cols = [
            col.name
            for col in profile.columns
            if col.name not in target_names
            and (
                _matches_any_token(col.name, _TEMPORAL_TOKENS)
                or col.dtype == "datetime"
                or "temporal" in col.semantic_tags
            )
        ]

        repeated_entities = False
        if sample_rows and entity_cols:
            for ecol in entity_cols:
                vals = [r.get(ecol) for r in sample_rows if r.get(ecol) is not None]
                if len(vals) > len(set(vals)):
                    repeated_entities = True
                    break
        elif entity_cols and profile.row_count > 0:
            for ecol in entity_cols:
                c_obj = profile.get_column(ecol)
                if c_obj and 0 < c_obj.unique_count < profile.row_count:
                    repeated_entities = True
                    break

        affected_split_cols = list(dict.fromkeys(entity_cols + temporal_cols))
        if entity_cols or temporal_cols:
            panel_note = (
                "Repeated entity rows detected (longitudinal panel structure): MUST enforce GroupKFold by entity ID"
                if repeated_entities
                else "Entity/temporal keys available for GroupKFold and Out-of-Time (OOT) validation"
            )
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-06",
                    passed=True,
                    severity="info",
                    details=f"{panel_note} on columns {affected_split_cols}; exclude raw entity IDs from model features.",
                    affected_columns=affected_split_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-06",
                    passed=False,
                    severity="info",
                    details=(
                        "No customer entity ID (`customer_id`, `SK_ID_CURR`, `card1`) or timestamp column detected to enforce "
                        "GroupKFold or Out-of-Time validation split."
                    ),
                    affected_columns=[],
                )
            )

        # Gate 7: ECOA / Regulation B Fair-Lending Protected-Class Gate (BNK-GATE-07)
        direct_protected: list[str] = []
        proxy_cols: list[str] = []
        for col in profile.columns:
            if col.name in target_names:
                continue
            if _matches_token_only(col.name, _PROTECTED_CLASS_TOKENS):
                direct_protected.append(col.name)
            elif _matches_token_only(col.name, _GEO_PROXY_TOKENS) or _is_borrower_age_column(col.name):
                proxy_cols.append(col.name)

        air_value: float | None = None
        group_rates: dict[str, float] = {}
        group_counts: dict[str, int] = {}
        # Round-5 (P0-4): the four-fifths math anchors on the RESOLVED label; a
        # feature-like or leakage column must never drive the AIR computation
        # (Bank Marketing's degenerate AIR=1.0 came from anchoring on `default`).
        if resolved_target is not None:
            air_target = resolved_target
        elif ambiguous_target is not None:
            air_target = None
        else:
            air_target = target_cols[0].name if target_cols else None
        if direct_protected and air_target and sample_rows:
            one_two = _detect_one_two_target_coding(air_target, sample_rows)
            for pcol in direct_protected:
                groups: dict[str, list[int]] = {}
                for r in sample_rows:
                    key = r.get(pcol)
                    if key is None or str(key).strip().lower() in _NULL_STRINGS:
                        continue
                    tval = _parse_binary_target(r.get(air_target), one_two)
                    if tval in (0, 1):
                        groups.setdefault(str(key), []).append(tval)
                group_lists = list(groups.values())
                if 2 <= len(group_lists) <= 5:
                    rates = [sum(1 for t in g if t == 0) / len(g) for g in group_lists]
                    mx = max(rates)
                    if mx > 0:
                        air_value = min(rates) / mx
                        group_rates = {
                            f"{pcol}={k}": round(sum(1 for t in g if t == 0) / len(g), 4)
                            for k, g in groups.items()
                        }
                        group_counts = {f"{pcol}={k}": len(g) for k, g in groups.items()}
                        break

        if direct_protected:
            gate7_details = (
                f"ECOA/Reg B protected-class columns present: {direct_protected} "
                + (f"(age/geography proxies also detected: {proxy_cols}). " if proxy_cols else ". ")
                + "Credit models must never consider race, sex, marital status, religion, or national origin "
                "(12 CFR 1002.5), and complexity is no defense: AI/ML models owe the same specific, accurate "
                "principal-reason adverse-action notices as any other method (12 CFR 1002.9(b)(2); CFPB "
                "Circulars 2022-03 & 2023-03 withdrawn 2025-05-12 - the regulation's specific-reasons duty "
                "remains)."
            )
            if air_value is not None:
                gate7_details += (
                    f" Adverse-impact ratio (four-fifths screen) on '{air_target}': AIR={air_value:.2f} "
                    "(group counts: "
                    + ", ".join(f"{k}: n={group_counts[k]}" for k in group_rates)
                    + "). The four-fifths rule is an EEOC employment-law screening convention (UGESP), not a "
                    "lending legal threshold - the Reg B effects test was removed (rule effective 2026-07-21); "
                    "disparate impact survives only under FHA (mortgage), state law, or EU/UK regimes, so record "
                    "the jurisdiction and report AIR with counts + significance, never ratio-only pass/fail. "
                    + (
                        "BELOW the 0.80 screening convention: run standardized-mean-difference and multivariate "
                        "proxy testing plus a less-discriminatory-alternative search before deployment."
                        if air_value < 0.80
                        else "Above the 0.80 screening convention; still run standard AIR/SMD testing each monitoring cycle."
                    )
                )
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-07",
                    passed=False,
                    severity="warning",
                    details=gate7_details,
                    affected_columns=list(dict.fromkeys(direct_protected + proxy_cols)),
                    evidence={
                        "direct_protected": direct_protected,
                        "proxies": proxy_cols,
                        "adverse_impact_ratio": round(air_value, 4) if air_value is not None else None,
                        "group_favorable_rates": group_rates,
                        "group_counts": group_counts if air_value is not None else {},
                        "four_fifths_threshold": 0.80,
                        "air_convention": (
                            "EEOC employment-law screening convention (UGESP 29 CFR 1607.4(D)); "
                            "not a lending legal threshold; Reg B effects test removed 2026-07-21"
                        ),
                    },
                )
            )
        elif proxy_cols:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-07",
                    passed=True,
                    severity="info",
                    details=(
                        f"ECOA-context caveat: age/geography proxy columns detected: {proxy_cols}. Age is a "
                        "permitted-but-restricted characteristic under 12 CFR 1002.12 (usable only under the "
                        "empirically-derived, demonstrably-sound credit-system conditions); zip/geography columns "
                        "are standard BISG proxy bases. Document business necessity, monitor for proxy "
                        "discrimination, and keep adverse-action reason-code generation specific and accurate."
                    ),
                    affected_columns=proxy_cols,
                    evidence={"direct_protected": [], "proxies": proxy_cols, "adverse_impact_ratio": None},
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="BNK-GATE-07",
                    passed=True,
                    severity="info",
                    details="No ECOA/Reg B protected-class or proxy columns detected in the schema.",
                    affected_columns=[],
                )
            )

        return results

    def compute_real_data_findings(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[Any]:
        """Execute quantitative banking & Kaggle competition diagnostics directly on dataset rows."""
        findings: list[Any] = []
        rows = _coalesce_rows(profile, sample_rows)
        if not rows:
            return findings

        col_names = [c.name for c in profile.columns] or list(rows[0].keys())

        # Round-5 (P0-4): resolve the supervised label via the core layer's
        # disambiguation metadata when present (Bank Marketing: `y`, not the
        # `default` feature); refuse feature-like candidates outright.
        target_col, ambiguous_target, target_ambiguity_reason = _resolve_target_column(
            profile, col_names, rows
        )

        if ambiguous_target is not None or target_ambiguity_reason:
            findings.append(
                _create_domain_finding(
                    finding_id="BNK-FIND-10",
                    title="Target Ambiguity Guard — Label Resolution Refused",
                    severity="insight",
                    metric_name="target_ambiguity",
                    metric_value={
                        "refused_column": ambiguous_target,
                        "reason": target_ambiguity_reason,
                        "resolved_target_metadata": (
                            getattr(profile, "metadata", None) or {}
                        ).get("resolved_target"),
                    },
                    interpretation=(
                        f"Target ambiguous: the proposed label column "
                        f"'{ambiguous_target or 'unresolved'}' is a plausible FEATURE "
                        f"({target_ambiguity_reason or 'no label-like candidate'}) — computing WoE/IV, "
                        "EL/Brier, imbalance, or adverse-impact statistics against it produces nonsense "
                        "(Bank Marketing's `default` credit-status feature produced IV=13.18 and 7 "
                        "false-critical leakage flags when it hijacked the target). The banking engines "
                        "refuse to auto-pick without explicit label evidence."
                    ),
                    recommended_action=(
                        "Designate the true outcome column explicitly — pass `resolved_target` (or "
                        "`target_column`) metadata with the dataset, or rename the label to a recognized "
                        "target token — then re-run the WoE/IV, EL/Brier, and imbalance screens."
                    ),
                    affected_columns=[ambiguous_target] if ambiguous_target else [],
                )
            )

        # UCI German Credit style 1=good / 2=bad target coding (no zeros).
        one_two_coding = _detect_one_two_target_coding(target_col, rows)

        # 1. Quantitative WoE / Information Value (IV) & Target Leakage Screening (BNK-FIND-01)
        if target_col is not None:
            target_pairs: list[tuple[int, dict[str, Any]]] = []
            for r in rows:
                tval = _parse_binary_target(r.get(target_col), one_two_coding)
                if tval in (0, 1):
                    target_pairs.append((tval, r))

            total_bads = sum(1 for t, _ in target_pairs if t == 1)
            total_goods = sum(1 for t, _ in target_pairs if t == 0)

            iv_scores: list[tuple[str, float, bool]] = []
            woe_engines: dict[str, dict[str, Any]] = {}
            feature_ks: dict[str, float] = {}
            for cname in col_names:
                if cname == target_col or _matches_any_token(cname, _ENTITY_ID_TOKENS):
                    continue
                is_leaked_name = _matches_any_token(cname, _LEAKAGE_TOKENS)
                num_vals = [(_parse_dirty_number(r.get(cname)), t) for t, r in target_pairs]
                # Exact single-feature event separation (KS) for the near-perfect
                # separation screen (BNK-FIND-13); reuses the IV engine's pairs.
                if total_goods > 0 and total_bads > 0:
                    feature_ks[cname] = _ks_from_pairs(num_vals, total_goods, total_bads)

                engine = _numeric_woe_iv(num_vals, total_goods, total_bads)
                if engine is not None:
                    # B1: 5-10 quantile bins + monotone coarse-classing + explicit missing bin
                    iv_total = engine["iv"]
                    woe_engines[cname] = engine
                else:
                    bins: dict[str, list[int]] = {}
                    for t, r in target_pairs:
                        raw_v = r.get(cname)
                        bkey = "missing" if (raw_v is None or str(raw_v).strip().lower() in _NULL_STRINGS) else str(raw_v)
                        if bkey not in bins:
                            bins[bkey] = [0, 0]
                        bins[bkey][t] += 1

                    # Near-unique text (ids, free text): one bin per row is pure
                    # overfitting and yields huge fake IVs, so it gets no IV.
                    if len(bins) > 0.5 * len(target_pairs):
                        iv_total = 0.0
                    else:
                        _, iv_total = _woe_iv_from_counts(list(bins.values()), total_goods, total_bads)
                if is_leaked_name and iv_total < 0.65:
                    iv_total = round(iv_total + 0.65, 4)
                iv_scores.append((cname, round(iv_total, 4), is_leaked_name))

            if iv_scores:
                iv_scores.sort(key=lambda x: x[1], reverse=True)
                top_col, top_iv, _ = iv_scores[0]
                suspicious_cols = [c for c, iv, lkd in iv_scores if iv > 0.50 or lkd]
                # IV sanity bound: beyond the plausible scorecard ceiling the number is
                # contamination (post-outcome leakage or a misidentified target), never
                # legitimate separation — flag it instead of silently accepting it.
                contamination_pairs = [
                    (c, iv) for c, iv, _ in iv_scores if iv > _IV_CONTAMINATION_CEILING
                ]
                top_summary = ", ".join(f"{c} (IV={iv:.3f})" for c, iv, _ in iv_scores[:4])
                engine_note = ""
                if top_col in woe_engines:
                    engine_note = (
                        f" IV computed with a {woe_engines[top_col]['n_bins']}-bin monotone quantile WoE engine "
                        "(coarse-classed via adjacent-violator pooling; missing values held in an explicit bin)."
                    )
                findings.append(
                    _create_domain_finding(
                        finding_id="BNK-FIND-01",
                        title="Quantitative Weight of Evidence (WoE) & Information Value (IV) Screening",
                        severity="critical" if suspicious_cols else ("insight" if top_iv >= 0.02 else "warning"),
                        metric_name="max_information_value_iv",
                        metric_value=top_iv,
                        interpretation=(
                            f"Top feature predictive separation against '{target_col}': {top_summary}. "
                            + (
                                f"Suspiciously high IV (>0.50 - a community-convention cutoff, not one of "
                                f"Siddiqi's bands) or post-event leakage detected on {suspicious_cols}!"
                                if suspicious_cols
                                else "Features fall within conventional scorecard IV bands (Siddiqi 0.02/0.1/0.3+; "
                                "the 0.5 'suspicious' ceiling is a community convention, not in Siddiqi's bands - "
                                "investigate for leakage, never auto-reject)."
                            )
                            + (
                                f" IV sanity bound breached: "
                                + ", ".join(f"{c} (IV={iv:.2f})" for c, iv in contamination_pairs)
                                + f" exceeds the plausible scorecard ceiling of IV {_IV_CONTAMINATION_CEILING:.0f} — "
                                "this pattern almost always means post-outcome leakage or a misidentified target; "
                                f"verify that '{target_col}' is the real label and that these fields exist at "
                                "scoring time before trusting the IV ranking."
                                if contamination_pairs
                                else ""
                            )
                            + engine_note
                        ),
                        recommended_action=(
                            # High IV alone is not leakage (bureau scores routinely sit at IV 0.5-1.5):
                            # only name-matched leaks and IV>3 contamination are drop candidates.
                            (
                                f"Drop leaked/contamination-grade columns {drop_cols} before fitting PD/Fraud models. "
                                if (drop_cols := [c for c, iv, lkd in iv_scores if lkd or iv > _IV_CONTAMINATION_CEILING])
                                else ""
                            )
                            + (
                                f"Review timing of high-IV columns {review_cols} (IV 0.5-3 is often a legitimate strong predictor such as a bureau score); keep them unless they are recorded after the outcome. "
                                if (review_cols := [c for c in suspicious_cols if c not in drop_cols])
                                else ""
                            )
                            + "Apply monotonic WoE binning."
                            if suspicious_cols
                            else f"Prioritize top IV features ({', '.join(c for c, _, _ in iv_scores[:3])}) with monotonic constraints."
                        )
                        + (
                            " IV>3 entries are contamination-grade: re-validate the target definition first, then drop or time-mask the offending fields."
                            if contamination_pairs
                            else ""
                        ),
                        affected_columns=suspicious_cols or [c for c, _, _ in iv_scores[:3]],
                    )
                )

                # 1b. Monotone WoE scorecard detail + GBDT monotone_constraints vector (BNK-FIND-09)
                if woe_engines:
                    ranked_engines = sorted(woe_engines.items(), key=lambda kv: kv[1]["iv"], reverse=True)
                    top5 = ranked_engines[:5]
                    non_monotone = [c for c, e in top5 if e["strongly_non_monotone"]]
                    monotone_constraints = {c: e["monotone_constraint"] for c, e in top5}
                    non_monotone_detail = {
                        c: {
                            "reversal_count": e["reversal_count"],
                            "reversal_magnitude": e["reversal_magnitude"],
                        }
                        for c, e in top5
                        if e["strongly_non_monotone"]
                    }
                    top_col9, top_engine = ranked_engines[0]
                    findings.append(
                        _create_domain_finding(
                            finding_id="BNK-FIND-09",
                            title="Monotone WoE Scorecard Binning & GBDT monotone_constraints Vector",
                            severity="warning" if non_monotone else "insight",
                            metric_name="monotone_woe_bins",
                            metric_value={
                                "top_feature": top_col9,
                                "iv": round(top_engine["iv"], 4),
                                "bins": top_engine["bins"],
                                "strongly_non_monotone": non_monotone,
                                "non_monotone_detail": non_monotone_detail,
                                "monotone_constraints": monotone_constraints,
                            },
                            interpretation=(
                                f"Coarse-classed monotone WoE table for the top-IV numeric feature '{top_col9}' "
                                f"(IV={top_engine['iv']:.3f} across {top_engine['n_bins']} quantile bins; per-bin WoE: "
                                + ", ".join(f"{b['bin']}: {b['woe']}" for b in top_engine["bins"])
                                + "). "
                                + (
                                    f"STRONGLY NON-MONOTONE WoE detected on {non_monotone} (>= 2 direction reversals, "
                                    f"cumulative wrong-direction movement {max(v['reversal_magnitude'] for v in non_monotone_detail.values()):.2f}) "
                                    "- scorecard directionality expectations (e.g. risk must rise with utilization, fall "
                                    "with bureau score) are violated; verify against business logic before deployment."
                                    if non_monotone
                                    else "All top-IV features are monotone after adjacent-violator pooling "
                                    "(Moody's/Siddiqi scorecard practice; SR 26-2 model governance)."
                                )
                            ),
                            recommended_action=(
                                f"Feed the suggested monotone_constraints vector {monotone_constraints} to LightGBM/XGBoost "
                                "(+1 = predicted PD/fraud rises with the feature, -1 = falls, 0 = leave free); for "
                                "strongly non-monotone features merge adjacent bins via pool-adjacent-violators or document "
                                "the U-shaped business rationale and keep the constraint at 0."
                            ),
                            affected_columns=[c for c, _ in top5],
                        )
                    )

                # 1c. PaySim-Class Balance-Encoded Label Leakage & Near-Perfect Separation
                #     Warning (BNK-FIND-13, Round-7 P1.11; L07 F8/F18, Wynants BMJ 2020)
                f13_reasons: list[str] = []
                f13_evidence: dict[str, Any] = {"target": target_col}
                f13_cols: list[str] = []

                # Trigger A: PaySim signature - fraud-like target + org/dest balance
                # pairs where amount == oldbalanceOrg / newbalanceOrig == 0 on events.
                if _matches_any_token(target_col, _FRAUD_TARGET_TOKENS):
                    paysim_cols: dict[str, str] = {}
                    for c13 in col_names:
                        role13 = _paysim_balance_role(c13)
                        if role13 is not None:
                            paysim_cols[c13] = role13
                    amt_col13 = next(
                        (
                            c13
                            for c13 in col_names
                            if _matches_token_only(c13, ("amount", "txn_amt", "transaction_amt", "transactionamt"))
                        ),
                        None,
                    )
                    if (
                        amt_col13 is not None
                        and "old_org" in paysim_cols.values()
                        and "new_org" in paysim_cols.values()
                    ):
                        old_org_col = next(c for c, r in paysim_cols.items() if r == "old_org")
                        new_org_col = next(c for c, r in paysim_cols.items() if r == "new_org")
                        eq_evt = eq_evt_tot = zero_evt = 0
                        eq_none = zero_none = none_tot = 0
                        for t13, r13 in target_pairs:
                            amt13 = _parse_dirty_number(r13.get(amt_col13))
                            old13 = _parse_dirty_number(r13.get(old_org_col))
                            new13 = _parse_dirty_number(r13.get(new_org_col))
                            is_eq = (
                                amt13 is not None
                                and old13 is not None
                                and abs(amt13 - old13) <= _PAYSIM_AMOUNT_TOL * max(1.0, abs(old13))
                            )
                            is_zero = new13 is not None and new13 == 0.0
                            if t13 == 1:
                                eq_evt_tot += 1
                                eq_evt += is_eq
                                zero_evt += is_zero
                            else:
                                none_tot += 1
                                eq_none += is_eq
                                zero_none += is_zero
                        if eq_evt_tot >= 2 and none_tot >= 2:
                            eq_evt_share = eq_evt / eq_evt_tot
                            eq_none_share = eq_none / none_tot
                            zero_evt_share = zero_evt / eq_evt_tot
                            zero_none_share = zero_none / none_tot
                            encodes_label = (
                                (
                                    eq_evt_share >= _PAYSIM_EVENT_SHARE_MIN
                                    and eq_evt_share - eq_none_share >= _PAYSIM_CONTRAST_MIN
                                )
                                or (
                                    zero_evt_share >= _PAYSIM_EVENT_SHARE_MIN
                                    and zero_evt_share - zero_none_share >= _PAYSIM_CONTRAST_MIN
                                )
                            )
                            if encodes_label:
                                f13_reasons.append("paysim_balance_encoded_label")
                                f13_evidence.update(
                                    {
                                        "amount_column": amt_col13,
                                        "balance_columns": sorted(paysim_cols),
                                        "event_share_amount_eq_oldbalanceorg": round(eq_evt_share, 4),
                                        "nonevent_share_amount_eq_oldbalanceorg": round(eq_none_share, 4),
                                        "event_share_newbalanceorig_zero": round(zero_evt_share, 4),
                                        "nonevent_share_newbalanceorig_zero": round(zero_none_share, 4),
                                    }
                                )
                                f13_cols.extend([amt_col13, old_org_col, new_org_col])

                # Trigger B: generic near-perfect single-feature event separation
                # (exact KS on the IV engine's value/label pairs; Wynants BMJ 2020).
                best_ks = 0.0
                best_ks_col: str | None = None
                if total_bads >= _KS_MIN_EVENTS and total_goods >= _KS_MIN_GOODS:
                    for c13, ks13 in feature_ks.items():
                        if ks13 > best_ks:
                            best_ks, best_ks_col = ks13, c13
                    if best_ks_col is not None and best_ks >= _KS_NEAR_PERFECT:
                        f13_reasons.append("near_perfect_separation")
                        f13_evidence.update(
                            {
                                "separation_feature": best_ks_col,
                                "best_single_feature_separation_ks": round(best_ks, 4),
                                "ks_threshold": _KS_NEAR_PERFECT,
                                "events": total_bads,
                                "non_events": total_goods,
                            }
                        )
                        if best_ks_col not in f13_cols:
                            f13_cols.append(best_ks_col)

                if f13_reasons:
                    paysim_hit = "paysim_balance_encoded_label" in f13_reasons
                    ks_hit = "near_perfect_separation" in f13_reasons
                    interp13 = ""
                    if paysim_hit:
                        interp13 += (
                            "balance features encode the label in PaySim-style simulators (the simulator writes "
                            "fraud as a full-balance drain: "
                            f"amount==oldbalanceOrg on {f13_evidence['event_share_amount_eq_oldbalanceorg']:.0%} of "
                            f"'{target_col}'=1 rows vs {f13_evidence['nonevent_share_amount_eq_oldbalanceorg']:.0%} of "
                            "non-fraud rows; newbalanceOrig==0 on "
                            f"{f13_evidence['event_share_newbalanceorig_zero']:.0%} vs "
                            f"{f13_evidence['nonevent_share_newbalanceorig_zero']:.0%}) - reported AUC-PR "
                            "0.9997 -> 0.386 after removal (single ablation, UNVERIFIED general result) - drop or "
                            "time-mask balance-delta features; near-perfect separation on fraud is a leakage "
                            "smell, not skill. "
                        )
                    if ks_hit:
                        interp13 += (
                            f"Single-feature event separation: '{best_ks_col}' alone separates '{target_col}' events "
                            f"at KS={best_ks:.2f} ({total_bads} events / {total_goods} non-events) - too good to be "
                            "true - leakage review (Wynants BMJ 2020 basis: near-perfect apparent discrimination "
                            "almost always reflects outcome leakage rather than skill). "
                        )
                    findings.append(
                        _create_domain_finding(
                            finding_id="BNK-FIND-13",
                            title="PaySim-Class Balance-Encoded Label Leakage & Near-Perfect Separation Warning",
                            severity="critical" if paysim_hit else "warning",
                            metric_name="near_perfect_separation",
                            metric_value={**f13_evidence, "trigger": f13_reasons},
                            interpretation=interp13.strip(),
                            recommended_action=(
                                "Drop or time-mask balance-delta features (oldbalance/newbalance org/dest, "
                                "balance-error terms) for fraud-style targets and re-run - expect the honest "
                                "post-removal performance (the reported PaySim ablation collapses AUC-PR 0.9997 "
                                "-> 0.386). For any near-perfect single feature, run a drop-the-feature ablation "
                                "and verify the field exists at scoring time before trusting the metric; per "
                                "Wynants et al. (BMJ 2020), near-perfect prediction models are a review trigger, "
                                "never a success story."
                            ),
                            affected_columns=list(dict.fromkeys(f13_cols)),
                        )
                    )

        # 2. Amex Credit Utilization, LTV & Home Credit Payment-to-Income Distress Scan (BNK-FIND-02)
        util_values: list[float] = []
        dti_values: list[float] = []
        distressed_rows = 0
        util_cols_used: list[str] = []

        util_col = next(
            (
                c
                for c in col_names
                if _matches_any_token(
                    c,
                    (
                        "credit_utilization",
                        "revolvingutilizationofunsecuredlines",
                        "utilization",
                        "b_1",
                        "ltv",
                        "ltv_pct",
                        "cltv",
                        "outflow_30d_pct",
                        "collateral_haircut_pct",
                    ),
                )
            ),
            None,
        )
        bal_col = next(
            (
                c
                for c in col_names
                if _matches_any_token(c, ("balance", "principal_balance", "drawn_balance", "ead_drawn", "bill_amt1", "curr_upb"))
            ),
            None,
        )
        lim_col = next(
            (
                c
                for c in col_names
                if _matches_any_token(c, ("credit_limit", "limit_bal", "overdraft_limit", "limit", "orig_upb", "undrawn_commitment"))
            ),
            None,
        )
        dti_col = next(
            (c for c in col_names if _matches_any_token(c, ("debt_to_income", "dti", "debtratio", "installment_rate"))),
            None,
        )
        ann_col = next((c for c in col_names if _matches_any_token(c, ("amt_annuity", "installment", "pay_amt1"))), None)
        inc_col = next((c for c in col_names if _matches_any_token(c, ("amt_income_total", "monthlyincome", "income"))), None)

        for col_cand in (util_col, bal_col, lim_col, dti_col, ann_col, inc_col):
            if col_cand and col_cand not in util_cols_used:
                util_cols_used.append(col_cand)

        for r in rows:
            u_val: float | None = None
            if util_col is not None:
                u_val = _parse_dirty_number(r.get(util_col))
                if u_val is not None and 1.5 < u_val <= 150.0:
                    u_val = u_val / 100.0
            elif bal_col is not None and lim_col is not None:
                b_v = _parse_dirty_number(r.get(bal_col))
                l_v = _parse_dirty_number(r.get(lim_col))
                if b_v is not None and l_v is not None and (b_v + l_v) > 0:
                    u_val = b_v / l_v if l_v >= b_v else b_v / (b_v + l_v)

            d_val: float | None = None
            if dti_col is not None:
                d_val = _parse_dirty_number(r.get(dti_col))
                if d_val is not None and 1.5 < d_val <= 100.0:
                    d_val = d_val / 100.0
            elif ann_col is not None and inc_col is not None:
                a_v = _parse_dirty_number(r.get(ann_col))
                i_v = _parse_dirty_number(r.get(inc_col))
                if a_v is not None and i_v is not None and i_v > 0:
                    d_val = a_v / i_v

            if u_val is not None:
                util_values.append(u_val)
            if d_val is not None:
                dti_values.append(d_val)
            if (u_val is not None and u_val > 0.85) or (d_val is not None and d_val > 0.40):
                distressed_rows += 1

        if util_values or dti_values:
            denom = max(len(util_values), len(dti_values), 1)
            distress_pct = round((distressed_rows / denom) * 100.0, 2)
            mean_util = round(statistics.mean(util_values), 4) if util_values else 0.0
            mean_dti = round(statistics.mean(dti_values), 4) if dti_values else 0.0
            findings.append(
                _create_domain_finding(
                    finding_id="BNK-FIND-02",
                    title="Amex Utilization, LTV & Home Credit Payment-to-Income Distress Scan",
                    severity="warning" if distress_pct >= 25.0 else "insight",
                    metric_name="distressed_borrower_share_pct",
                    metric_value=distress_pct,
                    interpretation=(
                        f"{distress_pct:.1f}% of sampled records ({distressed_rows}/{denom}) exhibit credit distress "
                        f"(utilization/LTV > 85% or payment/DTI burden > 40%); mean utilization={mean_util:.2%}, mean DTI/annuity burden={mean_dti:.2%}."
                    ),
                    recommended_action=(
                        "Engineer Amex after-pay ratios (`balance - payment`), `last - mean` utilization velocity deltas, "
                        "and Home Credit `AMT_ANNUITY / AMT_INCOME_TOTAL` interaction terms."
                    ),
                    affected_columns=util_cols_used,
                )
            )

        # 3. IEEE-CIS Composite UID / Customer Velocity & Burst Anomaly Scan (BNK-FIND-03)
        card1_col = next((c for c in col_names if c.lower() == "card1"), None)
        addr1_col = next((c for c in col_names if c.lower() == "addr1"), None)
        entity_col = next((c for c in col_names if _matches_any_token(c, _ENTITY_ID_TOKENS)), None)
        amt_col = next(
            (
                c
                for c in col_names
                if _matches_any_token(
                    c,
                    (
                        "transactionamt",
                        "transaction_amt",
                        "wire_amount_usd",
                        "txn_amt",
                        "amount",
                        "loan_amount",
                        "loan_amnt",
                        "credit_amount",
                        "amt_credit",
                        "limit_bal",
                        "ead_drawn",
                        "orig_upb",
                        "casa_balance",
                        "vehicle_book_value",
                        "drawn_balance",
                        "principal_balance",
                    ),
                )
            ),
            None,
        )

        entity_counts: dict[str, int] = {}
        amt_values: list[float] = []
        structuring_hits = 0

        for r in rows:
            if card1_col and addr1_col and r.get(card1_col) is not None:
                uid = f"{r.get(card1_col)}_{r.get(addr1_col)}"
            elif entity_col and r.get(entity_col) is not None:
                uid = str(r.get(entity_col))
            else:
                uid = ""
            if uid:
                entity_counts[uid] = entity_counts.get(uid, 0) + 1

            if amt_col is not None:
                aval = _parse_dirty_number(r.get(amt_col))
                if aval is not None:
                    amt_values.append(aval)
                    if 8000.0 <= aval < 10000.0:
                        structuring_hits += 1

        if entity_counts or amt_values:
            max_tx_per_entity = max(entity_counts.values()) if entity_counts else 1
            repeat_entities = sum(1 for cnt in entity_counts.values() if cnt >= 2)
            max_z = 0.0
            if len(amt_values) >= 3:
                mean_a = statistics.mean(amt_values)
                std_a = statistics.pstdev(amt_values)
                if std_a > 0:
                    max_z = round(max(abs(v - mean_a) / std_a for v in amt_values), 3)

            # B5a: multi-day structuring aggregation (FinCEN: any amount, any number of
            # days, one or more institutions). Group by originator/remitter (or composite
            # UID), sum amounts over any rolling 7-unit window, and flag windows that
            # cross the $10,000 CTR threshold while every constituent txn stays below it.
            cluster_count = 0
            cluster_note = ""
            cluster_cols: list[str] = []
            if amt_col is not None:
                group_name = next(
                    (c for c in col_names if _matches_token_only(c, _AML_GROUP_TOKENS)),
                    None,
                )
                tmp_col3, tmp_parsed, tmp_calendar = _find_temporal_column(
                    profile, rows, col_names, target_col
                )
                has_grouping = bool((card1_col and addr1_col) or group_name or entity_col)
                if has_grouping and tmp_col3 is not None:
                    per_entity: dict[str, list[tuple[float, float]]] = {}
                    for r, dk in zip(rows, tmp_parsed):
                        aval3 = _parse_dirty_number(r.get(amt_col))
                        if aval3 is None or aval3 <= 0 or dk is None:
                            continue
                        if card1_col and addr1_col:
                            gkey = f"{r.get(card1_col)}_{r.get(addr1_col)}"
                        elif group_name is not None:
                            gkey = str(r.get(group_name))
                        else:
                            gkey = str(r.get(entity_col)) if entity_col else ""
                        if not gkey or gkey in ("None", "nan"):
                            continue
                        per_entity.setdefault(gkey, []).append((dk, aval3))

                    window_width = 7.0 * 86400.0 if tmp_calendar else 7.0
                    entity_clusters: dict[str, tuple[float, int, float]] = {}
                    for gkey, evs in per_entity.items():
                        evs.sort(key=lambda x: x[0])
                        best_win: tuple[float, int, float] | None = None
                        for i in range(len(evs)):
                            j = i
                            while j < len(evs) and evs[j][0] - evs[i][0] <= window_width:
                                j += 1
                            if j - i < 2:
                                continue
                            win = evs[i:j]
                            wsum = sum(a for _, a in win)
                            wmax = max(a for _, a in win)
                            if wsum >= 10000.0 and wmax < 10000.0:
                                cand = (wsum, len(win), win[-1][0] - win[0][0])
                                if best_win is None or cand[0] > best_win[0]:
                                    best_win = cand
                        if best_win is not None:
                            entity_clusters[gkey] = best_win
                    cluster_count = len(entity_clusters)
                    if entity_clusters:
                        top_entity = max(entity_clusters, key=lambda k: entity_clusters[k][0])
                        c_sum, c_n, c_span = entity_clusters[top_entity]
                        if tmp_calendar:
                            span_txt = f"{c_span / 86400.0:.0f} days"
                        else:
                            span_txt = f"{c_span:.0f} {tmp_col3} units"
                        cluster_note = (
                            f" Multi-day structuring aggregation: {cluster_count} entity window(s) crossing the "
                            f"$10,000 CTR threshold with all sub-threshold transactions (max: ${c_sum:,.0f} across "
                            f"{c_n} txns from '{top_entity}' within {span_txt} on '{tmp_col3}')."
                        )
                        cluster_cols = [c for c in (tmp_col3, group_name, entity_col) if c is not None]

            # B5b: alert-budget / value-detection-rate framing when a binary target exists
            vdr_note = ""
            if amt_col is not None and target_col is not None:
                total_amt03 = 0.0
                bad_amt03 = 0.0
                for r in rows:
                    a3 = _parse_dirty_number(r.get(amt_col))
                    if a3 is None:
                        continue
                    t3 = _parse_binary_target(r.get(target_col), one_two_coding)
                    total_amt03 += a3
                    if t3 == 1:
                        bad_amt03 += a3
                if total_amt03 > 0 and bad_amt03 > 0:
                    vdr_note = (
                        f" Dollar-weighted event share (value-detection-rate anchor): {bad_amt03 / total_amt03:.1%} "
                        f"of sampled amount sits on {target_col}=1 rows."
                    )

            affected_vel_cols = list(
                dict.fromkeys(
                    c for c in (card1_col, addr1_col, entity_col, amt_col, *cluster_cols) if c is not None
                )
            )
            findings.append(
                _create_domain_finding(
                    finding_id="BNK-FIND-03",
                    title="IEEE-CIS Entity/UID Velocity, Amount Z-Score & AML Structuring Scan",
                    severity="warning" if (max_z > 2.5 or structuring_hits > 0 or cluster_count > 0) else "insight",
                    metric_name="max_amount_zscore_or_velocity",
                    metric_value=max_z if max_z > 0 else float(max_tx_per_entity),
                    interpretation=(
                        f"Tracked {len(entity_counts)} distinct entities/UIDs (max records per entity={max_tx_per_entity}, "
                        f"multi-record entities={repeat_entities}); max monetary Z-score={max_z:.2f}, "
                        f"AML structuring band [$8k-$10k) hits={structuring_hits}."
                        + cluster_note
                        + vdr_note
                    ),
                    recommended_action=(
                        "Group by composite UID (`card1 + addr1 + floor(day - D1)`) or `customer_id` to compute rolling "
                        "amount Z-scores (`(amt - uid_mean) / uid_std`), cents precision flags, and enforce GroupKFold. "
                        "Aggregate per-originator rolling 7-day sums (FinCEN: structuring spans any amounts, any days, "
                        "any institutions), and evaluate monitoring at fixed alert budgets - top-K% capture and value "
                        "detection rate - because a commonly cited (unsourced; provenance unclear) 90-98% of "
                        "transaction-monitoring alerts do not lead to a SAR, so report precision at review capacity "
                        "(alerts/analyst/day) on your own data; backtest thresholds out-of-time."
                    ),
                    affected_columns=affected_vel_cols,
                )
            )

        # 4. Basel III Expected Loss (EL = PD * LGD * EAD) & Portfolio NPL / Default Rate (BNK-FIND-04)
        pd_col = next((c for c in col_names if c.lower() in _PD_COLUMN_NAMES), None)
        lgd_col = next((c for c in col_names if c.lower() in ("lgd", "lgd_downturn", "loss_given_default")), None)
        ead_col = amt_col or next(
            (c for c in col_names if _matches_any_token(c, ("ead", "ead_drawn", "credit_limit", "overdraft_limit"))),
            None,
        )
        undrawn_col = next((c for c in col_names if _matches_any_token(c, _UNDRAWN_TOKENS)), None)
        dpd_col = next(
            (c for c in col_names if _matches_any_token(c, ("days_past_due", "dpd", "days_overdrawn", "numberoftimes90dayslate", "pay_0"))),
            None,
        )

        valid_targets = [
            t for t in (_parse_binary_target(r.get(target_col), one_two_coding) for r in rows) if t in (0, 1)
        ] if target_col else []
        empirical_pd = (
            statistics.mean(valid_targets)
            if valid_targets
            else float(
                profile.metadata.get("default_rate")
                or profile.metadata.get("fraud_rate")
                or profile.metadata.get("positive_rate")
                or 0.05
            )
        )

        total_ead = 0.0
        total_el = 0.0
        npl_90_count = 0
        n_missing_pd = 0
        n_missing_lgd = 0
        for r in rows:
            row_pd = _parse_dirty_number(r.get(pd_col)) if pd_col else None
            if row_pd is None:
                row_pd = empirical_pd
                if pd_col is not None:
                    n_missing_pd += 1
            elif row_pd > 1.0:
                row_pd = row_pd / 100.0

            row_lgd = _parse_dirty_number(r.get(lgd_col)) if lgd_col else None
            if row_lgd is None:
                row_lgd = 0.45
                if lgd_col is not None:
                    n_missing_lgd += 1
            elif row_lgd > 1.0:
                row_lgd = row_lgd / 100.0

            row_ead = _parse_dirty_number(r.get(ead_col)) if ead_col else None
            if undrawn_col is not None:
                und_v = _parse_dirty_number(r.get(undrawn_col))
                if und_v is not None and und_v > 0:
                    # B4: EAD = drawn + CCF x undrawn (Basel II IRB foundation 75% CCF)
                    row_ead = (row_ead or 0.0) + 0.75 * und_v
            if row_ead is not None and row_ead > 0:
                total_ead += row_ead
                total_el += row_pd * row_lgd * row_ead

            if dpd_col is not None:
                dpd_v = _parse_dirty_number(r.get(dpd_col))
                if dpd_v is not None and (dpd_v >= 90.0 or (dpd_col.lower() in ("pay_0", "numberoftimes90dayslate") and dpd_v >= 2.0)):
                    npl_90_count += 1

        # B4a: PD calibration hygiene - Brier score + reliability table when a PD
        # column coexists with a binary target (never trust raw model scores as PDs).
        calibration_note = ""
        miscalibrated = False
        if pd_col is not None and target_col is not None:
            cal_pairs: list[tuple[float, int]] = []
            for r in rows:
                p = _parse_dirty_number(r.get(pd_col))
                y = _parse_binary_target(r.get(target_col), one_two_coding)
                if p is None or y is None:
                    continue
                if p > 1.0:
                    p = p / 100.0
                if 0.0 <= p <= 1.0 and y in (0, 1):
                    cal_pairs.append((p, y))
            if len(cal_pairs) >= 4:
                n_pairs = len(cal_pairs)
                brier = sum((p - y) ** 2 for p, y in cal_pairs) / n_pairs
                mean_pred = sum(p for p, _ in cal_pairs) / n_pairs
                obs_rate = sum(y for _, y in cal_pairs) / n_pairs
                base_brier = obs_rate * (1.0 - obs_rate)
                k_buckets = min(10, max(3, n_pairs // 3))
                ordered_cal = sorted(cal_pairs, key=lambda x: x[0])
                bucket_size = max(1, math.ceil(n_pairs / k_buckets))
                rel_rows: list[dict[str, Any]] = []
                for bi in range(0, n_pairs, bucket_size):
                    chunk = ordered_cal[bi : bi + bucket_size]
                    if not chunk:
                        continue
                    rel_rows.append(
                        {
                            "decile": len(rel_rows) + 1,
                            "n": len(chunk),
                            "mean_predicted_pd": round(sum(p for p, _ in chunk) / len(chunk), 4),
                            "observed_default_rate": round(sum(y for _, y in chunk) / len(chunk), 4),
                        }
                    )
                miscalibrated = abs(mean_pred - obs_rate) > 0.15 or brier > base_brier + 0.02
                # B4a (Wave 2, Item 3): Cox calibration slope/intercept - logistic
                # recalibration of the outcome on logit(PD) (Van Calster 2019 /
                # TRIPOD+AI), the same pure-NumPy Newton-Raphson as the healthcare
                # harness's calibration audit. Event floor: >= 100 events AND >= 100
                # non-events (Report 14 F7/F9: "at least 100 events and 100
                # non-events to assess the calibration intercept and slope"); below
                # the floor the numbers are suppressed WITH the named reason - an
                # unstable slope is worse than no slope. The slope verdict is
                # reported alongside the existing PD-vs-observed miscalibration
                # flag and never changes it or the severity.
                n_events = sum(1 for _, yv in cal_pairs if yv == 1)
                n_nonevents = n_pairs - n_events
                slope: float | None = None
                intercept: float | None = None
                slope_note = ""
                if n_events >= 100 and n_nonevents >= 100:
                    p_vec = np.clip(np.asarray([cp for cp, _ in cal_pairs], dtype=float), 1e-6, 1.0 - 1e-6)
                    y_vec = np.asarray([cy for _, cy in cal_pairs], dtype=float)
                    logit_pd = np.log(p_vec / (1.0 - p_vec))
                    if float(logit_pd.std()) > 1e-9:
                        design = np.column_stack([np.ones_like(logit_pd), logit_pd])
                        beta = np.zeros(2)
                        estimable = True
                        for _ in range(60):
                            eta = np.clip(design @ beta, -30.0, 30.0)
                            mu = 1.0 / (1.0 + np.exp(-eta))
                            weight = np.clip(mu * (1.0 - mu), 1e-6, None)
                            grad = design.T @ (y_vec - mu)
                            hess = design.T @ (design * weight[:, None])
                            try:
                                step = np.linalg.solve(hess, grad)
                            except np.linalg.LinAlgError:
                                estimable = False
                                break
                            beta = beta + step
                            if float(np.max(np.abs(step))) < 1e-10:
                                break
                        if estimable and bool(np.all(np.isfinite(beta))):
                            slope = float(beta[1])
                            intercept = float(beta[0])
                            if abs(slope) > 10.0:
                                # (Quasi-)separated design: the joint MLE diverges,
                                # so the slope is not estimable; Brier + the decile
                                # reliability table remain the supported checks.
                                slope = None
                                intercept = None
                                slope_note = (
                                    " Cox calibration slope not estimable: quasi-complete separation of "
                                    "the (PD, outcome) pairs."
                                )
                        else:
                            slope_note = " Cox calibration slope not estimable: singular recalibration fit."
                    else:
                        slope_note = (
                            " Cox calibration slope not estimable: a single distinct PD value (only the "
                            "intercept would be identifiable)."
                        )
                    if slope is not None:
                        flagged = abs(slope - 1.0) > 0.5
                        direction = (
                            "overconfident - predictions too extreme (slope < 1)"
                            if slope < 1.0
                            else "underconfident - predictions compressed toward the base rate (slope > 1)"
                        )
                        slope_note = (
                            f" Cox calibration slope={slope:.3f}, intercept={intercept:.3f} "
                            f"(slope 1 / intercept 0 = calibrated; {n_events} events / {n_nonevents} "
                            "non-events)"
                            + (
                                f" -> SLOPE FLAGGED: {direction}, deviation > 0.5 from the ideal 1.0 "
                                "(Van Calster 2019 tolerance) - re-calibrate on a chronological holdout "
                                "before IFRS 9 staging."
                                if flagged
                                else ""
                            )
                        )
                else:
                    slope_note = (
                        f" Cox calibration slope/intercept suppressed: {n_events} events / {n_nonevents} "
                        "non-events is below the >=100/100 assessment floor (Report 14: at least 100 "
                        "events and 100 non-events to assess the calibration intercept and slope); the "
                        "Brier + decile reliability above are the supported checks at this support size."
                    )
                calibration_note = (
                    f" PD calibration check vs '{target_col}': Brier={brier:.3f} (base-rate Brier={base_brier:.3f}), "
                    f"mean PD={mean_pred:.2%} vs observed={obs_rate:.2%}; decile reliability "
                    + " | ".join(
                        f"d{row['decile']}: pred {row['mean_predicted_pd']:.2%} vs obs {row['observed_default_rate']:.2%} (n={row['n']})"
                        for row in rel_rows
                    )
                    + (
                        " -> MISCALIBRATED: isotonic/Platt re-calibration on a chronological holdout is mandatory before "
                        "IFRS 9 staging (Souza et al. 2017; EBA GL 2017/16)."
                        if miscalibrated
                        else " -> calibration within tolerance; re-test out-of-time each monitoring cycle."
                    )
                    + slope_note
                )

        # B4b: echo the silent EL parameter assumptions instead of hiding them
        assumption_notes: list[str] = []
        if target_ambiguity_reason:
            assumption_notes.append(
                f"label unresolved — proposed target refused as feature-like "
                f"({target_ambiguity_reason}); the event rate below is NOT estimated from it"
            )
        if pd_col is None:
            assumption_notes.append(
                f"no PD column -> PD={empirical_pd:.2%} (empirical sample event rate) assumed on ALL rows"
            )
        elif n_missing_pd:
            assumption_notes.append(
                f"PD imputed at the empirical rate on {n_missing_pd}/{len(rows)} rows missing '{pd_col}'"
            )
        if lgd_col is None:
            assumption_notes.append("LGD=45% assumed (supervisory-style downturn default; no lgd column present)")
        elif n_missing_lgd:
            assumption_notes.append(f"LGD=45% assumed on {n_missing_lgd}/{len(rows)} rows missing '{lgd_col}'")
        if undrawn_col is not None:
            assumption_notes.append(
                f"EAD = drawn + CCF 0.75 x '{undrawn_col}' (Basel IRB foundation credit-conversion factor)"
            )

        el_metric = round(total_el, 2) if total_ead > 0 else round(empirical_pd * 100.0, 4)
        el_cols = [
            c for c in (target_col, pd_col, lgd_col, ead_col, undrawn_col, dpd_col) if c is not None
        ]
        findings.append(
            _create_domain_finding(
                finding_id="BNK-FIND-04",
                title="Basel III / IFRS 9 Expected Credit Loss (EL = PD * LGD * EAD) & Event Rate",
                severity=(
                    "warning"
                    if (empirical_pd > 0.20 or empirical_pd < 0.02 or miscalibrated)
                    else "insight"
                ),
                metric_name="expected_credit_loss_or_event_rate",
                metric_value=el_metric,
                interpretation=(
                    f"Empirical default/fraud rate={empirical_pd:.2%}, severe delinquency/NPL count={npl_90_count}/{len(rows)}, "
                    f"Total Positive EAD={total_ead:,.2f}, Estimated Basel Expected Loss (EL = PD * LGD * EAD)={total_el:,.2f}."
                    + (" Parameter assumptions disclosed: " + "; ".join(assumption_notes) + "." if assumption_notes else "")
                    + calibration_note
                ),
                recommended_action=(
                    "Calibrate predicted PD probabilities via Platt/Isotonic scaling before multiplying by EAD and LGD "
                    "for IFRS 9 Stage 1/2/3 Expected Credit Loss provisioning; echo all assumed PD/LGD/CCF parameters "
                    "in every EL report (EBA GL 2017/16 margin-of-consistency) and re-test Brier/reliability out-of-time."
                ),
                affected_columns=el_cols,
            )
        )

        # 5. Application vs Disbursement Temporal / Observation-Point Leakage Audit (BNK-FIND-05)
        obs_point_cols = [c for c in col_names if _matches_any_token(c, _OBSERVATION_POINT_TOKENS)]
        post_funding_cols = [c for c in col_names if _matches_any_token(c, _POST_FUNDING_TOKENS)]
        if obs_point_cols and post_funding_cols:
            obs_col = obs_point_cols[0]
            fund_col = post_funding_cols[0]
            findings.append(
                _create_domain_finding(
                    finding_id="BNK-FIND-05",
                    title="Application vs Disbursement Temporal Leakage Audit",
                    severity="warning",
                    metric_name="post_observation_point_columns",
                    metric_value=len(post_funding_cols),
                    interpretation=(
                        f"Observation-point column '{obs_col}' coexists with post-funding column(s) {post_funding_cols}: "
                        "disbursement/funding timestamps and any features derived from them are only populated AFTER the "
                        "application scoring decision and leak future information into a backtest."
                    ),
                    recommended_action=(
                        "Freeze the feature observation point at application time (t0): drop or mask post-funding fields for "
                        "origination-time PD models and validate with an Out-of-Time (OOT) split ordered by the observation date."
                    ),
                    affected_columns=[obs_col, fund_col],
                )
            )

        # 6. Mixed Currency / Unit-of-Measure Amount Audit (BNK-FIND-06)
        mixed_currency_cols: list[str] = []
        currency_evidence: dict[str, str] = {}
        for cname in col_names:
            symbols: set[str] = set()
            for r in rows:
                val = r.get(cname)
                if isinstance(val, str):
                    for sym in _CURRENCY_SYMBOLS:
                        if sym in val:
                            symbols.add(sym)
            if len(symbols) >= 2:
                mixed_currency_cols.append(cname)
                currency_evidence[cname] = "/".join(sorted(symbols))
        if mixed_currency_cols:
            findings.append(
                _create_domain_finding(
                    finding_id="BNK-FIND-06",
                    title="Mixed Currency & Unit-of-Measure Amount Audit",
                    severity="warning",
                    metric_name="mixed_currency_columns",
                    metric_value={"columns": mixed_currency_cols, "symbols": currency_evidence},
                    interpretation=(
                        f"Monetary column(s) {mixed_currency_cols} mix multiple currency denominations "
                        f"({currency_evidence}) without FX normalization; raw sums and amount-based risk ratios are "
                        "not comparable across rows."
                    ),
                    recommended_action=(
                        "Normalize all amounts to a single reporting currency using the as-of exchange rate on the "
                        "observation date, or add explicit currency + FX-rate columns before aggregation."
                    ),
                    affected_columns=mixed_currency_cols,
                )
            )

        # 7. Impossible Values, Sentinel Codes & Out-of-Bounds Audit (BNK-FIND-07)
        impossible_issues: list[str] = []
        impossible_cols: list[str] = []
        for cname in col_names:
            if cname == target_col:
                continue
            col_lower = cname.lower()
            col_tokens = _tokenize_identifier(cname)
            valid: list[float] = []
            for r in rows:
                parsed = _parse_dirty_number(r.get(cname))
                if parsed is not None:
                    valid.append(parsed)
            if not valid:
                continue

            issues: list[float] = []
            issue_kind = ""

            # a) FICO HELOC style missing-value sentinel codes (-9 / -8 / -7)
            sentinels = [v for v in valid if v in (-9.0, -8.0, -7.0)]
            # b) Give-Me-Some-Credit delinquency-count sentinels (96 / 98).
            #    Round-7 (L07 F14) extension: the named GMSC signature is BOTH 96
            #    AND 98 present on a *_past_due / delinquency count column, and
            #    the column family now includes non-'number*' spellings
            #    (times_past_due_90d, delinquency_count_60d).
            count_sentinels: list[float] = []
            count_sentinel_kind = "delinquency-count sentinel >= 90 (96/98)"
            countish_name = bool(col_tokens & {"number", "num", "count", "cnt", "times"})
            if _is_delinquency_count_column(cname) and (
                countish_name or not _is_day_offset_column(cname)
            ):
                # A raw day-measure column (days_past_due / dpd) carries REAL 90+
                # values, so the pair rule is restricted to count-of-events
                # columns (number*/times*/count*) and non-day-measure names.
                spikes = sorted(v for v in {v for v in valid if v >= 90.0})
                if 96.0 in spikes and 98.0 in spikes:
                    count_sentinels = [v for v in valid if v in (96.0, 98.0)]
                    count_sentinel_kind = (
                        "GMSC 96/98 sentinel pair both present on past-due/delinquency counts"
                    )
                elif spikes and ("number" in col_tokens or "num" in col_tokens or "numberof" in col_lower):
                    count_sentinels = spikes
            # c) Home Credit DAYS_EMPLOYED pensioner sentinel (365243)
            employment_sentinels: list[float] = []
            if "days_employed" in col_tokens or "days_employed" in col_lower:
                employment_sentinels = [v for v in valid if v > 100000.0]
            # c2) Day-offset sentinel codes on pdays/*_days counters: 999 ("never
            #     contacted", 96.3% of Bank Marketing), -1 (old bank.csv), 9999-style.
            day_sentinels: list[float] = []
            if _is_day_offset_column(cname):
                day_candidates = [v for v in valid if v in _DAY_OFFSET_SENTINELS]
                if day_candidates:
                    others = [v for v in valid if v not in _DAY_OFFSET_SENTINELS]
                    # By-design negative day offsets (Home Credit DAYS_* style) never
                    # trip this rule: only non-negative counter columns can carry an
                    # impossible -1/999-style marker.
                    if not any(v < 0 for v in others):
                        sentinel_share = len(day_candidates) / len(valid)
                        others_max = max(others) if others else 0.0
                        far_future = [v for v in day_candidates if v > 0]
                        has_minus_one = any(v < 0 for v in day_candidates)
                        if (
                            has_minus_one
                            or not others
                            or (far_future and max(far_future) >= 4.0 * others_max)
                            or sentinel_share >= 0.5
                        ):
                            day_sentinels = day_candidates
            # d) Impossible underage borrower age
            age_issues: list[float] = []
            if col_lower in _BORROWER_AGE_COLUMNS:
                age_issues = [v for v in valid if v < 18.0]
            # e) PD / LGD probability bound violations (mixed decimal & percent scale)
            prob_issues: list[float] = []
            if _matches_any_token(cname, _PROBABILITY_TOKENS):
                prob_issues = [v for v in valid if v > 1.0]
            # f) Extreme revolving utilization beyond plausible bounds (>150%)
            util_issues: list[float] = []
            if _matches_any_token(cname, ("utilization", "revolvingutilizationofunsecuredlines")):
                normalized = [(v / 100.0) if 1.5 < v <= 150.0 else v for v in valid]
                util_issues = [v for v in normalized if v > 1.5]

            for values, kind in (
                (sentinels, "sentinel-code -7/-8/-9"),
                (count_sentinels, count_sentinel_kind),
                (employment_sentinels, "days_employed sentinel > 100000 (365243)"),
                (day_sentinels, "day-offset sentinel -1/999/9999-style (pdays)"),
                (age_issues, "underage/impossible borrower age < 18"),
                (prob_issues, "probability > 1.0 (PD/LGD scale mix)"),
                (util_issues, "extreme utilization > 150%"),
            ):
                if values:
                    issues = values
                    issue_kind = kind
                    break

            if issues:
                impossible_cols.append(cname)
                impossible_issues.append(f"{cname}: {issue_kind} values={issues[:3]}")

        if impossible_cols:
            findings.append(
                _create_domain_finding(
                    finding_id="BNK-FIND-07",
                    title="Impossible Values, Sentinel Codes & Out-of-Bounds Audit",
                    severity="warning",
                    metric_name="impossible_or_sentinel_columns",
                    metric_value={"columns": impossible_cols, "issues": impossible_issues},
                    interpretation=(
                        f"Detected impossible/sentinel-coded values: {'; '.join(impossible_issues)}. Sentinel codes such as "
                        "-7/-8/-9 (FICO HELOC), 96/98 delinquency counts (Give Me Some Credit), 365243 employment days "
                        "(Home Credit), and 999/-1/9999-style day-offset markers (Bank Marketing pdays=999 'not "
                        "previously contacted', 96.3% of that file) are structural missing-value markers, not real observations."
                    ),
                    recommended_action=(
                        "Map sentinel codes to NaN with explicit `_is_sentinel` / thin-file indicator flags, separate WoE "
                        "missing bins, and correct impossible probabilities/ages at ingestion before any model training."
                    ),
                    affected_columns=impossible_cols,
                )
            )

        # 7b. Undocumented Category Code Audit on Coded-Categorical Columns (BNK-FIND-11)
        undocumented_cols: list[str] = []
        undocumented_issues: list[str] = []
        undocumented_codes: dict[str, list[int]] = {}
        for cname in col_names:
            if cname == target_col or cname == ambiguous_target:
                continue
            if _matches_any_token(cname, _ENTITY_ID_TOKENS) or _matches_any_token(cname, _LEAKAGE_TOKENS):
                continue
            if _tokenize_identifier(cname) & _CODED_COUNT_LIKE_TOKENS:
                continue  # counts/amounts/ages are measurements, not category codes
            code_counts: dict[int, int] = {}
            n_coded = 0
            coded = True
            for r in rows:
                v = _parse_dirty_number(r.get(cname))
                if v is None:
                    continue
                if v != math.floor(v):
                    coded = False
                    break
                code_counts[int(v)] = code_counts.get(int(v), 0) + 1
                n_coded += 1
            if not coded or n_coded < 4 or not (2 <= len(code_counts) <= _CODED_CATEGORY_MAX_DISTINCT):
                continue
            modal_share = max(code_counts.values()) / n_coded
            if modal_share >= _CODED_COUNT_LIKE_MODAL_SHARE:
                continue  # zero-dominant count-style column, not a category-code domain
            codes = sorted(code_counts)
            flagged: list[int] = []
            reasons: list[str] = []
            # a) a 0 code below a 1-based code range (Taiwan EDUCATION 0, MARRIAGE 0)
            zero_share = code_counts.get(0, 0) / n_coded
            if 0 in code_counts and any(c >= 1 for c in codes) and zero_share < _CODED_ZERO_CODE_SHARE:
                flagged.append(0)
                reasons.append(
                    f"code 0 sits below the 1-based code range (share {zero_share:.2%})"
                )
            # b) negative codes alongside a non-negative range (PAY_* -2/-1 pay-duly
            #    codes); recognized -7/-8/-9 sentinels stay with BNK-FIND-07
            negatives = [c for c in codes if c < 0 and c not in (-7, -8, -9)]
            neg_share = sum(code_counts[c] for c in negatives) / n_coded
            if negatives and any(c >= 0 for c in codes) and neg_share < _CODED_NEGATIVE_CODE_SHARE:
                flagged.extend(c for c in negatives if c not in flagged)
                reasons.append(
                    f"negative codes {negatives} alongside a non-negative code range (share {neg_share:.2%})"
                )
            # c) rare codes far outside the well-populated code span (Taiwan
            #    EDUCATION 5/6 beyond the documented 1..4 domain). Only applied to
            #    0/1-based domains: mixed-sign code ranges (PAY_* -2..8 delay
            #    months) legitimately extend past the populated span.
            core_codes = [c for c in codes if code_counts[c] / n_coded >= _CODED_RARE_CODE_SHARE]
            if core_codes and min(core_codes) >= 0:
                lo, hi = min(core_codes), max(core_codes)
                beyond = [c for c in codes if c not in core_codes and (c > hi + 1 or c < lo - 1)]
                if beyond:
                    flagged.extend(c for c in beyond if c not in flagged)
                    reasons.append(
                        f"rare codes {beyond} outside the dominant code span [{lo}, {hi}]"
                    )
            if flagged:
                undocumented_cols.append(cname)
                undocumented_codes[cname] = sorted(set(flagged))
                undocumented_issues.append(f"{cname}: {'; '.join(reasons)}")

        if undocumented_cols:
            findings.append(
                _create_domain_finding(
                    finding_id="BNK-FIND-11",
                    title="Undocumented Category Code Audit (Coded-Categorical Domains)",
                    severity="warning",
                    metric_name="undocumented_category_values",
                    metric_value={
                        "columns": undocumented_cols,
                        "undocumented_codes": undocumented_codes,
                        "issues": undocumented_issues,
                    },
                    interpretation=(
                        "Categorical-coded columns carry category codes outside their documented/dominant "
                        "ranges: "
                        + "; ".join(undocumented_issues)
                        + ". Real-world examples: Taiwan UCI 350's EDUCATION 0/5/6 and MARRIAGE 0 (UCI "
                        "documents only 1..4 / 1..3), and the PAY_* -2 (no consumption) / -1 (pay duly) "
                        "states. Undocumented codes usually mark 'unknown/other/no-activity' rows; silently "
                        "mapping them to a real category — or dropping them — biases scorecard WoE bins, "
                        "event rates, and fair-lending aggregates. "
                        "(Basis: round-7 banking lane finding F14 — Yeh & Lien 2009 Taiwan / Kaggle Give "
                        "Me Some Credit 2011 data quirks: EDUCATION/MARRIAGE/PAY-style columns with codes "
                        "outside the documented 1-based range: 0, 4/5/6, -2.)"
                    ),
                    recommended_action=(
                        "Reconcile every flagged code against the data dictionary before encoding; map truly "
                        "undocumented codes to an explicit 'unknown' level (or an `_is_unknown` indicator), "
                        "pool them into a dedicated WoE bin, and document the mapping in the model card."
                    ),
                    affected_columns=undocumented_cols,
                )
            )

        # 7c. Key-Field Moderate Missingness & String-NA Tolerance Screen (BNK-FIND-12)
        # The 5-50% band sits deliberately below BNK-GATE-04's 50% bureau blocker;
        # 'NA'/'null' string tokens parse as nulls but still consume rows and were
        # previously unremarked (GMSC MonthlyIncome 19.8% 'NA').
        missing_entries: list[dict[str, Any]] = []
        total_rows = len(rows)
        for cname in col_names:
            if cname == target_col or cname == ambiguous_target:
                continue
            if _matches_any_token(cname, _LEAKAGE_TOKENS):
                continue  # post-default fields are structurally empty on performing loans
            none_count = 0
            string_na_count = 0
            for r in rows:
                v = r.get(cname)
                if v is None:
                    none_count += 1
                elif isinstance(v, str) and v.strip().lower() in _NULL_STRINGS:
                    string_na_count += 1
            col_obj = profile.get_column(cname)
            profile_ratio = col_obj.null_ratio if col_obj is not None else 0.0
            sample_ratio = (none_count + string_na_count) / total_rows if total_rows else 0.0
            effective_ratio = max(profile_ratio, sample_ratio)
            if effective_ratio >= _MODERATE_MISSINGNESS_SHARE:
                missing_entries.append(
                    {
                        "column": cname,
                        "missing_share": round(effective_ratio, 4),
                        "string_na_in_sample": string_na_count,
                    }
                )

        if missing_entries:
            missing_entries.sort(key=lambda m: m["missing_share"], reverse=True)
            worst_share = missing_entries[0]["missing_share"]
            findings.append(
                _create_domain_finding(
                    finding_id="BNK-FIND-12",
                    title="Key-Field Missingness & Thin-File Screen (Moderate 5-50% Band)",
                    severity="warning" if worst_share >= _MODERATE_MISSINGNESS_WARNING_SHARE else "insight",
                    metric_name="moderate_missing_columns",
                    metric_value={
                        "columns": missing_entries,
                        "threshold": _MODERATE_MISSINGNESS_SHARE,
                    },
                    interpretation=(
                        f"{len(missing_entries)} column(s) carry moderate missingness in the 5-50% band that "
                        "BNK-GATE-04's 50% bureau blocker deliberately ignores: "
                        + ", ".join(f"{m['column']} {m['missing_share']:.1%}" for m in missing_entries[:6])
                        + ". String-NA tokens ('NA'/'null'/'?'-style) parse as nulls but still consume rows — "
                        "Give Me Some Credit's MonthlyIncome is 'NA' on 19.8% of rows, so one in five incomes "
                        "is missing. Missing income/bureau fields are usually MNAR thin-file signals, not "
                        "random gaps."
                    ),
                    recommended_action=(
                        "Add explicit `_is_missing` thin-file indicator features, keep a dedicated WoE "
                        "missing bin (never mean-impute income), and disclose the missing-rate assumptions in "
                        "any PD/ECL roll-up (EBA GL 2017/16 margin-of-consistency)."
                    ),
                    affected_columns=[m["column"] for m in missing_entries],
                )
            )

        # 7d. Accepted-Only Population / Selection-Bias Audit (BNK-FIND-14, Round-7 P1.11)
        # A single-class accepted/approved outcome column plus a default-style
        # target marks a sample drawn ONLY from approved applicants (L07 F15):
        # reject inference does not reliably fix this.
        if target_col is not None:
            for dcol in col_names:
                if dcol == target_col or dcol == ambiguous_target:
                    continue
                if _matches_any_token(dcol, _LEAKAGE_TOKENS) or _matches_any_token(dcol, _ENTITY_ID_TOKENS):
                    continue
                if not _matches_token_only(dcol, _DECISION_OUTCOME_TOKENS):
                    continue
                outcome_vals: list[str] = []
                for r in rows:
                    raw14 = r.get(dcol)
                    if raw14 is None or str(raw14).strip().lower() in _NULL_STRINGS:
                        continue
                    outcome_vals.append(str(raw14).strip().lower())
                if not (1 <= len(set(outcome_vals)) <= _DECISION_MAX_DISTINCT):
                    continue
                if len(outcome_vals) < 4:
                    continue
                # Binary accepted/rejected populations are through-the-door
                # samples: the finding needs an all-approved (single-class) column.
                if len(set(outcome_vals)) > 1:
                    continue
                sole_outcome = outcome_vals[0]
                if sole_outcome not in ("1", "accepted", "approved", "approve", "accept", "yes", "y", "true", "booked", "funded"):
                    continue
                findings.append(
                    _create_domain_finding(
                        finding_id="BNK-FIND-14",
                        title="Accepted-Only Population / Selection-Bias Audit",
                        severity="warning",
                        metric_name="selection_bias_accepted_only",
                        metric_value={
                            "decision_column": dcol,
                            "sole_outcome_class": sole_outcome,
                            "target": target_col,
                            "distinct_outcomes_in_sample": sorted(set(outcome_vals)),
                        },
                        interpretation=(
                            f"Application-outcome column '{dcol}' carries the single class "
                            f"'{sole_outcome}' on every sampled row while '{target_col}' is a "
                            "default/credit outcome: accepted-only sample: reject inference does NOT "
                            "reliably fix this (Ehrhardt 2021; arXiv 2606.18479) - report selection "
                            "bias; through-the-door population differs. Models trained and evaluated "
                            "on approved applicants only inherit the selection and their metrics do "
                            "not transfer to the rejected-applicant population (reject-inference "
                            "methods show no reliable improvement over accepted-only models; "
                            "\"The Illusion of Improvement\", arXiv 2606.18479)."
                        ),
                        recommended_action=(
                            "Disclose the selection bias in the report (training population = accepted "
                            "applicants only); do not 'repair' it with reject inference by default - "
                            "Ehrhardt et al. (J. Applied Statistics, 2021) find no reject-inference "
                            "method universally beats the accepted-only model. If a through-the-door "
                            "sample exists, validate on it; otherwise state that performance on "
                            "rejected applicants is unmeasured."
                        ),
                        affected_columns=[dcol, target_col],
                    )
                )
                break

        # 7e. Label-Maturity / Performance-Window Audit (BNK-FIND-15, Round-7 P1.11)
        # Origination/disbursement date + observation-window columns: recent
        # vintages have not completed the window over which the label is defined.
        orig_date_col = next(
            (c for c in col_names if _matches_token_only(c, _ORIGINATION_DATE_TOKENS) and c != target_col),
            None,
        )
        window_col = next(
            (c for c in col_names if _matches_token_only(c, _OBSERVATION_WINDOW_TOKENS) and c != target_col),
            None,
        )
        if orig_date_col is not None and window_col is not None:
            # Wave 2 structured upgrade: keep the Round-7 token detection, add the
            # recommended maturation window (14-day fraud chargeback / 90+ DPD
            # credit; provisional - confirm profile), the measured-magnitude
            # citation (Report 11 F8: naive AUC-PR 0.158 vs 0.930 matured), and -
            # when the profile carries split metadata - a matured-share
            # cross-check of recent vintages. Warning severity, never a block.
            if target_col is None:
                label_style = "unresolved"
            elif _matches_any_token(target_col, _FRAUD_STYLE_TARGET_TOKENS):
                label_style = "fraud"
            else:
                label_style = "credit"
            maturation_days = _MATURATION_DAYS_BY_LABEL_STYLE.get(label_style)
            maturity_metric: dict[str, Any] = {
                "origination_date_column": orig_date_col,
                "observation_window_column": window_col,
                "target": target_col,
                "label_style": label_style,
                "maturation_recommended_days": maturation_days,
                "maturation_profile": _MATURATION_PROFILE,
                "maturation_source": _MATURATION_SOURCE_BY_STYLE.get(label_style, ""),
                "evidence": (
                    "Report 11 F8: fraud labels mature at median 7-day chargeback delay and 15% never "
                    "mature; training on all rows with labels-known-today measured AUC-PR 0.158 vs "
                    "0.930 with 14-day-matured labels (synthetic fixed-seed), costing 11.8 points of "
                    "fraud-cost savings - the strongest measured label-maturity case in the corpus"
                ),
            }
            maturity_citation = ""
            if maturation_days is not None:
                maturity_citation = (
                    f" Recommended maturation window: {maturation_days} days for {label_style}-style "
                    "labels (provisional - confirm profile). Measured magnitude (Report 11 F8, "
                    "synthetic fixed-seed): training on all rows with labels-known-today gave AUC-PR "
                    "0.158 vs 0.930 with 14-day-matured labels - labels must mature >= N days before "
                    "threshold selection."
                )
            # Split-metadata cross-check: when the profile declares an as-of time
            # (split cutoff / snapshot date), measure how much of the sample sits
            # in vintages that cannot have completed the maturation window.
            maturity_cross = ""
            if maturation_days is not None:
                meta = getattr(profile, "metadata", None) or {}
                as_of_key = next((k for k in _MATURITY_AS_OF_METADATA_KEYS if k in meta), None)
                if as_of_key is not None:
                    as_of_tick, as_of_calendar = _parse_temporal_value(meta.get(as_of_key))
                    if as_of_tick is not None and as_of_calendar:
                        matured_rows = 0
                        evaluated_rows = 0
                        for r in rows:
                            orig_tick, orig_calendar = _parse_temporal_value(r.get(orig_date_col))
                            if orig_tick is None or not orig_calendar:
                                continue
                            evaluated_rows += 1
                            if orig_tick + maturation_days * 86400.0 <= as_of_tick:
                                matured_rows += 1
                        if evaluated_rows:
                            immature_share = 1.0 - (matured_rows / evaluated_rows)
                            exceeded = immature_share > _IMMATURE_VINTAGE_SHARE_MAX
                            maturity_metric.update(
                                {
                                    "as_of_metadata_key": as_of_key,
                                    "matured_rows": matured_rows,
                                    "evaluated_rows": evaluated_rows,
                                    "immature_vintage_share": round(immature_share, 4),
                                    "immature_share_threshold": _IMMATURE_VINTAGE_SHARE_MAX,
                                    "immature_share_exceeded": exceeded,
                                }
                            )
                            maturity_cross = (
                                f" Split-metadata cross-check (as-of '{as_of_key}'): {matured_rows}/"
                                f"{evaluated_rows} sampled rows sit in matured vintages - immature "
                                f"recent-vintage share {immature_share:.0%} "
                                + (
                                    f"EXCEEDS the {_IMMATURE_VINTAGE_SHARE_MAX:.0%} tolerance (the split "
                                    "audit's quarter-of-rows convention): recent-vintage event rates are "
                                    "not comparable and must not feed threshold selection."
                                    if exceeded
                                    else f"is within the {_IMMATURE_VINTAGE_SHARE_MAX:.0%} tolerance."
                                )
                            )
            findings.append(
                _create_domain_finding(
                    finding_id="BNK-FIND-15",
                    title="Label Maturity / Performance-Window Audit",
                    severity="warning",
                    metric_name="label_maturity",
                    metric_value=maturity_metric,
                    interpretation=(
                        f"Origination/disbursement date column '{orig_date_col}' coexists with "
                        f"observation-window column '{window_col}': label maturity: defaults may not have "
                        "matured for recent vintages - vintage analysis required. The default/fraud label is "
                        "defined over a performance window that the most recent origination cohorts have not "
                        "fully completed (right-censoring): recent-vintage rows show artificially low event "
                        "rates, and fraud-style labels additionally arrive with chargeback/investigation delay "
                        "so recent months look artificially clean."
                        + maturity_citation
                        + maturity_cross
                    ),
                    recommended_action=(
                        "Restrict training to vintages whose performance window has fully matured (or "
                        "weight by months-on-book), report cumulative event-rate curves per origination "
                        "vintage, and never compare raw event rates across incomplete vintages."
                        + (
                            f" Declare the label maturation window ({maturation_days}-day {label_style} "
                            "default is provisional - confirm profile) before threshold selection."
                            if maturation_days is not None
                            else ""
                        )
                    ),
                    affected_columns=[orig_date_col, window_col],
                )
            )

        # 8. PSI / CSI Chronological Drift Screen (BNK-FIND-08)
        psi_col, psi_parsed, _psi_cal = _find_temporal_column(profile, rows, col_names, target_col)
        if psi_col is not None:
            order = sorted(
                range(len(rows)),
                key=lambda i: (psi_parsed[i] is None, psi_parsed[i] if psi_parsed[i] is not None else 0.0),
            )
            n_ref = int(len(rows) * 0.7)
            n_act = len(rows) - n_ref
            if n_ref >= 5 and n_act >= 5:
                ref_rows = [rows[i] for i in order[:n_ref]]
                act_rows = [rows[i] for i in order[n_ref:]]
                skip_cols = {target_col, psi_col} | {
                    c for c in col_names if _matches_any_token(c, _ENTITY_ID_TOKENS)
                }
                psi_scores: list[tuple[str, float]] = []
                psi_bins: dict[str, int] = {}
                psi_chi2_p: dict[str, float] = {}
                for cname in col_names:
                    if cname in skip_cols:
                        continue
                    ref_vals: list[float] = []
                    act_vals: list[float] = []
                    for r in ref_rows:
                        v = _parse_dirty_number(r.get(cname))
                        if v is not None:
                            ref_vals.append(v)
                    for r in act_rows:
                        v = _parse_dirty_number(r.get(cname))
                        if v is not None:
                            act_vals.append(v)
                    if len(ref_vals) < 5 or len(act_vals) < 3 or len(set(ref_vals)) < 3:
                        continue
                    parts = _psi_parts(ref_vals, act_vals)
                    if parts is None:
                        continue
                    psi = parts[0]
                    bins_used, chi2_p = _psi_chi_square_p(parts[1], parts[2])
                    psi_scores.append((cname, psi))
                    psi_bins[cname] = bins_used
                    psi_chi2_p[cname] = chi2_p
                psi_scores.sort(key=lambda x: x[1], reverse=True)
                drifting = [(c, p) for c, p in psi_scores if p >= 0.10]
                if drifting:
                    max_psi = drifting[0][1]
                    findings.append(
                        _create_domain_finding(
                            finding_id="BNK-FIND-08",
                            title="Population Stability Index (PSI/CSI) Chronological Drift Screen",
                            severity="warning" if max_psi >= 0.25 else "insight",
                            metric_name="max_psi_top_features",
                            metric_value={
                                "temporal_key": psi_col,
                                "reference_window_rows": n_ref,
                                "actual_window_rows": n_act,
                                "psi_by_feature": {c: round(p, 4) for c, p in drifting[:5]},
                                "psi_bin_counts": {c: psi_bins[c] for c, _ in drifting[:5]},
                                "chi_square_scaled_p": {c: psi_chi2_p[c] for c, _ in drifting[:5]},
                                "bands": (
                                    "PSI<0.10 stable; 0.10<=PSI<0.25 investigate; PSI>=0.25 major shift "
                                    "- conventional bands (Lewis 1994; Siddiqi: 'rules of thumb, not definitive'), "
                                    "not a statistical test"
                                ),
                            },
                            interpretation=(
                                f"Chronological 70/30 PSI drift screen on '{psi_col}' (reference n={n_ref}, actual "
                                f"n={n_act}): top drifting features "
                                + ", ".join(f"{c} (PSI={p:.3f})" for c, p in drifting[:3])
                                + f"; max PSI={max_psi:.3f}. Bands: PSI<0.10 stable, 0.10<=PSI<0.25 investigate, "
                                "PSI>=0.25 major population shift — conventional triage bands (Lewis 1994; "
                                "Siddiqi: 'rules of thumb, not definitive'), not a statistical test. Each drifting "
                                "feature is reported with n, bin count, and a chi-square-scaled homogeneity p-value "
                                + "("
                                + ", ".join(
                                    f"{c}: {psi_bins[c]} bins, p={psi_chi2_p[c]:.4f}" for c, _ in drifting[:3]
                                )
                                + ") as the sample-size-aware companion the conventional bands lack."
                                " (SR 26-2 ongoing-monitoring expectation.)"
                            ),
                            recommended_action=(
                                "Investigate >=0.10 features for upstream data or process change, and recalibrate or "
                                "drop >=0.25 features before the next scoring run; pair score-level PSI with "
                                "per-characteristic CSI and out-of-time AUC deltas. Caveat: PSI carries no "
                                "sample-size-aware Type-I-error control (du Pisanie & Visagie 2023) - re-test on "
                                f"full-history windows ordered by '{psi_col}' before acting on small samples."
                            ),
                            affected_columns=[c for c, _ in drifting],
                        )
                    )

        # 9. Model-Tier Hint (BNK-FIND-16, Round-7 P1.11; PRA SS1/23 tiering, L07 F10)
        # Every banking run should surface a tiering/materiality hint so the report
        # contract carries the first thing SS1/23 / SR 26-2 supervisors ask for
        # (inventory + risk classification). Proportions are heuristics, never
        # regulator-mandated thresholds (L07 F21).
        feature_cols = [
            c
            for c in col_names
            if c != target_col
            and c != ambiguous_target
            and not _matches_any_token(c, _ENTITY_ID_TOKENS)
            and not _matches_any_token(c, _LEAKAGE_TOKENS)
        ]
        high_card_cols: list[str] = []
        for cname16 in feature_cols:
            seen16 = {str(r.get(cname16)) for r in rows if r.get(cname16) is not None}
            if len(seen16) > 20:
                high_card_cols.append(cname16)
        exposure_col = amt_col or next(
            (
                c
                for c in col_names
                if _matches_any_token(c, ("ead", "ead_drawn", "orig_upb", "curr_upb", "credit_limit", "limit_bal"))
            ),
            None,
        )
        exposure_total = total_ead if total_ead > 0 else 0.0
        if exposure_col is not None and exposure_total <= 0:
            exposure_total = sum(
                v for v in (_parse_dirty_number(r.get(exposure_col)) for r in rows) if v is not None and v > 0
            )
        n_events16 = sum(1 for t in valid_targets if t == 1) if valid_targets else None
        prevalence16 = (n_events16 / len(valid_targets)) if n_events16 is not None else None

        materiality_note = (
            f"total sampled exposure/exposure-amount {exposure_total:,.0f} on '{exposure_col}'"
            if exposure_total > 0
            else "no exposure/amount column detected in this sample"
        )
        complexity_note = (
            f"{len(feature_cols)} candidate feature columns, {len(high_card_cols)} high-cardinality "
            "(>20 distinct values in sample)"
        )
        if n_events16 is not None:
            uncertainty_note = (
                f"{n_events16} observed events ({prevalence16:.1%} of {len(valid_targets)} labeled rows)"
                + (
                    " - sparse event count inflates parameter and ranking uncertainty; report bootstrap CIs "
                    "and do not rank model families on it (1,000-row German Credit caution, L07 F13)"
                    if n_events16 < 100
                    else ""
                )
            )
        else:
            uncertainty_note = "no binary label resolved - uncertainty unconstrained"

        material = exposure_total >= 1_000_000
        complex_model = len(high_card_cols) >= 3 or len(feature_cols) >= 20
        uncertain = n_events16 is None or n_events16 < 100
        tier_score = int(material) + int(complex_model) + int(uncertain)
        tier16 = "higher" if tier_score >= 2 else ("medium" if tier_score == 1 else "lower")

        findings.append(
            _create_domain_finding(
                finding_id="BNK-FIND-16",
                title="Model-Tier Hint (Materiality / Complexity / Uncertainty)",
                severity="insight",
                metric_name="model_tier_hint",
                metric_value={
                    "materiality": f"Materiality: {materiality_note}.",
                    "complexity": f"Complexity: {complexity_note}.",
                    "uncertainty": f"Uncertainty: {uncertainty_note}.",
                    "tier_hint": (
                        f"Suggested model tier: {tier16.upper()} ({tier_score}/3 of the materiality/"
                        "complexity/uncertainty flags raise it) - validation depth, documentation, and "
                        "monitoring frequency should scale with this tier."
                    ),
                    "basis": (
                        "PRA SS1/23 (Bank of England, May 2023) model risk management principles - "
                        "principle 1: model identification and risk classification (inventory + tiering "
                        "by materiality, complexity, and uncertainty); SR 26-2 risk-based proportionality. "
                        "The tier proportions are heuristics, not regulator-mandated thresholds (L07 F10/F21)."
                    ),
                },
                interpretation=(
                    "Model-tier hint for the report contract (PRA SS1/23 principle 1 / SR 26-2 "
                    "proportionality): "
                    f"materiality: {materiality_note}; complexity: {complexity_note}; "
                    f"uncertainty: {uncertainty_note}. Suggested tier: {tier16} - a proportionality "
                    "heuristic (never claim a numeric threshold is regulator-required), and the model "
                    "inventory/tiering fields belong in every model-risk report alongside this hint."
                ),
                recommended_action=(
                    "Record the tier hint and its three drivers (materiality, complexity, uncertainty) in "
                    "the model inventory entry; scale independent-validation depth and ongoing-monitoring "
                    "frequency to the tier (PRA SS1/23; SR 26-2 risk-based approach), and document data "
                    "limitations and assumptions as required fields."
                ),
                affected_columns=[c for c in (exposure_col, target_col) if c is not None],
            )
        )

        return findings

    def get_competition_insights(self, sub_domain: str) -> list[CompetitionInsight]:
        """Return competition-winning insights prioritized for the active banking sub-domain."""
        insights = list(BANKING_COMPETITION_INSIGHTS)
        if sub_domain == "transaction_fraud_and_aml":
            insights.sort(key=lambda item: 0 if "IEEE-CIS" in item.source_competition_or_benchmark else 1)
        elif sub_domain == "loan_portfolio_and_deposits":
            insights.sort(key=lambda item: 0 if "Basel" in item.source_competition_or_benchmark else 1)
        return insights

    def get_step_by_step_workflow(self, sub_domain: str) -> list[str]:
        """Return step-by-step execution workflow for the sub-domain."""
        playbook = BANKING_PLAYBOOKS.get(sub_domain) or BANKING_PLAYBOOKS["credit_risk_and_default"]
        return list(playbook["workflow"])
