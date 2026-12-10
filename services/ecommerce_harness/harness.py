"""E-Commerce, Retail & Customer Lifecycle Data Analysis Harness implementation."""

from __future__ import annotations

from datetime import datetime
import math
import re
import statistics
from typing import Any, Literal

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
from services.ecommerce_harness.playbooks import (
    CRITICAL_FIELD_PATTERNS,
    ECOMMERCE_AFFINITY_KEYWORDS,
    ECOMMERCE_ANALYSIS_ANGLES,
    ECOMMERCE_COMPETITION_INSIGHTS,
    ECOMMERCE_PLAYBOOKS,
    ECOMMERCE_QUALITY_GATES,
    IGNORE_FIELD_PATTERNS,
    SUB_DOMAIN_KEYWORDS,
    SUB_DOMAINS,
)


class _FallbackDomainFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    finding_id: str
    title: str
    severity: Literal["critical", "warning", "insight", "info"]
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
    "refund_date",
    "refund_amount",
    "refund_amt",
    "refund_flag",
    "refund_status",
    "return_reason",
    "return_status",
    "return_flag",
    "is_returned",
    "return_date",
    "cancellation_reason",
    "cancellation_status",
    "cancel_date",
    "cancel_reason",
    "chargeback_flag",
    "post_checkout_status",
    "delivery_actual_date",
)

_PRICE_QUANTITY_TOKENS: tuple[str, ...] = (
    "unit_price",
    "unitprice",
    "sku_unit_price",
    "regular_price",
    "promo_price",
    "item_price",
    "price",
    "payment_value",
    "quantity",
    "qty",
    "order_amount",
    "order_value",
    "order_gmv",
    "first_order_gmv",
    "purchased_gmv",
    "attributed_gmv_7d",
    "cart_value_usd",
    "purchase_amount",
    "gmv",
    "basket_value",
    # Round-5 real-data fix: Sample Superstore's 1,871 negative-Profit rows were
    # structurally invisible because `Profit`/`Sales` matched no monetary token.
    "profit",
    "sales",
    "revenue",
    "gross",
    "net_amount",
    "amount",
    "spend",
)

# Profit / margin columns: a negative value marks a refund-like, loss-making
# line item (Superstore returns, deep-discount erosion) even when the row's
# sales value itself is positive.
_PROFIT_MARGIN_TOKENS: tuple[str, ...] = (
    "profit",
    "net_profit",
    "gross_profit",
    "operating_profit",
    "net_income",
    "gross_margin",
    "contribution_margin",
    "margin",
    "net_amount",
)

# Order/session/invoice grain keys used for unique-key deduplication of
# line-item rows (RFM/AOV repeat-rate semantics).
_ORDER_KEY_TOKENS: tuple[str, ...] = (
    "order_id",
    "invoiceno",
    "invoice_no",
    "session_id",
    "basket_id",
    "transaction_id",
)

# Delivery-confirmation date columns (order_delivered_customer_date & friends).
_DELIVERED_DATE_TOKENS: tuple[str, ...] = (
    "order_delivered_customer_date",
    "delivery_actual_date",
    "actual_delivery_date",
)

_EXPERIMENT_VARIANT_TOKENS: tuple[str, ...] = (
    "variant",
    "experiment_group",
    "ab_group",
    "ab_test",
    "treatment",
    "test_group",
    "arm",
    "experiment_arm",
    "experiment_variant",
    "ab_bucket",
    "experiment_bucket",
)

# Arm labels recognised from VALUES, so an arm column named e.g. "grp" still gets SRM.
_EXPERIMENT_ARM_VALUES = frozenset({
    "control", "treatment", "test", "variant", "holdout", "baseline",
    "a", "b", "c", "ctrl", "trt", "variant_a", "variant_b", "group_a", "group_b",
})


def _is_variant_column(column: Any) -> bool:
    if _matches_any_token(column.name, _EXPERIMENT_VARIANT_TOKENS):
        return True
    values = {str(v).strip().lower() for v in column.sample_values if v not in (None, "")}
    if not 2 <= column.unique_count <= 6 or len(values) < 2:
        return False
    if values <= _EXPERIMENT_ARM_VALUES and values & {"control", "ctrl", "holdout", "baseline", "a"}:
        return True
    # Treatment arms carry product names (new_checkout, v2_pricing); the control arm is what's stable.
    return any(token in value for value in values for token in ("control", "holdout", "baseline"))

_ORDER_STATUS_TOKENS: tuple[str, ...] = (
    "order_status",
    "fulfillment_status",
    "checkout_status",
    "transaction_status",
)

_BOT_AND_VELOCITY_TOKENS: tuple[str, ...] = (
    "is_bot",
    "bot_flag",
    "crawler_ua",
    "test_account",
    "internal_qa_user",
    "session_events",
    "events_per_min",
    "page_views",
    "totals_pageviews",
    "user_agent",
    "ua_string",
    "http_user_agent",
)

# IAB/ABC International Spiders and Bots List-inspired coverage: crawlers,
# link checkers, feed fetchers, HTTP client libraries, preview bots, and uptime
# monitors (GA4 silently excludes the IAB/ABC list; we approximate it in-process).
_BOT_UA_SUBSTRINGS: tuple[str, ...] = (
    "bot",
    "crawler",
    "spider",
    "scraper",
    "headless",
    "scrapy",
    "python-requests",
    "curl/",
    "wget",
    "slurp",
    "phantomjs",
    "pingdom",
    "lighthouse",
    "uptime",
    # expanded IAB-style coverage (search-engine + SEO crawlers)
    "googlebot",
    "bingbot",
    "duckduckbot",
    "baiduspider",
    "yandex",
    "semrushbot",
    "ahrefsbot",
    "mj12bot",
    "dotbot",
    "petalbot",
    "sogou",
    "applebot",
    "screaming frog",
    "xenu",
    "linkcheck",
    # social/preview bots without the literal "bot" substring
    "facebookexternalhit",
    "embedly",
    "quora link preview",
    "twitterbot",
    "linkedinbot",
    "pinterestbot",
    "slackbot",
    "telegrambot",
    "whatsapp",
    # generic HTTP client libraries used by scrapers
    "apache-httpclient",
    "go-http-client",
    "okhttp",
    "java/",
    "libwww",
    "urllib",
    "node-fetch",
    "python-httpx",
    "postman",
    "insomnia",
    # browser automation frameworks
    "selenium",
    "webdriver",
    "puppeteer",
    "playwright",
    "renderer",
    # uptime/synthetics monitors
    "site24x7",
    "statuscake",
    "uptimerobot",
    "newrelicpinger",
    "datadog",
    "checkhost",
    "internetseer",
    "freshping",
)

# Session duration columns used to convert absolute event counts into
# events-per-minute ratios (ratio thresholds catch low-volume scrapers that the
# absolute >=500-event count misses).
_SESSION_DURATION_TOKENS: tuple[str, ...] = (
    "session_duration_sec",
    "session_duration",
    "duration_sec",
    "session_length_sec",
    "session_time_sec",
    "dwell_time_sec",
    "dwell_seconds",
)

# Superhuman interaction rate default: 300 events/minute == 5 events/second.
_DEFAULT_BOT_EVENTS_PER_MIN_THRESHOLD = 300.0

# SRM significance threshold: a documented parameter (default p < 0.001, the
# Kohavi-style convention). Not a universal constant — Statsig shades an SRM
# warning below p < 0.01 depending on severity (L10 F5). Override per dataset
# via profile.metadata["srm_p_threshold"].
_DEFAULT_SRM_P_THRESHOLD = 0.001

# Fabijan et al. (KDD'19, "Diagnosing Sample Ratio Mismatch in Online
# Controlled Experiments") catalogue 25 SRM root causes across four experiment
# stages; this stage list drives the diagnosis block appended to ECM-FIND-01.
_SRM_ROOT_CAUSE_STAGES: tuple[tuple[str, str], ...] = (
    ("assignment", "hashing/bucketing bugs, unequal or mis-ramped allocation, sticky or duplicated assignment"),
    ("execution", "redirects, broken experiment payloads, arm-specific errors or crashes"),
    ("log-processing", "lossy joins, asymmetric filtering or bot classification, dedup differences"),
    ("triggering", "wrong trigger population, self-selection, partial exposure"),
)

_PRE_EXPERIMENT_COVARIATE_TOKENS: tuple[str, ...] = (
    "pre_exp",
    "pre_experiment",
    "pre_period",
    "pre_treatment",
    "pre_exp_gmv_30d",
    "pre_exp_spend_28d",
    "pre_exp_spend_cuped",
    "baseline_gmv",
    "baseline_spend",
    "prior_period_spend",
)

# BG/NBD (Fader/Hardie/Lee 2005) input contract: repeat-transaction frequency x,
# recency (days since last purchase), and customer age T (days since first purchase).
# Line-item-grain spellings (L10 F6) are matched too so the grain warning can
# fire: a frequency column keyed to line items rather than distinct ORDERS.
_BGNBD_FREQUENCY_TOKENS: tuple[str, ...] = (
    "purchase_frequency_12m",
    "purchase_frequency",
    "frequency_orders",
    "repeat_order_count",
    "repeat_purchase_count",
    "purchase_count_12m",
    "line_item_frequency",
    "line_item_count",
    "line_items_per_order",
    "basket_size",
    "items_per_order",
)
# Columns whose names mark the frequency measure as line-item-grain: BG/NBD
# frequency must count distinct ORDERS per customer (L10 F6).
_BGNBD_LINE_ITEM_FREQ_TOKENS: tuple[str, ...] = (
    "line_item",
    "line_items",
    "lineitem",
    "basket_size",
    "items_per_order",
    "item_count",
    "line_count",
    "units_per_transaction",
)
_BGNBD_RECENCY_TOKENS: tuple[str, ...] = (
    "recency_days",
    "recency_day",
    "days_since_last_purchase",
    "days_since_last_order",
)
_BGNBD_OBSERVATION_TOKENS: tuple[str, ...] = (
    "t_observation_days",
    "t_observation",
    "observation_days",
    "observation_window_days",
    "customer_age_days",
    "customer_tenure_days",
)
# Gamma-Gamma monetary model input: average spend per repeat transaction.
_BGNBD_AVG_ORDER_VALUE_TOKENS: tuple[str, ...] = (
    "avg_order_value_usd",
    "avg_order_value",
    "average_order_value",
    "aov_usd",
)
# Total spend columns (divided by repeat frequency x to obtain mean spend m_bar).
_BGNBD_TOTAL_MONETARY_TOKENS: tuple[str, ...] = (
    "monetary_spend_12m",
    "monetary_total_usd",
    "monetary_value",
)

_ENTITY_ID_TOKENS: tuple[str, ...] = (
    "customer_id",
    "customer_unique_id",
    "customerid",
    "user_id",
    "fullvisitorid",
    "subscriber_id",
    "loyalty_member_id",
    "seller_id",
    "user_cookie_id",
    "buyer_id",
    "shopper_id",
    "visitor_id",
    "member_id",
    "client_id",
)

# Round-5 real-data fix (low-count missingness): fields a commerce analysis
# cannot proceed without — entity keys, order keys, monetary/value columns
# (including telco-style `*Charges`), order status, and purchase/approval
# timestamps. Gaps in these columns are reported at ANY missing ratio (the
# CORE 20% wholesale-loss screen stays the authority above 20%).
# Post-checkout leakage columns and delivery-confirmation dates are excluded:
# the former are legitimately null pre-outcome, the latter are covered by the
# dedicated missing-delivery-date finding (ECM-FIND-16).
_MANDATORY_MISSING_SCAN_TOKENS: tuple[str, ...] = (
    *_ENTITY_ID_TOKENS,
    *_ORDER_KEY_TOKENS,
    "payment_value",
    "unit_price",
    "price",
    "quantity",
    "qty",
    "sales",
    "profit",
    "revenue",
    "amount",
    "net_amount",
    "gross",
    "spend",
    "gmv",
    "basket_value",
    "order_amount",
    "order_value",
    "purchase_amount",
    "freight_value",
    "charges",
    "total_charges",
    "monthly_charges",
    "order_status",
    "fulfillment_status",
    "checkout_status",
    "transaction_status",
    "order_purchase_timestamp",
    "order_date",
    "purchase_date",
    "order_approved_at",
)

_TEMPORAL_TOKENS: tuple[str, ...] = (
    "order_date",
    "invoicedate",
    "first_order_date",
    "purchase_date",
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "t_dat",
    "event_timestamp",
    "session_start",
    "timestamp",
    "created_at",
    "days_since_prior_order",
)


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
        cleaned = (
            s.replace(",", "")
            .replace("$", "")
            .replace("€", "")
            .replace("£", "")
            .replace("₹", "")
            .replace("¥", "")
            .replace("₩", "")
            .replace("₺", "")
        )
        cleaned = cleaned.replace("R$", "").replace("r$", "")
        cleaned = re.sub(r"(?i)\b(usd|eur|gbp|inr|brl|jpy|cad|aud)\b", "", cleaned).replace("%", "").strip()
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


def _parse_iso_datetime(val: Any) -> datetime | None:
    """Parse an ISO date or timestamp string into a naive datetime for day-delta calculation."""
    if val is None or not isinstance(val, str):
        return None
    s = val.strip()
    if not s or s.lower() in _NULL_STRINGS:
        return None
    s_clean = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s_clean)
        return dt.replace(tzinfo=None)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d"):
            try:
                return datetime.strptime(s[:19], fmt)
            except ValueError:
                continue
    return None


# ---------------------------------------------------------------------------
# Pure-Python special functions (stdlib `math` only, no scipy).
# ---------------------------------------------------------------------------


def _lower_gamma_series(a: float, x: float, itmax: int = 300, eps: float = 3e-12) -> float:
    """Regularized lower incomplete gamma P(a, x) via the power series (x < a + 1)."""
    ap = a
    summ = 1.0 / a
    delt = summ
    for _ in range(itmax):
        ap += 1.0
        delt *= x / ap
        summ += delt
        if abs(delt) < abs(summ) * eps:
            break
    return summ * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _upper_gamma_cont_frac(a: float, x: float, itmax: int = 300, eps: float = 3e-12) -> float:
    """Regularized upper incomplete gamma Q(a, x) via the modified Lentz continued fraction (x >= a + 1)."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, itmax + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delt = d * c
        h *= delt
        if abs(delt - 1.0) < eps:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a)."""
    if a <= 0:
        return 1.0
    if x <= 0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _lower_gamma_series(a, x)
    return _upper_gamma_cont_frac(a, x)


def _chi2_sf(x: float, df: int) -> float:
    """Exact chi-square survival function P(X > x) for any integer df >= 1.

    For df == 1 this is mathematically identical to erfc(sqrt(x / 2)); for any
    other df it uses the regularized incomplete gamma (series + continued
    fraction), replacing the previous hard-coded k > 2 placeholder.
    """
    if df < 1:
        return 1.0
    if x <= 0:
        return 1.0
    return max(0.0, min(1.0, _gamma_q(df / 2.0, x / 2.0)))


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation of two equal-length lists; None when degenerate."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((xv - mean_x) * (yv - mean_y) for xv, yv in zip(xs, ys))
    var_x = sum((xv - mean_x) ** 2 for xv in xs)
    var_y = sum((yv - mean_y) ** 2 for yv in ys)
    if var_x <= 0.0 or var_y <= 0.0:
        return None
    denom = math.sqrt(var_x * var_y)
    if denom <= 0.0:
        return None
    return cov / denom


def _cov_var(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Sample covariance Cov(x, y) and variance Var(x) (population normalization)."""
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((xv - mean_x) * (yv - mean_y) for xv, yv in zip(xs, ys)) / n
    var_x = sum((xv - mean_x) ** 2 for xv in xs) / n
    return cov, var_x


def _compute_srm_chi2(
    observed_counts: dict[str, int],
    expected_allocation: dict[str, float] | None = None,
) -> tuple[float, float, dict[str, float], dict[str, float]] | None:
    """Exact Pearson chi-square SRM test of observed arm counts vs expected allocation.

    Supports ANY arm count k (df = k - 1) and non-equal expected splits.
    `expected_allocation` maps arm -> share (ratios or counts; normalized to 1).
    Returns (chi2, p_value, expected_counts, normalized_ratios) or None if degenerate.
    """
    arms = [arm for arm, cnt in observed_counts.items() if isinstance(cnt, (int, float)) and not isinstance(cnt, bool) and cnt >= 0]
    total = sum(int(observed_counts[arm]) for arm in arms)
    k = len(arms)
    if total <= 0 or k < 2:
        return None

    ratios: dict[str, float] = {}
    if expected_allocation:
        matched = {arm: float(expected_allocation[arm]) for arm in arms if isinstance(expected_allocation.get(arm), (int, float)) and not isinstance(expected_allocation.get(arm), bool) and expected_allocation[arm] > 0}
        if matched and sum(matched.values()) > 0:
            matched_sum = sum(matched.values())
            for arm in arms:
                if arm in matched:
                    ratios[arm] = matched[arm] / matched_sum
            missing = [arm for arm in arms if arm not in ratios]
            if missing:
                # Unspecified arms share the residual allocation equally.
                residual = max(0.0, 1.0 - sum(ratios.values()))
                for arm in missing:
                    ratios[arm] = residual / len(missing)
            ratio_sum = sum(ratios.values())
            if ratio_sum > 0:
                ratios = {arm: r / ratio_sum for arm, r in ratios.items()}
    if not ratios:
        ratios = {arm: 1.0 / k for arm in arms}

    expected_counts = {arm: ratios[arm] * total for arm in arms}
    chi2 = 0.0
    for arm in arms:
        exp_c = expected_counts[arm]
        if exp_c <= 0:
            if int(observed_counts[arm]) > 0:
                return (1e12, 0.0, expected_counts, ratios)
            continue
        chi2 += (int(observed_counts[arm]) - exp_c) ** 2 / exp_c
    p_value = _chi2_sf(chi2, k - 1)
    return (chi2, p_value, expected_counts, ratios)


def _resolve_srm_p_threshold(metadata: dict[str, Any]) -> float:
    """SRM significance threshold: default 0.001, metadata-overridable.

    Exposed as a documented parameter (``srm_p_threshold``) because the
    threshold is a convention, not a universal constant: Statsig shades an SRM
    warning below p < 0.01 depending on severity (L10 F5).
    """
    raw = metadata.get("srm_p_threshold")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and 0.0 < float(raw) < 1.0:
        return float(raw)
    return _DEFAULT_SRM_P_THRESHOLD


def _srm_severity_bucket(observed: dict[str, int], expected: dict[str, float]) -> str:
    """Ratio-severity bucket (Fabijan et al. rule of thumb #1: an extreme
    ratio means most users in one arm are affected).

    Buckets are the worst arm's relative deviation |observed/expected - 1|:
    minor <= 5%, moderate 5-20%, severe > 20% (an arm expected to be empty
    that is populated, or vice versa, is severe by definition).
    """
    worst = 0.0
    for arm, obs in observed.items():
        exp = expected.get(arm)
        if exp is None or exp <= 0:
            return "severe"
        worst = max(worst, abs(obs / exp - 1.0))
    if worst > 0.20:
        return "severe"
    if worst > 0.05:
        return "moderate"
    return "minor"


def _srm_root_cause_taxonomy_block(severity_bucket: str) -> str:
    """SRM root-cause taxonomy block for ECM-FIND-01 (Fabijan et al., KDD'19).

    Severity bucket + the 25-cause stage list (assignment / execution /
    log-processing / triggering) + the note that SRM can itself be a treatment
    effect (telemetry/latency) + the A/A-test instrumentation check.
    """
    stages_txt = "; ".join(f"{stage} - {causes}" for stage, causes in _SRM_ROOT_CAUSE_STAGES)
    return (
        f"SRM root-cause diagnosis (ratio severity bucket: {severity_bucket}; ~6% of experiments at Microsoft "
        f"exhibit SRM - Fabijan et al., KDD 2019, catalogue 25 root causes across four experiment stages): {stages_txt}. "
        "Diagnose stage-by-stage and across experiments - frequent SRMs point to a systemic pipeline issue. NOTE: the "
        "SRM can itself be a treatment effect (telemetry/latency: e.g. a faster treatment experience logs more "
        "events) - do not assume breakage until this is checked, and use periodic A/A tests as the fastest "
        "instrumentation check (an A/A that shows significant effects means broken instrumentation or randomization)."
    )


# ---------------------------------------------------------------------------
# Pure-Python BG/NBD + Gamma-Gamma machinery (Fader/Hardie/Lee 2005; Fader &
# Hardie gamma-gamma note; lifetimes-library conventions).
# ---------------------------------------------------------------------------


def _ternary_minimize(fn: Any, lo: float, hi: float, iters: int = 48) -> float:
    """Ternary search for the minimum of a unimodal 1-D function on [lo, hi]."""
    for _ in range(iters):
        if hi - lo < 1e-9:
            break
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if fn(m1) <= fn(m2):
            hi = m2
        else:
            lo = m1
    return (lo + hi) / 2.0


def _fit_by_log_coordinate_descent(
    nll_fn: Any,
    bounds: list[tuple[float, float]],
    starts: list[list[float]],
    cycles: int = 7,
) -> tuple[list[float], float]:
    """Multi-start bounded cyclic coordinate descent on log-parameters (real MLE optimization).

    Each cycle runs a ternary search per coordinate; search windows shrink
    geometrically so later cycles refine locally instead of re-scanning the
    whole (log-scale) box.
    """
    best_theta: list[float] | None = None
    best_nll = float("inf")
    for start in starts:
        theta = [
            min(max(math.log(max(s, 1e-12)), b[0]), b[1]) for s, b in zip(start, bounds)
        ]
        spans = [(b[1] - b[0]) for b in bounds]
        for _ in range(cycles):
            for j in range(len(theta)):
                lo_c = max(bounds[j][0], theta[j] - spans[j])
                hi_c = min(bounds[j][1], theta[j] + spans[j])
                if hi_c <= lo_c:
                    continue

                def coord_eval(v: float, j: int = j, theta: list[float] = theta) -> float:
                    cand = list(theta)
                    cand[j] = v
                    return nll_fn(cand)

                theta[j] = _ternary_minimize(coord_eval, lo_c, hi_c)
            spans = [s * 0.3 for s in spans]
            if max(spans) < 1e-7:
                break
        nll = nll_fn(theta)
        if nll < best_nll:
            best_nll = nll
            best_theta = list(theta)
    return [math.exp(t) for t in (best_theta or [])], best_nll


_BGNBD_BOUNDS: list[tuple[float, float]] = [
    (math.log(1e-3), math.log(1e3)),  # r
    (math.log(1e-2), math.log(1e7)),  # alpha
    # a > 1 keeps the closed-form conditional expectation finite (a -> 1 has a
    # removable pole that is numerically catastrophic in pure Python).
    (math.log(1.05), math.log(50.0)),  # a
    (math.log(1e-3), math.log(1e3)),  # b
]

_BGNBD_STARTS: list[list[float]] = [
    [1.0, 1.0, 1.2, 1.0],
    [0.5, 50.0, 2.0, 3.0],
    [3.0, 200.0, 1.5, 10.0],
]


def _bgnbd_nll(theta: list[float], data: list[tuple[float, float, float]]) -> float:
    """Negative log-likelihood of the BG/NBD model (Fader/Hardie/Lee 2005, eq. 7)."""
    r, alpha, a, b = (math.exp(t) for t in theta)
    total_ll = 0.0
    for x, tx, T in data:
        a1 = math.lgamma(r + x) - math.lgamma(r) + r * math.log(alpha)
        a2 = (
            math.lgamma(a + b)
            + math.lgamma(b + x)
            - math.lgamma(b)
            - math.lgamma(a + b + x)
        )
        a3 = -(r + x) * math.log(alpha + T)
        if x > 0:
            a4 = math.log(a) - math.log(b + x - 1.0) - (r + x) * math.log(alpha + tx)
            m = max(a3, a4)
            ll = a1 + a2 + m + math.log(math.exp(a3 - m) + math.exp(a4 - m))
        else:
            ll = a1 + a2 + a3
        total_ll += ll
    return -total_ll


def _bgnbd_p_alive(r: float, alpha: float, a: float, b: float, x: float, tx: float, T: float) -> float:
    """Conditional P(alive) for a BG/NBD customer (Fader/Hardie/Lee 2005, eq. 10)."""
    if x <= 0:
        return 1.0
    ratio = (a / (b + x - 1.0)) * ((alpha + T) / (alpha + tx)) ** (r + x)
    return 1.0 / (1.0 + ratio)


def _hyp2f1_series(A: float, B: float, C: float, z: float, max_terms: int = 400, tol: float = 1e-12) -> float:
    """Gaussian hypergeometric 2F1 via its power series (|z| < 1; here z = t/(alpha+T+t) < 1)."""
    if z <= 0.0:
        return 1.0
    if z >= 1.0:
        z = 0.999999
    term = 1.0
    total = 1.0
    for n in range(max_terms):
        term *= (A + n) * (B + n) * z / ((C + n) * (n + 1.0))
        total += term
        if abs(term) <= tol * abs(total):
            break
    return total


def _bgnbd_conditional_expected_transactions(
    r: float, alpha: float, a: float, b: float, x: float, tx: float, T: float, t: float
) -> float:
    """E[X(t) | x, t_x, T] conditional expected purchases over the next t time units."""
    z = t / (alpha + T + t)
    hyp = _hyp2f1_series(r + x, b + x, a + b + x - 1.0, z)
    base = ((alpha + T) / (alpha + T + t)) ** (r + x)
    val = (a + b + x - 1.0) / (a - 1.0) * (1.0 - base * hyp)
    return max(0.0, val)


_GG_BOUNDS: list[tuple[float, float]] = [
    (math.log(1e-2), math.log(1e3)),  # p
    (math.log(1.05), math.log(1e3)),  # q  (q > 1 keeps the population mean finite)
    (math.log(1e-3), math.log(1e7)),  # v (gamma scale)
]

_GG_STARTS: list[list[float]] = [
    [1.0, 1.0, 1.0],
    [2.0, 2.0, 50.0],
    [6.0, 4.0, 15.0],
]


def _gg_nll(theta: list[float], data: list[tuple[float, float]]) -> float:
    """Negative log-likelihood of the Gamma-Gamma spend model on (frequency x, mean spend m)."""
    p, q, v = (math.exp(t) for t in theta)
    total_ll = 0.0
    for x, m in data:
        px = p * x
        ll = (
            math.lgamma(px + q)
            - math.lgamma(px)
            - math.lgamma(q)
            + q * math.log(v)
            + (px - 1.0) * math.log(m)
            + px * math.log(x)
            - (px + q) * math.log(x * m + v)
        )
        total_ll += ll
    return -total_ll


def _gg_expected_spend(p: float, q: float, v: float, x: float, m: float) -> float:
    """Gamma-Gamma conditional expected average spend per transaction (empirical-Bayes shrinkage)."""
    w = (p * x) / (p * x + q - 1.0)
    population_mean = v * p / (q - 1.0)
    return w * m + (1.0 - w) * population_mean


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


class EcommerceHarness(BaseIndustryHarness):
    """Domain-specific harness for E-Commerce, Retail, Customer Lifecycle & A/B Experimentation."""

    industry = IndustryType.ECOMMERCE

    def detect_affinity(self, profile: DatasetProfile) -> float:
        """Compute e-commerce affinity score in [0.0, 1.0] based on schema keywords and semantics."""
        if not profile.columns and not profile.dataset_name:
            return 0.0

        col_names_lower = [c.name.lower() for c in profile.columns]

        has_other_domain_signature = any(
            any(
                k in c
                for k in (
                    "gl_account",
                    "debit_amount",
                    "trial_balance",
                    "belnr",
                    "dmbtr",
                    "shkzg",
                    "fico",
                    "days_past_due",
                    "dpd",
                    "sk_id_curr",
                    "amt_credit",
                    "patient_id",
                    "subject_id",
                    "hadm_id",
                    "icd10",
                    "heart_rate",
                    "on_hand_inventory",
                    "safety_stock",
                    "oee",
                    "time_in_cycles",
                    "compa_ratio",
                    "employee_id",
                    "employeenumber",
                )
            )
            for c in col_names_lower
        )

        raw_score = 0.0
        ds_tokens = _tokenize_identifier(profile.dataset_name)
        for kw, weight in ECOMMERCE_AFFINITY_KEYWORDS.items():
            if kw in ds_tokens or (len(kw) >= 4 and kw in profile.dataset_name.lower()):
                raw_score += 0.10 * weight

        strong_ecommerce_tokens = set(ECOMMERCE_AFFINITY_KEYWORDS.keys()) - {"order", "product", "frequency", "monetary", "control", "department"}

        matched_col_count = 0
        strong_hits = 0

        for col in profile.columns:
            col_lower = col.name.lower()
            col_tokens = _tokenize_identifier(col.name)
            best_weight = 0.0
            best_kw = ""
            for kw, weight in ECOMMERCE_AFFINITY_KEYWORDS.items():
                if kw in col_tokens or (len(kw) >= 4 and kw in col_lower):
                    if weight > best_weight:
                        best_weight = weight
                        best_kw = kw

            if best_weight > 0.0:
                matched_col_count += 1
                raw_score += 0.18 * best_weight
                if best_kw in strong_ecommerce_tokens:
                    strong_hits += 1

        if strong_hits >= 2:
            raw_score += 0.24
        if strong_hits >= 4:
            raw_score += 0.18

        if has_other_domain_signature and strong_hits <= 1:
            raw_score *= 0.25

        return round(min(1.0, max(0.0, raw_score)), 4)

    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        """Classify into customer_retention_clv_and_rfm, merchandising_basket_and_conversion_funnel, or experimentation_ab_testing_and_promotions."""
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
            return "customer_retention_clv_and_rfm"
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
        """Return 6+ high-impact e-commerce analysis angles prioritized for the sub-domain."""
        angles: list[AnalysisAngle] = []
        for base_angle in ECOMMERCE_ANALYSIS_ANGLES:
            priority = base_angle.priority
            if sub_domain == "merchandising_basket_and_conversion_funnel":
                if base_angle.angle_id in ("ECM-ANG-03", "ECM-ANG-04", "ECM-ANG-05"):
                    priority = 1
                elif base_angle.angle_id == "ECM-ANG-01":
                    priority = 2
            elif sub_domain == "experimentation_ab_testing_and_promotions":
                if base_angle.angle_id in ("ECM-ANG-06", "ECM-ANG-03", "ECM-ANG-05"):
                    priority = 1
                elif base_angle.angle_id in ("ECM-ANG-01", "ECM-ANG-02"):
                    priority = 2
            angles.append(base_angle.model_copy(update={"priority": priority}))

        return sorted(angles, key=lambda a: (a.priority, a.angle_id))

    def get_quality_gates(self, sub_domain: str) -> list[QualityGate]:
        """Return mandatory e-commerce quality gates."""
        return list(ECOMMERCE_QUALITY_GATES)

    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        """Evaluate all 6 automated e-commerce quality gates against DatasetProfile and sample_rows."""
        results: list[GateCheckResult] = []

        # Gate 1: Post-Checkout Refund & Fulfillment Target Leakage Gate (ECM-GATE-01)
        leaked_cols = [col.name for col in profile.columns if _matches_any_token(col.name, _LEAKAGE_TOKENS)]
        if leaked_cols:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-01",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"Detected post-checkout refund/return/fulfillment leakage columns: {leaked_cols}. "
                        "Drop these fields when modeling conversion propensity or cart abandonment."
                    ),
                    affected_columns=leaked_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-01",
                    passed=True,
                    severity="blocker",
                    details="No post-checkout refund, return, cancellation, or actual delivery leakage columns detected.",
                    affected_columns=[],
                )
            )

        # Gate 2: Positive Order Price, Quantity & GMV Integrity Gate (ECM-GATE-02)
        bad_price_qty_cols: list[str] = []
        price_qty_issues: list[str] = []
        for col in profile.columns:
            if col.name in leaked_cols:
                continue
            if _matches_any_token(col.name, _PRICE_QUANTITY_TOKENS):
                nums = _extract_numeric_values(col, sample_rows)
                is_qty_or_unit_price = any(k in col.name.lower() for k in ("price", "quantity", "qty"))
                bad_vals = [v for v in nums if (v <= 0 if is_qty_or_unit_price else v < 0)]
                if bad_vals:
                    bad_price_qty_cols.append(col.name)
                    price_qty_issues.append(f"{col.name} (min={min(bad_vals)})")

        if bad_price_qty_cols:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-02",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"Non-positive price, quantity, or GMV values detected: {', '.join(price_qty_issues)}. "
                        "Isolate credit-memo/return adjustments and zero-price promos before computing AOV or basket GMV."
                    ),
                    affected_columns=bad_price_qty_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-02",
                    passed=True,
                    severity="blocker",
                    details="All inspected item prices, quantities, and order GMV values are positive.",
                    affected_columns=[],
                )
            )

        # Gate 3: A/B Experiment Sample Ratio Mismatch (SRM) & Imbalance Gate (ECM-GATE-03)
        variant_cols = [col for col in profile.columns if _is_variant_column(col)]
        srm_failed = False
        srm_details = "No A/B experiment variant Sample Ratio Mismatch (SRM) detected."
        srm_affected: list[str] = []
        # Documented SRM significance threshold (default 0.001; Statsig warns
        # below 0.01 depending on severity) — metadata-overridable (L10 F5).
        srm_threshold = _resolve_srm_p_threshold(profile.metadata)

        # SRM metadata contract (E2): full-population arm totals + expected allocation.
        # Industry practice computes SRM on complete assignment counts (Microsoft ExP,
        # Kohavi's SRM checker, Amplitude), not on small sample rows.
        meta_arm_counts = profile.metadata.get("arm_counts")
        if isinstance(meta_arm_counts, dict):
            parsed_arm_counts = {
                str(arm).strip().lower(): cnt
                for arm, cnt in meta_arm_counts.items()
                if isinstance(cnt, (int, float)) and not isinstance(cnt, bool) and cnt >= 0
            }
            srm_fit = _compute_srm_chi2(parsed_arm_counts, profile.metadata.get("expected_allocation"))
            if srm_fit is not None:
                chi2_meta, p_meta, expected_meta, _ = srm_fit
                if p_meta < srm_threshold:
                    srm_failed = True
                    srm_affected = [c.name for c in variant_cols] or ["variant"]
                    alloc_txt = (
                        " vs expected_allocation "
                        + str({k: round(v, 4) for k, v in (profile.metadata.get("expected_allocation") or {}).items()})
                        if profile.metadata.get("expected_allocation")
                        else " vs expected equal split"
                    )
                    srm_details = (
                        f"Full-population multi-arm SRM from metadata arm_counts {parsed_arm_counts}{alloc_txt}: "
                        f"Pearson chi2={chi2_meta:.2f} (df={len(parsed_arm_counts) - 1}), exact p={p_meta:.3g} "
                        f"< srm_p_threshold {srm_threshold:g}. "
                        "Halt all uplift claims until the assignment/bucketing pipeline is fixed."
                    )

        if not srm_failed:
            meta_srm_p = profile.metadata.get("srm_p_value")
            if isinstance(meta_srm_p, (int, float)) and float(meta_srm_p) < srm_threshold:
                srm_failed = True
                srm_affected = [c.name for c in variant_cols] or ["variant"]
                srm_details = (
                    f"Severe Sample Ratio Mismatch (SRM) in metadata (srm_p_value={float(meta_srm_p):.6f} "
                    f"< srm_p_threshold {srm_threshold:g})."
                )

        if not srm_failed and sample_rows and variant_cols:
            meta_expected_alloc = profile.metadata.get("expected_allocation")
            for vcol in variant_cols:
                vals = [
                    str(r.get(vcol.name)).strip().lower()
                    for r in sample_rows
                    if r.get(vcol.name) is not None and str(r.get(vcol.name)).strip().lower() not in _NULL_STRINGS
                ]
                if len(vals) >= 6:
                    counts: dict[str, int] = {}
                    for v in vals:
                        counts[v] = counts.get(v, 0) + 1
                    if len(counts) >= 2:
                        srm_fit_rows = _compute_srm_chi2(counts, meta_expected_alloc if isinstance(meta_expected_alloc, dict) else None)
                        if srm_fit_rows is not None:
                            chi2, p_val, expected_v, _ = srm_fit_rows
                            min_share = min(counts.values()) / len(vals)
                            max_share = max(counts.values()) / len(vals)
                            # L10 F5: the <20%/>80% row-share shortcut is an
                            # INVENTED heuristic — rows are not randomization
                            # units (heavy users mislead). It is kept only as a
                            # labeled ADVISORY screening trigger; the arm_counts
                            # metadata path above is the authoritative test.
                            if min_share < 0.20 or max_share > 0.80 or p_val < srm_threshold:
                                srm_failed = True
                                srm_affected.append(vcol.name)
                                share_skew_only = (min_share < 0.20 or max_share > 0.80) and p_val >= srm_threshold
                                trigger_txt = (
                                    f"invented row-share skew heuristic (<20%/>80% of sample rows in one arm; "
                                    f"observed minority share={min_share:.1%})"
                                    if share_skew_only
                                    else f"exact chi-square p={p_val:.4g} < srm_p_threshold {srm_threshold:g}"
                                )
                                srm_details = (
                                    f"Sample Ratio Mismatch (SRM) warning on '{vcol.name}' ({trigger_txt}): observed "
                                    f"arm counts {counts} (expected {dict((k, round(v, 1)) for k, v in expected_v.items())}, "
                                    f"chi2={chi2:.2f}). ADVISORY / LOW CONFIDENCE: rows are not randomization units - "
                                    "heavy users or a biased row sample can create a false or masked SRM, so treat this "
                                    "row-level read as a screening signal only. Pass full-population `arm_counts` "
                                    "({arm: assigned_users}) plus optional `expected_allocation` metadata for the "
                                    "authoritative assignment-level chi-square."
                                )

        results.append(
            GateCheckResult(
                gate_id="ECM-GATE-03",
                passed=not srm_failed,
                severity="blocker",
                details=srm_details,
                affected_columns=srm_affected,
            )
        )

        # Gate 4: Cancelled/Returned Order GMV Inflation & Funnel Invariant Gate (ECM-GATE-04)
        status_cols = [col for col in profile.columns if _matches_any_token(col.name, _ORDER_STATUS_TOKENS)]
        gmv_inflation_cols: list[str] = []
        gmv_inflation_notes: list[str] = []

        # Round-5 real-data fix: Olist's `unavailable` status (seller never
        # shipped) is a dead order that previously passed this gate — 609
        # never-shipped Olist orders escaped detection.
        invalid_statuses = {"cancelled", "canceled", "unavailable", "returned", "refunded", "voided", "failed"}
        for scol in status_cols:
            raw_statuses = [str(v).strip().lower() for v in (scol.sample_values or []) if v is not None]
            if sample_rows:
                raw_statuses.extend(
                    str(r.get(scol.name)).strip().lower() for r in sample_rows if r.get(scol.name) is not None
                )
            matched_bad_status = sorted({s for s in raw_statuses if s in invalid_statuses})
            if matched_bad_status:
                gmv_inflation_cols.append(scol.name)
                gmv_inflation_notes.append(f"{scol.name} contains {matched_bad_status} orders")

        if sample_rows:
            for row in sample_rows:
                views = _parse_dirty_number(
                    row.get("page_views") if "page_views" in row else (row.get("pdp_views") if "pdp_views" in row else row.get("views"))
                )
                carts = _parse_dirty_number(
                    row.get("add_to_carts")
                    if "add_to_carts" in row
                    else (row.get("add_to_cart_count") if "add_to_cart_count" in row else row.get("cart_adds"))
                )
                purchases = _parse_dirty_number(
                    row.get("purchases")
                    if "purchases" in row
                    else (row.get("order_completed") if "order_completed" in row else row.get("orders"))
                )
                if views is not None and carts is not None and carts > views:
                    gmv_inflation_cols.append("add_to_carts")
                    gmv_inflation_notes.append(f"funnel inversion add_to_carts ({carts}) > page_views ({views})")
                    break
                if carts is not None and purchases is not None and purchases > carts:
                    gmv_inflation_cols.append("purchases")
                    gmv_inflation_notes.append(f"funnel inversion purchases ({purchases}) > add_to_carts ({carts})")
                    break

        if gmv_inflation_cols:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-04",
                    passed=False,
                    severity="warning",
                    details=(
                        f"GMV inflation or funnel invariant issue detected: {'; '.join(gmv_inflation_notes)}. "
                        "Filter out cancelled/returned orders before aggregating Net GMV and AOV."
                    ),
                    affected_columns=list(dict.fromkeys(gmv_inflation_cols)),
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-04",
                    passed=True,
                    severity="warning",
                    details="No un-filtered cancelled/returned order statuses or funnel stage inversions detected.",
                    affected_columns=[],
                )
            )

        # Gate 5: Bot Traffic, Scraper & Extreme Session Velocity Gate (ECM-GATE-05)
        bot_cols: list[str] = []
        bot_notes: list[str] = []
        duration_col = next(
            (c.name for c in profile.columns if _matches_any_token(c.name, _SESSION_DURATION_TOKENS)),
            None,
        )
        velocity_per_min_threshold = _DEFAULT_BOT_EVENTS_PER_MIN_THRESHOLD
        meta_velocity_threshold = profile.metadata.get("bot_velocity_per_min_threshold")
        if isinstance(meta_velocity_threshold, (int, float)) and not isinstance(meta_velocity_threshold, bool) and meta_velocity_threshold > 0:
            velocity_per_min_threshold = float(meta_velocity_threshold)
        for col in profile.columns:
            if _matches_any_token(col.name, _BOT_AND_VELOCITY_TOKENS):
                col_lower = col.name.lower()
                nums = _extract_numeric_values(col, sample_rows)
                if any(k in col_lower for k in ("is_bot", "bot_flag", "test_account", "internal_qa")):
                    if any(v > 0 for v in nums) or any(
                        str(v).lower() in ("true", "1", "bot") for v in (col.sample_values or [])
                    ):
                        bot_cols.append(col.name)
                        bot_notes.append(f"{col.name} has active bot/test flags")
                elif any(k in col_lower for k in ("session_events", "events_per_min", "page_views", "totals_pageviews")):
                    if any(v >= 500 for v in nums):
                        bot_cols.append(col.name)
                        bot_notes.append(f"{col.name} has extreme scraper velocity (max={max(nums)})")
                    # E4 bot-filtering 2.0: events-per-minute ratio using session duration.
                    # A session with 400 events in 30 seconds (800 events/min = 13.3/sec)
                    # is superhuman and slips past the absolute >=500-event threshold.
                    if duration_col and sample_rows:
                        row_rates: list[float] = []
                        for r in sample_rows:
                            ev = _parse_dirty_number(r.get(col.name))
                            dur = _parse_dirty_number(r.get(duration_col))
                            if ev is not None and dur is not None and ev > 0 and dur > 0:
                                row_rates.append(ev / (dur / 60.0))
                        if row_rates and max(row_rates) > velocity_per_min_threshold:
                            bot_cols.append(col.name)
                            if duration_col not in bot_cols:
                                bot_cols.append(duration_col)
                            bot_notes.append(
                                f"superhuman session velocity: {col.name} reaches {max(row_rates):.0f} events/min "
                                f"(threshold {velocity_per_min_threshold:.0f}/min = "
                                f"{velocity_per_min_threshold / 60.0:.1f}/sec) on rows with '{duration_col}'"
                            )
                elif any(k in col_lower for k in ("user_agent", "ua_string", "http_user_agent")):
                    ua_raw = [str(v) for v in (col.sample_values or []) if v is not None]
                    if sample_rows:
                        ua_raw.extend(
                            str(r.get(col.name)) for r in sample_rows if r.get(col.name) is not None
                        )
                    bot_uas = sorted(
                        {u[:70] for u in ua_raw if any(b in u.lower() for b in _BOT_UA_SUBSTRINGS)}
                    )
                    if bot_uas:
                        bot_cols.append(col.name)
                        bot_notes.append(
                            f"{col.name} contains bot/crawler user-agents (e.g., {bot_uas[0]})"
                        )

        if bot_cols:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-05",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Automated bot/scraper traffic or QA test sessions detected: {'; '.join(bot_notes)}. "
                        "Exclude flagged bot sessions before computing funnel denominators - but filter ONLY by "
                        "pre-exposure signals (user-agent/IP at first exposure) and NEVER drop sessions by "
                        "in-experiment engagement: behaviour-based bot filtering caused the MSN carousel SRM and "
                        "flipped the ship decision. Compare per-arm bot rates before and after any filtering."
                    ),
                    affected_columns=list(dict.fromkeys(bot_cols)),
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-05",
                    passed=True,
                    severity="warning",
                    details="No active bot/scraper flags or extreme session velocity outliers detected.",
                    affected_columns=[],
                )
            )

        # Gate 6: Customer Entity GroupKFold & Temporal Cutoff Split Gate (ECM-GATE-06)
        entity_cols = [col.name for col in profile.columns if _matches_any_token(col.name, _ENTITY_ID_TOKENS)]
        temporal_cols = [
            col.name
            for col in profile.columns
            if _matches_any_token(col.name, _TEMPORAL_TOKENS)
            or col.dtype == "datetime"
            or "temporal" in col.semantic_tags
        ]
        affected_split_cols = list(dict.fromkeys(entity_cols + temporal_cols))

        if entity_cols or temporal_cols:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-06",
                    passed=True,
                    severity="info",
                    details=(
                        f"Customer and temporal keys {affected_split_cols} identified: enforce observation cutoff T_0 "
                        "for RFM/CLV features and GroupKFold by customer entity ID."
                    ),
                    affected_columns=affected_split_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="ECM-GATE-06",
                    passed=False,
                    severity="info",
                    details="No customer entity ID (`customer_id`, `user_id`) or timestamp column detected for GroupKFold / T_0 split.",
                    affected_columns=[],
                )
            )

        return results

    def _bot_asymmetry_diagnosis(
        self,
        arm_counts: dict[str, int],
        arm_rows: dict[str, list[dict[str, Any]]],
    ) -> str:
        """Detect bot/crawler sessions concentrated in a single experiment arm.

        Asymmetric bot filtering is the documented MSN-style root cause of Sample
        Ratio Mismatch (Microsoft ExP, "Diagnosing Sample Ratio Mismatch in A/B
        Testing"): when bot classification lands predominantly in one arm, the arm
        counts themselves break the 50/50 (or k-way) allocation.
        """
        if len(arm_counts) < 2:
            return ""
        all_rows = [r for rows_list in arm_rows.values() for r in rows_list]
        if not all_rows:
            return ""
        col_names = list(all_rows[0].keys())
        ua_col = next(
            (c for c in col_names if _matches_any_token(c, ("user_agent", "ua_string", "http_user_agent", "crawler_ua"))),
            None,
        )
        flag_col = next(
            (c for c in col_names if _matches_any_token(c, ("is_bot", "bot_flag", "test_account", "internal_qa_user"))),
            None,
        )
        velocity_col = next(
            (c for c in col_names if _matches_any_token(c, ("session_events", "events_per_min", "page_views", "totals_pageviews"))),
            None,
        )
        duration_col = next(
            (c for c in col_names if _matches_any_token(c, _SESSION_DURATION_TOKENS)),
            None,
        )
        if ua_col is None and flag_col is None and velocity_col is None:
            return ""

        def _row_is_bot(r: dict[str, Any]) -> bool:
            if flag_col is not None:
                fv = _parse_dirty_number(r.get(flag_col))
                if fv is not None and fv > 0:
                    return True
                raw_flag = r.get(flag_col)
                if isinstance(raw_flag, str) and raw_flag.strip().lower() in ("true", "bot"):
                    return True
            if ua_col is not None:
                uv = r.get(ua_col)
                if isinstance(uv, str) and any(b in uv.lower() for b in _BOT_UA_SUBSTRINGS):
                    return True
            if velocity_col is not None and duration_col is not None:
                ev = _parse_dirty_number(r.get(velocity_col))
                du = _parse_dirty_number(r.get(duration_col))
                if (
                    ev is not None
                    and du is not None
                    and ev > 0
                    and du > 0
                    and ev / (du / 60.0) > _DEFAULT_BOT_EVENTS_PER_MIN_THRESHOLD
                ):
                    return True
            return False

        arm_bot_counts = {arm: sum(1 for r in rows_list if _row_is_bot(r)) for arm, rows_list in arm_rows.items()}
        total_bots = sum(arm_bot_counts.values())
        if total_bots < 2:
            return ""
        shares = {
            arm: (arm_bot_counts[arm] / arm_counts[arm]) if arm_counts.get(arm) else 0.0
            for arm in arm_counts
        }
        max_arm = max(shares, key=lambda a: shares[a])
        max_share = shares[max_arm]
        min_share = min(shares.values())
        if max_share - min_share < 0.10:
            return ""
        if not (min_share <= 0.001 or max_share >= 3.0 * max(min_share, 0.01)):
            return ""

        # Bot-share chi-square across arms (bots x arm contingency).
        total_n = sum(arm_counts.values())
        chi2_bots = 0.0
        for arm in arm_counts:
            n_arm = arm_counts[arm]
            b_arm = arm_bot_counts.get(arm, 0)
            e_bots = total_bots * n_arm / total_n
            e_humans = n_arm - e_bots
            if e_bots > 0:
                chi2_bots += (b_arm - e_bots) ** 2 / e_bots
                chi2_bots += ((n_arm - b_arm) - e_humans) ** 2 / e_humans
        p_bots = _chi2_sf(chi2_bots, len(arm_counts) - 1)
        bots_in_max = arm_bot_counts.get(max_arm, 0)
        return (
            f"Bot-asymmetry diagnostic: {total_bots} bot/crawler-like session(s) detected, {bots_in_max} of them in arm "
            f"'{max_arm}' (bot share {max_share:.1%} vs {min_share:.1%} elsewhere; bot-share chi2={chi2_bots:.2f}, "
            f"p={p_bots:.3g}). Asymmetric bot filtering is the documented MSN-style root cause of SRM (behaviour-based "
            "bot filtering caused the MSN carousel SRM and flipped the ship decision) - purge bot sessions using ONLY "
            "pre-exposure signals (user-agent/IP at first exposure; Booking.com fixes bot status at first exposure and "
            "disallows later changes) and NEVER drop sessions by in-experiment engagement before re-running the "
            "allocation check; compare per-arm bot rates after any filtering."
        )

    def compute_real_data_findings(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[Any]:
        """Execute quantitative e-commerce & Kaggle competition diagnostics directly on dataset rows."""
        findings: list[Any] = []
        rows = _coalesce_rows(profile, sample_rows)
        if not rows:
            return findings

        col_names = [c.name for c in profile.columns] or list(rows[0].keys())

        # 1. Exact Pearson Chi-Square Sample Ratio Mismatch (SRM) & Experiment Lift Calculation (ECM-FIND-01)
        variant_col = next(
            (c.name for c in profile.columns if _is_variant_column(c)),
            next((c for c in col_names if _matches_any_token(c, _EXPERIMENT_VARIANT_TOKENS)), None),
        )
        # Pre-experiment covariate (CUPED input) and CUPED-adjusted output columns are
        # never valid experiment OUTCOMES (a pre-period measure cannot be the lift metric).
        cuped_covariate_col = next(
            (c for c in col_names if _matches_any_token(c, _PRE_EXPERIMENT_COVARIATE_TOKENS)),
            None,
        )
        _non_outcome_tokens = ("cuped", "cuped_adjusted", "adjusted_gmv")
        outcome_col = next(
            (
                c
                for c in col_names
                if c != cuped_covariate_col
                and not _matches_any_token(c, _non_outcome_tokens)
                and _matches_any_token(
                    c,
                    (
                        "converted",
                        "conversion_rate",
                        "conversion",
                        "order_completed",
                        "revenue",
                        "payment_value",
                        "monetary_gmv",
                        "order_gmv",
                        "purchased_gmv",
                        "order_value",
                        "gmv",
                    ),
                )
            ),
            None,
        )
        if variant_col is not None:
            arm_counts: dict[str, int] = {}
            arm_outcomes: dict[str, list[float]] = {}
            arm_rows: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                raw_arm = r.get(variant_col)
                if raw_arm is None or str(raw_arm).strip().lower() in _NULL_STRINGS:
                    continue
                arm = str(raw_arm).strip().lower()
                arm_counts[arm] = arm_counts.get(arm, 0) + 1
                arm_rows.setdefault(arm, []).append(r)
                if outcome_col is not None:
                    oval = _parse_dirty_number(r.get(outcome_col))
                    if oval is not None:
                        arm_outcomes.setdefault(arm, []).append(oval)

            if len(arm_counts) >= 2:
                meta_expected_alloc = profile.metadata.get("expected_allocation")
                expected_alloc_dict = meta_expected_alloc if isinstance(meta_expected_alloc, dict) else None
                srm_fit_rows = _compute_srm_chi2(arm_counts, expected_alloc_dict)
                chi2, p_val, expected_n_map, _ = srm_fit_rows if srm_fit_rows else (0.0, 1.0, {}, {})
                chi2 = round(chi2, 4)
                p_val = round(p_val, 6)
                total_n = sum(arm_counts.values())
                arm_means = {a: round(statistics.mean(vals), 4) for a, vals in arm_outcomes.items() if vals}

                meta_srm_raw = profile.metadata.get("srm_p_value")
                meta_srm_p = (
                    float(meta_srm_raw)
                    if isinstance(meta_srm_raw, (int, float)) and not isinstance(meta_srm_raw, bool)
                    else None
                )
                srm_threshold = _resolve_srm_p_threshold(profile.metadata)
                meta_srm_active = meta_srm_p is not None and meta_srm_p < srm_threshold

                # Full-population SRM from the arm_counts metadata contract (E2).
                meta_arm_counts_raw = profile.metadata.get("arm_counts")
                full_pop_srm: tuple[float, float, dict[str, float], dict[str, float]] | None = None
                parsed_meta_arms: dict[str, int] = {}
                if isinstance(meta_arm_counts_raw, dict):
                    parsed_meta_arms = {
                        str(arm).strip().lower(): int(cnt)
                        for arm, cnt in meta_arm_counts_raw.items()
                        if isinstance(cnt, (int, float)) and not isinstance(cnt, bool) and cnt >= 0
                    }
                    full_pop_srm = _compute_srm_chi2(parsed_meta_arms, expected_alloc_dict)

                lift_text = ""
                if len(arm_means) >= 2:
                    sorted_arms = sorted(arm_means.keys())
                    base_arm, test_arm = sorted_arms[0], sorted_arms[-1]
                    abs_diff = arm_means[test_arm] - arm_means[base_arm]
                    lift_text = f" Mean '{outcome_col}' by arm={arm_means} (delta={abs_diff:+.4f})."

                is_srm = (
                    p_val < srm_threshold
                    or min(arm_counts.values()) / total_n < 0.20
                    or meta_srm_active
                    or (full_pop_srm is not None and full_pop_srm[1] < srm_threshold)
                )
                expected_txt = (
                    ", ".join(f"{arm}={expected_n_map[arm]:.1f}" for arm in arm_counts) if expected_n_map else "equal"
                )
                interpretation = (
                    f"A/B variant distribution on '{variant_col}': {arm_counts} (expected {expected_txt}; "
                    f"Pearson chi2={chi2:.4f}, df={len(arm_counts) - 1}, exact p_value={p_val:.6g})."
                )
                if full_pop_srm is not None:
                    fp_chi2, fp_p, fp_expected, fp_ratios = full_pop_srm
                    fp_txt = (
                        f" Full-population SRM from metadata arm_counts {parsed_meta_arms} vs expected allocation "
                        f"{{{', '.join(f'{arm}: {fp_ratios[arm]:.4f}' for arm in parsed_meta_arms)}}}: "
                        f"chi2={fp_chi2:.2f} (df={len(parsed_meta_arms) - 1}), exact p={fp_p:.3g}"
                        + (" (< 0.001: SRM confirmed on full-population arm totals)." if fp_p < 0.001 else ".")
                    )
                    interpretation += fp_txt
                if meta_srm_active:
                    interpretation += (
                        f" Full-population SRM chi-square gate from metadata: srm_p_value={meta_srm_p:.3e} "
                        "(sample rows reflect the observed arm allocation skew, e.g., 55/45 instead of 50/50)."
                    )
                if lift_text:
                    interpretation += lift_text

                # Bot-share-by-arm asymmetry check (E4): asymmetric bot filtering is the
                # documented MSN-style SRM root cause (Microsoft ExP "Diagnosing SRM").
                bot_diag_text = self._bot_asymmetry_diagnosis(arm_counts, arm_rows)
                if bot_diag_text:
                    interpretation += " " + bot_diag_text

                # L10 F5: with only row-level arm shares, the evidence is advisory -
                # rows are not randomization units (heavy users mislead). Label it
                # and point to the authoritative arm_counts metadata path.
                has_full_pop_evidence = full_pop_srm is not None or meta_srm_active
                if not has_full_pop_evidence:
                    interpretation += (
                        " Evidence is row-level only: ADVISORY / LOW CONFIDENCE - rows are not randomization units "
                        "(heavy users mislead); pass full-population `arm_counts` ({arm: assigned_users}) plus "
                        "optional `expected_allocation` metadata for the authoritative assignment-level chi-square."
                    )

                # L10 F1/F2: root-cause taxonomy block - severity bucket + the 25
                # Fabijan causes across four stages + the treatment-effect note +
                # the A/A instrumentation check.
                if is_srm:
                    if full_pop_srm is not None:
                        sev_observed = parsed_meta_arms
                        sev_expected = full_pop_srm[2]
                    else:
                        sev_observed = arm_counts
                        sev_expected = expected_n_map
                    interpretation += " " + _srm_root_cause_taxonomy_block(
                        _srm_severity_bucket(sev_observed, sev_expected)
                    )

                # L10 F6/F7 (LinkedIn four-bias taxonomy): when timestamp + arm
                # columns coexist, flag novelty/primacy and trigger-day effects.
                temporal_col_names = {
                    c.name
                    for c in profile.columns
                    if c.dtype == "datetime"
                    or "temporal" in c.semantic_tags
                    or _matches_any_token(c.name, _TEMPORAL_TOKENS)
                }
                if temporal_col_names:
                    interpretation += (
                        " Experiment-bias check (timestamp + arm columns present): novelty/primacy and trigger-day "
                        "effects (LinkedIn taxonomy: design-imposed, self-selection, novelty, trigger-day) can make "
                        "short-run lift drift even when SRM passes - compare first-exposure-day cohorts (week-1 vs "
                        "later lift; Sadeghi et al. 2021 DiD estimator) before extrapolating to steady state."
                    )

                findings.append(
                    _create_domain_finding(
                        finding_id="ECM-FIND-01",
                        title="Pearson Chi-Square Sample Ratio Mismatch (SRM) & Experiment Uplift Test",
                        severity="critical" if is_srm else "insight",
                        metric_name="srm_chi2_statistic",
                        metric_value=round(full_pop_srm[0], 4) if full_pop_srm is not None else chi2,
                        interpretation=interpretation,
                        recommended_action=(
                            "BLOCKER: Sample Ratio Mismatch (SRM) detected! Do not trust uplift estimates; debug "
                            "root causes stage-by-stage (assignment/execution/log-processing/triggering) - "
                            "asymmetric bot filtering is one documented cause - and validate instrumentation with "
                            "an A/A test before re-running the allocation check."
                            if is_srm
                            else "Apply CUPED variance reduction (`Y - theta * (X_pre - mean(X_pre))`) for final causal inference."
                        ),
                        affected_columns=[c for c in (variant_col, outcome_col) if c is not None],
                    )
                )

                # 1b. CUPED Pre-Experiment Covariate Variance Reduction (ECM-FIND-14)
                # theta = Cov(Y, X_pre) / Var(X_pre) estimated pooled across arms
                # (Deng et al., WSDM 2013); variance reduction factor = 1 - rho^2.
                if cuped_covariate_col is not None and outcome_col is not None:
                    cuped_xs: list[float] = []
                    cuped_ys: list[float] = []
                    for arm_key in sorted(arm_counts.keys()):
                        for r in arm_rows.get(arm_key, []):
                            xv = _parse_dirty_number(r.get(cuped_covariate_col))
                            yv = _parse_dirty_number(r.get(outcome_col))
                            if xv is not None and yv is not None:
                                cuped_xs.append(xv)
                                cuped_ys.append(yv)
                    n_pairs = len(cuped_xs)
                    if n_pairs >= 4:
                        cov_xy, var_x = _cov_var(cuped_xs, cuped_ys)
                        mean_x = sum(cuped_xs) / n_pairs
                        mean_y = sum(cuped_ys) / n_pairs
                        var_y = sum((yv - mean_y) ** 2 for yv in cuped_ys) / n_pairs
                        if var_x > 0.0 and var_y > 0.0:
                            theta = cov_xy / var_x
                            rho = cov_xy / math.sqrt(var_x * var_y)
                            variance_reduction_pct = round(rho * rho * 100.0, 1)
                            adjusted_arm_means: dict[str, float] = {}
                            for arm_key, arm_row_list in arm_rows.items():
                                adj_vals = [
                                    yv - theta * (xv - mean_x)
                                    for r in arm_row_list
                                    for xv, yv in (
                                        (_parse_dirty_number(r.get(cuped_covariate_col)), _parse_dirty_number(r.get(outcome_col))),
                                    )
                                    if xv is not None and yv is not None
                                ]
                                if adj_vals:
                                    adjusted_arm_means[arm_key] = round(sum(adj_vals) / len(adj_vals), 4)
                            adj_delta_txt = ""
                            if len(adjusted_arm_means) >= 2:
                                adj_sorted = sorted(adjusted_arm_means.keys())
                                adj_delta = adjusted_arm_means[adj_sorted[-1]] - adjusted_arm_means[adj_sorted[0]]
                                raw_delta = (
                                    arm_means[sorted(arm_means.keys())[-1]] - arm_means[sorted(arm_means.keys())[0]]
                                    if len(arm_means) >= 2
                                    else 0.0
                                )
                                adj_delta_txt = (
                                    f" CUPED-adjusted mean '{outcome_col}' by arm={adjusted_arm_means} "
                                    f"(adjusted delta={adj_delta:+.4f} vs unadjusted {raw_delta:+.4f})."
                                )
                            findings.append(
                                _create_domain_finding(
                                    finding_id="ECM-FIND-14",
                                    title="CUPED Pre-Experiment Covariate Variance Reduction Computed",
                                    severity="insight",
                                    metric_name="cuped_variance_reduction_pct",
                                    metric_value=variance_reduction_pct,
                                    interpretation=(
                                        f"CUPED covariate '{cuped_covariate_col}' vs outcome '{outcome_col}' over {n_pairs} "
                                        f"pooled arm observations: theta=Cov(Y,X_pre)/Var(X_pre)={theta:.4f}, "
                                        f"Pearson rho={rho:.4f} -> estimated variance reduction "
                                        f"{variance_reduction_pct:.1f}% (1 - rho^2; Deng et al., WSDM 2013 - Bing "
                                        "measured ~50% variance reduction with a pre-period covariate)."
                                        + adj_delta_txt
                                        + " CUPED requires the covariate to be measured strictly PRE-EXPOSURE "
                                        f"(before first treatment exposure): verify '{cuped_covariate_col}' "
                                        "provenance, because a post-assignment covariate biases theta, and report "
                                        "the share of units with no pre-period data (new users get no adjustment)."
                                    ),
                                    recommended_action=(
                                        "Adopt the CUPED-adjusted outcome `Y_cuped = Y - theta * (X_pre - mean(X_pre))` "
                                        "as the experiment's primary readout metric; report the variance-reduction "
                                        "factor (1 - rho^2) as the effective traffic multiplier. Confirm the "
                                        "covariate was measured pre-exposure (never post-assignment) and report "
                                        "the no-pre-period share before trusting the adjustment."
                                    ),
                                    affected_columns=[cuped_covariate_col, outcome_col],
                                )
                            )

        # 2. Gross-to-Net GMV Erosion & Return/Cancellation Rate (ECM-FIND-02)
        status_col = next((c for c in col_names if _matches_any_token(c, _ORDER_STATUS_TOKENS)), None)
        refund_col = next(
            (c for c in col_names if _matches_any_token(c, ("refund_amount", "refund_amt", "refund_claimed_usd"))),
            None,
        )
        val_col = next(
            (
                c
                for c in col_names
                # Post-checkout leakage columns must never be the GMV column.
                if not _matches_any_token(c, _LEAKAGE_TOKENS)
                and _matches_any_token(
                    c,
                    (
                        "payment_value",
                        "monetary_gmv",
                        "order_gmv",
                        "first_order_gmv",
                        "purchased_gmv",
                        "attributed_gmv_7d",
                        "cart_value_usd",
                        "gmv",
                        "order_amount",
                        "order_value",
                        "purchase_amount",
                        "revenue",
                        "totals_transactionrevenue",
                        "ordered_product_sales",
                        "monetary_spend_12m",
                        "predicted_clv_12m",
                        "ltv_realized",
                        "mrr_usd",
                        "gross_margin_usd",
                        # Round-5 real-data fix: Superstore's `Sales` column was
                        # not recognized as a GMV column, so gross_gmv stayed 0
                        # and the GMV-erosion finding never fired.
                        "sales",
                        "profit",
                        "gross",
                        "net_amount",
                        "amount",
                        "spend",
                        "basket_value",
                    ),
                )
            ),
            None,
        )
        # Round-5 real-data fix: a distinct profit/margin column marks
        # refund-like, loss-making line items (Superstore's 1,871 negative
        # Profit rows) even when the row's sales value is positive.
        profit_col = next(
            (
                c
                for c in col_names
                if c != val_col
                and not _matches_any_token(c, _LEAKAGE_TOKENS)
                and _matches_any_token(c, _PROFIT_MARGIN_TOKENS)
            ),
            None,
        )
        price_col = next(
            (c for c in col_names if _matches_any_token(c, ("unit_price", "unitprice", "sku_unit_price", "promo_price", "regular_price", "item_price", "price"))),
            None,
        )
        qty_col = next(
            (c for c in col_names if _matches_any_token(c, ("quantity", "qty", "units_sold", "cart_size"))),
            None,
        )

        gross_gmv = 0.0
        eroded_gmv = 0.0
        cancelled_rows = 0
        negative_profit_rows = 0
        # Round-5 real-data fix: `unavailable` (seller never shipped) joins the
        # invalid/canceled status set — Olist's 609 unavailable orders.
        invalid_statuses = {"cancelled", "canceled", "unavailable", "returned", "refunded", "voided", "failed"}

        for r in rows:
            row_val: float | None = _parse_dirty_number(r.get(val_col)) if val_col else None
            if row_val is None and price_col is not None:
                p_v = _parse_dirty_number(r.get(price_col))
                q_v = _parse_dirty_number(r.get(qty_col)) if qty_col else None
                if p_v is not None:
                    # Negative quantities are return/cancellation invoices: keep the
                    # sign so they register as GMV erosion instead of inflating Gross GMV.
                    row_val = p_v * q_v if q_v is not None else p_v

            st = str(r.get(status_col)).strip().lower() if (status_col and r.get(status_col) is not None) else ""
            ref_v = _parse_dirty_number(r.get(refund_col)) if refund_col else None
            profit_v = _parse_dirty_number(r.get(profit_col)) if profit_col else None

            if row_val is None:
                # No recognized value column, but a loss-making margin column: the
                # loss itself is the refund-like erosion magnitude.
                if profit_v is not None and profit_v < 0:
                    eroded_gmv += abs(profit_v)
                    cancelled_rows += 1
                    negative_profit_rows += 1
                continue

            if row_val < 0:
                eroded_gmv += abs(row_val)
                cancelled_rows += 1
            else:
                gross_gmv += row_val
                if st in invalid_statuses:
                    eroded_gmv += row_val
                    cancelled_rows += 1
                elif ref_v is not None and ref_v > 0:
                    eroded_gmv += min(row_val, ref_v)
                    cancelled_rows += 1
                elif profit_v is not None and profit_v < 0:
                    # Round-5 real-data fix: negative profit/margin marks the row
                    # as a refund-like return/loss — its full sales value erodes
                    # Gross GMV (Superstore: 1,871 rows, $468,707 of Sales).
                    eroded_gmv += row_val
                    cancelled_rows += 1
                    negative_profit_rows += 1

        if gross_gmv > 0 or eroded_gmv > 0:
            net_gmv = max(0.0, gross_gmv - eroded_gmv)
            erosion_pct = round((eroded_gmv / gross_gmv) * 100.0, 2) if gross_gmv > 0 else 100.0
            gmv_cols = [c for c in (val_col, price_col, qty_col, status_col, refund_col, profit_col) if c is not None]
            interp = (
                f"Gross GMV={gross_gmv:,.2f}, Cancelled/Returned/Negative Erosion={eroded_gmv:,.2f} "
                f"({erosion_pct:.2f}% erosion across {cancelled_rows} rows), Net Realized GMV={net_gmv:,.2f}."
            )
            if negative_profit_rows > 0 and profit_col is not None:
                interp += (
                    f" Includes {negative_profit_rows} refund-like loss-making line item(s) with negative "
                    f"'{profit_col}' (min={min((v for v in (_parse_dirty_number(r.get(profit_col)) for r in rows) if v is not None), default=0.0):,.2f}) "
                    "eroding their full sales value — isolate returns/deep-discount erosion before AOV or CLV aggregation."
                )
            findings.append(
                _create_domain_finding(
                    finding_id="ECM-FIND-02",
                    title="Gross-to-Net GMV Bridge & Return/Cancellation Erosion",
                    severity="warning" if erosion_pct >= 15.0 else "insight",
                    metric_name="gmv_erosion_pct",
                    metric_value=erosion_pct,
                    interpretation=interp,
                    recommended_action=(
                        "Reconcile Gross vs Net Realized GMV by isolating cancelled/returned orders before fitting CLV or AOV models."
                    ),
                    affected_columns=gmv_cols,
                )
            )

        # 3. Olist Delivery Delay vs Review Score Cliff (ECM-FIND-03)
        deliv_col = next(
            (c for c in col_names if _matches_any_token(c, ("order_delivered_customer_date", "delivery_actual_date", "actual_delivery_date"))),
            None,
        )
        est_col = next(
            (c for c in col_names if _matches_any_token(c, ("order_estimated_delivery_date", "estimated_delivery_date", "promised_date"))),
            None,
        )
        delay_col = next((c for c in col_names if _matches_any_token(c, ("delivery_delay_days", "delay_days"))), None)
        rev_col = next((c for c in col_names if _matches_any_token(c, ("review_score", "rating", "csat"))), None)

        on_time_scores: list[float] = []
        late_scores: list[float] = []
        late_count = 0
        total_deliv_checked = 0

        if (deliv_col and est_col) or delay_col:
            for r in rows:
                delay_days: float | None = _parse_dirty_number(r.get(delay_col)) if delay_col else None
                if delay_days is None and deliv_col and est_col:
                    dt_act = _parse_iso_datetime(r.get(deliv_col))
                    dt_est = _parse_iso_datetime(r.get(est_col))
                    if dt_act is not None and dt_est is not None:
                        delay_days = (dt_act - dt_est).total_seconds() / 86400.0

                if delay_days is not None:
                    total_deliv_checked += 1
                    rscore = _parse_dirty_number(r.get(rev_col)) if rev_col else None
                    if delay_days > 0:
                        late_count += 1
                        if rscore is not None:
                            late_scores.append(rscore)
                    else:
                        if rscore is not None:
                            on_time_scores.append(rscore)

        if total_deliv_checked > 0:
            on_time_mean = round(statistics.mean(on_time_scores), 2) if on_time_scores else 0.0
            late_mean = round(statistics.mean(late_scores), 2) if late_scores else 0.0
            cliff_delta = round(on_time_mean - late_mean, 2) if (on_time_scores and late_scores) else round((late_count / total_deliv_checked) * 100.0, 2)
            findings.append(
                _create_domain_finding(
                    finding_id="ECM-FIND-03",
                    title="Olist SLA Delivery Delay vs Review Score Cliff Analysis",
                    severity="warning" if (cliff_delta >= 1.0 or (late_count / total_deliv_checked) >= 0.25) else "insight",
                    metric_name="review_score_cliff_delta",
                    metric_value=cliff_delta,
                    interpretation=(
                        f"Late deliveries={late_count}/{total_deliv_checked} ({late_count / total_deliv_checked:.1%}); "
                        f"On-Time average review score={on_time_mean:.2f} vs Late delivery average review score={late_mean:.2f} "
                        f"(CSAT cliff drop={cliff_delta:+.2f} stars)."
                    ),
                    recommended_action=(
                        "Engineer SLA promise-miss (`actual_delivery_date - estimated_delivery_date > 0`) as a non-linear "
                        "churn trigger and audit carrier/seller SLA buffers."
                    ),
                    affected_columns=[c for c in (deliv_col, est_col, delay_col, rev_col) if c is not None],
                )
            )

        # 4. RFM Customer Concentration, AOV & Repeat-Order Streak Diagnostics (ECM-FIND-04)
        cust_col = next((c for c in col_names if _matches_any_token(c, _ENTITY_ID_TOKENS)), None)
        ord_col = next(
            (c for c in col_names if _matches_any_token(c, ("order_id", "invoiceno", "session_id", "basket_id", "rma_id", "flash_sale_id", "experiment_id", "campaign_id"))),
            None,
        )
        reord_col = next(
            (c for c in col_names if _matches_any_token(c, ("reordered", "repeat_purchase", "purchase_frequency_12m", "frequency_orders", "visitnumber"))),
            None,
        )

        # Round-5 real-data fix (repeat-rate semantics): the legacy "repeat rate"
        # counted LINE ITEMS per customer (Superstore: 99.37% bogus rate). The
        # rate is now computed on unique order/customer keys, and both grains
        # are reported explicitly so the conflation is visible.
        cust_line_item_counts: dict[str, int] = {}
        cust_order_keys: dict[str, set[str]] = {}
        distinct_orders: set[str] = set()
        reordered_vals: list[float] = []

        for idx, r in enumerate(rows):
            order_key = (
                str(r.get(ord_col))
                if (ord_col and r.get(ord_col) is not None)
                else f"row_{idx}"
            )
            distinct_orders.add(order_key)
            if cust_col and r.get(cust_col) is not None:
                cid = str(r.get(cust_col))
                cust_line_item_counts[cid] = cust_line_item_counts.get(cid, 0) + 1
                cust_order_keys.setdefault(cid, set()).add(order_key)
            if reord_col is not None:
                rv = _parse_dirty_number(r.get(reord_col))
                if rv is not None:
                    reordered_vals.append(1.0 if rv >= 1.0 else 0.0)

        n_customers = len(cust_line_item_counts)
        line_item_repeat_rate = (
            round(sum(1 for cnt in cust_line_item_counts.values() if cnt >= 2) / n_customers * 100.0, 2)
            if n_customers
            else 0.0
        )
        # Repeat customers = share of customers with >= 2 DISTINCT order keys.
        repeat_cust_rate = (
            round(sum(1 for keys in cust_order_keys.values() if len(keys) >= 2) / n_customers * 100.0, 2)
            if n_customers
            else 0.0
        )
        if repeat_cust_rate == 0.0 and reordered_vals:
            # No customer repeats on unique keys; fall back to an explicit
            # reorder-flag column (a real measure) when one exists.
            repeat_cust_rate = round(statistics.mean(reordered_vals) * 100.0, 2)

        aov = round(gross_gmv / max(len(distinct_orders), 1), 2) if gross_gmv > 0 else 0.0
        duplicate_line_items = len(rows) - len(distinct_orders) if ord_col else 0

        # Round-5 real-data fix (vacuous-finding guard): emit nothing when the
        # finding's measures are absent or degenerate (telco churn emitted
        # AOV=0.0 / repeat=0.0 with no monetary or order columns at all).
        if aov > 0.0 or repeat_cust_rate > 0.0 or reord_col is not None:
            metric_val = aov if aov > 0 else repeat_cust_rate
            interp = f"Profiled {len(rows)} line items rolling up to {len(distinct_orders)} unique order/session keys"
            if duplicate_line_items > 0:
                interp += (
                    f" ({duplicate_line_items} line items share duplicate order keys — collapse to order grain "
                    "before AOV/funnel metrics)"
                )
            if n_customers:
                interp += (
                    f" across {n_customers} unique customers: Average Order Value (AOV)=${aov:,.2f} per unique "
                    f"order key, Repeat Customer Rate={repeat_cust_rate:.1f}% on unique order keys "
                    f"(vs {line_item_repeat_rate:.1f}% if line items are conflated with repeat purchases)."
                )
            else:
                interp += f": Average Order Value (AOV)=${aov:,.2f} per unique order key (no customer/entity column present)."
            findings.append(
                _create_domain_finding(
                    finding_id="ECM-FIND-04",
                    title="RFM Repeat-Purchase Cadence & Average Order Value (AOV) Diagnostic",
                    severity="insight",
                    metric_name="average_order_value_or_repeat_rate",
                    metric_value=metric_val,
                    interpretation=interp,
                    recommended_action=(
                        "Fit BG/NBD + Gamma-Gamma CLV models on customer frequency/monetary summaries and engineer Instacart/H&M "
                        "`(user, item)` time-decay reorder features."
                    ),
                    affected_columns=[c for c in (cust_col, ord_col, reord_col, val_col, price_col) if c is not None],
                )
            )

        # 5. Funnel Conversion, ROAS, LTV:CAC & Promo Elasticity Diagnostic (ECM-FIND-05)
        if len(findings) < 2:
            roas_col = next((c for c in col_names if _matches_any_token(c, ("roas", "buy_box_win_pct", "unit_session_percentage", "discount_depth_pct", "historical_return_ratio", "days_since_prior_order"))), None)
            r_vals = [_parse_dirty_number(r.get(roas_col)) for r in rows] if roas_col else []
            valid_r = [v for v in r_vals if v is not None]
            if roas_col is not None and valid_r:
                mean_r = round(statistics.mean(valid_r), 3)
                findings.append(
                    _create_domain_finding(
                        finding_id="ECM-FIND-05",
                        title="Merchandising Funnel Efficiency, ROAS & Reorder Cadence Diagnostic",
                        severity="insight",
                        metric_name=roas_col,
                        metric_value=mean_r,
                        interpretation=(
                            f"Computed merchandising/funnel benchmark metric on '{roas_col}': mean={mean_r:.3f} across {len(rows)} records."
                        ),
                        recommended_action=(
                            "Segment funnel conversion, ROAS, and reorder cadence by acquisition channel and product category."
                        ),
                        affected_columns=[roas_col],
                    )
                )
            else:
                # Round-5 real-data fix (vacuous-finding guard): with no ROAS-like
                # benchmark column, fire ONLY when real funnel stage columns exist —
                # computing the session->order conversion rate. Previously this fell
                # back to a vacuous 'profiled_session_rows' = row count (telco: 7,043
                # customers counted as sessions; superstore: 9,994).
                funnel_stage_tokens = (
                    "page_views",
                    "pdp_views",
                    "add_to_carts",
                    "add_to_cart_count",
                    "cart_adds",
                    "checkout_started",
                    "payment_submitted",
                    "order_completed",
                    "purchases",
                )
                funnel_cols = [c for c in col_names if _matches_any_token(c, funnel_stage_tokens)]
                purchase_col = next(
                    (c for c in funnel_cols if _matches_any_token(c, ("order_completed", "purchases", "converted"))),
                    None,
                )
                if purchase_col is not None:
                    conv_events = [v for v in (_parse_dirty_number(r.get(purchase_col)) for r in rows) if v is not None]
                    if conv_events:
                        conv_rate = round(sum(conv_events) / len(conv_events) * 100.0, 2)
                        findings.append(
                            _create_domain_finding(
                                finding_id="ECM-FIND-05",
                                title="Merchandising Funnel Efficiency & Session Conversion Diagnostic",
                                severity="insight",
                                metric_name="session_to_order_conversion_rate_pct",
                                metric_value=conv_rate,
                                interpretation=(
                                    f"Funnel stage columns {funnel_cols} present: session->order conversion rate on "
                                    f"'{purchase_col}' is {conv_rate:.2f}% across {len(conv_events)} session records."
                                ),
                                recommended_action=(
                                    "Segment funnel conversion, ROAS, and reorder cadence by acquisition channel and product category."
                                ),
                                affected_columns=funnel_cols[:5],
                            )
                        )

        # 6. Zero-Inflated Conversion Event Imbalance (ECM-FIND-06)
        conv_col = next(
            (
                c
                for c in col_names
                if _matches_any_token(
                    c,
                    (
                        "converted",
                        "converted_flag",
                        "conversion",
                        "is_converted",
                        "order_completed",
                        "purchased",
                        "purchase_flag",
                        "click_flag",
                    ),
                )
            ),
            None,
        )
        if conv_col is not None:
            conv_events = [
                v for v in (_parse_dirty_number(r.get(conv_col)) for r in rows) if v is not None
            ]
            if len(conv_events) >= 8 and all(v in (0.0, 1.0) for v in conv_events):
                pos_rate = sum(conv_events) / len(conv_events) * 100.0
                if pos_rate < 20.0:
                    findings.append(
                        _create_domain_finding(
                            finding_id="ECM-FIND-06",
                            title="Zero-Inflated Conversion Event Imbalance Diagnostic",
                            severity="warning",
                            metric_name="conversion_event_rate_pct",
                            metric_value=round(pos_rate, 2),
                            interpretation=(
                                f"Only {int(sum(conv_events))} of {len(conv_events)} '{conv_col}' events are positive "
                                f"({pos_rate:.1f}%): classic zero-inflated conversion distribution (GStore-style ~98% "
                                "zero-spend visitors)."
                            ),
                            recommended_action=(
                                "Do not fit plain least-squares/RMSE models on zero-inflated revenue: use a two-stage "
                                "hurdle model (logistic conversion x log1p spend per converter) and evaluate with PR-AUC."
                            ),
                            affected_columns=[conv_col],
                        )
                    )

        # 7. Duplicate Row / Double-Ingested Record Detection (ECM-FIND-07)
        seen_row_keys: set[str] = set()
        duplicate_row_count = 0
        for r in rows:
            row_key = repr(sorted((k, repr(v)) for k, v in r.items()))
            if row_key in seen_row_keys:
                duplicate_row_count += 1
            else:
                seen_row_keys.add(row_key)
        if duplicate_row_count > 0:
            dup_key_col = next(
                (
                    c
                    for c in col_names
                    if _matches_any_token(
                        c, ("order_id", "review_id", "touch_id", "click_id", "session_id", "rma_id", "transaction_id")
                    )
                ),
                None,
            )
            findings.append(
                _create_domain_finding(
                    finding_id="ECM-FIND-07",
                    title="Duplicate Row / Double-Ingested Order Records",
                    severity="warning",
                    metric_name="duplicate_row_count",
                    metric_value=duplicate_row_count,
                    interpretation=(
                        f"{duplicate_row_count} exact duplicate row(s) detected across {len(rows)} records"
                        + (f" sharing the same '{dup_key_col}' key" if dup_key_col else "")
                        + " — classic ETL re-join or double-batch ingestion artifact that double-counts GMV, AOV, and reviews."
                    ),
                    recommended_action=(
                        "Deduplicate on the full row hash (or event primary key) before any funnel, GMV, AOV, or NPS aggregation."
                    ),
                    affected_columns=[dup_key_col] if dup_key_col else col_names[:3],
                )
            )

        # 8. Mixed-Currency Transactions Without FX Normalization (ECM-FIND-08)
        currency_col = next(
            (
                c
                for c in col_names
                if _matches_any_token(
                    c, ("currency", "currency_code", "currency_iso", "txn_currency", "purchase_currency", "reporting_currency")
                )
            ),
            None,
        )
        currency_values: set[str] = set()
        if currency_col:
            for r in rows:
                cv = r.get(currency_col)
                if cv is not None and str(cv).strip().lower() not in _NULL_STRINGS:
                    currency_values.add(str(cv).strip().upper())
        monetary_cols = [c.name for c in profile.columns if "monetary" in c.semantic_tags]
        symbols_seen: set[str] = set()
        for mcol in monetary_cols:
            for r in rows:
                raw = r.get(mcol)
                if isinstance(raw, str):
                    for sym in ("$", "€", "£", "¥", "₹", "₩", "₺", "R$"):
                        if sym in raw:
                            symbols_seen.add(sym)
        if len(currency_values) >= 2 or len(symbols_seen) >= 2:
            findings.append(
                _create_domain_finding(
                    finding_id="ECM-FIND-08",
                    title="Mixed-Currency Transactions Without FX Normalization",
                    severity="warning",
                    metric_name="distinct_currency_count",
                    metric_value=max(len(currency_values), len(symbols_seen)),
                    interpretation=(
                        f"Transactions span {len(currency_values)} ISO currency code(s) {sorted(currency_values)} and "
                        f"{len(symbols_seen)} distinct currency symbol(s) {sorted(symbols_seen)} — naive summation of "
                        "monetary columns mixes purchasing powers across markets (USD/EUR/INR/BRL)."
                    ),
                    recommended_action=(
                        "Join an FX rate table at transaction date and normalize all monetary columns to a single "
                        "reporting currency before AOV, GMV, or CLV aggregation."
                    ),
                    affected_columns=([currency_col] if currency_col else []) + monetary_cols[:2],
                )
            )

        # 9. Right-Censored Recent Acquisition Cohorts (ECM-FIND-09)
        cohort_col = next((c for c in col_names if "cohort" in c.lower()), None)
        period_col = next(
            (
                c
                for c in col_names
                if _matches_any_token(
                    c,
                    (
                        "period_number",
                        "month_number",
                        "month_index",
                        "period_index",
                        "months_since_first_purchase",
                        "months_since_acquisition",
                        "cohort_period",
                        "period_month",
                    ),
                )
            ),
            None,
        )
        if cohort_col and period_col:
            max_period_by_cohort: dict[tuple[int, int], float] = {}
            for r in rows:
                s = str(r.get(cohort_col) or "").strip()
                m = re.match(r"^(\d{4})[-/](\d{1,2})", s)
                if m:
                    key: tuple[int, int] | None = (int(m.group(1)), int(m.group(2)))
                else:
                    dt = _parse_iso_datetime(s)
                    key = (dt.year, dt.month) if dt else None
                pnum = _parse_dirty_number(r.get(period_col))
                if key is not None and pnum is not None:
                    max_period_by_cohort[key] = max(max_period_by_cohort.get(key, float("-inf")), pnum)
            if len(max_period_by_cohort) >= 3:
                global_max_period = max(max_period_by_cohort.values())
                censored_cohorts = sorted(k for k, p in max_period_by_cohort.items() if p < global_max_period)
                if censored_cohorts and max(max_period_by_cohort) in censored_cohorts:
                    latest = censored_cohorts[-1]
                    findings.append(
                        _create_domain_finding(
                            finding_id="ECM-FIND-09",
                            title="Right-Censored Recent Cohort Retention Warning",
                            severity="warning",
                            metric_name="right_censored_cohort_count",
                            metric_value=len(censored_cohorts),
                            interpretation=(
                                f"{len(censored_cohorts)} of {len(max_period_by_cohort)} acquisition cohorts (latest "
                                f"{latest[0]}-{latest[1]:02d}) have fewer observable retention periods than the "
                                f"{int(global_max_period)}-period mature cohorts — naive month-over-month retention "
                                "curves are right-censored and not comparable across cohorts."
                            ),
                            recommended_action=(
                                "Truncate all cohort curves to the maximum commonly-observable period (or apply "
                                "survival-analysis censoring weights) before comparing retention decay across cohorts."
                            ),
                            affected_columns=[cohort_col, period_col],
                        )
                    )

        # 10. Impossible NPS / CSAT Survey Scale Violations (ECM-FIND-10)
        survey_violations: list[str] = []
        for col in profile.columns:
            col_lower = col.name.lower()
            if "nps" in col_lower:
                for v in _extract_numeric_values(col, rows):
                    if v < 0 or v > 10:
                        survey_violations.append(f"{col.name}={v:g} outside NPS 0-10 scale")
            elif "csat" in col_lower:
                for v in _extract_numeric_values(col, rows):
                    if v < 0 or v > 5:
                        survey_violations.append(f"{col.name}={v:g} outside CSAT 0-5 scale")
        if survey_violations:
            findings.append(
                _create_domain_finding(
                    finding_id="ECM-FIND-10",
                    title="Impossible NPS/CSAT Survey Scale Violations",
                    severity="warning",
                    metric_name="survey_scale_violation_count",
                    metric_value=len(survey_violations),
                    interpretation=(
                        f"{len(survey_violations)} survey score(s) violate the validated scale: "
                        f"{'; '.join(survey_violations[:3])}. Scores outside NPS 0-10 / CSAT 0-5 cannot be "
                        "interpreted as promoter/detractor signals."
                    ),
                    recommended_action=(
                        "Quarantine out-of-scale survey rows, re-validate the collection instrument, and recompute "
                        "NPS (% Promoters 9-10 minus % Detractors 0-6) only on valid responses."
                    ),
                    affected_columns=sorted({v.split("=")[0] for v in survey_violations}),
                )
            )

        # 11. Refund Exceeding Original Order Value (ECM-FIND-11)
        over_refund_col = next(
            (c for c in col_names if _matches_any_token(c, ("refund_amount", "refund_amt", "refund_claimed_usd", "refunded_usd", "refund_value"))),
            None,
        )
        over_order_col = next(
            (c for c in col_names if _matches_any_token(c, ("order_gmv", "order_value", "order_amount", "payment_value", "gmv", "purchase_amount"))),
            None,
        )
        over_refund_rows = 0
        over_refund_excess = 0.0
        if over_refund_col and over_order_col:
            for r in rows:
                rv = _parse_dirty_number(r.get(over_refund_col))
                ov = _parse_dirty_number(r.get(over_order_col))
                if rv is not None and ov is not None and ov > 0 and rv > ov:
                    over_refund_rows += 1
                    over_refund_excess += rv - ov
        if over_refund_rows > 0:
            findings.append(
                _create_domain_finding(
                    finding_id="ECM-FIND-11",
                    title="Impossible Refund Exceeding Original Order Value",
                    severity="warning",
                    metric_name="over_refund_row_count",
                    metric_value=over_refund_rows,
                    interpretation=(
                        f"{over_refund_rows} refund record(s) exceed their original order value by a combined "
                        f"${over_refund_excess:,.2f} (refund column '{over_refund_col}' vs order column "
                        f"'{over_order_col}') — double-refunded RMAs or currency/decimal mis-entry."
                    ),
                    recommended_action=(
                        "Reconcile each RMA against its originating order; cap refunds at the captured payment amount "
                        "and investigate serial over-refund abuse."
                    ),
                    affected_columns=[over_refund_col, over_order_col],
                )
            )

        # 12. Missing Session Timestamps (ECM-FIND-12)
        session_col_for_ts = next(
            (c for c in col_names if _matches_any_token(c, ("session_id", "session", "visit_id"))),
            None,
        )
        if session_col_for_ts is not None and profile.columns:
            has_temporal = any(
                _matches_any_token(c.name, _TEMPORAL_TOKENS)
                or c.dtype == "datetime"
                or "temporal" in c.semantic_tags
                for c in profile.columns
            )
            if not has_temporal:
                findings.append(
                    _create_domain_finding(
                        finding_id="ECM-FIND-12",
                        title="Missing Session Timestamps — Temporal Cutoff T_0 Impossible",
                        severity="warning",
                        metric_name="temporal_columns_present",
                        metric_value=0,
                        interpretation=(
                            f"Session-level rows keyed on '{session_col_for_ts}' carry NO timestamp column: funnel "
                            "sequencing, recency, and observation-cutoff (T_0) features cannot be computed and "
                            "time-ordered train/test splits are impossible."
                        ),
                        recommended_action=(
                            "Join an event_timestamp / session_start column into sessionized clickstream data before "
                            "funnel, recency, or A/B dwell-time analysis; never split sessions randomly across time."
                        ),
                        affected_columns=[session_col_for_ts],
                    )
                )

        # 13. Naive Linear CLV Extrapolation (ECM-FIND-13)
        naive_clv_col = next(
            (
                c
                for c in col_names
                if _matches_any_token(
                    c,
                    (
                        "clv_linear",
                        "linear_clv",
                        "clv_naive",
                        "naive_clv",
                        "clv_projection",
                        "clv_flat",
                        "clv_simple",
                        "clv_extrapolated",
                    ),
                )
            ),
            None,
        )
        if naive_clv_col is not None:
            naive_vals = [v for v in (_parse_dirty_number(r.get(naive_clv_col)) for r in rows) if v is not None]
            findings.append(
                _create_domain_finding(
                    finding_id="ECM-FIND-13",
                    title="Naive Linear CLV Extrapolation Detected",
                    severity="warning",
                    metric_name="naive_linear_clv_mean",
                    metric_value=round(sum(naive_vals) / len(naive_vals), 2) if naive_vals else 0.0,
                    interpretation=(
                        f"Column '{naive_clv_col}' linearly extrapolates historical spend into a lifetime value, "
                        "which ignores customer dropout probability and non-stationary purchase cadence."
                    ),
                    recommended_action=(
                        "Replace naive linear CLV with BG/NBD + Gamma-Gamma probabilistic CLV (or a log1p hurdle GBDT) "
                        "computed under a strict T_0 observation cutoff."
                    ),
                    affected_columns=[naive_clv_col],
                )
            )

        # 14. BG/NBD + Gamma-Gamma Probabilistic CLV vs Naive Linear Extrapolation (ECM-FIND-15)
        # Fits the actual BG/NBD model (Fader/Hardie/Lee 2005) on (frequency x,
        # recency t_x, observation T) summaries, computes conditional P(alive),
        # expected transactions, Gamma-Gamma expected spend, and DERT-style
        # discounted CLV - finally comparing against any naive linear CLV column.
        bgnbd_freq_col = next((c for c in col_names if _matches_any_token(c, _BGNBD_FREQUENCY_TOKENS)), None)
        bgnbd_recency_col = next((c for c in col_names if _matches_any_token(c, _BGNBD_RECENCY_TOKENS)), None)
        bgnbd_T_col = next((c for c in col_names if _matches_any_token(c, _BGNBD_OBSERVATION_TOKENS)), None)
        if bgnbd_freq_col is not None and bgnbd_recency_col is not None and bgnbd_T_col is not None:
            aov_col = next((c for c in col_names if _matches_any_token(c, _BGNBD_AVG_ORDER_VALUE_TOKENS)), None)
            total_monetary_col = next((c for c in col_names if _matches_any_token(c, _BGNBD_TOTAL_MONETARY_TOKENS)), None)

            bgnbd_data: list[tuple[float, float, float]] = []
            m_bars: list[float | None] = []
            clamped_recency_rows = 0
            for r in rows:
                x_val = _parse_dirty_number(r.get(bgnbd_freq_col))
                rec_val = _parse_dirty_number(r.get(bgnbd_recency_col))
                T_val = _parse_dirty_number(r.get(bgnbd_T_col))
                if x_val is None or rec_val is None or T_val is None or T_val <= 0:
                    continue
                x_val = max(0.0, x_val)
                # recency = days since last purchase (RFM convention) -> BG/NBD
                # recency t_x = T - recency, clamped into [0, T].
                t_x = T_val - rec_val
                if t_x < 0:
                    t_x = 0.0
                    clamped_recency_rows += 1
                t_x = min(t_x, T_val)
                bgnbd_data.append((x_val, t_x, T_val))
                m_bar: float | None = None
                if aov_col is not None:
                    m_bar = _parse_dirty_number(r.get(aov_col))
                elif total_monetary_col is not None and x_val > 0:
                    tot_spend = _parse_dirty_number(r.get(total_monetary_col))
                    if tot_spend is not None and tot_spend > 0:
                        m_bar = tot_spend / x_val
                m_bars.append(m_bar if (m_bar is not None and m_bar > 0 and x_val >= 1) else None)

            # Grain check (L10 F6): BG/NBD requires one row per customer with
            # ORDER-keyed repeat frequency. Line-level frequency data understate
            # dropout: line items counted as orders inflate apparent purchase
            # frequency and P(alive).
            grain_warning_parts: list[str] = []
            if bgnbd_freq_col is not None and _matches_any_token(bgnbd_freq_col, _BGNBD_LINE_ITEM_FREQ_TOKENS):
                grain_warning_parts.append(f"frequency column '{bgnbd_freq_col}' is line-item-grain")
            if cust_col is not None:
                _cust_row_counts: dict[str, int] = {}
                for r in rows:
                    raw_cid = r.get(cust_col)
                    if raw_cid is None or str(raw_cid).strip().lower() in _NULL_STRINGS:
                        continue
                    cid = str(raw_cid)
                    _cust_row_counts[cid] = _cust_row_counts.get(cid, 0) + 1
                multi_row_customers = sum(1 for cnt in _cust_row_counts.values() if cnt > 1)
                if multi_row_customers:
                    grain_warning_parts.append(
                        f"{multi_row_customers} customer(s) appear on multiple rows (input is not one-row-per-customer)"
                    )
            grain_txt = ""
            if grain_warning_parts:
                grain_txt = (
                    f" GRAIN WARNING ({'; '.join(grain_warning_parts)}): BG/NBD requires one row per customer with "
                    "ORDER-keyed repeat frequency - line-level frequency data understate dropout (line items counted "
                    "as orders inflate purchase frequency and P(alive)); aggregate to distinct order keys per "
                    "customer before fitting and treat these fit parameters as approximate."
                )

            if len(bgnbd_data) >= 4:
                (r_fit, alpha_fit, a_fit, b_fit), _bg_fit_nll = _fit_by_log_coordinate_descent(
                    lambda theta: _bgnbd_nll(theta, bgnbd_data), _BGNBD_BOUNDS, _BGNBD_STARTS
                )
                p_alives = [
                    _bgnbd_p_alive(r_fit, alpha_fit, a_fit, b_fit, x_v, tx_v, T_v)
                    for x_v, tx_v, T_v in bgnbd_data
                ]
                mean_p_alive = sum(p_alives) / len(p_alives)

                # 12-month DERT-style CLV: monthly chunks of expected BG/NBD
                # transactions x Gamma-Gamma expected spend, discounted monthly
                # (lifetimes' customer_lifetime_value convention).
                horizon_months = 12
                discount_monthly = 0.01
                meta_discount = profile.metadata.get("clv_discount_rate_monthly")
                if isinstance(meta_discount, (int, float)) and not isinstance(meta_discount, bool) and 0 <= meta_discount < 1:
                    discount_monthly = float(meta_discount)
                month_days = 30.4375

                gg_data = [
                    (x_v, m_v) for (x_v, _tx, _T), m_v in zip(bgnbd_data, m_bars) if m_v is not None
                ]
                gg_params: tuple[float, float, float] | None = None
                expected_spends: list[float] = [0.0] * len(bgnbd_data)
                if len(gg_data) >= 2:
                    (p_gg, q_gg, v_gg), _gg_fit_nll = _fit_by_log_coordinate_descent(
                        lambda theta: _gg_nll(theta, gg_data), _GG_BOUNDS, _GG_STARTS
                    )
                    gg_params = (p_gg, q_gg, v_gg)
                    pop_mean = v_gg * p_gg / (q_gg - 1.0)
                    for idx, ((x_v, _tx, _T), m_v) in enumerate(zip(bgnbd_data, m_bars)):
                        expected_spends[idx] = (
                            _gg_expected_spend(p_gg, q_gg, v_gg, x_v, m_v) if m_v is not None else pop_mean
                        )

                prob_clvs: list[float] = []
                for (x_v, tx_v, T_v), spend in zip(bgnbd_data, expected_spends):
                    prev_expect = 0.0
                    clv_i = 0.0
                    for month in range(1, horizon_months + 1):
                        t_month = month * month_days
                        expect_cum = _bgnbd_conditional_expected_transactions(
                            r_fit, alpha_fit, a_fit, b_fit, x_v, tx_v, T_v, t_month
                        )
                        clv_i += (expect_cum - prev_expect) * spend / (1.0 + discount_monthly) ** month
                        prev_expect = expect_cum
                    prob_clvs.append(clv_i)
                mean_prob_clv = sum(prob_clvs) / len(prob_clvs) if prob_clvs else 0.0
                total_expected_tx_12m = sum(
                    _bgnbd_conditional_expected_transactions(r_fit, alpha_fit, a_fit, b_fit, x_v, tx_v, T_v, 365.0)
                    for x_v, tx_v, T_v in bgnbd_data
                )

                # Gamma-Gamma independence check: Corr(frequency, monetary) ~ 0 assumed.
                gg_indep_txt = ""
                if len(gg_data) >= 4:
                    freq_vals = [gx for gx, _ in gg_data]
                    mon_vals = [gm for _, gm in gg_data]
                    indep_r = _pearson_corr(freq_vals, mon_vals)
                    if indep_r is not None:
                        indep_flag = "violated" if abs(indep_r) > 0.5 else "satisfied"
                        gg_indep_txt = (
                            f" Gamma-Gamma independence Corr(frequency, monetary)={indep_r:.2f} ({indep_flag}; "
                            "Fader/Hardie assumption v)"
                            + (
                                " - spend estimates shrink toward the population mean and must be treated with caution."
                                if abs(indep_r) > 0.5
                                else "."
                            )
                        )

                naive_col_for_15 = next(
                    (
                        c
                        for c in col_names
                        if _matches_any_token(
                            c,
                            (
                                "clv_linear",
                                "linear_clv",
                                "clv_naive",
                                "naive_clv",
                                "clv_projection",
                                "clv_flat",
                                "clv_simple",
                                "clv_extrapolated",
                            ),
                        )
                    ),
                    None,
                )
                naive_mean_15: float | None = None
                if naive_col_for_15 is not None:
                    naive_vals_15 = [
                        v for v in (_parse_dirty_number(r.get(naive_col_for_15)) for r in rows) if v is not None
                    ]
                    if naive_vals_15:
                        naive_mean_15 = sum(naive_vals_15) / len(naive_vals_15)

                overstatement_pct: float | None = None
                if naive_mean_15 is not None and mean_prob_clv > 0:
                    overstatement_pct = round((naive_mean_15 / mean_prob_clv - 1.0) * 100.0, 1)

                interp = (
                    f"Fitted BG/NBD (MLE via bounded log-space coordinate descent) on {len(bgnbd_data)} customers "
                    f"(x='{bgnbd_freq_col}', recency='{bgnbd_recency_col}' as days-since-last-purchase, "
                    f"T='{bgnbd_T_col}'): r={r_fit:.3f}, alpha={alpha_fit:.2f}, a={a_fit:.3f}, b={b_fit:.3f}. "
                    f"Mean P(alive)={mean_p_alive:.3f} (range {min(p_alives):.3f}-{max(p_alives):.3f}); "
                    f"expected transactions over the next 12m total {total_expected_tx_12m:.1f}; "
                    f"probabilistic 12m CLV (DERT, {horizon_months} monthly chunks discounted at "
                    f"{discount_monthly:.2%}/month) averages ${mean_prob_clv:,.2f}."
                )
                if gg_params is not None:
                    interp += (
                        f" Gamma-Gamma spend fit: p={gg_params[0]:.3f}, q={gg_params[1]:.3f}, v={gg_params[2]:.2f}."
                        + gg_indep_txt
                    )
                if clamped_recency_rows:
                    interp += (
                        f" Note: {clamped_recency_rows} row(s) had recency > T and were clamped to t_x = T "
                        "(check the recency/T column semantics)."
                    )
                if overstatement_pct is not None:
                    interp += (
                        f" Naive linear CLV '{naive_col_for_15}' (mean ${naive_mean_15:,.2f}) "
                        + (
                            f"OVERSTATES the BG/NBD + Gamma-Gamma CLV by {overstatement_pct}% "
                            "(Jasek et al. 2019 measured ~130% naive overstatement)."
                            if overstatement_pct > 0
                            else f"understates the BG/NBD + Gamma-Gamma CLV by {abs(overstatement_pct)}%."
                        )
                    )
                # Grain warning (L10 F6): line-item input understates dropout.
                interp += grain_txt
                # Holdout sanity (L10 F6/F14): the reference `lifetimes` library is
                # archived with known convergence failures and this in-process fitter
                # has no external reference check - fit params are approximate until
                # validated on a holdout window.
                interp += (
                    " Holdout sanity: validate expected purchases on a holdout window before trusting these "
                    "parameters - the reference `lifetimes` library is archived (2024-06-28) with known convergence "
                    "failures, and this pure-Python coordinate-descent fitter has no external reference check, so "
                    "treat fit params as approximate."
                )
                affected_15 = [bgnbd_freq_col, bgnbd_recency_col, bgnbd_T_col]
                if aov_col is not None:
                    affected_15.append(aov_col)
                elif total_monetary_col is not None:
                    affected_15.append(total_monetary_col)
                if naive_col_for_15 is not None:
                    affected_15.append(naive_col_for_15)
                findings.append(
                    _create_domain_finding(
                        finding_id="ECM-FIND-15",
                        title="BG/NBD + Gamma-Gamma Probabilistic CLV Fit & P(alive) vs Naive Extrapolation",
                        severity=(
                            "warning"
                            if (overstatement_pct is not None and overstatement_pct >= 50.0)
                            else "insight"
                        ),
                        metric_name=(
                            "naive_clv_overstatement_pct"
                            if overstatement_pct is not None
                            else "bg_nbd_mean_p_alive"
                        ),
                        metric_value=(
                            overstatement_pct
                            if overstatement_pct is not None
                            else round(mean_p_alive, 4)
                        ),
                        interpretation=interp,
                        recommended_action=(
                            "Replace the naive linear extrapolation with the fitted BG/NBD + Gamma-Gamma CLV computed "
                            "under a strict T_0 observation cutoff: P(alive) and DERT with an explicit discount rate "
                            "quantify dropout-adjusted customer value instead of flat spend multiplication. Key the "
                            "frequency input to distinct ORDERS (never line items) and validate expected purchases "
                            "on a holdout window before using the fit parameters."
                        ),
                        affected_columns=affected_15,
                    )
                )

        # 15. Missing Delivery Confirmation vs Order Status (ECM-FIND-16)
        # Round-5 real-data fix: Olist's 2,965 orders missing
        # `order_delivered_customer_date` (2.98% — far below the CORE 20%
        # missingness threshold) were silently skipped by the SLA finding.
        if deliv_col is not None:
            missing_deliv_rows = 0
            missing_by_status: dict[str, int] = {}
            delivered_missing_date = 0
            for r in rows:
                raw = r.get(deliv_col)
                if raw is not None and not (isinstance(raw, str) and raw.strip().lower() in _NULL_STRINGS):
                    continue
                missing_deliv_rows += 1
                st = (
                    str(r.get(status_col)).strip().lower()
                    if (status_col and r.get(status_col) is not None)
                    else ""
                )
                if st:
                    missing_by_status[st] = missing_by_status.get(st, 0) + 1
                    if st in ("delivered", "completed"):
                        delivered_missing_date += 1
            if missing_deliv_rows > 0:
                missing_share = missing_deliv_rows / len(rows)
                interp_16 = (
                    f"{missing_deliv_rows}/{len(rows)} rows ({missing_share:.1%}) have NO value in delivery-date "
                    f"column '{deliv_col}'"
                )
                if missing_by_status:
                    interp_16 += f"; breakdown by order status: {dict(sorted(missing_by_status.items()))}"
                if delivered_missing_date:
                    interp_16 += (
                        f" — {delivered_missing_date} row(s) claim status 'delivered' WITHOUT a delivery date "
                        "(data-integrity contradiction)"
                    )
                interp_16 += (
                    ". SLA/fulfillment-lag metrics silently skip these rows; separate in-flight, canceled and "
                    "unavailable orders from delivered ones instead of dropping them without a trace."
                )
                findings.append(
                    _create_domain_finding(
                        finding_id="ECM-FIND-16",
                        title="Missing Delivery Confirmation vs Order Status",
                        severity="warning" if (delivered_missing_date > 0 or missing_share >= 0.05) else "insight",
                        metric_name="missing_delivery_date_rows",
                        metric_value=missing_deliv_rows,
                        interpretation=interp_16,
                        recommended_action=(
                            "Report the delivery-date gap explicitly: exclude unfulfilled/canceled statuses from "
                            "delivery-promise analytics and investigate delivered-status rows lacking a delivery "
                            "confirmation timestamp before computing SLA breach rates."
                        ),
                        affected_columns=[c for c in (deliv_col, status_col) if c is not None],
                    )
                )

        # 16. Mandatory E-Commerce Field Missingness at ANY Ratio (ECM-FIND-17)
        # Round-5 real-data fix: the CORE 20% missingness screen is tuned for
        # wholesale column loss and missed telco's 11 blank TotalCharges
        # (0.16%), Olist's missing approved_at, etc. Mandatory commerce fields
        # (entity keys, order keys, monetary columns incl. `*Charges`, status,
        # purchase timestamps) are reported at any ratio — info-level below 20%.
        mandatory_gaps: list[dict[str, Any]] = []
        for col in profile.columns:
            if (
                _matches_any_token(col.name, _LEAKAGE_TOKENS)
                or _matches_any_token(col.name, _DELIVERED_DATE_TOKENS)
                or not _matches_any_token(col.name, _MANDATORY_MISSING_SCAN_TOKENS)
            ):
                continue
            missing_count = 0
            for r in rows:
                raw = r.get(col.name)
                if raw is None or (isinstance(raw, str) and raw.strip().lower() in _NULL_STRINGS):
                    missing_count += 1
            if missing_count > 0:
                mandatory_gaps.append(
                    {
                        "column": col.name,
                        "missing_rows": missing_count,
                        "missing_ratio": round(missing_count / len(rows), 4),
                    }
                )
        if mandatory_gaps:
            mandatory_gaps.sort(key=lambda g: (-g["missing_rows"], g["column"]))
            worst_ratio = max(g["missing_ratio"] for g in mandatory_gaps)
            gaps_txt = "; ".join(
                f"{g['column']}: {g['missing_rows']} missing ({g['missing_ratio']:.2%})"
                for g in mandatory_gaps[:5]
            )
            findings.append(
                _create_domain_finding(
                    finding_id="ECM-FIND-17",
                    title="Mandatory E-Commerce Field Missingness (Any-Ratio Scan)",
                    severity="warning" if worst_ratio >= 0.20 else "info",
                    metric_name="mandatory_field_missing_counts",
                    metric_value={"gaps": mandatory_gaps[:8], "rows_scanned": len(rows)},
                    interpretation=(
                        f"Mandatory commerce field(s) missing values at ANY ratio: {gaps_txt}. These are fields a "
                        "commerce analysis cannot proceed without (customer/order keys, monetary or value columns, "
                        "order status, purchase timestamps) — low counts were previously invisible under the 20% "
                        "wholesale-missingness threshold (e.g. telco's 11 blank TotalCharges at 0.16%)."
                    ),
                    recommended_action=(
                        "Treat these as structural record-level gaps, not random noise: backfill or drop the "
                        "affected rows explicitly (blank monetary strings usually mark zero-tenure or unprocessed "
                        "records) and never let them silently fall out of monetary aggregations."
                    ),
                    affected_columns=[g["column"] for g in mandatory_gaps[:5]],
                )
            )

        return findings

    def get_competition_insights(self, sub_domain: str) -> list[CompetitionInsight]:
        """Return competition-winning insights prioritized for the active e-commerce sub-domain."""
        insights = list(ECOMMERCE_COMPETITION_INSIGHTS)
        if sub_domain == "experimentation_ab_testing_and_promotions":
            insights.sort(key=lambda item: 0 if "CUPED" in item.winning_technique else 1)
        elif sub_domain == "customer_retention_clv_and_rfm":
            insights.sort(
                key=lambda item: 0
                if any(k in item.source_competition_or_benchmark for k in ("Google Analytics", "Olist"))
                else 1
            )
        return insights

    def get_step_by_step_workflow(self, sub_domain: str) -> list[str]:
        """Return step-by-step execution workflow for the sub-domain."""
        playbook = ECOMMERCE_PLAYBOOKS.get(sub_domain) or ECOMMERCE_PLAYBOOKS["customer_retention_clv_and_rfm"]
        return list(playbook["workflow"])
