"""Tabular dataset profiler that infers column types, statistics, and semantic tags.

Round 5 hygiene & disambiguation contract (real-data validation fixes):

* **Column-name hygiene** — a single leading UTF-8 BOM (``\\ufeff``, emitted by
  Excel/Windows CSV writers) is stripped from every column name exactly once at
  profiling time, so ``"\\ufeffamount"`` profiles as ``amount``.
* **String-value hygiene** — every string comparison in the profiler (null
  detection, numeric parsing, datetime detection, boolean detection) works on
  ``value.strip()``, so whitespace-padded tokens (``" ?"``, ``" N/A "``) are
  normalized before they are classified. Raw values are never mutated in place.
* **Target disambiguation (P0-4)** — the name-only ``target`` semantic tag is
  kept for backward compatibility, but the profiler now ALSO resolves a single
  best-guess target column by combining name tokens with VALUE evidence and
  publishes the result in ``DatasetProfile.metadata``:
  ``resolved_target`` (str | None), ``target_candidates`` (list[str], ranked),
  and ``target_resolution`` (structured evidence). Explicit caller metadata
  (``target_column`` / ``target`` / ``resolved_target``) always wins over
  inference. Domain engines should prefer ``metadata['resolved_target']``.
* **Test-partition column declaration (Fix wave 5, KC11 3.3)** — caller
  metadata may carry ``test_partition_columns`` (list[str]): the column names
  of the declared test/holdout partition. The train-only column screen
  (sota_stats) consumes it: fit-partition columns absent from that list are
  post-outcome/label-oracle candidates (KC11's Descript/Resolution, caught by
  presence, not by value). Explicit caller metadata travels unchanged on
  ``DatasetProfile.metadata`` — the same channel as ``target_column``.
* **Composite temporal axis (P1-8)** — when ``year`` + ``month`` + ``day``
  (optionally ``hour``/``minute``) columns coexist, they are recorded in
  ``metadata['composite_temporal_axis']`` so time-series engines can assemble
  the timestamp axis instead of treating the parts as plain numeric features.
* **Identifier-shape evidence (KC2 3.3)** — the name-evidenced ``identifier``
  semantic tag additionally requires identifier-SHAPED data (>= 90% distinct
  non-null values) once a column carries >= 20 values, so low-cardinality
  count/ordinal columns whose names merely contain an id-ish token (GMSC's
  ``NumberOf*`` delinquency counts) never take the tag; below 20 values (or
  for empty columns) the name-only evidence stands.  Identifier *dtype*
  inference is unchanged (see ``_identifier_shaped``).
* **Value-driven identifier tagging (KC6 Titanic, wave 3)** — a STRING-shaped
  column (``text``/``categorical`` dtype) with >= 90% distinct non-null values
  over >= 20 values is tagged ``identifier`` on VALUE evidence alone, no
  id-ish name required: KC6 measured the real 891-row Titanic mirror typing
  Name (100% unique, no id token) with no identifier tag, so the wave-2
  duplicate screen (tag-keyed) missed 66 duplicate groups / 193 rows and
  ``check`` blessed Name into the safe features.  Numeric columns keep the
  name-driven path only; Ticket (76.5% unique) and Cabin (72.5% of non-null)
  stay untagged by measurement.
"""

from __future__ import annotations

import math
import numbers
import re
from datetime import date, datetime
from typing import Any

from libs.harness_core.models import ColumnSchema, DatasetProfile

_ISO_DATE_RE = re.compile(
    r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$"
)
_SLASH_DATE_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}$")
_PERIOD_RE = re.compile(r"^\d{4}[-_]?([Qq][1-4]|[Mm]\d{2}|\d{2})$")
# ISO 8601 reduced-precision month periods ('1749-01' sunspots, '2025/3') —
# explicit so YYYY-MM strings are first-class temporal values (P1-8).
_YEAR_MONTH_RE = re.compile(r"^\d{4}[-/]\d{1,2}$")
# Dotted/scored numerics: the digit separator is not semantic (pm2.5 == pm2_5 == pm25).
_DIGIT_SEP_DIGIT_RE = re.compile(r"(?<=[0-9])[._](?=[0-9])")
# Byte-order mark emitted by Excel/Windows CSV writers; stripped once from names.
_BOM = "\ufeff"
_CURRENCY_SYMBOLS = "$€£¥₹"

# Common ISO 4217 codes accepted as a prefix ("USD 1,234.56") or suffix ("1.234,56 EUR").
_ISO_CURRENCY_CODES = frozenset(
    {
        "USD", "EUR", "GBP", "JPY", "INR", "BRL", "CAD", "AUD", "CHF", "CNY",
        "MXN", "ZAR", "SEK", "NOK", "DKK", "RUB", "SGD", "HKD", "KRW", "TRY",
        "AED", "SAR", "PLN", "CZK", "HUF", "NZD", "THB", "IDR", "MYR", "PHP",
        "VND", "ARS", "CLP", "COP", "PEN", "EGP", "NGN", "KES", "GHS", "MAD",
        "ILS", "RON", "BGN", "ISK", "UAH", "TWD",
    }
)

_ISO_CODE_PREFIX_RE = re.compile(r"^([A-Z]{3})\s+(.+)$")
_ISO_CODE_SUFFIX_RE = re.compile(r"^(.+?)\s+([A-Z]{3})$")

_NULL_STRINGS = {
    "",
    "-",
    "--",
    "null",
    "none",
    "nan",
    "n/a",
    "na",
    "#n/a",
    "nil",
    "missing",
    "undefined",
    ".",
}

_TEMPORAL_TOKENS = {
    "date",
    "time",
    "timestamp",
    "datetime",
    "dt",
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "quarter",
    "fiscal_period",
    "fiscal_year",
    "posting_date",
    "entry_date",
    "effective_date",
    "maturity_date",
    "origination_date",
    "as_of_date",
    "period",
    "vintage",
    "transactiondt",
    "budat",
    "bldat",
    "t_dat",
    "charttime",
    "dod",
    "po_date",
    "grn_date",
    "promised_date",
    "actual_delivery_date",
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "hire_date",
    "termination_date",
    "time_in_cycles",
    "wm_yr_wk",
}

_MONETARY_TOKENS = {
    "amount",
    "amnt",
    "amt",
    "price",
    "cost",
    "revenue",
    "sales",
    "income",
    "expense",
    "fee",
    "payment",
    "debit",
    "credit",
    "net_amount",
    "gross_amount",
    "tax_amount",
    "principal",
    "installment",
    "salary",
    "cash",
    "spend",
    "value_usd",
    "notional",
    "amt_credit",
    "amt_annuity",
    "amt_income_total",
    "amt_goods_price",
    "transactionamt",
    "dmbtr",
    "wrbtr",
    "payment_value",
    "gmv",
    "aov",
    "clv",
    "monthlyincome",
    "base_salary",
    "sell_price",
    "unit_price",
    "refund_amount",
    "billed_amount",
    "allowed_amount",
    "paid_amount",
    "severance_amount",
}

_BALANCE_TOKENS = {
    "balance",
    "bal",
    "ead",
    "exposure",
    "ending_balance",
    "opening_balance",
    "beginning_balance",
    "current_balance",
    "drawn_amount",
    "undrawn",
    "credit_limit",
    "limit",
    "carrying_value",
    "book_value",
    "reserve",
    "soh",
    "on_hand_inventory",
    "on_hand_qty",
    "safety_stock",
    "reorder_point",
    "rop",
}

_IDENTIFIER_TOKENS = {
    "id",
    "uid",
    "uuid",
    "guid",
    "key",
    "code",
    "number",
    "num",
    "no",
    "acct_id",
    "account_id",
    "customer_id",
    "client_id",
    "loan_id",
    "transaction_id",
    "txn_id",
    "journal_id",
    "je_id",
    "invoice_id",
    "vendor_id",
    "entity_id",
    "series_id",
    "store_id",
    "item_id",
    "sku",
    "sku_id",
    "sk_id_curr",
    "transactionid",
    "belnr",
    "hkont",
    "bukrs",
    "hadm_id",
    "subject_id",
    "icustay_id",
    "patient_id",
    "encounter_id",
    "mrn",
    "npi",
    "unit_number",
    "machine_id",
    "warehouse_id",
    "supplier_id",
    "shipment_id",
    "po_number",
    "employee_id",
    "emp_id",
    "employeenumber",
    "order_id",
    "cart_id",
    "session_id",
    "product_id",
    "article_id",
    "journal_entry_id",
    "control_id",
    "sample_item_id",
    "close_task_id",
}

_RATE_OR_RATIO_TOKENS = {
    "rate",
    "ratio",
    "pct",
    "percent",
    "percentage",
    "margin",
    "roe",
    "roa",
    "nim",
    "dti",
    "ltv",
    "pd",
    "lgd",
    "apr",
    "interest_rate",
    "coupon",
    "spread",
    "yield",
    "utilization",
    "churn_rate",
    "growth",
    "discount_rate",
    "compa_ratio",
    "percentsalaryhike",
    "scrap_rate",
    "defect_rate",
    "oee",
    "conversion_rate",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
}

_STATUS_TOKENS = {
    "status",
    "state",
    "stage",
    "flag",
    "type",
    "category",
    "grade",
    "rating",
    "segment",
    "tier",
    "class",
    "delinquency_status",
    "approval_status",
    "reconciled",
    "is_manual",
    "channel",
    "shkzg",
    "productcd",
    "discharge_disposition",
    "ab_variant",
    "experiment_variant",
    "overtime",
    "department",
    "job_level",
    "joblevel",
    "otif_flag",
    "stockout_flag",
}

_TARGET_TOKENS = {
    "target",
    "label",
    "y",
    "is_fraud",
    "isfraud",
    "fraud",
    "default",
    "is_default",
    "default_flag",
    "charged_off",
    "churn",
    "anomaly",
    "is_anomaly",
    "restatement",
    "material_weakness",
    "sepsislabel",
    "hospital_expire_flag",
    "readmitted_30d",
    "in_hospital_mortality",
    "rul",
    "remaining_useful_life",
    "response",
    "attrition",
    "is_attrited",
    "reordered",
    "certification_passed",
    "course_completed",
    "death_event",
    "censored_flag",
    "attrition_label",
}

# --------------------------------------------------------------------------------------
# P0-4 target disambiguation (Round 5)
#
# The name-only 'target' semantic tag above is LEGACY: it hijacked real datasets
# where an outcome-ish NAME sat on a feature column (banking 'default' — a credit
# history feature; HR 'Hit target' — a performance feature) and poisoned three
# core engines (IV, imbalance, leakage) with a wrong target. The resolver below
# keeps the tag untouched (backward compatibility) but additionally requires
# VALUE evidence before a column can become the *resolved* target, and prefers
# explicit outcome-ish names when several candidates survive.
# --------------------------------------------------------------------------------------

#: Resolver-only candidate tokens (NOT fed to the semantic 'target' tag):
#: 'class' (UCI Adult), 'status' (loan_status), 'absenteeism' (UCI Absenteeism's
#: 'Absenteeism time in hours' outcome).
_TARGET_RESOLVER_EXTRA_TOKENS = frozenset(
    {"class", "status", "absenteeism", "converted", "churned", "is_churned", "purchased", "outcome"}
)
#: Candidate name pool = target tokens + resolver extras.
_TARGET_CANDIDATE_TOKENS = frozenset(_TARGET_TOKENS) | _TARGET_RESOLVER_EXTRA_TOKENS
#: Explicit outcome-ish names preferred when ranking multiple candidates
#: (feature-named candidates like 'default' lose to these).
_TARGET_OUTCOME_NAME_TOKENS = frozenset(
    {"y", "target", "label", "class", "status", "attrition"}
)
#: Multi-class categorical outcomes are allowed up to this cardinality.
_TARGET_MAX_CATEGORICAL_CARDINALITY = 12
#: A single value covering >= 95% of rows is a degenerate distribution.
_TARGET_DEGENERATE_TOP_SHARE = 0.95
#: Sparse (count/skew) numeric outcomes need this zero share ...
_TARGET_SPARSE_ZERO_SHARE = 0.20
#: ... or concentration: integer-valued, low-cardinality, one dominant value.
_TARGET_CONCENTRATION_SHARE = 0.20

#: Composite date-part names (exact canonical match) for P1-8.
_DATE_PART_NAMES = ("year", "month", "day", "hour", "minute")

# --------------------------------------------------------------------------------------
# Identifier-shape evidence (KC2 3.3, docs/research/2026-practitioner-research/
# kaggle-reality-check/KC2_give_me_some_credit.md):
#
# The name-only identifier tag misfired on AgentML Studio's HOME dataset: all
# five GMSC low-cardinality count columns (NumberOfTime30-59DaysPastDueNotWorse,
# NumberOfTimes90DaysLate, NumberRealEstateLoansOrLines,
# NumberOfTime60-89DaysPastDueNotWorse, NumberOfDependents — ~13 distinct
# counts across 150,000 rows) matched the bare 'number' identifier token and
# were tagged 'identifier', so `prep suggest` proposed grouping the split by a
# DELINQUENCY COLUMN.  A column now needs identifier-SHAPED data as well as an
# identifier-ish name: near-unique values (>= 90% distinct of the non-null
# values).  With fewer than _IDENTIFIER_SHAPE_MIN_ROWS values the shape is
# unmeasurable (2 duplicated rows cannot distinguish a broken PK from a count
# column), so name evidence stands there — the regime every tiny fixture and
# empty id-named column lives in.  Legit identifiers keep the tag: Ames `Id`
# and clinical `patient_id` are 100% unique; a repeated `customer_id` keeps its
# identifier *dtype* (name-driven, unchanged) which every dtype-or-tag consumer
# (entity-panel detection, PK findings, EDA entity) already keys on.
# --------------------------------------------------------------------------------------

#: Minimum distinct-value share of a column's non-null values for the
#: name-evidenced 'identifier' semantic tag (the "near-cardinality-equals-rows"
#: rule; KC2 measured the misfire columns at ~0.01%).
_IDENTIFIER_MIN_UNIQUE_RATIO = 0.90
#: Below this many non-null values the data cannot testify about shape, so the
#: name-only tag stands (small-n fixtures; an empty id-named column).
_IDENTIFIER_SHAPE_MIN_ROWS = 20
# Wave 3 (KC6 Titanic, docs/research/2026-practitioner-research/
# kaggle-reality-check/KC6_higgs_titanic.md): the identifier tag is only as
# good as the tagging. On the real 891-row mirror the profiler typed Name
# (891/891 unique) as text/categorical with NO identifier tag, Ticket
# (681/891 = 76.5% unique) as plain categorical and Cabin (148 unique of 204
# non-null = 72.5%) likewise — so the wave-2 dup screen (which keys on the
# identifier tag) stayed silent on 66 duplicate groups / 193 rows (21.7%) with
# 16 conflicting-label groups, and `check` blessed all three famous traps into
# "Safe features (10)". A string/text column whose DATA is near-unique
# (>= _IDENTIFIER_MIN_UNIQUE_RATIO distinct of its >= 20 non-null values) now
# takes the identifier tag on VALUE evidence alone, no id-ish name required —
# the same shape bar the name-driven path already uses (KC2), extended to
# nameless string columns. Length-distribution sanity: free-text narrative is
# rarely >= 90% unique (real notes repeat phrases, templates and boilerplate),
# so the uniqueness bar itself keeps long-text out; a genuinely near-unique
# notes column IS a per-row key for every downstream consumer either way.
# Numeric columns are deliberately untouched (numeric IDs keep the name-driven
# dtype path; KC6 measured Ticket at 76.5% and Cabin at 72.5% non-null — both
# below the bar and stay untagged, documented non-targets).


def _is_null(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, numbers.Real) and not isinstance(val, bool):
        try:
            fval = float(val)
        except (TypeError, ValueError, OverflowError):
            return False
        if math.isnan(fval) or math.isinf(fval):
            return True
        return False
    if isinstance(val, str) and val.strip().lower() in _NULL_STRINGS:
        return True
    return False


def parse_dirty_numeric(val: Any) -> float | None:
    """Parse a clean or dirty formatted numeric value (currency, commas, accounting parentheses, percentages)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, numbers.Real):
        fval = float(val)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if not isinstance(val, str):
        return None

    s = val.strip()
    if not s or s.lower() in _NULL_STRINGS:
        return None

    is_negative = False
    # Accounting negative parentheses e.g. "(450.00)" or "($1,250.50)"
    if s.startswith("(") and s.endswith(")"):
        is_negative = True
        s = s[1:-1].strip()

    # ISO currency codes as prefix ("USD 1,250.50") or suffix ("1.234,56 EUR").
    iso_match = _ISO_CODE_PREFIX_RE.match(s)
    if iso_match and iso_match.group(1) in _ISO_CURRENCY_CODES:
        s = iso_match.group(2).strip()
    else:
        iso_match = _ISO_CODE_SUFFIX_RE.match(s)
        if iso_match and iso_match.group(2) in _ISO_CURRENCY_CODES:
            s = iso_match.group(1).strip()

    # Brazilian Real prefix/suffix ("R$ 1.234,56" / "1.234,56 R$").
    if s[:2].upper() == "R$":
        s = s[2:].strip()
    elif s[-2:].upper() == "R$":
        s = s[:-2].strip()

    if s.startswith("-"):
        is_negative = not is_negative
        s = s[1:].strip()
    elif s.startswith("+"):
        s = s[1:].strip()

    # Strip currency symbols at start or end
    s = s.strip(_CURRENCY_SYMBOLS).strip()
    if s.startswith("-"):
        is_negative = not is_negative
        s = s[1:].strip()

    # Strip trailing percentage sign
    if s.endswith("%"):
        s = s[:-1].strip()

    # Strip again if currency symbol was inside parens/signs
    s = s.strip(_CURRENCY_SYMBOLS).strip()

    # Mixed European ("1.234,56") vs US ("1,234.56") separators: the rightmost
    # separator is the decimal mark when both are present (mirrors banking's fix).
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    else:
        # Remove thousands separator commas
        s = s.replace(",", "")
    if not s:
        return None

    try:
        num = float(s)
        if math.isnan(num) or math.isinf(num):
            return None
        return -num if is_negative else num
    except ValueError:
        return None


def coerce_numeric_values(values: list[Any] | tuple[Any, ...] | None) -> tuple[list[float], int]:
    """Defensively coerce a column of raw values to floats for gate input (P0-3).

    Returns ``(numeric_list, unparsable_count)`` where:

    * ``numeric_list`` — every value that parsed via :func:`parse_dirty_numeric`
      (handles currency, thousands separators, parentheses negatives, EU commas);
    * ``unparsable_count`` — values that were PRESENT but did not parse as
      numbers (``'?'``, ``'abc'``, booleans, lists, ...).

    Null/missing values (``None``/``NaN``/``''``/``'N/A'``/``'-'`` ...) are
    neither parsed nor counted as unparsable: missingness is a separate gate
    concern, and ``len(values) - len(numeric_list) - unparsable_count`` gives
    the null count if a gate needs it.

    Fail-loud gate policy (Round 5, documented in ``BaseIndustryHarness``):
    a domain gate whose input column exists but is majority-unparseable
    (``unparsable_count`` > half of the present values) must FAIL loudly —
    "input column unparseable — cannot certify compliance" — never silently
    skip the check. Real-data motivation: CKD ``?`` strings coerced ``age`` to
    strings and the age>89 PHI screen silently skipped despite a 90-year-old
    patient. Gates should parse their inputs with this helper and treat a
    majority-unparseable column as a hard failure, not as "no data".
    """
    numeric_list: list[float] = []
    unparsable_count = 0
    for val in values or []:
        if _is_null(val):
            continue
        parsed = parse_dirty_numeric(val)
        if parsed is None:
            unparsable_count += 1
        else:
            numeric_list.append(parsed)
    return numeric_list, unparsable_count


def _is_boolean_value(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, str) and val.strip().lower() in {"true", "false", "yes", "no"}:
        return True
    return False


def _is_numeric_value(val: Any) -> bool:
    return parse_dirty_numeric(val) is not None


def _is_datetime_value(val: Any) -> bool:
    if isinstance(val, (datetime, date)):
        return True
    if isinstance(val, str):
        s = val.strip()
        if (
            _ISO_DATE_RE.match(s)
            or _SLASH_DATE_RE.match(s)
            or _PERIOD_RE.match(s)
            or _YEAR_MONTH_RE.match(s)
        ):
            return True
    return False


def _tokenize_column_name(name: str) -> set[str]:
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    parts = [p for p in re.split(r"[^a-z0-9]+", normalized) if p]
    tokens = set(parts)
    tokens.add(normalized.strip("_"))
    tokens.add(name.lower().strip())
    for i in range(len(parts) - 1):
        tokens.add(f"{parts[i]}_{parts[i + 1]}")
    for i in range(len(parts) - 2):
        tokens.add(f"{parts[i]}_{parts[i + 1]}_{parts[i + 2]}")
    # P1-7 shared canonical rule: dotted/scored numerics contribute their
    # canonical squashed token (pm2.5 / PM2_5 -> 'pm25') so every layer agrees.
    tokens |= dotted_numeric_aliases(name)
    return tokens


def canonical_token(name: str) -> str:
    """Return the ONE canonical token for a column name (P1-7 shared tokenizer).

    Rule (shared by the profiler, the router, and domain regex consumers):
    lowercase, strip the BOM and outer whitespace, squash dotted/scored
    numerics (``pm2.5`` / ``PM2_5`` / ``Pm25`` -> ``pm25``), then drop all
    remaining non-alphanumerics (``'Hit target'`` -> ``hittarget``). Two column
    names with the same canonical token are the same semantic token regardless
    of spelling, casing, or dotted-numeric convention.
    """
    lowered = str(name).replace(_BOM, "").strip().lower()
    squashed = _DIGIT_SEP_DIGIT_RE.sub("", lowered)
    return re.sub(r"[^a-z0-9]+", "", squashed)


def dotted_numeric_aliases(name: str) -> set[str]:
    """Canonical token aliases for dotted/scored numerics in a column name.

    Only names that actually contain a digit-separator-digit pattern
    (``2.5``, ``2_5``) contribute aliases, so ordinary snake_case names are
    untouched: ``pm2.5`` -> {``pm25``}, ``PM2_5`` -> {``pm25``}, ``Pm25`` ->
    {} (already canonical), ``loan_amnt`` -> {} (no digit separator).
    """
    lowered = str(name).replace(_BOM, "").strip().lower()
    if not _DIGIT_SEP_DIGIT_RE.search(lowered):
        return set()
    squashed = _DIGIT_SEP_DIGIT_RE.sub("", lowered)
    parts = [p for p in re.split(r"[^a-z0-9]+", squashed) if p]
    if not parts:
        return set()
    aliases = {re.sub(r"[^a-z0-9]+", "", squashed)}
    aliases.update(parts)
    for i in range(len(parts) - 1):
        aliases.add(f"{parts[i]}_{parts[i + 1]}")
    return aliases


def _identifier_shaped(non_null_values: list[Any], unique_count: int) -> bool:
    """True when the column's DATA corroborates the identifier role (KC2 3.3).

    An identifier-shaped column is near-unique: >= _IDENTIFIER_MIN_UNIQUE_RATIO
    of its non-null values are distinct (Ames ``Id``, ``patient_id``, surrogate
    keys).  With fewer than _IDENTIFIER_SHAPE_MIN_ROWS non-null values the
    shape is statistically meaningless — two duplicated rows are both a broken
    PK and a count column — so the name-only evidence stands; ``unique_count``
    is then not consulted.  Low-cardinality count/ordinal columns (GMSC's
    ``NumberOf*`` delinquency counts, ~13 distinct of 150,000 rows) return
    False and never take the 'identifier' semantic tag.
    """
    n = len(non_null_values)
    if n < _IDENTIFIER_SHAPE_MIN_ROWS:
        return True
    return unique_count / n >= _IDENTIFIER_MIN_UNIQUE_RATIO


def _infer_semantic_tags(
    col_name: str,
    inferred_dtype: str,
    non_null_values: list[Any],
    unique_count: int,
    total_rows: int,
) -> list[str]:
    tags: list[str] = []
    tokens = _tokenize_column_name(col_name)
    lower_name = col_name.lower()

    # Target recognition first: a column recognized as a TARGET must not also be
    # tagged temporal (e.g. 'default_payment_next_month' contains the 'month' token).
    is_target = bool(
        (tokens & _TARGET_TOKENS)
        or any(
            k in lower_name
            for k in (
                "target",
                "is_fraud",
                "isfraud",
                "is_default",
                "default_flag",
                "label",
                "is_anomaly",
                "sepsislabel",
                "hospital_expire_flag",
                "readmitted",
                "attrition",
            )
        )
    )

    if (
        not is_target
        and (
            inferred_dtype == "datetime"
            or (tokens & _TEMPORAL_TOKENS)
            or any(lower_name.endswith(s) for s in ("_date", "_dt", "_time", "_ts", "_at", "_period", "timestamp"))
        )
    ):
        tags.append("temporal")

    if (tokens & _BALANCE_TOKENS) or "balance" in lower_name or "exposure" in lower_name or "inventory" in lower_name:
        tags.append("balance")

    if (
        (tokens & _MONETARY_TOKENS)
        or lower_name.startswith("amt_")
        or any(
            k in lower_name
            for k in ("amount", "amt", "debit", "credit", "revenue", "expense", "price", "cost", "salary", "income", "gmv")
        )
    ):
        tags.append("monetary")

    if (
        (tokens & _RATE_OR_RATIO_TOKENS)
        or any(
            # Note: 'oee' intentionally excluded here — as a bare substring it false-matches
            # inside words like 'emploee_id'; the token-set check above covers real OEE columns.
            k in lower_name
            for k in ("_rate", "_ratio", "_pct", "margin", "dti", "ltv", "utilization", "compa_ratio")
        )
        or (
            non_null_values
            and all(isinstance(v, str) and v.strip().endswith("%") for v in non_null_values if isinstance(v, str))
            and any(isinstance(v, str) and v.strip().endswith("%") for v in non_null_values)
        )
    ):
        tags.append("rate_or_ratio")

    if (
        (
            inferred_dtype == "identifier"
            or (tokens & _IDENTIFIER_TOKENS)
            or lower_name.startswith("sk_id_")
            or lower_name.endswith(("_id", "_uid", "_key", "_code", "_num", "_no", "_uuid", "number"))
        )
        and _identifier_shaped(non_null_values, unique_count)
    ):
        tags.append("identifier")

    # Wave 3 (KC6 Titanic): value-driven identifier tagging. The name-evidenced
    # branch above stays the only path for numeric columns; a STRING-shaped
    # column (text/categorical dtype) whose values are near-unique takes the
    # tag on the data alone — KC6's measured blind spot was Name, 100% unique
    # with no id-ish token in its name. Same _identifier_shaped uniqueness bar
    # (>= 90% distinct of non-null, >= 20 values) so the two paths can never
    # disagree about what "identifier-shaped" means; the explicit >=20-value
    # floor keeps small-n columns on name evidence exactly as before (the
    # shape of 6 unique strings testifies about nothing).
    if (
        "identifier" not in tags
        and inferred_dtype in ("text", "categorical")
        and len(non_null_values) >= _IDENTIFIER_SHAPE_MIN_ROWS
        and _identifier_shaped(non_null_values, unique_count)
    ):
        tags.append("identifier")

    if (tokens & _STATUS_TOKENS) or any(
        lower_name.endswith(s) for s in ("_status", "_state", "_stage", "_flag", "_type", "_grade", "_rating", "_variant")
    ):
        tags.append("status")

    if is_target:
        tags.append("target")

    return list(dict.fromkeys(tags))


def _infer_dtype(
    col_name: str,
    non_null_values: list[Any],
    unique_count: int,
    total_rows: int,
) -> str:
    tokens = _tokenize_column_name(col_name)
    lower_name = col_name.lower()

    is_id_named = bool(
        (
            tokens
            & {
                "id",
                "uid",
                "uuid",
                "guid",
                "acct_id",
                "account_id",
                "customer_id",
                "loan_id",
                "txn_id",
                "transaction_id",
                "transactionid",
                "je_id",
                "journal_id",
                "invoice_id",
                "sk_id_curr",
                "belnr",
                "hkont",
                "hadm_id",
                "subject_id",
                "icustay_id",
                "patient_id",
                "encounter_id",
                "mrn",
                "npi",
                "employee_id",
                "emp_id",
                "employeenumber",
                "order_id",
                "cart_id",
                "session_id",
                "product_id",
                "article_id",
                "sku_id",
                "warehouse_id",
                "supplier_id",
                "shipment_id",
                "machine_id",
                "unit_number",
            }
        )
        or lower_name.startswith("sk_id_")
        or lower_name.endswith(("_id", "_uid", "_uuid", "_guid", "_key", "_number", "_num"))
    )

    if not non_null_values:
        if tokens & _TEMPORAL_TOKENS or lower_name.endswith(("_date", "_dt", "_time", "_ts", "timestamp")):
            return "datetime"
        if is_id_named or (tokens & _IDENTIFIER_TOKENS) or lower_name.endswith(("_code",)):
            return "identifier"
        if (tokens & _MONETARY_TOKENS) or (tokens & _BALANCE_TOKENS) or (tokens & _RATE_OR_RATIO_TOKENS) or lower_name.startswith("amt_"):
            return "numeric"
        return "categorical"

    if all(_is_boolean_value(v) for v in non_null_values):
        return "boolean"

    if all(_is_datetime_value(v) for v in non_null_values) or (
        (tokens & _TEMPORAL_TOKENS or lower_name.endswith(("_date", "_dt", "_time", "timestamp")))
        and not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null_values)
        and sum(1 for v in non_null_values if _is_datetime_value(v)) >= max(1, int(0.8 * len(non_null_values)))
    ):
        return "datetime"

    if all(_is_numeric_value(v) for v in non_null_values):
        if is_id_named and all(isinstance(v, (int, str)) for v in non_null_values):
            return "identifier"
        return "numeric"

    if is_id_named:
        return "identifier"

    str_values = [str(v) for v in non_null_values]
    avg_len = sum(len(s) for s in str_values) / len(str_values)
    max_words = max((len(s.split()) for s in str_values), default=1)

    if avg_len > 45 or max_words >= 7 or any(k in lower_name for k in ("memo", "description", "narrative", "comment", "notes", "text")):
        return "text"

    if total_rows >= 5 and unique_count == len(non_null_values) and all(len(s.split()) == 1 for s in str_values):
        if any(ch.isdigit() for s in str_values for ch in s):
            return "identifier"

    return "categorical"


def _safe_value_counts(values: list[Any]) -> dict[Any, int]:
    """Count value frequencies, falling back to repr() for unhashable values."""
    counts: dict[Any, int] = {}
    for v in values:
        try:
            key = v
            hash(key)
        except TypeError:
            key = repr(v)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _target_name_evidence(col_name: str) -> dict[str, Any] | None:
    """Name-side target-candidate evidence (P0-4). None = not a candidate."""
    tokens = _tokenize_column_name(col_name)
    if not (tokens & _TARGET_CANDIDATE_TOKENS):
        return None
    return {
        "matched_tokens": sorted(tokens & _TARGET_CANDIDATE_TOKENS),
        "outcome_name": bool(tokens & _TARGET_OUTCOME_NAME_TOKENS),
    }


def _target_value_evidence(
    non_null_values: list[Any],
    unique_count: int,
) -> dict[str, Any] | None:
    """Value-side target-candidate evidence (P0-4). None = rejected.

    A column passes only if its values look like an outcome:

    * **binary** — exactly 2 distinct values (0/1, yes/no, True/False, ...);
      both classes present by construction (plausible event rate);
    * **categorical** — string/categorical with 2 < cardinality <= 12 and a
      non-degenerate distribution (top value < 95% of rows);
    * **count** — non-negative sparse numeric (>= 20% exact zeros, e.g. the
      zero-inflated 'Absenteeism time in hours' skew target) or a concentrated
      integer count outcome.

    A column that is predominantly a NON-SPARSE numeric-like feature (dense
    continuous floats such as HR 'Hit target') is REJECTED — it must never be
    resolved as the target. Single-valued (degenerate) columns are rejected too.
    """
    n = len(non_null_values)
    if n == 0 or unique_count < 2:
        return None

    counts = _safe_value_counts(non_null_values)
    top_share = max(counts.values()) / n

    if unique_count == 2:
        return {
            "kind": "binary",
            "kind_rank": 0,
            "event_rate": round(min(counts.values()) / n, 4),
            "top_share": round(top_share, 4),
            "unique_count": unique_count,
        }

    numeric_vals: list[float] = []
    numeric_ok = True
    for v in non_null_values:
        parsed = parse_dirty_numeric(v)
        if parsed is None:
            numeric_ok = False
            break
        numeric_vals.append(parsed)

    if numeric_ok:
        if min(numeric_vals) < 0:
            return None  # signed continuous feature, never a count outcome
        zero_share = sum(1.0 for x in numeric_vals if x == 0.0) / n
        all_integers = all(abs(x - round(x)) < 1e-9 for x in numeric_vals)
        sparse_count = zero_share >= _TARGET_SPARSE_ZERO_SHARE or (
            all_integers
            and unique_count <= max(3, n // 4)
            and top_share >= _TARGET_CONCENTRATION_SHARE
        )
        if not sparse_count:
            # Predominantly non-sparse numeric-like feature: reject outright.
            return None
        return {
            "kind": "count",
            "kind_rank": 2,
            "zero_share": round(zero_share, 4),
            "event_rate": round(1.0 - top_share, 4),
            "top_share": round(top_share, 4),
            "unique_count": unique_count,
        }

    if (
        unique_count <= _TARGET_MAX_CATEGORICAL_CARDINALITY
        and top_share <= _TARGET_DEGENERATE_TOP_SHARE
    ):
        return {
            "kind": "categorical",
            "kind_rank": 1,
            "event_rate": round(1.0 - top_share, 4),
            "top_share": round(top_share, 4),
            "unique_count": unique_count,
        }
    return None


def _detect_composite_temporal_axis(
    column_schemas: list[ColumnSchema],
) -> dict[str, Any] | None:
    """Detect coexisting date-part columns (year+month+day(+hour)(+minute)) — P1-8.

    Beijing-PM2.5-style exports split the timestamp into ``year`` / ``month`` /
    ``day`` / ``hour`` numeric columns; time-series engines need to know these
    form ONE composite temporal axis instead of four plain numeric features.
    Only exact canonical part names count ('DayOfWeek' is not 'day').
    """
    by_part: dict[str, str] = {}
    for col in column_schemas:
        canon = canonical_token(col.name)
        if canon in _DATE_PART_NAMES and canon not in by_part:
            by_part[canon] = col.name
    if not all(p in by_part for p in ("year", "month", "day")):
        return None
    parts = [p for p in _DATE_PART_NAMES if p in by_part]
    return {
        "parts": {p: by_part[p] for p in parts},
        "columns": [by_part[p] for p in parts],
    }


def _resolve_dataset_target(
    meta: dict[str, Any],
    candidate_records: list[dict[str, Any]],
    column_names: list[str],
) -> dict[str, Any]:
    """Pick the resolved target from ranked candidates; explicit metadata wins.

    Ranking (deterministic): explicit outcome-ish name first, then binary over
    categorical over count, then column order. Returns the metadata payload
    stored under ``target_resolution``.
    """
    known = set(column_names)
    explicit_target: str | None = None
    for key in ("resolved_target", "target_column", "target"):
        val = meta.get(key)
        if isinstance(val, str) and val in known:
            explicit_target = val
            break

    ranked = sorted(
        candidate_records,
        key=lambda c: (0 if c["outcome_name"] else 1, c["kind_rank"], c["index"]),
    )
    candidates = [c["column"] for c in ranked]

    if explicit_target is not None:
        resolved = explicit_target
        source = "explicit_metadata"
    elif ranked:
        resolved = ranked[0]["column"]
        source = "name_and_value_disambiguation"
    else:
        resolved = None
        source = "no_candidate_passed_value_evidence"

    return {
        "resolved": resolved,
        "source": source,
        "candidates": [
            {
                "column": c["column"],
                "kind": c["kind"],
                "outcome_name": c["outcome_name"],
                "matched_tokens": c["matched_tokens"],
                "event_rate": c["event_rate"],
            }
            for c in ranked
        ],
    }


def profile_tabular_data(
    dataset_name: str,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> DatasetProfile:
    """Inspect raw tabular rows, infer column types and semantic tags, and return a DatasetProfile.

    Beyond per-column schemas, the profiler publishes disambiguation metadata on
    ``DatasetProfile.metadata`` (Round 5): ``resolved_target`` /
    ``target_candidates`` / ``target_resolution`` (P0-4, explicit caller
    ``target_column``/``target``/``resolved_target`` metadata wins over
    inference), and ``composite_temporal_axis`` when year+month+day(+hour)
    date-part columns coexist (P1-8).
    """
    meta = dict(metadata) if metadata else {}
    safe_rows = [r for r in (rows or []) if isinstance(r, dict)]
    row_count = len(safe_rows)

    col_names: list[str] = []
    col_raw_keys: dict[str, Any] = {}
    seen_cols: set[str] = set()
    for row in safe_rows:
        for k in row.keys():
            # Dict keys may legally be non-strings (int, tuple, ...); profile under a
            # string display name but remember the raw key so values stay reachable.
            # P1-6: strip exactly one leading BOM from string keys (Excel CSV writes).
            if isinstance(k, str):
                display = k[1:] if k.startswith(_BOM) else k
            else:
                display = str(k)
            if display not in seen_cols:
                seen_cols.add(display)
                col_names.append(display)
                col_raw_keys[display] = k

    if not col_names and "columns" in meta and isinstance(meta["columns"], list):
        for col_item in meta["columns"]:
            col_key: Any = None
            if isinstance(col_item, str):
                col_key = col_item
            elif isinstance(col_item, dict) and "name" in col_item:
                col_key = col_item["name"] if isinstance(col_item["name"], str) else str(col_item["name"])
            if isinstance(col_key, str):
                col_key = col_key[1:] if col_key.startswith(_BOM) else col_key
            if col_key is not None and col_key not in seen_cols:
                seen_cols.add(col_key)
                col_names.append(col_key)
                col_raw_keys[col_key] = col_key

    column_schemas: list[ColumnSchema] = []
    target_candidate_records: list[dict[str, Any]] = []
    for col_name in col_names:
        raw_key = col_raw_keys.get(col_name, col_name)
        if raw_key == col_name:
            raw_values = [row.get(col_name) for row in safe_rows]
        else:
            raw_values = [row.get(raw_key) if raw_key in row else row.get(col_name) for row in safe_rows]
        null_count = sum(1 for v in raw_values if _is_null(v))
        non_null_values = [v for v in raw_values if not _is_null(v)]

        null_ratio = round(null_count / row_count, 4) if row_count > 0 else 0.0

        unique_keys: set[Any] = set()
        sample_values: list[Any] = []
        for v in non_null_values:
            try:
                key = v
                hash(key)
            except TypeError:
                key = repr(v)
            if key not in unique_keys:
                unique_keys.add(key)
                if len(sample_values) < 5:
                    sample_values.append(v)

        unique_count = len(unique_keys)
        inferred_dtype = _infer_dtype(col_name, non_null_values, unique_count, row_count)
        semantic_tags = _infer_semantic_tags(
            col_name, inferred_dtype, non_null_values, unique_count, row_count
        )

        # P0-4: name tokens + value evidence -> ranked target candidates.
        name_ev = _target_name_evidence(col_name)
        if name_ev is not None:
            value_ev = _target_value_evidence(non_null_values, unique_count)
            if value_ev is not None:
                target_candidate_records.append(
                    {
                        "column": col_name,
                        "index": len(column_schemas),
                        "outcome_name": name_ev["outcome_name"],
                        "matched_tokens": name_ev["matched_tokens"],
                        **value_ev,
                    }
                )

        column_schemas.append(
            ColumnSchema(
                name=col_name,
                dtype=inferred_dtype,
                null_ratio=null_ratio,
                unique_count=unique_count,
                sample_values=sample_values,
                semantic_tags=semantic_tags,
            )
        )

    # P0-4: publish the disambiguated target for domain engines.
    target_resolution = _resolve_dataset_target(meta, target_candidate_records, col_names)
    meta["target_candidates"] = [c["column"] for c in target_resolution["candidates"]]
    meta["resolved_target"] = target_resolution["resolved"]
    meta["target_resolution"] = target_resolution

    # P1-8: composite date-part axis (year+month+day(+hour)) metadata.
    composite_axis = _detect_composite_temporal_axis(column_schemas)
    if composite_axis is not None:
        meta["composite_temporal_axis"] = composite_axis

    return DatasetProfile(
        dataset_name=dataset_name,
        row_count=row_count,
        column_count=len(column_schemas),
        columns=column_schemas,
        metadata=meta,
    )
