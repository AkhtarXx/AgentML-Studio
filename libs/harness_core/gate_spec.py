"""Declarative gate specification models + evidence-row capture plumbing (A2-lite).

Companion design document: ``docs/swarm/declarative_gates_spec.md``.

This module is the safe, un-wired seed of the declarative gate engine: the
``GateSpec`` model (column-pattern-scoped checks declared as data, convergent with
Great Expectations Expectations / deequ DQDL / pandera Checks) plus the
``capture_evidence_rows`` helper that failing-row evidence will use when gates
migrate. NOTHING in this module is consumed by any domain harness yet — domains
keep their hand-coded ``evaluate_quality_gates`` until the phased migration in the
spec document runs, so existing gate_ids and the 145-dataset benchmark stay green.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.models import DatasetProfile

#: Sentinel replacing redacted PHI/PII values in captured evidence rows.
REDACTED = "[REDACTED]"

#: Sentinel replacing HIPAA age > 89 values (Safe Harbor requires aggregation to "90+").
AGE_90_PLUS = "[AGE_90+]"

_MAX_CAPTURED_STRING_LEN = 80

# Column-name tokens marking direct identifiers / PHI-PII (HIPAA Safe Harbor's 18
# identifier categories, name-matched conservatively: over-redaction is safe,
# under-redaction is not).
_PHI_PII_COLUMN_TOKENS: tuple[str, ...] = (
    "ssn",
    "social_security",
    "patient_name",
    "first_name",
    "last_name",
    "full_name",
    "patient_id",
    "subject_id",
    "member_id",
    "medical_record",
    "mrn",
    "beneficiary",
    "dob",
    "date_of_birth",
    "birth_date",
    "email",
    "phone",
    "contact",
    "mobile",
    "fax",
    "address",
    "license",
    "passport",
    "account_number",
    "credit_card",
    "card_number",
    "ip_address",
    "device_id",
    "vehicle",
    "biometric",
    "photo",
    "url",
    "zip",
    "postal",
    "postcode",
)

# Word-anchored "age" pattern: matches `age`, `patient_age`, `age_years` but NOT
# `mortgage_amount` (the reason a bare substring rule cannot be used here).
_AGE_COLUMN_RE = re.compile(r"(?:^|[_\s\-])age(?:[_\s\-]|$)", re.IGNORECASE)
# camelCase `PatientAge` / `ageYears` (case-sensitive, so `average` stays out).
_AGE_CAMEL_RE = re.compile(r"(?:(?<=[a-z])Age(?![a-z])|^age(?=[A-Z]))")


def is_age_column(column_name: str) -> bool:
    return bool(_AGE_COLUMN_RE.search(column_name) or _AGE_CAMEL_RE.search(column_name))

# Value-level PHI patterns applied to string values in ANY column (identifier
# values frequently leak through generically named columns like `contact`).
_PHI_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\d{3}-\d{2}-\d{4}$"),  # SSN
    re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),  # email
    re.compile(r"^(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}$"),  # phone
    re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$"),  # IPv4
    re.compile(r"^\d(?:[ -]?\d){12,18}$"),  # credit-card-like digit runs (13-19 digits)
)


# Identifiers buried in free text ("call john@x.com", "ssn 123-45-6789").
_PHI_EMBEDDED_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+|\b\d{3}-\d{2}-\d{4}\b")


def _column_is_phi(column_name: str) -> bool:
    """Conservative name-based PHI/PII column classification (substring match)."""
    lowered = column_name.lower()
    return any(token in lowered for token in _PHI_PII_COLUMN_TOKENS)


def _jsonable(value: Any) -> Any:
    """Coerce an arbitrary cell value into a small, JSON-serializable evidence value."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        # Non-finite floats are not valid JSON; keep the payload serializable.
        return value if math.isfinite(value) else str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = value if isinstance(value, str) else str(value)
    if len(text) > _MAX_CAPTURED_STRING_LEN:
        text = text[:_MAX_CAPTURED_STRING_LEN] + "..."
    return text


def redact_value(value: Any, column_name: str | None = None, redact: bool = True) -> Any:
    """Return an evidence-safe version of ``value``.

    Rules (applied only when ``redact`` is True):
      1. Column-name rule — any column whose name matches a PHI/PII token is fully
         redacted, whatever the value.
      2. Age rule — numeric values > 89 in `*age*`-named columns become
         ``AGE_90_PLUS`` (HIPAA Safe Harbor aggregation).
      3. Value rule — string values that LOOK like direct identifiers (SSN, email,
         phone, IPv4, card number) are redacted in any column.
    """
    if not redact:
        return _jsonable(value)
    if column_name is not None and _column_is_phi(column_name):
        return REDACTED
    if column_name is not None and not isinstance(value, bool) and is_age_column(column_name):
        try:
            if float(value) > 89:  # strings like "95" count too
                return AGE_90_PLUS
        except (TypeError, ValueError):
            pass
    if isinstance(value, str) and (
        any(p.match(value.strip()) for p in _PHI_VALUE_PATTERNS) or _PHI_EMBEDDED_RE.search(value)
    ):
        return REDACTED
    return _jsonable(value)


def capture_evidence_rows(
    rows: list[dict[str, Any]] | None,
    affected_columns: list[str],
    redact: bool = True,
    max_rows: int = 5,
) -> list[dict[str, Any]]:
    """Capture up to ``max_rows`` offender rows limited to ``affected_columns``.

    Intended consumers: future declarative gates (and, during migration, hand-coded
    gates) storing failing-row evidence inside the existing
    ``GateCheckResult.evidence`` field — see ``build_gate_evidence``. Row indices
    refer to the position in the submitted ``rows`` list; non-dict rows are skipped
    without shifting indices. Values are truncated/coerced JSON-safe and, when
    ``redact`` is True, PHI/PII-redacted per ``redact_value``.
    """
    captured: list[dict[str, Any]] = []
    if not rows or not affected_columns:
        return captured
    columns = list(affected_columns)
    for row_index, row in enumerate(rows):
        if len(captured) >= max_rows:
            break
        if not isinstance(row, dict):
            continue
        values = {
            column: redact_value(row.get(column), column, redact=redact)
            for column in columns
        }
        captured.append({"row_index": row_index, "values": values})
    return captured


def build_gate_evidence(
    rows: list[dict[str, Any]] | None,
    affected_columns: list[str],
    offender_count: int | None = None,
    redact: bool = True,
    max_rows: int = 5,
) -> dict[str, Any]:
    """Compose a ready-to-attach ``GateCheckResult.evidence`` payload.

    Shape (documented in docs/swarm/declarative_gates_spec.md):
      ``{"offender_rows": [...], "offender_count": int, "columns": [...], "redacted": bool}``
    """
    offender_rows = capture_evidence_rows(
        rows, affected_columns, redact=redact, max_rows=max_rows
    )
    if offender_count is None:
        offender_count = sum(1 for r in rows or [] if isinstance(r, dict))
    return {
        "offender_rows": offender_rows,
        "offender_count": offender_count,
        "columns": list(affected_columns),
        "redacted": bool(redact),
    }


# --------------------------------------------------------------------------------------
# Declarative gate specification (design-stage; NOT yet consumed by any domain harness)
# --------------------------------------------------------------------------------------

#: Check kinds the future core engine will evaluate. Kept deliberately close to the
#: GX/deequ/pandera check taxonomies, plus the two ML-validity kinds this harness
#: pioneered (leakage screen, entity-grouped split audit) that no external tool has.
CheckKind = Literal[
    "column_present",
    "not_null",
    "unique",
    "value_in_set",
    "numeric_range",
    "regex_match",
    "row_count_between",
    "leakage_token_scan",
    "entity_split_ready",
]


class GateSpec(BaseModel):
    """Declarative, column-pattern-scoped quality gate specification.

    A gate declares WHAT to check (``check_kind`` + ``params``), WHERE (``column_regex``),
    HOW BAD (``severity``, ``threshold`` = max allowed failing-row ratio), and HOW TO FIX
    (``remediation_template``) — as data, evaluated by one core engine per
    docs/swarm/declarative_gates_spec.md. Domain harnesses keep stable ``gate_id``s so
    the 145-dataset benchmark and swarm tests stay green across the migration.
    """

    model_config = ConfigDict(extra="forbid")

    gate_id: str
    name: str
    check_kind: CheckKind
    # Column-pattern scope, case-insensitive regex matched against column NAMES.
    column_regex: str = ".*"
    # Kind-specific parameters, e.g. {"min": 0.0, "max": 100.0} for numeric_range.
    params: dict[str, Any] = Field(default_factory=dict)
    # Max allowed ratio of failing rows in scope (None = hard schema-style failure).
    threshold: float | None = None
    severity: Literal["blocker", "warning", "info"] = "warning"
    remediation_template: str = ""
    description: str = ""
    # Evidence policy: failing rows are captured (redacted) into GateCheckResult.evidence.
    redact_evidence: bool = True
    max_evidence_rows: int = Field(default=5, ge=1, le=20)


def resolve_spec_columns(spec: GateSpec, profile: DatasetProfile) -> list[str]:
    """Resolve ``spec.column_regex`` against ``profile`` column names (in profile order).

    Invalid regexes resolve to an empty scope (fail-safe: an unparseable pattern must
    never crash gate evaluation).
    """
    try:
        pattern = re.compile(spec.column_regex, re.IGNORECASE)
    except re.error:
        return []
    return [col.name for col in profile.columns if pattern.search(col.name)]
