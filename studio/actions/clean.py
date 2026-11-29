"""Cleaning actions: trim, case, dirty numerics, dates, dedupe, replace."""
from __future__ import annotations

from typing import Any

from studio.actions._util import (
    code_lines,
    columns_of,
    hashable,
    list_literal,
    parse_datetime,
    py,
    require_column,
    require_columns,
    values_equal,
)
from studio.actions.registry import REGISTER

_CASES = ("lower", "upper", "title")
_CURRENCY_CHARS = "$€£¥₹"


def _trim_or_none(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


def _dirty_numeric(value: Any) -> Any:
    """Best-effort messy-numeric parse: strips whitespace, currency symbols
    and thousands separators; parenthesized values go negative; a trailing
    '%' is dropped (plain number, not scaled). Integer-looking results come
    back as int, others as float; unparseable -> None; real numbers and
    booleans pass through unchanged."""
    if value is None:
        return None
    if isinstance(value, bool) or isinstance(value, (int, float)):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    text = text.replace(",", "").replace(" ", "")
    for char in _CURRENCY_CHARS:
        text = text.replace(char, "")
    if text.endswith("%"):
        text = text[:-1]
    if text.startswith("-"):
        negative = True
        text = text[1:]
    if not text:
        return None
    try:
        number: float | int = int(text)
    except ValueError:
        try:
            number = float(text)
        except ValueError:
            return None
    return -number if negative else number


def _column_target_set(rows: list[dict], columns: Any, action: str, param: str = "columns"):
    if columns is not None and (not isinstance(columns, (list, tuple)) or not columns):
        raise ValueError(
            f"{action}: '{param}' must be a list of column names or null/omitted for all columns"
        )
    cols = columns_of(rows)
    if columns is not None:
        require_columns(cols, columns, action, param=param)
        return set(columns)
    return set(cols)


@REGISTER(
    "trim_strings",
    "clean",
    "Trim strings",
    "Strip leading/trailing whitespace from string cells; non-strings and nulls pass through. columns=None trims every column.",
    {
        "type": "object",
        "properties": {
            "columns": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "Columns to trim; omit/null for all columns",
            },
        },
    },
)
class TrimStrings:
    """Whitespace trim on string cells only; rows lacking a target column are
    unchanged."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        if not rows:
            return []
        targets = _column_target_set(rows, params.get("columns"), "trim_strings")
        out = []
        for row in rows:
            new_row = dict(row)
            for key, value in row.items():
                if key in targets and isinstance(value, str):
                    new_row[key] = value.strip()
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        columns = params.get("columns")
        lines = code_lines("trim_strings", ctx)
        if columns:
            lines.append(f"for col in {list_literal(columns)}:")
        else:
            lines.append("for col in df.select_dtypes(include='object').columns:")
        lines.append("    df[col] = df[col].str.strip()")
        return "\n".join(lines)


@REGISTER(
    "normalize_case",
    "clean",
    "Normalize case",
    "Normalize string case: lower|upper|title. Strings only; nulls pass through.",
    {
        "type": "object",
        "properties": {
            "columns": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "Columns to normalize; omit/null for all columns",
            },
            "case": {"type": "string", "enum": list(_CASES)},
        },
        "required": ["case"],
    },
)
class NormalizeCase:
    """Case-fold string cells; rows lacking a target column are unchanged."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        case = params.get("case")
        if case not in _CASES:
            raise ValueError(f"normalize_case: 'case' must be one of {_CASES}, got {case!r}")
        if not rows:
            return []
        targets = _column_target_set(rows, params.get("columns"), "normalize_case")
        transform = {"lower": str.lower, "upper": str.upper, "title": str.title}[case]
        out = []
        for row in rows:
            new_row = dict(row)
            for key, value in row.items():
                if key in targets and isinstance(value, str):
                    new_row[key] = transform(value)
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        case = params.get("case", "lower")
        method = {"lower": "lower", "upper": "upper", "title": "title"}[case]
        columns = params.get("columns")
        lines = code_lines("normalize_case", ctx)
        if columns:
            lines.append(f"for col in {list_literal(columns)}:")
        else:
            lines.append("for col in df.select_dtypes(include='object').columns:")
        lines.append(f"    df[col] = df[col].str.{method}()")
        return "\n".join(lines)


@REGISTER(
    "parse_dirty_numeric",
    "clean",
    "Parse dirty numerics",
    "Coerce messy numeric strings to numbers: '$1,200' -> 1200, '(500)' -> -500, '50%' -> 50. Unparseable cells become None.",
    {
        "type": "object",
        "properties": {
            "columns": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "Columns to parse; omit/null for all columns",
            },
        },
    },
)
class ParseDirtyNumeric:
    """Per-cell best-effort numeric cleanup (currency symbols, thousands
    separators, parentheses negatives, trailing '%'). Integer-looking
    results become int, other parses float; unparseable cells become None;
    real numbers and booleans pass through; rows lacking the column are
    unchanged."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        if not rows:
            return []
        targets = _column_target_set(rows, params.get("columns"), "parse_dirty_numeric")
        out = []
        for row in rows:
            new_row = dict(row)
            for key, value in row.items():
                if key in targets and not isinstance(value, (bool, int, float)):
                    new_row[key] = _dirty_numeric(value)
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        columns = params.get("columns")
        lines = code_lines("parse_dirty_numeric", ctx)
        if columns:
            lines.append(f"for col in {list_literal(columns)}:")
        else:
            lines.append("for col in df.select_dtypes(include='object').columns:")
        lines.extend(
            [
                "    s = df[col].astype(str).str.replace(r'[$€£¥₹, ]', '', regex=True)",
                "    s = s.str.replace(r'^\\((.*)\\)$', r'-\\1', regex=True)",
                "    df[col] = pd.to_numeric(s.str.rstrip('%'), errors='coerce')",
            ]
        )
        return "\n".join(lines)


@REGISTER(
    "parse_dates",
    "clean",
    "Parse dates",
    "Parse date/time cells to ISO-8601 strings (ISO plus common formats); unparseable cells become None.",
    {
        "type": "object",
        "properties": {
            "columns": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "Columns to parse; omit/null for all columns",
            },
        },
    },
)
class ParseDates:
    """Per-cell best-effort date parsing; unparseable stays None. Rows
    lacking the column are unchanged."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        if not rows:
            return []
        targets = _column_target_set(rows, params.get("columns"), "parse_dates")
        out = []
        for row in rows:
            new_row = dict(row)
            for key, value in row.items():
                if key in targets:
                    parsed = parse_datetime(value)
                    new_row[key] = None if parsed is None else parsed.isoformat()
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        columns = params.get("columns")
        lines = code_lines("parse_dates", ctx)
        if columns:
            lines.append(f"for col in {list_literal(columns)}:")
        else:
            lines.append("for col in df.columns:")
        lines.extend(
            [
                "    df[col] = pd.to_datetime(df[col], errors='coerce')",
                "# apply_fn stores ISO-8601 strings; unparseable values become None",
            ]
        )
        return "\n".join(lines)


@REGISTER(
    "dedupe_rows",
    "clean",
    "Dedupe rows",
    "Drop duplicate rows; keep='first' or 'last'. subset=None compares all columns; missing keys read as null in the comparison key.",
    {
        "type": "object",
        "properties": {
            "subset": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "Columns forming the duplicate key; omit/null for all columns",
            },
            "keep": {"type": "string", "enum": ["first", "last"]},
        },
    },
)
class DedupeRows:
    """Duplicate removal over a value key (subset or all columns)."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        keep = params.get("keep", "first")
        if keep not in ("first", "last"):
            raise ValueError(f"dedupe_rows: 'keep' must be 'first' or 'last', got {keep!r}")
        subset = params.get("subset")
        if subset is not None and (not isinstance(subset, (list, tuple)) or not subset):
            raise ValueError(
                "dedupe_rows: 'subset' must be a list of column names or null/omitted for all columns"
            )
        if not rows:
            return []
        cols = columns_of(rows)
        key_cols = list(subset) if subset is not None else cols
        if subset is not None:
            require_columns(cols, subset, "dedupe_rows", param="subset")

        def key_of(row: dict) -> tuple:
            return tuple(hashable(row.get(c)) for c in key_cols)

        if keep == "first":
            seen: set[tuple] = set()
            out = []
            for row in rows:
                key = key_of(row)
                if key not in seen:
                    seen.add(key)
                    out.append(dict(row))
            return out
        last_index: dict[tuple, int] = {}
        for index, row in enumerate(rows):
            last_index[key_of(row)] = index
        keep_idx = set(last_index.values())
        return [dict(row) for index, row in enumerate(rows) if index in keep_idx]

    def code(self, params: dict, ctx: dict) -> str:
        subset = params.get("subset")
        keep = params.get("keep", "first")
        lines = code_lines("dedupe_rows", ctx)
        if subset:
            lines.append(f"df = df.drop_duplicates(subset={list_literal(subset)}, keep={py(keep)})")
        else:
            lines.append(f"df = df.drop_duplicates(keep={py(keep)})")
        return "\n".join(lines)


@REGISTER(
    "replace_values",
    "clean",
    "Replace values",
    "Exact-match find/replace in one column: mapping {old: new}. Numeric cells match string keys by numeric equality ('999' matches 999).",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "mapping": {
                "type": "object",
                "description": "{old_value: new_value}",
            },
        },
        "required": ["column", "mapping"],
    },
)
class ReplaceValues:
    """Value remap on one column; only matched cells change. A mapping key of
    null matches null cells."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        mapping = params.get("mapping")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(
                "replace_values: 'mapping' must be a non-empty {old_value: new_value} dict"
            )
        if not rows:
            return []
        require_column(columns_of(rows), column, "replace_values")
        out = []
        for row in rows:
            new_row = dict(row)
            if column in new_row:
                value = new_row[column]
                for old, new in mapping.items():
                    if values_equal(value, old):
                        new_row[column] = new
                        break
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        mapping = params.get("mapping") or {}
        body = "{" + ", ".join(f"{py(k)}: {py(v)}" for k, v in mapping.items()) + "}"
        return "\n".join(
            code_lines("replace_values", ctx)
            + [f"df[{py(params.get('column'))}] = df[{py(params.get('column'))}].replace({body})"]
        )
