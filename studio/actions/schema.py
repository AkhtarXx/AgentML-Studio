"""Schema actions: rename, drop, select, cast, reorder."""
from __future__ import annotations

from typing import Any

from studio.actions._util import (
    as_number,
    code_lines,
    columns_of,
    list_literal,
    parse_datetime,
    py,
    require_column,
    require_columns,
)
from studio.actions.registry import REGISTER

_CAST_TARGETS = ("int", "float", "str", "bool", "datetime")
_TRUE_TOKENS = {"true", "t", "yes", "y", "1"}
_FALSE_TOKENS = {"false", "f", "no", "n", "0"}


def _cast_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
        number = as_number(token)
        if number == 1.0:
            return True
        if number == 0.0:
            return False
        return None
    return None


def _cast_scalar(value: Any, target: str) -> Any:
    """Best-effort per-cell cast; uncoercible cells become None (documented
    per-cast below) instead of failing the whole action."""
    if value is None:
        return None
    if target == "int":
        if isinstance(value, bool):
            return int(value)
        number = as_number(value)
        if number is None:
            return None
        return int(number) if number.is_integer() else None  # '3.5' -> None
    if target == "float":
        if isinstance(value, bool):
            return float(value)
        number = as_number(value)
        return None if number is None else float(number)
    if target == "str":
        return value if isinstance(value, str) else str(value)
    if target == "bool":
        return _cast_bool(value)
    if target == "datetime":
        # unparseable stays None; valid values normalize to ISO-8601 strings
        parsed = parse_datetime(value)
        return None if parsed is None else parsed.isoformat()
    return None  # pragma: no cover - target validated upstream


@REGISTER(
    "rename_column",
    "schema",
    "Rename column",
    "Rename one column (old_name -> new_name). Rows that lack the old key keep their shape.",
    {
        "type": "object",
        "properties": {
            "old_name": {"type": "string", "description": "Column to rename"},
            "new_name": {"type": "string", "description": "New column name"},
        },
        "required": ["old_name", "new_name"],
    },
)
class RenameColumn:
    """Rename a single column; rows without the key pass through unchanged."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        old = params.get("old_name")
        new = params.get("new_name")
        if not isinstance(old, str) or not old:
            raise ValueError(f"rename_column: 'old_name' must be a non-empty string, got {old!r}")
        if not isinstance(new, str) or not new:
            raise ValueError(f"rename_column: 'new_name' must be a non-empty string, got {new!r}")
        if not rows:
            return []
        cols = columns_of(rows)
        require_column(cols, old, "rename_column", param="old_name")
        if new != old and new in cols:
            raise ValueError(f"rename_column: new name {new!r} already exists; available columns: {cols}")
        out = []
        for row in rows:
            if old in row:
                out.append({new if key == old else key: value for key, value in row.items()})
            else:
                out.append(dict(row))
        return out

    def code(self, params: dict, ctx: dict) -> str:
        return "\n".join(
            code_lines("rename_column", ctx)
            + [
                f"df = df.rename(columns={{{py(params.get('old_name'))}: {py(params.get('new_name'))}}})",
            ]
        )


@REGISTER(
    "drop_columns",
    "schema",
    "Drop columns",
    "Remove the listed columns outright. Dropping the resolved target column trips the executor's block rule B2.",
    {
        "type": "object",
        "properties": {"columns": {"type": "array", "items": {"type": "string"}}},
        "required": ["columns"],
    },
)
class DropColumns:
    """Remove columns; every row keeps its remaining keys."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        names = params.get("columns")
        if not isinstance(names, (list, tuple)) or not names:
            raise ValueError("drop_columns: 'columns' must be a non-empty list of column names")
        if not rows:
            return []
        cols = columns_of(rows)
        require_columns(cols, names, "drop_columns")
        drop = set(names)
        return [
            {key: value for key, value in row.items() if key not in drop}
            for row in rows
        ]

    def code(self, params: dict, ctx: dict) -> str:
        return "\n".join(
            code_lines("drop_columns", ctx)
            + [f"df = df.drop(columns={list_literal(params.get('columns'))})"]
        )


@REGISTER(
    "select_columns",
    "schema",
    "Select columns",
    "Keep only the listed columns (output order follows the list).",
    {
        "type": "object",
        "properties": {"columns": {"type": "array", "items": {"type": "string"}}},
        "required": ["columns"],
    },
)
class SelectColumns:
    """Inverse of drop_columns: keep the listed columns only."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        names = params.get("columns")
        if not isinstance(names, (list, tuple)) or not names:
            raise ValueError("select_columns: 'columns' must be a non-empty list of column names")
        if not rows:
            return []
        require_columns(columns_of(rows), names, "select_columns")
        keep = list(names)
        return [{key: row[key] for key in keep if key in row} for row in rows]

    def code(self, params: dict, ctx: dict) -> str:
        return "\n".join(
            code_lines("select_columns", ctx)
            + [f"df = df[{list_literal(params.get('columns'))}]"]
        )


@REGISTER(
    "cast_type",
    "schema",
    "Cast column type",
    "Best-effort per-cell cast to int/float/str/bool/datetime. Uncoercible cells become None; datetime values normalize to ISO-8601 strings.",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "to": {"type": "string", "enum": list(_CAST_TARGETS)},
        },
        "required": ["column", "to"],
    },
)
class CastType:
    """Per-cell best-effort cast. int drops non-integral numbers ('3.5' ->
    None); bool accepts true/false/yes/no/y/n/1/0 (case-insensitive);
    datetime accepts ISO-8601 plus common formats and stores ISO-8601
    strings, unparseable stays None; str stringifies non-null cells, None
    passes through. Rows lacking the column are left unchanged."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        target = params.get("to")
        if target not in _CAST_TARGETS:
            raise ValueError(f"cast_type: 'to' must be one of {_CAST_TARGETS}, got {target!r}")
        if not rows:
            return []
        require_column(columns_of(rows), column, "cast_type")
        out = []
        for row in rows:
            new_row = dict(row)
            if column in new_row:
                new_row[column] = _cast_scalar(new_row[column], target)
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        target = params.get("to")
        if target == "int":
            body = [f"df[{py(column)}] = pd.to_numeric(df[{py(column)}], errors='coerce').astype('Int64')"]
        elif target == "float":
            body = [f"df[{py(column)}] = pd.to_numeric(df[{py(column)}], errors='coerce')"]
        elif target == "str":
            body = [f"df[{py(column)}] = df[{py(column)}].astype('string')  # nulls stay null"]
        elif target == "bool":
            body = [
                "df[%s] = (" % py(column),
                "    df[%s].astype(str).str.strip().str.lower()" % py(column),
                "    .map({'true': True, 't': True, 'yes': True, 'y': True, '1': True,",
                "          'false': False, 'f': False, 'no': False, 'n': False, '0': False})",
                ")",
            ]
        else:  # datetime
            body = [
                f"df[{py(column)}] = pd.to_datetime(df[{py(column)}], errors='coerce')",
                "# apply_fn stores ISO-8601 strings; unparseable values become None",
            ]
        return "\n".join(code_lines("cast_type", ctx) + body)


@REGISTER(
    "reorder_columns",
    "schema",
    "Reorder columns",
    "Move the listed columns to the front (in the given order); all other columns keep their original relative order.",
    {
        "type": "object",
        "properties": {"columns": {"type": "array", "items": {"type": "string"}}},
        "required": ["columns"],
    },
)
class ReorderColumns:
    """Front-load the listed columns; each row keeps exactly its own keys
    (no keys are added or dropped), reordered."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        names = params.get("columns")
        if not isinstance(names, (list, tuple)) or not names:
            raise ValueError("reorder_columns: 'columns' must be a non-empty list of column names")
        if not rows:
            return []
        cols = columns_of(rows)
        require_columns(cols, names, "reorder_columns")
        order = list(names) + [c for c in cols if c not in set(names)]
        position = {name: index for index, name in enumerate(order)}
        tail = len(order)
        return [
            dict(sorted(row.items(), key=lambda kv: position.get(kv[0], tail)))
            for row in rows
        ]

    def code(self, params: dict, ctx: dict) -> str:
        names = list_literal(params.get("columns"))
        return "\n".join(
            code_lines("reorder_columns", ctx)
            + [
                f"front = {names}",
                "df = df[front + [c for c in df.columns if c not in front]]",
            ]
        )
