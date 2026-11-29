"""Filter action: row selection by a single column predicate."""
from __future__ import annotations

from studio.actions._util import (
    as_number,
    code_lines,
    columns_of,
    list_literal,
    py,
    require_column,
    values_equal,
)
from studio.actions.registry import REGISTER

FILTER_OPS = (
    "eq",
    "ne",
    "gt",
    "lt",
    "ge",
    "le",
    "in",
    "not_in",
    "contains",
    "between",
    "not_null",
    "is_null",
)


@REGISTER(
    "filter_rows",
    "filter",
    "Filter rows",
    "Keep rows where column satisfies op value. Ops: eq ne gt lt ge le in not_in contains between not_null is_null.",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "op": {"type": "string", "enum": list(FILTER_OPS)},
            "value": {
                "description": "Scalar; a list for in/not_in, [lo, hi] for between; unused for is_null/not_null"
            },
        },
        "required": ["column", "op"],
    },
)
class FilterRows:
    """One-column predicate filter. Missing keys read as null. Numeric ops
    (gt/lt/ge/le/between) coerce both sides; a cell that fails coercion is
    excluded rather than crashing the action. 'in'/'not_in' expect a list
    value, 'between' expects [lo, hi] inclusive. eq/ne/in/not_in use
    numeric-bridge equality ('10' == 10)."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        op = params.get("op")
        if op not in FILTER_OPS:
            raise ValueError(f"filter_rows: 'op' must be one of {FILTER_OPS}, got {op!r}")
        value = params.get("value")
        if op not in ("not_null", "is_null") and "value" not in params:
            raise ValueError(f"filter_rows: op {op!r} requires a 'value'")
        if not rows:
            return []
        require_column(columns_of(rows), column, "filter_rows")
        if op in ("in", "not_in") and not isinstance(value, (list, tuple)):
            raise ValueError(f"filter_rows: op {op!r} requires 'value' to be a list")
        if op == "between" and (
            not isinstance(value, (list, tuple)) or len(value) != 2
        ):
            raise ValueError("filter_rows: op 'between' requires 'value' to be [lo, hi]")

        def keep(row: dict) -> bool:
            cell = row.get(column)
            if op == "is_null":
                return cell is None
            if op == "not_null":
                return cell is not None
            if op == "eq":
                return values_equal(cell, value)
            if op == "ne":
                return not values_equal(cell, value)
            if op == "in":
                return any(values_equal(cell, item) for item in value)
            if op == "not_in":
                return not any(values_equal(cell, item) for item in value)
            if op == "contains":
                return cell is not None and str(value) in str(cell)
            if op == "between":
                number = as_number(cell)
                low = as_number(value[0])
                high = as_number(value[1])
                if number is None or low is None or high is None:
                    return False
                return low <= number <= high
            number = as_number(cell)
            bound = as_number(value)
            if number is None or bound is None:
                return False
            if op == "gt":
                return number > bound
            if op == "lt":
                return number < bound
            if op == "ge":
                return number >= bound
            if op == "le":
                return number <= bound
            return False  # pragma: no cover - op validated upstream

        return [dict(row) for row in rows if keep(row)]

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        op = params.get("op")
        value = params.get("value")
        ref = f"df[{py(column)}]"
        if op == "eq":
            body = [f"df = df[{ref} == {py(value)}]"]
        elif op == "ne":
            body = [f"df = df[{ref} != {py(value)}]"]
        elif op == "gt":
            body = [f"df = df[{ref} > {py(value)}]"]
        elif op == "lt":
            body = [f"df = df[{ref} < {py(value)}]"]
        elif op == "ge":
            body = [f"df = df[{ref} >= {py(value)}]"]
        elif op == "le":
            body = [f"df = df[{ref} <= {py(value)}]"]
        elif op == "in":
            body = [f"df = df[{ref}.isin({list_literal(value)})]"]
        elif op == "not_in":
            body = [f"df = df[~{ref}.isin({list_literal(value)})]"]
        elif op == "contains":
            body = [f"df = df[{ref}.astype(str).str.contains({py(value)}, na=False)]"]
        elif op == "between":
            body = [f"df = df[{ref}.between({py(value[0])}, {py(value[1])})]"]
        elif op == "is_null":
            body = [f"df = df[{ref}.isna()]"]
        else:  # not_null
            body = [f"df = df[{ref}.notna()]"]
        return "\n".join(code_lines("filter_rows", ctx) + body)
