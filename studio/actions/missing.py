"""Missing-data actions: sentinel replacement, fills, row drops, imputation."""
from __future__ import annotations

from typing import Any

from studio.actions._util import (
    as_number,
    code_lines,
    columns_of,
    list_literal,
    py,
    require_columns,
)
from studio.actions.registry import REGISTER

_STATISTICS = ("mean", "median", "mode")


def _is_sentinel(value: Any, sentinel: Any) -> bool:
    """String sentinels match exactly after whitespace strip; numeric
    sentinels match by numeric equality ('-999', -999.0 and -999 all match
    -999). None never matches."""
    if value is None:
        return False
    if isinstance(sentinel, str):
        return isinstance(value, str) and value.strip() == sentinel.strip()
    if isinstance(sentinel, bool):
        return isinstance(value, bool) and value == sentinel
    target = as_number(sentinel)
    if target is None:
        return False
    number = float(value) if isinstance(value, bool) else as_number(value)
    return number is not None and number == target


@REGISTER(
    "sentinel_to_null",
    "missing",
    "Sentinels to null",
    "Replace sentinel values (e.g. -999, 'NA', 'N/A', 9999) with null. String sentinels match after strip; numeric sentinels match by numeric equality.",
    {
        "type": "object",
        "properties": {
            "sentinals": {
                "type": "array",
                "description": "Sentinel values to null out (strings and/or numbers)",
            },
            "columns": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "Columns to scan; omit/null for all columns",
            },
        },
        "required": ["sentinals"],
    },
)
class SentinelToNull:
    """Null out sentinel cells; only matched cells change, rows that lack a
    target column are untouched. columns=None scans every column."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        sentinels = params.get("sentinals")
        if not isinstance(sentinels, (list, tuple)) or not sentinels:
            raise ValueError(
                "sentinel_to_null: 'sentinals' must be a non-empty list (e.g. [-999, 'NA'])"
            )
        columns = params.get("columns")
        if columns is not None and (not isinstance(columns, (list, tuple)) or not columns):
            raise ValueError(
                "sentinel_to_null: 'columns' must be a list of column names or null/omitted for all columns"
            )
        if not rows:
            return []
        cols = columns_of(rows)
        if columns is not None:
            require_columns(cols, columns, "sentinel_to_null")
            targets = set(columns)
        else:
            targets = set(cols)
        out = []
        for row in rows:
            new_row = dict(row)
            for key, value in row.items():
                if key in targets and any(_is_sentinel(value, s) for s in sentinels):
                    new_row[key] = None
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        columns = params.get("columns")
        lines = code_lines("sentinel_to_null", ctx)
        lines.append(f"sentinels = {list_literal(params.get('sentinals'))}")
        if columns:
            lines.append(f"cols = {list_literal(columns)}")
        else:
            lines.append("cols = list(df.columns)")
        lines.append("df[cols] = df[cols].replace(sentinels, None)")
        return "\n".join(lines)


@REGISTER(
    "fill_nulls",
    "missing",
    "Fill nulls",
    "Fill null cells with a constant: 'value' (optionally scoped to 'columns') or a 'per_column' {column: value} mapping. Missing keys count as null and are filled.",
    {
        "type": "object",
        "properties": {
            "value": {"description": "Fill value for all target columns"},
            "columns": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "Columns to fill; omit/null for all columns",
            },
            "per_column": {
                "type": "object",
                "description": "{column: fill_value} mapping (overrides value/columns)",
            },
        },
    },
)
class FillNulls:
    """Constant fill for null cells. A per_column mapping wins when given;
    otherwise 'value' fills every column (or the listed subset). Rows that
    lack a target column get the fill value materialized (that is the point
    of filling)."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        per_column = params.get("per_column")
        columns = params.get("columns")
        if not isinstance(per_column, dict) or not per_column:
            per_column = None
        if per_column is None and "value" not in params:
            raise ValueError(
                "fill_nulls: provide 'value' (plus optional 'columns') or a 'per_column' {column: value} mapping"
            )
        if columns is not None and (not isinstance(columns, (list, tuple)) or not columns):
            raise ValueError(
                "fill_nulls: 'columns' must be a list of column names or null/omitted for all columns"
            )
        if not rows:
            return []
        cols = columns_of(rows)
        if per_column is not None:
            require_columns(cols, list(per_column), "fill_nulls", param="per_column")
            fill_map = dict(per_column)
        elif columns is not None:
            require_columns(cols, columns, "fill_nulls")
            fill_map = {name: params["value"] for name in columns}
        else:
            fill_map = {name: params["value"] for name in cols}
        out = []
        for row in rows:
            new_row = dict(row)
            for key, value in fill_map.items():
                if new_row.get(key) is None:
                    new_row[key] = value
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        per_column = params.get("per_column")
        columns = params.get("columns")
        lines = code_lines("fill_nulls", ctx)
        if isinstance(per_column, dict) and per_column:
            mapping = "{" + ", ".join(f"{py(k)}: {py(v)}" for k, v in per_column.items()) + "}"
            lines.append(f"df = df.fillna({mapping})")
        else:
            value = py(params.get("value"))
            if columns:
                lines.append(f"df[{list_literal(columns)}] = df[{list_literal(columns)}].fillna({value})")
            else:
                lines.append(f"df = df.fillna({value})")
        return "\n".join(lines)


@REGISTER(
    "drop_null_rows",
    "missing",
    "Drop null rows",
    "Drop rows containing any null. subset=None checks every column; otherwise only the listed columns. A row missing a subset key entirely counts as null.",
    {
        "type": "object",
        "properties": {
            "subset": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "Columns to check; omit/null for all columns",
            },
        },
    },
)
class DropNullRows:
    """Row filter on nulls; a missing key reads as null."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        subset = params.get("subset")
        if subset is not None and (not isinstance(subset, (list, tuple)) or not subset):
            raise ValueError(
                "drop_null_rows: 'subset' must be a list of column names or null/omitted for all columns"
            )
        if not rows:
            return []
        cols = columns_of(rows)
        if subset is not None:
            require_columns(cols, subset, "drop_null_rows", param="subset")
            check = list(subset)
        else:
            check = cols
        return [dict(row) for row in rows if all(row.get(c) is not None for c in check)]

    def code(self, params: dict, ctx: dict) -> str:
        subset = params.get("subset")
        lines = code_lines("drop_null_rows", ctx)
        if subset:
            lines.append(f"df = df.dropna(subset={list_literal(subset)})")
        else:
            lines.append("df = df.dropna()")
        return "\n".join(lines)


@REGISTER(
    "impute_statistic",
    "missing",
    "Impute statistic",
    "Fill null cells with a per-column statistic over the non-null values: mean/median (numeric coercion) or mode (most frequent, ties keep first-seen).",
    {
        "type": "object",
        "properties": {
            "statistic": {"type": "string", "enum": list(_STATISTICS)},
            "columns": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["statistic", "columns"],
    },
)
class ImputeStatistic:
    """Statistic-based fill. mean/median coerce cells to numbers (unusable
    cells are skipped); mode keeps the original value type. A column with no
    usable values is left untouched. Missing keys count as null and are
    filled."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        statistic = params.get("statistic")
        if statistic not in _STATISTICS:
            raise ValueError(
                f"impute_statistic: 'statistic' must be one of {_STATISTICS}, got {statistic!r}"
            )
        columns = params.get("columns")
        if not isinstance(columns, (list, tuple)) or not columns:
            raise ValueError("impute_statistic: 'columns' must be a non-empty list of column names")
        if not rows:
            return []
        require_columns(columns_of(rows), columns, "impute_statistic")
        fill_map: dict[str, Any] = {}
        for column in columns:
            non_null = [row.get(column) for row in rows if row.get(column) is not None]
            if not non_null:
                continue  # nothing to learn from
            if statistic == "mode":
                counts: dict[Any, int] = {}
                for value in non_null:
                    counts[value] = counts.get(value, 0) + 1
                fill_map[column] = max(counts.items(), key=lambda kv: kv[1])[0]
                continue
            numbers = [n for n in (as_number(v) for v in non_null) if n is not None]
            if not numbers:
                continue
            if statistic == "mean":
                fill_map[column] = sum(numbers) / len(numbers)
            else:  # median
                ordered = sorted(numbers)
                middle = len(ordered) // 2
                if len(ordered) % 2:
                    fill_map[column] = ordered[middle]
                else:
                    fill_map[column] = (ordered[middle - 1] + ordered[middle]) / 2
        out = []
        for row in rows:
            new_row = dict(row)
            for key, value in fill_map.items():
                if new_row.get(key) is None:
                    new_row[key] = value
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        statistic = params.get("statistic")
        lines = code_lines("impute_statistic", ctx)
        for column in params.get("columns") or []:
            if statistic == "mean":
                lines.append(f"df[{py(column)}] = df[{py(column)}].fillna(df[{py(column)}].mean())")
            elif statistic == "median":
                lines.append(f"df[{py(column)}] = df[{py(column)}].fillna(df[{py(column)}].median())")
            else:
                lines.append(
                    f"df[{py(column)}] = df[{py(column)}].fillna(df[{py(column)}].mode().iloc[0])"
                )
        return "\n".join(lines)
