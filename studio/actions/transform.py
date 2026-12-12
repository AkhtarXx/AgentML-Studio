"""Transform actions: units, clip, log, encode, bin, round."""
from __future__ import annotations

import bisect
import math
from typing import Any

from studio.actions._util import (
    as_number,
    code_lines,
    columns_of,
    format_number,
    hashable,
    list_literal,
    py,
    require_column,
    require_columns,
    values_equal,
)
from studio.actions.registry import REGISTER


@REGISTER(
    "standardize_units",
    "transform",
    "Standardize units",
    "Multiply a numeric column by a factor (unit conversion), writing to 'name' when given, else in place. Non-numeric cells become null.",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "factor": {"type": "number", "description": "Multiplicative factor, e.g. 0.45359237 for lb -> kg"},
            "name": {"type": "string", "description": "Output column; omit to overwrite in place"},
        },
        "required": ["column", "factor"],
    },
)
class StandardizeUnits:
    """Numeric rescale. Cells that fail numeric coercion become None; rows
    lacking the column are unchanged (in-place mode) or untouched (named
    mode)."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        factor = as_number(params.get("factor"))
        if "factor" not in params or factor is None:
            raise ValueError(f"standardize_units: 'factor' must be a number, got {params.get('factor')!r}")
        name = params.get("name") or column
        if not rows:
            return []
        cols = columns_of(rows)
        require_column(cols, column, "standardize_units")
        if name != column and name in cols:
            raise ValueError(f"standardize_units: target column {name!r} already exists")
        out = []
        for row in rows:
            new_row = dict(row)
            if column in new_row:
                number = as_number(new_row[column])
                new_row[name] = None if number is None else factor * number
                if name != column:
                    del new_row[column]
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        name = params.get("name") or column
        factor = params.get("factor")
        return "\n".join(
            code_lines("standardize_units", ctx)
            + [f"df[{py(name)}] = df[{py(column)}] * {py(factor)}"]
        )


@REGISTER(
    "clip_values",
    "transform",
    "Clip values",
    "Clip numeric cells into [lo, hi] (inclusive; either bound may be omitted). Non-numeric cells become null.",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "lo": {"type": ["number", "null"]},
            "hi": {"type": ["number", "null"]},
        },
        "required": ["column"],
    },
)
class ClipValues:
    """Bound numeric cells. Cells that fail coercion become None; rows
    lacking the column are unchanged."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        lo, hi = params.get("lo"), params.get("hi")
        if lo is None and hi is None:
            raise ValueError("clip_values: provide at least one of 'lo' and 'hi'")
        lo_n = None if lo is None else as_number(lo)
        hi_n = None if hi is None else as_number(hi)
        if lo is not None and lo_n is None:
            raise ValueError(f"clip_values: 'lo' must be a number, got {lo!r}")
        if hi is not None and hi_n is None:
            raise ValueError(f"clip_values: 'hi' must be a number, got {hi!r}")
        if not rows:
            return []
        require_column(columns_of(rows), column, "clip_values")
        out = []
        for row in rows:
            new_row = dict(row)
            if column in new_row:
                number = as_number(new_row[column])
                if number is None:
                    new_row[column] = None
                else:
                    if lo_n is not None and number < lo_n:
                        number = lo_n
                    if hi_n is not None and number > hi_n:
                        number = hi_n
                    new_row[column] = number
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        args = []
        if params.get("lo") is not None:
            args.append(f"lower={py(params['lo'])}")
        if params.get("hi") is not None:
            args.append(f"upper={py(params['hi'])}")
        return "\n".join(
            code_lines("clip_values", ctx)
            + [f"df[{py(column)}] = df[{py(column)}].clip({', '.join(args)})"]
        )


@REGISTER(
    "log_transform",
    "transform",
    "Log transform",
    "Replace numeric cells with log(value + offset) in the given base (default natural log). offset defaults to 0 = plain log(x): non-positive or non-numeric cells become null. offset=1 is log1p — log(1+x), the RMSLE convention for zero-inflated/count targets: zeros survive as log(1)=0 instead of becoming null (KC4 3.3: HHP DaysInHospital is 0 for 84.52% of members; the tool's own skew recommendation, applied as plain log(x), nulled 64,269/76,038 targets while check stayed green).",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "base": {
                "description": "Number > 0 and != 1, or 'e' (natural log, default)"
            },
            "offset": {
                "type": "number",
                "minimum": 0,
                "description": "Constant added before the log: 0 (default) = log(x); 1 = log1p(x), the RMSLE log(1+x) convention that keeps zeros",
            },
        },
        "required": ["column"],
    },
)
class LogTransform:
    """Log the numeric cells. base accepts 'e'/'ln'/'natural' or any number
    > 0 and != 1 (2 and 10 use exact log2/log10); offset (default 0) is
    added to the value first, so offset=1 is log1p — the exact form the
    RMSLE/skew conventions mean on zero-inflated count targets (KC4 3.3:
    the registered action was log(x) and "the RMSLE convention log(1+x)
    is inexpressible", so following the skew gate's advice on HHP nulled
    84.52% of DaysInHospital while check stayed green). With offset=0,
    plain non-positive and non-numeric cells become None; with offset=k
    cells <= -k do. Rows lacking the column are unchanged."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        base = params.get("base", "e")
        if isinstance(base, str):
            if base.strip().lower() not in ("e", "ln", "natural"):
                raise ValueError(f"log_transform: 'base' must be a number > 0 and != 1, or 'e', got {base!r}")
            base_n = None
        else:
            base_n = as_number(base)
            if base_n is None or base_n <= 0 or base_n == 1:
                raise ValueError(f"log_transform: 'base' must be a number > 0 and != 1, got {base!r}")
        offset = params.get("offset", 0)
        offset_n = as_number(offset)
        if offset is not None and (offset_n is None or offset_n < 0):
            raise ValueError(f"log_transform: 'offset' must be a number >= 0, got {offset!r}")
        if not rows:
            return []
        require_column(columns_of(rows), column, "log_transform")
        out = []
        for row in rows:
            new_row = dict(row)
            if column in new_row:
                number = as_number(new_row[column])
                if number is None:
                    new_row[column] = None
                else:
                    # offset 0 keeps the legacy log(x) path byte-identical:
                    # no arithmetic touches the cell value at all.
                    value = number + offset_n if offset_n else number
                    if value <= 0:
                        new_row[column] = None
                    elif base_n is None:
                        new_row[column] = math.log(value)
                    elif base_n == 2:
                        new_row[column] = math.log2(value)
                    elif base_n == 10:
                        new_row[column] = math.log10(value)
                    else:
                        new_row[column] = math.log(value) / math.log(base_n)
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        base = params.get("base", "e")
        offset = params.get("offset", 0)
        offset_n = as_number(offset)
        if not offset_n:  # absent/0: byte-identical legacy expressions
            if isinstance(base, str):
                expr = f"np.log(df[{py(column)}])"
            elif as_number(base) == 2:
                expr = f"np.log2(df[{py(column)}])"
            elif as_number(base) == 10:
                expr = f"np.log10(df[{py(column)}])"
            else:
                expr = f"np.log(df[{py(column)}]) / np.log({py(base)})"
        elif isinstance(base, str):
            # natural log + offset 1 is exactly numpy's log1p
            expr = (
                f"np.log1p(df[{py(column)}])"
                if offset_n == 1
                else f"np.log(df[{py(column)}] + {py(offset)})"
            )
        elif as_number(base) == 2:
            expr = f"np.log2(df[{py(column)}] + {py(offset)})"
        elif as_number(base) == 10:
            expr = f"np.log10(df[{py(column)}] + {py(offset)})"
        else:
            expr = f"np.log(df[{py(column)}] + {py(offset)}) / np.log({py(base)})"
        return "\n".join(code_lines("log_transform", ctx) + [f"df[{py(column)}] = {expr}"])


@REGISTER(
    "label_encode",
    "transform",
    "Label encode",
    "Replace values with integer codes 0..k-1 assigned in first-seen order. Nulls stay null.",
    {
        "type": "object",
        "properties": {"column": {"type": "string"}},
        "required": ["column"],
    },
)
class LabelEncode:
    """Integer-encode one categorical column; None stays None. Rows lacking
    the column are unchanged."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        if not rows:
            return []
        require_column(columns_of(rows), column, "label_encode")
        codes: dict[Any, int] = {}
        out = []
        for row in rows:
            new_row = dict(row)
            if column in new_row:
                value = new_row[column]
                if value is None:
                    new_row[column] = None
                else:
                    key = hashable(value)
                    if key not in codes:
                        codes[key] = len(codes)
                    new_row[column] = codes[key]
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        return "\n".join(
            code_lines("label_encode", ctx)
            + [
                f"df[{py(column)}] = df[{py(column)}].astype('category').cat.codes",
                "# note: cat.codes uses -1 for missing; apply_fn keeps null",
            ]
        )


@REGISTER(
    "one_hot_encode",
    "transform",
    "One-hot encode",
    "Dummy-encode columns (col_category 0/1 columns). At most max_categories most-frequent categories per column; rarer categories and nulls get all-zero rows. Original columns are removed.",
    {
        "type": "object",
        "properties": {
            "columns": {"type": "array", "items": {"type": "string"}},
            "max_categories": {"type": "integer", "minimum": 1},
        },
        "required": ["columns"],
    },
)
class OneHotEncode:
    """K-capped one-hot encoding. Ties in frequency resolve by first
    appearance (deterministic). All-null columns disappear (no categories).
    Rows lacking an encoded column get no dummy keys from it."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        columns = params.get("columns")
        if not isinstance(columns, (list, tuple)) or not columns:
            raise ValueError("one_hot_encode: 'columns' must be a non-empty list of column names")
        max_categories = params.get("max_categories", 12)
        if not isinstance(max_categories, int) or isinstance(max_categories, bool) or max_categories < 1:
            raise ValueError(f"one_hot_encode: 'max_categories' must be a positive integer, got {max_categories!r}")
        if not rows:
            return []
        require_columns(columns_of(rows), columns, "one_hot_encode")
        encoded: dict[str, list[Any]] = {}
        for column in columns:
            counts: dict[Any, int] = {}
            first_seen: dict[Any, int] = {}
            for index, row in enumerate(rows):
                value = row.get(column)
                if value is None:
                    continue
                key = hashable(value)
                if key not in counts:
                    counts[key] = 0
                    first_seen[key] = index
                counts[key] += 1
            ranked = sorted(
                counts,
                key=lambda key: (-counts[key], first_seen[key]),
            )[:max_categories]
            encoded[column] = ranked
        out = []
        for row in rows:
            new_row: dict[str, Any] = {}
            for key, value in row.items():
                if key in encoded:
                    for category in encoded[key]:
                        new_row[f"{key}_{category}"] = int(values_equal(value, category))
                else:
                    new_row[key] = value
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        columns = params.get("columns") or []
        max_categories = params.get("max_categories", 12)
        return "\n".join(
            code_lines("one_hot_encode", ctx)
            + [
                f"df = pd.get_dummies(df, columns={list_literal(columns)}, dtype=int)",
                f"# note: apply_fn caps categories at {max_categories} most frequent per column",
            ]
        )


@REGISTER(
    "bin_values",
    "transform",
    "Bin values",
    "Discretize a numeric column into labeled bins: strategy='width' (equal-width over [min, max]) or 'quantile' (equal-frequency). Labels read '[lo, hi)' with the last bin closed at the max. Non-numeric cells become null.",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "bins": {"type": "integer", "minimum": 1},
            "strategy": {"type": "string", "enum": ["width", "quantile"]},
        },
        "required": ["column", "bins"],
    },
)
class BinValues:
    """Discretization with interval-string labels. Bins are half-open
    [lo, hi) except the last, which is closed at the column max; degenerate
    single-value columns get one '[v, v]' bin. Cells that fail coercion
    become None; rows lacking the column are unchanged."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        bins = params.get("bins", 4)
        strategy = params.get("strategy", "width")
        if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
            raise ValueError(f"bin_values: 'bins' must be a positive integer, got {bins!r}")
        if strategy not in ("width", "quantile"):
            raise ValueError(f"bin_values: 'strategy' must be 'width' or 'quantile', got {strategy!r}")
        if not rows:
            return []
        require_column(columns_of(rows), column, "bin_values")
        numbers = [
            number
            for number in (as_number(row.get(column)) for row in rows)
            if number is not None
        ]
        edges = _bin_edges(numbers, bins, strategy)

        def label(value: float) -> str | None:
            if not edges:
                return None
            if len(edges) == 1 or value <= edges[0]:
                index = 0
            elif value >= edges[-1]:
                index = len(edges) - 2
            else:
                index = min(
                    max(bisect.bisect_right(edges, value) - 1, 0), len(edges) - 2
                )
            low, high = edges[index], edges[index + 1]
            if low == high or len(edges) == 2:
                return f"[{format_number(low)}, {format_number(high)}]"
            if index == 0:
                return f"[{format_number(low)}, {format_number(high)})"
            if index == len(edges) - 2:
                return f"({format_number(low)}, {format_number(high)}]"
            return f"({format_number(low)}, {format_number(high)})"

        out = []
        for row in rows:
            new_row = dict(row)
            if column in new_row:
                number = as_number(new_row[column])
                new_row[column] = None if number is None else label(number)
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        bins = params.get("bins", 4)
        strategy = params.get("strategy", "width")
        cutter = (
            f"pd.cut(df[{py(column)}], bins={bins})"
            if strategy == "width"
            else f"pd.qcut(df[{py(column)}], q={bins})"
        )
        return "\n".join(
            code_lines("bin_values", ctx) + [f"df[{py(column)}] = {cutter}"]
        )


def _bin_edges(numbers: list[float], bins: int, strategy: str) -> list[float]:
    """Sorted bin edges (>= 2 for non-degenerate data, 1 if constant, 0 if
    no numeric values). Quantiles interpolate linearly (numpy 'linear'
    method) and duplicate edges collapse."""
    if not numbers:
        return []
    low, high = min(numbers), max(numbers)
    if strategy == "width":
        if high == low:
            return [low, high]
        return [low + (high - low) * i / bins for i in range(bins + 1)]
    ordered = sorted(numbers)
    size = len(ordered)

    def quantile(fraction: float) -> float:
        position = fraction * (size - 1)
        lower = math.floor(position)
        upper = min(lower + 1, size - 1)
        weight = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * weight

    edges = [quantile(i / bins) for i in range(bins + 1)]
    deduped = [edges[0]]
    for edge in edges[1:]:
        if edge > deduped[-1]:
            deduped.append(edge)
    if len(deduped) == 1:  # constant column
        deduped.append(deduped[0])
    return deduped


@REGISTER(
    "round_values",
    "transform",
    "Round values",
    "Round numeric cells to 'decimals' places (default 0 -> integers, banker's rounding like pandas). Non-numeric cells become null.",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "decimals": {"type": "integer", "minimum": 0},
        },
        "required": ["column"],
    },
)
class RoundValues:
    """Rounding on numeric cells; rows lacking the column are unchanged."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        decimals = params.get("decimals", 0)
        if not isinstance(decimals, int) or isinstance(decimals, bool) or decimals < 0:
            raise ValueError(f"round_values: 'decimals' must be a non-negative integer, got {decimals!r}")
        if not rows:
            return []
        require_column(columns_of(rows), column, "round_values")
        out = []
        for row in rows:
            new_row = dict(row)
            if column in new_row:
                number = as_number(new_row[column])
                if number is None:
                    new_row[column] = None
                elif decimals == 0:
                    new_row[column] = int(round(number))
                else:
                    new_row[column] = round(number, decimals)
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        decimals = params.get("decimals", 0)
        return "\n".join(
            code_lines("round_values", ctx)
            + [f"df[{py(column)}] = df[{py(column)}].round({decimals})"]
        )
