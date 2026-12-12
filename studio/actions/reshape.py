"""Reshape actions: group-by aggregate, sort, sample, unpivot.

P1.4 (Round 7): this module also owns :func:`row_count_before_after`, the
pure join-cardinality helper the executor's guard calls on every allowed
apply (see ``studio/prep_session.py``). Fan-out — a join or a near-unique
group-by multiplying rows until revenue double-counts — is the first entry
on ktx's four-failure list (L03 F15), so reshape row-count deltas are
surfaced as advisory ActionResult notes instead of staying silent.
"""
from __future__ import annotations

import math
import random
from typing import Any

from studio.actions._util import (
    as_number,
    code_lines,
    columns_of,
    copy_rows,
    hashable,
    list_literal,
    py,
    require_column,
    require_columns,
)
from studio.actions.registry import REGISTER

_AGG_OPS = ("sum", "mean", "count", "min", "max", "nunique")
_SAMPLE_METHODS = ("strided", "head", "random_seed")

#: P1.4 (L03 F15 — ktx failure list): a group_by key is NEAR-UNIQUE when the
#: group count reaches this fraction of the input row count. The aggregation
#: then collapses (almost) nothing and re-joining its output multiplies rows —
#: the "join fan-out double-counting revenue" pattern.
FANOUT_GROUP_FRACTION = 0.9

#: Fan-out notes only fire from this many input rows upward; below it the
#: aggregate is trivially row-level and the guard's B3/B2 rules already say
#: everything useful about degenerate results.
FANOUT_MIN_ROWS = 10

#: Row-count deltas that are the action's declared contract never get notes:
#: sort reorders, sample/filter select rows on purpose (the B3 rule already
#: blocks a filter that empties the dataset).
_SILENT_ROW_COUNT_ACTIONS = frozenset({"sort_rows", "sample_rows", "filter_rows"})


def row_count_before_after(rows_before: int, rows_after: int, action_id: str) -> list[str]:
    """P1.4 join-cardinality notes for one reshape/filter apply (pure).

    The executor's guard calls this on EVERY allowed apply with the row
    counts it already measured — the plan's "row-count before/after any
    merge" check. The helper owns the per-action policy:

    * ``sort_rows`` / ``sample_rows`` / ``filter_rows`` — silent: the row
      delta IS the declared contract of those actions;
    * ``groupby_aggregate`` — a near-unique key (groups >=
      :data:`FANOUT_GROUP_FRACTION` of the input rows, from
      :data:`FANOUT_MIN_ROWS` up) is the fan-out signature: the action
      still applies, but the result carries the join/cardinality warning
      (revenue double-counting pattern, ktx failure list). A healthy
      collapse gets a plain row-count delta note;
    * ``pivot_long`` — melt genuinely EXPANDS rows (n -> n * columns); the
      expansion note warns that re-joining the long form multiplies rows;
    * any other action_id — no note.

    Returns a list of advisory note strings (never raises, never blocks).
    """
    if action_id in _SILENT_ROW_COUNT_ACTIONS:
        return []
    if action_id == "groupby_aggregate":
        if (
            rows_before >= FANOUT_MIN_ROWS
            and rows_after >= FANOUT_GROUP_FRACTION * rows_before
        ):
            return [
                f"fan-out: {rows_after} groups from {rows_before} rows — "
                "join/cardinality warning (revenue double-counting pattern, "
                "ktx failure list)"
            ]
        if rows_before > 0 and rows_after > 0 and rows_after != rows_before:
            return [
                f"rows: {rows_before} -> {rows_after} "
                f"(groupby_aggregate collapse; {rows_after - rows_before:+d} rows)"
            ]
        return []
    if action_id == "pivot_long":
        if rows_before > 0 and rows_after > 0 and rows_after != rows_before:
            return [
                f"rows: {rows_before} -> {rows_after} (pivot_long expansion; "
                f"{rows_after - rows_before:+d} rows) — re-joining the long form "
                "multiplies rows; check cardinality"
            ]
        return []
    return []


@REGISTER(
    "groupby_aggregate",
    "reshape",
    "Group-by aggregate",
    "Collapse rows: one output row per distinct group_by combination with {col}_{op} aggregate columns (sum/mean/count/min/max/nunique). nunique = distinct non-null count — the claims-vocabulary aggregate KC4 3.1 measured missing (providers_nunique etc. had to be built externally).",
    {
        "type": "object",
        "properties": {
            "group_by": {
                "description": "Column name or list of column names to group by"
            },
            "aggs": {
                "type": "object",
                "description": "{column: op or [ops]} with ops sum|mean|count|min|max|nunique",
            },
        },
        "required": ["group_by", "aggs"],
    },
)
class GroupbyAggregate:
    """Aggregation collapse. count counts non-null values; nunique counts
    DISTINCT non-null values (set semantics, order-free and deterministic);
    sum/mean/min/max coerce cells to numbers (unusable cells are skipped,
    empty results are None); min/max fall back to string comparison when a
    column has no numeric values at all. Groups appear in first-seen order.

    KC4 3.1 (the relational capability test on the real 644,706-row HHP
    claims file): "No join, no distinct-count, no ordinal decode" — the
    member-year frame every participant built needed distinct counts per
    member (providers seen, etc.) and the tool's aggregation surface
    (sum/mean/count/min/max only) sent that work to pandas. nunique closes
    the distinct-count half: groupby member with nunique over ProviderID is
    exactly the providers-per-member feature.

    P1.4 fan-out guard (ktx failure list, L03 F15): when the group_by key is
    near-unique (group count >= 90% of the input rows) the action still
    applies, but the executor's guard attaches the join/cardinality warning
    note to the ActionResult (:func:`row_count_before_after`) — aggregating
    by a transaction-id-shaped key is the "join fan-out double-counting
    revenue" pattern, not a real aggregation grain."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        group_by = params.get("group_by")
        if isinstance(group_by, str):
            group_by = [group_by]
        if not isinstance(group_by, (list, tuple)) or not group_by:
            raise ValueError(
                "groupby_aggregate: 'group_by' must be a column name or a non-empty list of column names"
            )
        aggs = params.get("aggs")
        if not isinstance(aggs, dict) or not aggs:
            raise ValueError("groupby_aggregate: 'aggs' must be a non-empty {column: [ops]} mapping")
        normalized: dict[str, list[str]] = {}
        for column, ops in aggs.items():
            if isinstance(ops, str):
                ops = [ops]
            if not isinstance(ops, (list, tuple)) or not ops:
                raise ValueError(
                    f"groupby_aggregate: aggs for column {column!r} must be a non-empty list of ops"
                )
            for op in ops:
                if op not in _AGG_OPS:
                    raise ValueError(
                        f"groupby_aggregate: op {op!r} must be one of {_AGG_OPS}"
                    )
            normalized[column] = list(ops)
        if not rows:
            return []
        cols = columns_of(rows)
        for name in group_by:
            require_column(cols, name, "groupby_aggregate", param="group_by")
        for column in normalized:
            require_column(cols, column, "groupby_aggregate", param="aggs")
        groups: dict[tuple, list[dict]] = {}
        order: list[tuple] = []
        for row in rows:
            key = tuple(hashable(row.get(g)) for g in group_by)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(row)
        out = []
        for key in order:
            members = groups[key]
            new_row: dict[str, Any] = {g: value for g, value in zip(group_by, key)}
            for column, ops in normalized.items():
                non_null = [m.get(column) for m in members if m.get(column) is not None]
                numbers = [n for n in (as_number(v) for v in non_null) if n is not None]
                for op in ops:
                    name = f"{column}_{op}"
                    if op == "count":
                        new_row[name] = len(non_null)
                    elif op == "nunique":
                        new_row[name] = len({hashable(v) for v in non_null})
                    elif op == "sum":
                        new_row[name] = sum(numbers) if numbers else None
                    elif op == "mean":
                        new_row[name] = sum(numbers) / len(numbers) if numbers else None
                    else:  # min / max
                        if numbers:
                            new_row[name] = min(numbers) if op == "min" else max(numbers)
                        elif non_null:
                            strings = [str(v) for v in non_null]
                            new_row[name] = min(strings) if op == "min" else max(strings)
                        else:
                            new_row[name] = None
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        group_by = params.get("group_by")
        if isinstance(group_by, str):
            group_by = [group_by]
        aggs = params.get("aggs") or {}
        # Round 7 security fix: the aggregation output name and the source
        # column are BOTH routed through py() and emitted as a quoted kwargs
        # dict (**{...}) — adversarial column names can no longer break the
        # emitted-code artifact (pinned by tests/test_studio_security.py).
        pairs = []
        for column, ops in aggs.items():
            if isinstance(ops, str):
                ops = [ops]
            for op in ops or []:
                out_name = f"{column}_{op}"
                pairs.append(f"    {py(out_name)}: ({py(column)}, {py(op)}),")
        body = [
            f"df = df.groupby({list_literal(group_by)}, as_index=False).agg(**{{",
            *pairs,
            "})",
        ]
        # P1.4 fan-out note (ktx failure list, L03 F15): the studio's guard
        # attaches "fan-out: <G> groups from <N> rows — join/cardinality
        # warning (revenue double-counting pattern, ktx failure list)" to the
        # ActionResult when the group count ~= the row count; carry the same
        # warning in this pandas equivalent so out-of-studio runs check the
        # grain too (len(df) before vs. after the groupby).
        body.extend(
            [
                "# fan-out check: len(df) before vs. after — a group count near",
                "# the row count means group_by is near-unique; re-joining that",
                "# aggregate multiplies rows (revenue double-counting, ktx list).",
            ]
        )
        return "\n".join(code_lines("groupby_aggregate", ctx) + body)


@REGISTER(
    "sort_rows",
    "reshape",
    "Sort rows",
    "Stable sort by one column, ascending=True/False. Nulls always go last regardless of direction (pandas na_position='last').",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "ascending": {"type": "boolean"},
        },
        "required": ["column"],
    },
)
class SortRows:
    """Numeric columns sort numerically (with coercion); other columns sort
    by string representation. The sort is stable."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        ascending = params.get("ascending", True)
        if not isinstance(ascending, bool):
            raise ValueError(f"sort_rows: 'ascending' must be True or False, got {ascending!r}")
        if not rows:
            return []
        require_column(columns_of(rows), column, "sort_rows")
        non_null = [row for row in rows if row.get(column) is not None]
        nulls = [row for row in rows if row.get(column) is None]
        numbers = [as_number(row.get(column)) for row in non_null]
        if all(number is not None for number in numbers):
            keyed = sorted(
                zip(numbers, range(len(non_null)), non_null), key=lambda t: t[0]
            )
        else:
            keyed = sorted(
                zip(
                    [str(row.get(column)) for row in non_null],
                    range(len(non_null)),
                    non_null,
                ),
                key=lambda t: t[0],
            )
        ordered = [t[2] for t in keyed]
        if not ascending:
            ordered.reverse()
        return [dict(row) for row in ordered + nulls]

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        ascending = params.get("ascending", True)
        return "\n".join(
            code_lines("sort_rows", ctx)
            + [
                f"df = df.sort_values(by={py(column)}, ascending={ascending}, na_position='last')",
            ]
        )


@REGISTER(
    "sample_rows",
    "reshape",
    "Sample rows",
    "Downsample to at most n rows. method='strided' keeps every Nth row from the top (N = ceil(len/n)); 'head' keeps the first n; 'random_seed' draws n rows deterministically via random.Random(seed).",
    {
        "type": "object",
        "properties": {
            "n": {"type": "integer", "minimum": 0},
            "method": {"type": "string", "enum": list(_SAMPLE_METHODS)},
            "seed": {"type": "integer"},
        },
        "required": ["n"],
    },
)
class SampleRows:
    """Strided-first sampling, mirroring the harness philosophy. Never
    returns more than n rows; n >= row count returns everything; n = 0
    returns []."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        n = params.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError(f"sample_rows: 'n' must be a non-negative integer, got {n!r}")
        method = params.get("method", "strided")
        if method not in _SAMPLE_METHODS:
            raise ValueError(
                f"sample_rows: 'method' must be one of {_SAMPLE_METHODS}, got {method!r}"
            )
        seed = params.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"sample_rows: 'seed' must be an integer, got {seed!r}")
        if not rows or n == 0:
            return []
        if len(rows) <= n:
            return copy_rows(rows)
        if method == "head":
            picked: list[dict] = rows[:n]
        elif method == "strided":
            step = max(1, math.ceil(len(rows) / n))
            picked = rows[::step]
        else:  # random_seed
            picked = random.Random(seed).sample(rows, n)
        return [dict(row) for row in picked]

    def code(self, params: dict, ctx: dict) -> str:
        n = params.get("n")
        method = params.get("method", "strided")
        lines = code_lines("sample_rows", ctx)
        if method == "head":
            lines.append(f"df = df.head({n})")
        elif method == "random_seed":
            lines.append(f"df = df.sample(n={n}, random_state={params.get('seed', 0)})")
        else:
            lines.extend(
                [
                    "import math",
                    f"n = {n}",
                    "step = max(1, math.ceil(len(df) / n))",
                    "df = df.iloc[::step]",
                ]
            )
        return "\n".join(lines)


@REGISTER(
    "pivot_long",
    "reshape",
    "Pivot long (melt)",
    "Unpivot: melt the listed columns into two new columns (names from 'into', defaults 'variable'/'value'); all other columns are kept as id columns.",
    {
        "type": "object",
        "properties": {
            "columns": {"type": "array", "items": {"type": "string"}},
            "into": {
                "type": "object",
                "description": "{'variable': name, 'value': name} output column names",
            },
        },
        "required": ["columns"],
    },
)
class PivotLong:
    """Wide-to-long melt. Each input row expands to len(columns) rows in
    row-major order. 'into' names must not collide with existing columns."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        columns = params.get("columns")
        into = params.get("into") or {}
        if not isinstance(columns, (list, tuple)) or not columns:
            raise ValueError("pivot_long: 'columns' must be a non-empty list of columns to melt")
        if not isinstance(into, dict):
            raise ValueError("pivot_long: 'into' must be {'variable': name, 'value': name} or omitted")
        var_name = into.get("variable", "variable")
        val_name = into.get("value", "value")
        if not isinstance(var_name, str) or not var_name or not isinstance(val_name, str) or not val_name:
            raise ValueError("pivot_long: 'into' variable/value names must be non-empty strings")
        if not rows:
            return []
        cols = columns_of(rows)
        require_columns(cols, columns, "pivot_long")
        id_cols = [c for c in cols if c not in set(columns)]
        for name in (var_name, val_name):
            if name in cols:
                raise ValueError(
                    f"pivot_long: 'into' name {name!r} collides with an existing column; columns: {cols}"
                )
        out = []
        for row in rows:
            for column in columns:
                new_row = {c: row[c] for c in id_cols if c in row}
                new_row[var_name] = column
                new_row[val_name] = row.get(column)
                out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        columns = params.get("columns") or []
        into = params.get("into") or {}
        var_name = into.get("variable", "variable")
        val_name = into.get("value", "value")
        ctx_cols = ctx.get("columns") if isinstance(ctx, dict) else None
        if isinstance(ctx_cols, (list, tuple)) and ctx_cols:
            id_cols = [c for c in ctx_cols if c not in set(columns)]
            id_literal = list_literal(id_cols)
        else:
            id_literal = "[c for c in df.columns if c not in %s]" % list_literal(columns)
        return "\n".join(
            code_lines("pivot_long", ctx)
            + [
                f"df = df.melt(id_vars={id_literal}, value_vars={list_literal(columns)}, "
                f"var_name={py(var_name)}, value_name={py(val_name)})",
            ]
        )
