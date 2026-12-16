"""studio/charts.py — Vega-Lite v5 charts for DataLake datasets (agent: platform-charts).

Contract (studio/CONTRACTS.md):

    make_chart(lake, dataset, kind, columns=None, version=None, **opts) -> dict
    render_html(charts, title, out_path) -> str
    ascii_preview(lake, dataset, column, bins=30, width=40, kind=None) -> str

Every spec is a self-contained Vega-Lite v5 JSON object: data travels INLINE
as ``"values"`` (no server round-trip, no named datasets), so a spec is valid
wherever it is dropped (browser, notebook, file). Strict stdlib chart math —
binning, quantiles, Pearson r, group means are computed here in pure Python
from the profiler's own ``parse_dirty_numeric`` — NO plotting packages. The
browser-side stack (vega 5 + vega-lite 5 + vega-embed 6) is loaded from CDN
only inside the HTML file emitted by ``render_html``.

THE ANALYSIS-SAMPLE PATH (Wave 12 B2, Panel-3 blockers #3/#8)
-------------------------------------------------------------
Every kind renders on the lake's ANALYSIS SAMPLE — the same bounded strided
sample (``datalake.ANALYSIS_SAMPLE_ROWS`` = 50,000 rows) the harness and
profiler consume — never on a full ``get_rows`` materialization. KC12b
py-spy-pinned ``get_rows`` as THE ingest wall (~3.9 KB/row, ~178 GB
extrapolated at Criteo's 45.8M rows); a chart that reads the full version
re-creates that wall for a picture. The sample is taken by streaming the
stored version in chunks (``_iter_version_row_chunks`` — the run card's
KC12 fix) and keeping every stride-th row, so memory holds one chunk plus
the <=50k sample, never the dataset. On any version within the cap the
sample IS the full read-back and every chart is byte-identical to the old
full-read path; above it, the description discloses the sampling
("rendered on the strided analysis sample of N of M rows") on every kind.

Kinds
-----
============  =====================================================  ================================
kind          needs (auto-picked when ``columns`` is None)           renders
============  =====================================================  ================================
histogram     1 numeric column (monetary-tagged preferred)           pre-binned bars, auto 15-30 bins
bar           1 categorical/boolean column (status-tagged first)    top-N value-count bars (default 20)
time_series   temporal x + numeric y                                raw rows as a line (in time order)
scatter       2 numeric columns                                     point plot (strided cap 2000)
box           >=1 numeric columns                                   five-number summary box (approx)
correlation   >=2 numeric columns                                   Pearson r rect heatmap (k x k)
missingness   any columns (all by default)                           per-column null-ratio bars
feature_vs_target  numeric: binned mean-target-rate curve +         the supervised workhorse
               box-by-class; categorical: target-rate bars
compare       1 column, two versions                                v1/v2 overlaid histogram or bars
agg_time_series  temporal x + numeric y                             daily/weekly/monthly mean+count
profile_dashboard  (auto 6-chart grid; see below)                   concat grid
============  =====================================================  ================================

The three Wave-12 kinds (the Panel's "See" step):

* **feature_vs_target** — the #1 missing supervised workhorse. A NUMERIC
  feature renders as a two-panel composite: the binned mean-target-rate
  curve (the signal/leak detector the screens cannot show) plus a
  box-by-class five-number summary of the feature per target class. A
  CATEGORICAL/boolean feature generalizes the dashboard's ``target_rate``
  bars to any requested column (group mean of the target per top category).
  The target is the profile's ``resolved_target`` (or
  ``columns=[feature, target]``). The Porto sentinel case is exactly this
  chart: the -1 code's target rate towers over the real codes.
* **compare** — the "does -1->null help?" chart: one column, two stored
  versions overlaid (the requested/latest version vs its previous, or
  ``compare_version=N``). Numeric columns overlay shared-edge histograms
  (the -1 mass visibly vanishes in v2); categorical columns overlay
  top-N value-count bars per version. Shared bin edges / top-N sets keep
  the overlay honest — two independent binnings would lie about the diff.
* **agg_time_series** — the raw-``time_series`` 1M-point hairball's
  replacement at scale: rows are aggregated SERVER-SIDE (in-process over
  the bounded analysis sample) to daily/weekly/monthly periods
  (``freq`` opt), rendering the per-period MEAN and COUNT — never raw
  rows. Temporal axis, periods sorted, skips disclosed.

Honest approximations (documented, never hidden)
-------------------------------------------------
* **box** — Vega-Lite has no built-in boxplot aggregation for pre-computed
  data, so the spec is a layered *approximation*: a ``rule`` whisker spanning
  min -> max (NOT the classic 1.5xIQR fences), a ``bar`` for the IQR (q1-q3),
  and a ``tick`` for the median. Outliers are not drawn. The description says so.
* **correlation** — Pearson r over PAIRWISE-COMPLETE rows (each cell uses the
  rows where both columns are present). The diagonal is 1.0 by definition; a
  pair with zero variance is undefined and reported as 0.0 (noted in the
  description). Off-diagonal pairs with < 2 shared rows are also 0.0.
* **time_series / scatter** — raw rows, no aggregation or smoothing; rows with
  a null or unparsable axis value are skipped (counted in the description).
  On large series ``agg_time_series`` is the honest alternative (the note
  says so once n crosses 1,000).
* **agg_time_series** — periods are computed only over rows whose temporal
  cell parses as ISO-8601 (``datetime.fromisoformat``); unparsable rows are
  skipped and counted, never guessed. Weekly periods anchor to Mondays.
* **compare** — bin edges span the UNION of both versions' values; a bin
  empty in one version still renders (count 0) so the overlay never hides
  mass. Nulls are skipped per version and disclosed per version.
* **histogram on a non-numeric column** — if the chosen column is profiled as
  a string dtype but its values parse via ``parse_dirty_numeric`` (currency
  strings, thousands separators, ...), the values are coerced and the
  description notes the coercion. Unparsable/null cells are skipped.

Disclosure control (P1.12 — small-cell suppression, L14 F22)
------------------------------------------------------------
Grouped CATEGORICAL outputs — the ``bar`` top-N value-count chart, the
dashboard's ``target_rate`` group-mean bars, ``feature_vs_target``'s
categorical path and box-by-class class groups, and ``compare``'s
categorical top-N — suppress category cells whose row count falls below
``min_cell`` (default :data:`MIN_CELL_DEFAULT` = 5)
and say so in the description ("cells < 5 suppressed (disclosure control)").
``min_cell=0`` opts out entirely; ``min_cell=N`` tunes the threshold. When
EVERY cell falls below the threshold the chart would be empty, so the
waiver is explicit instead: all cells are shown and the description states
that nothing was suppressible (do not publish). This is deterministic,
auditable suppression in the standard statistical-disclosure style — it is
a convention, NOT a formal guarantee (no complementary suppression of
margins, no k-anonymity proof).

Exempt by design: ``correlation`` and ``missingness`` are aggregate
statistics over columns (a Pearson r or a null ratio is not the count of an
identifiable category), and ``histogram`` / ``box`` / ``scatter`` /
``time_series`` plot numeric distributions, not per-category cells. The
``feature_vs_target`` rate curve's equal-width bins and ``compare``'s
numeric histograms are distributions too (the box-by-class class groups
and every categorical grouping are NOT exempt — they are suppressed like
``bar``). The
DIR-style tables and every other domain-side grouped output (e.g. the HR
harness's adverse-impact tables) are NOT chart-layer outputs — their
disclosure handling is owned by the domain harnesses, not by charts.py.

profile_dashboard heuristics (deliberately simple, all documented)
------------------------------------------------------------------
Builds a 6-chart grid (Vega-Lite ``concat`` with ``columns`` wrapping) from
the stored profile's semantic tags and domain hints, in this priority order:

1. a temporal column exists -> ``time_series`` leads (this is the
   "industry=timeseries leads with time_series" hint);
2. histogram of the best numeric column (monetary > balance > rate_or_ratio
   tagged preferred; the resolved target is de-prioritized unless it is the
   only numeric column);
3. a resolved target (``profile.metadata["resolved_target"]``) plus a
   categorical column -> target-rate bars = group mean of the target by the
   top categories (the banking hint);
4. bar chart of the best categorical column (status-tagged preferred);
5. missingness (always applicable);
6. correlation heatmap of the top-8 numeric columns (needs >= 2);
7. padding: further histograms / bars / time_series until 6 charts.

If fewer than 6 charts apply to a dataset, the grid ships fewer and the
description says so. Heuristic choices never invent data: every candidate
chart is built from the same builders as the standalone kinds, and a builder
that cannot run (e.g. no numeric values) is skipped, not faked.

Column validation: unknown columns, unknown kinds, and kind-vs-dtype
mismatches raise ``ValueError`` with the available columns/kinds listed.
"""
from __future__ import annotations

import html as _html
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from libs.harness_core.profiler import parse_dirty_numeric, profile_tabular_data
from studio.datalake import ANALYSIS_SAMPLE_ROWS

__all__ = [
    "CHART_KINDS",
    "CHART_SAMPLE_ROWS",
    "MIN_CELL_DEFAULT",
    "ascii_preview",
    "column_chart_links",
    "make_chart",
    "render_html",
]

VEGA_LITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"
VEGA_CDN = "https://cdn.jsdelivr.net/npm/vega@5"
VEGA_LITE_CDN = "https://cdn.jsdelivr.net/npm/vega-lite@5"
VEGA_EMBED_CDN = "https://cdn.jsdelivr.net/npm/vega-embed@6"

CHART_KINDS = (
    "histogram",
    "bar",
    "time_series",
    "scatter",
    "box",
    "correlation",
    "missingness",
    "feature_vs_target",
    "compare",
    "agg_time_series",
    "profile_dashboard",
)

#: The analysis-sample cap every chart renders on (Wave 12 B2, blockers
#: #3/#8): the SAME ``datalake.ANALYSIS_SAMPLE_ROWS`` the harness and
#: profiler sample by — one constant, one sampling discipline, so a chart
#: can never diverge from the screens' idea of the data. Re-exported for
#: readability at the chart layer.
CHART_SAMPLE_ROWS = ANALYSIS_SAMPLE_ROWS

#: Semantic-tag preference used to pick the "best" numeric measure
#: (matches the profiler's monetary / balance / rate_or_ratio tags).
_TAG_PREFERENCE = ("monetary", "balance", "rate_or_ratio")

#: P1.12 (L14 F22): default small-cell threshold — category cells with fewer
#: rows than this are suppressed from grouped categorical charts (bar /
#: target_rate). Standard statistical-disclosure practice; a convention, not
#: a formal guarantee.
MIN_CELL_DEFAULT = 5

#: Terminal histogram partial-block ladder (1/8 .. 7/8 of one block).
_PARTIAL_BLOCKS = "▏▎▍▌▋▊▉"

# Null detection mirrors the profiler's token set (libs/harness_core/profiler.py
# ``_NULL_STRINGS``). Kept local on purpose: the chart layer must not import
# private profiler internals, but missingness ratios must agree with the
# profiler's idea of "missing" or the two layers would tell different stories.
_BOM = "\ufeff"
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


# --------------------------------------------------------------------- value helpers


def _is_null(value: Any) -> bool:
    """Profiler-compatible null test (None, NaN/Inf floats, null-token strings)."""
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        try:
            return math.isnan(float(value)) or math.isinf(float(value))
        except (TypeError, ValueError, OverflowError):
            return False
    if isinstance(value, str):
        return value.strip().lower() in _NULL_STRINGS
    return False


def _r(value: float, digits: int = 6) -> float:
    """Round a float for JSON embedding (keeps specs free of 0.30000000000000004 noise)."""
    return round(float(value), digits)


def _fmt_num(value: float) -> str:
    """Compact fixed-ish number formatting for terminal labels."""
    return f"{value:.6g}"


def _display_columns(rows: list[dict[str, Any]]) -> list[str]:
    """Union of row keys as display names, first-seen order (matches the profiler)."""
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            display = key[1:] if isinstance(key, str) and key.startswith(_BOM) else str(key)
            if display not in seen:
                seen.add(display)
                columns.append(display)
    return columns


class _Series:
    """Parsed numeric view of one column: values + null/unparsable tallies."""

    __slots__ = ("values", "null_count", "unparsable_count", "coerced")

    def __init__(self) -> None:
        self.values: list[float] = []
        self.null_count = 0
        self.unparsable_count = 0
        self.coerced = False

    @property
    def present_count(self) -> int:
        return len(self.values) + self.unparsable_count

    def skip_notes(self) -> list[str]:
        notes: list[str] = []
        if self.null_count:
            notes.append(f"nulls skipped={self.null_count}")
        if self.unparsable_count:
            notes.append(f"unparsable skipped={self.unparsable_count}")
        return notes


def _numeric_series(rows: list[dict[str, Any]], column: str) -> _Series:
    """Parse one column's cells through parse_dirty_numeric; nulls are neither parsed nor 'unparsable'."""
    series = _Series()
    for row in rows:
        value = row.get(column)
        if _is_null(value):
            series.null_count += 1
            continue
        parsed = parse_dirty_numeric(value)
        if parsed is None:
            series.unparsable_count += 1
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            series.coerced = True
        series.values.append(parsed)
    return series


def _temporal_value(value: Any) -> str | None:
    """Normalize one cell for a Vega-Lite temporal axis (ISO-8601 string), or None."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _temporal_sort_key(text: str) -> tuple[int, Any]:
    """Sort key mixing parsed datetimes with lexicographic fallback (never raises)."""
    try:
        return (0, datetime.fromisoformat(text))
    except ValueError:
        return (1, text)


# --------------------------------------------------------------------- stats (pure Python)


def _auto_bins(n_values: int, distinct: int) -> int:
    """Auto bin count: Sturges' rule clamped into the contract's ~15-30 band, then clamped to the distinct count."""
    sturges = math.ceil(math.log2(max(2, n_values)) + 1)
    return max(2, min(30, sturges, max(1, distinct)))


def _bin_counts(values: list[float], bins: int) -> list[tuple[float, float, int]]:
    """Equal-width binning; returns [(bin_start, bin_end, count)] covering every bin (empties included)."""
    lo = min(values)
    hi = max(values)
    if hi <= lo:
        # Degenerate (all values identical): one honest bin [lo, lo+1).
        return [(lo, lo + 1.0, len(values))]
    width = (hi - lo) / bins
    edges = [lo + width * i for i in range(bins + 1)]
    counts = [0] * bins
    for value in values:
        index = int((value - lo) / width)
        if index >= bins:  # the exact maximum lands in the last bin
            index = bins - 1
        elif index < 0:
            index = 0
        counts[index] += 1
    return [(edges[i], edges[i + 1], counts[i]) for i in range(bins)]


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation quantile (numpy's default method), pure Python."""
    if not sorted_values:
        raise ValueError("_quantile needs at least one value")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[int(position)]
    frac = position - lower
    return sorted_values[lower] + frac * (sorted_values[upper] - sorted_values[lower])


def _five_number(values: list[float]) -> dict[str, float]:
    """Tukey five-number summary: min, q1, median, q3, max."""
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "q1": _quantile(ordered, 0.25),
        "median": _quantile(ordered, 0.5),
        "q3": _quantile(ordered, 0.75),
        "max": ordered[-1],
    }


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson r, or None when undefined (n < 2 or zero variance in either vector)."""
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    r = sxy / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, r))


def _value_counts(
    rows: list[dict[str, Any]], column: str, *, label_limit: int = 40
) -> list[tuple[str, int]]:
    """Non-null value frequencies as [(label, count)], most frequent first (ties by label)."""
    counts: dict[str, int] = {}
    for row in rows:
        value = row.get(column)
        if _is_null(value):
            continue
        label = str(value)
        if len(label) > label_limit:
            label = label[: label_limit - 1] + "…"
        counts[label] = counts.get(label, 0) + 1
    return sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


# --------------------------------------------------------------------- options plumbing


def _int_opt(opts: dict[str, Any], key: str, lo: int, hi: int, default: int | None = None) -> int | None:
    """Fetch and validate an int option; ``default`` returned when absent or None."""
    value = opts.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"opts[{key!r}] must be an int, got {value!r}")
    if value < lo or value > hi:
        raise ValueError(f"opts[{key!r}] must be between {lo} and {hi}, got {value}")
    return value


def _min_cell_opt(opts: dict[str, Any]) -> int:
    """Validated P1.12 small-cell threshold; 0 disables suppression."""
    value = _int_opt(opts, "min_cell", 0, 1_000_000, default=MIN_CELL_DEFAULT)
    assert value is not None
    return value


def _suppress_small_cells(
    cells: list[tuple[str, int]],
    min_cell: int,
    notes: list[str],
    what: str,
) -> list[tuple[str, int]]:
    """P1.12 disclosure control: drop ``(label, count)`` cells with
    ``count < min_cell`` (most-frequent-first order is preserved).

    When EVERY cell is below the threshold the chart would be empty, so the
    waiver is explicit: all cells stay and the note says nothing was
    suppressible — the analyst sees the small-sample state instead of a
    blank chart. With ``min_cell <= 0`` this is a no-op (the opt-out).
    """
    if min_cell <= 0 or not cells:
        return cells
    visible = [cell for cell in cells if cell[1] >= min_cell]
    if not visible:
        notes.append(
            f"all {len(cells)} {what} cell(s) below the disclosure threshold "
            f"({min_cell}): nothing suppressible — shown unsuppressed "
            "(small-cell suppression waived; do not publish)"
        )
        return cells
    if len(visible) < len(cells):
        notes.append(
            f"cells < {min_cell} suppressed (disclosure control): "
            f"{len(cells) - len(visible)} {what} label(s) hidden"
        )
    return visible


def _normalize_columns_arg(columns: Any) -> list[str] | None:
    """Normalize the ``columns`` argument to a de-duplicated list[str] (None = auto)."""
    if columns is None:
        return None
    if isinstance(columns, str):
        columns = [columns]
    if not isinstance(columns, (list, tuple)):
        raise ValueError(
            f"columns must be None, a column name, or a list of column names, got {type(columns).__name__}"
        )
    normalized: list[str] = []
    for column in columns:
        if not isinstance(column, str):
            raise ValueError(f"column names must be strings, got {type(column).__name__} ({column!r})")
        if column not in normalized:
            normalized.append(column)
    return normalized or None


# ------------------------------------------------------------- the sample path

#: The deterministic sampling note every kind's description carries when the
#: stored version exceeds the cap (Wave 12 B2 — disclosed, never silent).
_SAMPLE_NOTE = (
    "rendered on the strided analysis sample of {sample:,} of {total:,} rows "
    f"(the harness's <={ANALYSIS_SAMPLE_ROWS:,}-row sample; KC12b: get_rows "
    "materializing 45.8M rows was the ~178GB wall)"
)


def _chart_rows(lake: Any, dataset: str, version: int | None = None,
                cap: int = CHART_SAMPLE_ROWS) -> tuple[list[dict[str, Any]], int, int]:
    """The lake's bounded strided analysis sample for charting (Wave 12 B2).

    Every chart's row source. Streams the stored version in chunks
    (``lake._iter_version_row_chunks`` — the run card's KC12 streaming fix,
    same typing semantics as ``get_rows``) and keeps every stride-th row
    where the stride is ``ceil(row_count / cap)`` computed from the
    REGISTRY row count (the exact ``datalake._analysis_sample`` /
    ``_csv_sample`` arithmetic the harness's own profiling uses). Memory
    holds one chunk plus the <=cap sample — never the dataset. Within the
    cap the stride is 1 and the sample IS the full read-back, so small-data
    charts stay byte-identical to the pre-wave-12 full-read path.

    Returns ``(rows, row_count, stride)``; raises the lake's own
    ValueError shapes for unknown datasets/versions.
    """
    latest = lake.latest_version(dataset)
    if version is None:
        version = latest
    else:
        try:
            version = int(version)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"version must be an int or None, got {version!r}") from exc
        if version < 1 or not lake._version_exists(dataset, version):
            raise ValueError(
                f"dataset {dataset!r} has no version {version} "
                f"(available: {lake._available_versions(dataset)})"
            )
    row_count, _column_count = lake._version_row_counts(dataset, version)
    stride = -(-row_count // cap) if row_count > cap else 1
    rows: list[dict[str, Any]] = []
    index = 0
    for chunk in lake._iter_version_row_chunks(dataset, version):
        for row in chunk:
            if index % stride == 0:
                rows.append(row)
            index += 1
    return rows, row_count, stride


def _sample_note(sample: int, total: int) -> str:
    return _SAMPLE_NOTE.format(sample=sample, total=total)


# --------------------------------------------------------------------- per-call context


class _Ctx:
    """Per-call context: fetched rows + profile views + validated options."""

    def __init__(
        self,
        dataset: str,
        rows: list[dict[str, Any]],
        profile: Any,
        row_cols: list[str],
        requested: list[str] | None,
        opts: dict[str, Any],
    ) -> None:
        self.dataset = str(dataset)
        self.rows = rows
        self.profile = profile
        self.row_cols = row_cols
        self.requested = requested
        self.opts = opts
        self.dtypes: dict[str, str] = {col.name: col.dtype for col in profile.columns}
        self.tags: dict[str, list[str]] = {
            col.name: list(col.semantic_tags) for col in profile.columns
        }

    # ---- column views (always intersected with the actual row columns) ----
    def dtype(self, column: str) -> str:
        return self.dtypes.get(column, "unknown")

    def numeric_columns(self, universe: list[str] | None = None) -> list[str]:
        pool = universe if universe is not None else self.row_cols
        if self.requested is not None:
            pool = [c for c in pool if c in set(self.requested)]
        return [c for c in pool if self.dtypes.get(c) == "numeric"]

    def coercible_columns(self) -> list[str]:
        """Non-numeric-dtype columns that still hold >=1 parseable value (dirty numerics)."""
        found: list[str] = []
        for column in self.row_cols:
            if self.dtypes.get(column) == "numeric":
                continue
            for row in self.rows:
                value = row.get(column)
                if not _is_null(value) and parse_dirty_numeric(value) is not None:
                    found.append(column)
                    break
        return found

    def temporal_columns(self) -> list[str]:
        return [
            c
            for c in self.row_cols
            if self.dtypes.get(c) == "datetime" or "temporal" in self.tags.get(c, [])
        ]

    def categorical_columns(self) -> list[str]:
        return [c for c in self.row_cols if self.dtypes.get(c) in ("categorical", "boolean")]

    def resolved_target(self) -> str | None:
        target = (self.profile.metadata or {}).get("resolved_target")
        if isinstance(target, str) and target in self.row_cols:
            return target
        return None

    # ------------------------------------------------------------------ auto-picks
    def free(self) -> "_Ctx":
        """A requested-free view of the same rows/profile for auto-picks
        (``numeric_columns`` intersects with ``requested`` by design — the
        auto-pickers below must see the WHOLE column universe, e.g. the
        agg value column when only the time column was requested)."""
        return _Ctx(self.dataset, self.rows, self.profile, self.row_cols, None, self.opts)

    # ---- preference pickers ----
    def rank_numeric(self, columns: list[str]) -> list[str]:
        """Numeric columns by tag preference (monetary > balance > rate), then row order."""
        tag_rank = {
            tag: rank for rank, tag in enumerate(_TAG_PREFERENCE)
        }
        order = {column: index for index, column in enumerate(self.row_cols)}

        def key(column: str) -> tuple[int, int]:
            ranks = [tag_rank[t] for t in self.tags.get(column, []) if t in tag_rank]
            return (min(ranks) if ranks else len(tag_rank), order.get(column, len(order)))

        return sorted(columns, key=key)

    def best_numeric(self, columns: list[str], exclude: set[str] = frozenset()) -> str | None:
        """Preferred numeric column; falls back to an excluded one rather than None."""
        ranked = self.rank_numeric(columns)
        for column in ranked:
            if column not in exclude:
                return column
        return ranked[0] if ranked else None

    def best_categorical(self, columns: list[str]) -> str | None:
        for column in columns:
            if "status" in self.tags.get(column, []):
                return column
        return columns[0] if columns else None


def _wrap_unit(dataset: str, subkind: str, unit: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    """Attach the contract description (+ '; '-joined notes) to a unit spec."""
    description = f"agentml studio: {dataset} {subkind}"
    if notes:
        description += "; " + "; ".join(notes)
    wrapped: dict[str, Any] = {"description": description}
    wrapped.update(unit)
    return wrapped


def _apply_size_opts(unit: dict[str, Any], opts: dict[str, Any]) -> None:
    for key in ("width", "height"):
        value = _int_opt(opts, key, 20, 4000)
        if value is not None:
            unit[key] = value


# --------------------------------------------------------------------- unit builders
# Each builder returns (unit_spec_without_$schema, notes); every raise is a
# ValueError with an actionable message.


def _chart_histogram(ctx: _Ctx) -> tuple[dict[str, Any], list[str]]:
    numeric = ctx.numeric_columns()
    if ctx.requested:
        column = ctx.requested[0]
    elif numeric:
        column = ctx.best_numeric(numeric)
    else:
        dirty = ctx.coercible_columns()
        column = dirty[0] if dirty else None
    if column is None:
        raise ValueError(
            f"histogram needs a numeric column; dataset {ctx.dataset!r} has none "
            f"(columns: {', '.join(ctx.row_cols)})"
        )
    series = _numeric_series(ctx.rows, column)
    if not series.values:
        raise ValueError(
            f"histogram needs a numeric column; {column!r} (dtype {ctx.dtype(column)}) has no "
            f"numeric values (nulls={series.null_count}, unparsable={series.unparsable_count})"
        )
    bins = _int_opt(ctx.opts, "bins", 2, 1000)
    if bins is None:
        bins = _auto_bins(len(series.values), len(set(series.values)))
    counts = _bin_counts(series.values, bins)
    values = [
        {"bin_start": _r(lo), "bin_end": _r(hi), "count": count} for lo, hi, count in counts
    ]
    notes = [f"bins={bins}", f"n={len(series.values)} numeric values"]
    if series.coerced:
        notes.append(
            f"column {column!r} profiled as {ctx.dtype(column)} — values coerced via parse_dirty_numeric "
            f"({len(series.values)} of {series.present_count} present values parsed)"
        )
    notes.extend(series.skip_notes())
    x_enc: dict[str, Any] = {"field": "bin_start", "type": "quantitative", "title": column}
    if min(series.values) > 0:
        x_enc["scale"] = {"zero": False}
    unit = {
        "title": _shorten(str(ctx.opts.get("title") or f"{column} — distribution ({bins} bins)"), 120),
        "data": {"values": values},
        "mark": {"type": "bar", "tooltip": True},
        "encoding": {
            "x": x_enc,
            "x2": {"field": "bin_end"},
            "y": {"field": "count", "type": "quantitative", "title": "rows per bin"},
        },
    }
    return unit, notes


def _chart_bar(ctx: _Ctx) -> tuple[dict[str, Any], list[str]]:
    if ctx.requested:
        column = ctx.requested[0]
    else:
        column = ctx.best_categorical(ctx.categorical_columns())
    if column is None:
        raise ValueError(
            f"bar needs a categorical column; dataset {ctx.dataset!r} has none "
            f"(columns: {', '.join(ctx.row_cols)})"
        )
    if ctx.dtype(column) == "numeric":
        raise ValueError(
            f"bar expects a categorical column; {column!r} profiles as numeric — use kind='histogram'"
        )
    counts = _value_counts(ctx.rows, column)
    if not counts:
        raise ValueError(
            f"column {column!r} of dataset {ctx.dataset!r} has no non-null values to count"
        )
    top_n = _int_opt(ctx.opts, "top_n", 1, 1000, default=20)
    assert top_n is not None
    distinct_total = len(counts)
    # P1.12 small-cell suppression (default on; min_cell=0 opts out).
    notes: list[str] = []
    counts = _suppress_small_cells(counts, _min_cell_opt(ctx.opts), notes, "category")
    values = [
        {"value": _shorten(label, 40), "count": count} for label, count in counts[:top_n]
    ]
    notes.insert(0, f"top {len(values)} of {distinct_total} distinct values")
    skipped_nulls = sum(1 for row in ctx.rows if _is_null(row.get(column)))
    if skipped_nulls:
        notes.append(f"nulls skipped={skipped_nulls}")
    unit = {
        "title": _shorten(str(ctx.opts.get("title") or f"{column} — top values"), 120),
        "data": {"values": values},
        "mark": {"type": "bar", "tooltip": True},
        "encoding": {
            "y": {
                "field": "value",
                "type": "nominal",
                "sort": {"field": "count", "order": "descending"},
                "title": column,
            },
            "x": {"field": "count", "type": "quantitative", "title": "rows"},
        },
    }
    return unit, notes


def _chart_time_series(ctx: _Ctx) -> tuple[dict[str, Any], list[str]]:
    temporal = ctx.temporal_columns()
    numeric = ctx.numeric_columns()
    if ctx.requested:
        x_col = ctx.requested[0]
        y_col = ctx.requested[1] if len(ctx.requested) > 1 else None
    else:
        x_col = temporal[0] if temporal else None
        y_col = None
    if y_col is None:
        y_col = ctx.best_numeric(numeric, exclude={x_col} if x_col else frozenset())
    if x_col is None:
        raise ValueError(
            f"time_series needs a temporal x column; dataset {ctx.dataset!r} has none "
            f"(columns: {', '.join(ctx.row_cols)})"
        )
    if x_col not in temporal:
        raise ValueError(
            f"time_series needs a temporal x column; {x_col!r} profiles as "
            f"{ctx.dtype(x_col)} (temporal columns: {', '.join(temporal) or 'none'}); "
            "try the parse_dates preprocessing action first"
        )
    if y_col is None:
        raise ValueError(
            f"time_series needs a numeric y column; dataset {ctx.dataset!r} has none besides {x_col!r}"
        )
    if ctx.dtype(y_col) == "datetime":
        raise ValueError(
            f"time_series y column {y_col!r} profiles as datetime, not numeric — pass a numeric measure"
        )
    pairs: list[tuple[str, float]] = []
    skipped = 0
    coerced = False
    for row in ctx.rows:
        x_value = _temporal_value(row.get(x_col))
        raw_y = row.get(y_col)
        if x_value is None or _is_null(raw_y):
            skipped += 1
            continue
        y_value = parse_dirty_numeric(raw_y)
        if y_value is None:
            skipped += 1
            continue
        if isinstance(raw_y, bool) or not isinstance(raw_y, (int, float)):
            coerced = True
        pairs.append((x_value, y_value))
    if not pairs:
        raise ValueError(
            f"time_series found no rows where both {x_col!r} is temporal and {y_col!r} is numeric "
            f"({skipped} rows skipped)"
        )
    pairs.sort(key=lambda pair: _temporal_sort_key(pair[0]))
    values = [{x_col: x_value, y_col: _r(y_value)} for x_value, y_value in pairs]
    mark = str(ctx.opts.get("mark", "line")).lower()
    if mark not in {"line", "area", "point", "trail"}:
        raise ValueError(
            f"opts['mark'] must be one of line/area/point/trail for time_series, got {mark!r}"
        )
    mark_def: dict[str, Any] = {"type": mark, "tooltip": True}
    if mark in {"line", "trail"}:
        mark_def["point"] = True
    notes = [f"n={len(pairs)} rows plotted in time order (raw rows, no aggregation)"]
    if len(pairs) > 1000:
        # Wave 12 (B2, blocker #8): the raw-rows kind's honest escape hatch —
        # at scale this spec is the 1M-point hairball the panel rejected.
        notes.append(
            f"{len(pairs)} raw points is past readable density — use kind='agg_time_series' "
            "(daily/weekly/monthly mean+count, aggregated server-side) for large series"
        )
    if coerced:
        notes.append(f"y column {y_col!r} coerced via parse_dirty_numeric")
    if skipped:
        notes.append(f"rows skipped={skipped} (null or unparsable on either axis)")
    unit = {
        "title": _shorten(str(ctx.opts.get("title") or f"{y_col} over {x_col}"), 120),
        "data": {"values": values},
        "mark": mark_def,
        "encoding": {
            "x": {"field": x_col, "type": "temporal", "title": x_col},
            "y": {"field": y_col, "type": "quantitative", "title": y_col},
        },
    }
    return unit, notes


def _chart_scatter(ctx: _Ctx) -> tuple[dict[str, Any], list[str]]:
    numeric = ctx.numeric_columns()
    if ctx.requested and len(ctx.requested) >= 2:
        x_col, y_col = ctx.requested[0], ctx.requested[1]
    elif ctx.requested:
        x_col = ctx.requested[0]
        y_col = ctx.best_numeric(numeric, exclude={x_col})
    else:
        ranked = ctx.rank_numeric(numeric)
        x_col, y_col = (ranked[0], ranked[1]) if len(ranked) >= 2 else (None, None)
    if x_col is None or y_col is None:
        raise ValueError(
            f"scatter needs two numeric columns; dataset {ctx.dataset!r} has "
            f"{len(numeric)} numeric-dtype column(s): {', '.join(numeric) or 'none'}"
        )
    pairs: list[tuple[float, float]] = []
    skipped = 0
    for row in ctx.rows:
        raw_x, raw_y = row.get(x_col), row.get(y_col)
        if _is_null(raw_x) or _is_null(raw_y):
            skipped += 1
            continue
        x_value, y_value = parse_dirty_numeric(raw_x), parse_dirty_numeric(raw_y)
        if x_value is None or y_value is None:
            skipped += 1
            continue
        pairs.append((x_value, y_value))
    if not pairs:
        raise ValueError(
            f"scatter found no rows where both {x_col!r} and {y_col!r} are numeric "
            f"({skipped} rows skipped)"
        )
    max_points = _int_opt(ctx.opts, "max_points", 10, 100_000, default=2000)
    assert max_points is not None
    total_pairs = len(pairs)
    if total_pairs > max_points:
        stride = -(-total_pairs // max_points)  # systematic strided sample
        pairs = pairs[::stride]
    values = [{x_col: _r(x_value), y_col: _r(y_value)} for x_value, y_value in pairs]
    notes = [f"n={len(values)} points"]
    if len(values) < total_pairs:
        notes.append(f"strided sample of {len(values)} from {total_pairs} numeric pairs")
    if skipped:
        notes.append(f"rows skipped={skipped} (null or unparsable on either axis)")
    unit = {
        "title": _shorten(str(ctx.opts.get("title") or f"{y_col} vs {x_col}"), 120),
        "data": {"values": values},
        "mark": {"type": "point", "tooltip": True},
        "encoding": {
            "x": {"field": x_col, "type": "quantitative", "title": x_col},
            "y": {"field": y_col, "type": "quantitative", "title": y_col},
        },
    }
    return unit, notes


def _chart_box(ctx: _Ctx) -> tuple[dict[str, Any], list[str]]:
    numeric = ctx.numeric_columns()
    columns = ctx.requested if ctx.requested else (numeric or ctx.coercible_columns())
    if not columns:
        raise ValueError(
            f"box needs at least one numeric column; dataset {ctx.dataset!r} has none "
            f"(columns: {', '.join(ctx.row_cols)})"
        )
    summaries: list[dict[str, Any]] = []
    notes: list[str] = [
        "approximate box plot: Tukey five-number summary; bar = IQR (q1-q3), rule whiskers span "
        "min->max (NOT 1.5xIQR fences), tick = median; outliers are not shown"
    ]
    for column in columns:
        series = _numeric_series(ctx.rows, column)
        if not series.values:
            raise ValueError(
                f"box column {column!r} has no numeric values "
                f"(nulls={series.null_count}, unparsable={series.unparsable_count})"
            )
        summary = _five_number(series.values)
        summaries.append({"column": column, **{key: _r(value) for key, value in summary.items()}})
        if series.coerced:
            notes.append(f"column {column!r} coerced via parse_dirty_numeric")
        notes.extend(
            f"{column}: {note}" for note in series.skip_notes()
        )
    unit = {
        "title": _shorten(str(ctx.opts.get("title") or f"{', '.join(columns)} — five-number summary"), 120),
        "data": {"values": summaries},
        "layer": [
            {
                "mark": {"type": "rule", "color": "#7a8194", "strokeWidth": 1},
                "encoding": {
                    "x": {"field": "column", "type": "nominal", "title": "column"},
                    "y": {"field": "min", "type": "quantitative", "title": "value"},
                    "y2": {"field": "max"},
                },
            },
            {
                "mark": {"type": "bar", "color": "#4f7ecb", "opacity": 0.55},
                "encoding": {
                    "x": {"field": "column", "type": "nominal"},
                    "y": {"field": "q1", "type": "quantitative"},
                    "y2": {"field": "q3"},
                },
            },
            {
                "mark": {"type": "tick", "color": "#eef1f7", "thickness": 2},
                "encoding": {
                    "x": {"field": "column", "type": "nominal"},
                    "y": {"field": "median", "type": "quantitative"},
                },
            },
        ],
    }
    return unit, notes


def _chart_correlation(ctx: _Ctx) -> tuple[dict[str, Any], list[str]]:
    numeric = ctx.numeric_columns()
    columns = ctx.requested if ctx.requested else ctx.rank_numeric(numeric)
    if len(columns) < 2:
        raise ValueError(
            f"correlation needs at least 2 numeric columns; dataset {ctx.dataset!r} has "
            f"{len(numeric)} numeric-dtype column(s): {', '.join(numeric) or 'none'}"
        )
    max_columns = _int_opt(ctx.opts, "max_columns", 2, 40, default=12)
    assert max_columns is not None
    notes: list[str] = []
    if not ctx.requested and len(columns) > max_columns:
        notes.append(f"showing first {max_columns} of {len(columns)} numeric columns")
        columns = columns[:max_columns]
    # Row-aligned parsed vectors for pairwise-complete computation.
    vectors: dict[str, list[float | None]] = {}
    for column in columns:
        parsed: list[float | None] = []
        for row in ctx.rows:
            value = row.get(column)
            parsed.append(None if _is_null(value) else parse_dirty_numeric(value))
        vectors[column] = parsed
        if sum(1 for v in parsed if v is not None) == 0:
            raise ValueError(f"correlation column {column!r} has no numeric values")
    values: list[dict[str, Any]] = []
    degenerate = 0
    for col_x in columns:
        for col_y in columns:
            if col_x == col_y:
                r_value = 1.0  # diagonal is 1.0 by definition
            else:
                xs = [a for a, b in zip(vectors[col_x], vectors[col_y]) if a is not None and b is not None]
                ys = [b for a, b in zip(vectors[col_x], vectors[col_y]) if a is not None and b is not None]
                r_value = _pearson(xs, ys)
                if r_value is None:
                    r_value = 0.0  # undefined (zero variance / < 2 shared rows) — reported as 0
                    degenerate += 1
            values.append({"x": col_x, "y": col_y, "correlation": round(r_value, 4)})
    notes.append(
        "Pearson r over pairwise-complete rows; diagonal = 1.0 by definition; "
        "undefined pairs (zero variance or < 2 shared rows) reported as 0.0"
    )
    if degenerate:
        notes.append(f"undefined pairs set to 0.0: {degenerate} cell(s)")
    unit = {
        "title": _shorten(str(ctx.opts.get("title") or "Pearson correlation (numeric columns)"), 120),
        "data": {"values": values},
        "mark": {"type": "rect", "tooltip": True},
        "encoding": {
            "x": {"field": "x", "type": "nominal", "sort": columns, "title": None},
            "y": {"field": "y", "type": "nominal", "sort": list(reversed(columns)), "title": None},
            "color": {
                "field": "correlation",
                "type": "quantitative",
                "title": "Pearson r",
                "scale": {
                    "domain": [-1.0, 0.0, 1.0],
                    "range": ["#c0392b", "#242836", "#3d7dd8"],
                },
                "legend": {"format": ".2f"},
            },
        },
    }
    return unit, notes


def _chart_missingness(ctx: _Ctx) -> tuple[dict[str, Any], list[str]]:
    columns = ctx.requested if ctx.requested else ctx.row_cols
    n_rows = len(ctx.rows)
    values: list[dict[str, Any]] = []
    worst = 0.0
    for column in columns:
        nulls = sum(1 for row in ctx.rows if _is_null(row.get(column)))
        ratio = round(nulls / n_rows, 4) if n_rows else 0.0
        worst = max(worst, ratio)
        values.append(
            {"column": column, "null_ratio": ratio, "null_count": nulls, "present": n_rows - nulls}
        )
    notes = [
        f"rows={n_rows}",
        "nulls counted with the profiler's null tokens (None/NaN/Inf/''/'n-a'/'-'/'nan'/...)",
    ]
    if worst == 0.0:
        notes.append("no nulls detected")
    unit = {
        "title": _shorten(str(ctx.opts.get("title") or "Missingness by column"), 120),
        "data": {"values": values},
        "mark": {"type": "bar", "tooltip": True},
        "encoding": {
            "x": {
                "field": "column",
                "type": "nominal",
                "sort": {"field": "null_ratio", "order": "descending"},
                "title": "column",
                "axis": {"labelAngle": -35},
            },
            "y": {
                "field": "null_ratio",
                "type": "quantitative",
                "title": "null ratio",
                "axis": {"format": ".1%"},
            },
        },
    }
    return unit, notes


def _chart_target_rate(
    ctx: _Ctx, target: str, category_column: str, top_n_default: int = 10
) -> tuple[dict[str, Any], list[str]]:
    """Target-rate bars: group mean of ``target`` per top category value (the banking hint)."""
    top_n = _int_opt(ctx.opts, "top_n", 1, 100, default=top_n_default)
    assert top_n is not None
    groups: dict[str, list[float]] = {}
    for row in ctx.rows:
        label_raw = row.get(category_column)
        if _is_null(label_raw):
            continue
        value_raw = row.get(target)
        if _is_null(value_raw):
            continue
        parsed = parse_dirty_numeric(value_raw)
        if parsed is None:
            continue
        label = _shorten(str(label_raw), 40)
        groups.setdefault(label, []).append(parsed)
    if not groups:
        raise ValueError(
            f"target-rate found no rows where both {category_column!r} and {target!r} are present"
        )
    ordered_all = sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    # P1.12 small-cell suppression on the group cells (default on;
    # min_cell=0 opts out) — a group of < min_cell rows is a disclosable
    # small cell even though the bar shows its mean.
    notes: list[str] = []
    visible = _suppress_small_cells(
        [(label, len(group)) for label, group in ordered_all],
        _min_cell_opt(ctx.opts),
        notes,
        "group",
    )
    keep = {label for label, _ in visible}
    ordered = [pair for pair in ordered_all if pair[0] in keep][:top_n]
    values = [
        {
            "value": label,
            "target_rate": round(sum(group) / len(group), 4),
            "count": len(group),
        }
        for label, group in ordered
    ]
    notes.append(
        f"target-rate = group mean of {target!r} over rows where both {category_column!r} "
        f"and {target!r} are present; top {len(values)} of {len(groups)} categories by row count"
    )
    unit = {
        "title": _shorten(str(ctx.opts.get("title") or f"mean {target} by {category_column}"), 120),
        "data": {"values": values},
        "mark": {"type": "bar", "tooltip": True},
        "encoding": {
            "y": {
                "field": "value",
                "type": "nominal",
                "sort": {"field": "target_rate", "order": "descending"},
                "title": category_column,
            },
            "x": {
                "field": "target_rate",
                "type": "quantitative",
                "title": f"mean {target}",
                "axis": {"format": ".1%"},
            },
        },
    }
    return unit, notes


# ------------------------------------------------------------- Wave 12 kinds


#: feature_vs_target's box-by-class panel cap — beyond this many distinct
#: target classes the panel would be unreadable; the top classes by row
#: count are kept and the cap disclosed (deterministic: count desc, label asc).
_FVT_CLASS_CAP = 12


def _chart_feature_vs_target(ctx: _Ctx) -> tuple[dict[str, Any], list[str]]:
    """Wave 12 (B2, blocker #3): the supervised workhorse.

    Numeric feature -> a two-panel composite: the binned mean-target-rate
    curve (signal/leak detector) + the box-by-class five-number summary of
    the feature per target class. Categorical/boolean feature -> the
    ``target_rate`` group-mean bars generalized to any requested column.
    """
    feature: str | None = None
    target: str | None = None
    if ctx.requested:
        feature = ctx.requested[0]
        if len(ctx.requested) > 1:
            target = ctx.requested[1]
    if target is None:
        target = ctx.resolved_target()
        if target is not None and target == feature:
            target = None  # the requested column IS the target — refuse it as its own target
    resolved = ctx.resolved_target()
    if feature is None:
        numeric = ctx.numeric_columns()
        exclude = {target or resolved} - {None}
        feature = ctx.best_numeric(numeric, exclude=exclude)
        if feature is None:
            cats = [c for c in ctx.categorical_columns() if c != (target or resolved)]
            feature = ctx.best_categorical(cats) if cats else None
    if target is None:
        raise ValueError(
            f"feature_vs_target needs a target; dataset {ctx.dataset!r} has no resolved target "
            f"(pass columns=[feature, target], or register the dataset with target= to resolve one)"
        )
    if feature is None:
        raise ValueError(
            f"feature_vs_target needs a feature column besides {target!r}; dataset {ctx.dataset!r} "
            f"has none (columns: {', '.join(ctx.row_cols)})"
        )
    if ctx.dtype(feature) in ("categorical", "boolean"):
        # The categorical generalization: the dashboard's target-rate bars,
        # available standalone for ANY requested column (the Porto sentinel
        # case: the -1 code's target rate towers over the real codes).
        unit, notes = _chart_target_rate(ctx, target, feature)
        notes[0:0] = [f"feature_vs_target: categorical feature {feature!r} vs target {target!r}"]
        return unit, notes
    if ctx.dtype(feature) != "numeric" and feature not in ctx.coercible_columns():
        raise ValueError(
            f"feature_vs_target expects a numeric or categorical feature; {feature!r} profiles as "
            f"{ctx.dtype(feature)} (columns: {', '.join(ctx.row_cols)})"
        )
    pairs: list[tuple[float, float]] = []
    skipped = 0
    coerced = False
    for row in ctx.rows:
        f_raw, t_raw = row.get(feature), row.get(target)
        if _is_null(f_raw) or _is_null(t_raw):
            skipped += 1
            continue
        f_value, t_value = parse_dirty_numeric(f_raw), parse_dirty_numeric(t_raw)
        if f_value is None or t_value is None:
            skipped += 1
            continue
        if isinstance(f_raw, bool) or not isinstance(f_raw, (int, float)):
            coerced = True
        pairs.append((f_value, t_value))
    if not pairs:
        raise ValueError(
            f"feature_vs_target found no rows where both {feature!r} and {target!r} are present "
            f"and numeric ({skipped} rows skipped)"
        )
    bins = _int_opt(ctx.opts, "bins", 2, 100, default=10)
    assert bins is not None
    lo = min(f_value for f_value, _ in pairs)
    hi = max(f_value for f_value, _ in pairs)
    bin_counts: list[int] = [0] * bins
    bin_sums: list[float] = [0.0] * bins
    width = (hi - lo) / bins if hi > lo else 1.0
    for f_value, t_value in pairs:
        index = int((f_value - lo) / width) if hi > lo else 0
        if index >= bins:
            index = bins - 1
        elif index < 0:
            index = 0
        bin_counts[index] += 1
        bin_sums[index] += t_value
    rate_values: list[dict[str, Any]] = []
    for index in range(bins):
        start = lo + width * index
        count = bin_counts[index]
        rate_values.append(
            {
                "bin_start": _r(start),
                "bin_end": _r(start + width),
                "bin_mid": _r(start + width / 2),
                "count": count,
                "target_rate": _r(bin_sums[index] / count) if count else None,
            }
        )
    # Box-by-class: the feature's five-number summary per target class
    # (grouped categorical output — P1.12 suppression applies).
    class_values: dict[str, list[float]] = {}
    for f_value, t_value in pairs:
        class_values.setdefault(_fmt_num(t_value), []).append(f_value)
    ordered_classes = sorted(class_values.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    notes: list[str] = [
        f"feature {feature!r} vs target {target!r}; n={len(pairs)} complete pairs",
        f"rate curve: mean {target} per {bins} equal-width {feature} bins "
        "(distribution bins — disclosure-exempt); box-by-class: approximate box plot, "
        "whiskers span min->max (NOT 1.5xIQR fences), outliers not shown",
    ]
    visible = _suppress_small_cells(
        [(label, len(group)) for label, group in ordered_classes], _min_cell_opt(ctx.opts), notes, "class"
    )
    keep = {label for label, _ in visible}
    ordered_classes = [pair for pair in ordered_classes if pair[0] in keep]
    if len(ordered_classes) > _FVT_CLASS_CAP:
        notes.append(
            f"box-by-class keeps the top {_FVT_CLASS_CAP} of {len(ordered_classes)} target classes "
            "by row count (deterministic: count desc, label asc)"
        )
        ordered_classes = ordered_classes[:_FVT_CLASS_CAP]
    summaries: list[dict[str, Any]] = []
    for label, group in ordered_classes:
        summary = _five_number(group)
        summaries.append({"cls": label, "count": len(group),
                          **{key: _r(value) for key, value in summary.items()}})
    if coerced:
        notes.append(f"feature {feature!r} coerced via parse_dirty_numeric")
    if skipped:
        notes.append(f"rows skipped={skipped} (null or unparsable on either axis)")
    rate_unit = {
        "title": _shorten(str(ctx.opts.get("title") or f"mean {target} by {feature} bin"), 120),
        "data": {"values": rate_values},
        "mark": {"type": "line", "point": True, "tooltip": True},
        "encoding": {
            "x": {"field": "bin_mid", "type": "quantitative", "title": feature},
            "y": {"field": "target_rate", "type": "quantitative",
                  "title": f"mean {target}", "axis": {"format": ".1%"}},
        },
    }
    box_unit = {
        "title": f"{feature} by {target} class",
        "data": {"values": summaries},
        "layer": [
            {
                "mark": {"type": "rule", "color": "#7a8194", "strokeWidth": 1},
                "encoding": {
                    "x": {"field": "cls", "type": "nominal", "title": f"{target} class"},
                    "y": {"field": "min", "type": "quantitative", "title": feature},
                    "y2": {"field": "max"},
                },
            },
            {
                "mark": {"type": "bar", "color": "#4f7ecb", "opacity": 0.55},
                "encoding": {
                    "x": {"field": "cls", "type": "nominal"},
                    "y": {"field": "q1", "type": "quantitative"},
                    "y2": {"field": "q3"},
                },
            },
            {
                "mark": {"type": "tick", "color": "#eef1f7", "thickness": 2},
                "encoding": {
                    "x": {"field": "cls", "type": "nominal"},
                    "y": {"field": "median", "type": "quantitative"},
                },
            },
        ],
    }
    return {"vconcat": [rate_unit, box_unit]}, notes


_FREQS = {"daily", "weekly", "monthly"}


def _chart_agg_time_series(ctx: _Ctx) -> tuple[dict[str, Any], list[str]]:
    """Wave 12 (B2, blockers #2/#8): the aggregate-first time view.

    ``time_series`` plots raw rows (a 1M-point hairball at scale); this kind
    aggregates SERVER-SIDE over the bounded analysis sample to daily /
    weekly / monthly periods and renders the per-period MEAN and COUNT —
    never a raw row. Unparsable temporal cells are skipped and counted,
    never guessed; weekly periods anchor to Mondays.
    """
    freq = str(ctx.opts.get("freq", "monthly")).lower()
    if freq not in _FREQS:
        raise ValueError(f"opts['freq'] must be one of {'/'.join(sorted(_FREQS))} for agg_time_series, got {freq!r}")
    free = ctx.free()
    temporal = free.temporal_columns()
    numeric = free.numeric_columns()
    x_col: str | None = None
    y_col: str | None = None
    if ctx.requested:
        x_col = ctx.requested[0]
        if len(ctx.requested) > 1:
            y_col = ctx.requested[1]
    if x_col is None:
        x_col = temporal[0] if temporal else None
    if y_col is None and x_col is not None:
        y_col = ctx.best_numeric(numeric, exclude={x_col})
    if x_col is None:
        raise ValueError(
            f"agg_time_series needs a temporal x column; dataset {ctx.dataset!r} has none "
            f"(columns: {', '.join(ctx.row_cols)})"
        )
    if x_col not in temporal:
        raise ValueError(
            f"agg_time_series needs a temporal x column; {x_col!r} profiles as "
            f"{ctx.dtype(x_col)} (temporal columns: {', '.join(temporal) or 'none'}); "
            "try the parse_dates preprocessing action first"
        )
    if y_col is None:
        raise ValueError(
            f"agg_time_series needs a numeric value column; dataset {ctx.dataset!r} has none besides {x_col!r}"
        )
    periods: dict[str, list[float]] = {}
    skipped = 0
    for row in ctx.rows:
        x_value = _temporal_value(row.get(x_col))
        raw_y = row.get(y_col)
        if x_value is None or _is_null(raw_y):
            skipped += 1
            continue
        try:
            parsed = datetime.fromisoformat(x_value)
        except ValueError:
            skipped += 1
            continue
        y_value = parse_dirty_numeric(raw_y)
        if y_value is None:
            skipped += 1
            continue
        day = parsed.date()
        if freq == "daily":
            anchor = day
        elif freq == "weekly":
            anchor = day - timedelta(days=day.weekday())
        else:
            anchor = day.replace(day=1)
        bucket = periods.setdefault(anchor.isoformat(), [0.0, 0])
        bucket[0] += y_value
        bucket[1] += 1
    if not periods:
        raise ValueError(
            f"agg_time_series found no rows with a parsable {x_col!r} date and numeric {y_col!r} "
            f"({skipped} rows skipped)"
        )
    ordered = sorted(periods.items())
    values = [
        {"period": anchor, "mean": _r(total / count), "count": count}
        for anchor, (total, count) in ordered
    ]
    notes = [
        f"aggregated {freq} server-side over the analysis sample: {len(values)} period(s) from "
        f"{sum(count for _, count in periods.values())} rows — never raw rows "
        "(the raw time_series kind plots one point per row; a 1M-row series is unreadable)",
    ]
    if skipped:
        notes.append(f"rows skipped={skipped} (null, unparsable date, or unparsable value)")
    mean_unit = {
        "title": _shorten(str(ctx.opts.get("title") or f"mean {y_col} per {freq} period"), 120),
        "data": {"values": values},
        "mark": {"type": "line", "point": True, "tooltip": True},
        "encoding": {
            "x": {"field": "period", "type": "temporal", "title": x_col},
            "y": {"field": "mean", "type": "quantitative", "title": f"mean {y_col}"},
        },
    }
    count_unit = {
        "title": f"rows per {freq} period",
        "data": {"values": values},
        "mark": {"type": "bar", "tooltip": True},
        "encoding": {
            "x": {"field": "period", "type": "temporal", "title": x_col},
            "y": {"field": "count", "type": "quantitative", "title": "rows"},
        },
    }
    return {"vconcat": [mean_unit, count_unit]}, notes


def _compare_spec(lake: Any, dataset: str, version: int | None,
                  requested: list[str] | None, ctx_a: _Ctx,
                  opts: dict[str, Any]) -> dict[str, Any]:
    """Wave 12 (B2, blocker #3): the two-version overlay — the Porto
    "does -1->null help?" chart.

    One column, two stored versions: the requested/latest version vs its
    previous (or ``compare_version=N``). Numeric columns overlay
    shared-edge histograms — the union of both versions' values sets the
    bin edges, so a bin empty in one version still renders at count 0 and
    mass can never hide; categorical columns overlay top-N value-count
    bars per version over the union's top-N set. Both versions render on
    their own analysis sample (the bounded path, disclosed per version).
    """
    dataset = str(dataset)
    version_a = version if version is not None else lake.latest_version(dataset)
    version_b = _int_opt(opts, "compare_version", 1, 1_000_000)
    if version_b is None:
        version_b = version_a - 1
    if version_b < 1 or version_b == version_a or not lake._version_exists(dataset, version_b):
        raise ValueError(
            f"compare needs a second stored version; dataset {dataset!r} has "
            f"{lake._available_versions(dataset)} (got compare_version={version_b}, "
            f"requested version={version_a})"
        )
    rows_b, count_b, stride_b = _chart_rows(lake, dataset, version_b)
    row_cols_b = _display_columns(rows_b)
    label_a, label_b = f"v{version_a}", f"v{version_b}"

    column: str | None = None
    if requested:
        column = requested[0]
    else:
        numeric = ctx_a.numeric_columns()
        column = ctx_a.best_numeric(numeric) or ctx_a.best_categorical(ctx_a.categorical_columns())
    if column is None:
        raise ValueError(
            f"compare needs a numeric or categorical column; dataset {dataset!r} has none "
            f"(columns: {', '.join(ctx_a.row_cols)})"
        )
    if column not in row_cols_b:
        raise ValueError(
            f"compare column {column!r} is absent from {dataset!r} {label_b} "
            f"(v{version_b} columns: {', '.join(row_cols_b)})"
        )
    dtype = ctx_a.dtype(column)
    notes: list[str] = [f"{label_a} vs {label_b}: column {column!r} overlaid"]
    if dtype == "numeric":
        series_a = _numeric_series(ctx_a.rows, column)
        series_b = _numeric_series(rows_b, column)
        if not series_a.values and not series_b.values:
            raise ValueError(
                f"compare found no numeric {column!r} values in either version "
                f"(v{version_a}: nulls={series_a.null_count}, v{version_b}: nulls={series_b.null_count})"
            )
        union = series_a.values + series_b.values
        bins = _int_opt(opts, "bins", 2, 1000)
        if bins is None:
            bins = _auto_bins(len(union), len(set(union)))
        lo, hi = min(union), max(union)
        width = (hi - lo) / bins if hi > lo else 1.0
        counts_a: list[int] = [0] * bins
        counts_b: list[int] = [0] * bins
        for value in series_a.values:
            index = min(bins - 1, max(0, int((value - lo) / width) if hi > lo else 0))
            counts_a[index] += 1
        for value in series_b.values:
            index = min(bins - 1, max(0, int((value - lo) / width) if hi > lo else 0))
            counts_b[index] += 1
        values: list[dict[str, Any]] = []
        for index in range(bins):
            start = lo + width * index
            values.append({"bin_start": _r(start), "bin_end": _r(start + width),
                           "count": counts_a[index], "version": label_a})
            values.append({"bin_start": _r(start), "bin_end": _r(start + width),
                           "count": counts_b[index], "version": label_b})
        notes.append(
            f"shared bin edges over the union of both versions ({bins} bins, span "
            f"{_fmt_num(lo)} to {_fmt_num(hi)}); a bin empty in one version still renders"
        )
        notes.append(
            f"n={len(series_a.values)} (v{version_a}) / {len(series_b.values)} (v{version_b}) numeric values"
        )
        nulls_a = series_a.null_count + series_a.unparsable_count
        nulls_b = series_b.null_count + series_b.unparsable_count
        if nulls_a or nulls_b:
            notes.append(
                f"null/unparsable skipped: {label_a}={nulls_a}, {label_b}={nulls_b} "
                "(the -1->null prep case: v1's sentinel mass moves to null and vanishes from the bins)"
            )
        unit = {
            "title": _shorten(str(opts.get("title") or f"{column} — {label_a} vs {label_b}"), 120),
            "data": {"values": values},
            "mark": {"type": "bar", "tooltip": True, "opacity": 0.6},
            "encoding": {
                "x": {"field": "bin_start", "type": "quantitative", "title": column,
                      **({"scale": {"zero": False}} if lo > 0 else {})},
                "x2": {"field": "bin_end"},
                "y": {"field": "count", "type": "quantitative", "title": "rows per bin"},
                "color": {"field": "version", "type": "nominal", "title": None},
            },
        }
    elif dtype in ("categorical", "boolean"):
        counts_a = _value_counts(ctx_a.rows, column)
        counts_b = _value_counts(rows_b, column)
        if not counts_a and not counts_b:
            raise ValueError(f"compare column {column!r} has no non-null values in either version")
        totals: dict[str, int] = {}
        for label, count in counts_a:
            totals[label] = totals.get(label, 0) + count
        for label, count in counts_b:
            totals[label] = totals.get(label, 0) + count
        # P1.12 suppression over the union total; top-N over the union too.
        visible = _suppress_small_cells(
            sorted(totals.items(), key=lambda pair: (-pair[1], pair[0])),
            _min_cell_opt(opts), notes, "category",
        )
        top_n = _int_opt(opts, "top_n", 1, 1000, default=20)
        assert top_n is not None
        keep = {label for label, _ in visible[:top_n]}
        map_a = dict(counts_a)
        map_b = dict(counts_b)
        values = []
        for label, _ in visible[:top_n]:
            values.append({"value": label, "count": map_a.get(label, 0), "version": label_a})
            values.append({"value": label, "count": map_b.get(label, 0), "version": label_b})
        notes.append(f"top {len(keep)} of {len(totals)} distinct values by both versions' combined count")
        unit = {
            "title": _shorten(str(opts.get("title") or f"{column} — {label_a} vs {label_b}"), 120),
            "data": {"values": values},
            "mark": {"type": "bar", "tooltip": True},
            "encoding": {
                "y": {"field": "value", "type": "nominal", "title": column,
                      "sort": {"field": "count", "order": "descending"}},
                "x": {"field": "count", "type": "quantitative", "title": "rows"},
                "color": {"field": "version", "type": "nominal", "title": None},
            },
        }
    else:
        raise ValueError(
            f"compare supports numeric or categorical columns; {column!r} profiles as {dtype}"
        )
    spec_notes = list(notes)
    # Per-version sample disclosure (both versions ride the bounded path);
    # the A-side stride comes from the registry count, the B-side from its fetch.
    total_a = lake._version_row_counts(dataset, version_a)[0]
    stride_a = -(-total_a // CHART_SAMPLE_ROWS) if total_a > CHART_SAMPLE_ROWS else 1
    if stride_a > 1:
        spec_notes.insert(1, _sample_note(len(ctx_a.rows), total_a))
    if stride_b > 1:
        spec_notes.append(_sample_note(len(rows_b), count_b))
    _apply_size_opts(unit, opts)
    return {"$schema": VEGA_LITE_SCHEMA,
            **_wrap_unit(dataset, "compare", unit, spec_notes)}


# --------------------------------------------------------------------- dashboard


def _dashboard_spec(
    ctx: _Ctx, industry: str | None, opts: dict[str, Any]
) -> dict[str, Any]:
    """Auto 6-chart grid from the profile's semantic tags + domain hints (see module docstring)."""
    numeric = ctx.numeric_columns()
    temporal = ctx.temporal_columns()
    categoricals = ctx.categorical_columns()
    target = ctx.resolved_target()
    if target is not None and ctx.dtype(target) != "numeric":
        target = None

    children: list[dict[str, Any]] = []
    skipped_builders = 0
    hist_used: set[str] = set()
    bar_used: set[str] = set()

    def add(subkind: str, builder, used_columns: set[str] | None = None) -> None:
        """Add one child chart; a builder that cannot run is skipped, never faked."""
        if len(children) >= 6:
            return
        try:
            unit, notes = builder()
        except ValueError:
            skipped_builders += 1
            return
        children.append(_wrap_unit(ctx.dataset, subkind, unit, notes))
        if used_columns:
            (hist_used if subkind == "histogram" else bar_used).update(used_columns)

    def sub(requested: list[str]) -> _Ctx:
        return _Ctx(ctx.dataset, ctx.rows, ctx.profile, ctx.row_cols, requested, opts)

    # 1. Temporal axis -> time_series leads (the "timeseries industry" hint).
    if temporal:
        x_col = temporal[0]
        y_exclude = {x_col} | ({target} if target else set())
        y_col = ctx.best_numeric(numeric, exclude=y_exclude)
        if y_col is None:
            y_col = ctx.best_numeric(numeric, exclude={x_col})
        if y_col is not None:
            add("time_series", lambda: _chart_time_series(sub([x_col, y_col])))
    # 2. Histogram of the best numeric measure (monetary-tag preferred; target de-prioritized).
    if numeric:
        preferred = ctx.best_numeric(numeric, exclude={target} if target else frozenset())
        add("histogram", lambda: _chart_histogram(sub([preferred])), {preferred})
    # 3. Resolved target + categorical -> target-rate bars (the banking hint).
    if target and categoricals:
        cat = ctx.best_categorical(categoricals)
        if cat is not None:
            add("target_rate", lambda: _chart_target_rate(ctx, target, cat))
    # 4. Bar of the best categorical column (status-tagged preferred).
    if categoricals:
        cat = ctx.best_categorical(categoricals)
        add("bar", lambda: _chart_bar(sub([cat])), {cat})
    # 5. Missingness (always applicable).
    add("missingness", lambda: _chart_missingness(sub(ctx.requested or [])))
    # 6. Correlation heatmap of the top-8 numeric columns (needs >= 2).
    if len(numeric) >= 2:
        top8 = ctx.rank_numeric(numeric)[:8]
        add("correlation", lambda: _chart_correlation(sub(top8)))
    # 7. Padding: further histograms / bars / time_series until 6 charts.
    for column in ctx.rank_numeric(numeric):
        if len(children) >= 6:
            break
        if column in hist_used:
            continue
        add("histogram", lambda column=column: _chart_histogram(sub([column])), {column})
    for column in categoricals:
        if len(children) >= 6:
            break
        if column in bar_used:
            continue
        add("bar", lambda column=column: _chart_bar(sub([column])), {column})
    for x_col in temporal[1:]:
        if len(children) >= 6:
            break
        y_col = ctx.best_numeric(numeric, exclude={x_col})
        if y_col is None:
            continue
        add("time_series", lambda x_col=x_col, y_col=y_col: _chart_time_series(sub([x_col, y_col])))

    notes = [
        f"{len(children)} charts (target 6)",
        f"industry={industry or 'unknown'}",
        "heuristics: temporal->time_series first; monetary-tagged numeric for the histogram; "
        "resolved target->target-rate bars; then missingness + top-8 correlation",
    ]
    if len(children) < 6:
        notes.append(f"only {len(children)} applicable chart(s) for this dataset")
    if skipped_builders:
        notes.append(f"{skipped_builders} candidate chart(s) skipped (unsuitable data)")

    grid_columns = _int_opt(opts, "grid_columns", 1, 6, default=3)
    assert grid_columns is not None
    for child in children:
        child.setdefault("width", 280)
        child.setdefault("height", 180)
    title = opts.get("title") or f"{ctx.dataset} — profile dashboard"
    return {
        "$schema": VEGA_LITE_SCHEMA,
        "description": f"agentml studio: {ctx.dataset} profile_dashboard; " + "; ".join(notes),
        "title": {
            "text": _shorten(str(title), 120),
            "subtitle": f"{len(ctx.rows)} rows x {len(ctx.row_cols)} columns",
        },
        "columns": grid_columns,
        "concat": children,
    }


# --------------------------------------------------------------------- public API


_KIND_BUILDERS = {
    "histogram": _chart_histogram,
    "bar": _chart_bar,
    "time_series": _chart_time_series,
    "scatter": _chart_scatter,
    "box": _chart_box,
    "correlation": _chart_correlation,
    "missingness": _chart_missingness,
    "feature_vs_target": _chart_feature_vs_target,
    "agg_time_series": _chart_agg_time_series,
}


def make_chart(
    lake: Any,
    dataset: str,
    kind: str,
    columns: list[str] | str | None = None,
    version: int | None = None,
    **opts: Any,
) -> dict[str, Any]:
    """Build one self-contained Vega-Lite v5 spec for a registered dataset.

    Wave 12 (B2): every kind renders on the lake's bounded analysis sample
    (<= ``CHART_SAMPLE_ROWS`` strided rows — the harness's own sample); the
    description discloses the sampling whenever a version exceeds the cap.
    Within the cap the sample IS the full read-back (byte-identical specs
    to the pre-wave-12 full-read path).

    Args:
        lake: a :class:`studio.datalake.DataLake`.
        dataset: registered dataset name (unknown names raise ``ValueError``).
        kind: one of :data:`CHART_KINDS` (unknown kinds raise ``ValueError``).
        columns: restrict/choose columns (None = auto-pick from the profile).
            ``feature_vs_target`` reads ``[feature]`` or ``[feature, target]``;
            ``compare`` reads ``[column]`` (the second version is the
            previous one, or ``compare_version=N``).
        version: dataset version to chart (None = latest).
        **opts: per-kind options — ``bins``, ``top_n``, ``mark``,
            ``max_points``, ``max_columns``, ``grid_columns``, ``title``,
            ``width``, ``height``, ``min_cell`` (P1.12 small-cell
            suppression threshold for the grouped categorical charts —
            bar / target_rate / feature_vs_target's categorical path and
            box-by-class / compare's categorical top-N; default 5, ``0``
            disables); ``freq`` (agg_time_series: daily|weekly|monthly,
            default monthly); ``compare_version`` (compare's second
            version); ``column``/``x``/``y`` act as column aliases.
            Unknown opts are ignored.

    Returns:
        A JSON-serializable Vega-Lite v5 dict with inline ``data.values``.
    """
    if kind not in CHART_KINDS:
        raise ValueError(
            f"unknown chart kind {kind!r}; valid kinds: {', '.join(CHART_KINDS)}"
        )
    # Wave 12 (B2, blockers #3/#8): the bounded analysis sample replaces the
    # full get_rows read — the same <=50k strided sample the harness uses,
    # streamed chunk-wise so memory never holds the dataset (KC12b: get_rows
    # materializing 45.8M rows was the ~178GB wall). Within the cap the
    # stride is 1 and the rows are exactly get_rows' read-back.
    rows, row_count, stride = _chart_rows(lake, dataset, version)
    if not rows:
        raise ValueError(f"dataset {dataset!r} has no rows to chart")
    # Semantic hints come from the stored sidecar for the latest version; an
    # explicit older version gets a fresh profile of ITS sampled rows (the
    # sidecar describes the latest version only — and the sample IS the
    # profiler's own input discipline).
    if version is None:
        profile = lake.get_profile(dataset)
    else:
        profile = profile_tabular_data(str(dataset), rows)

    row_cols = _display_columns(rows)
    requested = _normalize_columns_arg(columns)
    if requested is None:
        aliases = [opts[name] for name in ("column", "x", "y") if isinstance(opts.get(name), str)]
        if aliases:
            requested = list(dict.fromkeys(aliases))
    if requested is not None:
        for column in requested:
            if column not in row_cols:
                raise ValueError(
                    f"unknown column {column!r} in dataset {dataset!r}; "
                    f"available columns: {', '.join(row_cols)}"
                )

    ctx = _Ctx(str(dataset), rows, profile, row_cols, requested, opts)

    if kind == "profile_dashboard":
        handle = next((h for h in lake.list_datasets() if h.name == dataset), None)
        industry = handle.industry if handle is not None else None
        spec = _dashboard_spec(ctx, industry, opts)
        if stride > 1:
            spec["description"] += "; " + _sample_note(len(rows), row_count)
        return spec

    if kind == "compare":
        return _compare_spec(lake, dataset, version, requested, ctx, opts)

    builder = _KIND_BUILDERS[kind]
    unit, notes = builder(ctx)
    if stride > 1:
        notes.append(_sample_note(len(rows), row_count))
    _apply_size_opts(unit, opts)
    spec = {"$schema": VEGA_LITE_SCHEMA, **_wrap_unit(str(dataset), kind, unit, notes)}
    return spec


#: dtype -> the single-column chart kind a finding's affected column links
#: to (Wave 12 B2 wiring: "see chart: histogram/ps_car_03_cat"). Deterministic
#: in the version's profile; a column with no direct kind falls back to
#: missingness (any column has a null ratio).
_COLUMN_KINDS = (
    ("numeric", "histogram"),
    ("categorical", "bar"),
    ("boolean", "bar"),
    ("datetime", "time_series"),
)


def column_chart_links(lake: Any, dataset: str, columns: list[str],
                      version: int | None = None) -> dict[str, str]:
    """Per-column chart links (Wave 12 B2 — run-card finding wiring).

    Maps each column present in the version to ``"<kind>/<column>"`` — the
    chart kind the profile's dtype implies (numeric -> histogram,
    categorical/boolean -> bar, datetime -> time_series, anything else ->
    missingness). Runs on the same bounded analysis sample path as every
    chart (one fetch, one profile); columns absent from the version are
    omitted (a link must never dangle).
    """
    rows, _row_count, _stride = _chart_rows(lake, dataset, version)
    if not rows:
        return {}
    if version is None:
        profile = lake.get_profile(dataset)
    else:
        profile = profile_tabular_data(str(dataset), rows)
    dtypes = {col.name: col.dtype for col in profile.columns}
    row_cols = set(_display_columns(rows))
    links: dict[str, str] = {}
    for column in columns:
        if not isinstance(column, str) or column not in row_cols:
            continue
        kind = next((k for dtype, k in _COLUMN_KINDS if dtypes.get(column) == dtype), "missingness")
        links[column] = f"{kind}/{column}"
    return links


def _spec_title(spec: dict[str, Any], index: int) -> str:
    """Human chart title for HTML: spec title text, else description, else a fallback."""
    title = spec.get("title")
    if isinstance(title, dict):
        title = title.get("text")
    if isinstance(title, str) and title.strip():
        return title.strip()
    description = spec.get("description")
    if isinstance(description, str) and description.strip():
        return description.strip()
    return f"Chart {index + 1}"


_HTML_CSS = """body{background:#14161b;color:#e6e6ea;font-family:'Segoe UI',system-ui,sans-serif;
margin:0;padding:24px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:15px;margin:0 0 8px;font-weight:600}
.meta{color:#9aa0ad;font-size:12px}
.card{background:#1c1f26;border:1px solid #2a2e38;border-radius:10px;padding:14px 16px;
margin:16px 0}
.chart{width:100%}"""


def render_html(charts: list[dict[str, Any]], title: str, out_path: str | Path) -> str:
    """Embed chart specs into a single self-contained HTML file (vega CDN, dark styling).

    Args:
        charts: list of Vega-Lite spec dicts (e.g. ``make_chart`` results).
        title: page title.
        out_path: destination file path (parent directories are created).

    Returns:
        ``str(out_path)`` — the file that was written.
    """
    if not isinstance(charts, (list, tuple)):
        raise ValueError(f"charts must be a list of Vega-Lite spec dicts, got {type(charts).__name__}")
    for index, chart in enumerate(charts):
        if not isinstance(chart, dict):
            raise ValueError(
                f"charts[{index}] must be a dict (Vega-Lite spec), got {type(chart).__name__}"
            )
    safe_title = _html.escape(str(title))
    sections: list[str] = []
    for index, chart in enumerate(charts):
        chart_title = _html.escape(_spec_title(chart, index))
        description = chart.get("description")
        description_html = ""
        if isinstance(description, str) and description.strip():
            description_html = f'<p class="meta">{_html.escape(description.strip())}</p>'
        sections.append(
            f'<section class="card"><h2>{chart_title}</h2>{description_html}'
            f'<div id="chart-{index}" class="chart"></div></section>'
        )
    # "</" escaping keeps inline JSON from terminating the <script> block.
    payload = json.dumps(list(charts), ensure_ascii=False, default=str).replace("</", "<\\/")
    html = (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8"/>\n'
        f"<title>{safe_title}</title>\n"
        f"<style>\n{_HTML_CSS}\n</style>\n"
        f'<script src="{VEGA_CDN}"></script>\n'
        f'<script src="{VEGA_LITE_CDN}"></script>\n'
        f'<script src="{VEGA_EMBED_CDN}"></script>\n'
        "</head>\n<body>\n"
        f"<h1>{safe_title}</h1>\n"
        f'<p class="meta">agentml studio · {len(charts)} chart(s) · '
        'rendered by vega-embed 6 (CDN)</p>\n'
        + "\n".join(sections)
        + '\n<script>\nconst specs = '
        + payload
        + ';\nconst options = {theme: "dark", actions: true};\n'
        'specs.forEach((spec, i) => {\n'
        '  vegaEmbed("#chart-" + i, spec, options).catch(err => console.error(err));\n'
        "});\n</script>\n"
        f'<p class="meta">generated by agentml studio charts.render_html</p>\n'
        "</body>\n</html>\n"
    )
    path = Path(out_path)
    if path.parent and str(path.parent):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return str(out_path)


def ascii_preview(
    lake: Any,
    dataset: str,
    column: str,
    bins: int = 30,
    width: int = 40,
    kind: str | None = None,
    version: int | None = None,
) -> str:
    """Terminal chart of one column (unicode blocks) with a min/max/mean line.

    ``kind=None`` (and ``kind="histogram"``) keeps the historical terminal
    histogram — byte-identical. Wave 12 (B2) adds kind-aware previews where
    the engine supports them: ``kind="feature_vs_target"`` renders the binned
    mean-target-rate ladder (``target`` resolved like the chart kind), and
    ``kind="agg_time_series"`` renders the monthly/weekly/daily mean+count
    table (``freq`` follows the chart kind's default: monthly). ``version``
    selects the stored version like every chart kind (default: latest).

    Raises ``ValueError`` for unknown datasets/columns, non-int parameters,
    or a column with no parseable numeric values (a fully empty column included).
    """
    if kind not in (None, "histogram", "feature_vs_target", "agg_time_series"):
        raise ValueError(
            f"ascii_preview kind must be one of histogram/feature_vs_target/agg_time_series, got {kind!r}"
        )
    rows = _chart_rows(lake, dataset, version)[0]
    if not rows:
        raise ValueError(f"dataset {dataset!r} has no rows to preview")
    row_cols = _display_columns(rows)
    if not isinstance(column, str) or column not in row_cols:
        raise ValueError(
            f"unknown column {column!r} in dataset {dataset!r}; "
            f"available columns: {', '.join(row_cols)}"
        )
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1 or bins > 200:
        raise ValueError(f"bins must be an int between 1 and 200, got {bins!r}")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1 or width > 500:
        raise ValueError(f"width must be an int between 1 and 500, got {width!r}")
    if kind == "feature_vs_target":
        return _ascii_feature_vs_target(lake, dataset, rows, column, bins, width)
    if kind == "agg_time_series":
        return _ascii_agg_time_series(lake, dataset, rows, column, bins, width)
    series = _numeric_series(rows, column)
    if not series.values:
        raise ValueError(
            f"column {column!r} of dataset {dataset!r} has no numeric values to histogram "
            f"(nulls={series.null_count}, unparsable={series.unparsable_count})"
        )
    distinct = len(set(series.values))
    n_bins = min(bins, distinct)
    counts = _bin_counts(series.values, n_bins)
    draw_width = max(8, width)
    max_count = max(count for _, _, count in counts)
    mean = sum(series.values) / len(series.values)
    lines = [
        f"{dataset}.{column} | n={len(series.values)} numeric | bins={n_bins} | "
        f"nulls={series.null_count} | unparsable={series.unparsable_count}"
    ]
    for lo, hi, count in counts:
        frac = count / max_count
        full = int(frac * draw_width)
        eighths = int(round((frac * draw_width - full) * 8))
        if eighths >= 8:
            full += 1
            eighths = 0
        bar = "█" * full + (_PARTIAL_BLOCKS[eighths - 1] if eighths else "")
        label = f"{_fmt_num(lo)} – {_fmt_num(hi)}"
        lines.append(f"{label:>24} │{bar} {count}")
    lines.append(
        f"min {_fmt_num(min(series.values))} | max {_fmt_num(max(series.values))} | "
        f"mean {_fmt_num(mean)} | bins {n_bins}"
    )
    return "\n".join(lines)


def _ascii_feature_vs_target(lake: Any, dataset: str, rows: list[dict[str, Any]],
                             feature: str, bins: int, width: int) -> str:
    """Terminal feature_vs_target: the binned mean-target-rate ladder."""
    profile = lake.get_profile(dataset)
    target = (profile.metadata or {}).get("resolved_target")
    ctx = _Ctx(str(dataset), rows, profile, _display_columns(rows), [feature], {})
    if not isinstance(target, str) or target not in ctx.row_cols:
        raise ValueError(
            f"feature_vs_target needs a target; dataset {dataset!r} has no resolved target "
            f"(pass columns=[feature, target], or register the dataset with target= to resolve one)"
        )
    pairs: list[tuple[float, float]] = []
    skipped = 0
    for row in rows:
        f_raw, t_raw = row.get(feature), row.get(target)
        if _is_null(f_raw) or _is_null(t_raw):
            skipped += 1
            continue
        f_value, t_value = parse_dirty_numeric(f_raw), parse_dirty_numeric(t_raw)
        if f_value is None or t_value is None:
            skipped += 1
            continue
        pairs.append((f_value, t_value))
    if not pairs:
        raise ValueError(
            f"feature_vs_target found no rows where both {feature!r} and {target!r} are numeric "
            f"({skipped} rows skipped)"
        )
    lo = min(f_value for f_value, _ in pairs)
    hi = max(f_value for f_value, _ in pairs)
    n_bins = min(bins, max(2, len(set(f_value for f_value, _ in pairs))))
    width_step = (hi - lo) / n_bins if hi > lo else 1.0
    counts = [0] * n_bins
    sums = [0.0] * n_bins
    for f_value, t_value in pairs:
        index = min(n_bins - 1, max(0, int((f_value - lo) / width_step) if hi > lo else 0))
        counts[index] += 1
        sums[index] += t_value
    draw_width = max(8, width)
    max_count = max(counts)
    lines = [
        f"{dataset}.{feature} vs target {target} | n={len(pairs)} complete pairs | bins={n_bins} | "
        f"skipped={skipped}"
    ]
    for index in range(n_bins):
        start = lo + width_step * index
        rate = sums[index] / counts[index] if counts[index] else 0.0
        frac = counts[index] / max_count
        full = int(frac * draw_width)
        eighths = int(round((frac * draw_width - full) * 8))
        if eighths >= 8:
            full += 1
            eighths = 0
        bar = "█" * full + (_PARTIAL_BLOCKS[eighths - 1] if eighths else "")
        label = f"{_fmt_num(start)} – {_fmt_num(start + width_step)}"
        lines.append(f"{label:>24} │{bar} rate {_fmt_num(rate)} (n={counts[index]})")
    lines.append(
        f"bin range {_fmt_num(lo)} – {_fmt_num(hi)} | rate = mean {target} per bin"
    )
    return "\n".join(lines)


def _ascii_agg_time_series(lake: Any, dataset: str, rows: list[dict[str, Any]],
                           x_col: str, bins: int, width: int) -> str:
    """Terminal agg_time_series: the monthly (default) mean+count table."""
    profile = lake.get_profile(dataset)
    # requested-free view: the value column is auto-picked from the whole
    # column universe (the time column is the only requested one).
    ctx = _Ctx(str(dataset), rows, profile, _display_columns(rows), None, {})
    numeric = ctx.numeric_columns()
    y_col = ctx.best_numeric(numeric, exclude={x_col})
    if y_col is None:
        raise ValueError(
            f"agg_time_series needs a numeric value column; dataset {dataset!r} has none besides {x_col!r}"
        )
    periods: dict[str, list[float]] = {}
    skipped = 0
    for row in rows:
        x_value = _temporal_value(row.get(x_col))
        raw_y = row.get(y_col)
        if x_value is None or _is_null(raw_y):
            skipped += 1
            continue
        try:
            day = datetime.fromisoformat(x_value).date()
        except ValueError:
            skipped += 1
            continue
        y_value = parse_dirty_numeric(raw_y)
        if y_value is None:
            skipped += 1
            continue
        anchor = day.replace(day=1).isoformat()
        bucket = periods.setdefault(anchor, [0.0, 0])
        bucket[0] += y_value
        bucket[1] += 1
    if not periods:
        raise ValueError(
            f"agg_time_series found no rows with a parsable {x_col!r} date and numeric {y_col!r} "
            f"({skipped} rows skipped)"
        )
    draw_width = max(8, width)
    max_count = max(count for _, count in periods.values())
    lines = [
        f"{dataset}.{x_col} -> mean {y_col} per month | periods={len(periods)} | "
        f"rows={sum(count for _, count in periods.values())} | skipped={skipped}"
    ]
    for anchor, (total, count) in sorted(periods.items()):
        frac = count / max_count
        full = int(frac * draw_width)
        eighths = int(round((frac * draw_width - full) * 8))
        if eighths >= 8:
            full += 1
            eighths = 0
        bar = "█" * full + (_PARTIAL_BLOCKS[eighths - 1] if eighths else "")
        lines.append(f"{anchor:>24} │{bar} mean {_fmt_num(total / count)} (n={count})")
    lines.append("aggregated server-side, monthly periods — never raw rows")
    return "\n".join(lines)
