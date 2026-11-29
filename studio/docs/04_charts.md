# Charts — Vega-Lite v5 specs from the lake (`studio/charts.py`)

`studio/charts.py` turns any registered dataset into a **self-contained
Vega-Lite v5 JSON spec** (data travels inline as `values` — no server, no
files), a single-file HTML page, or a terminal ASCII histogram. All chart math
(binning, quantiles, Pearson r, group means) is pure Python on top of the
profiler's `parse_dirty_numeric` — no plotting packages. The browser stack
(vega 5 + vega-lite 5 + vega-embed 6) loads from CDN only inside the HTML
that `render_html` writes.

## `make_chart(lake, dataset, kind, columns=None, version=None, **opts) -> dict`

| kind             | needs (auto-picked from the profile when `columns` is None) | renders                              |
|------------------|--------------------------------------------------------------|--------------------------------------|
| `histogram`      | 1 numeric column (monetary-tagged preferred)                 | pre-binned bars, auto 15–30 bins      |
| `bar`            | 1 categorical/boolean column (status-tagged first)           | top-N value-count bars (default 20)  |
| `time_series`    | temporal x + numeric y                                       | raw rows as a line, in time order    |
| `scatter`        | 2 numeric columns                                            | point plot (strided cap, default 2000) |
| `box`            | ≥1 numeric columns                                           | approximate five-number box (below)  |
| `correlation`    | ≥2 numeric columns                                           | Pearson r k×k rect heatmap           |
| `missingness`    | any/all columns                                              | per-column null-ratio bars           |
| `profile_dashboard` | nothing (auto)                                             | 6-chart grid (below)                 |

Useful `**opts`: `bins`, `top_n`, `mark` (line/area/point/trail), `max_points`,
`max_columns`, `grid_columns`, `title`, `width`, `height`; `column`/`x`/`y`
act as column aliases. Unknown columns / kinds and kind-vs-dtype mismatches
raise `ValueError` listing what is available. Dirty-numeric string columns
(currency, thousands separators) are coerced via `parse_dirty_numeric` and the
coercion is noted in the spec `description`.

## Example HTML usage

```python
from studio.charts import make_chart, render_html
from studio.datalake import DataLake

lake = DataLake()
specs = [
    make_chart(lake, "loans", "histogram", columns=["loan_amnt"]),
    make_chart(lake, "loans", "profile_dashboard"),
]
render_html(specs, "Loans — first look", "loans_charts.html")
# -> writes a single dark-styled HTML file (vega CDN script tags, specs inline)
```

## `profile_dashboard` heuristics (documented, deliberately simple)

1. a temporal column exists → `time_series` leads (the "industry=timeseries
   leads with time_series" hint);
2. histogram of the best numeric measure (monetary > balance > rate_or_ratio
   tags; the resolved target is de-prioritized);
3. resolved target (`profile.metadata["resolved_target"]`) + a categorical
   column → target-rate bars = group mean of the target by top categories
   (the banking hint);
4. bar of the best categorical column;
5. missingness (always);
6. correlation heatmap of the top-8 numeric columns;
7. padding with further histograms/bars until 6 charts — fewer if the dataset
   does not support them (the description says so; a builder that cannot run
   is skipped, never faked).

## Honest approximations

- **box** — layered approximation: `rule` whisker spans min→max (NOT 1.5×IQR
  fences), `bar` covers the IQR (q1–q3), `tick` marks the median. Outliers are
  not drawn; the spec description states all of this.
- **correlation** — pairwise-complete Pearson r; the diagonal is 1.0 by
  definition; undefined pairs (zero variance / <2 shared rows) are reported as
  0.0 and noted.
- **time_series / scatter** — raw rows in order; rows null/unparsable on
  either axis are skipped and counted in the description.

## `ascii_preview(lake, dataset, column, bins=30, width=40) -> str`

Terminal histogram with unicode blocks (including eighth-block partials) plus
a `min | max | mean | bins` stats line; raises `ValueError` for unknown
datasets/columns or a column with no numeric values.
