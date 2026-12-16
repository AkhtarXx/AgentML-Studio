"""Tests for studio/charts.py (agent: platform-charts).

Offline, tmp_path lake, tiny synthetic fixtures: a 20-row mixed dataset
(skewed numeric + categorical + ISO temporal strings + missing values + a
binary banking-style target), a dirty-currency string column (coercion path),
and an all-null column (clean error path). NO network: render_html only writes
text; the CDN scripts are never fetched in tests.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio.charts import CHART_KINDS, ascii_preview, make_chart, render_html
from studio.datalake import DataLake

UNIT_KINDS = ("histogram", "bar", "time_series", "scatter", "box", "correlation", "missingness")


def _fixture_rows() -> list[dict]:
    """20 rows: identifier + ISO date + skewed amount + 5-value category + gappy score + 0/1 target."""
    rows = []
    for i in range(20):
        rows.append(
            {
                "customer_id": f"CUST-{i:03d}",
                "date": f"2026-01-{(i // 2) + 1:02d}",
                "amount": 100.0 * (i + 1) ** 2,
                "category": ["alpha", "beta", "gamma", "delta", "epsilon"][i % 5],
                "score": None if i % 5 == 4 else 50 + 2 * i,
                "default": 1 if i % 4 == 0 else 0,
            }
        )
    return rows


def _dirty_rows() -> list[dict]:
    """6 rows where 'dirty' is a categorical-profiled column of currency strings + junk."""
    values = ["$1,200.50", "abc", "$300", "USD 42", "n/a", "$7"]
    return [{"dirty": value, "n": index + 1} for index, value in enumerate(values)]


def _empty_column_rows() -> list[dict]:
    return [{"junk": None, "num": index + 1} for index in range(6)]


@pytest.fixture(scope="module")
def lake(tmp_path_factory: pytest.TempPathFactory) -> DataLake:
    return DataLake(root=tmp_path_factory.mktemp("charts_lake"))


@pytest.fixture(scope="module")
def fx(lake: DataLake) -> DataLake:
    """One lake with the fixture + edge-case datasets registered once for the module."""
    lake.register_rows("fixture", _fixture_rows())
    lake.register_rows("dirty", _dirty_rows())
    lake.register_rows("empties", _empty_column_rows())
    return lake


# --------------------------------------------------------------------- contract basics


def test_kind_registry_matches_contract() -> None:
    # Wave 12 (B2): the three new kinds join the registry (feature_vs_target,
    # compare, agg_time_series — the Panel's "See" step, all on the bounded
    # analysis-sample path); profile_dashboard stays last.
    assert CHART_KINDS == (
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


def test_every_kind_returns_a_self_contained_vega_spec(fx: DataLake) -> None:
    for kind in UNIT_KINDS:
        spec = make_chart(fx, "fixture", kind)
        assert spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json", kind
        assert spec["description"].startswith(f"agentml studio: fixture {kind}"), kind
        assert spec["data"]["values"], kind
        text = json.dumps(spec, allow_nan=False)  # strict JSON: no NaN/Infinity anywhere
        assert json.loads(text) == spec, kind


def test_bad_kind_and_unknown_column_raise_clear_errors(fx: DataLake) -> None:
    with pytest.raises(ValueError, match="unknown chart kind"):
        make_chart(fx, "fixture", "pie")
    with pytest.raises(ValueError, match="unknown column"):
        make_chart(fx, "fixture", "histogram", columns=["nope"])
    with pytest.raises(ValueError, match="unknown column"):
        ascii_preview(fx, "fixture", "nope")


def test_unknown_dataset_raises(fx: DataLake) -> None:
    with pytest.raises(ValueError, match="not registered"):
        make_chart(fx, "never_registered", "histogram")


# --------------------------------------------------------------------- per-kind checks


def test_histogram_bins_are_sane_and_auto_prefers_monetary(fx: DataLake) -> None:
    spec = make_chart(fx, "fixture", "histogram", columns=["amount"])
    values = spec["data"]["values"]
    assert 2 <= len(values) <= 30  # contract: auto-binned ~15-30
    assert sum(v["count"] for v in values) == 20
    assert all(v["bin_end"] > v["bin_start"] for v in values)
    # auto pick: monetary-tagged 'amount' wins over score/default
    auto = make_chart(fx, "fixture", "histogram")
    assert auto["encoding"]["x"]["title"] == "amount"


def test_bar_counts_top_categories(fx: DataLake) -> None:
    spec = make_chart(fx, "fixture", "bar", columns=["category"])
    values = spec["data"]["values"]
    assert len(values) == 5
    assert sum(v["count"] for v in values) == 20
    assert spec["encoding"]["y"]["sort"] == {"field": "count", "order": "descending"}
    trimmed = make_chart(fx, "fixture", "bar", columns=["category"], top_n=2)
    assert len(trimmed["data"]["values"]) == 2


def test_time_series_axis_types_and_time_order(fx: DataLake) -> None:
    spec = make_chart(fx, "fixture", "time_series")
    assert spec["encoding"]["x"]["type"] == "temporal"
    assert spec["encoding"]["y"]["type"] == "quantitative"
    values = spec["data"]["values"]
    assert len(values) == 20
    dates = [row["date"] for row in values]
    assert dates == sorted(dates)
    assert set(values[0]) == {"date", "amount"}


def test_scatter_pairs_and_strided_sampling(fx: DataLake) -> None:
    spec = make_chart(fx, "fixture", "scatter")
    # auto pick is amount vs score; score carries 4 nulls -> 16 complete pairs
    assert spec["encoding"]["x"]["field"] == "amount"
    assert spec["encoding"]["y"]["field"] == "score"
    assert len(spec["data"]["values"]) == 16
    tiny = make_chart(fx, "fixture", "scatter", columns=["amount", "score"], max_points=10)
    assert len(tiny["data"]["values"]) <= 10
    assert "strided sample" in tiny["description"]


def test_box_is_an_honest_five_number_approximation(fx: DataLake) -> None:
    spec = make_chart(fx, "fixture", "box", columns=["amount"])
    row = spec["data"]["values"][0]
    assert row["column"] == "amount"
    assert row["min"] == pytest.approx(100.0)
    assert row["max"] == pytest.approx(40000.0)
    assert row["median"] == pytest.approx(11050.0)
    assert row["q1"] <= row["median"] <= row["q3"]
    assert len(spec["layer"]) == 3  # rule whisker + IQR bar + median tick
    assert "approximate box plot" in spec["description"]


def test_correlation_matrix_is_k_by_k_symmetric_with_unit_diagonal(fx: DataLake) -> None:
    numeric_cols = [
        col.name for col in fx.get_profile("fixture").columns if col.dtype == "numeric"
    ]
    assert len(numeric_cols) >= 2
    spec = make_chart(fx, "fixture", "correlation")
    values = spec["data"]["values"]
    k = len(numeric_cols)
    assert len(values) == k * k
    matrix = {(v["x"], v["y"]): v["correlation"] for v in values}
    for col in numeric_cols:
        assert matrix[(col, col)] == 1.0
    for a in numeric_cols:
        for b in numeric_cols:
            assert matrix[(a, b)] == matrix[(b, a)]
            assert -1.0 <= matrix[(a, b)] <= 1.0


def test_missingness_ratios_match_fixture(fx: DataLake) -> None:
    spec = make_chart(fx, "fixture", "missingness")
    values = spec["data"]["values"]
    ratios = {v["column"]: v["null_ratio"] for v in values}
    counts = {v["column"]: v["null_count"] for v in values}
    assert set(ratios) == set(_fixture_rows()[0])
    assert ratios["score"] == pytest.approx(0.2)
    assert counts["score"] == 4
    assert ratios["customer_id"] == 0.0
    assert ratios["amount"] == 0.0
    assert ratios["date"] == 0.0


# --------------------------------------------------------------------- dashboard


def test_profile_dashboard_six_charts_time_series_first(fx: DataLake) -> None:
    spec = make_chart(fx, "fixture", "profile_dashboard")
    assert spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"
    assert spec["columns"] == 3
    children = spec["concat"]
    assert len(children) == 6
    # the fixture profile carries temporal tags -> time_series leads the grid
    first = children[0]
    assert first["description"].startswith("agentml studio: fixture time_series")
    assert first["encoding"]["x"]["type"] == "temporal"
    for child in children:
        assert child["data"]["values"]
        assert child["title"]
    # documented heuristic order for this fixture
    expected = ("time_series", "histogram", "target_rate", "bar", "missingness", "correlation")
    for child, subkind in zip(children, expected):
        assert child["description"].startswith(f"agentml studio: fixture {subkind}")
    text = json.dumps(spec, allow_nan=False)
    assert json.loads(text) == spec


# --------------------------------------------------------------------- render_html


def test_render_html_writes_single_file(fx: DataLake, tmp_path: Path) -> None:
    specs = [
        make_chart(fx, "fixture", "histogram", columns=["amount"]),
        make_chart(fx, "fixture", "missingness"),
    ]
    out = tmp_path / "nested" / "dash.html"
    returned = render_html(specs, "Fixture charts", out)
    assert returned == str(out)
    assert out.is_file()
    html = out.read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net/npm/vega@5" in html
    assert "cdn.jsdelivr.net/npm/vega-lite@5" in html
    assert "cdn.jsdelivr.net/npm/vega-embed@6" in html
    assert "Fixture charts" in html
    assert "distribution" in html  # histogram card title
    assert "Missingness by column" in html  # missingness card title
    assert 'id="chart-0"' in html and 'id="chart-1"' in html
    assert "</script>" in html  # the inline specs script block is closed


# --------------------------------------------------------------------- ascii_preview


def test_ascii_preview_renders_unicode_bars_and_stats(fx: DataLake) -> None:
    text = ascii_preview(fx, "fixture", "amount", bins=8, width=30)
    assert isinstance(text, str)
    lines = text.splitlines()
    assert lines[0].startswith("fixture.amount")
    assert "n=20 numeric" in lines[0]
    assert any("█" in line for line in lines[1:-1])
    footer = lines[-1]
    assert "min 100" in footer
    assert "max 40000" in footer
    assert "mean 14350" in footer


def test_ascii_preview_empty_column_is_a_clean_error(fx: DataLake) -> None:
    with pytest.raises(ValueError, match="no numeric values"):
        ascii_preview(fx, "empties", "junk")


# --------------------------------------------------------------------- dtype sanity + coercion


def test_kind_vs_dtype_sanity_errors(fx: DataLake) -> None:
    with pytest.raises(ValueError, match="numeric"):
        make_chart(fx, "fixture", "histogram", columns=["category"])
    with pytest.raises(ValueError, match="histogram"):
        make_chart(fx, "fixture", "bar", columns=["amount"])
    with pytest.raises(ValueError, match="temporal"):
        make_chart(fx, "fixture", "time_series", columns=["amount"])


def test_histogram_coerces_dirty_numeric_and_notes_it(fx: DataLake) -> None:
    spec = make_chart(fx, "dirty", "histogram", columns=["dirty"])
    # $1,200.50 / $300 / USD 42 / $7 parse; 'abc' is unparsable; 'n/a' is null
    assert sum(v["count"] for v in spec["data"]["values"]) == 4
    assert "coerced via parse_dirty_numeric" in spec["description"]
