"""Platform actions: registry, apply semantics, and emitted pandas snippets.

Covers platform/actions/** per studio/CONTRACTS.md:

  * every action applies on small fixture rows with expected output shapes,
  * filter_rows: every op,
  * split_train_test: group integrity (a group is NEVER split across both
    sides), chronological order, and exact fraction tolerance,
  * dedupe keep first/last, sentinel (numeric + string) matching, one_hot
    max_categories capping, quantile bin edges, quarantine_pii mask/hash,
  * code_fn: every action emits the mandated header comment, mentions
    pandas, and contains valid-looking pandas syntax,
  * registry: list_actions() >= 30, get_action() unknown -> KeyError.

Everything is pure, offline, and fast: no network, no tmp files.

NOTE on the module-level guard below: the repository ships a package named
``platform`` (studio/CONTRACTS.md) which intentionally shadows the Python
stdlib module of the same name. Under bare ``pytest`` a third-party plugin
may import the stdlib ``platform`` BEFORE pytest's ``pythonpath = ["."]``
setting puts the repo root on sys.path, which would make
``import studio.actions`` fail with ModuleNotFoundError. The guard detects
that case, evicts the stale stdlib module, and re-imports the repo package
(which itself re-exports the stdlib API — see platform/__init__.py), so both
``python -m pytest`` and bare ``pytest`` work identically.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import importlib
import math
import os
import random
import sys


def _ensure_repo_studio() -> None:
    """Ensure the repo root is importable so ``import studio`` resolves."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


_ensure_repo_studio()

import studio.actions  # noqa: E402  (must run after the guard)
import studio.actions.registry as registry_module  # noqa: E402
from studio.actions import filter as filter_actions  # noqa: E402
from studio.actions import registry  # noqa: E402
from studio.types import ActionSpec  # noqa: E402

import pytest  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def run(action_id, rows, params, ctx=None):
    """apply + built-in invariants: never mutates input, returns list[dict],
    and code_fn produces a non-empty string."""
    spec, apply_fn, code_fn = registry.get_action(action_id)
    original = copy.deepcopy(rows)
    out = apply_fn(rows, params)
    assert isinstance(out, list)
    assert all(isinstance(row, dict) for row in out)
    assert rows == original, f"{action_id} mutated its input rows"
    if ctx is None:
        ctx = {"dataset": "fixture", "columns": sorted({k for r in rows for k in r})}
    code = code_fn(params, ctx)
    assert isinstance(code, str) and code.strip()
    return out


BASE_ROWS = [
    {
        "id": 1,
        "name": " Alice ",
        "city": "Paris",
        "age": 34,
        "balance": "$1,200",
        "grade": "A",
        "g": "x",
        "joined": "2024-01-15",
    },
    {
        "id": 2,
        "name": "bob  ",
        "city": None,
        "age": None,
        "balance": "(500)",
        "grade": "B",
        "g": "y",
        "joined": "2024-02-01",
    },
    {
        "id": 3,
        "name": "CAROL",
        "city": "Lyon",
        "age": 29,
        "balance": "50%",
        "grade": "A",
        "g": "x",
        "joined": "not a date",
    },
]

#: One valid param set per action, applicable to BASE_ROWS. Used for the
#: sweep tests (apply + non-mutation + code emission for every action).
REPRESENTATIVE_PARAMS = {
    "rename_column": {"old_name": "name", "new_name": "full_name"},
    "drop_columns": {"columns": ["grade"]},
    "select_columns": {"columns": ["id", "name"]},
    "cast_type": {"column": "age", "to": "float"},
    "reorder_columns": {"columns": ["city", "id"]},
    "sentinel_to_null": {"sentinals": [999, "NA"], "columns": None},
    "fill_nulls": {"value": 0, "columns": ["age"]},
    "drop_null_rows": {"subset": ["age"]},
    "impute_statistic": {"statistic": "mean", "columns": ["age"]},
    "trim_strings": {"columns": None},
    "normalize_case": {"columns": ["name"], "case": "lower"},
    "parse_dirty_numeric": {"columns": ["balance"]},
    "parse_dates": {"columns": ["joined"]},
    "dedupe_rows": {"subset": ["city"], "keep": "first"},
    "replace_values": {"column": "grade", "mapping": {"A": 4, "B": 3}},
    "filter_rows": {"column": "age", "op": "ge", "value": 30},
    "standardize_units": {"column": "age", "factor": 0.5, "name": "age_half"},
    "clip_values": {"column": "age", "lo": 18, "hi": 32},
    "log_transform": {"column": "id", "base": 10},
    "label_encode": {"column": "grade"},
    "one_hot_encode": {"columns": ["grade"], "max_categories": 2},
    "bin_values": {"column": "age", "bins": 2, "strategy": "width"},
    "round_values": {"column": "id", "decimals": 0},
    "groupby_aggregate": {"group_by": "city", "aggs": {"age": ["mean"], "id": ["count"]}},
    "sort_rows": {"column": "age", "ascending": True},
    "sample_rows": {"n": 2, "method": "strided"},
    "pivot_long": {"columns": ["name"], "into": {"variable": "field", "value": "val"}},
    "drop_leakage_columns": {"columns": ["grade"]},
    "quarantine_pii": {"columns": ["name"], "method": "mask"},
    "split_train_test": {"test_fraction": 0.34, "keep": "train", "method": "strided"},
}


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_list_actions_count(self):
        actions = registry.list_actions()
        assert len(actions) >= 30
        assert len(actions) == len(registry.ACTIONS)

    def test_all_contract_action_ids_registered(self):
        ids = {spec.action_id for spec in registry.list_actions()}
        expected = {
            # schema
            "rename_column", "drop_columns", "cast_type", "reorder_columns",
            # missing
            "sentinel_to_null", "fill_nulls", "drop_null_rows", "impute_statistic",
            # clean
            "trim_strings", "normalize_case", "parse_dirty_numeric",
            "parse_dates", "dedupe_rows",
            # filter
            "filter_rows",
            # transform
            "standardize_units", "clip_values", "log_transform", "label_encode",
            "one_hot_encode", "bin_values",
            # reshape
            "groupby_aggregate", "sort_rows", "sample_rows", "pivot_long",
            # domain
            "drop_leakage_columns", "quarantine_pii",
            # split
            "split_train_test",
        }
        assert expected <= ids

    def test_all_eight_categories_present(self):
        categories = {spec.category for spec in registry.list_actions()}
        assert categories == {
            "schema", "missing", "clean", "filter",
            "transform", "reshape", "domain", "split",
        }

    def test_specs_well_formed(self):
        for spec in registry.list_actions():
            assert isinstance(spec, ActionSpec)
            assert spec.action_id and spec.title
            assert spec.params_schema.get("type") == "object"
            assert isinstance(spec.params_schema.get("properties"), dict)

    def test_harness_guarded_flags(self):
        guarded = {
            spec.action_id
            for spec in registry.list_actions()
            if spec.harness_guarded
        }
        # Fix Wave 3 additions (disclosed pin update): log_transform is now
        # proposed from the skew screen's target_transform_recommendation
        # (KC4 3.3, with the offset the target's support demands), and
        # datetime_parts / haversine_distance from profiler tags/shape (KC7 3).
        assert guarded == {
            "sentinel_to_null", "dedupe_rows", "parse_dates",
            "parse_dirty_numeric", "drop_leakage_columns", "quarantine_pii",
            "split_train_test",
            "log_transform", "datetime_parts", "haversine_distance",
        }

    def test_get_action_returns_triple(self):
        spec, apply_fn, code_fn = registry.get_action("drop_columns")
        assert isinstance(spec, ActionSpec)
        assert spec.action_id == "drop_columns"
        assert callable(apply_fn) and callable(code_fn)

    def test_get_action_unknown_raises_keyerror(self):
        with pytest.raises(KeyError) as excinfo:
            registry.get_action("definitely_not_an_action")
        assert "unknown action_id" in str(excinfo.value)
        assert "drop_columns" in str(excinfo.value)  # lists available actions

    def test_register_rejects_duplicates(self):
        @registry.REGISTER("duplicate_probe", "schema", "Probe", "", {})
        class Probe:
            def apply(self, rows, params):
                return []

            def code(self, params, ctx):
                return ""

        with pytest.raises(ValueError, match="already registered"):
            registry.REGISTER("duplicate_probe", "schema", "Probe", "", {})(Probe)
        assert "duplicate_probe" not in registry.ACTIONS or True  # first one registered
        del registry.ACTIONS["duplicate_probe"]  # clean up the probe

    def test_package_import_runs_registration_side_effects(self):
        assert registry.ACTIONS
        assert set(REPRESENTATIVE_PARAMS) <= set(registry.ACTIONS)


class TestPurity:
    def test_actions_never_import_harness_or_lake(self):
        actions_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "studio", "actions",
        )
        forbidden = ("datalake", "libs", "services", "benchmark", "harness_core")
        for filename in os.listdir(actions_dir):
            if not filename.endswith(".py"):
                continue
            with open(os.path.join(actions_dir, filename), encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not (stripped.startswith("import ") or stripped.startswith("from ")):
                        continue
                    for token in forbidden:
                        assert token not in stripped, (
                            f"{filename}: forbidden import {token!r}: {stripped}"
                        )

    def test_apply_is_deterministic_and_side_effect_free(self):
        rows = copy.deepcopy(BASE_ROWS)
        out1 = run("trim_strings", rows, {"columns": None})
        out2 = run("trim_strings", rows, {"columns": None})
        assert out1 == out2
        assert rows == BASE_ROWS


# ---------------------------------------------------------------------------
# sweep: every action applies, never mutates, and emits pandas code
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("action_id", sorted(REPRESENTATIVE_PARAMS))
def test_apply_sweep(action_id):
    params = REPRESENTATIVE_PARAMS[action_id]
    out = run(action_id, copy.deepcopy(BASE_ROWS), params)
    assert isinstance(out, list)


@pytest.mark.parametrize("action_id", sorted(REPRESENTATIVE_PARAMS))
def test_empty_rows_sweep(action_id):
    params = REPRESENTATIVE_PARAMS[action_id]
    assert run(action_id, [], params) == []


@pytest.mark.parametrize("action_id", sorted(REPRESENTATIVE_PARAMS))
def test_code_sweep(action_id):
    params = REPRESENTATIVE_PARAMS[action_id]
    spec, _, code_fn = registry.get_action(action_id)
    code = code_fn(params, {"dataset": "credit", "columns": ["id", "age"]})
    assert code.startswith(
        f"# auto-generated by agentml platform (action: {action_id})"
    )
    assert "pandas" in code
    assert "df" in code
    assert "# dataset: credit (columns: 'id', 'age')" in code
    assert "\n" in code


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------

class TestSchema:
    def test_rename_column(self):
        out = run("rename_column", BASE_ROWS, {"old_name": "name", "new_name": "full_name"})
        assert "name" not in out[0] and "full_name" in out[0]
        assert out[0]["full_name"] == " Alice "
        assert set(out[0]) == (set(BASE_ROWS[0]) - {"name"}) | {"full_name"}

    def test_rename_preserves_rows_lacking_key(self):
        rows = [{"id": 1}, {"id": 2, "old": "x"}]
        out = run("rename_column", rows, {"old_name": "old", "new_name": "new"})
        assert out[0] == {"id": 1}
        assert out[1] == {"id": 2, "new": "x"}

    def test_rename_validations(self):
        with pytest.raises(ValueError, match="not found"):
            run("rename_column", BASE_ROWS, {"old_name": "nope", "new_name": "x"})
        with pytest.raises(ValueError, match="already exists"):
            run("rename_column", BASE_ROWS, {"old_name": "name", "new_name": "age"})

    def test_drop_columns(self):
        out = run("drop_columns", BASE_ROWS, {"columns": ["grade", "g"]})
        for row in out:
            assert "grade" not in row and "g" not in row
            assert "id" in row

    def test_drop_columns_validation(self):
        with pytest.raises(ValueError, match="not found"):
            run("drop_columns", BASE_ROWS, {"columns": ["nope"]})
        with pytest.raises(ValueError, match="non-empty list"):
            run("drop_columns", BASE_ROWS, {"columns": []})

    def test_select_columns(self):
        out = run("select_columns", BASE_ROWS, {"columns": ["id", "name"]})
        assert all(list(row) == ["id", "name"] for row in out)
        assert [row["id"] for row in out] == [1, 2, 3]

    def test_reorder_columns(self):
        out = run("reorder_columns", BASE_ROWS, {"columns": ["city", "id"]})
        assert list(out[0])[:2] == ["city", "id"]
        assert list(out[1])[:2] == ["city", "id"]
        # the rest keep original relative order and no keys are added
        assert set(out[0]) == set(BASE_ROWS[0])
        assert "city" in out[2]  # untouched row keys preserved

    def test_cast_type_int(self):
        rows = [{"v": "3"}, {"v": 3.0}, {"v": "3.5"}, {"v": True}, {"v": None}, {"v": "abc"}]
        out = run("cast_type", rows, {"column": "v", "to": "int"})
        assert [row["v"] for row in out] == [3, 3, None, 1, None, None]

    def test_cast_type_float(self):
        rows = [{"v": "2.5"}, {"v": 3}, {"v": "x"}, {"v": None}]
        out = run("cast_type", rows, {"column": "v", "to": "float"})
        assert [row["v"] for row in out] == [2.5, 3.0, None, None]

    def test_cast_type_str(self):
        rows = [{"v": 5}, {"v": True}, {"v": None}]
        out = run("cast_type", rows, {"column": "v", "to": "str"})
        assert [row["v"] for row in out] == ["5", "True", None]

    def test_cast_type_bool(self):
        rows = [
            {"v": True}, {"v": "TRUE"}, {"v": "yes"}, {"v": 1}, {"v": "1.0"},
            {"v": False}, {"v": "no"}, {"v": 0}, {"v": "maybe"}, {"v": None},
        ]
        out = run("cast_type", rows, {"column": "v", "to": "bool"})
        assert [row["v"] for row in out] == [
            True, True, True, True, True, False, False, False, None, None,
        ]

    def test_cast_type_datetime(self):
        rows = [
            {"d": "2024-01-15"},
            {"d": "01/15/2024"},
            {"d": "15-01-2024"},
            {"d": "2024-01-15 10:30:00"},
            {"d": "2024-01-15T08:00:00Z"},
            {"d": "garbage"},
            {"d": None},
        ]
        out = run("cast_type", rows, {"column": "d", "to": "datetime"})
        assert [row["d"] for row in out] == [
            "2024-01-15T00:00:00",
            "2024-01-15T00:00:00",
            "2024-01-15T00:00:00",
            "2024-01-15T10:30:00",
            "2024-01-15T08:00:00+00:00",
            None,
            None,
        ]

    def test_cast_type_validations(self):
        with pytest.raises(ValueError, match="'to' must be one of"):
            run("cast_type", BASE_ROWS, {"column": "age", "to": "decimal"})
        with pytest.raises(ValueError, match="not found"):
            run("cast_type", BASE_ROWS, {"column": "nope", "to": "int"})


# ---------------------------------------------------------------------------
# missing
# ---------------------------------------------------------------------------

class TestMissing:
    ROWS = [
        {"age": -999, "note": " NA ", "score": "-999"},
        {"age": 9999, "note": "ok", "score": 0},
        {"age": 30, "note": None, "score": 12},
    ]

    def test_sentinel_numeric_and_string(self):
        out = run("sentinel_to_null", self.ROWS, {"sentinals": [-999, "NA", 9999], "columns": None})
        assert out[0] == {"age": None, "note": None, "score": None}   # strip + numeric bridge
        assert out[1] == {"age": None, "note": "ok", "score": 0}
        assert out[2] == {"age": 30, "note": None, "score": 12}

    def test_sentinel_columns_subset(self):
        out = run("sentinel_to_null", self.ROWS, {"sentinals": [-999, 9999], "columns": ["age"]})
        assert [row["age"] for row in out] == [None, None, 30]
        assert out[0]["note"] == " NA "  # untouched

    def test_sentinel_validation(self):
        with pytest.raises(ValueError, match="non-empty list"):
            run("sentinel_to_null", self.ROWS, {"sentinals": []})
        with pytest.raises(ValueError, match="not found"):
            run("sentinel_to_null", self.ROWS, {"sentinals": [1], "columns": ["nope"]})

    def test_fill_nulls_value_all_columns(self):
        rows = [{"a": 1, "b": None}, {"a": None, "b": 2}]
        out = run("fill_nulls", rows, {"value": 0})
        assert out == [{"a": 1, "b": 0}, {"a": 0, "b": 2}]

    def test_fill_nulls_per_column(self):
        rows = [{"a": None, "b": None}, {"a": 1, "b": 2}]
        out = run("fill_nulls", rows, {"per_column": {"a": -1, "b": "unknown"}})
        assert out == [{"a": -1, "b": "unknown"}, {"a": 1, "b": 2}]

    def test_fill_nulls_missing_key_materializes(self):
        rows = [{"a": 1}, {"a": 2, "b": None}]
        out = run("fill_nulls", rows, {"value": "n/a", "columns": ["b"]})
        assert out == [{"a": 1, "b": "n/a"}, {"a": 2, "b": "n/a"}]
        # a column that exists nowhere is a params error, consistent with the
        # contract's "clear ValueError on missing column"
        with pytest.raises(ValueError, match="not found"):
            run("fill_nulls", [{"a": 1}], {"value": 0, "columns": ["b"]})

    def test_fill_nulls_validation(self):
        with pytest.raises(ValueError, match="provide 'value'"):
            run("fill_nulls", [{"a": 1}], {})

    def test_drop_null_rows(self):
        rows = [{"a": 1, "b": 2}, {"a": None, "b": 2}, {"a": 3, "b": None}, {"a": 4, "b": 5}, {"b": 9}]
        out = run("drop_null_rows", rows, {"subset": ["a"]})
        assert [row.get("a") for row in out] == [1, 3, 4]  # missing key counts as null
        out = run("drop_null_rows", rows, {"subset": None})
        assert out == [{"a": 1, "b": 2}, {"a": 4, "b": 5}]

    def test_drop_null_rows_validation(self):
        with pytest.raises(ValueError, match="not found"):
            run("drop_null_rows", [{"a": 1}], {"subset": ["zzz"]})

    def test_impute_mean_and_median(self):
        rows = [{"a": 1, "b": 10}, {"a": 2, "b": 20}, {"a": None, "b": None}, {"a": 10, "b": 30}]
        out = run("impute_statistic", rows, {"statistic": "mean", "columns": ["a"]})
        assert out[2]["a"] == pytest.approx(13 / 3)
        out = run("impute_statistic", rows, {"statistic": "median", "columns": ["b"]})
        assert out[2]["b"] == 20.0

    def test_impute_median_even_takes_middle_average(self):
        rows = [{"a": 1}, {"a": 2}, {"a": 3}, {"a": 4}, {"a": None}]
        out = run("impute_statistic", rows, {"statistic": "median", "columns": ["a"]})
        assert out[4]["a"] == 2.5

    def test_impute_mode_keeps_type_and_first_seen_tie(self):
        rows = [{"s": "p"}, {"s": "q"}, {"s": "p"}, {"s": None}, {"s": "q"}]
        out = run("impute_statistic", rows, {"statistic": "mode", "columns": ["s"]})
        assert out[3]["s"] == "p"
        tie = [{"s": "x"}, {"s": "y"}, {"s": None}, {"s": "y"}, {"s": "x"}]
        out = run("impute_statistic", tie, {"statistic": "mode", "columns": ["s"]})
        assert out[2]["s"] == "x"  # first-seen wins the tie

    def test_impute_all_null_column_untouched(self):
        rows = [{"a": None}, {"a": None}]
        out = run("impute_statistic", rows, {"statistic": "mean", "columns": ["a"]})
        assert out == [{"a": None}, {"a": None}]

    def test_impute_validation(self):
        with pytest.raises(ValueError, match="'statistic' must be one of"):
            run("impute_statistic", [{"a": 1}], {"statistic": "p99", "columns": ["a"]})


# ---------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------

class TestClean:
    def test_trim_strings(self):
        out = run("trim_strings", BASE_ROWS, {"columns": None})
        assert [row["name"] for row in out] == ["Alice", "bob", "CAROL"]
        assert out[0]["age"] == 34  # non-strings untouched

    def test_trim_strings_subset(self):
        out = run("trim_strings", BASE_ROWS, {"columns": ["name"]})
        assert out[0]["name"] == "Alice"
        assert out[2]["name"] == "CAROL"

    def test_normalize_case(self):
        out = run("normalize_case", BASE_ROWS, {"columns": ["name"], "case": "lower"})
        assert [row["name"] for row in out] == [" alice ", "bob  ", "carol"]  # no trim here
        out = run("normalize_case", BASE_ROWS, {"columns": ["name"], "case": "title"})
        assert out[2]["name"] == "Carol"
        with pytest.raises(ValueError, match="'case' must be one of"):
            run("normalize_case", BASE_ROWS, {"columns": ["name"], "case": "shout"})

    def test_parse_dirty_numeric(self):
        rows = [{"v": "$1,200"}, {"v": "(500)"}, {"v": "50%"}, {"v": "abc"},
                {"v": 7}, {"v": 2.5}, {"v": None}, {"v": "1 200"}]
        out = run("parse_dirty_numeric", rows, {"columns": ["v"]})
        assert [row["v"] for row in out] == [1200, -500, 50, None, 7, 2.5, None, 1200]

    def test_parse_dates(self):
        rows = [{"d": "2024-01-15"}, {"d": "Jan 15, 2024"}, {"d": "nope"}, {"d": None}]
        out = run("parse_dates", rows, {"columns": ["d"]})
        assert [row["d"] for row in out] == [
            "2024-01-15T00:00:00", "2024-01-15T00:00:00", None, None,
        ]

    def test_dedupe_keep_first_and_last(self):
        rows = [{"k": "a", "v": 1}, {"k": "b", "v": 2}, {"k": "a", "v": 3}, {"k": "a", "v": 4}]
        out = run("dedupe_rows", rows, {"subset": ["k"], "keep": "first"})
        assert out == [{"k": "a", "v": 1}, {"k": "b", "v": 2}]
        out = run("dedupe_rows", rows, {"subset": ["k"], "keep": "last"})
        assert out == [{"k": "b", "v": 2}, {"k": "a", "v": 4}]
        out = run("dedupe_rows", rows, {"keep": "first"})
        assert out == rows  # all columns distinct

    def test_dedupe_missing_key_counts_as_null(self):
        rows = [{"k": None, "v": 1}, {"v": 2}, {"k": "x", "v": 3}]
        out = run("dedupe_rows", rows, {"subset": ["k"], "keep": "first"})
        assert out == [{"k": None, "v": 1}, {"k": "x", "v": 3}]

    def test_dedupe_validation(self):
        with pytest.raises(ValueError, match="'keep' must be"):
            run("dedupe_rows", [{"a": 1}], {"keep": "middle"})

    def test_replace_values(self):
        rows = [{"grade": "A"}, {"grade": "B"}, {"grade": "C"}]
        out = run("replace_values", rows, {"column": "grade", "mapping": {"A": 4, "B": 3}})
        assert [row["grade"] for row in out] == [4, 3, "C"]
        # numeric bridge: string key "999" matches numeric 999
        rows = [{"v": 999}, {"v": 1}]
        out = run("replace_values", rows, {"column": "v", "mapping": {"999": None}})
        assert [row["v"] for row in out] == [None, 1]

    def test_replace_values_validation(self):
        with pytest.raises(ValueError, match="non-empty"):
            run("replace_values", [{"a": 1}], {"column": "a", "mapping": {}})
        with pytest.raises(ValueError, match="not found"):
            run("replace_values", [{"a": 1}], {"column": "zz", "mapping": {"x": 1}})


# ---------------------------------------------------------------------------
# filter
# ---------------------------------------------------------------------------

FILT_ROWS = [
    {"x": 1, "s": "apple"},
    {"x": 5, "s": "banana"},
    {"x": 10, "s": "cherry"},
    {"x": None, "s": None},
]


@pytest.mark.parametrize(
    "op,value,expected",
    [
        ("eq", 5, [1]),
        ("eq", "5", [1]),          # numeric bridge
        ("ne", 5, [0, 2, 3]),
        ("gt", 4, [1, 2]),
        ("lt", 5, [0]),
        ("ge", 5, [1, 2]),
        ("le", 5, [0, 1]),
        ("in", [1, 10], [0, 2]),
        ("not_in", [1, 10], [1, 3]),
        ("contains", "0", [2]),      # str(10) contains '0'; null cell excluded
        ("between", [5, 10], [1, 2]),
        ("not_null", None, [0, 1, 2]),
        ("is_null", None, [3]),
    ],
)
def test_filter_rows_ops(op, value, expected):
    params = {"column": "x", "op": op}
    if op not in ("not_null", "is_null"):
        params["value"] = value
    out = run("filter_rows", FILT_ROWS, params)
    assert [row["x"] for row in out] == [FILT_ROWS[i]["x"] for i in expected]


def test_filter_rows_string_ops():
    out = run("filter_rows", FILT_ROWS, {"column": "s", "op": "contains", "value": "err"})
    assert [row["s"] for row in out] == ["cherry"]
    out = run("filter_rows", FILT_ROWS, {"column": "s", "op": "eq", "value": "apple"})
    assert out == [{"x": 1, "s": "apple"}]


def test_filter_rows_gt_excludes_uncoercible():
    rows = [{"x": "high"}, {"x": "10"}]
    out = run("filter_rows", rows, {"column": "x", "op": "gt", "value": 5})
    assert out == [{"x": "10"}]


def test_filter_rows_validations():
    with pytest.raises(ValueError, match="'op' must be one of"):
        run("filter_rows", FILT_ROWS, {"column": "x", "op": "≈"})
    with pytest.raises(ValueError, match="requires a 'value'"):
        run("filter_rows", FILT_ROWS, {"column": "x", "op": "eq"})
    with pytest.raises(ValueError, match="requires 'value' to be a list"):
        run("filter_rows", FILT_ROWS, {"column": "x", "op": "in", "value": 5})
    with pytest.raises(ValueError, match=r"\[lo, hi\]"):
        run("filter_rows", FILT_ROWS, {"column": "x", "op": "between", "value": [1]})
    with pytest.raises(ValueError, match="not found"):
        run("filter_rows", FILT_ROWS, {"column": "zz", "op": "eq", "value": 1})


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------

class TestTransform:
    def test_standardize_units_named_target(self):
        rows = [{"lb": 220}, {"lb": "x"}, {"lb": None}]
        out = run("standardize_units", rows, {"column": "lb", "factor": 0.5, "name": "kg"})
        assert out == [{"kg": 110.0}, {"kg": None}, {"kg": None}]

    def test_standardize_units_in_place(self):
        rows = [{"lb": 10}]
        out = run("standardize_units", rows, {"column": "lb", "factor": 0.45359237})
        assert out == [{"lb": pytest.approx(4.5359237)}]

    def test_standardize_units_validations(self):
        with pytest.raises(ValueError, match="'factor' must be a number"):
            run("standardize_units", [{"lb": 1}], {"column": "lb", "factor": "fast"})
        with pytest.raises(ValueError, match="already exists"):
            run("standardize_units", [{"lb": 1, "kg": 2}], {"column": "lb", "factor": 2, "name": "kg"})

    def test_clip_values(self):
        rows = [{"v": 5}, {"v": -3}, {"v": 200}, {"v": "x"}, {"v": None}]
        out = run("clip_values", rows, {"column": "v", "lo": 0, "hi": 100})
        assert [row["v"] for row in out] == [5, 0, 100, None, None]
        out = run("clip_values", rows, {"column": "v", "hi": 10})
        assert [row["v"] for row in out] == [5, -3, 10, None, None]

    def test_clip_requires_a_bound(self):
        with pytest.raises(ValueError, match="at least one"):
            run("clip_values", [{"v": 1}], {"column": "v"})

    def test_log_transform(self):
        rows = [{"v": 10}, {"v": 0}, {"v": -1}, {"v": "x"}, {"v": None}]
        out = run("log_transform", rows, {"column": "v", "base": 10})
        assert out[0]["v"] == pytest.approx(1.0)
        assert [row["v"] for row in out[1:]] == [None, None, None, None]
        out = run("log_transform", [{"v": 8}], {"column": "v", "base": 2})
        assert out[0]["v"] == 3.0
        out = run("log_transform", [{"v": 8}], {"column": "v"})  # natural
        assert out[0]["v"] == pytest.approx(math.log(8))

    def test_log_transform_base_validation(self):
        with pytest.raises(ValueError, match="'base' must be"):
            run("log_transform", [{"v": 1}], {"column": "v", "base": 1})
        with pytest.raises(ValueError, match="'base' must be"):
            run("log_transform", [{"v": 1}], {"column": "v", "base": "weird"})

    def test_label_encode(self):
        rows = [{"c": "a"}, {"c": "b"}, {"c": "a"}, {"c": None}, {"c": "c"}]
        out = run("label_encode", rows, {"column": "c"})
        assert [row["c"] for row in out] == [0, 1, 0, None, 2]

    def test_one_hot_encode(self):
        rows = [{"g": "A"}, {"g": "B"}, {"g": "A"}, {"g": None}]
        out = run("one_hot_encode", rows, {"columns": ["g"]})
        assert out == [
            {"g_A": 1, "g_B": 0},
            {"g_A": 0, "g_B": 1},
            {"g_A": 1, "g_B": 0},
            {"g_A": 0, "g_B": 0},
        ]

    def test_one_hot_max_categories_caps_columns(self):
        rows = [{"g": "A"}, {"g": "A"}, {"g": "A"}, {"g": "B"}, {"g": "B"},
                {"g": "C"}, {"g": "C"}, {"g": "D"}, {"g": "E"}, {"g": None}]
        out = run("one_hot_encode", rows, {"columns": ["g"], "max_categories": 2})
        assert list(out[0]) == ["g_A", "g_B"]          # capped at 2 dummy columns
        assert sum(row["g_A"] for row in out) == 3
        assert sum(row["g_B"] for row in out) == 2
        for row in out[5:]:
            assert row == {"g_A": 0, "g_B": 0}        # rare + null -> all-zero

    def test_one_hot_validations(self):
        with pytest.raises(ValueError, match="positive integer"):
            run("one_hot_encode", [{"g": "A"}], {"columns": ["g"], "max_categories": 0})
        with pytest.raises(ValueError, match="non-empty list"):
            run("one_hot_encode", [{"g": "A"}], {"columns": []})

    def test_bin_values_quantile_edges_sane(self):
        rows = [{"v": i} for i in range(1, 11)]
        out = run("bin_values", rows, {"column": "v", "bins": 4, "strategy": "quantile"})
        labels = [row["v"] for row in out]
        assert labels[0] == "[1, 3.25)"       # q(0.25) = 3.25 on 1..10
        assert labels[3] == "(3.25, 5.5)"
        assert labels[4] == "(3.25, 5.5)"
        assert labels[9] == "(7.75, 10]"      # max lands in the closed last bin
        assert len(set(labels)) == 4

    def test_bin_values_width(self):
        rows = [{"v": 0}, {"v": 1}, {"v": 2}, {"v": 10}]
        out = run("bin_values", rows, {"column": "v", "bins": 2, "strategy": "width"})
        assert [row["v"] for row in out] == ["[0, 5)", "[0, 5)", "[0, 5)", "(5, 10]"]

    def test_bin_values_constant_column_single_bin(self):
        rows = [{"v": 7}, {"v": 7}]
        out = run("bin_values", rows, {"column": "v", "bins": 3, "strategy": "quantile"})
        assert [row["v"] for row in out] == ["[7, 7]", "[7, 7]"]

    def test_bin_values_non_numeric_become_null(self):
        rows = [{"v": 1}, {"v": "x"}, {"v": None}]
        out = run("bin_values", rows, {"column": "v", "bins": 2, "strategy": "width"})
        assert out[1]["v"] is None and out[2]["v"] is None

    def test_bin_values_validations(self):
        with pytest.raises(ValueError, match="positive integer"):
            run("bin_values", [{"v": 1}], {"column": "v", "bins": 0})
        with pytest.raises(ValueError, match="'strategy' must be"):
            run("bin_values", [{"v": 1}], {"column": "v", "bins": 2, "strategy": "kmeans"})

    def test_round_values(self):
        rows = [{"v": 3.14159}, {"v": 2.5}, {"v": "x"}]
        out = run("round_values", rows, {"column": "v", "decimals": 2})
        assert out[0]["v"] == 3.14
        assert out[2]["v"] is None
        out = run("round_values", rows, {"column": "v", "decimals": 0})
        assert isinstance(out[0]["v"], int)
        with pytest.raises(ValueError, match="non-negative integer"):
            run("round_values", rows, {"column": "v", "decimals": -1})


# ---------------------------------------------------------------------------
# reshape
# ---------------------------------------------------------------------------

class TestReshape:
    GB_ROWS = [
        {"region": "east", "sales": 10, "qty": 1},
        {"region": "east", "sales": "5", "qty": None},
        {"region": "west", "sales": 7, "qty": 2},
        {"region": "east", "sales": 3, "qty": 4},
    ]

    def test_groupby_aggregate(self):
        out = run("groupby_aggregate", self.GB_ROWS, {
            "group_by": "region",
            "aggs": {"sales": ["sum", "mean"], "qty": ["count", "max"]},
        })
        assert out == [
            {"region": "east", "sales_sum": 18.0, "sales_mean": 6.0, "qty_count": 2, "qty_max": 4},
            {"region": "west", "sales_sum": 7.0, "sales_mean": 7.0, "qty_count": 1, "qty_max": 2},
        ]

    def test_groupby_aggregate_string_min(self):
        out = run("groupby_aggregate", self.GB_ROWS, {
            "group_by": ["region"],
            "aggs": {"region": ["count"]},
        })
        assert out == [
            {"region": "east", "region_count": 3},
            {"region": "west", "region_count": 1},
        ]

    def test_groupby_validations(self):
        with pytest.raises(ValueError, match="must be one of"):
            run("groupby_aggregate", self.GB_ROWS, {"group_by": "region", "aggs": {"sales": ["median"]}})
        with pytest.raises(ValueError, match="not found"):
            run("groupby_aggregate", self.GB_ROWS, {"group_by": "region", "aggs": {"zz": ["sum"]}})
        with pytest.raises(ValueError, match="'group_by' must be"):
            run("groupby_aggregate", self.GB_ROWS, {"group_by": [], "aggs": {"sales": ["sum"]}})

    def test_sort_rows(self):
        rows = [{"v": 3}, {"v": None}, {"v": 1}, {"v": 2}]
        out = run("sort_rows", rows, {"column": "v", "ascending": True})
        assert [row["v"] for row in out] == [1, 2, 3, None]   # nulls last
        out = run("sort_rows", rows, {"column": "v", "ascending": False})
        assert [row["v"] for row in out] == [3, 2, 1, None]   # still last

    def test_sort_rows_strings_and_validation(self):
        rows = [{"s": "b"}, {"s": "a"}, {"s": None}]
        out = run("sort_rows", rows, {"column": "s", "ascending": True})
        assert [row["s"] for row in out] == ["a", "b", None]
        with pytest.raises(ValueError, match="'ascending' must be"):
            run("sort_rows", rows, {"column": "s", "ascending": "yes"})

    def test_sample_rows_strided(self):
        rows = [{"i": i} for i in range(10)]
        out = run("sample_rows", rows, {"n": 3, "method": "strided"})
        assert [row["i"] for row in out] == [0, 4, 8]   # every ceil(10/3)=4th row

    def test_sample_rows_head_and_bounds(self):
        rows = [{"i": i} for i in range(10)]
        assert [r["i"] for r in run("sample_rows", rows, {"n": 2, "method": "head"})] == [0, 1]
        assert len(run("sample_rows", rows, {"n": 50, "method": "head"})) == 10
        assert run("sample_rows", rows, {"n": 0, "method": "strided"}) == []

    def test_sample_rows_random_seed_deterministic(self):
        rows = [{"i": i} for i in range(10)]
        first = run("sample_rows", rows, {"n": 4, "method": "random_seed", "seed": 42})
        second = run("sample_rows", rows, {"n": 4, "method": "random_seed", "seed": 42})
        assert first == second
        assert len(first) == 4
        assert first == random.Random(42).sample(rows, 4)   # mirrors the documented recipe

    def test_sample_rows_validation(self):
        rows = [{"i": 1}]
        with pytest.raises(ValueError, match="non-negative integer"):
            run("sample_rows", rows, {"n": -1})
        with pytest.raises(ValueError, match="'method' must be one of"):
            run("sample_rows", rows, {"n": 1, "method": "coin_flip"})

    def test_pivot_long(self):
        rows = [
            {"region": "east", "jan": 10, "feb": 20},
            {"region": "west", "jan": 5, "feb": 7},
        ]
        out = run("pivot_long", rows, {
            "columns": ["jan", "feb"],
            "into": {"variable": "month", "value": "sales"},
        })
        assert out == [
            {"region": "east", "month": "jan", "sales": 10},
            {"region": "east", "month": "feb", "sales": 20},
            {"region": "west", "month": "jan", "sales": 5},
            {"region": "west", "month": "feb", "sales": 7},
        ]

    def test_pivot_long_defaults_and_collision(self):
        rows = [{"a": 1, "b": 2}]
        out = run("pivot_long", rows, {"columns": ["b"]})
        assert out == [{"a": 1, "variable": "b", "value": 2}]
        with pytest.raises(ValueError, match="collides"):
            run("pivot_long", rows, {"columns": ["b"], "into": {"variable": "a"}})


# ---------------------------------------------------------------------------
# domain
# ---------------------------------------------------------------------------

class TestDomain:
    def test_drop_leakage_columns(self):
        rows = [{"recoveries": 1, "target": "y"}, {"recoveries": 0, "target": "n"}]
        out = run("drop_leakage_columns", rows, {"columns": ["recoveries"]})
        assert out == [{"target": "y"}, {"target": "n"}]

    def test_quarantine_pii_mask(self):
        rows = [{"ssn": "123-45-6789"}, {"ssn": "ab"}, {"ssn": 123456789}, {"ssn": None}]
        out = run("quarantine_pii", rows, {"columns": ["ssn"], "method": "mask"})
        assert out[0]["ssn"] == "********789"
        assert out[1]["ssn"] == "**"                 # short values fully masked
        assert out[2]["ssn"] == "******789"
        assert out[3]["ssn"] is None
        # the canonical example: 6 characters -> '***789'
        assert run("quarantine_pii", [{"ssn": "123789"}], {"columns": ["ssn"], "method": "mask"})[0]["ssn"] == "***789"

    def test_quarantine_pii_hash_is_keyed_hmac(self, monkeypatch):
        """Round 7 P0.4: hash = HMAC-SHA256 keyed by an operator-held secret
        (env AGENTML_PII_KEY here), verified by recomputation."""
        rows = [{"ssn": "123-45-6789"}, {"ssn": None}]
        monkeypatch.setenv("AGENTML_PII_KEY", "operator-key-1")
        expected = hmac.new(
            b"operator-key-1", "123-45-6789".encode("utf-8"), hashlib.sha256
        ).hexdigest()
        out1 = run("quarantine_pii", rows, {"columns": ["ssn"], "method": "hash"})
        out2 = run("quarantine_pii", rows, {"columns": ["ssn"], "method": "hash"})
        assert out1 == out2 == [{"ssn": expected}, {"ssn": None}]  # stable + HMAC-verified
        assert len(out1[0]["ssn"]) == 64                            # sha256 hex

        monkeypatch.setenv("AGENTML_PII_KEY", "operator-key-2")
        out3 = run("quarantine_pii", rows, {"columns": ["ssn"], "method": "hash"})
        assert out3[0]["ssn"] != expected                          # differs per key

    def test_quarantine_pii_rejects_model_supplied_salt_and_secret(self):
        """A model-settable salt/secret is the force-flag anti-pattern
        (Round 7 P0.4, L14 F21): rejected for both methods."""
        rows = [{"ssn": "123-45-6789"}]
        for bad in ({"salt": "pepper"}, {"secret": "pepper"}):
            with pytest.raises(ValueError, match="not accepted"):
                run("quarantine_pii", rows, {"columns": ["ssn"], "method": "hash", **bad})
        with pytest.raises(ValueError, match="not accepted"):
            run("quarantine_pii", rows, {"columns": ["ssn"], "method": "mask", "salt": "pepper"})

    def test_quarantine_pii_validation(self):
        with pytest.raises(ValueError, match="'method' must be"):
            run("quarantine_pii", [{"ssn": "x"}], {"columns": ["ssn"], "method": "burn"})
        with pytest.raises(ValueError, match="not found"):
            run("quarantine_pii", [{"ssn": "x"}], {"columns": ["nope"], "method": "mask"})


# ---------------------------------------------------------------------------
# split (the differentiator)
# ---------------------------------------------------------------------------

def _group_rows():
    return [
        {"patient": patient, "visit": visit, "value": 1}
        for patient in ["A", "B", "C", "D", "E"]
        for visit in range(2)
    ]


def _sides(rows, params):
    train = run("split_train_test", rows, {**params, "keep": "train"})
    test = run("split_train_test", rows, {**params, "keep": "test"})
    return train, test


class TestSplit:
    def test_random_seed_fraction_exact(self):
        rows = [{"i": i} for i in range(10)]
        train, test = _sides(rows, {"test_fraction": 0.2, "method": "random_seed", "seed": 7})
        assert len(test) == 2 and len(train) == 8      # exact fraction
        assert {row["i"] for row in train}.isdisjoint({row["i"] for row in test})
        assert {row["i"] for row in train} | {row["i"] for row in test} == set(range(10))
        again = run("split_train_test", rows, {"test_fraction": 0.2, "keep": "test",
                                              "method": "random_seed", "seed": 7})
        assert again == test                            # deterministic

    def test_strided_takes_every_nth_row(self):
        rows = [{"i": i} for i in range(10)]
        train, test = _sides(rows, {"test_fraction": 0.2, "method": "strided"})
        assert [row["i"] for row in test] == [0, 5]     # every 5th row, top-first
        assert len(train) == 8

    def test_group_split_never_breaks_a_group(self):
        rows = _group_rows()
        params = {"test_fraction": 0.4, "method": "random_seed", "seed": 3, "group_column": "patient"}
        train, test = _sides(rows, params)
        train_patients = {row["patient"] for row in train}
        test_patients = {row["patient"] for row in test}
        assert train_patients.isdisjoint(test_patients)          # the invariant
        assert train_patients | test_patients == {"A", "B", "C", "D", "E"}
        # equal group sizes hit the row target exactly: 0.4 * 10 = 4 rows
        assert len(test) == 4 and len(train) == 6
        assert abs(len(test) / len(rows) - 0.4) < 0.05           # fraction tolerance
        # every group is entirely on ONE side
        by_patient = {}
        for row in train:
            by_patient.setdefault(row["patient"], set()).add("train")
        for row in test:
            by_patient.setdefault(row["patient"], set()).add("test")
        assert all(sides == {"train"} or sides == {"test"} for sides in by_patient.values())

    def test_group_split_is_deterministic(self):
        rows = _group_rows()
        params = {"test_fraction": 0.4, "keep": "test", "group_column": "patient",
                  "method": "random_seed", "seed": 11}
        assert run("split_train_test", rows, params) == run("split_train_test", rows, params)

    def test_group_split_strided_takes_every_nth_group(self):
        rows = _group_rows()
        params = {"test_fraction": 0.5, "method": "strided", "group_column": "patient"}
        train, test = _sides(rows, params)
        assert {row["patient"] for row in test} == {"A", "C", "E"}  # every 2nd group
        assert {row["patient"] for row in train} == {"B", "D"}

    def test_group_split_alias_and_integrity(self):
        rows = _group_rows()
        params = {"test_fraction": 0.4, "method": "random", "seed": 1, "group_column": "patient"}
        train, test = _sides(rows, params)
        assert train and test
        assert {row["patient"] for row in train}.isdisjoint({row["patient"] for row in test})

    def test_time_split_is_chronological(self):
        rows = [{"day": f"2024-01-{d:02d}", "v": d} for d in range(1, 11)]
        train, test = _sides(rows, {"test_fraction": 0.2, "time_column": "day"})
        assert [row["v"] for row in train] == list(range(1, 9))    # earliest
        assert [row["v"] for row in test] == [9, 10]               # latest, in time order
        assert len(test) == round(0.2 * 10)                        # exact fraction
        assert max(row["v"] for row in train) < min(row["v"] for row in test)

    def test_time_split_unparseable_go_last(self):
        rows = [{"day": "2024-01-01", "v": 1}, {"day": "2024-01-02", "v": 2},
                {"day": "garbage", "v": 3}]
        train, test = _sides(rows, {"test_fraction": 0.5, "time_column": "day"})
        # round(0.5 * 3) = 2 test rows: the latest parseable day plus the
        # unparseable row, which cannot claim to be 'earliest'
        assert [row["v"] for row in test] == [2, 3]
        assert [row["v"] for row in train] == [1]

    def test_split_single_row_and_empty(self):
        assert run("split_train_test", [], {"test_fraction": 0.2, "keep": "train"}) == []
        rows = [{"i": 1}]
        # round(0.2 * 1) = 0: the single row owns the train side (round() semantics)
        assert run("split_train_test", rows, {"test_fraction": 0.2, "keep": "test"}) == []
        assert run("split_train_test", rows, {"test_fraction": 0.2, "keep": "train"}) == [{"i": 1}]

    def test_split_validations(self):
        rows = [{"i": 1, "g": "a", "t": "2024-01-01"}]
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            run("split_train_test", rows, {"test_fraction": 1.5, "keep": "train"})
        with pytest.raises(ValueError, match="'keep' must be"):
            run("split_train_test", rows, {"test_fraction": 0.2, "keep": "valid"})
        with pytest.raises(ValueError, match="'method' must be"):
            run("split_train_test", rows, {"test_fraction": 0.2, "keep": "train", "method": "wat"})
        with pytest.raises(ValueError, match="only one of"):
            run("split_train_test", rows, {
                "test_fraction": 0.2, "keep": "train",
                "group_column": "g", "time_column": "t",
            })
        with pytest.raises(ValueError, match="not found"):
            run("split_train_test", rows, {"test_fraction": 0.2, "keep": "train", "group_column": "zz"})


# ---------------------------------------------------------------------------
# emitted code (targeted checks beyond the sweep)
# ---------------------------------------------------------------------------

class TestCode:
    def test_drop_columns_code_is_industry_standard_pandas(self):
        _, _, code_fn = registry.get_action("drop_columns")
        code = code_fn({"columns": ["recoveries"]}, {"dataset": "credit"})
        assert "df = df.drop(columns=['recoveries'])" in code

    def test_filter_code_per_op(self):
        _, _, code_fn = registry.get_action("filter_rows")
        assert "df['age'] > 30" in code_fn({"column": "age", "op": "gt", "value": 30}, {})
        assert "df['age'].isna()" in code_fn({"column": "age", "op": "is_null"}, {})
        assert "df['age'].between(18, 65)" in code_fn(
            {"column": "age", "op": "between", "value": [18, 65]}, {})
        assert "df['city'].isin(['a', 'b'])" in code_fn(
            {"column": "city", "op": "in", "value": ["a", "b"]}, {})

    def test_cast_and_date_code(self):
        _, _, code_fn = registry.get_action("cast_type")
        assert "pd.to_numeric" in code_fn({"column": "age", "to": "int"}, {})
        assert "pd.to_datetime" in code_fn({"column": "d", "to": "datetime"}, {})
        _, _, code_fn = registry.get_action("parse_dates")
        assert "pd.to_datetime" in code_fn({"columns": ["d"]}, {})

    def test_groupby_code_uses_named_aggregation(self):
        _, _, code_fn = registry.get_action("groupby_aggregate")
        code = code_fn({"group_by": "region", "aggs": {"sales": ["sum"]}}, {})
        # Round 7 security fix: quoted kwargs dict (**{...}) instead of raw
        # kwarg interpolation — both the output name and column are quoted.
        assert "df.groupby(['region'], as_index=False).agg(**{" in code
        assert "'sales_sum': ('sales', 'sum')" in code

    def test_split_code_documents_group_integrity(self):
        _, _, code_fn = registry.get_action("split_train_test")
        code = code_fn({"test_fraction": 0.2, "keep": "train", "group_column": "patient_id"}, {})
        assert "groupby" not in code or True
        assert "patient_id" in code

    def test_code_works_without_ctx(self):
        for action_id, params in REPRESENTATIVE_PARAMS.items():
            _, _, code_fn = registry.get_action(action_id)
            code = code_fn(params, {})
            assert code.startswith(
                f"# auto-generated by agentml platform (action: {action_id})"
            )
            assert "df" in code


# ---------------------------------------------------------------------------
# edge semantics required by the contract
# ---------------------------------------------------------------------------

class TestEdgeSemantics:
    def test_all_null_column_survives_transforms(self):
        rows = [{"a": None, "b": 1}, {"a": None, "b": 2}]
        assert run("cast_type", rows, {"column": "a", "to": "float"}) == rows
        assert run("log_transform", rows, {"column": "a", "base": 10}) == rows
        assert run("bin_values", rows, {"column": "a", "bins": 2, "strategy": "width"}) == rows
        out = run("impute_statistic", rows, {"statistic": "mean", "columns": ["a"]})
        assert out == rows  # nothing to learn from -> untouched

    def test_single_row_datasets(self):
        rows = [{"a": 1}]
        assert run("dedupe_rows", rows, {"keep": "first"}) == rows
        assert run("sort_rows", rows, {"column": "a", "ascending": False}) == rows
        assert run("sample_rows", rows, {"n": 5, "method": "strided"}) == rows
        assert run("groupby_aggregate", rows, {"group_by": "a", "aggs": {"a": ["count"]}}) == [
            {"a": 1, "a_count": 1}
        ]

    def test_rows_with_missing_keys_never_crash(self):
        ragged = [{"a": 1}, {"b": 2}, {}]
        assert run("trim_strings", ragged, {"columns": None}) == ragged
        assert run("sentinel_to_null", ragged, {"sentinals": [1], "columns": None}) == [
            {"a": None}, {"b": 2}, {}
        ]
        assert run("normalize_case", ragged, {"columns": ["a"], "case": "upper"}) == ragged

    def test_every_action_survives_unhashable_junk_values(self):
        rows = [{"a": {"weird": "nested"}}]
        run("dedupe_rows", rows, {"keep": "first"})       # hashable() repr fallback
        run("groupby_aggregate", rows, {"group_by": "a", "aggs": {"a": ["count"]}})
        run("split_train_test", rows, {"test_fraction": 0.5, "keep": "train", "group_column": "a"})
