"""Fix wave 3 — the SCREENS batch: five measured screen gaps.

Evidence anchors (kaggle-reality-check campaign, all measured on the real
mirrors, 2026-12-12):

* KC6 Higgs §3.2/§3.3 — THE campaign's #1 systemic bug (confirmed 3x):
  the 'Weight' label-oracle (deterministic single-feature AUROC 0.0000:
  max signal weight 0.00572 < min background weight 0.01953) passed as a
  "Safe feature (30)" because Label is 's'/'b' and the target screens only
  encoded the ``_BINARY_POSITIVE``/``_BINARY_NEGATIVE`` vocabulary. The
  controlled counterfactual: identical rows with Label mapped to 0/1 fire
  CRITICAL ``core_stat_target_leakage_auroc`` — "one character of label
  encoding is the whole difference between catch and miss." Fix 1: ANY
  two-valued target is encoded 0/1 deterministically (sorted level order;
  vocabulary kept as an orientation hint only), and two-valued integer
  levels outside the 0/1 convention ({-1, 1}, {0, 2}, {1, 2}) are
  normalized too — the 0.5 class threshold read {1, 2} as two positive
  classes.
* KC6 Titanic — the profiler typed 100%-unique Name with NO identifier tag
  (Ticket 76.5% and Cabin plain categorical), so `check` blessed all
  three famous traps into "Safe features (10)" and the wave-2 duplicate
  screen (tag-keyed) stayed silent on 66 duplicate groups / 193 rows
  (21.7%) with 16 conflicting-label groups: "the fix is only as good as
  the tagging." Fix 2: string-shaped columns with >=90% distinct non-null
  values over >=20 values take the identifier tag on VALUE evidence alone.
* KC7 §5 finding 1 — wave-2's ID-key exclusion overshot: on
  order_products__train (order_id, product_id, add_to_cart_order,
  reordered) the key degenerated to add_to_cart_order alone and the screen
  reported 99.4% "duplicates" + 43 false conflicting-label groups where
  duckDB finds ZERO duplicate (order_id, product_id) pairs. "Blinded by
  IDs on Santander, blinded by their absence here." Fix 3: the identity
  key needs >=2 non-identifier, non-target columns or the screen falls
  back to the full-row-minus-target key.
* KC7 §3/§5 finding 2 — dropoff_datetime passed every screen while the
  target trip_duration is its exact arithmetic function (duration ==
  dropoff - pickup; adversarial validation named dropoff the top
  separator at AUC 1.00). Fix 4: the new target-identity datetime screen.
* KC7 §5 finding 4 + KC4 HHP §3.3 — entity_panel_split_risk advised
  "group by vendor_id" where vendor_id has 2 values (degenerate advice),
  and the log_transform action nulls non-positive cells of a zero-inflated
  target (84.52% zeros -> 84.52% null) while `check` stayed green; only
  `explain` caught the delta. Fix 5: entity advice needs a real panel
  (>=5 distinct entities, >=1.2 rows/entity), and the new pinned-target
  null-share screen fires at the very next check/harness run.
"""

from __future__ import annotations

import math
from datetime import datetime as _dt
from typing import Any

import pytest

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import (
    _binary_target_levels,
    compute_sota_statistical_findings,
    detect_entity_panel_columns,
)


def _findings_by_id(profile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


# ---------------------------------------------------------------------------
# Fix 1 — ANY two-valued target enters the numeric screens (sorted 0/1 encoding)
# ---------------------------------------------------------------------------

def _higgs_weight_oracle_rows(labels: tuple[Any, Any]) -> list[dict[str, Any]]:
    """The KC6 §2 shape: a Weight column that deterministically separates the label.

    Signal weights (0.001..0.0028) sit entirely below background weights
    (0.02..0.0295) — the measured 'max signal weight 0.00572 < min background
    weight 0.01953' oracle, scaled to 40 rows. 20 signal / 20 background.
    """
    rows: list[dict[str, Any]] = []
    for i in range(40):
        is_signal = i % 2 == 0
        weight = 0.001 + 0.0001 * (i % 20) if is_signal else 0.02 + 0.0005 * (i % 20)
        rows.append(
            {
                "EventId": i + 1,
                "DER_mass_MMC": 90.0 + (i * 7 % 60),
                "Weight": round(weight, 6),
                "Label": labels[0] if is_signal else labels[1],
            }
        )
    return rows


@pytest.mark.parametrize("labels", [("s", "b"), (1, 0), ("1", "0")])
def test_higgs_weight_oracle_fires_regardless_of_label_encoding(labels) -> None:
    """The campaign's #1 systemic bug: the SAME Weight label-oracle must fire
    CRITICAL core_stat_target_leakage_auroc whether the label is 's'/'b'
    (KC6 §3.2's silent miss), 0/1 ints (KC6 §3.3's counterfactual catch) or
    '0'/'1' strings — with the IDENTICAL measured AUROC 0.0000 ('low feature
    values predict the positive class': sorted-order encoding makes 'b'->0,
    's'->1, so signal stays the positive class exactly as in the 0/1 run)."""
    rows = _higgs_weight_oracle_rows(labels)
    profile = profile_tabular_data("higgs_oracle_probe", rows, metadata={"target_column": "Label"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_target_leakage_auroc"]
    assert finding.severity == "critical"
    top = finding.metric_value["top_offender"]
    assert top["feature"] == "Weight"
    assert top["auroc"] == 0.0  # KC6's measured number, both encodings
    assert top["direction"] == "low_feature_values_predict_positive_class"
    assert finding.affected_columns == ["Weight", "Label"]
    # The collinearity-vs-target scan ran on the same target too (the whole
    # family was silenced pre-fix when the string label never entered the map).
    collinearity = findings["sota_stat_collinearity_and_target_leakage"]
    assert collinearity.severity == "warning"
    assert collinearity.metric_value["target_leakage_suspects_gt_092"] == [
        "Weight (r=-0.984)"
    ]
    # The 0/1-label rows are the counterfactual: identical findings content.
    counterfactual_rows = _higgs_weight_oracle_rows((1, 0))
    counterfactual = _findings_by_id(
        profile_tabular_data("higgs_cf_probe", counterfactual_rows,
                             metadata={"target_column": "Label"}),
        counterfactual_rows,
    )["core_stat_target_leakage_auroc"]
    assert counterfactual.metric_value == finding.metric_value
    assert counterfactual.interpretation == finding.interpretation


def test_titanic_string_survived_with_fare_oracle_fires() -> None:
    """KC6 comp 2's family: 'Survived'-as-string + a Fare oracle fires too."""
    rows: list[dict[str, Any]] = []
    for i in range(40):
        survived = i % 2 == 0
        rows.append(
            {
                "PassengerId": i + 1,
                "Pclass": 1 + i % 3,
                "Sex": "female" if survived else "male",
                # Fare oracle: survivors pay 80..119, victims 5..44 - no overlap.
                "Fare": 80.0 + i if survived else 5.0 + i,
                "Survived": "survived" if survived else "died",
            }
        )
    profile = profile_tabular_data("titanic_string_label_probe", rows,
                                   metadata={"target_column": "Survived"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_target_leakage_auroc"]
    assert finding.metric_value["top_offender"]["feature"] == "Fare"
    assert finding.metric_value["top_offender"]["auroc"] == 1.0


def test_gmsc_numeric_01_target_behavior_is_pinned() -> None:
    """Regression pin: a numeric 0/1 target (GMSC SeriousDlqin2yrs shape)
    behaves exactly as before — int 0/1, float 0.0/1.0 and '0'/'1'-string
    labels are the SAME binary target to every screen."""
    def rows_for(label_fn) -> list[dict[str, Any]]:
        out = []
        for i in range(60):
            positive = i % 30 == 0  # 2/60 = 3.3% minority, below the 5% bar
            out.append(
                {
                    "row_id": i + 1,
                    "age": 21.0 + (i * 7 % 40),
                    "DebtRatio": 0.1 * (i % 13),
                    "SeriousDlqin2yrs": label_fn(positive),
                }
            )
        return out

    variants = [rows_for(lambda p: 1 if p else 0), rows_for(lambda p: 1.0 if p else 0.0),
                rows_for(lambda p: "1" if p else "0")]
    baselines = []
    for idx, rows in enumerate(variants):
        profile = profile_tabular_data(f"gmsc_pin_{idx}", rows,
                                       metadata={"target_column": "SeriousDlqin2yrs"})
        findings = _findings_by_id(profile, rows)
        imbalance = findings["core_stat_class_imbalance"]
        assert imbalance.metric_value["imbalanced_targets"] == [
            {"target": "SeriousDlqin2yrs", "minority_share": 0.0333, "positives": 2,
             "negatives": 58, "rows": 60}
        ]
        # No oracle planted: the AUROC critical screen stays silent for all.
        assert "core_stat_target_leakage_auroc" not in findings
        baselines.append(imbalance.metric_value)
    assert baselines[0] == baselines[1] == baselines[2]


def test_two_valued_integer_labels_outside_01_are_normalized() -> None:
    """{-1, 1} / {0, 2} / {1, 2} targets: the 0.5 class threshold read {1, 2}
    as two positive classes and silently skipped the binary screens; the
    sorted-order encoding normalizes them onto 0/1 first."""
    for fill in ({-1: 0, 1: 1}, {0: 0, 2: 1}, {1: 0, 2: 1}):
        low, high = list(fill)
        rows = [
            {"score": float(i), "lab": high if i % 30 == 0 else low} for i in range(60)
        ]
        profile = profile_tabular_data("int_label_probe", rows, metadata={"target_column": "lab"})
        findings = _findings_by_id(profile, rows)
        imbalance = findings["core_stat_class_imbalance"]
        assert imbalance.metric_value["imbalanced_targets"][0]["positives"] == 2
        assert imbalance.metric_value["imbalanced_targets"][0]["negatives"] == 58


def test_vocabulary_orientation_is_kept_as_hint_not_gate() -> None:
    """yes/no-style labels keep their semantic orientation (yes -> 1.0) even
    though 'yes' sorts AFTER 'no' — and an unknown pair falls back to sorted
    order. The _binary_target_levels map is the single deterministic rule."""
    assert _binary_target_levels("t", [{"t": "yes"}, {"t": "no"}]) == {"yes": 1.0, "no": 0.0}
    assert _binary_target_levels("t", [{"t": True}, {"t": False}]) == {True: 1.0, False: 0.0}
    # Higgs: sorted order, 'b' first -> 0, 's' -> 1.
    assert _binary_target_levels("t", [{"t": "s"}, {"t": "b"}]) == {"s": 1.0, "b": 0.0}
    # Multi-valued and single-valued columns are not binary-encoded at all.
    assert _binary_target_levels("t", [{"t": "a"}, {"t": "b"}, {"t": "c"}]) is None
    assert _binary_target_levels("t", [{"t": "a"}, {"t": "a"}]) is None
    assert _binary_target_levels("t", [{"t": None}, {"t": "a"}]) is None


def test_te_fingerprint_screen_runs_on_string_labels() -> None:
    """The in-loop TE fingerprint was part of the silenced family: a global
    per-category label-mean feature fires against a 'yes'/'no' target now."""
    rows = [
        {"grp": f"cat{i % 3}", "enc": 1.0 if i % 3 == 0 else 0.0,
         "lab": "yes" if i % 3 == 0 else "no"}
        for i in range(60)
    ]
    profile = profile_tabular_data("te_string_probe", rows, metadata={"target_column": "lab"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_target_leakage_te_fingerprint"]
    assert finding.severity == "critical"
    assert finding.metric_value["top_offender"]["feature"] == "enc"
    assert finding.metric_value["top_offender"]["encoded_from"] == "grp"
    assert finding.metric_value["top_offender"]["match_share"] == 1.0


def test_regression_target_is_not_binary_encoded() -> None:
    """A multi-valued (regression) target keeps the numeric-parse path; the
    SalePrice-style moments screens behave exactly as before (the KC1 wave-1
    target-transform recommendation still leads)."""
    rows = [
        {
            "lot_area": 8000.0 + 137.0 * (i * 7 % 900),
            "SalePrice": 90000.0 + 1200.0 * (i % 15)
            + (180000.0 if i % 10 == 7 else 0.0) + 50.0 * (i % 7),
        }
        for i in range(60)
    ]
    profile = profile_tabular_data("ames_pin_probe", rows, metadata={"target_column": "SalePrice"})
    findings = _findings_by_id(profile, rows)
    skew = findings["sota_stat_distribution_skew_and_transforms"]
    recommendation = skew.metric_value["target_transform_recommendation"]
    assert recommendation["targets"][0]["target"] == "SalePrice"
    assert recommendation["registered_action"] == "log_transform"
    # A binary screen never runs on a continuous target (KC1 pin).
    assert "core_stat_class_imbalance" not in findings


# ---------------------------------------------------------------------------
# Fix 2 — value-driven identifier tagging for high-uniqueness string columns
# ---------------------------------------------------------------------------

def _titanic_rows() -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The KC6-comp-2 measurement at fixture scale: 891 rows, of which 193 sit
    in 66 duplicate groups (39 pairs, 20 quadruples, 7 quintuples) with 16
    conflicting-label groups — duplicated rows are identical in every keyed
    column (families share Ticket/Cabin), differing ONLY in PassengerId, Name
    and (the 16 groups) Survived: the wave-2 screen's exact blind shape.

    Returns (rows, expected_counts).
    """
    rows: list[dict[str, Any]] = []
    passenger_id = 0

    def row_of(sex: str, age: float, sibsp: int, parch: int, ticket: str,
               fare: float, cabin: str, embarked: str, pclass: int, survived: int):
        nonlocal passenger_id
        passenger_id += 1
        return {
            "PassengerId": passenger_id,
            "Name": f"Doe, Mr. John {passenger_id:04d}",  # 100% unique strings
            "Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp, "Parch": parch,
            "Ticket": ticket, "Fare": fare, "Cabin": cabin, "Embarked": embarked,
            "Survived": survived,
        }

    for i in range(698):  # singleton rows: unique keyed combinations
        rows.append(row_of(
            "male" if i % 2 else "female", 20.0 + (i % 50), i % 3, i % 2,
            f"A/{i:05d}", 10.0 + (i % 90), f"C{i % 40}", "S" if i % 3 else "C",
            1 + i % 3, i % 2,
        ))
    group_sizes = [2] * 39 + [4] * 20 + [5] * 7
    assert sum(group_sizes) == 193 and len(group_sizes) == 66
    for group_index, size in enumerate(group_sizes):
        conflicting = group_index < 16
        for member in range(size):
            rows.append(row_of(
                "female", 30.0 + (group_index % 20), 1, 1,
                f"ST/{group_index:03d}", 50.0 + group_index, f"K{group_index % 30}",
                "Q", 2, (member % 2) if conflicting else (group_index % 2),
            ))
    return rows, {"groups": 66, "rows_in_groups": 193, "conflicting": 16}


def test_profiler_tags_high_uniqueness_string_columns_identifier() -> None:
    """Name (891/891 unique) now carries the identifier semantic tag alongside
    its string dtype — the KC6 'typed text with NO identifier tag' blind spot."""
    rows, _ = _titanic_rows()
    profile = profile_tabular_data("titanic_tag_probe", rows,
                                   metadata={"target_column": "Survived"})
    name = profile.get_column("Name")
    assert name.dtype in ("text", "categorical")  # a string dtype, not re-typed
    assert "identifier" in name.semantic_tags
    # Ticket (76.5% unique on the real mirror; ~77% here) and Cabin (~72% of
    # non-null) stay UNTAGGED below the 90% bar — documented non-targets.
    ticket, cabin = profile.get_column("Ticket"), profile.get_column("Cabin")
    assert "identifier" not in ticket.semantic_tags
    assert "identifier" not in cabin.semantic_tags
    # Low-cardinality strings and numeric columns stay out entirely.
    assert "identifier" not in profile.get_column("Sex").semantic_tags
    fare = profile.get_column("Fare")
    assert fare.dtype == "numeric" and "identifier" not in fare.semantic_tags


def test_numeric_high_cardinality_column_is_never_value_tagged() -> None:
    """'Numeric IDs unchanged': a 100%-unique FLOAT column without an id-ish
    name keeps the numeric dtype and takes no identifier tag (the value-driven
    branch is string-shaped only)."""
    rows = [
        {"measurement": 0.37 + 0.011 * i, "outcome": i % 2} for i in range(40)
    ]
    profile = profile_tabular_data("numeric_unique_probe", rows,
                                   metadata={"target_column": "outcome"})
    column = profile.get_column("measurement")
    assert column.dtype == "numeric"
    assert "identifier" not in column.semantic_tags


def test_titanic_duplicates_now_fire_with_the_kc6_measurement() -> None:
    """The KC6 measurement, now caught: 193 rows in 66 duplicate groups (127
    duplicate rows of 891 = 14.3%, above the 2% threshold), 16 of them with
    conflicting labels — invisible pre-fix because Name sat in the row key and
    the screen only excludes identifier-TAGGED columns."""
    rows, expected = _titanic_rows()
    profile = profile_tabular_data("titanic_dup_probe", rows,
                                   metadata={"target_column": "Survived"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_duplicate_rows"]
    assert finding.severity == "warning"
    metric = finding.metric_value
    assert metric["duplicate_rows"] == expected["rows_in_groups"] - expected["groups"] == 127
    assert metric["total_rows"] == 891
    assert metric["ratio"] == pytest.approx(127 / 891, abs=1e-4)
    assert metric["conflicting_label_groups"] == expected["conflicting"] == 16
    # The key excludes exactly the identifier-typed ID, the value-tagged Name
    # and the target.
    assert metric["key_excluded_columns"] == ["Name", "PassengerId", "Survived"]
    assert metric["key_mode"] == "identifier_excluded"
    assert f"{16} duplicate group(s) carry conflicting labels" in finding.interpretation
    assert "label noise" in finding.interpretation


def test_check_excludes_the_tagged_name_from_safe_features() -> None:
    """End-to-end through the public `check` surface: the tagged Name is (a)
    listed as an identifier, (b) blocked by the surrogate-id ignore rule and
    (c) absent from safe features — pre-fix it sat IN 'Safe features (10)'
    on the real mirror."""
    from studio.notebook import check

    rows, _ = _titanic_rows()
    report = check(rows, target="Survived", name="titanic_check_probe", sample_rows=None)
    assert "Name" in report.identifiers
    assert "Name" in report.blocked
    assert "surrogate identifiers memorize rows" in report.blocked["Name"]
    assert "Name" not in report.safe_features
    assert "PassengerId" not in report.safe_features


def test_ninety_percent_bar_keeps_free_text_and_small_n_out() -> None:
    """The 90%-of-non-null bar: a free-text-style notes column with repeated
    boilerplate (KC6: real notes are rarely near-unique) and an 85%-unique
    string column both stay untagged; below 20 values the shape is unmeasurable
    and the value-driven branch never engages."""
    repeated_notes = [
        {"note": "patient tolerating diet" if i % 3 else "no acute distress",
         "outcome": i % 2}
        for i in range(40)
    ]
    profile = profile_tabular_data("notes_probe", repeated_notes,
                                   metadata={"target_column": "outcome"})
    assert "identifier" not in profile.get_column("note").semantic_tags

    mostly_unique = [
        {"tag": f"t{i}" if i < 34 else f"t{i - 34}", "outcome": i % 2}  # 34/40 = 85%
        for i in range(40)
    ]
    profile = profile_tabular_data("mostly_unique_probe", mostly_unique,
                                   metadata={"target_column": "outcome"})
    assert "identifier" not in profile.get_column("tag").semantic_tags

    # <20 values: the value branch cannot testify, and without an id-ish NAME
    # a tiny unique string column stays a plain categorical.
    tiny = [{"who": name, "v": float(i)}
            for i, name in enumerate(["alice", "bob", "carol", "dan", "erin", "fay"])]
    profile = profile_tabular_data("tiny_unique_probe", tiny)
    who = profile.get_column("who")
    assert who.dtype == "categorical"
    assert "identifier" not in who.semantic_tags


# ---------------------------------------------------------------------------
# Fix 3 — duplicate-key stability at both extremes (KC7 §5 finding 1)
# ---------------------------------------------------------------------------

def _order_products_rows(n: int = 100) -> list[dict[str, Any]]:
    """Instacart order_products__train's shape: order_id repeated per order,
    product_id high-cardinality, add_to_cart_order a small int, reordered a
    binary target — and ZERO duplicate (order_id, product_id) pairs (asserted,
    duckDB's finding at fixture scale)."""
    rows = []
    seen: set[tuple[int, int]] = set()
    for i in range(n):
        row = {
            "order_id": i // 5,
            "product_id": 49000 + (i * 37) % 497,
            "add_to_cart_order": 1 + (i % 5),
            "reordered": i % 2,
        }
        assert (row["order_id"], row["product_id"]) not in seen
        seen.add((row["order_id"], row["product_id"]))
        rows.append(row)
    return rows


def test_order_products_shape_produces_zero_duplicate_findings() -> None:
    """KC7's 99.4%-false-duplicate storm: with both ID columns excluded, the
    key degenerated to add_to_cart_order ALONE (1 < the 2-column bar) — the
    screen must fall back to the full-row key, find no duplicates and stay
    SILENT on a table duckDB-verified duplicate-free."""
    rows = _order_products_rows()
    profile = profile_tabular_data("order_products_probe", rows,
                                   metadata={"target_column": "reordered"})
    findings = _findings_by_id(profile, rows)
    assert "core_stat_duplicate_rows" not in findings


def test_santander_shape_still_fires_with_identifier_excluded_key() -> None:
    """The other extreme, pinned: with >=2 non-ID key columns the wave-2
    identifier-excluded key stays in force and KC3 §3.5b's catches survive
    (the 60/184 replica from test_fix_wave2, compacted here for the wave-3
    stability pin: BOTH directions in one file)."""
    rows = []
    for i in range(184):
        base = i if i < 124 else i - 124
        rows.append(
            {
                "ID": i + 1,
                "var15": 23.0 + (base * 7 % 60),
                "saldo_var30": 1000.0 * ((base * 11 % 17) + 1),
                "TARGET": 1 if (base * 13 % 25) == 0 else 0,
            }
        )
    profile = profile_tabular_data("santander_wave3_probe", rows,
                                   metadata={"target_column": "TARGET"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_duplicate_rows"]
    assert finding.metric_value["duplicate_rows"] == 60
    assert finding.metric_value["key_mode"] == "identifier_excluded"
    assert finding.metric_value["key_excluded_columns"] == ["ID", "TARGET"]
    assert "row key ignores ['ID', 'TARGET']" in finding.interpretation


def test_full_row_fallback_catches_real_duplicates_and_discloses() -> None:
    """The fallback is a fallback, not an off-switch: full-row duplicates
    (same identifiers, the double-logged entry) still collide, and the finding
    carries the honest note + key_mode for the regime it ran in."""
    rows = _order_products_rows()
    for i in range(10):  # 10 exact copies: 10/110 = 9.1% > the 2% threshold
        rows.append(dict(rows[i]))
    profile = profile_tabular_data("order_products_dup_probe", rows,
                                   metadata={"target_column": "reordered"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_duplicate_rows"]
    assert finding.metric_value["duplicate_rows"] == 10
    assert finding.metric_value["key_mode"] == "full_row_fallback"
    assert finding.metric_value["key_columns"] == ["add_to_cart_order", "order_id", "product_id"]
    assert "insufficient non-ID columns for the identity key" in finding.interpretation
    assert "duplicates across the full row minus the target" in finding.interpretation


# ---------------------------------------------------------------------------
# Fix 4 — the regression target-identity datetime screen (KC7 §5 finding 2)
# ---------------------------------------------------------------------------

def _taxi_rows(n: int = 60) -> list[dict[str, Any]]:
    """The NYC Taxi shape: trip_duration == dropoff - pickup EXACTLY (seconds),
    pickups spread over days so no single datetime column correlates with the
    duration on its own."""
    rows = []
    for i in range(n):
        pickup_epoch = 1456790400 + i * 7400
        duration = 300 + (i * 53 % 2700)
        rows.append(
            {
                "id": i + 1,
                "vendor_id": i % 2,
                "pickup_datetime": _dt.fromtimestamp(pickup_epoch).strftime("%Y-%m-%d %H:%M:%S"),
                "dropoff_datetime": _dt.fromtimestamp(pickup_epoch + duration).strftime("%Y-%m-%d %H:%M:%S"),
                "trip_duration": duration,
            }
        )
    return rows


def test_taxi_dropoff_datetime_identity_leak_fires() -> None:
    rows = _taxi_rows()
    profile = profile_tabular_data("taxi_leak_probe", rows,
                                   metadata={"target_column": "trip_duration"})
    assert profile.get_column("pickup_datetime").dtype == "datetime"
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_target_identity_datetime_leak"]
    assert finding.severity == "warning"
    top = finding.metric_value["top_offender"]
    # The LATER datetime is the named suspect, not the earlier one.
    assert top["column"] == "dropoff_datetime"
    assert top["identity"] == "trip_duration ~= dropoff_datetime - pickup_datetime"
    assert top["correlation"] == -1.0  # target == -(pickup - dropoff)
    assert top["rows_evaluated"] == 60
    assert finding.affected_columns == ["trip_duration", "dropoff_datetime"]
    assert "dropoff_datetime" in finding.recommended_action
    assert "KC7" in finding.interpretation or "Taxi" in finding.interpretation


def test_datetime_leak_negative_controls_stay_silent() -> None:
    """(a) datetimes uncorrelated with the target: silent. (b) No datetime
    columns at all: the screen never runs. (c) A binary target never takes
    datetime identities (regression targets only)."""
    # (a) fixed 10-minute trips, shuffled-by-index pickups: no |r| >= 0.999.
    rows = [
        {
            "id": i + 1,
            "pickup_datetime": _dt.fromtimestamp(1456790400 + (i * 977) % 400000).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "dropoff_datetime": _dt.fromtimestamp(1456790400 + (i * 977) % 400000 + 600).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "trip_duration": 300 + (i * 53 % 2700),
        }
        for i in range(60)
    ]
    profile = profile_tabular_data("taxi_clean_probe", rows,
                                   metadata={"target_column": "trip_duration"})
    assert "core_stat_target_identity_datetime_leak" not in _findings_by_id(profile, rows)

    # (b) the same target with no datetime column: nothing to screen.
    rows_no_dt = [{"id": i + 1, "dist": float(i * 7 % 40), "trip_duration": 300 + i}
                  for i in range(60)]
    profile = profile_tabular_data("no_dt_probe", rows_no_dt,
                                   metadata={"target_column": "trip_duration"})
    assert "core_stat_target_identity_datetime_leak" not in _findings_by_id(profile, rows_no_dt)

    # (c) a binary target with datetimes: the screen is regression-only.
    rows_binary = [
        {
            "pickup_datetime": _dt.fromtimestamp(1456790400 + i * 7400).strftime("%Y-%m-%d %H:%M:%S"),
            "dropoff_datetime": _dt.fromtimestamp(1456790400 + i * 7400 + 400 + i).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "reordered": i % 2,
        }
        for i in range(60)
    ]
    profile = profile_tabular_data("binary_dt_probe", rows_binary,
                                   metadata={"target_column": "reordered"})
    assert "core_stat_target_identity_datetime_leak" not in _findings_by_id(profile, rows_binary)


def test_datetime_leak_below_row_guard_stays_silent() -> None:
    """The 30-row guard: a 24-row taxi-shaped table stays silent (guard tier as
    every other core screen)."""
    rows = _taxi_rows(24)
    profile = profile_tabular_data("taxi_small_probe", rows,
                                   metadata={"target_column": "trip_duration"})
    assert "core_stat_target_identity_datetime_leak" not in _findings_by_id(profile, rows)


# ---------------------------------------------------------------------------
# Fix 5a — entity-panel low-cardinality guard (KC7 §5 finding 4)
# ---------------------------------------------------------------------------

def test_two_value_vendor_id_gets_no_entity_advice() -> None:
    """KC7's degenerate advice: 'group by vendor_id' where vendor_id has 2
    values. The taxi probe's vendor_id repeats (15 rows per value) and
    previously cleared the >1.0 bar — now low-cardinality columns don't get
    entity advice at all."""
    rows = [{"vendor_id": f"V{i % 2}", "trip_duration": 300.0 + i, "id": i}
            for i in range(30)]
    profile = profile_tabular_data("vendor_probe", rows,
                                   metadata={"target_column": "trip_duration"})
    assert detect_entity_panel_columns(profile, rows) == []
    assert "core_stat_entity_panel_split_risk" not in _findings_by_id(profile, rows)


def test_entity_guard_boundary_four_entities_silent_five_fires() -> None:
    """The >=5-entity bar is a floor, not a cliff edge: 4 entities stay
    silent, exactly 5 entities at 6 rows each fire (the pinned hospital_id
    shape from test_swarm_core stays inside the guard)."""
    four = [{"hospital_id": f"H{i % 4}", "hr": 60.0 + i, "outcome": i % 2}
            for i in range(40)]
    profile = profile_tabular_data("four_hospitals_probe", four,
                                   metadata={"target_column": "outcome"})
    assert detect_entity_panel_columns(profile, four) == []

    five = [{"hospital_id": f"H{i % 5}", "hr": 60.0 + i, "outcome": i % 2}
            for i in range(30)]
    profile = profile_tabular_data("five_hospitals_probe", five,
                                   metadata={"target_column": "outcome"})
    records = detect_entity_panel_columns(profile, five)
    assert [rec["column"] for rec in records] == ["hospital_id"]
    assert records[0]["entities"] == 5
    assert records[0]["rows_per_entity"] == 6.0


def test_real_patient_panel_still_fires_with_guard_intact() -> None:
    """The pinned real-panel regime is untouched: 10 patients at 3.0 rows each
    fire exactly as before (both the shared rule and the finding)."""
    rows = [{"patient_id": f"P{i % 10:03d}", "hr": 60.0 + (i % 17), "readmitted_30d": i % 2}
            for i in range(30)]
    profile = profile_tabular_data("patient_panel_probe", rows,
                                   metadata={"target_column": "readmitted_30d"})
    records = detect_entity_panel_columns(profile, rows)
    assert [rec["column"] for rec in records] == ["patient_id"]
    assert records[0]["rows_per_entity"] == 3.0
    finding = _findings_by_id(profile, rows)["core_stat_entity_panel_split_risk"]
    assert finding.metric_value["primary_entity_column"] == "patient_id"
    assert finding.metric_value["min_distinct_entities_guard"] == 5
    assert finding.metric_value["min_rows_per_entity_guard"] == 1.2
    assert "split by patient_id" in finding.interpretation


def test_barely_repeated_entity_column_stays_silent() -> None:
    """The >=1.2 rows-per-entity bar: 30 rows over 25 entities (1.2 exactly,
    one repeat each) is the floor; 30 rows over 26 entities (1.15) is below
    it — near-unique columns never get panel advice."""
    floor = [{"client_id": f"C{i % 25:03d}", "v": float(i), "flag": i % 2}
             for i in range(30)]
    profile = profile_tabular_data("entity_floor_probe", floor,
                                   metadata={"target_column": "flag"})
    assert [rec["rows_per_entity"] for rec in detect_entity_panel_columns(profile, floor)] == [1.2]

    below = [{"client_id": f"C{i % 26:03d}", "v": float(i), "flag": i % 2}
             for i in range(30)]
    profile = profile_tabular_data("entity_below_probe", below,
                                   metadata={"target_column": "flag"})
    assert detect_entity_panel_columns(profile, below) == []


# ---------------------------------------------------------------------------
# Fix 5b — the pinned-target null-share screen (KC4 HHP §3.3)
# ---------------------------------------------------------------------------

def _hhp_rows(n: int = 76) -> list[dict[str, Any]]:
    """KC4's exact shape: DaysInHospital zero-inflated at 84.2% (the real
    mirror: 84.52% zeros over 76,038 members)."""
    return [
        {"member_id": i, "DaysInHospital": 0 if i < 64 else i - 60,
         "ClaimsCount": float(i % 7)}
        for i in range(n)
    ]


def test_hhp_log_transformed_target_fires_loudly() -> None:
    """KC4 §3.3's scenario end to end: the raw zero-inflated target is silent;
    the tool's own log(x) convention (non-positive cells become null) destroys
    it to 84.2% null and the VERY NEXT screen run fires CRITICAL naming the
    target and the likely cause — check stayed green pre-fix."""
    raw = _hhp_rows()
    profile = profile_tabular_data("hhp_v1_probe", raw,
                                   metadata={"target_column": "DaysInHospital"})
    assert "core_stat_target_null_share" not in _findings_by_id(profile, raw)

    transformed = [
        {
            "member_id": r["member_id"],
            "DaysInHospital": math.log(r["DaysInHospital"]) if r["DaysInHospital"] > 0 else None,
            "ClaimsCount": r["ClaimsCount"],
        }
        for r in raw
    ]
    profile = profile_tabular_data("hhp_v2_probe", transformed,
                                   metadata={"target_column": "DaysInHospital"})
    findings = _findings_by_id(profile, transformed)
    finding = findings["core_stat_target_null_share"]
    assert finding.severity == "critical"  # 84% > the 50% critical bar
    entry = finding.metric_value["targets"][0]
    assert entry == {"target": "DaysInHospital", "null_ratio": 0.8421,
                     "null_rows": 64, "total_rows": 76, "severity_tier": "critical"}
    assert finding.affected_columns == ["DaysInHospital"]
    assert "a transform or prep action may have destroyed it" in finding.interpretation
    assert "KC4" in finding.interpretation
    assert "log1p" in finding.recommended_action
    # The generic high-missingness screen fires too (it lists the target among
    # all >20%-null columns with the generic MNAR story); the target-specific
    # finding is the one that names the destruction and the cause.
    generic = findings["core_stat_missing_value_columns"]
    assert generic.severity == "warning"
    assert "DaysInHospital" in generic.affected_columns


def test_target_null_share_warning_tier_and_clean_target() -> None:
    """25% null target -> warning tier (between the 20% and 50% bars); a
    clean target stays silent; the 25-row guard keeps small fixtures quiet."""
    quarter_null = [
        {"x": float(i), "label": None if i % 4 == 0 else i % 2} for i in range(60)
    ]
    profile = profile_tabular_data("quarter_null_probe", quarter_null,
                                   metadata={"target_column": "label"})
    findings = _findings_by_id(profile, quarter_null)
    finding = findings["core_stat_target_null_share"]
    assert finding.severity == "warning"
    assert finding.metric_value["targets"][0]["null_ratio"] == pytest.approx(0.25)

    clean = [{"x": float(i), "label": i % 2} for i in range(60)]
    profile = profile_tabular_data("clean_target_probe", clean,
                                   metadata={"target_column": "label"})
    assert "core_stat_target_null_share" not in _findings_by_id(profile, clean)

    small = [{"x": float(i), "label": None if i % 2 == 0 else 1} for i in range(20)]
    profile = profile_tabular_data("small_null_probe", small,
                                   metadata={"target_column": "label"})
    assert "core_stat_target_null_share" not in _findings_by_id(profile, small)


def test_null_share_screen_targets_only_the_pinned_target() -> None:
    """A >20%-null FEATURE column alone never fires the target screen (the
    generic missingness screen owns features); only the pinned target counts."""
    rows = [{"x": None if i % 2 == 0 else float(i), "label": i % 2} for i in range(60)]
    profile = profile_tabular_data("null_feature_probe", rows,
                                   metadata={"target_column": "label"})
    findings = _findings_by_id(profile, rows)
    assert "core_stat_target_null_share" not in findings
    assert findings["core_stat_missing_value_columns"].affected_columns == ["x"]


# ---------------------------------------------------------------------------
# Determinism: the new screens replay byte-identically
# ---------------------------------------------------------------------------

def test_wave3_screens_are_deterministic() -> None:
    rows, _ = _titanic_rows()
    profile = profile_tabular_data("det_probe", rows, metadata={"target_column": "Survived"})
    first = compute_sota_statistical_findings(profile, rows)
    second = compute_sota_statistical_findings(profile, rows)
    assert first == second

    taxi = _taxi_rows()
    taxi_profile = profile_tabular_data("det_taxi_probe", taxi,
                                        metadata={"target_column": "trip_duration"})
    assert compute_sota_statistical_findings(taxi_profile, taxi) == \
        compute_sota_statistical_findings(taxi_profile, taxi)
