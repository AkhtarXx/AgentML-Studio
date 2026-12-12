"""Fix wave 4 — the four cross-agent wirings R11 prescribed (R11_FIX3_REVIEW
§4 handoffs + §6 items 1-4), each closing a gap two wave-3 agents disclosed
by mutual agreement and left open because the owning file sat on the other
side of the file-ownership wall:

1. Skew finding text — the offset clause (R11 §4.1; sota_stats owner).
   The skew screen's label said "log1p / Box-Cox" while the registered
   action was log(x): KC4 §3.3's trap verbatim. Followed literally on a
   zero-inflated target, the advice nulls every non-positive cell. The
   finding's recommended_action and target_transform_recommendation.note
   now name the log_transform action's ``offset`` parameter (offset=1 =
   log1p, preserves zeros; offset=0 for strictly-positive targets, KC1's
   SalePrice shape) so text and action can no longer disagree.
2. Target-null-share -> exit-path wiring (R11 §4.2; notebook owner).
   FIX-5 built the ``core_stat_target_null_share`` critical finding but it
   could not flip ``report.ok`` — KC4's post-log(x) 84%-null target exited
   0 on general routes. A CRITICAL finding on the pinned target now joins
   ``blocked`` (exit 2 through the unchanged CLI path); the warning tier
   and every OTHER finding keep the findings-only contract.
3. Feature.operation wiring (R11 §4.3; trainer owner). FIX-6 built
   derive.py's datetime_parts / haversine_distance / datetime_difference
   while the trainer's vocabulary still named only log_abs / difference /
   day_of_week / lag. The four new operations are thin wrappers over the
   SAME pure helpers, and the discover path can now emit
   hour_of_day / month / haversine (never abs_datetime_difference — the
   KC7 target-identity leak).
4. Chronological-split residual (R11 §6 item 4; prep_session owner).
   FIX-6's disclosed residual, confirmed by R11 on the union: the split
   suggestion still keyed on a datetime-typed CODE column (the profiler
   types 6-digit YYYYMM codes datetime). The proposal now requires the
   temporal column's samples to parse as plausible dates spanning >= 2
   distinct dates (>= 2 distinct years when the samples are
   year/period-shaped codes) — the same lint the parse_dates proposal
   applies.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime as _dt
from pathlib import Path
from typing import Any

import pytest

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings
from libs.harness_core.training_split import build_split_manifest
from studio.actions import get_action
from studio.actions.derive import haversine_km
from studio.datalake import DataLake
from studio.prep_session import PrepSession
from studio.trainer import Feature, TrainingConfig, _propose_features, _validate_features, train_baseline, verify_training_run


def _findings_by_id(profile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


# ===========================================================================
# Item 1 — the skew finding's offset clause (R11 §4.1, KC4 HHP §3.3)
# ===========================================================================


def _hhp_zero_inflated_rows(n: int = 76) -> list[dict[str, Any]]:
    """KC4 §3.3's shape: DaysInHospital zero-inflated at ~84% (the real
    mirror: 84.52% exact zeros over 76,038 members)."""
    return [
        {"claim_count": float(i % 7), "DaysInHospital": 0 if i < 64 else i - 60}
        for i in range(n)
    ]


def test_skew_finding_offset_clause_on_zero_inflated_target() -> None:
    """The KC4 trap made flesh: the finding's label said log1p while the
    registered action was log(x). On a zero-inflated target the finding text
    must now name the offset parameter and the zero-preservation caveat."""
    rows = _hhp_zero_inflated_rows()
    profile = profile_tabular_data("hhp_offset_probe", rows,
                                   metadata={"target_column": "DaysInHospital"})
    finding = _findings_by_id(profile, rows)["sota_stat_distribution_skew_and_transforms"]
    action = finding.recommended_action
    assert "offset=1" in action  # the log1p convention for zero-carrying support
    assert "log1p" in action
    assert "preserves" in action  # the zero-preservation caveat, verbatim topic
    assert "nulls every non-positive cell" in action
    assert "KC4" in action  # the citation (KC4 HHP 3.3)
    note = finding.metric_value["target_transform_recommendation"]["note"]
    assert "offset=1" in note and "offset=0" in note and "KC4" in note


def test_skew_finding_offset_clause_reads_sensibly_on_strictly_positive_target() -> None:
    """The Ames shape (KC1: SalePrice strictly positive, skew 1.88) still
    reads sensibly: the clause names offset=0 as ITS convention, and the
    wave-1 pins (registered action + target named) survive unchanged."""
    rows = [
        {
            "lot_area": 8000.0 + 137.0 * (i * 7 % 900),
            "SalePrice": 90000.0 + 1200.0 * (i % 15)
            + (180000.0 if i % 10 == 7 else 0.0) + 50.0 * (i % 7),
        }
        for i in range(60)
    ]
    profile = profile_tabular_data("ames_offset_probe", rows,
                                   metadata={"target_column": "SalePrice"})
    finding = _findings_by_id(profile, rows)["sota_stat_distribution_skew_and_transforms"]
    action = finding.recommended_action
    assert "offset=0" in action  # strictly-positive support -> plain log(x)
    assert "SalePrice" in action and "log_transform" in action  # wave-1 pins
    recommendation = finding.metric_value["target_transform_recommendation"]
    assert recommendation["registered_action"] == "log_transform"
    assert recommendation["targets"][0]["target"] == "SalePrice"
    assert recommendation["targets"][0]["skewness"] > 1.2


# ===========================================================================
# Item 2 — target-null-share -> exit-path wiring (R11 §4.2, KC4 HHP §3.3)
# ===========================================================================


def _destroyed_target_rows(n: int = 76) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """KC4's exact scenario: a zero-inflated target, then the tool's own
    log(x) convention applied to it (non-positive cells become null). The
    neutral column names keep the PHI/identifier gates out of the way so the
    null-share wiring is the ONLY mechanism under test."""
    raw = [{"x": float(i % 11), "stay_days": 0 if i < 64 else i - 60} for i in range(n)]
    transformed = [
        {"x": row["x"], "stay_days": math.log(row["stay_days"]) if row["stay_days"] > 0 else None}
        for row in raw
    ]
    return raw, transformed


def test_check_exits_two_on_critical_target_null_share(tmp_path) -> None:
    """KC4's residual end to end: a >50%-null pinned target made `check` exit
    0 on general routes; the critical tier now flips report.ok (exit 2 via
    the unchanged CLI path) with the finding leading the issues."""
    from studio import cli
    from studio.notebook import check

    _, transformed = _destroyed_target_rows()
    report = check(transformed, target="stay_days", name="kc4_null_probe")
    assert not report.ok
    # The finding LEADS the issues (critical sorts ahead of every warning).
    assert report.issues[0]["id"] == "core_stat_target_null_share"
    assert report.issues[0]["severity"] == "critical"
    # The pinned target joins `blocked`, keyed on the finding id.
    assert "stay_days" in report.blocked
    assert report.blocked["stay_days"].startswith("core_stat_target_null_share:")
    assert "log1p" in report.blocked["stay_days"]

    source = tmp_path / "kc4_null.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["x", "stay_days"])
        writer.writeheader()
        writer.writerows(transformed)
    assert cli.main(["check", "--file", str(source), "--target", "stay_days"]) == 2


def test_check_warning_tier_null_share_keeps_exit_zero(tmp_path) -> None:
    """The 20-50% band stays findings-only: a 25%-null target reports the
    warning-tier finding but `check` keeps exiting 0."""
    from studio import cli
    from studio.notebook import check

    quarter_null = [{"x": float(i), "label": None if i % 4 == 0 else i % 2} for i in range(60)]
    report = check(quarter_null, target="label", name="quarter_null_probe")
    assert report.ok
    assert not report.blocked
    assert any(
        issue["id"] == "core_stat_target_null_share" and issue["severity"] == "warning"
        for issue in report.issues
    )

    source = tmp_path / "quarter_null.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["x", "label"])
        writer.writeheader()
        writer.writerows(quarter_null)
    assert cli.main(["check", "--file", str(source), "--target", "label"]) == 0


def test_check_clean_target_and_destroyed_features_stay_silent(tmp_path) -> None:
    """A clean target fires nothing; a >20%-null FEATURE alone never touches
    the target screen or the exit code (the generic missingness screen owns
    features)."""
    from studio import cli
    from studio.notebook import check

    clean = [{"x": float(i), "label": i % 2} for i in range(60)]
    report = check(clean, target="label", name="clean_null_probe")
    assert report.ok and not report.blocked
    assert all(issue["id"] != "core_stat_target_null_share" for issue in report.issues)

    leaky_feature = [{"x": None if i % 2 == 0 else float(i), "label": i % 2} for i in range(60)]
    report = check(leaky_feature, target="label", name="null_feature_probe")
    assert report.ok and not report.blocked  # a null FEATURE is not a blocked target

    source = tmp_path / "clean_null.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["x", "label"])
        writer.writeheader()
        writer.writerows(clean)
    assert cli.main(["check", "--file", str(source), "--target", "label"]) == 0


def test_check_datetime_identity_joins_blocked_after_wave6_wiring() -> None:
    """Wave-6 re-baseline (R12 §4): the wave-3 taxi datetime-identity finding
    was findings-only — `check` reported it in issues while ok stayed True,
    blocked stayed empty and the trainer trained straight through the leak
    (R12's W3 probe measured the entire identity family unwired). Wave 6
    extends the KC1-wave-1 AUROC precedent to the whole identity family: the
    suspect datetimes now join `blocked` and flip `ok`, the finding still
    leads the issues list. On THIS 40-row fixture both datetimes carry a
    raw-value identity (53*i stays under the mod-2700 wrap for i<50, so
    trip_duration is exactly linear in both raw epochs — the screen records
    an offender per datetime); the n=80 mod-wrapped regime, where only the
    KC7 pair-difference identity (dropoff - pickup) survives, is pinned in
    the wave-6 suite. The still-findings-only contract survives for every
    finding `leakage_exclusions` does not consume (the null-share WARNING
    tier keeps its own exit-0 pin above)."""
    from studio.notebook import check

    rows = []
    for i in range(40):
        pickup_epoch = 1456790400 + i * 7400
        duration = 300 + (i * 53 % 2700)
        rows.append(
            {
                "pickup_datetime": _dt.fromtimestamp(pickup_epoch).strftime("%Y-%m-%d %H:%M:%S"),
                "dropoff_datetime": _dt.fromtimestamp(pickup_epoch + duration).strftime("%Y-%m-%d %H:%M:%S"),
                "trip_duration": duration,
            }
        )
    report = check(rows, target="trip_duration", name="taxi_identity_probe")
    assert not report.ok
    assert list(report.blocked) == ["dropoff_datetime", "pickup_datetime"]
    assert report.blocked["dropoff_datetime"].startswith("datetime identity")
    assert "KC7" in report.blocked["dropoff_datetime"]
    assert any(
        issue["id"] == "core_stat_target_identity_datetime_leak" for issue in report.issues
    )
    assert "dropoff_datetime" not in report.safe_features
    assert "pickup_datetime" not in report.safe_features


# ===========================================================================
# Item 3 — Feature.operation wiring for the derive.py vocabulary (R11 §4.3, KC7 §3)
# ===========================================================================


def _taxi_manifest_rows(n: int = 40) -> list[dict[str, Any]]:
    """KC7's NYC Taxi shape at fixture scale: pickup/dropoff datetimes,
    pickup/dropoff lat-lon pairs, the trip-duration target."""
    rows = []
    for i in range(n):
        rows.append(
            {
                "pickup_datetime": f"2011-01-{(i % 28) + 1:02d} {(i % 24):02d}:15:00",
                "dropoff_datetime": f"2011-01-{(i % 28) + 1:02d} {(i % 24):02d}:{(15 + i) % 60:02d}:00",
                "pickup_latitude": 40.70 + 0.013 * i,
                "pickup_longitude": -74.00 - 0.017 * i,
                "dropoff_latitude": 40.90 + 0.011 * i,
                "dropoff_longitude": -73.80 - 0.019 * i,
                "passenger_count": 1 + (i % 4),
                "trip_duration": 300 + 37 * i,
            }
        )
    return rows


def _run_action(action_id: str, rows: list[dict], params: dict) -> list[dict]:
    _, apply_fn, _ = get_action(action_id)
    return apply_fn(rows, params)


def _plain_manifest():
    """A minimal manifest stand-in for _propose_features probes (the
    function reads time_column/group_column/columns)."""
    from types import SimpleNamespace

    return SimpleNamespace(time_column="event_day", group_column=None,
                           columns=["event_day", "v", "y"])


def test_hour_of_day_and_month_match_datetime_parts_action() -> None:
    """Acceptance: Feature(operation='hour_of_day') over the taxi manifest's
    pickup_datetime builds exactly the columns derive.datetime_parts builds
    (the shared parse_datetime makes it the same numbers by construction)."""
    from types import SimpleNamespace

    from studio.trainer import _derive

    rows = _taxi_manifest_rows(12)
    specs = [
        Feature(name="pickup_hour", operation="hour_of_day", columns=["pickup_datetime"]),
        Feature(name="pickup_month", operation="month", columns=["pickup_datetime"]),
    ]
    out = _derive(rows, SimpleNamespace(time_column=None, group_column=None), specs)
    reference = _run_action(
        "datetime_parts", [dict(row) for row in rows],
        {"column": "pickup_datetime", "parts": ["hour", "month"]},
    )
    assert [row["pickup_hour"] for row in out] == [row["pickup_datetime_hour"] for row in reference]
    assert [row["pickup_month"] for row in out] == [row["pickup_datetime_month"] for row in reference]
    # unparseable cells null in every part, exactly like the action
    broken = [{"pickup_datetime": "not-a-date"}, {"pickup_datetime": "2011-01-01 05:00:00"}]
    out = _derive(broken, SimpleNamespace(time_column=None, group_column=None), specs)
    assert out[0]["pickup_hour"] is None and out[0]["pickup_month"] is None
    assert out[1]["pickup_hour"] == 5 and out[1]["pickup_month"] == 1


def test_haversine_and_abs_datetime_difference_match_derive_actions() -> None:
    """The other two wrappers stay byte-identical to the prep actions:
    haversine vs haversine_distance (the shared haversine_km), the absolute
    datetime difference vs datetime_difference's default seconds unit."""
    from types import SimpleNamespace

    from studio.trainer import _derive

    rows = _taxi_manifest_rows(12)
    specs = [
        Feature(name="trip_haversine_km", operation="haversine",
                columns=["dropoff_latitude", "dropoff_longitude",
                         "pickup_latitude", "pickup_longitude"]),
        Feature(name="trip_elapsed_s", operation="abs_datetime_difference",
                columns=["pickup_datetime", "dropoff_datetime"]),
    ]
    out = _derive(rows, SimpleNamespace(time_column=None, group_column=None), specs)
    reference = _run_action(
        "haversine_distance", [dict(row) for row in rows],
        {"lat_a": "dropoff_latitude", "lon_a": "dropoff_longitude",
         "lat_b": "pickup_latitude", "lon_b": "pickup_longitude", "name": "trip_haversine_km"},
    )
    assert [row["trip_haversine_km"] for row in out] == [row["trip_haversine_km"] for row in reference]
    reference = _run_action(
        "datetime_difference", [dict(row) for row in rows],
        {"column_a": "pickup_datetime", "column_b": "dropoff_datetime", "name": "trip_elapsed_s"},
    )
    assert [row["trip_elapsed_s"] for row in out] == [row["trip_elapsed_s"] for row in reference]
    # closed-form sanity on row 0 (the shared helper IS the math)
    assert out[0]["trip_haversine_km"] == pytest.approx(
        haversine_km(40.90, -73.80, 40.70, -74.00)
    )
    # a missing coordinate nulls the whole distance, like the action
    sparse = [{"dropoff_latitude": None, "dropoff_longitude": -73.8,
               "pickup_latitude": 40.7, "pickup_longitude": -74.0,
               "pickup_datetime": "2011-01-01 00:15:00",
               "dropoff_datetime": "2011-01-01 00:25:00"}]
    out = _derive(sparse, SimpleNamespace(time_column=None, group_column=None), specs)
    assert out[0]["trip_haversine_km"] is None
    assert out[0]["trip_elapsed_s"] == 600.0


def test_existing_four_operations_stay_byte_identical() -> None:
    """The wave-3 vocabulary pin, extended with lag: the four pre-existing
    operations produce exactly their pre-wave-4 values (hand-computed)."""
    from types import SimpleNamespace

    from studio.trainer import _derive

    rows = [
        {"d": "2011-01-15 05:00:00", "a": 5, "b": 2, "g": "e1", "v": 1.0},
        {"d": "2011-01-16 06:00:00", "a": 0, "b": 7, "g": "e1", "v": 3.0},
        {"d": "2011-01-17 07:00:00", "a": 9, "b": 1, "g": "e1", "v": 2.0},
    ]
    specs = [
        Feature(name="dow", operation="day_of_week", columns=["d"]),
        Feature(name="ab", operation="difference", columns=["a", "b"]),
        Feature(name="la", operation="log_abs", columns=["a"]),
        Feature(name="lag_v", operation="lag", columns=["v"]),
    ]
    manifest = SimpleNamespace(time_column="d", group_column=None)
    out = _derive(rows, manifest, specs)
    # 2011-01-15 was a Saturday (weekday()=5); 2011-01-17 a Monday (0).
    assert [row["dow"] for row in out] == [5, 6, 0]
    assert [row["ab"] for row in out] == [3.0, -7.0, 8.0]
    assert [row["la"] for row in out] == [math.log1p(5), 0.0, math.log1p(9)]
    # lag: strictly-earlier value per (no-)group — first row has no past.
    assert [row["lag_v"] for row in out] == [None, 1.0, 3.0]


def test_validate_features_arities_and_time_column_allowance() -> None:
    """The new operations validate under the same rules as the old ones:
    datetime-sourced ops may read the manifest's protected time column
    (day_of_week's long-standing allowance), haversine needs its four
    coordinate features, and arity mistakes still raise the intake error."""
    rows = _taxi_manifest_rows(12)
    manifest = build_split_manifest("taxi_w4", 1, rows, target="trip_duration",
                                    time_column="pickup_datetime")
    features = ["passenger_count", "dropoff_datetime", "pickup_latitude",
                "pickup_longitude", "dropoff_latitude", "dropoff_longitude"]
    config = TrainingConfig(
        task="regression", features=features,
        derived=[
            Feature(name="pickup_hour", operation="hour_of_day", columns=["pickup_datetime"]),
            Feature(name="pickup_month", operation="month", columns=["pickup_datetime"]),
            Feature(name="elapsed_s", operation="abs_datetime_difference",
                    columns=["pickup_datetime", "dropoff_datetime"]),
            Feature(name="trip_haversine_km", operation="haversine",
                    columns=["dropoff_latitude", "dropoff_longitude",
                             "pickup_latitude", "pickup_longitude"]),
        ],
    )
    _validate_features(manifest, config, set())  # all four shapes accepted

    for bad in (
        Feature(name="bad_arity", operation="haversine", columns=["pickup_latitude"]),  # 1 of 4
        Feature(name="bad_arity", operation="abs_datetime_difference", columns=["pickup_datetime"]),  # 1 of 2
        Feature(name="bad_source", operation="hour_of_day", columns=["trip_duration"]),  # the target
    ):
        broken = TrainingConfig(task="regression", features=features, derived=[bad])
        with pytest.raises(ValueError, match="invalid or unavailable inputs"):
            _validate_features(manifest, broken, set())


def test_propose_features_emits_the_new_vocabulary_and_never_the_difference() -> None:
    """The discover path emits hour_of_day + month from the time column and
    haversine from the lat/lon feature pairs — appended AFTER the existing
    proposals so wave-3 discovered names stay put — and abs_datetime_difference
    is deliberately absent (the KC7 target-identity leak)."""
    rows = _taxi_manifest_rows(12)
    manifest = build_split_manifest("taxi_w4", 1, rows, target="trip_duration",
                                    time_column="pickup_datetime")
    config = TrainingConfig(task="regression", features=[
        "passenger_count", "pickup_latitude", "pickup_longitude",
        "dropoff_latitude", "dropoff_longitude",
    ])
    proposals = _propose_features(rows, manifest, config)
    by_name = {feature.name: feature for feature in proposals}
    # The pre-wave-4 proposals keep their exact names and sources.
    assert by_name["discovered_log_abs_0"].operation == "log_abs"
    assert by_name["discovered_difference_2"].operation == "difference"
    assert by_name["discovered_lag_3"].operation == "lag"
    # The new vocabulary: calendar parts from the protected time column...
    assert by_name["discovered_hour_of_day_4"] == Feature(
        name="discovered_hour_of_day_4", operation="hour_of_day", columns=["pickup_datetime"])
    assert by_name["discovered_month_5"] == Feature(
        name="discovered_month_5", operation="month", columns=["pickup_datetime"])
    # ...and haversine over the two lat/lon feature pairs (sorted prefixes).
    assert by_name["discovered_haversine_6"] == Feature(
        name="discovered_haversine_6", operation="haversine",
        columns=["dropoff_latitude", "dropoff_longitude", "pickup_latitude", "pickup_longitude"])
    # abs_datetime_difference is never auto-proposed.
    assert all(feature.operation != "abs_datetime_difference" for feature in proposals)


def test_propose_features_calendar_parts_need_parseable_time_columns() -> None:
    """An integer event-day key (or a constant time column) proposes no
    calendar parts — hour_of-day on day numbers would be garbage."""
    rows = [{"event_day": i, "v": float(i), "y": i % 2} for i in range(12)]
    manifest = _plain_manifest()
    config = TrainingConfig(task="classification", features=["v"])
    proposals = _propose_features(rows, manifest, config)
    assert all(feature.operation not in ("hour_of_day", "month") for feature in proposals)
    assert any(feature.operation == "lag" for feature in proposals)  # the old path intact

    constant = [
        {"event_day": "2011-01-01 05:00:00", "v": float(i), "y": i % 2} for i in range(12)
    ]
    proposals = _propose_features(constant, manifest, config)
    assert all(feature.operation not in ("hour_of_day", "month") for feature in proposals)


def test_train_baseline_with_derived_vocabulary_replays(tmp_path) -> None:
    """End to end: a taxi-shaped manifest trains with the new derived
    features in the config and the run replays byte-identically
    (verify_training_run re-derives through the same Feature specs)."""
    rows = _taxi_manifest_rows(40)
    manifest = build_split_manifest("taxi_w4", 1, rows, target="trip_duration",
                                    time_column="pickup_datetime")
    config = TrainingConfig(
        task="regression",
        features=["passenger_count", "pickup_latitude", "pickup_longitude",
                  "dropoff_latitude", "dropoff_longitude"],
        derived=[
            Feature(name="pickup_hour", operation="hour_of_day", columns=["pickup_datetime"]),
            Feature(name="trip_haversine_km", operation="haversine",
                    columns=["dropoff_latitude", "dropoff_longitude",
                             "pickup_latitude", "pickup_longitude"]),
        ],
        budget_seconds=30,
    )
    report = train_baseline(rows, manifest, config)
    assert report["selected"]
    derived_names = {feature["name"] for feature in report["config"]["derived"]}
    assert {"pickup_hour", "trip_haversine_km"} <= derived_names
    verify_training_run(rows, manifest, report)


# ===========================================================================
# Item 4 — chronological-split suggestion lint (R11 §6 item 4, KC5 §3.4)
# ===========================================================================


def _split_suggestions(lake: DataLake, dataset: str) -> list[dict[str, Any]]:
    return [
        suggestion
        for suggestion in PrepSession(lake).suggest(dataset, limit=50)
        if suggestion.get("action_id") == "split_train_test"
    ]


def test_chronological_split_not_keyed_on_datetime_typed_code_column(tmp_path: Path) -> None:
    """FIX-6's disclosed residual, R11-confirmed: the profiler types 6-digit
    category codes datetime (dtype=role_rollup1 was 'datetime' with samples
    '117961'...), and pre-fix the split suggestion keyed the chronological
    split on them. The lint now rejects the column; with no group key either
    (mgr_id is leakage-flagged) the fixture yields no split proposal at all."""
    others = [117862, 118230, 290001, 300404]
    rows = []
    for i in range(30):
        rows.append(
            {
                "role_rollup1": 117961 if i < 20 else others[i % 4],
                "role_family": 117906 if i < 21 else others[(i + 1) % 4],
                "role_title": ["1179Q1", "2909M02", "201101", "3004Q4", "1179M12"][i % 5],
                "mgr_id": f"E{i}",
                "action": i % 2,
            }
        )
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("amz_split_probe", rows, target="action")
    profile = lake.get_profile("amz_split_probe")
    assert profile.get_column("role_rollup1").dtype == "datetime"  # the misfire reproduced
    assert _split_suggestions(lake, "amz_split_probe") == []


def test_constant_datetime_column_does_not_key_the_split(tmp_path: Path) -> None:
    """A datetime-typed column whose samples all parse to the SAME date
    carries no timeline; a chronological split on it would be arbitrary."""
    rows = [
        {"stamp": "2011-01-01 05:00:00", "v": float(i), "label": i % 2} for i in range(40)
    ]
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("constant_time_probe", rows, target="label")
    assert lake.get_profile("constant_time_probe").get_column("stamp").dtype == "datetime"
    assert _split_suggestions(lake, "constant_time_probe") == []


def test_year_like_period_codes_within_one_year_do_not_key_the_split(tmp_path: Path) -> None:
    """Year/period-shaped codes (YYYYMM-style, the shapes the profiler types
    datetime) need >= 2 distinct YEARS: codes within one year carry no real
    timeline however their samples parse. (Robust both ways: if the quirky
    strptime parses fail, the base date lint already rejects the column.)"""
    rows = [
        {"period": ["201112", "201113"][i % 2], "amount": float(i), "flag": i % 2}
        for i in range(40)
    ]
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("period_code_probe", rows, target="flag")
    assert lake.get_profile("period_code_probe").get_column("period").dtype == "datetime"
    assert _split_suggestions(lake, "period_code_probe") == []


def test_chronological_split_still_fires_on_real_temporal_columns(tmp_path: Path) -> None:
    """The gate only removes CODE-keyed proposals: a genuinely date-valued
    temporal column spanning dates still keys the chronological split."""
    rows = [
        {"event_time": f"2011-01-{(i % 28) + 1:02d} {(i % 24):02d}:15:00",
         "v": float(i), "label": i % 2}
        for i in range(40)
    ]
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("real_time_probe", rows, target="label")
    splits = _split_suggestions(lake, "real_time_probe")
    assert len(splits) == 1
    assert splits[0]["params"]["time_column"] == "event_time"
    assert "chronologically" in splits[0]["reason"]


def test_chronological_split_gates_only_the_code_column_not_the_next_candidate(tmp_path: Path) -> None:
    """A failing datetime candidate is skipped, not fatal: when a code-shaped
    datetime column precedes a real temporal column, the proposal keys on the
    real one."""
    rows = [
        {"role_code": ["201112", "201113"][i % 2],
         "event_time": f"2011-{(i % 12) + 1:02d}-{(i % 28) + 1:02d} 05:00:00",
         "v": float(i), "label": i % 2}
        for i in range(40)
    ]
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("mixed_time_probe", rows, target="label")
    profile = lake.get_profile("mixed_time_probe")
    assert profile.get_column("role_code").dtype == "datetime"
    splits = _split_suggestions(lake, "mixed_time_probe")
    assert [split["params"]["time_column"] for split in splits] == ["event_time"]
