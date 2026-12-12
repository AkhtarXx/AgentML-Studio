"""Fix wave 5 — the SCREENS batch: five measured gaps from the competition
campaign (KC9 / KC10 / KC11), each closed as a deterministic screen with a
fixture that reproduces the measured shape and a negative control:

1. The adversarial typing fix (KC10 Part 2 — the campaign's widest-impact
   finding). The lake hands ``shift.compare()`` STRING-typed rows, so every
   >100-distinct continuous column was classified identifier_like_skipped
   and the adversarial screen silently died (AUC=None, no note) on exactly
   the anonymous-float terrain (KC2/KC3-style) it exists for: all 300 DOI
   features dropped -> empty matrix, while the float-typed rows of the same
   data compute AUC 0.4736. The screen now re-parses numeric strings before
   the skip rule can blind it, and an empty matrix emits a NOTE — never
   silent. A truly-identifier column (hash digests) stays skipped WITH the
   note.
2. The numeric sum-identity screen (KC9 §"Caught vs missed"): count ==
   casual + registered held on 10,886/10,886 rows and the leak probe sealed
   0.02206 RMSLE — 15.3x "better" than the winner — with NOTHING catching
   it ("the numeric analog of KC7's datetime target-identity hole"). A
   regression target that is an exact +/-SUM of a small feature subset is
   now a CRITICAL finding; noise-added near-identities stay silent and the
   wave-3 datetime screen keeps firing.
3. Train-only column detection (KC11 §3.3 — the GENERAL Descript/Resolution
   catch, by presence and not by value): columns present in the fit
   partition but absent from the declared test partition are
   post-outcome/label-oracle candidates and get a WARNING naming them.
4. Multiclass string-target association (KC11 §3.3 — the 4th string-label
   instance): ``_binary_target_levels`` returns None for k>2 so the AUROC
   family silently skipped while Descript — a deterministic function of
   Category — was blessed into "Safe features (8)". The chosen design (the
   cheaper, deterministic branch): a string-target vs string-feature
   exact-match rate — every feature level mapping to exactly ONE target
   class over >= 30 rows with >= 3 multi-row levels is a label map.
   Independent categoricals stay silent.
5. Small-n instability flags + the skew-on-symmetric suppression (KC10 Part
   2 — DOI): 50 sealed rows, 300 features on 250 rows, and NOTHING fired
   anywhere; the skew screen also recommended transforms on exact-N(0,1)
   columns (the misfire root cause: a dispersion clause `std > 1.5*|mean|`
   that explodes as the mean approaches 0). The small-n advisory (labeled
   support < 50, any class < 20, or n_features > n_rows -> wide-tiny ->
   regularized-linear-first) is warning/insight, never blocking; the skew
   transform recommendation is gated by the skew threshold itself.
"""

from __future__ import annotations

import hashlib
import random
from datetime import datetime as _dt
from typing import Any

import pytest

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings


def _findings_by_id(profile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


# ===========================================================================
# Fix 1 — the adversarial typing fix (KC10 Part 2) in studio/shift.py
# ===========================================================================


def _compare():
    """The compare() entry point, guarded: the notebook stack (pandas/scipy)
    plus sklearn for the multivariate AUC are optional extras — only the
    tests that exercise shift.compare() require them."""
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from studio.shift import compare

    return compare


def _doi_frames(seed: int = 7, n_train: int = 200, n_test: int = 50, n_features: int = 300):
    """The Don't Overfit! II shape: anonymous ~N(0,1) float features, a
    binary target, an id column — the exact terrain where the typing bug
    killed the screen (every column > 100 distinct, handed as strings). The
    train/test split is random (the trainer's manifest split), so the id
    column does not separate the partitions by construction."""
    import numpy as np

    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    frame = pd.DataFrame({f"feat_{j + 1}": rng.normal(0.0, 1.0, n) for j in range(n_features)})
    frame["id"] = np.arange(n)
    frame["target"] = (rng.random(n) < 0.5).astype(int)
    order = rng.permutation(n)
    ref = frame.iloc[order[:n_train]].reset_index(drop=True)
    cur = frame.iloc[order[n_train:]].reset_index(drop=True)
    return ref, cur


def test_adversarial_now_computes_auc_on_numeric_string_columns() -> None:
    """The KC10 Part 2 acceptance: the DOI-shaped fixture (300 numeric-string
    columns, > 100 distinct each) gets a real adversarial AUC through the
    string path — and it reproduces the float-typed result (measured 0.4736
    on the real run) exactly, because the parse recovers the same matrix."""
    compare = _compare()
    ref, cur = _doi_frames()
    float_report = compare(ref, cur, target="target", seed=0)
    assert float_report.adversarial["auc"] is not None
    assert 0.4 <= float_report.adversarial["auc"] <= 0.6  # KC10's float-typed 0.4736 band

    string_ref, string_cur = ref.astype(str), cur.astype(str)
    string_report = compare(string_ref, string_cur, target="target", seed=0)
    # The typing bug's signature: every >100-distinct string column was
    # classified identifier-like, so all 300 features (+id) were dropped.
    assert set(string_report.schema["identifier_like_skipped"]) == {
        *(f"feat_{j + 1}" for j in range(300)), "id"
    }
    # The fix: the numeric strings are re-parsed and the screen computes the
    # SAME AUC the float-typed rows produce (float -> str round-trips).
    assert string_report.adversarial["auc"] == float_report.adversarial["auc"]
    assert not any("adversarial validation unavailable" in note for note in string_report.notes)
    assert {f["column"] for f in string_report.adversarial["top_features"]} <= set(ref.columns)


def test_adversarial_identifier_hash_column_stays_skipped_with_note() -> None:
    """A truly-identifier column (sha256 digests, one per row) is still
    skipped — but now WITH the note, so AUC=None can never again read as
    'validated, nothing found'."""
    compare = _compare()
    pd = pytest.importorskip("pandas")
    rows = 120
    ref = pd.DataFrame({"digest": [hashlib.sha256(f"ref-{i}".encode()).hexdigest() for i in range(rows)]})
    cur = pd.DataFrame({"digest": [hashlib.sha256(f"cur-{i}".encode()).hexdigest() for i in range(rows)]})
    report = compare(ref, cur, seed=0)
    assert report.schema["identifier_like_skipped"] == ["digest"]
    assert report.adversarial["auc"] is None
    assert any(
        "adversarial validation unavailable" in note and "identifier-like column(s) skipped" in note
        for note in report.notes
    ), report.notes


def test_adversarial_count_valued_columns_unaffected() -> None:
    """The Otto dodge, pinned: count-valued features (<= 100 distinct) never
    entered the identifier-skip path and the screen still computes on them —
    the fix only ADDS the recovered columns."""
    compare = _compare()
    import numpy as np

    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(3)
    n = 400
    frame = pd.DataFrame({f"cnt_{j}": rng.integers(0, 50, n) for j in range(8)})
    frame["target"] = (rng.random(n) < 0.4).astype(int)
    ref, cur = frame.iloc[:300], frame.iloc[300:]
    report = compare(ref, cur, target="target", seed=0)
    assert report.schema["identifier_like_skipped"] == []
    assert report.adversarial["auc"] is not None


# ===========================================================================
# Fix 2 — the numeric sum/difference-identity screen (KC9)
# ===========================================================================


def _bike_rows(n: int = 40, seed: int = 11) -> list[dict[str, Any]]:
    """The KC9 shape at fixture scale: casual + registered == count EXACTLY on
    every row (10,886/10,886 on the real mirror), plus ordinary TS features."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n):
        casual = rng.randint(1, 60)
        registered = rng.randint(10, 200)
        rows.append({
            "datetime": f"2011-03-{(i % 28) + 1:02d} {i % 24:02d}:00:00",
            "season": (i % 4) + 1,
            "holiday": i % 11 == 0,
            "weather": (i % 3) + 1,
            "temp": round(0.1 * (i % 30) + 5.0, 1),
            "humidity": (i * 7) % 90,
            "windspeed": (i * 3) % 40,
            "casual": casual,
            "registered": registered,
            "count": casual + registered,  # the exact sum identity
        })
    return rows


def test_sum_identity_fires_critical_naming_the_columns() -> None:
    rows = _bike_rows()
    profile = profile_tabular_data("bike_sum_probe", rows, metadata={"target_column": "count"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_target_identity_sum_leak"]
    assert finding.severity == "critical"
    offender = finding.metric_value["top_offender"]
    assert offender["target"] == "count"
    # the members lead in measured |r| order (KC9: registered alone r=0.971,
    # the higher-variance summand) — both orderings are the same identity
    assert offender["identity"] in {"count = casual + registered", "count = registered + casual"}
    assert set(offender["columns"]) == {"casual", "registered"}
    assert offender["signs"] == ["+", "+"]
    assert offender["rows_evaluated"] == len(rows)
    assert "KC9" in finding.interpretation and "10,886" in finding.interpretation
    assert "casual" in finding.affected_columns and "registered" in finding.affected_columns


def test_sum_identity_difference_shape_also_fires() -> None:
    rows = [
        {"credit": float(50 + (i * 13) % 90), "debit": float(20 + (i * 7) % 60), "net": 0.0}
        for i in range(36)
    ]
    for row in rows:
        row["net"] = row["credit"] - row["debit"]  # the exact difference identity
    profile = profile_tabular_data("net_diff_probe", rows, metadata={"target_column": "net"})
    findings = _findings_by_id(profile, rows)
    offender = findings["core_stat_target_identity_sum_leak"].metric_value["top_offender"]
    assert offender["identity"] == "net = credit - debit"
    assert offender["signs"] == ["+", "-"]


def test_sum_identity_with_noise_stays_silent() -> None:
    """A near-identity (noise added) is NOT an exact identity: the 1e-9
    tolerance keeps the screen silent so the exact-only contract holds."""
    rng = random.Random(5)
    rows = []
    for _ in range(40):
        casual, registered = rng.randint(1, 60), rng.randint(10, 200)
        rows.append({
            "casual": casual,
            "registered": registered,
            "count": casual + registered + rng.randint(1, 3),  # noise: no exact identity
        })
    profile = profile_tabular_data("bike_noise_probe", rows, metadata={"target_column": "count"})
    assert "core_stat_target_identity_sum_leak" not in _findings_by_id(profile, rows)


def test_sum_identity_screen_does_not_shadow_the_datetime_screen() -> None:
    """The wave-3 datetime target-identity screen still fires on its own
    shape (KC7's taxi hole) — the sum screen is an addition, not a
    replacement."""
    rows = []
    for i in range(40):
        pickup_epoch = 1456790400 + i * 7400
        duration = 300 + (i * 53 % 2700)
        rows.append({
            "pickup_datetime": _dt.fromtimestamp(pickup_epoch).strftime("%Y-%m-%d %H:%M:%S"),
            "dropoff_datetime": _dt.fromtimestamp(pickup_epoch + duration).strftime("%Y-%m-%d %H:%M:%S"),
            "trip_duration": duration,
        })
    profile = profile_tabular_data("taxi_sum_probe", rows, metadata={"target_column": "trip_duration"})
    assert "core_stat_target_identity_datetime_leak" in _findings_by_id(profile, rows)


def test_sum_identity_screen_is_deterministic() -> None:
    rows = _bike_rows()
    profile = profile_tabular_data("bike_det_probe", rows, metadata={"target_column": "count"})
    first = compute_sota_statistical_findings(profile, rows)
    second = compute_sota_statistical_findings(profile, rows)
    assert first == second


# ===========================================================================
# Fix 3 — train-only column detection (KC11 §3.3, the general catch)
# ===========================================================================


def _sf_crime_rows(n: int = 60, seed: int = 21) -> list[dict[str, Any]]:
    """The SF Crime shape at fixture scale: a k>2 string target (Category), a
    deterministic label oracle (Descript — each Descript belongs to exactly
    ONE category, as on the real mirror), a post-outcome column (Resolution),
    and genuinely independent categoricals (PdDistrict, DayOfWeek)."""
    rng = random.Random(seed)
    categories = ["WARRANTS", "ASSAULT", "DRUG/NARCOTIC", "LARCENY/THEFT", "TRESPASS"]
    districts = ["SOUTHERN", "MISSION", "NORTHERN", "BAYVIEW", "TENDERLOIN"]
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        category = categories[i % len(categories)]
        rows.append({
            "Dates": f"2014-0{(i % 3) + 1}-15 12:00:00",
            "Category": category,
            "Descript": f"{category} - VARIANT {i % 3}",  # deterministic function of Category
            "DayOfWeek": weekdays[i % 7],
            "PdDistrict": districts[rng.randrange(5)],
            "Resolution": "NONE" if i % 4 else "ARREST, BOOKED",  # post-outcome
            "Address": f"{(i * 13) % 900} Block of ST",
            "X": round(-122.4 + 0.003 * i, 4),   # unique per row: excluded by the key guard
            "Y": round(37.7 + 0.0021 * i, 4),    # unique per row: excluded by the key guard
        })
    return rows


_SF_TEST_COLUMNS = ["Dates", "DayOfWeek", "PdDistrict", "Address", "X", "Y"]


def test_train_only_columns_fire_by_presence_naming_descript_and_resolution() -> None:
    """The GENERAL catch: Descript/Resolution exist in the fit partition and
    are absent from the declared test partition — caught by PRESENCE, not by
    value, exactly the dimension no screen compared on the 878k mirror."""
    rows = _sf_crime_rows()
    profile = profile_tabular_data(
        "sfcrime_train_only_probe", rows,
        metadata={"target_column": "Category", "test_partition_columns": _SF_TEST_COLUMNS},
    )
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_train_only_columns"]
    assert finding.severity == "warning"
    assert finding.affected_columns == ["Descript", "Resolution"]
    assert finding.metric_value["train_only_columns"] == ["Descript", "Resolution"]
    # the spec's wording is the finding's core sentence
    assert "post-outcome/label-oracle candidate" in finding.interpretation
    assert "absent at prediction time by design" in finding.interpretation
    assert "KC11" in finding.interpretation
    # the target's own absence from test is by design — reported, not flagged
    assert finding.metric_value["targets_absent_from_test"] == ["Category"]


def test_train_only_columns_silent_when_every_feature_is_declared_in_test() -> None:
    """Columns present in both partitions -> silent: the target's absence is
    by design (labels never ship in the test partition)."""
    rows = _sf_crime_rows()
    declared = [*rows[0].keys()]
    declared.remove("Category")
    profile = profile_tabular_data(
        "sfcrime_complete_probe", rows,
        metadata={"target_column": "Category", "test_partition_columns": declared},
    )
    assert "core_stat_train_only_columns" not in _findings_by_id(profile, rows)


# ===========================================================================
# Fix 4 — multiclass string-target association (KC11 §3.3, 4th string-label)
# ===========================================================================


def test_descript_shaped_label_map_fires_as_leakage_suspect() -> None:
    """The 4th string-label instance, closed: Descript is a deterministic
    function of the k>2 Category target, and the AUROC family silently
    skipped it (_binary_target_levels is None for k>2)."""
    rows = _sf_crime_rows()
    profile = profile_tabular_data("sfcrime_label_map_probe", rows,
                                   metadata={"target_column": "Category"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_target_leakage_multiclass_label_map"]
    assert finding.severity == "critical"
    offender = finding.metric_value["top_offender"]
    assert offender["feature"] == "Descript"
    assert offender["target"] == "Category"
    assert offender["classes"] == 5
    assert offender["match_share"] == 1.0
    assert offender["direction"].startswith("every feature level maps to exactly one target class")
    assert "KC11" in finding.interpretation
    assert "_binary_target_levels" in finding.interpretation
    assert "Descript" in finding.affected_columns


def test_independent_categorical_features_stay_silent_on_label_map() -> None:
    """PdDistrict / DayOfWeek / Address are independent of Category: no
    level map, no finding. Address (near-unique text) is excluded by the
    one-level-per-row guard; the categoricals carry impure levels."""
    rows = _sf_crime_rows()
    for i, row in enumerate(rows):  # scrub the oracle: Descript independent of Category
        row["Descript"] = f"NOTE {(i * 7) % 9}"  # 9 levels, ~7 rows each, impure by construction
    profile = profile_tabular_data("sfcrime_independent_probe", rows,
                                   metadata={"target_column": "Category"})
    assert "core_stat_target_leakage_multiclass_label_map" not in _findings_by_id(profile, rows)


def test_binary_string_target_stays_with_the_auroc_family() -> None:
    """k=2 is the AUROC family's regime (the wave-3 KC6 fix): the multiclass
    label-map screen must not duplicate it."""
    rng = random.Random(2)
    rows = [
        {"grade": rng.choice(["pass", "fail"]), "kind": rng.choice(["a", "b", "c"])}
        for _ in range(40)
    ]
    profile = profile_tabular_data("binary_label_map_probe", rows, metadata={"target_column": "grade"})
    findings = _findings_by_id(profile, rows)
    assert "core_stat_target_leakage_multiclass_label_map" not in findings


def test_prep_suggest_proposes_dropping_the_wave5_leak_columns(tmp_path) -> None:
    """The suggest-gating wiring: the wave-5 leak findings feed the SAME
    drop_leakage_columns proposal the AUROC screen does, each reason citing
    its finding — the end-to-end answer to KC11's 'blessed as Safe features'
    complaint: Descript now carries a drop proposal, and the Bike sum-identity
    members too."""
    from studio.datalake import DataLake
    from studio.prep_session import PrepSession

    lake = DataLake(root=tmp_path / "wave5_suggest_lake")
    lake.register_rows("sfcrime_suggest", _sf_crime_rows(), target="Category")
    suggestions = PrepSession(lake).suggest("sfcrime_suggest")
    leakage = next(s for s in suggestions if s["action_id"] == "drop_leakage_columns")
    assert "Descript" in leakage["params"]["columns"]
    assert "core_stat_target_leakage_multiclass_label_map" in leakage["reason"]
    assert "KC11" in leakage["reason"]

    lake.register_rows("bike_suggest", _bike_rows(), target="count")
    suggestions = PrepSession(lake).suggest("bike_suggest")
    leakage = next(s for s in suggestions if s["action_id"] == "drop_leakage_columns")
    assert {"casual", "registered"} <= set(leakage["params"]["columns"])
    assert "core_stat_target_identity_sum_leak" in leakage["reason"]
    assert "KC9" in leakage["reason"]


# ===========================================================================
# Fix 5 — small-n instability flags + the skew-on-symmetric suppression
# ===========================================================================


def _doi_small_rows(n: int = 60, n_features: int = 70, seed: int = 13) -> list[dict[str, Any]]:
    """The KC10 Part 2 DOI shape at fixture scale: exact-N(0,1) anonymous
    float features (the data the skew screen misfired on), an id column, a
    binary target — and n_features > n_rows (wide-tiny)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n):
        row: dict[str, Any] = {"id": i}
        for j in range(n_features):
            row[f"feat_{j + 1}"] = rng.gauss(0.0, 1.0)
        row["target"] = i % 2
        rows.append(row)
    return rows


def test_doi_small_n_advisory_fires_and_skew_misfire_does_not() -> None:
    """The KC10 DOI acceptance, one fixture: the small-n advisory fires on
    the wide-tiny shape (n_features > n_rows -> regularized-linear-first)
    while the skew screen no longer recommends transforms on the exact-N(0,1)
    columns (the misfire root cause: the dispersion clause fired on any
    tiny-positive-mean column)."""
    rows = _doi_small_rows()
    profile = profile_tabular_data("doi_small_probe", rows, metadata={"target_column": "target"})
    findings = _findings_by_id(profile, rows)

    small_n = findings["core_stat_small_n_instability"]
    assert small_n.severity == "warning"  # advisory, never blocking
    assert small_n.metric_value["tiers"] == ["wide_tiny"]
    assert small_n.metric_value["features"] > small_n.metric_value["labeled_rows"]
    assert "regularized-linear-first" in small_n.recommended_action
    assert "KC10" in small_n.interpretation

    # The skew misfire is dead: exact-N(0,1) columns get NO transform
    # recommendation (all |skew| < 1.2 — the already-symmetric threshold).
    skew = findings["sota_stat_distribution_skew_and_transforms"]
    assert skew.metric_value["transform_recommended_columns"] == []
    assert skew.severity == "insight"  # no candidates -> insight, not warning
    # the moments are still profiled (col_stats unchanged by the gate)
    assert len(skew.metric_value["summary_moments"]) == 5


def test_small_n_tiny_support_and_tiny_class_tiers() -> None:
    """The other two tiers: labeled support < 50 rows (the check-path analog
    of a <50-row sealed holdout) and any class < 20 rows."""
    tiny = [
        {"x": float(i), "label": i % 2} for i in range(40)  # 40 labeled rows
    ]
    profile = profile_tabular_data("tiny_support_probe", tiny, metadata={"target_column": "label"})
    finding = _findings_by_id(profile, tiny)["core_stat_small_n_instability"]
    assert "labeled_support" in finding.metric_value["tiers"]
    assert finding.severity == "warning"  # the structural tier is warning

    skewed_class = [
        {"x": float(i), "label": 1 if i < 10 else 0} for i in range(60)  # 10-row minority
    ]
    profile = profile_tabular_data("tiny_class_probe", skewed_class, metadata={"target_column": "label"})
    finding = _findings_by_id(profile, skewed_class)["core_stat_small_n_instability"]
    assert finding.metric_value["tiers"] == ["tiny_class"]
    assert finding.severity == "insight"  # the class-only tier is insight
    assert finding.metric_value["class_detail"]["smallest_class_rows"] == 10


def test_small_n_screen_honors_the_fixture_guard_tier() -> None:
    """The file's guard convention, pinned: below 25 rows the SOTA/swarm
    benchmark fixtures never trigger these screens — the router test's 4-row
    shape must keep its exact finding set (the advisory is for real small-n
    data like DOI's 250 rows, not 4-row unit fixtures)."""
    rows = [
        {"x": float(i), "label": 0 if i < 3 else 1} for i in range(4)
    ]
    profile = profile_tabular_data("guard_tier_probe", rows, metadata={"target_column": "label"})
    assert "core_stat_small_n_instability" not in _findings_by_id(profile, rows)


def test_skew_transform_still_recommended_on_genuinely_skewed_targets() -> None:
    """The Ames/GMSC pins survive the symmetric gate: a genuinely right-
    skewed monetary target (KC1: SalePrice skew 2.63 on this shape) still
    leads the transform recommendation — the gate removed only the
    symmetric-column misfires."""
    rows = [
        {
            "lot_area": 8000.0 + 137.0 * (i * 7 % 900) + 0.5,
            "overall_qual": float(i % 10 + 1),
            "SalePrice": 90000.0 + 1200.0 * (i % 15)
            + (180000.0 if i % 10 == 7 else 0.0) + 50.0 * (i % 7),
        }
        for i in range(60)
    ]
    profile = profile_tabular_data("ames_gate_probe", rows, metadata={"target_column": "SalePrice"})
    findings = _findings_by_id(profile, rows)
    skew = findings["sota_stat_distribution_skew_and_transforms"]
    assert skew.severity == "warning"
    assert skew.metric_value["transform_recommended_columns"][0].startswith("SalePrice")
    recommendation = skew.metric_value["target_transform_recommendation"]
    assert recommendation["registered_action"] == "log_transform"
    assert recommendation["targets"][0]["target"] == "SalePrice"
    assert recommendation["targets"][0]["skewness"] > 1.2
    # a 60-row Ames shape with a numeric regression target is NOT small-n:
    # support >= 50, no wide-tiny ratio, and classes do not apply
    assert "core_stat_small_n_instability" not in findings


def test_zero_inflated_target_keeps_its_transform_recommendation() -> None:
    """The KC4 HHP pin: the zero-inflated count target (84.52% exact zeros on
    the real mirror) keeps its skew-driven transform recommendation through
    the wave-5 gate."""
    rows = [
        {"claim_count": float(i % 7), "DaysInHospital": 0 if i < 64 else i - 60}
        for i in range(76)
    ]
    profile = profile_tabular_data("hhp_gate_probe", rows, metadata={"target_column": "DaysInHospital"})
    skew = _findings_by_id(profile, rows)["sota_stat_distribution_skew_and_transforms"]
    recommendation = skew.metric_value["target_transform_recommendation"]
    assert recommendation["targets"][0]["target"] == "DaysInHospital"
    assert recommendation["targets"][0]["skewness"] > 1.2
    assert "offset=1" in skew.recommended_action  # the wave-4 clause survives
