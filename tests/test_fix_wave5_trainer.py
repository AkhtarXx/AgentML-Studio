"""Fix wave 5 — the TRAINER batch: six cross-cutting fixes, each priced by a
real competition measurement (docs/research/2026-practitioner-research/
kaggle-reality-check/).

1. ``max_delta_step=0.9`` joins the multiclass LightGBM objective (KC11
   §3.5, the divergence ladder): on the 878k-row 39-class SF-Crime mirror
   the trainer's own LightGBM DIVERGED — train loss rose 2.73 -> 3.75 ->
   13.34 over 120 rounds, inner logloss 13.72 vs the class prior's 2.66,
   so the governed pool shipped the prior at sealed 2.68190 (83.5% of the
   captured leaderboard beat it). The top-ranker kernel's own one config
   line converts the same fit to inner 2.484 / sealed 2.43354 = top-19%:
   "the floor is exactly one max_delta_step away from knee-deep water."
2. The multiclass divergence warning (KC11: "13.72-vs-2.66 shipped
   silently" — no multiclass calibration guard): a multiclass candidate
   whose inner logloss loses to the class-prior constant is named, with
   the prior comparison and the max_delta_step remedy. Never a block.
3. The default-config prior-ship warning (KC10 Part 1, missed #1):
   boosting unset on the 9-class Otto mirror left naive the only working
   candidate and 1.95464 shipped with ZERO warnings after 110.6s of
   pre-work — "the starvation-pattern trap". A k>2 run whose pool
   degenerates to the prior now says so.
4. config.derived + multiclass crash fix (KC11 §3.5: IndexError
   trainer.py:1542→587 — the binary gradient-descent logistic fitted on
   39-class labels and its 1-D sigmoid predictions hit the (n, k)
   multiclass scorer): the linear-family candidates report
   unavailable_multiclass and the derived specs route through the k>2
   learner that can carry them (the boosted candidate).
5. The rare-class policy (KC11 §3.5: the 6-row TREA class killed EVERY
   temporal split through KC5's old "classification requires two training
   classes and no unseen evaluation label" gate): ``rare_class_action``
   keeps "fail" (the hard gate, byte-identical default) and adds
   "exclude" (drop classes under ``rare_class_min_rows``=10 rows from
   fitting and test scoring, disclosed) and "merge" (an __OTHER__ bucket
   first; a bucket still under the threshold is itself excluded — a
   6-row bucket is exactly the 6-row TREA problem again).
6. The ``year`` calendar part (KC9 §gap 1: "the single biggest feature
   gap — −0.039 RMSLE, 41% of the gap; the non-stationarity finding
   reports the +64.8% shift but the vocabulary can't express it"): both
   sides of the shared vocabulary — derive.py's datetime_parts and the
   trainer's Feature.operation + discover path. The discover proposal
   requires the data to span two or more calendar years, sampled across
   the partition (chronological data hides the year change from the
   first-five-distinct sample).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.actions import get_action
from studio.trainer import (
    Feature,
    TrainingConfig,
    _boosting_params,
    _fit_boosting,
    _fit_encoder,
    _inner_split,
    _matrix,
    _multiclass_scores,
    _partition_predictions,
    _propose_features,
    _target,
    scores,
    train_baseline,
    verify_training_run,
)


def _run_action(action_id: str, rows: list[dict], params: dict) -> list[dict]:
    _, apply_fn, _ = get_action(action_id)
    return apply_fn(rows, params)


# ---------------------------------------------------------------------------
# The SF-Crime-shaped fixture: 39 classes with the real category-size
# profile (scaled; TREA=6 at the tail), tight class-conditional coordinate
# clusters plus per-class hour centers — the geometry that reproduces the
# KC11 divergence at fixture scale.
# ---------------------------------------------------------------------------

#: The real SF-Crime category sizes (Kaggle train, sorted descending; the
#: 6-row TREA class closes the list — KC11 §3.5's rare-class killer).
_SF_CATEGORY_SIZES = [174900, 100616, 83121, 74886, 63033, 46314, 37169, 26331, 23816,
                      19553, 17215, 15171, 11627, 9680, 8265, 7029, 6146, 4317, 3537,
                      3346, 2906, 2774, 2674, 2232, 1850, 1585, 1360, 949, 815, 687,
                      452, 317, 236, 194, 53, 39, 23, 12, 6]


def _sf_crime_rows(scale: float, seed: int, signal: float, noise: float,
                   rare_floor: int = 8) -> list[dict[str, Any]]:
    """A 39-class SF-Crime-shaped fixture at ``scale`` (sizes floored at
    ``rare_floor`` so every class survives the random split deterministically).

    ``signal``/``noise`` tune the class-conditional coordinate clusters:
    tight clusters (signal 3.0 / noise 0.4) give the boosted candidate
    rare-dominated leaves that mix in contaminant rows — the hessian
    collapse that KC11 measured as a RISING train loss (2.73 -> 13.34)
    without the stability clamp; weak signal (0.15) gives the stabilized
    candidate that still loses to its own prior (KC11's v2 route: lightgbm
    inner 7.94 > naive -> the prior ships).
    """
    rng = np.random.default_rng(seed)
    sizes = [max(rare_floor, int(size * scale)) for size in _SF_CATEGORY_SIZES]
    centers = rng.normal(0, 1, size=(len(sizes), 2)) * signal
    hour_centers = rng.integers(0, 24, size=len(sizes))
    rows = []
    for class_index, count in enumerate(sizes):
        for _ in range(count):
            x, y = rng.normal(centers[class_index], noise)
            hour = int((hour_centers[class_index] + rng.normal(0, 4)) % 24)
            rows.append({
                "DayOfWeek": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][int(rng.integers(0, 7))],
                "PdDistrict": f"Pd{int(rng.integers(0, 10))}",
                "X": round(37.77 + x, 6),
                "Y": round(-122.4 + y, 6),
                "hour": hour,
                "Category": f"Class_{class_index:02d}",
            })
    rng.shuffle(rows)
    return rows


def _otto_rows(n: int, seed: int) -> list[dict[str, Any]]:
    """The 9-class Otto-shaped fixture from the wave-3 suite (KC10's target)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1.4, size=(9, 6))
    scales = rng.uniform(0.5, 1.1, size=9)
    labels = rng.integers(0, 9, size=n)
    rows = []
    for k in labels:
        feats = rng.normal(centers[k], scales[k])
        row = {f"feat_{j + 1}": round(float(v), 3) for j, v in enumerate(feats)}
        row["target"] = f"Class_{k + 1}"
        rows.append(row)
    return rows


# ===========================================================================
# Fix 1 — max_delta_step 0.9 as the multiclass LightGBM default (KC11 §3.5)
# ===========================================================================


def test_multiclass_boosting_params_carry_max_delta_step_others_pinned() -> None:
    """The k>2 objective gains exactly one parameter; binary, regression L1/L2
    and tweedie keep their byte-identical parameter sets (the wave-1/3 pins
    on every other objective)."""
    classification = TrainingConfig(task="classification", features=["x"])
    assert _boosting_params(classification, ["a", "b", "c"]) == {
        "objective": "multiclass", "num_class": 3, "max_delta_step": 0.9,
    }
    # The binary path is byte-identical: no new key anywhere near it.
    assert _boosting_params(classification, ["a", "b"]) == {"objective": "binary"}
    regression = TrainingConfig(task="regression", features=["x"])
    assert _boosting_params(regression, None) == {"objective": "regression_l1"}
    assert _boosting_params(
        TrainingConfig(task="regression", features=["x"], boosting_objective="regression"), None
    ) == {"objective": "regression"}
    assert _boosting_params(
        TrainingConfig(task="regression", features=["x"], boosting_objective="tweedie"), None
    ) == {"objective": "tweedie", "variance_power": 1.5}


def test_sf_crime_shaped_divergence_old_config_vs_new_default() -> None:
    """The KC11 pathology made measurable: on the same matrix, the same seed
    and the same 120 rounds, the pre-fix objective config (multiclass softmax
    with NO max_delta_step — the old default) diverges to an inner logloss
    far WORSE than the class prior, while the new default converges far below
    it. KC11's ladder on the real 878k mirror: 1r 2.7374 -> 40r 3.7477 ->
    120r 13.72 inner; +max_delta_step 0.9: 2.4840."""
    pytest.importorskip("lightgbm")
    rows = _sf_crime_rows(scale=0.015, seed=3, signal=3.0, noise=0.4)
    manifest = build_split_manifest("sf_wave5_divergence", 1, rows, target="Category")
    config = TrainingConfig(task="classification",
                            features=["DayOfWeek", "PdDistrict", "X", "Y", "hour"],
                            boosting=True, budget_seconds=900)
    train = [rows[index] for index in manifest.train_indices]
    inner, fit, validation = _inner_split(train, manifest)
    y_fit, labels = _target(fit, manifest.target, "classification")
    y_valid, _ = _target(validation, manifest.target, "classification", labels)
    assert len(labels) == 39  # the SF-Crime class count survives the split
    state = _fit_encoder(fit, config.features, config.sentinels)
    matrix = _matrix(fit, state, config.sentinels)
    prior = np.bincount(y_fit, minlength=len(labels)) / len(y_fit)
    naive_inner = scores(y_valid, np.tile(prior, (len(y_valid), 1)), "multiclass")["logloss"]

    # The OLD default: multiclass softmax without the stability clamp.
    old = _fit_boosting(matrix, y_fit, "classification", seed=manifest.seed,
                        deadline=float("inf"), objective="multiclass", num_class=len(labels))
    old_inner = _multiclass_scores(
        y_valid, _partition_predictions(validation, fit, manifest, config, [], old, state))["logloss"]
    # ...diverges: the old config's inner logloss is an order of magnitude
    # WORSE than the class prior (KC11: 13.72 vs 2.66 on the real mirror).
    assert old_inner > naive_inner * 4

    # The NEW default: one max_delta_step away from knee-deep water.
    new = _fit_boosting(matrix, y_fit, "classification", seed=manifest.seed,
                        deadline=float("inf"), **_boosting_params(config, labels))
    new_inner = _multiclass_scores(
        y_valid, _partition_predictions(validation, fit, manifest, config, [], new, state))["logloss"]
    assert new_inner < naive_inner  # converges below the prior (KC11: 2.4840)


def test_sf_crime_multiclass_run_selects_lightgbm_and_replays() -> None:
    """End to end on the divergence fixture: with the new default the pool no
    longer ships the prior — lightgbm is selected, its inner logloss beats
    the class prior, the run carries ZERO warnings (the healthy-multiclass
    contract for fixes 2 and 3), and the replay reproduces the artifact."""
    pytest.importorskip("lightgbm")
    rows = _sf_crime_rows(scale=0.015, seed=3, signal=3.0, noise=0.4)
    manifest = build_split_manifest("sf_wave5_divergence", 1, rows, target="Category")
    config = TrainingConfig(task="classification",
                            features=["DayOfWeek", "PdDistrict", "X", "Y", "hour"],
                            boosting=True, budget_seconds=900)
    report = train_baseline(rows, manifest, config)
    entries = {entry["candidate"]: entry for entry in report["validation"]}
    assert entries["lightgbm"]["status"] == "completed"
    assert report["selected"] == "lightgbm"
    # KC11's headline inversion: pre-fix this fixture's lightgbm lost to the
    # prior (inner 13.72 vs 2.66) and the pool shipped the prior; now the
    # boosted candidate beats it and IS the shipped model.
    assert entries["lightgbm"]["scores"]["logloss"] < entries["naive"]["scores"]["logloss"]
    assert report["test"]["scores"]["logloss"] < entries["naive"]["scores"]["logloss"]
    # A healthy multiclass run: no divergence warning (fix 2), no
    # degeneration warning (fix 3), nothing else either.
    assert report["warnings"] == []
    # Byte-identical replay through the new max_delta_step objective.
    verify_training_run(rows, manifest, report)


# ===========================================================================
# Fix 2 — the multiclass divergence/stability warning (KC11 "shipped silently")
# ===========================================================================


def test_multiclass_divergence_warning_fires_on_prior_losing_candidate() -> None:
    """The KC11 v2 shape: a COMPLETED multiclass candidate whose inner logloss
    is worse than the class-prior constant — lightgbm inner 7.94 > naive on the
    real route, shipped silently at 2.68190. The warning names the candidate,
    the prior comparison and the max_delta_step remedy; the run is never
    blocked (the prior legitimately ships), and because the candidate COMPLETED
    the fix-3 degeneration warning stays silent."""
    pytest.importorskip("lightgbm")
    rows = _sf_crime_rows(scale=0.004, seed=3, signal=0.15, noise=1.0)
    manifest = build_split_manifest("sf_wave5_divergence_warning", 1, rows, target="Category")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["DayOfWeek", "PdDistrict", "X", "Y", "hour"],
        boosting=True, budget_seconds=900))
    entries = {entry["candidate"]: entry for entry in report["validation"]}
    assert entries["lightgbm"]["status"] == "completed"
    lightgbm_inner = entries["lightgbm"]["scores"]["logloss"]
    naive_inner = entries["naive"]["scores"]["logloss"]
    assert lightgbm_inner > naive_inner  # the candidate loses to its own prior
    assert report["selected"] == "naive"  # the pool refuses it; never blocked
    divergence = [w for w in report["warnings"] if "diverged" in w]
    assert len(divergence) == 1
    text = divergence[0]
    assert "'lightgbm'" in text  # names the candidate
    assert f"{lightgbm_inner:.5f}" in text and f"{naive_inner:.5f}" in text  # the comparison
    assert "max_delta_step" in text  # the remedy
    assert "KC11" in text
    # The pool did NOT degenerate (lightgbm completed) — fix 3 stays silent.
    assert not any("degenerated to the class prior" in w for w in report["warnings"])
    verify_training_run(rows, manifest, report)


def test_healthy_multiclass_runs_emit_no_divergence_or_degeneration_warning() -> None:
    """The negative acceptance: Otto-shaped 9-class data where lightgbm beats
    its prior comfortably emits neither of the two new warnings."""
    pytest.importorskip("lightgbm")
    rows = _otto_rows(1200, seed=11)
    manifest = build_split_manifest("otto_wave5_healthy", 1, rows, target="target")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=[f"feat_{j}" for j in range(1, 7)],
        boosting=True, budget_seconds=600))
    assert report["selected"] == "lightgbm"
    assert not any("diverged" in w for w in report["warnings"])
    assert not any("degenerated to the class prior" in w for w in report["warnings"])


# ===========================================================================
# Fix 3 — the default-config prior-ship warning (KC10 Part 1, missed #1)
# ===========================================================================


def test_kc10_default_config_prior_ship_warning() -> None:
    """KC10 Part 1's missed #1 verbatim: boosting unset on the 9-class Otto
    mirror -> naive the only working candidate -> 1.95464 shipped with ZERO
    warnings after 110.6s of pre-work (the starvation-pattern trap). The
    report now names the degeneration and its remedies; it never blocks."""
    rows = _otto_rows(400, seed=5)
    manifest = build_split_manifest("otto_wave5_kc10", 1, rows, target="target")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["feat_1", "feat_2"], budget_seconds=600))
    assert report["selected"] == "naive"
    entries = {entry["candidate"]: entry for entry in report["validation"]}
    assert entries["linear"]["status"] == "unavailable_multiclass"
    degeneration = [w for w in report["warnings"] if "degenerated to the class prior" in w]
    assert len(degeneration) == 1
    text = degeneration[0]
    assert text.startswith(
        "multiclass pool degenerated to the class prior — set boosting: true or raise budget")
    assert "KC10" in text and "1.95464" in text
    verify_training_run(rows, manifest, report)


# ===========================================================================
# Fix 4 — config.derived + multiclass: no crash, derived specs reach the
#         k>2-capable learner (KC11 §3.5 IndexError 1542→587)
# ===========================================================================


def _derived_multiclass_rows(n: int = 600, seed: int = 21) -> list[dict[str, Any]]:
    """The KC11 crash shape at fixture scale: a 9-class target, a datetime
    column and class-conditional features (pre-fix, config.derived + this
    target died on the multiclass scorer)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1.5, size=(9, 2))
    rows = []
    for _ in range(n):
        k = rng.integers(0, 9)
        x, y = rng.normal(centers[k], 0.8)
        rows.append({
            "Dates": f"2014-06-{int(rng.integers(1, 29)):02d} {int(rng.integers(0, 24)):02d}:30:00",
            "feat_1": round(float(x), 3),
            "feat_2": round(float(y), 3),
            "Category": f"Class_{k + 1}",
        })
    return rows


def test_derived_multiclass_completes_and_routes_through_lightgbm() -> None:
    """Pre-fix: the derived candidate fitted the binary gradient-descent
    logistic on 39-class labels and its 1-D sigmoid predictions crashed the
    (n, k) multiclass scorer (IndexError trainer.py:1542→587). Post-fix: the
    linear-family candidates report unavailable_multiclass, the derived
    columns are BUILT on the k>2 path (the boosted candidate carries the
    derived specs), and the run completes and replays."""
    pytest.importorskip("lightgbm")
    rows = _derived_multiclass_rows()
    manifest = build_split_manifest("sf_wave5_derived_mc", 1, rows, target="Category",
                                    time_column="Dates")
    derived = [Feature(name="dates_hour", operation="hour_of_day", columns=["Dates"])]
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["feat_1", "feat_2"], derived=derived,
        boosting=True, budget_seconds=600))
    entries = {entry["candidate"]: entry for entry in report["validation"]}
    # The linear-family candidates report honestly instead of crashing.
    assert entries["linear"]["status"] == "unavailable_multiclass"
    assert entries["derived"]["status"] == "unavailable_multiclass"
    # The derived columns are built: the k>2-capable candidate carries the
    # derived specs (KC11 gap 2 — the multiclass-aware derived plumbing).
    assert entries["lightgbm"]["status"] == "completed"
    assert entries["lightgbm"]["features"] == [feature.model_dump() for feature in derived]
    assert report["selected"] == "lightgbm"
    assert report["artifact"]["derived"] == [feature.model_dump() for feature in derived]
    verify_training_run(rows, manifest, report)


def test_derived_multiclass_without_boosting_degenerates_loudly() -> None:
    """The same crash shape without boosting: the derived candidate is
    unavailable_multiclass, the prior ships, and the fix-3 warning names the
    degeneration (the KC10 trap generalized to derived configs)."""
    rows = _derived_multiclass_rows()
    manifest = build_split_manifest("sf_wave5_derived_noboost", 1, rows, target="Category",
                                    time_column="Dates")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["feat_1", "feat_2"],
        derived=[Feature(name="dates_hour", operation="hour_of_day", columns=["Dates"])],
        budget_seconds=600))
    entries = {entry["candidate"]: entry for entry in report["validation"]}
    assert entries["derived"]["status"] == "unavailable_multiclass"
    assert report["selected"] == "naive"
    assert any("degenerated to the class prior" in w for w in report["warnings"])


def test_discovered_multiclass_candidate_reports_unavailable_not_crash() -> None:
    """KC11 missed #5's scorer crash: discover + multiclass used to die the
    same 1-D-into-multiclass-scorer death. The discovered candidate now
    reports unavailable_multiclass and the run completes."""
    rows = _derived_multiclass_rows()
    manifest = build_split_manifest("sf_wave5_discovered_mc", 1, rows, target="Category",
                                    time_column="Dates")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["feat_1", "feat_2"], discover=True,
        budget_seconds=600))
    entries = {entry["candidate"]: entry for entry in report["validation"]}
    assert entries["discovered"]["status"] == "unavailable_multiclass"
    assert report["selected"] == "naive"
    # The pool degenerated (no candidate could fit k>2 labels) — the fix-3
    # warning names it, and the run completed instead of crashing.
    assert any("degenerated to the class prior" in w for w in report["warnings"])


# ===========================================================================
# Fix 5 — the rare-class policy (KC11 §3.5, the 6-row TREA finding)
# ===========================================================================


def _trea_rows(seed: int = 4) -> list[dict[str, Any]]:
    """The TREA shape: a two-class body plus a 6-row rare class stamped at
    the END of the timeline, so the chronological split lands every TREA row
    in the test partition — KC11's "6-row TREA kills every temporal split"."""
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(300):
        label = "TREA" if index >= 294 else ("A" if rng.random() < 0.5 else "B")
        rows.append({
            "event_time": f"2014-{1 + index // 200:02d}-{1 + (index % 28):02d} {(index % 24):02d}:00:00",
            "v": float(rng.normal(0, 1)),
            "Category": label,
        })
    return rows


def test_trea_shaped_temporal_split_default_hard_fail_pinned() -> None:
    """The default action is UNCHANGED: the same ValueError KC11 measured
    ("classification requires two training classes and no unseen evaluation
    label" — KC5's old gate), pinned byte-for-byte."""
    rows = _trea_rows()
    manifest = build_split_manifest("sf_wave5_trea_default", 1, rows, target="Category",
                                    time_column="event_time")
    with pytest.raises(ValueError, match="no unseen evaluation label"):
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["v"], budget_seconds=600))


def test_trea_shaped_exclude_trains_with_disclosure() -> None:
    """With rare_class_action='exclude' the same rows train: the 6-row TREA
    class (6 < rare_class_min_rows=10) leaves fitting AND test scoring, the
    report discloses the drop per class with the KC11 citation, and the
    replay reproduces the filtered partitions deterministically."""
    rows = _trea_rows()
    manifest = build_split_manifest("sf_wave5_trea_exclude", 1, rows, target="Category",
                                    time_column="event_time")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["v"], budget_seconds=600,
        rare_class_action="exclude"))
    assert "TREA" not in report["classes"]
    assert report["selected"]  # a model actually shipped
    block = report["rare_class_policy"]
    assert block["status"] == "excluded"
    assert block["rare_classes"] == {"TREA": 6}
    assert block["dropped_rows"] == {"train": 0, "test": 6}
    assert any("TREA" in w and "KC11" in w for w in report["warnings"])
    assert any("excluded from fitting and test scoring" in w for w in report["warnings"])
    verify_training_run(rows, manifest, report)


def test_rare_class_merge_bucket_clearing_threshold() -> None:
    """merge pools the rare classes into __OTHER__ when the bucket clears
    rare_class_min_rows: every rare row is KEPT (relabelled), the class list
    carries the bucket, and the replay reproduces the relabelling."""
    rng = np.random.default_rng(6)
    rows = []
    for index in range(240):
        draw = rng.random()
        label = ("A" if draw < 0.45 else "B" if draw < 0.9
                 else "R1" if index % 3 == 0 else "R2" if index % 3 == 1 else "R3")
        rows.append({"v": float(rng.normal(0, 1)), "Category": label})
    manifest = build_split_manifest("wave5_merge_bucket", 1, rows, target="Category")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["v"], budget_seconds=600,
        rare_class_action="merge"))
    block = report["rare_class_policy"]
    assert block["status"] == "merged"
    assert set(block["rare_classes"]) == {"R1", "R2", "R3"}
    assert sum(block["rare_classes"].values()) >= 10  # the bucket cleared
    assert "__OTHER__" in report["classes"]
    assert block["merged_rows"]["train"] + block["merged_rows"]["test"] == sum(block["rare_classes"].values())
    verify_training_run(rows, manifest, report)


def test_rare_class_merge_still_rare_bucket_excluded() -> None:
    """A merge bucket still under the threshold is itself excluded — a 6-row
    bucket is exactly the 6-row TREA problem again. The block reports the
    merge action with the excluded outcome."""
    rng = np.random.default_rng(6)
    rows = []
    for index in range(240):
        label = "R1" if index >= 234 else ("A" if index % 2 == 0 else "B")  # 6 rare rows
        rows.append({"v": float(rng.normal(0, 1)), "Category": label})
    manifest = build_split_manifest("wave5_merge_tiny_bucket", 1, rows, target="Category")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["v"], budget_seconds=600,
        rare_class_action="merge"))
    block = report["rare_class_policy"]
    assert block["action"] == "merge"
    assert block["status"] == "excluded"
    assert block["rare_classes"] == {"R1": 6}
    assert "R1" not in report["classes"] and "__OTHER__" not in report["classes"]
    assert any("bucket" in w for w in report["warnings"])
    verify_training_run(rows, manifest, report)


def test_rare_class_regression_guard_and_missing_labels_untouched() -> None:
    """The policy knob is classification-only (loud before any pre-work, the
    boosting_objective contract), and rows with MISSING labels are never
    counted, dropped or merged by the policy — _target keeps refusing them
    with its pinned error so exclude cannot silently eat label gaps."""
    rng = np.random.default_rng(6)
    rows = [{"v": float(rng.normal(0, 1)), "Category": "A" if i % 2 == 0 else "B"}
            for i in range(40)]
    manifest = build_split_manifest("wave5_regression_guard", 1, rows, target="Category")
    with pytest.raises(ValueError, match="classification-pool option"):
        train_baseline(rows, manifest, TrainingConfig(
            task="regression", features=["v"], budget_seconds=60,
            rare_class_action="exclude"))
    holed = [dict(row) for row in rows]
    holed[0]["Category"] = None
    holed_manifest = build_split_manifest("wave5_missing_label", 1, holed, target="Category")
    with pytest.raises(ValueError, match="require observed target values"):
        train_baseline(holed, holed_manifest, TrainingConfig(
            task="classification", features=["v"], budget_seconds=60,
            rare_class_action="exclude"))


# ===========================================================================
# Fix 6 — the year calendar part (KC9 §gap 1) on both vocabulary sides
# ===========================================================================


def _bike_rows() -> list[dict[str, Any]]:
    """A Bike-Sharing-shaped fixture (KC9): hourly demand rows over the
    2011→2012 growth shift — the +64.8% mean change the non-stationarity
    finding reports and the year part expresses."""
    rows = []
    for year in (2011, 2012):
        for month in range(1, 13):
            for day in range(1, 20):
                for hour in (8, 17):
                    rows.append({
                        "datetime": f"{year}-{month:02d}-{day:02d} {hour:02d}:00:00",
                        "season": 1 + (month % 4),
                        "temp": 10.0 + (month * 7 % 25) + hour * 0.3,
                        "count": 50 + 200 * (year - 2011) + (month * 13 % 90) + hour * 9,
                    })
    return rows


def test_year_operation_matches_datetime_parts_year() -> None:
    """The trainer's Feature(operation='year') and derive.py's datetime_parts
    produce the same numbers by construction (the shared parse_datetime);
    unparseable cells null in both."""
    from types import SimpleNamespace

    from studio.trainer import _derive

    rows = [
        {"datetime": "2011-12-31 23:00:00"},
        {"datetime": "2012-01-01 00:30:00"},
        {"datetime": "not a date"},
    ]
    out = _derive(rows, SimpleNamespace(time_column=None, group_column=None), [
        Feature(name="dt_year", operation="year", columns=["datetime"]),
    ])
    reference = _run_action("datetime_parts", [dict(row) for row in rows],
                            {"column": "datetime", "parts": ["year"]})
    assert [row["dt_year"] for row in out] == [row["datetime_year"] for row in reference]
    assert [row["dt_year"] for row in out] == [2011, 2012, None]


def test_datetime_parts_proposes_year_on_bike_like_fixture() -> None:
    """The action-side acceptance: on the Bike-like fixture the DEFAULT
    datetime_parts decomposition now carries {column}_year — the single
    biggest feature gap KC9 measured (−0.039 RMSLE, 41% of the winner gap) —
    while the three classic parts keep their byte-identical values."""
    rows = _bike_rows()
    out = _run_action("datetime_parts", rows, {"column": "datetime"})
    years = {row["datetime_year"] for row in out}
    assert years == {2011, 2012}  # the growth-shift years the vocabulary lacked
    classic = _run_action("datetime_parts", [dict(row) for row in rows],
                          {"column": "datetime", "parts": ["hour", "dayofweek", "month"]})
    keys = ("datetime", "datetime_hour", "datetime_dayofweek", "datetime_month")
    assert [{key: row[key] for key in keys} for row in out] == [
        {key: row[key] for key in keys} for row in classic]


def test_discover_proposes_year_only_when_years_span() -> None:
    """The trainer-side acceptance: discover emits the year part on the
    Bike-like fixture (sampled ACROSS the partition — the first-five-distinct
    sample cannot see past January 2011 on chronological data), a
    single-year snapshot proposes nothing, and an integer event-day key
    column still proposes no calendar parts at all."""
    rows = _bike_rows()
    manifest = build_split_manifest("bike_wave5_discover", 1, rows, target="count",
                                    time_column="datetime")
    config = TrainingConfig(task="regression", features=["season", "temp"])
    proposals = _propose_features(rows, manifest, config)
    by_operation = {feature.name: feature for feature in proposals}
    assert by_operation["discovered_year_6"] == Feature(
        name="discovered_year_6", operation="year", columns=["datetime"])
    # The wave-4 pins stay put: the pre-existing proposals keep their exact
    # names and sources, year appended after month.
    assert by_operation["discovered_hour_of_day_4"].operation == "hour_of_day"
    assert by_operation["discovered_month_5"].operation == "month"

    single_year = [row for row in rows if row["datetime"].startswith("2011")]
    single_manifest = build_split_manifest("bike_wave5_2011", 1, single_year, target="count",
                                           time_column="datetime")
    assert all(feature.operation != "year"
               for feature in _propose_features(single_year, single_manifest, config))

    from types import SimpleNamespace

    keyed = [{"event_day": index, "v": float(index), "y": index % 2} for index in range(12)]
    keyed_manifest = SimpleNamespace(time_column="event_day", group_column=None,
                                     columns=["event_day", "v", "y"])
    assert all(feature.operation not in ("hour_of_day", "month", "year")
               for feature in _propose_features(keyed, keyed_manifest, config))


def test_bike_like_discover_run_emits_year_and_replays() -> None:
    """End to end: a discover run on the Bike-like fixture carries the year
    part through the discovered candidate and replays byte-identically."""
    rows = _bike_rows()
    manifest = build_split_manifest("bike_wave5_e2e", 1, rows, target="count",
                                    time_column="datetime")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="regression", features=["season", "temp"], discover=True, budget_seconds=120))
    discovered = {entry["candidate"]: entry for entry in report["validation"]}["discovered"]
    assert [feature["operation"] for feature in discovered["features"]] and "year" in [
        feature["operation"] for feature in discovered["features"]]
    verify_training_run(rows, manifest, report)
