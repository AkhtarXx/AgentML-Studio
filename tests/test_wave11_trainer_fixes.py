"""Wave 11 Batch A — three trainer fixes from the freshest field
measurements (docs/research/2026-practitioner-research/kaggle-reality-check/).

A. TRANSFORM-AWARE METRIC ALIGNMENT (KC15b finding 2 + KC14c finding 3):
   KC15b measured the shipped metric_alignment fitting "in the model's
   target space (log1p — factor 0.99877)" and HURTING sealed RMSPE +0.0056
   where KC15's raw-space shrink measured −0.0116; KC14c measured the
   same root ("the log-trick is a fit-path transform, not a post-fit
   location correction"). The fix: a declared ``target_transform`` (the
   recorded prep-chain log1p) moves the run's OUTPUT contract to the
   metric's natural raw space via expm1, and the alignment fits/applies
   there. Both the SPACE and the factor are recorded in the artifact;
   no-transform runs stay byte-identical.
   tests/test_fix_wave7_modeling.py pins the pre-wave-11 no-transform
   behavior; this file pins the transform-aware path.

B. JOINT MEMBER-REFIT BUDGET PLAN (KC12c: the budget wall, three ways #3):
   "member refits serialize in pool order with NO JOINT BUDGET PLAN — the
   linear member's refit ate the headroom and the SELECTED lightgbm member
   fell to 20/15 → 0.4642→0.5109. Under a binding budget the blend tier
   doesn't just fail — it destroys the selected member's capacity." The
   fix plans all member refits jointly before any runs: prioritize by tier
   weight (the blend weights fitted on the members' INNER-OOF predictions,
   which never depended on the refits), estimate each member from the
   shared full-capacity model, refit the top-weight members at FULL
   CAPACITY, archive the rest WITH the recorded reason, and never downgrade
   the SELECTED member to fund an archive.

C. ARTIFACT-SLIM CONTRACT (KC12c: "RF member artifacts are ~130x bigger —
   a 4.76GB run JSON vs 20-38MB; the session died mid-download of it"):
   serialized models over the sidecar threshold leave the run JSON for a
   SIDE file next to it (the lake's sidecar convention), the run JSON
   carrying the manifest reference (path+sha256+size); verify/predict load
   from the side file when present and CHECK the sha256. Small models keep
   inlining — byte-identical to today.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import studio.trainer as trainer_module
from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    _fit_metric_alignment,
    _inverse_target_transform,
    _model_serialized_bytes,
    _plan_member_refits,
    _resolve_model_reference,
    _slim_report_models,
    load_training_run,
    predict_with_report,
    scores,
    train_baseline,
    verify_training_run,
    write_training_run,
)


# ===========================================================================
# Fix A — transform-aware metric alignment (KC15b +0.0056 harm fixed)
# ===========================================================================


def test_transform_aware_alignment_unit_recovers_the_raw_space_factor() -> None:
    """KC15b's exact geometry at unit level: model-space (log1p) predictions
    carrying a multiplicative RAW bias. The transform-aware fit recovers the
    raw-space optimal shrink 1/b exactly; the old model-space fit lands on a
    near-1 factor that is NOT the raw optimum, and applying it in the model
    space undercorrects the raw-space RMSPE."""
    rng = np.random.default_rng(11)
    raw = rng.uniform(200.0, 3000.0, 400)  # the Rossmann spread of levels
    bias = 1.35                             # the model overpredicts raw by 35%
    y_log = np.log1p(raw)
    p_log = np.log1p(raw * bias)            # predictions in the model's space
    # The transform-aware path: fit on expm1'd predictions/targets.
    raw_alignment = _fit_metric_alignment(
        _inverse_target_transform(p_log, "log1p"),
        _inverse_target_transform(y_log, "log1p"), "rmspe")
    assert raw_alignment["kind"] == "rmspe_shrinkage"
    ratios = (raw * bias) / raw  # expm1(p)/expm1(y) = b for every row
    optimal = float(np.sum(ratios) / np.sum(ratios * ratios))
    assert raw_alignment["factor"] == pytest.approx(optimal, rel=1e-12)
    assert raw_alignment["factor"] == pytest.approx(1.0 / bias, rel=1e-9)
    # The old path: fit in the model's space, apply in the model's space.
    old_alignment = _fit_metric_alignment(p_log, y_log, "rmspe")
    assert old_alignment["factor"] != pytest.approx(1.0 / bias, rel=0.02)
    assert abs(old_alignment["factor"] - 1.0) < abs(1.0 / bias - 1.0)  # undercorrects
    old_raw = _inverse_target_transform(
        np.asarray(p_log) * old_alignment["factor"], "log1p")
    new_raw = _inverse_target_transform(p_log, "log1p") * raw_alignment["factor"]
    old_rmspe = scores(raw, old_raw, "regression")["rmspe"]
    new_rmspe = scores(raw, new_raw, "regression")["rmspe"]
    assert new_rmspe < old_rmspe  # KC15b's direction: the model-space fit hurt
    # The raw-space optimal factor is the argmin over scale corrections
    # (the closed form matches or beats the grid's best granularity).
    brute = min(
        (scores(raw, np.expm1(p_log) * factor, "regression")["rmspe"], factor)
        for factor in np.linspace(0.5, 1.0, 1001))
    assert new_rmspe <= brute[0] + 1e-12
    # The identity when no transform is declared (the byte-identity pin).
    values = np.arange(5.0)
    assert _inverse_target_transform(values, "none") is values


def _rossmann_transform_rows(stores: int = 12, days: int = 40, seed: int = 57) -> list[dict[str, Any]]:
    """KC15b's full-stack shape: the prep chain's log_transform(offset=1) has
    already been applied to the target column (the rows carry log1p(Sales)),
    per-store levels span two orders (the Rossmann spread), and the level
    DECAYS 60% through the timeline — the drift the features cannot see, so
    the model overpredicts the later (validation/test) partitions with a
    roughly multiplicative raw bias: exactly the regime where KC15 measured
    the raw-space shrink 0.9351 -> −0.0116 sealed RMSPE."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(days):
        decay = 1.0 if day < days * 0.55 else 0.4  # the unseen regime shift
        for store in range(1, stores + 1):
            level = 100.0 * store * decay  # per-store levels span 100..1200
            sales = float(level * np.exp(rng.normal(0, 0.12)))
            rows.append({
                "Store": store,
                "Date": f"2014-{1 + day // 28:02d}-{1 + day % 28:02d}",
                "DayOfWeek": day % 7,
                "x": round(float(rng.normal(0, 1)), 4),
                "Sales": float(np.log1p(sales)),  # the recorded transform is IN the column
            })
    return rows


_TRANSFORM_CONFIG = dict(task="regression", features=["Store", "DayOfWeek", "x"],
                         boosting=True, budget_seconds=900, selection_metric="rmspe")


def test_log1p_target_run_aligns_and_scores_in_raw_space() -> None:
    """The acceptance fixture: a log1p-target run with multiplicative raw
    bias. The old path (metric_alignment on the un-declared target — the
    shipped wave-7 code) fits/applies in log1p space and measurably hurts
    the raw-space sealed RMSPE (KC15b's +0.0056 direction); the new path
    records the raw-space factor and space, scores sealed in the natural
    space, replays byte-identically through verify AND the deployed predict
    path."""
    pytest.importorskip("lightgbm")
    rows = _rossmann_transform_rows()
    manifest = build_split_manifest("w11a_transform", 1, rows, target="Sales", time_column="Date")
    raw_actual = np.expm1(np.array([row["Sales"] for row in rows]))  # the competition space

    # plain: no alignment, log-space outputs (the pre-wave-11 baseline).
    plain = train_baseline(rows, manifest, TrainingConfig(**_TRANSFORM_CONFIG))
    # old: the shipped wave-7 path — alignment fit and applied in the model's
    # (log1p) space because the transform was never declared.
    old = train_baseline(rows, manifest, TrainingConfig(**_TRANSFORM_CONFIG, metric_alignment=True))
    # new: the transform-aware path — the recorded transform moves the whole
    # output contract (predictions, sealed scores, alignment) to raw space.
    new = train_baseline(rows, manifest, TrainingConfig(**_TRANSFORM_CONFIG, metric_alignment=True,
                                                        target_transform="log1p"))

    assert new["selected"] == old["selected"] != "naive"
    # The old path's artifact keeps the pre-wave-11 shape (no space key).
    assert "space" not in old["artifact"]["alignment"]
    block = new["metric_alignment"]
    assert block["metric"] == "rmspe"
    assert block["kind"] == "rmspe_shrinkage"
    assert block["space"] == "raw"
    assert 0.0 < block["factor"] < 1.0  # a shrink — KC15's 0.9351 direction
    assert block["inner_after"] < block["inner_before"]
    assert new["artifact"]["alignment"] == {"metric": "rmspe", "kind": "rmspe_shrinkage",
                                           "factor": block["factor"], "space": "raw"}
    # The recorded factor recovers the raw-space optimum measured on the
    # sealed partition (the uniform-decay fixture: the closed form over the
    # plain run's log-space predictions is the same shrink).
    plain_log_predictions = np.asarray(plain["test"]["predictions"])
    raw_predictions = np.expm1(plain_log_predictions)
    test_positions = list(manifest.test_indices)
    raw_optimal = _fit_metric_alignment(raw_predictions, raw_actual[test_positions], "rmspe")
    assert block["factor"] == pytest.approx(raw_optimal["factor"], rel=0.1)
    # Sealed scores are the metric's natural space (raw) on the new path.
    assert new["test"]["scores"]["rmspe"] == pytest.approx(
        scores(raw_actual[test_positions], np.asarray(new["test"]["predictions"]), "regression")["rmspe"])
    # The acceptance direction: the new path beats the old path's raw-space
    # outcome (KC15b: the model-space factor HURT, +0.0056 sealed)...
    old_raw_predictions = np.expm1(np.asarray(old["test"]["predictions"]))
    old_raw_rmspe = scores(raw_actual[test_positions], old_raw_predictions, "regression")["rmspe"]
    new_rmspe = new["test"]["scores"]["rmspe"]
    plain_raw_rmspe = scores(raw_actual[test_positions], raw_predictions, "regression")["rmspe"]
    assert new_rmspe < old_raw_rmspe
    # ...and the raw-space alignment genuinely improves over no alignment.
    assert new_rmspe < plain_raw_rmspe
    # The disclosure is in the warnings channel.
    assert any("target_transform='log1p'" in warning for warning in new["warnings"])
    assert "space" not in old["metric_alignment"]
    # Byte-identical replay: verify re-derives every arm, the constant
    # inclusive, and the deployed predict path reproduces the sealed
    # raw-space predictions exactly.
    verify_training_run(rows, manifest, plain)
    verify_training_run(rows, manifest, old)
    verify_training_run(rows, manifest, new)
    history = [rows[index] for index in manifest.train_indices]
    test_rows = [rows[index] for index in manifest.test_indices]
    assert predict_with_report(new, test_rows, history=history) == pytest.approx(
        new["test"]["predictions"], rel=1e-12, abs=1e-12)
    # The no-transform pin on this fixture: two identical runs, and the old
    # path's numbers are untouched by the wave-11 code.
    replay_plain = train_baseline(rows, manifest, TrainingConfig(**_TRANSFORM_CONFIG))
    assert replay_plain["artifact"] == plain["artifact"]
    assert replay_plain["test"]["prediction_hash"] == plain["test"]["prediction_hash"]


def test_target_transform_classification_guard() -> None:
    """A classification config declaring a target transform fails loudly
    before any pre-work (the metric_alignment guard's own contract)."""
    rows = [{"v": float(index % 7), "y": index % 2} for index in range(60)]
    manifest = build_split_manifest("w11a_transform_guard", 1, rows, target="y")
    with pytest.raises(ValueError, match="target_transform is a regression option"):
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=["v"], budget_seconds=120, target_transform="log1p"))


# ===========================================================================
# Fix B — the joint member-refit budget plan (KC12c's selected-member
# destruction fixed)
# ===========================================================================


def test_plan_member_refits_prioritizes_by_weight_and_protects_the_selected() -> None:
    """Unit: the KC12c-(b) geometry — naive + linear + lightgbm(selected),
    a budget that cannot afford both real refits. The plan admits the
    SELECTED member first (the hard constraint), then walks the tier
    weights highest-first; the member the budget cannot afford archives
    with the recorded reason; ample budget admits everyone."""
    import time as _time

    member_specs = [("naive", 0), ("linear", 0), ("lightgbm", 0)]
    fit_seconds = {"naive": 0.0, "linear": 300.0, "lightgbm": 400.0}
    # Estimates use the shared full-capacity model (inner-fit seconds scaled
    # by the train/inner row ratio x the wave-7 1.5x safety multiple): with a
    # 1:1 ratio, linear's estimate is 300x1.5 = 450 and lightgbm's is 600.
    # remaining 650: the selected lightgbm (est 600) claims first and fits;
    # linear (est 450) would overflow -> archived. Never the selected member.
    order, admissions, remaining = _plan_member_refits(
        member_specs, [0.1, 0.15, 0.75], "lightgbm", 1, 1, fit_seconds, _time.monotonic() + 650.0)
    assert 645.0 < remaining <= 650.0
    assert order[0] == 2  # the SELECTED member executes first
    assert admissions[2]["mode"] == "full"
    assert admissions[0]["mode"] == "full"  # the naive constant is free
    assert admissions[1]["mode"] == "archived"
    assert admissions[1]["reason"] == "joint_member_budget_plan"
    assert admissions[1]["estimate_seconds"] == pytest.approx(450.0)
    # The hard constraint: even when the SELECTED member's own estimate
    # cannot fit the remainder it claims first — the runtime deadline (not
    # the plan) is its guard, and the low-weight members still archive.
    order, admissions, _ = _plan_member_refits(
        member_specs, [0.1, 0.15, 0.75], "lightgbm", 1, 1, fit_seconds, _time.monotonic() + 300.0)
    assert admissions[2]["mode"] == "full"
    assert admissions[1]["mode"] == "archived"
    # Ample budget: everyone at full capacity, no reason recorded.
    order, admissions, _ = _plan_member_refits(
        member_specs, [0.1, 0.15, 0.75], "lightgbm", 2, 1, fit_seconds, _time.monotonic() + 1e9)
    assert all(admissions[i]["mode"] == "full" for i in range(3))
    # Weights order the non-selected members: a higher-weight linear runs
    # before a lower-weight one, ties break by pool order.
    member_specs = [("naive", 0), ("a", 0), ("b", 0), ("c", 0)]
    fit_seconds = {"naive": 0.0, "a": 1.0, "b": 1.0, "c": 1.0}
    order, admissions, _ = _plan_member_refits(
        member_specs, [0.0, 0.2, 0.5, 0.2], "b", 1, 1, fit_seconds, _time.monotonic() + 1e9)
    assert order == [2, 1, 3, 0]  # selected first, then weight desc, pool-order ties
    # Weights None (bagging's uniform replicates / stack's pool order):
    # the pool order runs, with the selected member pulled to the front.
    order, admissions, _ = _plan_member_refits(
        member_specs, None, "a", 1, 1, fit_seconds, _time.monotonic() + 1e9)
    assert order == [1, 0, 2, 3]


def _kc12c_shape_rows(n: int = 420, seed: int = 23) -> list[dict[str, Any]]:
    """The KC12c-(b) base-pool shape: a regression where lightgbm wins
    selection decisively (a nonlinear component the linear arms cannot
    express) with linear arms completing (they must, to be members at all)."""
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n):
        x1 = rng.normal(0, 1)
        x2 = rng.uniform(-2, 2)
        value = 3.0 * x1 + 2.0 * x2 * x1 + 3.0 * np.sin(2.0 * x2) + rng.normal(0, 1.2)
        rows.append({"x1": round(float(x1), 4), "x2": round(float(x2), 4),
                     "y": round(float(value), 4)})
    return rows


_KC12C_CONFIG = dict(task="regression", features=["x1", "x2"], boosting=True,
                     budget_seconds=900, selection_metric="rmse", ensemble_blend=True)


def test_blend_joint_budget_plan_keeps_the_selected_member_at_full_capacity() -> None:
    """The acceptance fixture mirroring KC12c-(b): base pool (naive, linear,
    linear_cv, lightgbm), a tight budget, linear-first pool order. The joint
    plan keeps the SELECTED lightgbm member at FULL capacity and archives
    the low-weight members with the recorded reason — the linear member's
    refit can never again eat the headroom (0.4642→0.5109 fixed). An
    ample-budget twin admits every member at full capacity with the
    pre-wave-11 artifact shape; default no-ensemble runs stay
    byte-identical under the same estimate scale."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    rows = _kc12c_shape_rows()
    manifest = build_split_manifest("w11a_joint_plan", 1, rows, target="y")

    # Tight budget: the estimate scale (the wave-7 safety multiple blown up
    # to 1e9) makes every real member's full-capacity estimate unaffordable
    # — exactly the KC12c headroom arithmetic, on data small enough that the
    # actual wall cost is tiny. The joint plan must still keep the SELECTED
    # member at full capacity (its first claim; the cells stay under the
    # tier so its own refit never downscales) and archive the low-weight
    # members with the recorded reason.
    trainer_module._REFIT_ESTIMATE_FACTOR = 1e9
    try:
        tight = train_baseline(rows, manifest, TrainingConfig(**_KC12C_CONFIG))
    finally:
        trainer_module._REFIT_ESTIMATE_FACTOR = 1.5
    ensemble = tight["artifact"]["ensemble"]
    assert tight["selected"] == "lightgbm"
    members = {record["candidate"]: record for record in ensemble["members"]}
    assert set(members) >= {"naive", "linear", "linear_cv", "lightgbm"}
    # The SELECTED member keeps FULL capacity (the KC12c destruction fixed):
    # mode "full" with the boost plan's params at the configured capacity
    # (a None rounds/leaves in the record means the configured capacity —
    # the artifact's replay convention).
    selected_member = members["lightgbm"]
    assert selected_member["mode"] == "full"
    assert selected_member["plan"]["mode"] == "full"
    assert (selected_member["plan"]["rounds"], selected_member["plan"]["leaves"]) == (
        tight["config"]["boosting_rounds"], tight["config"]["boosting_leaves"])
    # The low-weight members archive WITH the recorded reason — they never
    # ran a refit, so they never ate the headroom.
    for name in ("linear", "linear_cv"):
        assert members[name]["mode"] == "archived"
        assert members[name]["plan"]["reason"] == "joint_member_budget_plan"
        assert members[name]["plan"]["mode"] == "archived"
        assert members[name]["plan"]["estimate_seconds"] > 0.0
    # The blend weights (fitted BEFORE the refits, on inner-OOF only) stay
    # convex with the selected member carrying weight.
    weights = dict(zip((record["candidate"] for record in ensemble["members"]),
                      ensemble["weights"]))
    assert weights["lightgbm"] > 0.0
    assert math.isclose(sum(ensemble["weights"]), 1.0, abs_tol=1e-9)
    # The joint plan is disclosed: the structured block and the warning.
    plan_block = ensemble["member_budget_plan"]
    assert plan_block["reason"] == "joint_member_budget_plan"
    assert plan_block["execution_order"][0] == "lightgbm"
    assert "linear" in tight["artifact"]["ensemble"]["archived_members"]
    assert any("planned jointly" in warning for warning in tight["warnings"])
    # Decision-free replay: verify refits the full member on the training
    # partition and the archived members on the recorded inner partition.
    verify_training_run(rows, manifest, tight)

    # Ample budget: every member full, NO plan block, NO warning — the
    # pre-wave-11 artifact shape (byte-identical twin runs).
    ample = train_baseline(rows, manifest, TrainingConfig(**_KC12C_CONFIG))
    ample_replay = train_baseline(rows, manifest, TrainingConfig(**_KC12C_CONFIG))
    ample_ensemble = ample["artifact"]["ensemble"]
    assert all(record["mode"] == "full"
               for record in ample_ensemble["members"] if record["candidate"] != "naive")
    assert "member_budget_plan" not in ample_ensemble
    assert "archived_members" not in ample_ensemble
    assert not any("planned jointly" in warning for warning in ample["warnings"])
    assert ample["artifact"] == ample_replay["artifact"]
    assert ample["test"]["prediction_hash"] == ample_replay["test"]["prediction_hash"]
    verify_training_run(rows, manifest, ample)

    # Default no-ensemble runs are byte-identical under the SAME estimate
    # scale (the joint plan only exists for ensemble member refits).
    plain_config = dict(_KC12C_CONFIG)
    plain_config.pop("ensemble_blend")
    trainer_module._REFIT_ESTIMATE_FACTOR = 1e9
    try:
        plain_first = train_baseline(rows, manifest, TrainingConfig(**plain_config))
        plain_second = train_baseline(rows, manifest, TrainingConfig(**plain_config))
    finally:
        trainer_module._REFIT_ESTIMATE_FACTOR = 1.5
    assert plain_first["artifact"] == plain_second["artifact"]
    assert plain_first["test"]["prediction_hash"] == plain_second["test"]["prediction_hash"]
    assert "ensemble" not in plain_first["artifact"]
    verify_training_run(rows, manifest, plain_first)


def test_bagging_joint_plan_archives_the_tail_instead_of_tiering() -> None:
    """KC12c-(c) is fixed the same way: a 4-replicate bagging seed set under
    a binding budget keeps the first replicate at full capacity and archives
    the tail with the recorded reason — never 1x full + 3x tier-downgraded
    (the shipped 1+3 downgrade measured −0.030 logloss)."""
    pytest.importorskip("lightgbm")
    rows = _kc12c_shape_rows(300)
    manifest = build_split_manifest("w11a_bag_plan", 1, rows, target="y")
    config = dict(_KC12C_CONFIG)
    config.pop("ensemble_blend")
    trainer_module._REFIT_ESTIMATE_FACTOR = 1e9
    try:
        bagged = train_baseline(rows, manifest, TrainingConfig(**config, ensemble_bagging=4))
    finally:
        trainer_module._REFIT_ESTIMATE_FACTOR = 1.5
    ensemble = bagged["artifact"]["ensemble"]
    assert ensemble["tier"] == "bagging"
    modes = [record["mode"] for record in ensemble["members"]]
    assert modes[0] == "full"  # the selected member's first claim
    assert modes[1:] == ["archived"] * 3
    assert all(record["plan"]["reason"] == "joint_member_budget_plan"
               for record in ensemble["members"][1:])
    assert "member_budget_plan" in ensemble
    verify_training_run(rows, manifest, bagged)


# ===========================================================================
# Fix C — the artifact-slim sidecar contract (KC12c's 4.76GB fixed)
# ===========================================================================


def _rf_pool_rows(n: int = 150, seed: int = 29) -> list[dict[str, Any]]:
    """A small pool fixture where the Random Forest arm completes and joins
    the blend (the KC12c member case) alongside small models."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x1, x2 = rng.normal(0, 1), rng.normal(0, 1)
        rows.append({"x1": round(float(x1), 4), "x2": round(float(x2), 4),
                     "y": int(x1 + 0.8 * x1 * x2 + rng.normal(0, 0.8) > 0)})
    return rows


def test_rf_member_run_writes_a_slim_json_plus_sidecar_and_replays() -> None:
    """The acceptance: an RF-member run writes a slim run JSON + side file
    (path+sha256+size recorded in the manifest reference); verify replays
    byte-identically loading from the side file; small models keep
    inlining — byte-identical to the CLI's historical writer."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    rows = _rf_pool_rows()
    manifest = build_split_manifest("w11a_sidecar", 1, rows, target="y")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["x1", "x2"], boosting=True, random_forest=True,
        ensemble_blend=True, budget_seconds=900))
    ensemble = report["artifact"]["ensemble"]
    member_names = [record["candidate"] for record in ensemble["members"]]
    assert "random_forest" in member_names
    sizes = {name: _model_serialized_bytes(record["model"])
             for name, record in zip(member_names, ensemble["members"])}
    rf_size = sizes["random_forest"]
    small_sizes = [size for name, size in sizes.items() if name != "random_forest"]
    threshold = (max(small_sizes) + rf_size) / 2.0  # between the small models and the forest
    assert sizes["lightgbm"] <= threshold < rf_size  # the split is real on this fixture

    scratch = Path(__file__).parent / "_w11a_sidecar_scratch"
    scratch.mkdir(exist_ok=True)
    run_json = scratch / "w11a_run.json"
    run_json.unlink(missing_ok=True)
    for stale in scratch.glob("w11a_run.json.sidecar*.json"):
        stale.unlink()
    slim = write_training_run(report, run_json, sidecar_threshold_bytes=threshold)
    # Exclusive-create (the CLI's historical writer's own contract).
    with pytest.raises(FileExistsError):
        write_training_run(report, run_json, sidecar_threshold_bytes=threshold)

    on_disk = json.loads(run_json.read_text(encoding="utf-8"))
    disk_members = {record["candidate"]: record
                    for record in on_disk["artifact"]["ensemble"]["members"]}
    memory_members = {record["candidate"]: record for record in ensemble["members"]}
    reference = disk_members["random_forest"]["model"]
    assert reference["kind"] == "model_sidecar"
    side_path = Path(reference["path"])
    assert side_path.parent == run_json.parent
    side_bytes = side_path.read_bytes()
    assert reference["size"] == len(side_bytes)
    import hashlib
    assert reference["sha256"] == hashlib.sha256(side_bytes).hexdigest()
    # The sidecar content IS the recorded model, and the slim payload the
    # writer returned carries the reference in the model's slot.
    assert json.loads(side_bytes) == memory_members["random_forest"]["model"]
    assert slim["artifact"]["ensemble"]["members"][member_names.index("random_forest")][
        "model"] == reference
    # Small models kept inlining (byte-identical to today's writer).
    for name, size in sizes.items():
        if size <= threshold:
            assert disk_members[name]["model"] == memory_members[name]["model"]
    assert len(memory_members) >= 3  # the inline pin covered more than the forest
    # The slim run JSON is smaller than the model it excluded.
    assert run_json.stat().st_size < rf_size
    # The in-memory report was never mutated.
    assert memory_members["random_forest"]["model"]["kind"] == "random_forest"

    # The round trip: load_training_run reproduces the in-memory report.
    assert load_training_run(run_json) == report
    # verify/predict load from the side file when present (the raw run JSON
    # carries only references): byte-identical replay, sha256 checked.
    verify_training_run(rows, manifest, on_disk)
    assert len(predict_with_report(on_disk, rows[:4], history=rows)) == 4

    # Tampering with the side file is the same tampering an inline model
    # always was: the sha256 check fails loudly.
    flipped = bytearray(side_bytes)
    flipped[len(flipped) // 2] ^= 0xFF  # same size, different content
    side_path.write_bytes(bytes(flipped))
    with pytest.raises(ValueError, match="sha256"):
        load_training_run(run_json)
    with pytest.raises(ValueError, match="side file changed"):
        _resolve_model_reference({"kind": "model_sidecar", "path": str(side_path),
                                  "sha256": "0" * 64, "size": len(side_bytes)})
    side_path.write_bytes(side_bytes)  # restore

    # THE PIN: under the default threshold every model of this run stays
    # inline and the run JSON is byte-identical to the CLI's historical
    # writer (json.dumps(..., ensure_ascii=True, indent=2, allow_nan=False)
    # plus the trailing newline).
    historical = scratch / "w11a_run_historical.json"
    historical.unlink(missing_ok=True)
    write_training_run(report, historical)
    assert historical.read_bytes() == (
        json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    assert not list(scratch.glob("w11a_run_historical.json.sidecar*.json"))
    # Scratch cleanup: the test leaves nothing behind.
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)


def test_slim_pass_shares_one_sidecar_for_the_two_selected_member_slots() -> None:
    """An ensemble's selected-member view and its member record hold the SAME
    model object — the slim pass writes ONE side file and both slots
    reference it. Synthetic payload, deterministic."""
    big = {"kind": "random_forest", "estimator": "x" * 60_000}
    small = {"kind": "linear", "weights": [0.5, -0.25]}
    report = {"artifact": {"model": big, "encoder": {},
                           "ensemble": {"members": [
                               {"candidate": "random_forest", "model": big},
                               {"candidate": "linear", "model": small}]}}}
    scratch = Path(__file__).parent / "_w11a_sidecar_scratch"
    scratch.mkdir(exist_ok=True)
    base = scratch / "w11a_share.json"
    base.unlink(missing_ok=True)
    slim, manifest = _slim_report_models(report, base, threshold=10_000)
    assert len(manifest) == 1  # ONE side file for the two slots
    assert slim["artifact"]["model"] == manifest[0]
    assert slim["artifact"]["ensemble"]["members"][0]["model"] == manifest[0]
    assert slim["artifact"]["ensemble"]["members"][1]["model"] == small
    # The caller's report was never mutated.
    assert report["artifact"]["model"] == big
    assert report["artifact"]["ensemble"]["members"][0]["model"] == big
    for stale in [base, *scratch.glob("w11a_share.json.sidecar*.json")]:
        stale.unlink(missing_ok=True)
