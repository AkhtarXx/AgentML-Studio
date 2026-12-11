"""Acceptance tests for versioned quality and the training roadmap."""

from copy import deepcopy
import json
from itertools import count
from types import SimpleNamespace

import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.data_quality import ColumnPolicy, DriftPolicy, compare_versions
from studio.cli import main
from studio.datalake import DataLake
from studio.missingness import evaluate_imputation, reconstruct_with_neighbors, temporal_fill
from studio.monitor import monitor_model
from studio.scarcity import GenerationPolicy, ScarcityConfig, run_scarcity_experiment, verify_synthetic_artifact
from studio.trainer import Feature, TrainingConfig, train_baseline, verify_training_run
from studio.workflow import Objective, PlanStep, Workflow, grade_workflow, run_workflow


def rows_for(task="classification", count=80):
    return [
        {"event_day": f"2026-01-{index // 4 + 1:02d}", "measurement": index % 10 + index / 1000,
         "segment": ("a", "b")[index % 2], "noise": (index * 29) % 17,
         # Label noise (index % 7 == 0) keeps 'measurement' below the AUROC leakage bar.
         "outcome": int((index % 10 >= 5) != (index % 7 == 0)) if task == "classification" else 2 * (index % 10) + .2 * (index % 2)}
        for index in range(count)
    ]


def test_reference_compare_is_replayable_and_reports_typed_changes(tmp_path):
    lake = DataLake(tmp_path)
    lake.register_rows("sales", [{"volume": index + .25, "cost": index, "memo": "one"} for index in range(20)])
    lake.save_version("sales", [{"volume_m": index + 100.5, "cost": "not numeric", "extra": "two"} for index in range(20)])
    policy = DriftPolicy(columns={"volume": ColumnPolicy(aliases=["volume_m"], unit="litre")})
    candidate = DriftPolicy(columns={"volume_m": ColumnPolicy(unit="millilitre")})
    control = compare_versions(lake, "sales", reference_version=1, candidate_version=1, policy=policy)
    assert all(check["passed"] for check in control["checks"])
    args = dict(reference_version=1, candidate_version=2, policy=policy, candidate_policy=candidate)
    report = compare_versions(lake, "sales", **args)
    assert report == compare_versions(lake, "sales", **args)
    assert {check["details"] for check in report["checks"] if not check["passed"]} >= {
        "unit", "type", "missing_column", "reference_quantile_cdf", "new_column",
    }
    assert report["odcs"]["kind"] == "DataContract"
    assert report["openlineage"]


@pytest.mark.parametrize("strategy", ["random", "covariate", "gap"])
def test_masked_benchmark_uses_training_fill_and_tracks_missingness(strategy):
    training = [{"time": "2026-01-01", "x": 0, "signal": 0}]
    test = [{"time": f"2026-01-{index:02d}", "x": index, "signal": index} for index in range(2, 12)]
    test[0]["x"] = "?"
    result = evaluate_imputation(
        training, test, column="x", numeric=True, strategy=strategy, time_column="time",
        covariate="signal", seed=5, sentinels=("?",), fraction=.2,
    )
    assert result["training_fill"] == 0.
    assert result["original_mask"][0] == "sentinel"
    assert 0 not in result["masked_indices"]
    assert result["methods"]["training_statistic"]["filled"] == 2
    assert {"causal_past", "offline_linear"}.issubset(result["methods"])


def test_boosting_is_selected_and_replayed_on_a_nonlinear_task():
    pytest.importorskip("lightgbm")
    rows = [
        {"axis_x": x, "axis_y": y, "outcome": str(int(x * x + y * y > 40))}
        for x in range(-12, 13) for y in range(-12, 13)
    ]
    manifest = build_split_manifest("nonlinear_fixture", 1, rows, target="outcome", seed=7)
    config = TrainingConfig(task="classification", features=["axis_x", "axis_y"],
                            boosting=True, budget_seconds=60)
    result = train_baseline(rows, manifest, config)
    assert result["selected"] == "lightgbm"
    assert result["artifact"]["model"]["kind"] == "lightgbm"
    verify_training_run(rows, manifest, result)
    modified = deepcopy(result)
    modified["artifact"]["model"]["text"] = "invalid artifact"
    with pytest.raises(ValueError, match="fitted model"):
        verify_training_run(rows, manifest, modified)


def test_causal_imputation_never_observes_a_future_value_or_tied_peer():
    rows = [{"time": f"2026-01-0{point}"} for point in (1, 2, 2, 3)]
    assert temporal_fill(rows, [2., 100., None, 8.], time_column="time") == [2., 100., 2., 8.]
    assert temporal_fill(rows, [2., None, None, 8.], time_column="time", method="linear") == [2., 5., 5., 8.]
    assert temporal_fill(rows, [2., None, None, 80.], time_column="time") == [2., 2., 2., 80.]

    stations = [{"time": "2026-01-01", "site": name} for name in ("A", "B", "C")]
    assert reconstruct_with_neighbors(
        stations, [None, 4., 8.], time_column="time", group_column="site",
        neighbors={"A": {"B": 3., "C": 1.}},
    ) == [5., 4., 8.]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_baseline_is_independent_of_holdout_and_recomputes_reports(task):
    rows = rows_for(task)
    manifest = build_split_manifest("fixture", 1, rows, target="outcome", time_column="event_day")
    config = TrainingConfig(task=task, features=["measurement", "segment"], group_report="segment")
    report = train_baseline(rows, manifest, config)
    # Competition fix wave 1 (KC1): the default regression pool now carries the
    # regularized linear_cv candidate alongside the gradient-descent linear;
    # on this near-linear fixture it wins the inner MAE selection (the
    # classification pool is unchanged). Pinned deliberately to keep the
    # assertion strict about exactly which default-pool member ships.
    assert report["selected"] == ("linear" if task == "classification" else "linear_cv")
    verify_training_run(rows, manifest, report)
    tampered = deepcopy(report)
    tampered["test"]["predictions"][0] += 1
    with pytest.raises(ValueError, match="scores"):
        verify_training_run(rows, manifest, tampered)
    changed = deepcopy(rows)
    for index in manifest.test_indices:
        changed[index]["segment"] = "only in outer test"
        changed[index]["measurement"] *= 10
    new = build_split_manifest("fixture", 2, changed, target="outcome", time_column="event_day")
    second = train_baseline(changed, new, config)
    assert second["validation"] == report["validation"]
    assert second["artifact"] == report["artifact"]
    assert "only in outer test" not in str(second["artifact"])


def test_derived_features_refuse_unavailable_inputs_and_budget_keeps_naive(monkeypatch):
    rows = rows_for()
    manifest = build_split_manifest("fixture", 1, rows, target="outcome", time_column="event_day")
    config = TrainingConfig(task="classification", features=["measurement", "noise"], budget_seconds=.0001)
    clock = count()
    monkeypatch.setattr("studio.trainer.time", SimpleNamespace(monotonic=lambda: next(clock)))
    report = train_baseline(rows, manifest, config)
    assert report["selected"] == "naive"
    assert report["validation"][1]["status"] == "timed_out"
    unsafe = config.model_copy(update={
        "unavailable": ["noise"],
        "derived": [Feature(name="uses_noise", operation="lag", columns=["noise"])],
    })
    with pytest.raises(ValueError, match="excluded"):
        train_baseline(rows, manifest, unsafe)
    with pytest.raises(ValueError):
        Feature(name="lookahead", operation="future_rolling", columns=["measurement"])


def test_synthetic_arms_and_lineage_cannot_use_holdout_rows():
    rows = rows_for()
    split = build_split_manifest("fixture", 1, rows, target="outcome", time_column="event_day")
    training = TrainingConfig(task="classification", features=["measurement", "segment"])
    experiment = ScarcityConfig(scenario="small_dataset", generated_rows=16, seed=9,
                                generation_policy=GenerationPolicy(allowed_values={"segment": ["a", "b"]}))
    result = run_scarcity_experiment(rows, split, training, experiment)
    assert set(result["comparisons"]) == {"real_only", "resampled", "synthetic_only", "real_plus_synthetic"}
    assert result["synthetic"]["count"] == 16
    assert all(row["synthetic"] for row in result["synthetic"]["rows"])
    assert result["synthetic"]["source"] == split.train_hash
    assert result["holdout_rows"] == len(split.test_indices)
    verify_synthetic_artifact(rows, split, training, experiment, result["synthetic"])
    forged = {**result["synthetic"], "source": split.test_hash}
    with pytest.raises(ValueError, match="artifact"):
        verify_synthetic_artifact(rows, split, training, experiment, forged)
    changed = deepcopy(rows)
    for index in split.test_indices:
        changed[index]["measurement"] = 2000
    split2 = build_split_manifest("fixture", 2, changed, target="outcome", time_column="event_day")
    result2 = run_scarcity_experiment(changed, split2, training, experiment)
    assert result2["synthetic"] == result["synthetic"]


def test_workflow_checks_dependencies_and_uses_task_objective(tmp_path):
    lake = DataLake(tmp_path)
    lake.register_rows("fixture", rows_for())
    audit = run_workflow(lake, "fixture", 1, Workflow(objective=Objective(task="audit")))
    assert audit["status"] == "verified"
    assert set(audit["artifacts"]) == {"profile"}
    missing = Workflow(objective=Objective(task="predict"))
    assert run_workflow(lake, "fixture", 1, missing)["status"] == "needs_input"
    objective = Objective(task="predict", target="outcome", time_column="event_day",
                          training=TrainingConfig(task="classification", features=["measurement", "segment"]))
    config = Workflow(objective=objective)
    result = run_workflow(lake, "fixture", 1, config)
    assert result["status"] == "verified"
    assert grade_workflow(lake, "fixture", 1, result, task="predict")["complete"]
    corrupted = deepcopy(result)
    corrupted["artifacts"]["train"]["test"]["support"] = 999
    with pytest.raises(ValueError, match="digest"):
        grade_workflow(lake, "fixture", 1, corrupted, task="predict")
    assert result["artifacts"]["verify"]["verified"]
    assert result["attempts"][-1]["previous_hash"] == result["attempts"][-2]["entry_hash"]
    budget = run_workflow(lake, "fixture", 1, config.model_copy(update={"max_steps": 2}))
    assert budget["status"] == "incomplete"
    assert budget["attempts"][-1]["status"] == "budget_exhausted"
    with pytest.raises(ValueError, match="cycle"):
        run_workflow(lake, "fixture", 1, Workflow(objective=objective, steps=[
            PlanStep(id="a", action="profile", depends_on=["b"]),
            PlanStep(id="b", action="profile", depends_on=["a"]),
        ]))


def test_roadmap_cli_persists_and_replays_run_artifacts(tmp_path):
    lake_root = tmp_path / "lake"
    lake = DataLake(lake_root)
    lake.register_rows("fixture", rows_for())
    lake.save_version("fixture", rows_for())

    def cli(*args):
        assert main([*map(str, args), "--root", str(lake_root)]) == 0

    def save(name, value):
        output = tmp_path / name
        output.write_text(json.dumps(value), encoding="utf-8")
        return output

    manifest = tmp_path / "split.json"
    training = {"task": "classification", "features": ["measurement", "segment"], "discover": True}
    config = save("config.json", training)
    plan = save("plan.json", {"objective": {"task": "predict", "target": "outcome",
                                           "time_column": "event_day", "training": training}})
    scarcity = save("scarcity.json", {"scenario": "small_dataset", "generated_rows": 8})
    run = tmp_path / "model.json"
    synthetic = tmp_path / "synthetic.json"
    workflow = tmp_path / "workflow.json"
    cli("drift", "fixture", "--reference-version", 1, "--output", tmp_path / "drift.json")
    cli("prep", "split", "fixture", "--version", 1, "--target", "outcome", "--time-column", "event_day", "--output", manifest)
    cli("prep", "benchmark-imputation", "fixture", "--manifest", manifest, "--column", "measurement",
        "--strategy", "gap", "--output", tmp_path / "imputation.json")
    cli("train", "fixture", "--manifest", manifest, "--config", config, "--output", run)
    assert any(candidate["candidate"] == "discovered" for candidate in json.loads(run.read_text())["validation"])
    cli("train", "fixture", "--manifest", manifest, "--verify-run", run)
    cli("monitor", "fixture", "--manifest", manifest, "--training-run", run, "--version", 2)
    cli("scarcity", "fixture", "--manifest", manifest, "--training-config", config, "--config", scarcity, "--output", synthetic)
    cli("scarcity", "fixture", "--manifest", manifest, "--training-config", config, "--config", scarcity, "--verify-run", synthetic)
    cli("workflow", "fixture", "--plan", plan, "--output", workflow)
    cli("workflow", "fixture", "--plan", plan, "--verify-run", workflow)


def test_model_monitor_detects_prediction_shift_without_outcomes(tmp_path):
    lake = DataLake(tmp_path)
    lake.register_rows("fixture", rows_for())
    rows = lake.get_snapshot_rows("fixture", 1)
    manifest = build_split_manifest("fixture", 1, rows, target="outcome", time_column="event_day")
    config = TrainingConfig(task="classification", features=["measurement", "segment"])
    report = train_baseline(rows, manifest, config)
    updated = [{key: value for key, value in row.items() if key != "outcome"} for row in rows_for()]
    for row in updated:
        row["measurement"] = -10000
    lake.save_version("fixture", updated)
    result = monitor_model(lake, manifest, report, candidate_version=2)
    assert "prediction_drift" in result["alerts"]
    assert result["outcomes"]["status"] == "unavailable"
    assert result["outcomes"]["scores"] is None
