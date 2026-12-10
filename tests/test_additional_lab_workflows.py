"""Acceptance tests for the second lab research implementation."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Barrier

import pytest

from studio.cli import main
from studio.datalake import DataLake
from studio.forecast import ForecastPlan, benchmark_forecast, verify_forecast
from studio.graph_audit import GraphPlan, audit_graph, verify_graph
from studio.json_projection import ProjectionPlan, project_json, verify_projection
from studio.relational import RelationalPlan, build_relational_features, verify_relational_features


def _history(lake):
    anchors = [
        ("A", "2026-01-05"),
        ("A", "2026-01-03"),
        ("A", "2026-01-03T01:00:00+01:00"),
        ("", "2026-01-03"),
        ("B", "2026-01-05"),
        ("A", "2026-01-09"),
        ("X", "2026-01-05"),
    ]
    features = [
        ("A", "2026-01-02", "2026-01-04", "corrected"),
        ("A", "2026-01-02", "2026-01-02", "original"),
        ("A", "2026-01-05", "2026-01-04", "future"),
        ("A", "2026-01-01", "2026-01-05", "old revision"),
        ("B", "2026-01-04", "2026-01-05", "on cutoff"),
    ]
    lake.register_rows("anchors", [{"id": key, "predict_at": stamp, "target": i % 2}
                                    for i, (key, stamp) in enumerate(anchors)])
    rows = [{"entity": key, "event": event, "published": published, "feature": value}
            for key, event, published, value in features]
    lake.register_rows("history", rows)
    plan = RelationalPlan(
        anchor={"dataset": "anchors", "version": 1}, keys=["id"], prediction_time="predict_at",
        sources=[{"dataset": "history", "version": 1, "keys": ["entity"], "event_time": "event",
                  "available_time": "published", "fields": {"feature": "history_feature"},
                  "max_age_seconds": 259200}],
    )
    return rows, plan


def test_temporal_join_uses_historical_revisions_and_keeps_anchor_grain(tmp_path):
    lake = DataLake(tmp_path)
    rows, plan = _history(lake)
    artifact = build_relational_features(lake, plan)
    observed = [row["history_feature"] for row in artifact["rows"]]
    assert observed == ["corrected", "original", "original", None, "on cutoff", None, None]
    assert artifact["row_count"] == 7
    assert artifact["sources"][0]["match_indices"] == [0, 1, 1, None, 4, None, None]
    assert artifact["sources"][0]["unmatched"] == {"missing_anchor_key": 1, "stale_feature": 1, "no_eligible_feature": 1}
    assert [row["target"] for row in artifact["rows"]] == [str(i % 2) for i in range(7)]
    lake.save_version("history", [{**row, "feature": "changed"} if i == 2 else row for i, row in enumerate(rows)])
    assert verify_relational_features(lake, artifact) == artifact["rows"]
    changed = plan.model_copy(update={"sources": [plan.sources[0].model_copy(update={"version": 2})]})
    assert build_relational_features(lake, changed)["rows"] == artifact["rows"]
    edited = dict(artifact, output_hash="0" * 64)
    with pytest.raises(ValueError, match="replayed"):
        verify_relational_features(lake, edited)
    conflict = plan.sources[0].model_copy(update={"fields": {"feature": "target"}})
    with pytest.raises(ValueError, match="collide"):
        build_relational_features(lake, plan.model_copy(update={"sources": [conflict]}))


def test_duplicate_temporal_revision_is_refused(tmp_path):
    lake = DataLake(tmp_path)
    rows, plan = _history(lake)
    lake.save_version("history", [*rows, {**rows[0], "feature": "duplicate"}])
    source = plan.sources[0].model_copy(update={"version": 2})
    with pytest.raises(ValueError, match="duplicate"):
        build_relational_features(lake, plan.model_copy(update={"sources": [source]}))


def test_feature_mapping_order_round_trips_and_submicrosecond_delay_is_refused(tmp_path):
    lake = DataLake(tmp_path)
    rows, plan = _history(lake)
    lake.save_version("history", [{**row, "another": "secondary"} for row in rows])
    source = plan.sources[0].model_copy(update={"version": 2, "fields": {"feature": "z", "another": "a"}})
    plan = plan.model_copy(update={"sources": [source]})
    artifact = build_relational_features(lake, plan)
    assert list(artifact["rows"][0])[-2:] == ["a", "z"]
    assert verify_relational_features(lake, json.loads(json.dumps(artifact, sort_keys=True))) == artifact["rows"]
    rows[1]["published"] = "2026-01-03T00:00:00.000000001Z"
    lake.save_version("history", rows)
    source = source.model_copy(update={"version": 3, "fields": {"feature": "z"}})
    with pytest.raises(ValueError, match="invalid key or timestamp"):
        build_relational_features(lake, plan.model_copy(update={"sources": [source]}))


def test_concurrent_new_registration_preserves_winning_rows_and_provenance(tmp_path, monkeypatch):
    lake = DataLake(tmp_path)
    barrier = Barrier(2, timeout=10)
    orchestrate = DataLake._orchestrate

    def synchronized(name, rows, profile=None):
        barrier.wait()
        return orchestrate(name, rows, profile)

    monkeypatch.setattr(DataLake, "_orchestrate", staticmethod(synchronized))

    def register(marker):
        try:
            DataLake(tmp_path).register_rows("materialized", [{"marker": marker}], provenance={"marker": marker})
        except ValueError as error:
            assert "already registered" in str(error)
            return None
        return marker

    with ThreadPoolExecutor(max_workers=2) as pool:
        successes = [marker for marker in pool.map(register, ["winner_a", "winner_b"]) if marker]
    assert len(successes) == 1
    assert lake.get_snapshot_rows("materialized", 1) == [{"marker": successes[0]}]
    assert lake.get_profile("materialized").metadata["lake_materialization"] == {"marker": successes[0]}


def _projection():
    return ProjectionPlan(records=["payload", "events"], fields=[
        {"name": "asset", "path": ["meta", "id"], "kind": "string", "required": True},
        {"name": "height", "path": ["image", "shape", 0], "kind": "integer"},
    ])


def test_projection_requires_scalar_fields_and_pins_exact_source_bytes(tmp_path):
    path = tmp_path / "events.json"
    rows = [{"meta": {"id": "001"}, "image": {"shape": [480, 640]}},
            {"meta": {"id": "002"}, "image": {"shape": []}}]
    data = {"payload": {"events": rows}}
    path.write_text(json.dumps(data), encoding="utf-8")
    artifact = project_json(path, _projection())
    assert artifact["rows"] == [{"asset": "001", "height": 480}, {"asset": "002", "height": None}]
    assert artifact["null_counts"] == {"asset": 0, "height": 1}
    assert verify_projection(path, artifact) == artifact["rows"]
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="source"):
        verify_projection(path, artifact)
    rows[1]["image"]["shape"] = [[480]]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="scalar"):
        project_json(path, _projection())
    del rows[1]["meta"]["id"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="required"):
        project_json(path, _projection())
    with pytest.raises(ValueError):
        ProjectionPlan(records=["events", -1], fields=_projection().fields)


def _wave():
    return [{"at": (datetime(2026, 1, 1) + timedelta(hours=i)).isoformat(), "reading": [1, 3, 2][i % 3]}
            for i in range(12)]


def _forecast(version=1):
    return ForecastPlan(snapshot={"dataset": "wave", "version": version}, time_column="at", value_column="reading",
                        cadence_seconds=3600, season_steps=3, horizons=4)


def test_forecast_scores_paired_horizons_and_never_reads_future_to_predict(tmp_path):
    lake = DataLake(tmp_path)
    rows = _wave()
    lake.register_rows("wave", rows)
    report = benchmark_forecast(lake, _forecast())
    assert report["scored_window_count"] == 6
    assert report["windows"][0]["predictions"]["seasonal_naive"] == [1, 3, 2, 1]
    assert all(metric["mae"] == 0.0 for metric in report["metrics"]["seasonal_naive"])
    assert report["metrics"]["last_value"][0]["mae"] > 0
    verify_forecast(lake, report)
    rows[3]["reading"] = 999
    lake.save_version("wave", rows)
    changed = benchmark_forecast(lake, _forecast(2))
    assert changed["windows"][0]["predictions"] == report["windows"][0]["predictions"]
    assert changed["windows"][0]["actual"] != report["windows"][0]["actual"]
    with pytest.raises(ValueError, match="replayed"):
        verify_forecast(lake, dict(report, scored_window_count=0))
    lake.save_version("wave", rows[:3] + rows[4:])
    gaps = benchmark_forecast(lake, _forecast(3))
    assert gaps["skipped_windows"] == {"incomplete_actuals": 1, "incomplete_history": 3}
    assert gaps["scored_window_count"] == 2
    lake.save_version("wave", rows + [rows[0]])
    with pytest.raises(ValueError, match="duplicates"):
        benchmark_forecast(lake, _forecast(4))
    with pytest.raises(ValueError, match="max_windows"):
        benchmark_forecast(lake, _forecast().model_copy(update={"max_windows": 2}))


def test_forecast_selects_on_validation_with_configurable_cycle_history(tmp_path):
    lake = DataLake(tmp_path)
    start = datetime(2026, 1, 1)
    rows = [
        {"at": (start + timedelta(hours=index)).isoformat(), "reading": value}
        for index, value in enumerate([0, 10, 4, 14, 8, 18, 12, 22, 6, 16, 12, 22])
    ]
    lake.register_rows("wave", rows)
    settings = {
        "season_steps": 2, "horizons": 2, "seasonal_mean_cycles": 4,
        "selection_cutoff": rows[9]["at"],
    }
    plan = _forecast().model_copy(update=settings)
    report = benchmark_forecast(lake, plan)
    assert report["windows"][0]["predictions"]["seasonal_mean"] == [6, 16]
    assert report["selection"]["selected_method"] == "seasonal_mean"
    assert report["selection"]["validation_windows"] == 1
    assert report["selection"]["crossing_windows"] == 1
    assert report["selection"]["holdout_windows"] == 1
    verify_forecast(lake, report)

    rows[-1]["reading"] = 1000
    lake.save_version("wave", rows)
    changed = benchmark_forecast(lake, _forecast(2).model_copy(update=settings))
    assert changed["selection"]["validation_mae"] == report["selection"]["validation_mae"]
    assert changed["selection"]["holdout_metrics"] != report["selection"]["holdout_metrics"]

    insufficient = benchmark_forecast(lake, plan.model_copy(update={"selection_cutoff": rows[7]["at"]}))
    assert insufficient["selection"]["selected_method"] is None


def test_cli_saves_verifies_and_registers_materialized_rows(tmp_path):
    root = tmp_path / "lake"
    lake = DataLake(root)
    _, plan = _history(lake)
    lake.register_rows("wave", _wave())

    def file(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return str(path)

    def cli(*args):
        return main([*map(str, args), "--root", str(root)])

    configurations = [
        ("relate", [], plan.model_dump(mode="json"), "joined_data"),
        ("project-json", ["--source", file("input.json", {"payload": {"events": [
            {"meta": {"id": "1"}, "image": {"shape": [10]}},
        ]}})], _projection().model_dump(mode="json"), "projected_data"),
        ("forecast", [], _forecast().model_dump(mode="json"), None),
    ]
    for command, sources, config, destination in configurations:
        config_path = file(f"{command}-plan.json", config)
        artifact_path = tmp_path / f"{command}.json"
        assert cli(command, *sources, "--plan", config_path, "--output", artifact_path) == 0
        args = [command, *sources, "--verify-run", artifact_path]
        if destination:
            assert cli(*args, "--register-as", destination) == 0
            metadata = lake.get_profile(destination).metadata["lake_materialization"]
            assert metadata["output_hash"] == json.loads(artifact_path.read_text())["output_hash"]
            assert cli(*args, "--register-as", destination) == 1
            assert lake.latest_version(destination) == 1
        else:
            assert cli(*args) == 0


def test_graph_audit_is_typed_and_excludes_late_availability_from_history(tmp_path):
    lake = DataLake(tmp_path)
    lake.register_rows("nodes", [
        {"id": node, "type": kind}
        for node, kind in [("a", "user"), ("b", "user"), ("c", "item"), ("d", "item"), ("e", "item")]
    ])
    lake.register_rows("edges", [
        {"left": left, "right": right, "event": f"2026-01-0{event}", "available": f"2026-01-0{available}", "rel": "view"}
        for left, right, event, available in [
            ("a", "c", 1, 1), ("b", "d", 1, 4), ("a", "e", 3, 3), ("a", "c", 3, 3),
            ("a", "z", 1, 1), ("c", "a", 1, 1), ("a", "c", 1, 1),
        ]
    ])
    plan = GraphPlan(
        nodes={"dataset": "nodes", "version": 1}, edges={"dataset": "edges", "version": 1},
        node_id="id", node_type="type", source="left", destination="right", relation="rel",
        event_time="event", available_time="available", cutoff="2026-01-03", relation_types={"view": ["user", "item"]},
    )
    artifact = audit_graph(lake, plan)
    assert artifact["history_edges"] == 1
    assert artifact["evaluation_edges"] == 3
    assert artifact["cohorts"] == {"seen_seen": 1, "seen_new": 1, "new_new": 1}
    assert artifact["issue_counts"] == {"unknown_endpoint": 1, "endpoint_type_mismatch": 1, "duplicate_edge": 1}
    verify_graph(lake, artifact)
    with pytest.raises(ValueError, match="replayed"):
        verify_graph(lake, dict(artifact, history_edges=7))
    plan_path = tmp_path / "graph-plan.json"
    report_path = tmp_path / "graph-report.json"
    plan_path.write_text(plan.model_dump_json(), encoding="utf-8")
    assert main(["graph-audit", "--plan", str(plan_path), "--output", str(report_path), "--root", str(tmp_path)]) == 0
    assert main(["graph-audit", "--verify-run", str(report_path), "--root", str(tmp_path)]) == 0
