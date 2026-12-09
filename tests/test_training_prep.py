"""Regression checks for partition membership and training-only fitted state."""

import json

import pytest
from fastapi.testclient import TestClient

from libs.harness_core.fitted_imputation import apply_fitted_imputation, fit_imputation
from libs.harness_core.training_split import SplitManifest, build_split_manifest, verify_split_manifest
from services.orchestrator_service.app import app
from studio.cli import main
from studio.datalake import DataLake


def test_grouped_time_split_keeps_ties_and_accounts_for_exclusions():
    rows = [
        {"entity": "A", "time": "2026-01-01", "label": 0},
        {"entity": "A", "time": "2026-01-02", "label": 1},
        {"entity": "B", "time": "2026-01-03T00:00:00Z", "label": 1},
        {"entity": "B", "time": "2026-01-02T19:00:00-05:00", "label": 0},
        {"entity": "crossing", "time": "2026-01-01", "label": 0},
        {"entity": "crossing", "time": "2026-01-04", "label": 1},
        {"entity": "gap", "time": "2026-01-02T23:00:00Z", "label": 1},
        {"entity": "bad-time", "time": "unknown", "label": 1},
        {"entity": None, "time": "2026-01-05", "label": 0},
    ]
    manifest = build_split_manifest(
        "panel", 1, rows, target="label", group_column="entity", time_column="time",
        cutoff="2026-01-03", gap_seconds=3600,
    )
    assert manifest.train_indices == [0, 1]
    assert manifest.test_indices == [2, 3]
    assert manifest.excluded == {
        4: "crossing_group", 5: "crossing_group", 6: "cutoff_gap",
        7: "invalid_time", 8: "invalid_group",
    }
    replay = SplitManifest.model_validate_json(manifest.model_dump_json())
    verify_split_manifest(replay, rows, dataset="panel", version=1)
    with pytest.raises(ValueError, match="hash"):
        verify_split_manifest(replay.model_copy(update={"test_indices": [2, 4]}), rows)


@pytest.mark.parametrize("group_column", [None, "entity"])
def test_seeded_split_replays_and_partitions_every_row(group_column):
    rows = [{"entity": index // 2, "label": index % 2} for index in range(12)]
    manifest = build_split_manifest("data", 1, rows, target="label", group_column=group_column, seed=13)
    assert manifest == build_split_manifest("data", 1, rows, target="label", group_column=group_column, seed=13)
    assert sorted(manifest.train_indices + manifest.test_indices) == list(range(len(rows)))
    if group_column:
        training_entities = {rows[index][group_column] for index in manifest.train_indices}
        testing_entities = {rows[index][group_column] for index in manifest.test_indices}
        assert training_entities.isdisjoint(testing_entities)


def test_train_only_fill_is_unchanged_by_test_values():
    rows = [
        {"day": "2026-01-01", "amount": "2", "only_test": None, "label": 0},
        {"day": "2026-01-02", "amount": "4", "only_test": None, "label": 1},
        {"day": "2026-01-02", "amount": None, "only_test": None, "label": 1},
        {"day": "2026-01-03", "amount": "300", "only_test": "90", "label": 0},
        {"day": "2026-01-04", "amount": None, "only_test": None, "label": 1},
    ]
    altered = [*rows[:3], {**rows[3], "amount": "9000"}, rows[4]]
    manifest = build_split_manifest("loans", 1, rows, target="label", time_column="day", cutoff="2026-01-03")
    altered_manifest = build_split_manifest("loans", 2, altered, target="label", time_column="day", cutoff="2026-01-03")
    columns = ["amount", "only_test"]
    state = fit_imputation(rows, manifest, columns=columns, statistic="mean")
    assert state == fit_imputation(altered, altered_manifest, columns=columns, statistic="mean")
    assert state.fill_values == {"amount": 3.0}
    assert state.unresolved_columns == ["only_test"]
    assert apply_fitted_imputation(rows, manifest, state, partition="train")[-1]["amount"] == 3.0
    test_rows = apply_fitted_imputation(rows, manifest, state, partition="test")
    assert test_rows == [rows[3], {**rows[4], "amount": 3.0}]
    assert rows[4]["amount"] is None
    with pytest.raises(ValueError, match="target or split key"):
        fit_imputation(rows, manifest, columns=["label"], statistic="mean")
    with pytest.raises(ValueError, match="source hash"):
        fit_imputation(altered, manifest, columns=columns, statistic="mean")


def test_training_cli_reads_old_version_and_checks_tampered_fit(tmp_path, capsys):
    lake_root = tmp_path / "lake"
    lake = DataLake(lake_root)
    lake.register_rows("loans", [
        {"day": "2026-01-01", "amount": 2, "label": 0},
        {"day": "2026-01-02", "amount": 4, "label": 1},
        {"day": "2026-01-03", "amount": None, "label": 0},
    ])

    def cli(*args):
        return main(["prep", *map(str, args), "--root", str(lake_root)])

    split_path = tmp_path / "split.json"
    result_args = ["split", "loans", "--target", "label", "--time-column", "day", "--output", split_path]
    assert cli(*result_args) == 0
    original_split = split_path.read_bytes()
    assert cli(*result_args) == 1
    assert split_path.read_bytes() == original_split
    lake.save_version("loans", [{"day": "2026-01-04", "amount": "new", "label": 1}])

    fit_path = tmp_path / "imputation.json"
    assert cli("fit-imputer", "loans", "--manifest", split_path, "--columns", "amount", "--output", fit_path) == 0
    output_path = tmp_path / "test.json"
    assert cli(
        "apply-imputer", "loans", "--manifest", split_path, "--state", fit_path,
        "--partition", "test", "--output", output_path,
    ) == 0
    assert json.loads(output_path.read_text()) == [{"day": "2026-01-03", "amount": 3.0, "label": "0"}]
    capsys.readouterr()
    verify_args = ["verify-training", "loans", "--manifest", split_path]
    assert cli(*verify_args, "--state", fit_path) == 0
    assert json.loads(capsys.readouterr().out)["evidence"]["dataset_version"] == 1
    assert cli(*verify_args, "--require-imputer") == 1
    assert json.loads(capsys.readouterr().out)["status"] == "unverifiable"

    tampered = json.loads(fit_path.read_text())
    tampered["fill_values"]["amount"] = 1000
    fit_path.write_text(json.dumps(tampered))
    assert cli(*verify_args, "--state", fit_path) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "rejected"


def test_verify_endpoint_replays_training_artifacts_when_requested():
    rows = [{"amount": index, "label": index % 2} for index in range(8)]
    manifest = build_split_manifest("training", 1, rows, target="label", seed=3)
    state = fit_imputation(rows, manifest, columns=["amount"], statistic="median")
    request = {"industry": "general", "dataset_name": "training", "sample_rows": rows, "agent_report": {}}
    client = TestClient(app)

    def statuses(evidence):
        response = client.post("/verify", json={**request, "execution_evidence": evidence})
        assert response.status_code == 200
        return [claim["status"] for claim in response.json()["claims"] if claim["claim_type"] == "training_execution"]

    assert statuses(None) == []
    assert statuses({"verify_imputation": True}) == ["unverifiable"]
    evidence = {"split_manifest": manifest.model_dump(mode="json"), "fitted_imputation": state.model_dump(mode="json")}
    assert statuses(evidence) == ["verified"]
    evidence["fitted_imputation"]["fill_values"]["amount"] = 1000
    assert statuses(evidence) == ["rejected"]
