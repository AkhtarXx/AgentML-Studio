"""Opt-in contract test for a real Snowflake or Databricks SQL warehouse."""

import json
import os

import pytest

from studio.datalake import DataLake
from studio.warehouse import _read_rows, load_job, sync_job
from studio.warehouse_catalog import open_catalog
from studio.workflow import Workflow, grade_workflow, run_workflow


@pytest.mark.parametrize("provider", ["snowflake", "databricks"])
def test_live_warehouse_catalog_refresh_and_training(provider, tmp_path):
    setting = f"STUDIO_LIVE_{provider.upper()}"
    raw = os.environ.get(setting)
    if raw is None:
        pytest.skip(f"Set {setting} to enable this live test")
    case = json.loads(raw)
    job = load_job(case["config"], case["job"])
    assert job.provider == provider
    namespace = case["catalog"], case["schema"], case["table"]
    lake = DataLake(root=tmp_path / "lake")

    with open_catalog(job) as catalog:
        assert catalog.check()["status"] == "connected"
        assert namespace[0] in catalog.catalogs()
        assert namespace[1] in catalog.schemas(namespace[0])
        assert namespace[2] in {item["name"] for item in catalog.tables(*namespace[:2])}
        columns = {column["name"] for column in catalog.describe(*namespace)}
        assert set(case["features"] + [case["target"]]) <= columns
        assert 1 <= len(catalog.preview(*namespace, limit=3, columns=case["features"])["rows"]) <= 3

        def sync(candidate):
            return sync_job(lake, case["job"], candidate,
                            read_rows=lambda: _read_rows(candidate, lambda _: catalog.connection))

        first = sync(job)
        second = sync(job)
        assert first["version"] == 1 and second["version"] == 2
        assert first["row_count"] >= 20 and second["row_count"] >= 20
        assert len(lake.get_snapshot_rows(job.dataset, 1)) == first["row_count"]
        assert len(lake.get_snapshot_rows(job.dataset, 2)) == second["row_count"]
        assert lake.get_profile(job.dataset).metadata["lake_materialization"]["provider"] == provider

        with pytest.raises(ValueError, match="row limit"):
            sync(job.model_copy(update={"max_rows": 1}))
        with pytest.raises(ValueError, match="returned zero rows"):
            sync(job.model_copy(update={"sql": "SELECT 1 AS x WHERE 1 = 0"}))
        with pytest.raises(ValueError, match="one read query"):
            sync(job.model_copy(update={"sql": "SELECT 1; SELECT 2"}))
        assert lake.latest_version(job.dataset) == 2

    workflow = Workflow.model_validate({"objective": {
        "task": "predict", "target": case["target"],
        "training": {"task": "regression", "features": case["features"]},
    }})
    result = run_workflow(lake, job.dataset, 2, workflow)
    assert result["status"] == "verified", result
    graded = grade_workflow(lake, job.dataset, 2, result, task="predict")
    assert graded["complete"] and not graded["silent_failure"], graded
