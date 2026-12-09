import json
import sqlite3
from decimal import Decimal
from types import SimpleNamespace

import pytest

from studio.cli import main
from studio.datalake import DataLake
from studio.mcp_server import StudioMCP
from studio.warehouse import WarehouseJob, _read_rows, sync_job
from studio.workflow import Workflow, run_workflow


@pytest.fixture(autouse=True)
def sql_parser():
    pytest.importorskip("sqlglot")


def configuration(tmp_path, monkeypatch):
    database = tmp_path / "source.db"
    with sqlite3.connect(database) as conn:
        conn.execute("CREATE TABLE demand (id INTEGER, units INTEGER, sales INTEGER)")
        conn.executemany("INSERT INTO demand VALUES (?, ?, ?)", [(i, i + 1, 2 * i + 3) for i in range(48)])
    monkeypatch.setenv("AGENTML_TEST_WAREHOUSE", json.dumps({"path": str(database)}))
    config = tmp_path / "jobs.json"
    config.write_text(json.dumps({"daily": dict(provider="sqlite", dataset="sales", sql="SELECT * FROM demand ORDER BY id",
                                               connection_env="AGENTML_TEST_WAREHOUSE")}))
    return database, config


def test_real_sql_engine_cli_refresh_mcp_and_training(tmp_path, monkeypatch, capsys):
    database, config = configuration(tmp_path, monkeypatch)
    root = tmp_path / "lake"
    assert main(["warehouse-sync", "daily", "--config", str(config), "--root", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["version"] == 1
    with sqlite3.connect(database) as conn:
        conn.execute("INSERT INTO demand VALUES (99, 100, 201)")
    monkeypatch.setenv("STUDIO_WAREHOUSE_CONFIG", str(config))
    server = StudioMCP(root=root)
    listing = server.handle_message('{"jsonrpc":"2.0","id":1,"method":"tools/list"}')
    assert any(tool["name"] == "sync_warehouse" for tool in listing["result"]["tools"])
    rejected = server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                                "params": {"name": "sync_warehouse",
                                                           "arguments": {"job": "daily", "sql": "SELECT 1"}}}))
    assert rejected["error"]["code"] == -32602
    reply = server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                             "params": {"name": "sync_warehouse", "arguments": {"job": "daily"}}}))
    assert json.loads(reply["result"]["content"][0]["text"])["version"] == 2
    lake = DataLake(root=root)
    assert len(lake.get_snapshot_rows("sales", 1)) == 48
    assert len(lake.get_snapshot_rows("sales", 2)) == 49
    result = run_workflow(lake, "sales", 2, Workflow.model_validate({"objective": {
        "task": "predict", "target": "sales", "training": {"task": "regression", "features": ["units"]},
    }}))
    assert result["status"] == "verified", result
    provenance = lake.get_profile("sales").metadata["lake_materialization"]
    assert provenance["warehouse_job"] == "daily"
    assert "SELECT" not in str(provenance)


@pytest.mark.parametrize("provider", ["snowflake", "redshift", "databricks"])
def test_dbapi_adapters_use_driver_options_and_fetch_result(monkeypatch, tmp_path, provider):
    from studio import warehouse

    source = sqlite3.connect(tmp_path / "driver.db")
    calls = []

    def connect(**options):
        calls.append(options)
        return source

    def driver(module):
        assert module == warehouse.DRIVERS[provider]
        return SimpleNamespace(connect=connect)

    monkeypatch.setattr(warehouse, "import_module", driver)
    monkeypatch.setenv("WAREHOUSE_TEST_JSON", '{"token": "example"}')
    job = WarehouseJob(provider=provider, dataset="example", sql="SELECT 12 AS value",
                       connection_env="WAREHOUSE_TEST_JSON")
    assert sync_job(DataLake(root=tmp_path / "lake"), "sample", job)["row_count"] == 1
    assert calls == [{"token": "example"}]
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        source.cursor()


def test_exact_decimal_values_remain_numeric_in_lake(tmp_path):
    from studio.warehouse import _serialized

    values = [Decimal("-283.84"), Decimal("4.20"), Decimal("100000000000000000000.0001")]
    lake = DataLake(root=tmp_path)
    lake.register_rows("decimals", [{"amount": _serialized(value)} for value in values])
    stored = lake.get_snapshot_rows("decimals", 1)
    assert [Decimal(row["amount"]) for row in stored] == values
    assert _serialized(Decimal("NaN")) is None


@pytest.mark.parametrize("budget", [None, 1000])
def test_bigquery_adapter_and_row_budget(tmp_path, monkeypatch, budget):
    bigquery = pytest.importorskip("google.cloud.bigquery")

    calls = {}

    class Client:
        def __init__(self, **options):
            calls["connection"] = options

        def close(self):
            calls["closed"] = True

        def query(self, sql, job_config):
            calls["bytes"] = job_config.maximum_bytes_billed
            if budget is None:
                assert "maximumBytesBilled" not in job_config.to_api_repr()["query"]
            calls["sql"] = sql
            return self

        def result(self, max_results):
            calls["max_results"] = max_results
            return type("Rows", (list,), {"schema": [SimpleNamespace(name="value")]})([(12,)])

    monkeypatch.setattr(bigquery, "Client", Client)
    monkeypatch.setenv("WAREHOUSE_TEST_JSON", '{"project":"example"}')
    job = WarehouseJob(provider="bigquery", dataset="example", sql="SELECT 12 AS value",
                       connection_env="WAREHOUSE_TEST_JSON", max_rows=1, maximum_bytes_billed=budget)
    assert sync_job(DataLake(root=tmp_path / "lake"), "sample", job)["row_count"] == 1
    assert calls == {"bytes": budget, "sql": job.sql, "max_results": 2, "closed": True,
                     "connection": {"project": "example"}}


def test_rejected_refresh_preserves_existing_snapshot(tmp_path, monkeypatch):
    _, config = configuration(tmp_path, monkeypatch)
    from studio.warehouse import load_job

    job = load_job(config, "daily")
    lake = DataLake(root=tmp_path / "lake")
    sync_job(lake, "daily", job)
    with pytest.raises(ValueError, match="row limit"):
        sync_job(lake, "daily", job.model_copy(update={"max_rows": 5}))
    with pytest.raises(ValueError, match="owned"):
        sync_job(lake, "different", job)
    for bad in ("SELECT 1; DELETE FROM demand", "WITH gone AS (DELETE FROM demand RETURNING *) SELECT * FROM gone"):
        with pytest.raises(ValueError, match="one read query"):
            _read_rows(job.model_copy(update={"sql": bad}))
    assert lake.latest_version("sales") == 1


def test_repeated_cli_refresh_appends_version_on_each_run(tmp_path, monkeypatch, capsys):
    _, config = configuration(tmp_path, monkeypatch)
    intervals = []
    monkeypatch.setattr("time.sleep", intervals.append)
    assert main(["warehouse-sync", "daily", "--config", str(config), "--root", str(tmp_path / "lake"),
                 "--runs", "2", "--interval", "30"]) == 0
    assert [json.loads(line)["version"] for line in capsys.readouterr().out.splitlines()] == [1, 2]
    assert intervals == [30]


@pytest.mark.parametrize("provider", ["databricks", "snowflake"])
def test_bounded_cloud_refresh_reuses_one_connection(provider, tmp_path, monkeypatch, capsys):
    from studio import warehouse

    config = tmp_path / "jobs.json"
    config.write_text(json.dumps({"daily": {
        "provider": provider, "dataset": "sales", "sql": "SELECT 1 AS units",
        "connection_env": "WAREHOUSE_TEST_JSON",
    }}))
    monkeypatch.setenv("WAREHOUSE_TEST_JSON", "{}")
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = []
    connection = sqlite3.connect(":memory:")

    def connect(job, options):
        calls.append(job.provider)
        return connection

    monkeypatch.setattr(warehouse, "_connect_dbapi", connect)
    assert main(["warehouse-sync", "daily", "--config", str(config), "--root", str(tmp_path / "lake"),
                 "--runs", "2", "--interval", "1"]) == 0
    assert [json.loads(line)["version"] for line in capsys.readouterr().out.splitlines()] == [1, 2]
    assert calls == [provider]
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.cursor()


def test_refresh_conflict_cannot_overwrite_a_concurrent_version(tmp_path, monkeypatch):
    from studio import warehouse

    _, config = configuration(tmp_path, monkeypatch)
    job = warehouse.load_job(config, "daily")
    lake = DataLake(root=tmp_path / "lake")
    sync_job(lake, "daily", job)

    def concurrent_save(_):
        lake.save_version("sales", [{"id": 99, "units": 101, "sales": 201}])
        return [{"id": 10, "units": 11, "sales": 13}]

    monkeypatch.setattr(warehouse, "_read_rows", concurrent_save)
    with pytest.raises(ValueError, match="version changed"):
        sync_job(lake, "daily", job)
    assert lake.latest_version("sales") == 2
    assert lake.get_snapshot_rows("sales", 2)[0]["id"] == "99"


def test_watch_returns_interrupt_code_and_preserves_completed_ingest(tmp_path, monkeypatch, capsys):
    _, config = configuration(tmp_path, monkeypatch)

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr("time.sleep", interrupt)
    args = ["warehouse-sync", "daily", "--config", str(config), "--root", str(tmp_path / "lake"), "--watch"]
    assert main(args) == 130
    assert json.loads(capsys.readouterr().out)["version"] == 1
