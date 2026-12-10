import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from studio.cli import main
from studio.datalake import DataLake
from studio.warehouse import DatabricksBrowser, load_job
from studio.warehouse_catalog import WarehouseCatalog, select_table


class MetadataConnection:
    descriptions = {
        "snowflake": (["name", "type", "kind"], [("x", "NUMBER", "COLUMN"), ("y", "NUMBER", "COLUMN")]),
        "databricks": (["col_name", "data_type"], [("x", "int"), ("y", "int"), ("", "")]),
    }

    def __init__(self, provider):
        self.provider = provider
        self.statements = []
        self.closed = False

    def cursor(self):
        return MetadataCursor(self)

    def close(self):
        self.closed = True


class MetadataCursor:
    def __init__(self, parent):
        self.parent = parent

    def execute(self, statement):
        self.parent.statements.append(statement)
        sql = statement.split()
        if sql[0] == "DESCRIBE":
            columns, rows = self.parent.descriptions[self.parent.provider]
        elif sql[:2] == ["SHOW", "CATALOGS"]:
            columns, rows = ["catalog"], [("analytics",)]
        elif sql[:2] == ["SHOW", "DATABASES"]:
            columns, rows = ["name"], [("analytics",)]
        elif sql[:2] == ["SHOW", "SCHEMAS"]:
            columns, rows = (["name"] if self.parent.provider == "snowflake" else ["databaseName"]), [("default",)]
        elif sql[:2] == ["SHOW", "OBJECTS"]:
            columns, rows = ["name", "kind"], [("sales", "TABLE"), ("summary", "VIEW")]
        elif sql[:2] == ["SHOW", "TABLES"]:
            columns, rows = ["tableName", "isTemporary"], [("sales", False), ("temp", True)]
        elif sql[:2] == ["SHOW", "VIEWS"]:
            columns, rows = ["viewName", "isTemporary"], [("summary", False)]
        elif statement.startswith("SELECT 1 AS"):
            columns, rows = ["studio_connection_test"], [(1,)]
        else:
            assert sql[0] == "SELECT", statement
            cap = None
            if ") AS studio_capped LIMIT " in statement:  # server-side row cap from _dbapi
                cap = int(sql[-1])
                statement = statement[len("SELECT * FROM ("):statement.rindex(") AS studio_capped")]
                sql = statement.split()
            count = int(sql[-1]) if "LIMIT" in sql else 12
            count = count if cap is None else min(count, cap)
            columns, rows = ["x", "y"], [(x, 3 * x + 8) for x in range(count)]
        self.description = [(name,) for name in columns]
        self.rows = iter(rows)

    def fetchmany(self, count):
        from itertools import islice

        return list(islice(self.rows, count))

    def close(self):
        pass


@pytest.mark.parametrize("provider", ["snowflake", "databricks"])
def test_browser_setup_imports_and_reloads_the_generated_job(provider, tmp_path, monkeypatch, capsys):
    pytest.importorskip("sqlglot")
    from studio import warehouse

    calls = []

    def connect(**options):
        connection = MetadataConnection(provider)
        calls.append((options, connection))
        return connection

    monkeypatch.setattr(warehouse, "import_module", lambda name: SimpleNamespace(connect=connect))
    target = tmp_path / "jobs.json"
    lake_root = tmp_path / "lake"
    args = ["warehouse-connect", provider, "setup", "--interactive", "--import",
            "--output", str(target), "--root", str(lake_root)]
    if provider == "snowflake":
        args += ["--account", "example-account", "--role", "READ_ROLE", "--compute", "TEST_WH"]
    else:
        args += ["--hostname", "https://example.cloud.databricks.com/", "--http-path", "/sql/1.0/warehouses/abc"]
    answers = iter(["1", "1", "1", "sales_lake"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert main(args) == 0
    job = load_job(target, "sales_lake")
    assert job.connection_env is None
    assert job.browser_connection.provider == provider
    assert calls[0][1].closed
    assert len(calls) == 1
    assert all("authenticator" not in key and "token" not in key for key in job.browser_connection.model_dump())
    assert DataLake(root=lake_root).latest_version("sales_lake") == 1
    assert main(["warehouse-sync", "sales_lake", "--config", str(target), "--root", str(lake_root)]) == 0
    assert len(calls) == 2
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["version"] == 2
    original = target.read_bytes()
    assert main(args) == 1
    assert target.read_bytes() == original


@pytest.mark.parametrize("provider", ["snowflake", "databricks"])
def test_exploration_returns_metadata_and_bounded_preview(provider):
    connection = MetadataConnection(provider)
    catalog = WarehouseCatalog(provider, connection)
    assert catalog.check()["status"] == "connected"
    assert catalog.catalogs() == ["analytics"]
    assert catalog.schemas("analytics") == ["default"]
    assert catalog.tables("analytics", "default") == [
        {"name": "sales", "kind": "table"}, {"name": "summary", "kind": "view"},
    ]
    assert [column["name"] for column in catalog.describe("analytics", "default", "summary")] == ["x", "y"]
    assert catalog.preview("analytics", "default", "summary", 2)["rows"] == [[0, 8], [1, 11]]
    with pytest.raises(ValueError, match="Preview limit"):
        catalog.preview("analytics", "default", "summary", 101)


def test_literal_identifier_and_restricted_browser_endpoint():
    assert select_table("snowflake", "db", "schema", 'table"name', ["a.b"]) == (
        'SELECT "a.b" FROM "db"."schema"."table""name"'
    )
    assert select_table("databricks", "db", "schema", "table`name", [" a "]) == (
        "SELECT ` a ` FROM `db`.`schema`.`table``name`"
    )
    with pytest.raises(ValueError, match="Server Hostname"):
        DatabricksBrowser(hostname="https://example.cloud.databricks.com@elsewhere.example",
                          http_path="/sql/1.0/warehouses/abc")


def test_databricks_catalog_without_show_views_keeps_visible_relations(monkeypatch):
    from studio.warehouse_catalog import WarehouseOperationError

    catalog = WarehouseCatalog("databricks", MetadataConnection("databricks"))
    original = catalog.query

    def query(statement):
        if statement.startswith("SHOW VIEWS"):
            raise WarehouseOperationError("Catalog does not support the view listing operation")
        return original(statement)

    monkeypatch.setattr(catalog, "query", query)
    assert catalog.tables("analytics", "default") == [{"name": "sales", "kind": "relation"}]


def test_one_session_runs_custom_query_setup_refresh_and_workflow(tmp_path, monkeypatch, capsys):
    pytest.importorskip("sqlglot")
    from studio import warehouse

    monkeypatch.chdir(tmp_path)
    connection = MetadataConnection("snowflake")
    calls = []

    def connect(**options):
        calls.append(options)
        return connection

    monkeypatch.setattr(warehouse, "import_module", lambda name: SimpleNamespace(connect=connect))
    Path("preview.sql").write_text("SELECT x, y LIMIT 2")
    Path("train.sql").write_text("SELECT x, y LIMIT 24")
    Path("plan.json").write_text(json.dumps({"objective": {
        "task": "predict", "target": "y", "training": {"task": "regression", "features": ["x"]},
    }}))
    Path("commands.txt").write_text(
        "catalogs\n"
        "query preview.sql --limit 2\n"
        "setup --sql-file train.sql --dataset sales --output jobs.json --import\n"
        "sync jobs.json sales\n"
        "profile sales\n"
        "workflow sales --plan plan.json --version 2 --output run.json\n"
        "workflow sales --plan plan.json --version 2 --verify-run run.json\n"
    )
    assert main(["warehouse-connect", "snowflake", "session", "--account", "example-account",
                 "--role", "READ_ROLE", "--compute", "TEST_WH", "--commands", "commands.txt",
                 "--root", str(tmp_path / "lake"), "--json"]) == 0
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert messages[2] == [{"x": 0, "y": 8}, {"x": 1, "y": 11}]
    assert messages[3]["snapshot"]["version"] == 1
    assert messages[4]["version"] == 2
    assert messages[-1]["status"] == "verified"
    assert len(calls) == 1 and connection.closed
