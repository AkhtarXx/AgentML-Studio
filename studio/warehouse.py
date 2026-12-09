"""Materialize operator-configured warehouse queries into versioned datasets."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import time
from decimal import Decimal
from importlib import import_module
from itertools import islice
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from libs.harness_core.tabular_io import DEFAULT_MAX_ROWS


CONFIG_ENV = "STUDIO_WAREHOUSE_CONFIG"
DRIVERS = {"snowflake": "snowflake.connector", "redshift": "redshift_connector",
           "databricks": "databricks.sql"}


class DatabricksBrowser(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    provider: Literal["databricks"] = "databricks"
    hostname: str
    http_path: str = Field(pattern=r"^/sql/1[.]0/warehouses/[a-fA-F0-9]+$")

    @field_validator("hostname")
    @classmethod
    def normalize_hostname(cls, value: str) -> str:
        url = urlsplit(value if "://" in value else f"https://{value}")
        host = url.hostname or ""
        domains = (".cloud.databricks.com", ".azuredatabricks.net", ".gcp.databricks.com")
        if (url.scheme != "https" or url.netloc.lower() != host or url.path not in ("", "/")
                or url.query or url.fragment or not host.endswith(domains)):
            raise ValueError("Enter the HTTPS Server Hostname from Databricks Connection details")
        return host

    def options(self) -> dict:
        return {"server_hostname": self.hostname, "http_path": self.http_path, "auth_type": "databricks-oauth"}


class SnowflakeBrowser(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    provider: Literal["snowflake"] = "snowflake"
    account: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    role: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_$]*$")
    compute: str = Field(min_length=1)
    user: str | None = None

    def options(self) -> dict:
        options = {"account": self.account, "role": self.role, "warehouse": self.compute,
                   "authenticator": "OAUTH_AUTHORIZATION_CODE", "oauth_scope": f"session:role:{self.role}"}
        if self.user:
            options["user"] = self.user
        return options


BrowserConnection = Annotated[DatabricksBrowser | SnowflakeBrowser, Field(discriminator="provider")]


class WarehouseJob(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    provider: Literal["bigquery", "snowflake", "redshift", "databricks", "sqlite"]
    dataset: str
    sql: str = Field(min_length=1)
    connection_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    browser_connection: BrowserConnection | None = None
    max_rows: int = Field(default=DEFAULT_MAX_ROWS, ge=1)
    maximum_bytes_billed: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def check_connection(self):
        if bool(self.connection_env) == bool(self.browser_connection):
            raise ValueError("Set either connection_env or browser_connection")
        if self.browser_connection and self.browser_connection.provider != self.provider:
            raise ValueError("The browser connection provider must match the job provider")
        return self


def load_job(path: str | Path, name: str) -> WarehouseJob:
    try:
        jobs = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return WarehouseJob.model_validate(jobs[name])
    except (OSError, ValueError, TypeError, KeyError):
        raise ValueError("Warehouse configuration is unreadable or the requested job is invalid") from None


def _connection_options(job: WarehouseJob) -> dict:
    if job.browser_connection:
        return job.browser_connection.options()
    try:
        values = json.loads(os.environ[job.connection_env])
    except (KeyError, ValueError):
        raise ValueError(f"Set {job.connection_env} to the driver's connection options JSON") from None
    if not isinstance(values, dict):
        raise ValueError(f"{job.connection_env} must contain a JSON object")
    return values


def _validate_query(job: WarehouseJob) -> None:
    try:
        from sqlglot import exp, parse
        from sqlglot.errors import SqlglotError
    except ImportError:
        raise ValueError("Install the Studio warehouse extra to validate warehouse SQL") from None
    try:
        statements = parse(job.sql, read=job.provider)
    except SqlglotError:
        raise ValueError("Warehouse SQL could not be parsed for its configured dialect") from None
    if (len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.SetOperation))
            or any(isinstance(node, (exp.DDL, exp.DML, exp.Into, exp.Command, exp.Lock))
                   for node in statements[0].walk())):
        raise ValueError("Warehouse jobs require one read query (SELECT, CTE or set operation)")


def _serialized(value):
    if isinstance(value, Decimal):
        return format(value, "f") if value.is_finite() else None
    if isinstance(value, time):
        return value.isoformat()
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, default=_json_value, sort_keys=True)
    return value


def _json_value(value):
    return _serialized(value) if isinstance(value, bytes) else str(value)


@dataclass
class _QueryResult:
    columns: list[str]
    values: list


def _bigquery(job, options):
    from google.cloud import bigquery

    with closing(bigquery.Client(**options)) as client:
        config = bigquery.QueryJobConfig(use_legacy_sql=False)
        if job.maximum_bytes_billed is not None:
            config.maximum_bytes_billed = job.maximum_bytes_billed
        result = client.query(job.sql, job_config=config).result(max_results=job.max_rows + 1)
        return _QueryResult([column.name for column in result.schema], list(islice(result, job.max_rows + 1)))


def _connect_dbapi(job, options):
    if job.provider == "sqlite":
        uri = Path(options["path"]).resolve().as_uri() + "?mode=ro"
        return sqlite3.connect(uri, uri=True)
    return import_module(DRIVERS[job.provider]).connect(**options)


def _dbapi(job, options, get_connection=None):
    with ExitStack() as stack:
        connection = (get_connection(options) if get_connection else
                      stack.enter_context(closing(_connect_dbapi(job, options))))
        cursor = stack.enter_context(closing(connection.cursor()))
        cursor.execute(job.sql)
        if cursor.description is None:
            raise RuntimeError("Query did not return a table")
        columns = [column[0] for column in cursor.description]
        rows = []
        while len(rows) <= job.max_rows:
            chunk = cursor.fetchmany(min(2048, job.max_rows + 1 - len(rows)))
            if not chunk:
                break
            rows.extend(chunk)
        return _QueryResult(columns, rows)


def _read_rows(job, get_connection=None, *, allow_empty=False):
    _validate_query(job)
    options = _connection_options(job)
    if job.maximum_bytes_billed is not None and job.provider != "bigquery":
        raise ValueError("maximum_bytes_billed is supported by BigQuery only")
    try:
        result = (_bigquery(job, options) if job.provider == "bigquery" else
                  _dbapi(job, options, get_connection))
    except ImportError:
        raise ValueError(f"The {job.provider} driver is unavailable. Install the Studio warehouse extra.") from None
    except Exception as exc:
        # Driver diagnostics can contain credentials, SQL, or returned values.
        raise ValueError(f"{job.provider} query failed ({type(exc).__name__}). Check credentials, permissions and SQL.") from None
    if len(result.values) > job.max_rows:
        raise ValueError("Warehouse row limit exceeded. Narrow the query or explicitly increase max_rows.")
    if not result.values and not allow_empty:
        raise ValueError("Warehouse query returned zero rows")
    names = [column.strip() for column in result.columns]
    if not names or not all(names) or len({column.casefold() for column in names}) != len(names):
        raise ValueError("Warehouse result columns must have unique, nonblank names")
    return [dict(zip(names, map(_serialized, row), strict=True)) for row in result.values]


@contextmanager
def warehouse_sync_session(job: WarehouseJob):
    """Share a connection across a bounded series of refreshes in one process."""
    with ExitStack() as stack:
        connection = None

        def get_connection(options):
            nonlocal connection
            if connection is None:
                connection = stack.enter_context(closing(_connect_dbapi(job, options)))
            return connection

        yield lambda: _read_rows(job, get_connection)


def sync_job(lake, name: str, job: WarehouseJob, *, read_rows=None) -> dict:
    """Register the first snapshot or append a version to its own dataset."""
    current = next((entry for entry in lake.list_datasets() if entry.name.casefold() == job.dataset.casefold()), None)
    provenance = {
        "source": "warehouse", "warehouse_job": name, "provider": job.provider,
        "query_sha256": hashlib.sha256(job.sql.encode("utf-8")).hexdigest(),
    }
    if current is not None:
        meta = lake.get_profile(current.name).metadata or {}
        previous = meta.get("lake_materialization") or {}
        if (current.name != job.dataset or any(previous.get(key) != provenance[key]
                                              for key in ("source", "warehouse_job", "provider"))):
            raise ValueError("Warehouse refresh may only update the dataset owned by this job")
    rows = read_rows() if read_rows else _read_rows(job)
    if current is None:
        version = lake.register_rows(job.dataset, rows, provenance=provenance).latest_version
    else:
        version = lake.save_version(job.dataset, rows, expected_version=current.latest_version, provenance=provenance)
    return {"name": job.dataset, "version": version, "row_count": len(rows), "provider": job.provider,
            "query_sha256": provenance["query_sha256"]}
