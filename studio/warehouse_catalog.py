"""Read warehouse metadata and prepare a Studio job from a table or view."""

from __future__ import annotations

import json
from contextlib import closing, contextmanager
from pathlib import Path

from studio.datalake import DataLake
from studio.warehouse import (
    DatabricksBrowser,
    SnowflakeBrowser,
    WarehouseJob,
    _connect_dbapi,
    _connection_options,
    _read_rows,
    _serialized,
    _validate_query,
    sync_job,
)


_METADATA_LIMIT = 10_000
# Connection fields (no secrets) remembered per provider after a successful sign-in.
_PROFILE_FIELDS = {"snowflake": ("account", "role", "compute", "user", "auth"), "databricks": ("hostname", "http_path")}


def _profiles_path() -> Path:
    import os

    return Path(os.environ.get("AGENTML_CONFIG_DIR") or Path.home() / ".agentml") / "warehouses.json"


def _load_profiles() -> dict:
    path = _profiles_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _remember_profile(provider: str, values: dict) -> None:
    profiles = _load_profiles()
    profiles[provider] = {key: value for key, value in values.items() if value}
    path = _profiles_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")


class WarehouseOperationError(ValueError):
    """An operation rejected by the connected driver."""


def _qualified(provider: str, *parts: str) -> str:
    delimiter = '"' if provider == "snowflake" else "`"
    if not all(part and not any(ord(char) < 32 for char in part) for part in parts):
        raise ValueError("Catalog, schema, table and column identifiers must be nonempty")
    return ".".join(delimiter + part.replace(delimiter, delimiter * 2) + delimiter for part in parts)


class WarehouseCatalog:
    def __init__(self, provider, connection):
        self.provider = provider
        self.connection = connection

    @contextmanager
    def cursor(self):
        try:
            with closing(self.connection.cursor()) as cursor:
                yield cursor
        except Exception as exc:
            raise WarehouseOperationError(
                f"{self.provider} operation failed ({type(exc).__name__}). "
                "Check warehouse state, access and selected identifiers."
            ) from None

    def query(self, statement, *, limit=_METADATA_LIMIT):
        with self.cursor() as cursor:
            cursor.execute(statement)
            columns = [column[0].lower() for column in cursor.description]
            rows = []
            while len(rows) <= limit:
                batch = cursor.fetchmany(min(2048, limit + 1 - len(rows)))
                if not batch:
                    break
                rows.extend(batch)
        if len(rows) > limit:
            raise ValueError("Metadata limit exceeded. Select a narrower catalog or schema.")
        return [dict(zip(columns, row, strict=True)) for row in rows]

    def check(self):
        if self.provider == "snowflake":
            row = self.query("SELECT 1 AS studio_connection_test, CURRENT_USER() AS studio_user", limit=1)[0]
            # The OAuth token cache is keyed by user; it is remembered so the next call skips the browser.
            if row.get("studio_user"):
                return {"provider": self.provider, "status": "connected", "user": row["studio_user"]}
        else:
            self.query("SELECT 1 AS studio_connection_test", limit=1)
        return {"provider": self.provider, "status": "connected"}

    def catalogs(self):
        statement = "SHOW DATABASES" if self.provider == "snowflake" else "SHOW CATALOGS"
        rows = self.query(statement)
        return sorted(row.get("catalog") or row["name"] for row in rows)

    def schemas(self, catalog):
        namespace = _qualified(self.provider, catalog)
        qualifier = f"DATABASE {namespace}" if self.provider == "snowflake" else namespace
        return sorted(row.get("databasename") or row.get("namespacename") or row["name"]
                      for row in self.query(f"SHOW SCHEMAS IN {qualifier}"))

    def tables(self, catalog, schema):
        namespace = _qualified(self.provider, catalog, schema)
        if self.provider == "snowflake":
            rows = self.query(f"SHOW OBJECTS IN SCHEMA {namespace}")
            objects = {row["name"]: row["kind"].lower() for row in rows}
        else:
            objects = {row["tablename"]: "relation" for row in self.query(f"SHOW TABLES IN {namespace}")
                       if str(row["istemporary"]).lower() == "false"}
            try:
                views = self.query(f"SHOW VIEWS IN {namespace}")
            except WarehouseOperationError:
                # Some read-only catalog types can list objects but reject SHOW VIEWS.
                pass
            else:
                objects = dict.fromkeys(objects, "table")
                objects.update({row["viewname"]: "view" for row in views
                                if str(row["istemporary"]).lower() == "false"})
        return [{"name": name, "kind": kind} for name, kind in sorted(objects.items())]

    def describe(self, catalog, schema, table):
        identifier = _qualified(self.provider, catalog, schema, table)
        columns = []
        for row in self.query(f"DESCRIBE TABLE {identifier}"):
            if self.provider == "snowflake":
                if row["kind"] == "COLUMN":
                    columns.append({"name": row["name"], "type": row["type"]})
            else:
                if not row["data_type"]:
                    break
                columns.append({"name": row["col_name"], "type": row["data_type"]})
        return columns

    def preview(self, catalog, schema, table, limit, columns=()):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Preview limit must be between 1 and 100")
        statement = select_table(self.provider, catalog, schema, table, columns)
        with self.cursor() as cursor:
            cursor.execute(f"{statement} LIMIT {limit}")
            names = [column[0] for column in cursor.description]
            return {"columns": names, "rows": [[_serialized(value) for value in row]
                                               for row in cursor.fetchmany(limit)]}


def select_table(provider, catalog, schema, table, columns=(), order_by=()):
    projection = ", ".join(_qualified(provider, name) for name in columns) or "*"
    identifier = _qualified(provider, catalog, schema, table)
    statement = f"SELECT {projection} FROM {identifier}"
    if order_by:
        statement += " ORDER BY " + ", ".join(_qualified(provider, name) for name in order_by)
    return statement


@contextmanager
def open_catalog(job):
    options = _connection_options(job)
    try:
        connection = _connect_dbapi(job, options)
    except ImportError:
        raise ValueError("Install AgentML Studio with the warehouse extra") from None
    except Exception as exc:
        raise ValueError(
            f"{job.provider} connection failed ({type(exc).__name__}). "
            "Check the endpoint, browser sign-in and permissions."
        ) from None
    with closing(connection):
        yield WarehouseCatalog(job.provider, connection)


def add_connect_arguments(parser):
    parser.add_argument("provider", choices=("snowflake", "databricks"))
    parser.add_argument("action", nargs="?", default="check",
                        choices=("check", "catalogs", "schemas", "tables", "describe", "preview", "setup", "session",
                                 "pat-setup"))
    parser.add_argument("--connection-env", help="environment variable containing driver options JSON")
    parser.add_argument("--account", help="Snowflake organization-account identifier")
    parser.add_argument("--role", help="Snowflake role to use for browser sign-in")
    parser.add_argument("--compute", help="Snowflake virtual warehouse")
    parser.add_argument("--user", help="optional Snowflake username")
    parser.add_argument("--auth", choices=("browser", "pat"),
                        help="Snowflake sign-in: browser OAuth, or a stored programmatic access token (see pat-setup)")
    parser.add_argument("--pat-days", type=int, default=90, help="pat-setup: token lifetime in days (1-365)")
    parser.add_argument("--hostname", help="Databricks Server Hostname")
    parser.add_argument("--http-path", help="Databricks SQL warehouse HTTP Path")
    parser.add_argument("--commands", type=Path, help="file with one session command per line")
    add_source_arguments(parser)


def add_source_arguments(parser):
    parser.add_argument("--catalog", help="catalog or Snowflake database")
    parser.add_argument("--schema")
    parser.add_argument("--table", help="table or view")
    parser.add_argument("--column", action="append", default=[], help="column to select, repeatable")
    parser.add_argument("--order-by", action="append", default=[], help="column to order by, repeatable")
    parser.add_argument("--limit", type=int, default=10, help="maximum preview rows, 1–100")
    parser.add_argument("--max-rows", type=int, default=100_000, help="row limit for the saved job")
    parser.add_argument("--output", type=Path, help="new job JSON file written by setup")
    parser.add_argument("--dataset", help="Studio dataset name for setup")
    parser.add_argument("--job", help="job alias for setup, defaults to the dataset name")
    parser.add_argument("--sql-file", type=Path, help="use a custom read query when saving a job")
    parser.add_argument("--interactive", action="store_true", help="choose missing setup fields in the terminal")
    parser.add_argument("--import", dest="import_now", action="store_true",
                        help="materialize the first snapshot using the authenticated setup session")


def _get_value(args, field, label):
    value = getattr(args, field)
    if not value and args.interactive:
        value = input(f"{label}: ").strip()
    if not value:
        raise ValueError(f"Provide --{field.replace('_', '-')} ({label})")
    return value


def _connection_job(args):
    if not args.connection_env:
        # Flags win; anything left out comes from the last successful sign-in.
        saved = _load_profiles().get(args.provider, {})
        for field in _PROFILE_FIELDS[args.provider]:
            if not getattr(args, field, None) and saved.get(field):
                setattr(args, field, saved[field])
    if args.connection_env:
        return WarehouseJob(provider=args.provider, dataset="connection_check", sql="SELECT 1",
                            connection_env=args.connection_env)
    if args.provider == "snowflake":
        browser = SnowflakeBrowser(
            account=_get_value(args, "account", "Snowflake organization-account"),
            role=_get_value(args, "role", "Snowflake read role"),
            compute=_get_value(args, "compute", "Snowflake warehouse"), user=args.user,
            # pat-setup always signs in with the browser: it is what creates the token.
            auth="browser" if args.action == "pat-setup" else (getattr(args, "auth", None) or "browser"),
        )
    else:
        browser = DatabricksBrowser(
            hostname=_get_value(args, "hostname", "Databricks Server Hostname"),
            http_path=_get_value(args, "http_path", "Databricks HTTP Path"),
        )
    return WarehouseJob(provider=args.provider, dataset="connection_check", sql="SELECT 1",
                        browser_connection=browser)


def _choose(args, field, choices):
    value = getattr(args, field)
    if value:
        return value
    if not choices:
        raise ValueError(f"No visible {field} found for this connection")
    if len(choices) > 100:
        raise ValueError(f"More than 100 choices. Use the list command and pass --{field}")
    for index, name in enumerate(choices, start=1):
        print(f"{index:>3}  {name}")
    selection = input(f"Choose {field} number: ").strip()
    if not selection.isascii() or not selection.isdigit() or not 1 <= int(selection) <= len(choices):
        raise ValueError(f"Enter a number from 1 to {len(choices)}")
    return choices[int(selection) - 1]


def _setup(args, catalog, connection_job, lake_factory):
    if args.sql_file:
        sql = args.sql_file.read_text(encoding="utf-8-sig")
    else:
        if args.interactive:
            database = args.catalog or _choose(args, "catalog", catalog.catalogs())
            schema = args.schema or _choose(args, "schema", catalog.schemas(database))
            table = args.table or _choose(args, "table", [item["name"] for item in catalog.tables(database, schema)])
        else:
            database, schema, table = (_get_value(args, field, field) for field in ("catalog", "schema", "table"))
        columns = [item["name"] for item in catalog.describe(database, schema, table)]
        requested = args.column or columns
        if not requested or set(requested + args.order_by) - set(columns):
            raise ValueError("Select existing columns from warehouse metadata")
        if len(set(requested)) != len(requested):
            raise ValueError("Select each column once")
        # Verify SELECT access without printing a data preview.
        catalog.preview(database, schema, table, 1, requested)
        sql = select_table(args.provider, database, schema, table, requested, args.order_by)
    dataset = DataLake._validate_name(_get_value(args, "dataset", "Studio dataset name"))
    job = WarehouseJob.model_validate({
        **connection_job.model_dump(), "dataset": dataset,
        "sql": sql,
        "max_rows": args.max_rows,
    })
    alias = args.job or dataset
    _validate_query(job)
    try:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump({alias: job.model_dump(exclude_none=True)}, stream, indent=2)
            stream.write("\n")
    except FileExistsError:
        raise ValueError("Choose a new output path. The existing job file was preserved") from None
    result = {"job": alias, "dataset": dataset, "path": str(args.output), "status": "configured"}
    if args.import_now:
        result["snapshot"] = sync_job(
            lake_factory(), alias, job, read_rows=lambda: _read_rows(job, lambda _: catalog.connection)
        )
    return result


def catalog_action(args, catalog, connection_job, lake_factory):
    if args.action == "preview" and not 1 <= args.limit <= 100:
        raise ValueError("Preview limit must be between 1 and 100")
    if args.action == "setup" and (args.output is None or args.output.exists()):
        raise ValueError("Setup requires --output pointing to a new file")
    if args.action == "setup" and not args.output.parent.is_dir():
        raise ValueError("The job output directory must exist")
    if (args.interactive or args.import_now) and args.action != "setup":
        raise ValueError("--interactive and --import are available with setup")
    if args.action == "setup":
        return _setup(args, catalog, connection_job, lake_factory)
    if args.action in {"check", "catalogs"}:
        return getattr(catalog, args.action)()
    database = _get_value(args, "catalog", "catalog or database")
    if args.action == "schemas":
        return catalog.schemas(database)
    schema = _get_value(args, "schema", "schema")
    if args.action == "tables":
        return catalog.tables(database, schema)
    table = _get_value(args, "table", "table or view")
    if args.action == "describe":
        return catalog.describe(database, schema, table)
    return catalog.preview(database, schema, table, args.limit, args.column)


_PAT_NAME = "AGENTML_STUDIO"
_PAT_POLICY = "AGENTML_ADMIN.POLICIES.AGENTML_PAT_POLICY"


def setup_snowflake_pat(catalog, browser, days: int) -> dict:
    """Create (or rotate) a role-restricted PAT for the signed-in user and store it in the OS keyring.

    The secret goes straight from Snowflake's result into the credential store; it is never
    printed or returned. A user-level authentication policy lifts only the PAT network-policy
    *requirement* (ENFORCED_NOT_REQUIRED): any network policy the user has is still enforced,
    and other sign-in methods keep working.
    """
    from studio.token_store import save_secret

    if not 1 <= days <= 365:
        raise ValueError("--pat-days must be between 1 and 365")
    user = catalog.query("SELECT CURRENT_USER() AS studio_user", limit=1)[0]["studio_user"]
    quoted_user = '"' + user.replace('"', '""') + '"'
    policy_note = "created"
    for statement in (
        "CREATE DATABASE IF NOT EXISTS AGENTML_ADMIN",
        "CREATE SCHEMA IF NOT EXISTS AGENTML_ADMIN.POLICIES",
        f"CREATE AUTHENTICATION POLICY IF NOT EXISTS {_PAT_POLICY} "
        "PAT_POLICY = (NETWORK_POLICY_EVALUATION = ENFORCED_NOT_REQUIRED) "
        "COMMENT = 'AgentML Studio: PAT sign-in without a network policy requirement'",
    ):
        catalog.query(statement, limit=10)
    try:
        catalog.query(f"ALTER USER {quoted_user} SET AUTHENTICATION POLICY {_PAT_POLICY}", limit=10)
    except WarehouseOperationError:
        policy_note = "kept the user's existing authentication policy"  # never replace someone else's policy
    catalog.query(f"ALTER USER {quoted_user} REMOVE PAT IF EXISTS {_PAT_NAME}", limit=10)
    with catalog.cursor() as cursor:
        cursor.execute(
            f"ALTER USER {quoted_user} ADD PAT {_PAT_NAME} ROLE_RESTRICTION = '{browser.role}' "
            f"DAYS_TO_EXPIRY = {int(days)} COMMENT = 'AgentML Studio CLI'"
        )
        columns = [column[0].lower() for column in cursor.description]
        secret = dict(zip(columns, cursor.fetchone()))["token_secret"]
    # PAT sign-in authenticates by LOGIN_NAME, which differs from the user name for SSO users
    # (e.g. a Google email), so that is what the profile keeps.
    properties = {str(row.get("property", "")).upper(): row.get("value")
                  for row in catalog.query(f"DESCRIBE USER {quoted_user}", limit=200)}
    login = properties.get("LOGIN_NAME") or user
    stored = browser.model_copy(update={"user": login, "auth": "pat"})
    save_secret(stored.pat_secret_name(), secret)
    return {"provider": "snowflake", "status": "pat_stored", "user": login, "role": browser.role,
            "expires_in_days": days, "authentication_policy": policy_note,
            "next": "every warehouse-connect / warehouse-sync now signs in without a browser"}


def connect_action(args, lake_factory):
    connection_job = _connection_job(args)
    if args.action == "pat-setup":
        if args.provider != "snowflake":
            raise ValueError("pat-setup is for Snowflake; Databricks already caches its sign-in")
        with open_catalog(connection_job) as catalog:
            result = setup_snowflake_pat(catalog, connection_job.browser_connection, args.pat_days)
        values = {field: getattr(args, field, None) for field in _PROFILE_FIELDS["snowflake"]}
        _remember_profile("snowflake", {**values, "user": result["user"], "auth": "pat"})
        return result
    with open_catalog(connection_job) as catalog:
        result = catalog_action(args, catalog, connection_job, lake_factory)
    if connection_job.browser_connection is not None:
        values = {field: getattr(args, field, None) for field in _PROFILE_FIELDS[args.provider]}
        if isinstance(result, dict) and result.get("user") and not values.get("user"):
            # Learned from check: turns on the token cache next time. Never overwrite a known
            # user: CURRENT_USER() is the user name, not the LOGIN_NAME a PAT signs in with.
            values["user"] = result["user"]
        _remember_profile(args.provider, values)
    return result
