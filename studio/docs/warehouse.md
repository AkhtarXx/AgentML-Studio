# Warehouse integration

AgentML Studio turns a read query into a versioned dataset. Snowflake and
Databricks users can test their sign-in, browse visible catalogs and schemas,
inspect tables and views, preview rows, and generate an import job. A job can
refresh a dataset for profiling, training, and verification in Studio.

## Install

From the repository root, with Python 3.11 or later:

```sh
python -m pip install -e ".[warehouse]"
python -m studio.cli warehouse-connect --help
```

Include the optional dependencies required by your chosen training workflow
if you also intend to train a model.

## Connect using your browser

Run these commands on the computer where you can open the provider's sign-in
page. Replace all example account, warehouse, and data names with your own.
Complete the browser sign-in and return to the terminal when prompted.

| Provider | What to have ready |
| --- | --- |
| Snowflake | Your organization-account identifier, an existing virtual warehouse, and an assigned role with access to the warehouse and data. The account must support the [built-in OAuth integration for local applications](https://docs.snowflake.com/en/user-guide/oauth-local-applications). |
| Databricks | Open **Compute → SQL Warehouses → your warehouse → Connection details**. Copy **Server Hostname** and **HTTP Path**. Your identity needs permission to use the warehouse and read the selected data. See the [Databricks Python SQL connector documentation](https://docs.databricks.com/aws/en/dev-tools/python-sql-connector). |

### Sign in once, not on every command

Any successful browser-connected command remembers the connection fields (never secrets) in
`~/.agentml/warehouses.json` (or `$AGENTML_CONFIG_DIR/warehouses.json`), so later commands need
only the provider name; flags you pass still win:

```bash
python -m studio.cli warehouse-connect snowflake check --account ORG-ACCOUNT --role ROLE --compute WH
python -m studio.cli warehouse-connect snowflake catalogs      # no flags, no browser
```

- **Snowflake** caches the OAuth token once it knows your username, which `check`
  learns and saves for you. On Windows the token goes to Credential Manager, split
  across entries because one Windows credential holds at most 2,560 bytes; on macOS
  to Keychain; on Linux to the connector's owner-only file cache. Install with
  `pip install -e ".[warehouse]"` (it includes the `secure-local-storage` keyring extra).
- **Databricks** caches its OAuth token itself after the first sign-in.
- Run one sign-in at a time: two commands waiting on the browser callback at once
  fail with a CSRF "state not equal" error.
- In Git Bash on Windows, `/sql/1.0/...` arguments are rewritten to Windows paths;
  Studio recovers the Databricks HTTP path, or set `MSYS_NO_PATHCONV=1`.
- For servers and CI with no browser, use `--connection-env` with key-pair
  (Snowflake) or a service principal / token (Databricks) instead.

#### Snowflake: never open the browser again (programmatic access token)

Snowflake's built-in local-application OAuth issues refresh tokens only when an admin sets
`OAUTH_ISSUE_REFRESH_TOKENS = TRUE` on `SNOWFLAKE$LOCAL_APPLICATION`; without that, the
cached access token lasts about 10 minutes. For a developer machine, sign in once more and
let Studio create a programmatic access token (PAT):

```bash
python -m studio.cli warehouse-connect snowflake pat-setup --pat-days 90
```

It runs, as the signed-in user:

1. Creates database `AGENTML_ADMIN` and schema `AGENTML_ADMIN.POLICIES` if absent (your role
   needs those privileges), then
   `CREATE AUTHENTICATION POLICY IF NOT EXISTS AGENTML_ADMIN.POLICIES.AGENTML_PAT_POLICY
   PAT_POLICY = (NETWORK_POLICY_EVALUATION = ENFORCED_NOT_REQUIRED)` and sets it on your
   user only (an existing user policy is kept, never replaced). This lifts only the PAT
   *network-policy requirement*; any network policy you have is still enforced and other
   sign-in methods keep working.
2. `ALTER USER ... ADD PAT AGENTML_STUDIO ROLE_RESTRICTION = '<role>' DAYS_TO_EXPIRY = N`,
   replacing an older `AGENTML_STUDIO` token.
3. Stores the secret straight into the OS credential store. It is never printed.

The profile is switched to `auth: pat`, so every later `warehouse-connect` / `warehouse-sync`
uses the token without a browser. `--auth browser` on a command switches back to browser OAuth,
and that choice is remembered too.

PAT sign-in uses your `LOGIN_NAME` (for Google/SSO users usually your email), which
`pat-setup` reads from `DESCRIBE USER` and remembers. Re-run `pat-setup` to rotate. Prefer a
least-privilege role over `ACCOUNTADMIN`: anyone holding the token acts as that role. Revoke
with `ALTER USER <name> REMOVE PAT AGENTML_STUDIO`.

### Stay in one signed-in session

Open the Studio warehouse console with your provider's connection details.
The console prompts for any missing browser connection fields.

```sh
python -m studio.cli warehouse-connect snowflake session --account myorg-myaccount --role STUDIO_READ_ROLE --compute ANALYTICS_WH
python -m studio.cli warehouse-connect databricks session --hostname dbc-example.cloud.databricks.com --http-path /sql/1.0/warehouses/012345abcdef
```

Sign in once for the selected provider. Run the following inside the console,
using your own catalog and table names:

```text
catalogs
schemas --catalog SALES_DB
tables --catalog SALES_DB --schema REPORTING
describe --catalog SALES_DB --schema REPORTING --table DAILY_SALES
preview --catalog SALES_DB --schema REPORTING --table DAILY_SALES --limit 5
setup --interactive --dataset sales --output warehouse-jobs.json --import
sync warehouse-jobs.json sales
profile sales
workflow sales --version 2 --plan sales-plan.json --output sales-run.json
workflow sales --version 2 --plan sales-plan.json --verify-run sales-run.json
exit
```

Use `help` to see the command formats. A shared catalog can report an object as
`relation` when the provider omits its kind. The name remains selectable.

Use `query preview.sql --limit 10` for an ad hoc read query. Include a
SQL `LIMIT` in the file when appropriate. The console rejects previews above
the selected row cap. For repeatable multi-table queries, save the SQL using
`setup --sql-file query.sql --dataset sales --output warehouse-jobs.json --import`.
A saved job can be refreshed inside a session opened with the same connection.

Add `--commands FILE` to run a script of session commands using one connection.
Use explicit arguments in the file, one command per line. Quote paths with
spaces and use forward slashes in Windows paths. The script stops on the
first failure and preserves completed snapshots. A server-side session expiry
can require reconnecting.

### Snowflake one-command setup

```sh
python -m studio.cli warehouse-connect snowflake setup --account myorg-myaccount --role STUDIO_READ_ROLE --compute ANALYTICS_WH --interactive --dataset sales --output snowflake-jobs.json --import
```

Use the organization-account identifier, such as `myorg-myaccount`, and the
actual warehouse and role names. Add `--user` if your account needs a specific
Snowflake username. The browser profile accepts a conventional unquoted role
name. Use the driver options described below for account-specific authentication.

### Databricks one-command setup

```sh
python -m studio.cli warehouse-connect databricks setup --hostname dbc-example.cloud.databricks.com --http-path /sql/1.0/warehouses/012345abcdef --interactive --dataset trips --output databricks-jobs.json --import
```

Select a catalog, schema, and table or view in the terminal. You can supply
`--catalog`, `--schema`, and `--table` to skip the selections. Use the exact
names displayed by the provider, without SQL quote characters around them.
Use `--column` once per field to choose a subset, and use `--order-by` once
per sort field to make refresh comparisons reproducible. By default setup
selects the columns it discovered at that time. Omit `--import` to save the
job without materializing a dataset.

A setup command with `--import` uses the same authenticated session for
discovery and the first import. It writes the job file before starting the
import, so a failed first snapshot can be retried with `warehouse-sync`.
Setup requires a new output file and preserves existing job files. The file
stores connection location, query and settings. Browser credentials and
tokens stay with the provider's driver flow. Treat the file according to the
sensitivity of its endpoint and query.

## Test and explore a connection

Use one of the actions below after the provider name and pass the same
connection flags as in the quickstart. Add `--json` for compact result JSON.
A local browser driver can print a sign-in prompt before the result.

| Action | Additional arguments | Result |
| --- | --- | --- |
| `check` | None | Runs a lightweight SQL probe and reports connection success. |
| `catalogs` | None | Lists visible catalogs or Snowflake databases. |
| `schemas` | `--catalog` | Lists visible schemas in the selected namespace. |
| `tables` | `--catalog --schema` | Lists visible tables and views. |
| `describe` | `--catalog --schema --table` | Lists column names and declared types. |
| `preview` | `--catalog --schema --table` | Reads up to ten rows by default. Supply `--limit 1–100` and optional repeated `--column` flags. |
| `setup` | `--output`, plus source and dataset fields or `--interactive` | Checks source access and saves a Studio job. Add `--import` to create the first snapshot. |
| `session` | Optional `--commands` | Keeps one authenticated SQL connection open across warehouse actions and local Studio workflows. |

Example:

```sh
python -m studio.cli warehouse-connect snowflake describe --account myorg-myaccount --role STUDIO_READ_ROLE --compute ANALYTICS_WH --catalog SALES_DB --schema REPORTING --table DAILY_SALES
```

Preview prints data into your terminal and should be used with columns you are
allowed to read. A row limit controls the returned sample and does not cap
provider-side scan cost. A disposable test lake can be selected with
`--root ./smoke-lake`.

## Configure an operator-managed or unattended job

Use a JSON job file when you need joins, filters, an existing driver
configuration, or unattended authentication. Each object key is a job alias.
You may place multiple job entries in a file.

```json
{
  "daily_sales": {
    "provider": "snowflake",
    "dataset": "sales",
    "sql": "SELECT SALE_DATE, REGION, SALES_AMOUNT FROM SALES_DB.REPORTING.DAILY_SALES ORDER BY SALE_DATE, REGION",
    "connection_env": "STUDIO_SNOWFLAKE_OPTIONS",
    "max_rows": 100000
  }
}
```

The variable named by `connection_env` contains a JSON object of keyword
arguments accepted by the native driver. Inject credentials through the
process environment from your secret manager. The same variable can be passed
to `warehouse-connect --connection-env NAME` for Snowflake or Databricks.
Use a dedicated identity and grant the minimum read permissions needed.
Use a provider-supported non-interactive method for CI, MCP, and scheduled
refreshes when there is no operator available to sign in.

| Provider | Connection options and authentication |
| --- | --- |
| Snowflake | Set `account`, `warehouse`, and `role`, then supply the [Snowflake Python connector options](https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-connect) for your approved authentication method. For example, an unattended key-pair job can use `user`, `authenticator: SNOWFLAKE_JWT`, and `private_key_file`. |
| Databricks | Set `server_hostname` and `http_path`. For a token workflow, inject `access_token` as a driver option. An OAuth token must be current when the job starts. See the [Databricks authentication reference](https://docs.databricks.com/aws/en/dev-tools/python-sql-connector#authentication). |
| BigQuery | The [Google Python client](https://cloud.google.com/python/docs/reference/bigquery/latest/google.cloud.bigquery.client.Client) uses Application Default Credentials and accepts `project` and optional `location`. A job can set `maximum_bytes_billed`. |
| Redshift | The [Amazon Redshift Python driver](https://docs.aws.amazon.com/redshift/latest/mgmt/python-configuration-options.html) accepts host, database, and options for its IAM or other approved authentication methods. |
| SQLite | Set `path` to an existing database. Studio opens it in read-only mode. |

The guided catalog explorer is available for Snowflake and Databricks.
All five providers support operator-configured query imports.

## Refresh and train

```sh
python -m studio.cli warehouse-sync daily_sales --config warehouse-jobs.json
python -m studio.cli warehouse-sync daily_sales --config warehouse-jobs.json --runs 3 --interval 300
python -m studio.cli dict sales
```

A bounded Snowflake or Databricks `--runs` series reuses one SQL session.
A new process may ask you to sign in again. For recurring production use,
schedule a one-shot command in your existing scheduler or run with
`--watch --interval 300` using unattended authentication. A failed refresh
returns an error so the scheduler can surface it.

A successful refresh appends a snapshot with the provider, job alias,
query hash and version. A query error, empty result, duplicate column name,
or row-cap overflow leaves the existing dataset version intact. Use a
different dataset name for a new job that points to unrelated data. Query
results are stored in the selected local Studio lake and should be protected
using your normal data-handling controls.

Create a training plan such as:

```json
{
  "objective": {
    "task": "predict",
    "target": "SALES_AMOUNT",
    "training": {
      "task": "regression",
      "features": ["REGION"]
    }
  }
}
```

Run and independently verify the workflow against the same snapshot:

```sh
python -m studio.cli workflow sales --version 1 --plan sales-plan.json --output sales-run.json
python -m studio.cli workflow sales --version 1 --plan sales-plan.json --verify-run sales-run.json
```

Training runs in Studio. This workflow uses Snowflake or Databricks as the
SQL data source. For more training options, see the
[Studio CLI and MCP reference](05_mcp_cli.md#training-preparation).

### Agent-triggered refresh

Start Studio MCP with `STUDIO_WAREHOUSE_CONFIG` set to the job file and the
connection environment available to the server. Call `sync_warehouse` with
`{"job":"daily_sales"}`. The tool takes a job alias and assigns the returned
dataset version. SQL, data access, and connection options are controlled by
the operator's configuration.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| A browser tab opens on each command | Use `warehouse-connect PROVIDER session` to explore, import, and refresh in one sign-in, or `warehouse-sync --runs` for a bounded refresh series. |
| Snowflake sign-in fails | Check the organization-account value, role assignment, account OAuth availability, and provider login requirements. If local OAuth is disabled or unavailable, use an approved connection method via `connection_env`. |
| Databricks signs in but SQL fails | Compare the Server Hostname and HTTP Path with **Connection details**. Verify that the warehouse is usable, your identity can run queries, and the workspace still has capacity. |
| A source does not appear or SELECT fails | Check catalog, schema, table and warehouse permissions. Use `describe` then a small `preview` with the same identity. Use fully qualified, case-correct names. |
| A preview works but a refresh exceeds the row cap | Add explicit filters or aggregations to the saved query, or raise `max_rows` after checking the expected volume. Studio fits the result in local memory. |
| Credentials, permissions, or SQL error | Studio reports the operation and exception type. Use the provider console's SQL history to investigate without publishing credentials or data. |
| The query text is rejected | Use a single SELECT, CTE, or set operation in the provider's dialect. Use provider tools to manage or write cloud objects. |

## Verify the integration

```sh
python -m pytest tests/test_warehouse.py tests/test_warehouse_catalog.py
```

For a live verification, generate a job for an accessible test table with at
least 20 rows, a numeric target, and usable training features. The live suite
uses a temporary lake. Set `STUDIO_LIVE_SNOWFLAKE` or
`STUDIO_LIVE_DATABRICKS` to a JSON object containing `config`, `job`,
`catalog`, `schema`, `table`, `features` (a JSON list) and `target`.

For example, on PowerShell:

```powershell
$env:STUDIO_LIVE_DATABRICKS = '{"config":"databricks-jobs.json","job":"trips","catalog":"samples","schema":"nyctaxi","table":"trips","features":["trip_distance"],"target":"fare_amount"}'
python -m pytest -s tests/test_warehouse_live.py -k databricks
```

The test checks connection, metadata, bounded preview, successive snapshots,
failed-refresh behavior, and independent training-artifact verification. The
test connects once per enabled provider. Without live settings, those cases
are skipped by default.

### Live verification on December 9, 2026

One authenticated Studio console session per provider covered connection
testing, catalog and schema browsing, table listing, schema inspection,
bounded preview, ad hoc SQL, job creation, import, refresh, and independent
verification of a regression run on version 2.

| Provider | Public sample source | Rows in each snapshot | Result |
| --- | --- | ---: | --- |
| Snowflake | `SNOWFLAKE_SAMPLE_DATA.TPCH_SF1.SUPPLIER` | 10,000 | Two verified snapshots and a verified training run |
| Databricks | `samples.nyctaxi.trips` | 21,932 | Two verified snapshots and a verified training run |

The clean release checkout passed 1,103 automated tests and skipped 10
optional tests. These runs establish connector and workflow behavior on the
listed sample sources. They do not measure production-scale throughput or
predictive quality across domains.
