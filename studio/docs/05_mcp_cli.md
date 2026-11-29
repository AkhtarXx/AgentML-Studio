# MCP server + CLI (`studio/mcp_server.py`, `studio/cli.py`)

Two transports, one implementation: every tool is implemented once in
`studio.mcp_server.StudioTools` — the stdio **MCP server** and the argparse
**CLI** both call it, so the two surfaces can never drift apart.
`verify_report` reuses the orchestrator's own `POST /verify` implementation
(`HarnessOrchestrator.verify_agent_report` — the exact internal function the
FastAPI endpoint in `services/orchestrator_service/app.py` calls); it is not
reimplemented here.

## MCP tools (stdio, newline-delimited JSON-RPC 2.0)

Launch: `python -m studio.mcp_server [--root LAKE_ROOT]` (root default:
`$AGENTANALYSE_LAKE_ROOT` or `./datalake`). One JSON message per line on
stdin, responses flushed immediately to stdout; `initialize` echoes the
client's `protocolVersion` (default `2025-06-18`) and returns
`serverInfo {"name": "agentml-studio", "version": "0.1.0"}`;
`notifications/initialized` is accepted silently. Errors: `-32700` parse,
`-32601` unknown method, `-32602` invalid tool arguments, `-32603` tool
execution failure — the loop never crashes on a bad line, and stdin EOF exits
cleanly (code 0). `tools/call` returns
`{"content": [{"type": "text", "text": "<json result>"}]}`.

| tool | arguments | returns |
|------|-----------|---------|
| `ping` | — | `{"pong": true}` |
| `list_datasets` | — | `[DatasetHandle]` |
| `ingest_file` | `name`, `path`, `replace?`, `load_kwargs?` | DatasetHandle fields + `dictionary_pointer` (column names, `via: get_dictionary(name)`) |
| `ingest_url` | `name`, `url`, `replace?`, `load_kwargs?` | DatasetHandle |
| `get_dictionary` | `name` | DataDictionary (dtype, tags, null ratio, unique count, samples, domain notes) |
| `run_harness` | `name`, `refresh?` | trimmed harness summary: industry, sub_domain, gate failures, findings (id/severity/title), `agent_checklist_count` |
| `list_actions` | — | `[ActionSpec]` (action_id, category, params_schema, harness_guarded) |
| `suggest_actions` | `name`, `limit?=10` | harness-driven suggestions; every reason cites a finding/gate id |
| `apply_action` | `name`, `action_id`, `params?`, `force?` | ActionResult (blocked/blocked_reason, new_version, gate+findings diffs, notes) |
| `get_lineage` | `name` | `[LineageEntry]` (blocked applies included) |
| `make_chart` | `name`, `kind`, `columns?`, `version?` | self-contained Vega-Lite v5 spec |
| `verify_report` | `name`, `claims` | POST /verify response: per-claim `verified`/`rejected`/`unverifiable` + evidence + summary counts |

`claims` items: `{"name", "value"}` declared metric (`row_count`,
`column_count`, `mean:<col>`, `null_ratio:<col>`, `positive_class_count:<col>`,
`class_distribution:<col>`), a gate-id string (acknowledged), `{"item_id",
"satisfied"}`, `{"claim_type": "leakage_columns_avoided", "columns": [...]}`,
or `{"claim_type": "assumption", ...}`. A full `agent_report` object is also
accepted. Anything the harness cannot recompute comes back `unverifiable` —
never `verified`.

### Live example (Windows PowerShell pipe)

```powershell
@'
{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
{"jsonrpc": "2.0", "method": "notifications/initialized"}
{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ping", "arguments": {}}}
'@ | python -m studio.mcp_server --root datalake
```

```json
{"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "agentml-studio", "version": "0.1.0"}}}
{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "{\"pong\": true}"}]}}
```

## CLI

`python -m studio.cli <command>` — every subcommand takes `--json`
(machine output) and `--root PATH` (lake root). Exit codes: `0` success,
`1` handled error (friendly message on stderr). A blocked `prep apply` is a
recorded outcome, not a failure (exit 0).

| command | purpose |
|---------|---------|
| `ingest --name N (--file P \| --url U \| --rows-json F) [--replace] [--max-rows N]` | register a dataset (runs the full harness + dictionary on ingest) |
| `ls` | list datasets |
| `dict NAME` | auto data dictionary |
| `harness NAME [--refresh]` | trimmed harness summary |
| `prep list-actions` | registered actions |
| `prep suggest NAME [--limit N]` | harness-driven suggestions |
| `prep apply NAME ACTION_ID --params '<json>' [--force]` | guarded apply (B1/B2/B3 rules) |
| `lineage NAME` | transformation history |
| `chart NAME KIND [--columns a,b] [--version N] [--html OUT] [--ascii COL]` | Vega-Lite spec to stdout |
| `verify NAME --claims '<json>'` | POST /verify semantics |
| `mcp` | launch the stdio MCP server |

`chart` contract: stdout is the spec JSON (indent=2 human, compact `--json`);
`--ascii COL` replaces it with the terminal histogram; `--html OUT` also
renders a single-file HTML page and reports the path on stderr, so stdout
stays machine-parseable.

### Real session (Windows PowerShell 5.1)

```powershell
python -m studio.cli ingest --name demo_loans --file loans.csv --root datalake
# ingested 'demo_loans' from file loans.csv   (rows 7, industry banking, sub_domain credit_risk_and_default)

python -m studio.cli ls --root datalake
# name        rows  cols  ver  industry  sub_domain
# demo_loans  7     6     1    banking   credit_risk_and_default

python -m studio.cli prep suggest demo_loans --root datalake
# 1. drop_leakage_columns {"columns": ["recoveries"]}
#    what_to_ignore leakage guidance (...) matches ['recoveries']
# 2. split_train_test {"test_fraction": 0.2, "keep": "train", "group_column": "group_id"}
#    column 'group_id' is an identifier/group key ...

python -m studio.cli prep apply demo_loans drop_leakage_columns --params '{\"columns\": [\"recoveries\"]}' --root datalake
# applied drop_leakage_columns on demo_loans: 7 -> 7 rows (saved version 2)
# note: resolved gate(s): BNK-GATE-01
#   gate BNK-GATE-01: failing -> passing (blocker)

python -m studio.cli lineage demo_loans --root datalake
# entry     action                rows  columns  blocked  reason
# 8b0be261  drop_leakage_columns  7->7  6->5     -        -

python -m studio.cli chart demo_loans histogram --ascii loan_amnt --root datalake
# demo_loans.loan_amnt | n=7 numeric | bins=7 | nulls=0 | unparsable=0
#           5000 – 5214.29 │████████████████████████████████████████ 1
#           ...
# min 5000 | max 6500 | mean 5750 | bins 7

python -m studio.cli verify demo_loans --claims '[{\"name\": \"row_count\", \"value\": 7}]' --root datalake
# demo_loans - industry=banking
# [VERIFIED] leakage_columns_avoided: claimed 0 avoided column(s); harness matched none
# [VERIFIED] declared_metric:row_count: row_count = 7
# [REJECTED] gates_acknowledged: acknowledged 0 gate(s); ... failed gate(s) unacknowledged
# [UNVERIFIABLE] assumptions_made: 0 recorded assumption(s)
# summary: 2 verified, 1 rejected, 1 unverifiable
```

**Windows PowerShell 5.1 quoting**: plain single-quoted JSON
(`--claims '[{"name": ...}]'`) loses its inner double quotes in PS 5.1's
native-argument passing — backslash-escape them inside the single quotes as
shown above (`'{\"name\": \"row_count\", \"value\": 7}'`). On bash and
PowerShell 7.x plain single quotes work as-is.

Other verified invocations:

```powershell
python -m studio.cli dict demo_loans --root datalake            # column table with domain notes
python -m studio.cli harness demo_loans --refresh --root datalake  # gate failures + findings + checklist count
python -m studio.cli prep list-actions --root datalake          # 30 registered actions
python -m studio.cli chart demo_loans histogram --columns loan_amnt --html loans_hist.html --root datalake
python -m studio.cli ls --json --root datalake                  # machine output
python -m studio.cli mcp --root datalake                        # same stdio server as python -m studio.mcp_server
```
