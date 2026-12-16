> **Historical document.** This is the Round 6 multi-agent build brief, kept for provenance. It
> predates the rename of `platform/` to `studio/`, the 17-tool MCP server, streaming ingest,
> DuckDB SQL and the notebook API, and some names in it are out of date (for example the MCP
> server now reports `agentml-studio`, and `quarantine_pii` takes `method: mask|hash`). For the
> current behaviour see [README.md](./README.md) and [docs/](./docs/), which are checked against the code.

# PLATFORM CONTRACTS — Round 6 Build

The platform layer is the product on top of the harness: one-place ingest (mini data lake
+ auto dictionary), guided preprocessing (actions that EMIT reviewable code + lineage,
with harness guardrails firing at transform time), charts, MCP interface, CLI.

STRICT RULES (all agents):
- Pure stdlib + numpy + pydantic ONLY (sqlite3, csv, json, argparse are stdlib). NO pandas/scipy/plotly.
- Never modify existing code outside platform/** and tests/test_platform_*.py. (platform/ files are owned by exactly ONE agent each — see ownership.)
- All 551 existing tests must stay green; run the full suite at the end of your work.
- Storage root default: `./datalake` (already gitignored). NEVER commit data.

## Shared types (platform/types.py — FROZEN, do not edit)
Contains: Severity, DatasetHandle, ColumnDictEntry, DataDictionary, LineageEntry,
ActionSpec, ActionResult. Import from studio.types everywhere.

## Module APIs (each module owned by exactly one agent)

### datalake.py (agent: platform-lake) + lineage.py
class DataLake(root="datalake"):
  - register_rows(name, rows: list[dict], replace=False) -> DatasetHandle
  - register_file(name, path, **load_kwargs) -> DatasetHandle        # use benchmark.real_data.runner.load_rows
  - register_url(name, url, **load_kwargs) -> DatasetHandle         # use runner.download + load_rows
  - get_rows(name, version: int | None = None) -> list[dict]
  - get_profile(name) -> DatasetProfile                             # from stored sidecar (json), else re-profile
  - list_datasets() -> list[DatasetHandle]
  - dictionary(name) -> DataDictionary                              # profile + domain notes from harness snapshot
  - run_harness(name, version=None, sample_rows=None) -> dict        # full orchestrator result; cached in sqlite `runs`
  - latest_version(name) -> int
  - append_lineage(entry: LineageEntry) -> None                     # extends the per-dataset hash chain (verifies first; refuses broken chains)
  - get_lineage(name) -> list[LineageEntry]                          # verifies the chain on load; raises LineageChainError(chain_valid=false, broken_index) on tamper
  - save_version(name, rows) -> int                                 # writes data_v{N}.csv, updates registry
Storage: root/lake.sqlite (tables: datasets, versions, runs), root/datasets/<name>/data_v*.csv
+ profile.json + harness_snapshot.json + lineage.jsonl (tamper-evident hash chain per dataset)
+ lineage_chain.json (head-hash witness sidecar) + ingest_scan.json (prompt-injection/formula
scan finding), root/code/<entry_id>.py.
Registration flow: store rows -> profile_tabular_data -> harness snapshot (orchestrate) -> dictionary seeds.
lineage.py: new_entry(..., actor="operator", content_hash_in="", content_hash_out="") -> LineageEntry;
  gate_diff(before, after) -> list[dict]; findings_diff(before, after) -> list[dict];
  content_hash(rows, columns) -> sha256 (canonical JSON of rows+columns); build_entry_hash(entry) -> sha256
  of the full record; attach_chain(entry, previous); verify_chain/verify_lineage_file -> report
  {chain_valid, broken_index, reason, legacy_*}; append_chained(path, entry); append/load JSONL helpers.
  LineageEntry additive chain fields: content_hash_in, content_hash_out, actor, prev_hash, entry_hash.

### actions/ (agent: platform-actions)
actions/registry.py: REGISTER decorator -> ACTIONS dict; list_actions() -> list[ActionSpec];
get_action(action_id) -> (ActionSpec, apply_fn, code_fn).
apply_fn(rows: list[dict], params: dict) -> list[dict]   # pure, no harness coupling
code_fn(params: dict, ctx: dict) -> str                   # pandas-readable snippet; ctx={"dataset": name, "columns": [...]}
Categorize in modules schema.py, missing.py, clean.py, filter.py, transform.py, reshape.py, domain.py, split.py, encode.py:
- schema: rename_column, drop_columns, cast_type (int/float/str/bool/datetime), reorder_columns
- missing: sentinel_to_null(sentinals list, columns), fill_nulls(value or per-column map), drop_null_rows(subset), impute_statistic(statistic, columns)
- clean: trim_strings(columns|all), normalize_case(columns, case), parse_dirty_numeric(columns), parse_dates(columns), dedupe_rows(subset, keep)
- filter: filter_rows(column, op, value) ops: eq ne gt lt ge le in not_in contains between not_null is_null
- transform: standardize_units(column, factor, name), clip_values(column, lo, hi), log_transform(column, base), label_encode(column), one_hot_encode(columns, max_categories), bin_values(column, bins, strategy: width|quantile)
- encode (wave 12 C, R2 §7 — the FE vocabulary): frequency_encode(columns, min_count)  # {col}_count + {col}_grouped rare pooling; target_encode(columns, target, folds>=2, group, smooth, seed)  # OOF-TE, the §2.4 contract, global-fit REFUSED; interaction_features(pairs, ops, group_aggs, max_outputs)  # concat/arith/groupby-agg, budget-capped
- reshape: groupby_aggregate(group_by, aggs: {col: [sum|mean|count|min|max]}), sort_rows(column, ascending), sample_rows(n, method: strided|head|random_seed), pivot_long(columns, into)  (keep simple)
- domain (harness-suggested): drop_leakage_columns(columns), quarantine_pii(columns, method: mask|hmac_hash)  # mask = visible masking; hmac_hash = HMAC-SHA256 keyed by an operator-held secret (env AGENTML_PII_KEY, lake .pii_key file, or executor pii_secret kwarg — never an MCP/model param); pseudonymisation, NOT anonymisation
- split: split_train_test(test_fraction, method: random|stratified_strided, group_column|time_column)  # returns two stored versions via executor? NO — split returns rows only; executor stores. Define apply_fn to RETURN the TRAIN rows and add param "keep": "train"|"test".
Target: ~30 actions, each with params_schema (JSON-schema dict) and a SHORT docstring. Validate params inside apply_fn with clear ValueError messages.

### executor.py + prep_session.py (agent: platform-executor)
class PreprocessExecutor(lake: DataLake):
  - apply(dataset, action_id, params, force=False) -> ActionResult:
      1. rows_before = get_rows(latest); before_harness = lake.run_harness(dataset)
      2. new_rows = apply_fn(rows_before, params) (validate list[dict])
      3. after_harness = run_harness on new_rows (temp profile via profile_tabular_data with dataset name)
      4. diffs = lineage.gate_diff / findings_diff; write code file root/code/<entry_id>.py (code_fn output + header comment)
      5. IF not blocked: lake.save_version(dataset, new_rows) (version bumped), append lineage; ELSE append lineage with blocked=True and DO NOT save version.
  - run_recipe(dataset, steps: list[{action_id, params}], stop_on_blocker=True) -> list[ActionResult]
class PrepSession(lake):
  - apply(dataset, action_id, params, force=False) -> ActionResult
      BLOCK RULES (unless force=True):
        (B1) after_harness has any gate failing at severity "blocker" that passed before (newly-failing blockers)
        (B2) params target the resolved target column (profile.metadata["resolved_target"]) with drop_columns/cast_type/rename that loses it
        (B3) rows_after == 0
      Blockers -> blocked=True + blocked_reason; version NOT saved.
  - run_recipe(dataset, steps, stop_on_blocker=True, resume=False) -> list[ActionResult]
      resume=True (fix wave 10 batch B, the w5-ts latent bug): idempotency keyed
      per (action_id, params) fingerprint over the ALLOWED lineage — a re-sent
      chain skips exactly its already-applied steps (blocked applies never
      count) and applies the rest once each, including within-recipe duplicates.
  - suggest(dataset, limit=10) -> list[{action_id, params, reason}]
      FROM HARNESS OUTPUT (the differentiator):
        - core sentinel-string finding -> sentinel_to_null params
        - what_to_ignore matched leakage columns -> drop_leakage_columns
        - duplicate-rows finding -> dedupe_rows
        - leakage-quarantine gates -> quarantine_pii (mask) for PHI flagged columns (healthcare)
        - string-datetime columns (profiler temporal tag on strings) -> parse_dates
        - dirty numerics (currency strings) -> parse_dirty_numeric
        - imbalance findings -> (advice only, no action)
        - group/temporal keys present -> split_train_test suggestion (group_column)
      Each suggestion carries reason citing the finding/gate id.
    Tests must prove: dropping the resolved target is BLOCKED; drop of leakage column makes the
    blocker gate PASS (diff shows resolved); sentinel_to_null clears the sentinel finding; force=True overrides.

### charts.py (agent: platform-charts)
- make_chart(lake, dataset, kind, columns=None, version=None, **opts) -> dict (Vega-Lite v5 JSON spec)
    kinds: histogram (numeric), bar (categorical top-N), time_series (temporal col + measure),
    scatter (x,y), box (approx via binned stats: use quantile-based summary in the spec),
    correlation (numeric cols pairwise Pearson -> rect heatmap), missingness (per-column null bars),
    feature_vs_target (numeric: binned mean-target-rate curve + box-by-class; categorical: target-rate bars — wave 12),
    compare (one column, two versions overlaid: shared-edge histograms / union top-N bars — wave 12),
    agg_time_series (daily/weekly/monthly mean+count, aggregated server-side, never raw rows — wave 12),
    profile_dashboard (auto 6-chart grid from profile + domain hints; if domain=timeseries lead with time_series)
    Wave 12 (B2): every kind renders on the bounded ANALYSIS SAMPLE (datalake.ANALYSIS_SAMPLE_ROWS
    = 50k strided rows — the harness's own sample), streamed chunk-wise, never a full get_rows
    materialization; descriptions disclose the sampling when a version exceeds the cap.
    Validate column existence + dtype fit with clear errors. Use the profiler's semantic tags to pick defaults.
- column_chart_links(lake, dataset, columns, version=None) -> dict[column -> "kind/column"] (wave 12 wiring)
- render_html(charts: list[dict], title, out_path) -> str  (single-file HTML w/ vega-embed CDN)
- ascii_preview(lake, dataset, column, bins=30, width=40, kind=None, version=None) -> str  (terminal histogram;
    kind-aware previews: feature_vs_target rate ladder, agg_time_series monthly table)
- All specs must be JSON-serializable (json.dumps test) and self-contained data (inline "values").
- Run-card wiring (wave 12, blocker #3): build_run_card auto-emits charts_v<N>.html (profile dashboard)
  next to the runcard sidecars — deterministic filename, sha256 recorded on the card's "charts"
  section, regeneration byte-identical; every harness finding's affected_columns carry
  "see chart: kind/column" links on the card (run_card.chart_sidecar_path / emit_chart_sidecars).

### mcp_server.py + cli.py (agent: platform-mcp-cli)
mcp_server.py — stdio MCP server (newline-delimited JSON-RPC 2.0 on stdin/stdout):
  - initialize -> result: {protocolVersion: client's or "2025-06-18", capabilities: {tools: {}}, serverInfo: {name: "agentml-platform", version: "0.1.0"}}; then accept notifications/initialized; tools/list -> tool schemas (name, description, inputSchema); tools/call -> content: [{type: "text", text: <json result>}]
  - tools: ping, list_datasets, ingest_file(name, path, **load_kwargs), get_dictionary(name), run_harness(name), list_actions, suggest_actions(name), apply_action(name, action_id, params, force), get_lineage(name), make_chart(name, kind, columns), verify_report(name, claims)
  - verify_report: wraps HarnessOrchestrator /verify logic (services/orchestrator_service) — reuse, don't reimplement.
  - Robust: unknown method -> JSON-RPC error -32601; parse errors -32700; never crash the loop.
cli.py — argparse subcommands (stdlib only):
  ingest (--file/--url/--rows-json), ls, dict <name>, harness <name>, prep suggest <name>, prep list-actions,
  prep apply <name> <action_id> --params '<json>', lineage <name>, chart <name> <kind> [--columns ...] [--html out],
  verify <name> --claims '<json>', mcp (launch server), repl? (no). Human-readable tables; --json flag.
  Chart ascii preview printed for histogram/bar/missingness.

## Tests (each agent writes its own)
tests/test_platform_<part>.py — pydantic models, tmp_path DataLake roots, small synthetic rows
(5-30 rows), NO network. Executor tests: use a tiny flawed dataset (leakage column + sentinel strings
+ resolved target) proving BLOCK rules + suggest(). Charts: assert valid JSON + vega keys.
MCP: feed initialize/tools-list/tools-call over piped stdio. All tests offline & fast (<60s).
