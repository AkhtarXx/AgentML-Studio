# MCP server + CLI (`studio/mcp_server.py`, `studio/cli.py`)

Two transports, one implementation: every tool is implemented once in
`studio.mcp_server.StudioTools` — the stdio **MCP server** and the argparse
**CLI** both call it, so the two surfaces can never drift apart.
`verify_report` reuses the orchestrator's own `POST /verify` implementation
(`HarnessOrchestrator.verify_agent_report` — the exact internal function the
FastAPI endpoint in `services/orchestrator_service/app.py` calls); it is not
reimplemented here.

## MCP tools (stdio, newline-delimited JSON-RPC 2.0)

Launch: `python -m studio.mcp_server [--root LAKE_ROOT] [--ingest-root PATH]` (root default:
`$AGENTANALYSE_LAKE_ROOT` or `./datalake`; `ingest_file` may only read files under the ingest
root, default `$STUDIO_INGEST_ROOT` or the current folder). One JSON message per line on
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
| `ingest_file` | `name`, `path`, `replace?`, `load_kwargs?`, `target?` | DatasetHandle fields + `dictionary_pointer` (column names, `via: get_dictionary(name)`) |
| `ingest_url` | `name`, `url`, `replace?`, `load_kwargs?`, `target?` | DatasetHandle |
| `sync_warehouse` | `job` | Version and row count for an operator-configured [warehouse job](warehouse.md). Available when `STUDIO_WAREHOUSE_CONFIG` is set. |
| `explore_dataset` | `name`, `target?` | grain and key, entity, time span, column health, missingness patterns, monthly jumps, target links, redundant columns |
| `compare_versions` | `name`, `reference_version`, `current_version?`, `target?` | schema changes, per-feature drift, unseen categories, shared rows, conflicting labels, adversarial AUC |
| `query_dataset` | `name`, `sql`, `max_rows?=200` (max 5000) | one read-only DuckDB SELECT over table `data` (sandboxed: this dataset only, 2 GB, 4 threads, 60 s) |
| `split_dataset` | `name`, `target`, `group_column?`, `time_column?`, `test_fraction?=0.2` (0.05-0.5), `seed?=0` | `manifest_id`, train/test/excluded row counts, split warnings |
| `train_model` | `name`, `manifest_id`, `config` (TrainingConfig: `task`, `features`, `boosting?`, ...) | selected model, candidates, held-out scores incl. AUC/Gini/KS, warnings; leaky and protected columns are refused |
| `get_dictionary` | `name` | DataDictionary (dtype, tags, null ratio, unique count, samples, domain notes) |
| `run_harness` | `name`, `refresh?` | trimmed harness summary: industry, sub_domain, gate failures, findings (id/severity/title), `agent_checklist_count` |
| `list_actions` | — | `[ActionSpec]` (action_id, category, params_schema, harness_guarded) |
| `suggest_actions` | `name`, `limit?=10` | harness-driven suggestions; every reason cites a finding/gate id |
| `apply_action` | `name`, `action_id`, `params?` (no `force`: an operator enables overrides with `AGENTML_ALLOW_FORCE=1`) | ActionResult (blocked/blocked_reason, new_version, gate+findings diffs, notes) |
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
`1` handled error (friendly message on stderr), `2` `check` found a blocking data problem. A blocked `prep apply` is a
recorded outcome, not a failure (exit 0). Since Fix Wave 7, `drift` also
exits `1` when its comparison contains FAILED blocker-severity findings
(schema loss, type change, role/unit conflict) — warnings never gate, and
the full report is always written first. CI scripts that never checked
`drift`'s exit code are unaffected; those that do now gate on it.

| command | purpose |
|---------|---------|
| `ingest --name N (--file P \| --url U \| --rows-json F) [--replace \| --append] [--max-rows N] [--target COLUMN]` | register a dataset; files are streamed (capped at 10,000,000 rows unless `--max-rows`) and the harness and dictionary run on a 50k-row strided sample; `--target COLUMN` pins the label. `--append` (Fix Wave 7) registers the source as the NEXT version of an existing dataset — the monthly re-delivery seam: auto-drift receipt vN→vN+1, eval-claims re-verification and a run card all fire on the same version chain; `--replace` is the full reset it always was (versions, lineage and claims die) |
| `ls` | list datasets |
| `dict NAME` | auto data dictionary |
| `harness NAME [--refresh]` | trimmed harness summary |
| `prep list-actions` | registered actions |
| `prep suggest NAME [--limit N]` | harness-driven suggestions |
| `prep apply NAME ACTION_ID --params '<json>' [--force]` | guarded apply (B1/B2/B3 rules) |
| `lineage NAME` | transformation history |
| `chart NAME KIND [--columns a,b] [--version N] [--html OUT] [--ascii COL]` | Vega-Lite spec to stdout |
| `verify NAME --claims '<json>'` | POST /verify semantics |
| `export NAME [--odcs OUT] [--openlineage OUT]` | ODCS v3.x contract and/or OpenLineage facet |
| `sql NAME "SELECT ... FROM data" [--version N] [--max-rows 200]` | read-only DuckDB SQL (needs `.[scale]`) |
| `check (--file F \| --name N) --target C [--group-column G] [--time-column T] [--fail-on blocker\|warning]` | leakage / fairness / split gate; exit 2 when the data must not be modelled |
| `predict --model M --file F --output O [--keep COL]` | score a CSV with a model saved by `studio.fit(...).save()` |
| `llm status\|login\|logout\|models\|use` | connect Cloudflare / OpenAI / Claude API keys (stored in the OS keyring) and pick a model |
| `ask "QUESTION" [--provider P] [--model M] [--allow-writes] [--max-turns 20] [--ingest-root PATH]` | AI data scientist driving these tools |
| `warehouse-connect PROVIDER [ACTION]`, `warehouse-sync` | Snowflake / Databricks, see [warehouse.md](warehouse.md) |
| `mcp` | launch the stdio MCP server |

`chart` contract: stdout is the spec JSON (indent=2 human, compact `--json`);
`--ascii COL` replaces it with the terminal histogram; `--html OUT` also
renders a single-file HTML page and reports the path on stderr, so stdout
stays machine-parseable.

### Training preparation

Create a split from a registered dataset, fit the selected columns on the
training partition, then apply the saved state to either partition.

```sh
agentml-studio prep split loans --target default_flag --group-column customer_id --time-column application_date --cutoff 2025-01-01 --output split.json
agentml-studio prep fit-imputer loans --manifest split.json --columns loan_amnt --statistic median --output imputer.json
agentml-studio prep verify-training loans --manifest split.json --state imputer.json
agentml-studio prep apply-imputer loans --manifest split.json --state imputer.json --partition test --output test.json
```

Use `--version` to select an older lake version. Omit `--time-column` for a
seeded row or group split. A time split can infer a cutoff from `--test-fraction`,
or use the provided ISO date or timestamp. Test timestamps begin at the cutoff.
Training timestamps are strictly before the cutoff minus `--gap-seconds`.
Entities with valid observations on both sides of the cutoff are excluded in a
combined split. The manifest records each excluded row and its reason.

The training commands read the stored CSV snapshot with nonempty cells as
strings and empty cells as nulls. Learned numeric fill values are numbers.
Imputation preserves observed values, targets, and partition keys. An
unresolved column stays unfilled. Outputs use new paths when `--output` is
provided. The dataset in the lake retains its existing versions.

`verify-training` returns a JSON verdict and exits successfully when the
requested evidence can be reproduced. Supply `--require-imputer` to require a
fit artifact. HTTP clients can submit the same evidence in the optional
`execution_evidence` object on `POST /verify`, together with the full ordered
source rows in `sample_rows`. The result verifies split and imputation state
against the input rows.

### Reference drift and imputation evaluation

```sh
agentml-studio drift loans --reference-version 1 --version 2 --policy reference.json --output drift.json
agentml-studio prep benchmark-imputation loans --manifest split.json --column loan_amnt --strategy gap --fraction 0.1 --output missingness.json
```

A reference policy can contain `columns`, `missing_delta` and `distribution_distance`. Each named reference column can declare `aliases`, `role`, `unit` and `required`. Supply `--candidate-policy` when candidate units and roles are known. The report includes a dictionary with unresolved roles, both data hashes, numeric or categorical distribution checks, and ODCS and OpenLineage objects. The default thresholds are project conventions.

Exit codes (Fix Wave 7): `0` for a clean or warning-only comparison, `1`
when any blocker-severity check failed (missing column, type change,
role/unit conflict). Warning-severity findings (missingness delta,
distribution distance, join fan-out, PK duplicates) and info findings
(new columns) never gate — the same severity discipline the save receipts
use. The report (stdout or `--output`) is always written before the exit
code is decided, so a gating run leaves the evidence behind.

The imputation benchmark masks observed test cells using a fixed seed. `--strategy covariate` requires `--covariate NAME`. A chronological manifest allows `gap` and enables past-only and offline interpolation comparisons. `--neighbor-graph` accepts JSON mapping an entity to its neighbors and positive weights for offline numeric reconstruction. `--sentinel` is repeatable. The report records original mask status and unresolved counts.

### Baseline training and scarcity experiments

The minimal training config is a JSON object such as `{"task":"classification","features":["loan_amnt","income"]}`. Binary classification and numeric regression are available. Set `discover` to `true` to compare automatically proposed features against a plain model. `derived` accepts named `log_abs`, `difference`, `day_of_week`, `lag`, `hour_of_day`, `month`, `year`, `haversine`, and `abs_datetime_difference` operations with explicit source `columns` (the last five share their math with the prep actions' `datetime_parts`, `haversine_distance` and `datetime_difference`; the datetime-part and difference operations may read the manifest's time column, and `haversine` takes four coordinate columns; `year` is proposed by `discover` only when the sampled timestamps span two or more calendar years — KC9 §gap 1). Set `unavailable` for fields that are outside the prediction-time boundary. The trainer also applies domain exclusions and always excludes target and split keys from direct features. For 3+ class targets, `rare_class_action` decides what happens to classes too rare to survive a split (`"fail"` default keeps the hard gate; `"exclude"` drops classes under `rare_class_min_rows`=10 rows from fitting and test scoring with a disclosed note; `"merge"` pools them into an `__OTHER__` bucket first — KC11's 6-row TREA finding).

Install `pip install ".[boosting]"` and set `"boosting": true` in the training config to add a deterministic CPU LightGBM candidate. It competes on the same inner validation rows as the existing models, using Brier loss for classification and MAE for regression. The verifier refits LightGBM from the recorded training split before replaying its predictions.

For binary or multiclass text data, install `pip install ".[text]"` and supply separate labeled and prediction CSVs. The command uses training-only validation to select a sparse text model, refits on the labeled CSV, and returns class probabilities and prediction IDs as JSON.

```sh
agentml-studio text-train --train train.csv --predict test.csv --text-column text --target label --id id --output text-results.json
```

For image classification, install `pip install ".[image]"`. The label and prediction-ID CSVs reference unique image basenames in separate ZIP archives. Studio chooses a class-prior, spatial color, or compact residual classifier on the training validation split, then refits and returns probabilities by ID. Use `--metric roc_auc` for an AUC-based task or the default `log_loss`. Enable `--horizontal-flip` for training only when a flip preserves labels.

```sh
agentml-studio image-train --train-labels train.csv --train-images train.zip --predict-ids sample.csv --predict-images test.zip --id id --target label --output image-results.json
```

For audio classification, install `pip install ".[audio]"`. Provide WAV archives, a label CSV and a prediction-ID CSV. Identifiers can be full archive paths or unique basenames. Studio converts each waveform to mono, resamples it and computes a log-mel spectrogram over the configured clip duration. The classifier compares class priors, pooled spectral features and a compact residual network. Set `--group` to a speaker or source-recording column to keep each group on one side of the training validation split.

```sh
agentml-studio audio-train --train-labels train.csv --train-audio train.zip --predict-ids sample.csv --predict-audio test.zip --id filename --target label --group speaker --duration 1 --output audio-results.json
```

For numeric multiclass targets, install `pip install ".[multiclass]"`. Supply explicit numeric features and use separate CSVs for labels and predictions. Studio fits median imputation, scaling and candidate selection on the labeled rows and writes class probabilities indexed by the prediction IDs.

```sh
agentml-studio multiclass-train --train train.csv --predict test.csv --id id --target label --features width height weight --output multiclass-results.json
```

```sh
agentml-studio train loans --manifest split.json --config training.json --output model-run.json
agentml-studio train loans --manifest split.json --verify-run model-run.json
agentml-studio scarcity loans --manifest split.json --training-config training.json --config scenario.json --output scarcity-run.json
agentml-studio scarcity loans --manifest split.json --training-config training.json --config scenario.json --verify-run scarcity-run.json
```

The trainer chooses on an inner validation split and refits on the outer training rows. Model reports name the selection metric and include fold state, holdout predictions, and optional subgroup metrics with a minimum support floor. Classification also produces an advisory review queue based on inner-validation predictions. Provide `group_report` to request subgroup metrics and `intended_use` and `prediction_time` to document the task.

`agentml-studio monitor loans --manifest split.json --training-run model-run.json --version 2` replays the fitted model on a later lake version. It reports prediction PSI, versioned data checks, and classification calibration when outcomes are available. Set `--psi-threshold` and `--calibration-delta` to the documented criteria for the use case.

Scarcity configuration accepts `scenario` (`small_dataset`, `rare_class`, or `few_labels`), `fraction`, `generated_rows`, `seed`, and `generation_policy`. The policy can specify feature `allowed_values`, `bounds`, and `preserve_pairs`. The conditional generator creates an experimental augmentation artifact whose provenance can be verified independently of model scores. Its report includes exact-match and constraint rejection counts. A few-label scenario evaluates pseudo-labeling where the confidence threshold admits candidates. Each predictive comparison uses the original real test partition. Generated rows carry no formal privacy guarantee.

### Typed workflows

An audit plan can be `{"objective":{"task":"audit"}}`. For prediction, provide an objective with `task` set to `predict`, an explicit `target`, optional `group_column`, `time_column` and `cutoff`, and the training config nested under `training`. A custom plan can supply `steps` with an `id`, `action`, and `depends_on`. The CPU-only runner supports `profile`, `split`, `train`, and `verify`, checks dependencies and budgets, and returns a clarification when the prediction objective is underspecified.

```sh
agentml-studio workflow loans --plan plan.json --output workflow-run.json
agentml-studio workflow loans --plan plan.json --verify-run workflow-run.json
```

Independent grading replays the applicable checks using the saved artifacts and source version. The workflow can be called by an external planner through the same typed specification.

### Point-in-time relational preparation

Register the anchor and feature tables separately. A plan names the exact lake versions and declares the entity keys, prediction and event timestamps, availability timestamp, feature mapping and optional maximum age in seconds.

```json
{
  "anchor": {"dataset": "loans", "version": 1},
  "keys": ["customer_id"],
  "prediction_time": "application_date",
  "sources": [{
    "dataset": "balance_history", "version": 1,
    "keys": ["account_owner"], "event_time": "measured_at", "available_time": "published_at",
    "fields": {"balance": "historical_balance"}, "max_age_seconds": 2592000
  }]
}
```

```sh
agentml-studio relate --plan relationship.json --output joined.json
agentml-studio relate --verify-run joined.json --register-as loans_with_history
```

At each anchor, the event must be strictly earlier and the revision available by the prediction time. Equally recent event revisions use the latest eligible availability time. Timestamps use ISO format at microsecond precision, with UTC assumed when there is no offset. Use the real first availability time for each retained revision. Keys compare the exact stored text. Unmatched anchors retain their row and receive null feature values. New columns within each feature source sort by output name. Replay checks the pinned sources, matched row indices and output. Registering records the original artifact digest in the new dataset profile.

### Projection from nested JSON

The projection plan selects one nonempty array and maps paths inside each record to scalar columns. String segments select object keys and integer segments select array positions. An empty `records` path refers to a top-level array. The source must fit within 64 MiB, and `max_records` can bound the projection further.

```json
{"records":["payload","events"],"fields":[
  {"name":"asset","path":["metadata","id"],"kind":"string","required":true},
  {"name":"height","path":["media","shape",0],"kind":"integer"}
]}
```

```sh
agentml-studio project-json --source events.json --plan projection.json --output projected.json
agentml-studio project-json --source events.json --verify-run projected.json --register-as events
```

Optional missing fields become null. Incorrect containers, non-scalar values and incompatible declared types raise errors. Replaying requires the same source bytes. Projection artifacts preserve JSON scalar types. Registration follows the normal CSV storage rules documented in [DataLake](01_datalake.md).

### Rolling-origin forecast benchmark

Use a plan with a versioned `snapshot`, `time_column`, `value_column`, `cadence_seconds`, `season_steps`, and `horizons`. Optional `entity_column`, `stride_steps`, and `max_windows` control the independent series and evaluation size.

```json
{"snapshot":{"dataset":"readings","version":1},"time_column":"observed_at",
 "value_column":"temperature","cadence_seconds":3600,"season_steps":24,
 "horizons":6,"stride_steps":6,"max_windows":500}
```

```sh
agentml-studio forecast --plan forecast.json --output backtest.json
agentml-studio forecast --verify-run backtest.json
```

Last value and seasonal naive use the same origin and actual values for comparison. A missing seasonal history slot or missing future actual excludes the whole window from the paired scores. Per-horizon counts, MAE and RMSE are reported with each skipped origin. Duplicate entity-times and timestamps off the fixed cadence raise errors.

Set `seasonal_mean_cycles` to add a candidate that averages each position in the last complete cycles. For a daily series with a weekly pattern, use `season_steps: 7`. For an hourly series with a daily pattern, use `season_steps: 24`. All candidates are evaluated on windows with the required full history.

Set `selection_cutoff` to an ISO date or timestamp to select the candidate with the lowest validation MAE. Validation targets end on or before the cutoff. Holdout origins are at or after the cutoff, and windows spanning the cutoff are counted separately. The selection report includes the holdout scores and the validation choice. When there are no eligible validation windows, the choice is empty.

The benchmark treats a measurement as available at its observation timestamp. Use a point-in-time join or prepare a series with validated availability timestamps for delayed or revised measurements.

### Typed temporal graph audit

The graph plan declares versioned `nodes` and `edges` snapshots, node ID/type columns, edge `source`, `destination`, `relation`, `event_time` and `available_time` columns, a UTC-capable `cutoff`, and `relation_types` as a mapping such as `{"view":["user","item"]}`. History requires both timestamps to be strictly earlier than the cutoff. The report checks endpoint and relation types, counts rejected rows, and groups valid evaluation edges using nodes observed in history.

```sh
agentml-studio graph-audit --plan graph.json --output graph-audit.json
agentml-studio graph-audit --verify-run graph-audit.json
```

### Histogram classification for large numeric CSVs

The histogram command reads selected numeric columns in chunks and uses a float32 matrix. It keeps singleton classes in the fit partition, caps the validation sample at approximately 72,000 rows, chooses by validation accuracy, and returns class labels in prediction input order. Fit and prediction matrices must fit in memory. Use the `large-tabular` extra.

```sh
pip install ".[large-tabular]"
agentml-studio multiclass-histogram --train train.csv --predict unseen.csv --id row_id --target cover_type --features elevation slope hillshade --output predictions.json
```

### Multi-label text classification

Give Studio a text column and one binary 0/1 column per label. Multiple labels can apply to the same row. Studio compares sparse hashed word and character models and their equal blend by validation macro ROC AUC. Output probabilities are per label in the requested order.

```sh
pip install ".[text]"
agentml-studio text-multilabel-train --train labeled.csv --predict unseen.csv --id row_id --text-column comment --labels spam abuse --output probabilities.json
```

### English and Russian text normalization

Use ordered token CSVs or single-CSV ZIP archives. Prediction inputs need `sentence_id`, `token_id`, and `before`. Training also needs `after` and `class`. Studio keeps complete sentences together for validation and compares copying tokens, learned mappings, context, format rules, and numeric templates learned from training examples. The command writes one JSON object per input token in a JSONL file. Install the `text-normalization` extra.

```sh
pip install ".[text-normalization]"
agentml-studio normalize-text --train words_train.csv.zip --predict words_unseen.csv.zip --language en --output spoken.jsonl
```

### Crystal property regression

Give Studio two CSV manifests containing identifiers and geometry paths relative to each CSV. Include the numerical target columns in the training manifest. Geometry files need atomic positions and a periodic unit cell. Studio compares composition-only and geometry feature sets by validation MAE or RMSLE and chooses a model for each property.

```sh
pip install ".[crystal]"
agentml-studio crystal-train --train train.csv --predict unseen.csv --targets bandgap formation_energy --geometry geometry --format extxyz --metric rmsle --output predictions.json
```

### Large mixed-table binary classification

Give Studio a training CSV, a prediction CSV and the feature columns available when making predictions. Use a distinct ID and target column. Studio trains histogram-boosted trees on a stratified split and selects by validation ROC AUC. It can use ordinary low-cardinality categories and automatically compare positional character features for high-cardinality fixed-width alphanumeric columns. Encodings are inferred from the fit rows. The result contains positive-class probabilities and prediction IDs.

```sh
pip install ".[large-tabular]"
agentml-studio large-tabular-train --train train.csv --predict test.csv --id row_id --target outcome --features weight product_code --output predictions.json
```

Install the `tabular-neural` extra alongside `large-tabular` and pass `--neural-epochs 16` to include the residual neural candidate. It uses training-fitted numeric scaling, explicit missing-value indicators, periodic numeric embeddings, and learned categorical embeddings. All candidates use the same validation rows and the final selection is refitted on the complete training table.

### Wide binary classification

Give Studio a training matrix, a one-dimensional label vector, and an independent prediction matrix with features in the same order. Use NumPy `.npy` for dense matrices and SciPy `.npz` for sparse matrices. Labels can be numeric or strings in a NumPy `.npy` vector. The output gives probabilities for the second class in the reported sorted class list, in prediction row order.

Studio compares candidates using stratified cross-validation and refits the selected candidate on all training rows. Every fold fits its own imputation, scaling and supervised feature selection. This command assumes independent rows. The sparse path keeps the feature matrix sparse.

```sh
pip install ".[wide]"
agentml-studio wide-train --train training.npz --labels labels.npy --predict unseen.npz --output prediction.json
```

### Paired document restoration

Install the `restore` extra for this command. Give Studio matching PNG filenames in the noisy and clean training folders, and an independent set of scans in the prediction folder. Prediction scans can reuse filenames from training when they are different files. Studio compares four methods using pixel RMSE on whole validation pages. The new output directory receives grayscale PNGs at the original dimensions and a report with the method and validation scores.

```sh
pip install ".[restore]"
agentml-studio document-restore --train-noisy scans/train --train-clean clean/train --predict scans/new --output-directory restored
```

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
