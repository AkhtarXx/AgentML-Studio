# DataLake — one-place ingest (mini data lake)

`studio/datalake.py` — the lake that turns the harness into a product: register any
tabular rows once, get versioned storage, the full harness verdict, an auto data
dictionary, and auditable lineage.

## Usage

```python
from studio.datalake import DataLake

lake = DataLake()                                   # root ./datalake (or DataLake(root=...))
handle = lake.register_rows("loans", rows)          # or register_file / register_url
handle = lake.register_file("iris", "data.csv", has_header=True, target="species")  # target pins the label
handle = lake.register_file("ledger", "ledger.xlsx", sheet="Q2")   # .xlsx: first data sheet by default

lake.get_rows("loans")                # best-effort typed rows of the latest version
lake.get_rows("loans", version=1)      # any stored version
lake.get_profile("loans")              # stored DatasetProfile (sidecar json)
lake.run_harness("loans")              # FULL orchestrator result dict; cached per (dataset, version)
lake.dictionary("loans")               # profile stats + harness domain notes per column
lake.save_version("loans", new_rows)   # -> 2 (writes data_v2.csv, refreshes profile + snapshot)
lake.append_lineage(entry); lake.get_lineage("loans")   # LineageEntry JSONL history
lake.query("loans", "SELECT grade, AVG(default) FROM data GROUP BY 1")   # DuckDB SQL, needs .[scale]
```

`run_harness` caches per `(dataset, version, sample_rows)` in the sqlite `runs` table
(registration and `save_version` seed it); it ALWAYS re-runs when `sample_rows` differs,
when `refresh=True`, or when the engine fingerprint (a hash of the harness, router and
profiler sources) changes, so upgrades never serve stale verdicts. The cache is checked
before any rows are read.

## Large data

- **Streaming ingest.** `register_file` / `register_url` stream rows from disk to the stored
  CSV; memory stays bounded by the analysis sample, not the file size (10M rows ~0.9 GB peak).
  The default cap is `LAKE_FILE_MAX_ROWS = 10_000_000`; rows past the cap are still counted in
  profile metadata `lake_rows_seen`, and the CLI warns. Pass `max_rows=` to change the cap.
- **Sampled analysis.** Profiling and the harness run on an evenly strided sample of
  `ANALYSIS_SAMPLE_ROWS = 50_000` rows across the whole file (`lake_analysis_rows` in metadata);
  row counts stay exact. `get_rows()` still loads a full version into memory.
- **SQL.** `query(name, sql, version=None, max_rows=1000)` runs one read-only `SELECT` over the
  version as table `data`, from a typed `data_vN.parquet` sidecar built on first use. The
  DuckDB connection may read only that file (`allowed_paths`, external access off, settings
  locked), has 2 GB memory, 4 threads and a 60 s timeout, and refuses introspection functions.

## Storage layout

```
datalake/
  lake.sqlite                     tables: datasets, versions, runs (harness cache)
  datasets/<name>/data_v*.csv     versioned rows (canonical strings — the source of truth)
  datasets/<name>/profile.json    DatasetProfile.model_dump() of the latest version
  datasets/<name>/harness_snapshot.json   last FULL harness run on the latest version
  datasets/<name>/data_v*.parquet typed copy for query()/sql, built on first query
  datasets/<name>/lineage.jsonl   one LineageEntry per applied action
  datasets/<name>/lineage_chain.json   hash-chain witness (head hash + counts)
  datasets/<name>/ingest_scan.json     prompt-injection / formula survey of stored cells
  datasets/<name>/manifests/, models/  split manifests and model reports from the MCP tools
  code/<entry_id>.py              emitted reviewable code (written by the executor)
  downloads/                     register_url() download cache
```

## CSV lossiness (honest limitation)

Registered rows are stored as canonical strings in CSV; that single format is the
source of truth. `get_rows()` returns best-effort typed values: numeric-profiled
columns read back as int/float (via the profiler's `parse_dirty_numeric`),
boolean literals as bool, everything else stays a string. CSV is lossy for mixed
types: leading zeros in numeric columns do not survive (`"007"` -> `7`), NaN/Inf
become null, Python `True` is indistinguishable from the string `"true"`, datetime
objects become ISO strings, non-scalar values become JSON strings, and mixed
numeric/string columns read back as strings. The sqlite registry keeps counts exact.
