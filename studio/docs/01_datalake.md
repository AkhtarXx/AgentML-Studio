# DataLake — one-place ingest (mini data lake)

`platform/datalake.py` — the lake that turns the harness into a product: register any
tabular rows once, get versioned storage, the full harness verdict, an auto data
dictionary, and auditable lineage.

## Usage

```python
from studio.datalake import DataLake

lake = DataLake()                                   # root ./datalake (or DataLake(root=...))
handle = lake.register_rows("loans", rows)          # or register_file / register_url
handle = lake.register_file("iris", "data.csv", has_header=True)

lake.get_rows("loans")                # best-effort typed rows of the latest version
lake.get_rows("loans", version=1)      # any stored version
lake.get_profile("loans")              # stored DatasetProfile (sidecar json)
lake.run_harness("loans")              # FULL orchestrator result dict; cached per (dataset, version)
lake.dictionary("loans")               # profile stats + harness domain notes per column
lake.save_version("loans", new_rows)   # -> 2 (writes data_v2.csv, refreshes profile + snapshot)
lake.append_lineage(entry); lake.get_lineage("loans")   # LineageEntry JSONL history
```

`run_harness` caches per `(dataset, version, sample_rows)` in the sqlite `runs` table
(registration and `save_version` seed it); it ALWAYS re-runs when `sample_rows` differs
or `refresh=True`.

## Storage layout

```
datalake/
  lake.sqlite                     tables: datasets, versions, runs (harness cache)
  datasets/<name>/data_v*.csv     versioned rows (canonical strings — the source of truth)
  datasets/<name>/profile.json    DatasetProfile.model_dump() of the latest version
  datasets/<name>/harness_snapshot.json   last FULL harness run on the latest version
  datasets/<name>/lineage.jsonl   one LineageEntry per applied action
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
