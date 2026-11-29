# Executor + PrepSession (03)

`studio/executor.py` (PreprocessExecutor) and `studio/prep_session.py`
(PrepSession) are the guarded preprocessing core: every action applies
through the FULL harness, gates fire at transform time, and each step emits
reviewable code + lineage.

## API

```python
from studio.datalake import DataLake
from studio.prep_session import PrepSession

session = PrepSession(DataLake())            # or PrepSession(DataLake(root=...))
session.apply("loans", "drop_leakage_columns", {"columns": ["recoveries"]})
session.apply("loans", "standardize_units", {"column": "loan_amnt", "factor": 0.45359237},
             force=False)                    # -> ActionResult
session.run_recipe("loans", [                # -> list[ActionResult]
    {"action_id": "sentinel_to_null", "params": {"sentinals": ["?"], "columns": ["credit_score"]}},
    {"action_id": "dedupe_rows", "params": {}},
], stop_on_blocker=True)
session.suggest("loans")                     # -> list[{action_id, params, reason}]
```

`PreprocessExecutor(lake, guard=None)` is the transport; `PrepSession` supplies
the guard, so the block rules live in exactly one place. Without a guard the
executor applies everything (used by tests to prove the separation).

## apply() flow

```
rows_before = lake.get_rows(dataset)            # latest stored version
before_harness = lake.run_harness(dataset)      # cached full orchestrator run
        |
        v
new_rows = apply_fn(rows_before, params)        # pure action; validated list[dict]
        |
        v
after_harness = lake.run_harness(dataset, sample_rows=new_rows)
        |         # ad-hoc pre-save run (content-hash cache key): temp profile
        |         # via profile_tabular_data(dataset, new_rows) inside the
        |         # orchestrator — exactly what the saved version would get
        v
gate_diff / findings_diff (studio.lineage)
emitted_code = code_fn(params, ctx)  ->  root/code/<entry_id>.py   (always written)
        |
        v
guard(dataset, action_id, params, context) -> (blocked, reason, notes)
        |--- blocked & not force -> lineage blocked=True; version NOT saved
        '--- allowed / forced   -> lake.save_version(...) + lineage appended
```

`ActionResult` carries rows_before/after, emitted_code, gate_diff,
findings_diff, blocked + blocked_reason, lineage_id, new_version, and notes
(e.g. `resolved gate(s): BNK-GATE-01`, `forced: block overridden (...)`).

## Block rules (PrepSession guard; checked B3 -> B2 -> B1)

| rule | blocks when | example |
|---|---|---|
| **B3** | the action produces 0 rows | `filter_rows` matching nothing |
| **B2** | the action loses the resolved target: params target `profile.metadata['resolved_target']` (or `target_column`/`target` alias) and the candidate rows no longer carry the target column, or carry < 2 distinct non-null values in it | `drop_columns(['default'])`; `cast_type(default, datetime)` nulling the label; `rename_column` moving the target name away |
| **B1** | any gate that PASSED before FAILS after at severity `blocker` (newly failing blocker gates; a gate that did not exist before does not count) | negating `loan_amnt` flips banking BNK-GATE-02 (non-negative principal) |

A blocked apply records lineage with `blocked=True` and saves NO version
(`new_version=None`); its code file is still written for the audit trail.
`force=True` overrides: the version saves, the result notes `forced: block
overridden (...)`, and the lineage entry keeps `blocked=False` with a
`"overridden by force: ..."` marker in `blocked_reason`. Newly failing
non-blocker gates and resolved gates surface as advisory notes, never blocks.

`run_recipe(dataset, steps, stop_on_blocker=True)` chains
`[{action_id, params, force?}, ...]`; with the default it stops after
recording the first blocked step, otherwise it continues on the unchanged
latest version (blocked steps never save).

## suggest() — proposals FROM the harness output, not a static catalog

Reads the cached full harness run (`lake.run_harness`) plus the stored profile
sidecar (raw sample values + semantic tags) and proposes registered actions:

| signal (source) | suggestion | reason cites |
|---|---|---|
| core sentinel-string finding | `sentinel_to_null` per flagged column (dominant sentinel) | `core_stat_sentinel_string_columns` |
| leakage: `what_to_ignore` matches + AUROC offenders | `drop_leakage_columns` | `core_stat_target_leakage_auroc` + guidance pattern |
| duplicate-rows finding | `dedupe_rows` | `core_stat_duplicate_rows` |
| failing PHI gate (healthcare) | `quarantine_pii(method='mask')` on affected columns | `hipaa_phi_unmasked_identifier` |
| string-dated temporal column (profiler tag) | `parse_dates` | profiler `temporal` tag |
| currency-string numerics (profiler tags) | `parse_dirty_numeric` | profiler `monetary`/`rate_or_ratio`/`balance` tag |
| group identifier / temporal key | `split_train_test(group_column=… / time_column=…)` | profiler `identifier`/`temporal` tag |
| class-imbalance finding | **note only** — `action_id: null`, advice in `reason` | `core_stat_class_imbalance` |

Order follows the contract list; `limit=10` caps the count; every `reason`
cites the finding_id / gate_id / profiler tag it was derived from, so
suggestions stay auditable. Metadata access is hasattr/`.get`-guarded (profiles
built before Round 5 have no `resolved_target`).
