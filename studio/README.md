# AgentML Studio — Guardrailed Data & ML Workspace

**AgentML Studio** (`studio/`) is the interactive data lake, automated data dictionary, guardrailed preprocessing engine, visualization suite, deterministic claim verifier, and Model Context Protocol (MCP) server for **[AgentML Studio](../README.md)**.

The core runs on the Python standard library (`sqlite3`, `csv`, `json`, `hashlib`, `hmac`) plus `numpy` and `pydantic`. Optional extras add DuckDB SQL (`.[scale]`), the notebook API (`.[notebook]`), warehouse drivers (`.[warehouse]`), LLM providers (`.[llm]`) and MLflow logging (`.[mlflow]`).

---

## 🏗️ Core Subsystems

| Module | File | Responsibility | Detailed Spec |
| :--- | :--- | :--- | :--- |
| **1. Data Lake & Registry** | [`datalake.py`](./datalake.py) | SQLite dataset registry, immutable versioned CSV storage, CSV formula-injection neutralization, prompt-injection ingest scanning, and SHA-256 content addressing. | [`docs/01_datalake.md`](./docs/01_datalake.md) |
| **2. Auto Data Dictionary** | [`datalake.py`](./datalake.py) (`DataLake.dictionary`) | Deterministic schema profiler + domain-harness annotator (attaches semantic tags, WoE/IV notes, HIPAA PHI warnings, fair-lending guidance, and target resolution). | [`docs/01_datalake.md`](./docs/01_datalake.md) |
| **3. 30 Preprocessing Actions** | [`actions/`](./actions) | 30 pure-stdlib data transformations across 8 categories (`schema`, `missing`, `clean`, `filter`, `transform`, `reshape`, `domain`, `split`), each paired with a reviewable `pandas` code emitter. | [`docs/02_actions.md`](./docs/02_actions.md) |
| **4. Guardrailed Executor & PrepSession** | [`executor.py`](./executor.py) / [`prep_session.py`](./prep_session.py) | Runs before/after domain harness evaluations on every transformation, enforces blocker rules (**B1–B3**), emits standalone `.py` scripts, and records hash-chained tamper-evident lineage. | [`docs/03_executor.md`](./docs/03_executor.md) |
| **5. Chart & Dashboard Engine** | [`charts.py`](./charts.py) | Compiles Vega-Lite v5 JSON specifications, self-contained HTML bundles, and terminal ASCII chart previews (including automated multi-panel `profile_dashboard`). | [`docs/04_charts.md`](./docs/04_charts.md) |
| **6. CLI & 17-Tool MCP Server** (18 with `sync_warehouse` when `STUDIO_WAREHOUSE_CONFIG` is set) | [`cli.py`](./cli.py) / [`mcp_server.py`](./mcp_server.py) | Unified command-line interface (`agentml-studio` / `python -m studio.cli`) and newline-delimited JSON-RPC 2.0 `stdio` MCP server (`protocolVersion: 2025-06-18`). | [`docs/05_mcp_cli.md`](./docs/05_mcp_cli.md) |
| **7. Standards Exporters** | [`exporters.py`](./exporters.py) | Exports harness quality gates and evaluation results to **ODCS v3.x (Open Data Contract Standard)** and **OpenLineage `dataQualityAssertions`** facets. | [`docs/06_exporters.md`](./docs/06_exporters.md) |

Original build brief (historical): [`CONTRACTS.md`](./CONTRACTS.md)

---

## 🛡️ Hard Guardrails & Security Model

1. **B1 — No New Blocker Quality Gates:** If an action introduces a new critical/blocker domain quality gate failure, the executor blocks the commit and preserves the prior version.
2. **B2 — Target Column Protection:** Any attempt to drop or overwrite the resolved target column is automatically rejected.
3. **B3 — Empty-Out & Collapse Protection:** Transformations that zero out rows or collapse target variance are blocked.
4. **Operator-Only Force Override (`AGENTML_ALLOW_FORCE`):** The `force` parameter is completely omitted from the MCP tool input schema so an LLM cannot bypass guardrails. Only a human operator who sets `AGENTML_ALLOW_FORCE=1` in the server environment or uses the CLI can force an override.
5. **Operator-Keyed HMAC PII Quarantine (`AGENTML_PII_KEY`):** `quarantine_pii(..., method="hash")` uses HMAC-SHA256 keyed by an operator secret (`AGENTML_PII_KEY` env var or lake `.pii_key` file). Model-supplied secrets or salts are rejected, and raw keys are never written to lineage or emitted code.
6. **Tamper-Evident Lineage:** Every lineage entry in `lineage.jsonl` is cryptographically chained (`prev_entry_hash` $\rightarrow$ `entry_hash`) with a `lineage_chain.json` witness sidecar.

---

## 🖥️ CLI Reference

```bash
# Ingest & inspect
python -m studio.cli ingest --name credit --file german_credit.csv
# .xlsx workbooks ingest through the same loader (the first sheet with data;
# `sheet=` selects another via the Python API, e.g. register_file(..., sheet="Q2"))
python -m studio.cli ingest --name ledger --file ledger.xlsx
# Monthly re-delivery = the NEXT version of the same dataset (--append; never a reset):
# auto-drift receipt vN->vN+1, eval-claims re-verified, run card emitted
python -m studio.cli ingest --name close --file close_june.xlsx --append
python -m studio.cli ls
python -m studio.cli dict credit

# Run domain harness & get action recommendations
python -m studio.cli harness credit
python -m studio.cli prep suggest credit

# Apply a guardrailed transformation & inspect lineage
python -m studio.cli prep apply credit drop_leakage_columns --params '{"columns": ["post_default_recovery"]}'
python -m studio.cli lineage credit

# Generate charts & verify report claims
python -m studio.cli chart credit profile_dashboard --html dashboard.html
python -m studio.cli verify credit --claims '[{"name":"row_count","value":1000}]'

# Export ODCS v3.x or OpenLineage contract
python -m studio.cli export credit --odcs credit_contract.yaml --openlineage credit_facet.json

# Fast read-only SQL over a dataset (DuckDB, needs .[scale])
python -m studio.cli sql credit "SELECT purpose, AVG(default) FROM data GROUP BY 1"

# CI gate: exit 2 when the data must not be modelled
python -m studio.cli check --file german_credit.csv --target default

# CI gate: exit 1 when version drift contains blocker findings (missing
# column / type change); warnings never gate
python -m studio.cli drift credit --reference-version 1

# Score new rows with a model saved by studio.fit(...).save("model.json")
python -m studio.cli predict --model model.json --file new.csv --output scored.csv --keep id

# AI data scientist on your own API key (Cloudflare / OpenAI / Claude)
python -m studio.cli llm login --provider anthropic
python -m studio.cli ask "Which columns in credit are safe to train a default model on?"
```

For notebooks, `from studio import explore, compare, history_features, asof_join, Encoder, check, split, fit`
works directly on pandas DataFrames; see the [root README](../README.md).

For model preparation, use the [training preparation CLI](./docs/05_mcp_cli.md#training-preparation) to create replayable splits and train-only imputation artifacts from a fixed lake version.
