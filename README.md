<div align="center">

# AgentML Studio

### **Multi-Industry Agentic Data Science, Guardrailed Analytics & ML Platform**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-9%20Microservices-009688?logo=fastapi&logoColor=white)](./services/README.md)
[![MCP Server](https://img.shields.io/badge/MCP-2025--06--18%20%2821%20Tools%29-6E56CF)](./studio/README.md)
[![Data Contracts](https://img.shields.io/badge/Contracts-ODCS%20v3.x%20%7C%20OpenLineage-FF6F00)](./studio/docs/06_exporters.md)
[![Tests](https://img.shields.io/badge/Tests-1%2C853%20collected%20%280%20failing%29-2EA44F)](./tests)
[![Benchmark](https://img.shields.io/badge/Benchmark-213%20Synthetic%20%2B%2028%20Real%20Datasets-0969DA)](./benchmark/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

**AgentML Studio** is an enterprise-grade **Domain Harness, Guardrailed Data Workspace, and Agentic ML Platform** that prevents AI agents from making silent data-science failures—enforcing domain quality gates, blocking target/temporal leakage, executing verified feature engineering, and preparing leakage-safe pipelines for model training across **7 core enterprise industries**.

The platform holds its own claims to the same standard—**measured, replayable, hash-verified**—with the claim-trace discipline in [`docs/METHODOLOGY.md`](./docs/METHODOLOGY.md) and the published security posture in [`docs/THREAT_MODEL.md`](./docs/THREAT_MODEL.md).

[Quickstart](#-quickstart) · [Architecture](#-system-architecture) · [AgentML Studio & MCP](#-agentml-studio--the-one-place-data--ml-workspace) · [7 Enterprise Domains](#-why-generic-ai-agents-fail-on-industry-data) · [SOTA Benchmarks](#-sota-benchmarks--ablation-proof) · [Agentic ML Training Roadmap](#-roadmap-agentic-model-training--domain-aware-automl) · [Documentation](#-repository-structure--documentation-index)

</div>

---

## 🌟 Executive Summary

Generic LLM data analysis and AutoML pipelines (naive code-generation loops over raw CSV headers) routinely achieve artificially inflated validation scores while failing catastrophically in production because they lack **domain invariants**.

**AgentML Studio** bridges the gap between raw enterprise tables and production-grade machine learning by providing:
1. **Multi-Industry Domain Harness ([`services/`](./services/README.md)):** 7 specialized domain engines (`banking`, `accounting`, `timeseries`, `ecommerce`, `healthcare`, `supply_chain`, `hr`) + a semantic `router` and `orchestrator` that compile dataset profiles, run quantitative domain audits, and emit machine-verifiable agent contracts.
2. **Guardrailed Data Workspace ([`studio/`](./studio/README.md)):** A pure-stdlib SQLite/CSV data lake, automatic domain data dictionary, **30 guardrailed preprocessing & feature-engineering actions** (each emitting reviewable pandas code + tamper-evident hash-chained lineage), Vega-Lite v5 visualizations, and deterministic claim verification.
3. **Native MCP Server & Standards Interop:** A 17-tool `stdio` Model Context Protocol (MCP) server so any AI agent (Claude Desktop, Cursor, Antigravity, custom orchestrators) operates inside hard domain guardrails, plus one-command **ODCS v3.x** and **OpenLineage** quality facet exports.
4. **Measured Ablation Advantage ([`benchmark/`](./benchmark/README.md)):** In a seeded ablation study across 18 literature-cited data-science failure types ($\times 6$ seeds = 108 flawed + 108 clean synthetic tables), **AgentML Studio detects 100% (108/108) of planted flaws with 0% false positives**, compared to **8.3% (9/108)** for generic EDA baselines (**+91.67 percentage points**). Read that headline with its caveats: the flaws were planted by the detectors' author, the 8.3% arm is this same tool with its core screens switched off, and the fairer arm (core screens on, domain gates off) reaches **30.6% (33/108)** - see [`benchmark/ablation_report.md`](./benchmark/ablation_report.md).

---

## 🏛️ Why Generic AI Agents Fail on Industry Data

| Industry Domain | Service & Port | What Generic AI / AutoML Agents Do Wrong | What AgentML Studio Enforces & Computes |
| :--- | :--- | :--- | :--- |
| **1. Banking & Financial Services** | [`banking_harness`](./services/banking_harness) (`:8001`) | Include post-default recovery columns (`charge_off_date`, `recovery_amount`) causing 0.99 AUC target leakage; apply random K-Fold across repeat customer statements; optimize ROC-AUC on 0.1% fraud datasets. | Post-outcome & PaySim leakage blockers; grouped (`customer_id`) and out-of-time split recommendations, with a warning when a split ignores repeat entities; 5–10-bin monotonic WoE/IV engine + `monotone_constraints`; PSI drift ($0.10/0.25$); ECOA/Reg B Four-Fifths AIR fair-lending audit; FinCEN structuring aggregation. |
| **2. Accounting, Audit & Corporate Finance** | [`accounting_harness`](./services/accounting_harness) (`:8002`) | Aggregate debits/credits without verifying double-entry balance ($\sum \text{Debits} = \sum \text{Credits}$); mix multi-currency rows without FX normalization; miss Segregation of Duties (`created_by == approved_by`) violations. | Trial-balance & voucher tie-out gates; Segregation of Duties (SoD) & SOX ICFR scans; first-two-digit Benford MAD (Nigrini $0.0022$, $n \ge 100$ guard); fuzzy duplicate-payment engine (Levenshtein $\le 1$, $\pm 3\%$ tolerance); ISA 240 composite JE risk scoring; three-way match & voucher sequence-gap audits. |
| **3. Time-Series & Forecasting** | [`timeseries_harness`](./services/timeseries_harness) (`:8003`) | Apply random K-Fold cross-validation (severe lookahead leakage); use unlagged exogenous features at horizon $H$; compute MAPE on zero-inflated intermittent retail demand. | Walk-forward / expanding-window CV plan emitter; pure-Python **ADF & KPSS stationarity tests**; M5-style wide-grid (`d_1..d_k`) audits; hierarchical coherence ($\text{Total} = \sum \text{children}$); pinball/WIS probabilistic metrics; timestamp regularity & holiday-aware gap checks. |
| **4. E-Commerce & Customer Lifecycle** | [`ecommerce_harness`](./services/ecommerce_harness) (`:8004`) | Leak post-checkout refund/cancellation flags into conversion models; ignore Sample Ratio Mismatch (SRM) in A/B tests; clamp negative return quantities to `1.0` (silently inflating GMV); use naive linear CLV. | Exact multi-arm SRM $\chi^2$ gate with root-cause taxonomy; **CUPED variance reduction**; real **BG/NBD + Gamma-Gamma CLV fit** ($P(\text{alive})$, DERT); bot 2.0 filtration (5 events/sec, 61 IAB user-agents); net-of-returns GMV accounting. |
| **5. Healthcare & Clinical Claims** | [`healthcare_harness`](./services/healthcare_harness) (`:8005`) | Fail to quarantine HIPAA Safe Harbor 18 PHI identifiers (`ssn`, `mrn`, `dob`); leak `discharge_disposition` into mortality/readmission models; split encounters randomly across `patient_id`; ignore impossible vitals (`spo2 > 100`, `sbp < dbp`). | HIPAA Safe Harbor 18-identifier heuristic screen + value-pattern scanner; physiological plausibility gates; temporal + patient-grouped split enforcement; Brier/ECE/calibration slope + bootstrap AUC CI + EPV checks; clinician-action proxy leakage detection; provider upcoding Z-scores. |
| **6. Supply Chain, Logistics & Manufacturing** | [`supply_chain_harness`](./services/supply_chain_harness) (`:8006`) | Treat stockout zero-sales (`on_hand == 0`) as true zero demand (stockout censorship bias); mix incompatible units of measure (UoM); split run-to-failure sensor streams randomly across time instead of grouping by `machine_id`. | Stockout demand-censorship & ROP adjustments; cold-chain $2\text{--}8^\circ\text{C}$ excursion gate; OTIF (`early == miss` Walmart convention); process capability $C_{pk} < 1.33$ audit; normalized bullwhip ratio; ABC-XYZ service tiers + Croston/SBA intermittent demand; unit-grouped RUL splits. |
| **7. HR, Workforce & People Analytics** | [`hr_harness`](./services/hr_harness) (`:8007`) | Include `termination_date`, `exit_interview_score`, or `severance_amount` (100% post-attrition leakage); ignore EEOC disparate impact checks; treat right-censored active employee tenure as completed tenure. | Post-termination leakage blockers; **Fisher's exact Disparate Impact Ratio (DIR) significance** ($\text{DIR} < 0.80 \land p \le 0.05$); NYC Local Law 144 intersectional AEDT audit pack; EU pay-transparency 5% gap audit; empirical-Bayes manager leniency Z-scores; survival censoring gates. |

---

## 🏗️ System Architecture

### 1. Microservices & Domain Harness Topology

```mermaid
flowchart LR
    Client["AI Agent / CLI / MCP Client"] --> Orch["Orchestrator Service (:8009)"]
    Orch --> Profiler["Core Tabular Profiler (libs/harness_core)"]
    Orch --> Router["Router Service (:8008)"]
    Router --> Banking["Banking Harness (:8001)"]
    Router --> Accounting["Accounting Harness (:8002)"]
    Router --> TimeSeries["Time-Series Harness (:8003)"]
    Router --> Ecommerce["E-Commerce Harness (:8004)"]
    Router --> Healthcare["Healthcare Harness (:8005)"]
    Router --> SupplyChain["Supply Chain Harness (:8006)"]
    Router --> HR["HR Harness (:8007)"]
    Orch --> Output["AgentHarnessPayload + Verifiable Checklist + System Prompt"]
```

### 2. AgentML Studio End-to-End Pipeline

```mermaid
flowchart TD
    Ingest["1. INGEST (File / URL / Rows)<br/>SQLite Registry + Versioned CSV + Ingest Security Scan"] --> Dict["2. AUTO DATA DICTIONARY<br/>Semantic Tags + Domain Notes (WoE/IV, PHI, Fair-Lending)"]
    Dict --> Suggest["3. HARNESS & SUGGEST<br/>7-Domain Quality Gates + Finding-Cited Prep Proposals"]
    Suggest --> Apply["4. APPLY WITH HARD GUARDRAILS<br/>30 Actions · Emits Pandas Code · Blocks Target Drop & New Blocker Gates"]
    Apply --> Lineage["5. TAMPER-EVIDENT LINEAGE<br/>SHA-256 Hash Chains + Witness Sidecar + ODCS v3 / OpenLineage Export"]
    Apply --> Charts["6. CHARTS & DASHBOARDS<br/>Vega-Lite v5 Specs + Self-Contained HTML + ASCII Terminal Previews"]
    Apply --> Verify["7. DETERMINISTIC VERIFIER<br/>Re-checks Agent Claims & Split Procedures (VERIFIED / REJECTED)"]
```

---

## 🧰 AgentML Studio — The One-Place Data & ML Workspace

Detailed documentation: **[`studio/README.md`](./studio/README.md)** · Formal contracts: **[`studio/CONTRACTS.md`](./studio/CONTRACTS.md)**

**AgentML Studio** turns the domain harness into an interactive, auditable workspace with few runtime dependencies (Python stdlib `sqlite3`/`csv`/`json` + `numpy` + `pydantic`, plus `fastapi`/`httpx`/`uvicorn` for the services; heavier tools are optional extras):

- **30 Guardrailed Preprocessing Actions** across 8 categories (`schema`, `missing`, `clean`, `filter`, `transform`, `reshape`, `domain`, `split`) — every applied action runs before/after domain harness checks, emits a standalone reproducible `pandas` script, and appends an immutable lineage record.
- **Hard Guardrail Blockers (B1–B3):**
  - **B1 (New Blocker Gate):** Any action that introduces a new critical/blocker domain quality gate failure is automatically rolled back.
  - **B2 (Target Preservation):** Dropping or corrupting the resolved target column (`drop_columns(['class'])`) is **BLOCKED** and the version is rejected.
  - **B3 (Empty-Out Guard):** Filters that wipe out the dataset or collapse target class balance are blocked.
  - **Operator-Only Force Override:** Destructive overrides (`force`) are stripped from the model-facing MCP schema and gated exclusively by the server operator's `AGENTML_ALLOW_FORCE=1` environment variable.
- **Cryptographic PII Quarantine & Security:**
  - `quarantine_pii` uses operator-keyed HMAC-SHA256 (`AGENTML_PII_KEY` or lake `.pii_key`), never exposing keys to the LLM agent.
  - Built-in CSV formula-injection neutralization, prompt-injection ingest scanning, and hash-chained tamper-evident lineage.
- **Standards Interoperability:** Export dataset quality gates directly to **ODCS v3.x (Open Data Contract Standard)** YAML/JSON and **OpenLineage `dataQualityAssertions`** facets.

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/AkhtarXx/AgentML-Studio.git
cd AgentML-Studio

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. In a notebook: understand, engineer, check, model

Works on your own pandas DataFrame; no lake or CLI needed (`pip install -e ".[notebook]"`; add `scale` for SQL, `mlflow` for experiment logging, `warehouse` for Snowflake / Databricks).

```python
from studio import explore, compare, history_features, asof_join, Encoder, check, split, fit

explore(df, target="churned")                 # what a row is, keys, time span, column health,
                                              # missingness patterns, monthly jumps, target links
df, new = history_features(df, entity="customer_id", time="order_date", target="churned")
                                              # per-customer history using only earlier rows
df = asof_join(df, credit_scores, entity="customer_id", time="order_date", table_time="as_of")

train, test = split(df, target="churned", group="customer_id")   # no customer in both
compare(train, test, target="churned", group="customer_id")   # drift, unseen, shared rows, adversarial AUC
enc = Encoder(target="churned", group="customer_id", group_by=["merchant"], values=["amount"])
train, test = enc.fit_transform(train), enc.transform(test)       # out-of-fold target encoding etc.

report = check(train, target="churned")       # leaks, protected attributes, split advice
report.safe_features                          # columns that are safe to model on
model = fit(train, target="churned")          # guarded baseline; model.scores, .predict(), .save()
model.importance(test)                        # held-out permutation importance
```

Each method and threshold is sourced in [docs/research_eda_feature_engineering.md](./docs/research_eda_feature_engineering.md).
In CI: `python -m studio.cli check --file data.csv --target churned` exits 2 when the data must not be modelled.

### 3. Ask the AI data scientist (bring your own key)

The `ask` command lets a model of your choice drive the Studio tools (harness, dictionary,
suggestions, charts, verification) on your lake. Keys stay in `~/.agentml/credentials.json`
or environment variables and are never printed.

```bash
pip install -e ".[llm]"

# Cloudflare Workers AI: paste the "token created" page into a file, or use --account-id + stdin
python -m studio.cli llm login --provider cloudflare --cloudflare-file cloudflare_creds.txt
python -m studio.cli llm models --provider cloudflare --tools-only
python -m studio.cli llm use --provider cloudflare --model @cf/openai/gpt-oss-120b

# OpenAI or Claude: the key is read from a prompt/stdin, never from the command line
python -m studio.cli llm login --provider openai
python -m studio.cli llm login --provider anthropic      # or `ant auth login`

python -m studio.cli ask "Which columns in loans are safe to train a default model on?"
```

The agent can explore (SQL, harness, charts), split and train by default; tools that change data (ingest, apply_action) need `--allow-writes`. ChatGPT / Claude
*subscriptions* are not API keys: subscription users run Studio inside their own client through
the MCP server (`python -m studio.cli mcp`). Tool results, including redacted sample values, are
sent to the provider you choose.

### 4. Using the `studio` CLI

Use the [warehouse connection guide](./studio/docs/warehouse.md) to sign in
to Snowflake or Databricks, browse tables, and run imports and training in one
Studio terminal session. Configured queries also support BigQuery, Redshift,
and SQLite. Each successful refresh creates a versioned Studio dataset.

```bash
# 1. Ingest a dataset into the versioned lake
python -m studio.cli ingest --name loans --file loans.csv

# 2. Inspect the auto-generated domain data dictionary
python -m studio.cli dict loans

# 3. Run the 7-industry domain harness & quality gates
python -m studio.cli harness loans

# 4. Get finding-backed preprocessing suggestions
python -m studio.cli prep suggest loans

# 5. Apply a guardrailed action (emits pandas code + lineage)
python -m studio.cli prep apply loans quarantine_pii --params '{"columns": ["ssn"], "method": "mask"}'

# 6. Render Vega-Lite charts & ASCII preview
python -m studio.cli chart loans profile_dashboard

# 7. Deterministically verify agent report claims
python -m studio.cli verify loans --claims '[{"name":"row_count","value":1000}]'

# 8. Export ODCS v3.x data contract or OpenLineage quality assertions
python -m studio.cli export loans --odcs loans.odcs.yaml --openlineage loans.ol.json

# 9. Fast read-only SQL over millions of rows (DuckDB, needs .[scale])
python -m studio.cli sql loans "SELECT grade, AVG(loan_amnt) FROM data GROUP BY 1"

# 10. CI gate (exit 2 when the data must not be modelled) and batch scoring
python -m studio.cli check --file loans.csv --target default
python -m studio.cli predict --model model.json --file new_loans.csv --output scored.csv --keep customer_id

# 11. Snowflake without a browser on every command: create a role-restricted token once
python -m studio.cli warehouse-connect snowflake pat-setup --pat-days 90
```

### 5. Configuring the MCP Server (Claude Desktop / Cursor / Antigravity)

Add **AgentML Studio** to your MCP client configuration (`mcp_config.json` or `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "agentml-studio": {
      "command": "python",
      "args": ["-m", "studio.mcp_server", "--root", "./datalake"],
      "env": {
        "AGENTML_PII_KEY": "your-operator-hmac-secret"
      }
    }
  }
}
```

Exposes **21 guardrailed MCP tools**: `ping`, `list_datasets`, `ingest_file`, `ingest_url`, `get_dictionary`, `explore_dataset`, `compare_versions`, `run_harness`, `query_dataset` (sandboxed DuckDB SQL), `list_actions`, `suggest_actions`, `apply_action`, `get_lineage`, `make_chart`, `split_dataset`, `train_model`, `verify_report` (also grades dbt-eval `sql_eval` claims), `ml_test_score`, `audit_bundle`, `certify_answer` and `answer_delta` (plus `sync_warehouse` when a warehouse config is set).

### 6. Lake Python API

```python
from studio.datalake import DataLake
from studio.prep_session import PrepSession

lake = DataLake("./datalake")
lake.register_rows(
    "credit_risk",
    [
        {"customer_id": "C1", "loan_amnt": 12000, "charge_off_date": "2025-01-10", "default": 1},
        {"customer_id": "C2", "loan_amnt": 8500,  "charge_off_date": "",           "default": 0},
    ],
)

session = PrepSession(lake)
suggestions = session.suggest("credit_risk")   # flags 'charge_off_date' post-outcome leakage
result = session.apply("credit_risk", "drop_leakage_columns", {"columns": ["charge_off_date"]})
print(result.blocked, result.new_version, result.lineage_id)   # emitted pandas code: result.emitted_code
```

### 7. Run All 9 Microservices via Docker Compose

```bash
docker compose up --build
```

### 8. Run Test Suite & CI Benchmark Gate

```bash
# Run the unit, security, ablation, and swarm integration tests
pytest -v

# Enforce CI benchmark routing (>=0.95) and flaw-recall (>=0.80) gates
python benchmark/run_benchmark.py --check --min-routing 0.95 --min-recall 0.80
```

The test-count badge moves as tests are added: at the Wave-10 merge the full merged suite ran **1,853 collected (1,840 passed, 12 skipped, 1 pre-existing wall-clock flake)**—run `pytest -q` for the live count.
<!-- Verified count per docs/research/2026-practitioner-research/expert-reviews/implementation/R7_IMPLEMENTATION_REVIEW.md §4 (simulated merged tree: 1235 collected, 1223 passed, 12 skipped, 0 failed) and §5.2 (badge was stale at 1,180). -->

---

## 📊 SOTA Benchmarks & Ablation Proof

Detailed documentation: **[`benchmark/README.md`](./benchmark/README.md)** · Full report: **[`benchmark/BENCHMARK_REPORT.md`](./benchmark/BENCHMARK_REPORT.md)**

### 1. The Ablation Proof (`benchmark/ablation_report.md`)

The deterministic harness detected **108/108 planted flaws** across eighteen failure types and six seeds. The generic-statistics baseline detected **9/108**. Both produced zero false positives on the 108 clean controls. The [ablation report](./benchmark/ablation_report.md) gives the per-type breakdown and evaluation conditions.

### 2. 213-Dataset Synthetic Industry Benchmark

Modeled on landmark Kaggle competitions (Amex, Home Credit, IEEE-CIS, Santander, Olist, Favorita, M5, Rossmann), UCI classics (German Credit, Diabetes-130, Online Retail II, Enron GL), and enterprise regulatory schemas (IFRS9/Basel ECL, CMS DE-SynPUF, NASA C-MAPSS, SOX/ICFR). These are hand-built synthetic fixtures (most have 20 rows or fewer) written alongside the fixes they test, so the 1.000 scores show coverage of known cases, not accuracy on unseen data:

| Domain Suite | Datasets | Assertions | Routing Accuracy | Sub-Domain Accuracy | Planted-Flaw Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Banking & Credit Risk** | 20 | 706 | 1.000 | 1.000 | 1.000 |
| **Accounting & Forensic Audit** | 30 | 511 | 1.000 | 1.000 | 1.000 |
| **Time-Series & Forecasting** | 20 | 420 | 1.000 | 1.000 | 1.000 |
| **E-Commerce & Lifecycle** | 19 | 702 | 1.000 | 1.000 | 1.000 |
| **Healthcare & Clinical Claims** | 26 | 424 | 1.000 | 1.000 | 1.000 |
| **Supply Chain & Manufacturing** | 21 | 677 | 1.000 | 1.000 | 1.000 |
| **HR & People Analytics** | 17 | 627 | 1.000 | 1.000 | 1.000 |
| **Core Edge / Robustness / `/verify`** | 60 | 456 | 1.000 | 1.000 | 1.000 |
| **TOTAL** | **213** | **4,523** | **1.000** | **1.000** | **1.000** |

### 3. 28-Dataset Real-World Public Data Validation

Tested against **28 real public datasets** up to **541,909 rows** (some row-capped exports) (UCI German Credit, Bank Marketing 41k, Diabetes-130 101k, Online Retail 541k, Chicago/Dallas/Cincinnati/Fulton municipal payment registers, GMSC 150k, Olist 99k, DataCo 180k, NASA C-MAPSS, USAID SCMS, Beijing PM2.5, Box-Jenkins Airline):
- **Real-Data Routing Accuracy:** **$\approx 0.94$** (up from $0.876$; in-sample, since the fixes were developed on these datasets)
- **Real-Data Flaw Recall:** **$\approx 0.70$** (up from $0.524$ baseline)
- **Throughput & Memory:** The reported Round 5 Online Retail run processed **541,909 rows in 10.18s at 699 MB peak RAM**.
- Full report: **[`benchmark/real_data/REAL_DATA_VALIDATION.md`](./benchmark/real_data/REAL_DATA_VALIDATION.md)**

---

## 🗺️ Roadmap: Agentic Model Training & Domain-Aware AutoML

**AgentML Studio** is designed as the foundational data & guardrail layer for **end-to-end Agentic Machine Learning**:

- [x] **Phase 1 — Multi-Industry Domain Harness (Completed):** 7 enterprise domain microservices, semantic router, orchestrator, and 213-dataset benchmark.
- [x] **Phase 2 — Quantitative Engines & Verifiable Contracts (Completed):** In-process WoE/IV, PSI, Benford MAD, ADF/KPSS, CUPED, BG/NBD, Fisher's exact DIR, and deterministic `/verify` claim verification.
- [x] **Phase 3 — Guardrailed Data Workspace, Security & Standards Interop (Completed):** Versioned data lake, 30 preprocessing actions, tamper-evident hash-chained lineage, 17-tool MCP server, and ODCS v3.x / OpenLineage exporters.
- **Phase 4 — Domain-aware CPU trainer.** Binary classification and regression use version-bound splits, training-only preprocessing, validation-based selection, and replayable model artifacts.
- **Phase 5 — Feature proposals and drift monitoring.** The typed workflow can compare allowlisted features, grade artifacts, and monitor prediction and calibration drift on a later lake version.

The [CLI guide](./studio/docs/05_mcp_cli.md#training-preparation) covers training, missingness benchmarks, and scarcity experiments. The [research implementation plan](./docs/research/country-lab-research/IMPLEMENTATION-PLAN.md) records the evaluated scope and further research.

---

## 📂 Repository Structure & Documentation Index

```text
AgentML-Studio/
├── pyproject.toml                  # Package metadata, dependencies & agentml-studio CLI entrypoint
├── docker-compose.yml              # 9-microservice container orchestration (:8001 - :8009)
├── LICENSE                         # MIT License
├── README.md                       # Main platform overview (this file)
├── libs/
│   └── harness_core/               # Core Pydantic v2 contracts, BaseIndustryHarness & tabular profiler
├── services/                       # 9 FastAPI Microservices (7 Domain Harnesses + Router + Orchestrator)
│   └── README.md                   # Detailed microservice API reference & port table
├── studio/                         # AgentML Studio Workspace (Data Lake, 30 Prep Actions, Charts, MCP)
│   ├── README.md                   # Studio architecture, CLI, Python SDK & MCP server guide
│   ├── CONTRACTS.md                # Formal input/output & guardrail specifications
│   └── docs/                       # Deep-dive docs: DataLake, Actions, Executor, Charts, MCP, Exporters
├── benchmark/                      # 213-Dataset Synthetic Benchmark, Ablation Study & 28 Real Datasets
│   ├── README.md                   # Benchmark reproduction guide & methodology
│   ├── BENCHMARK_REPORT.md         # Consolidated 213-dataset report (4,523 assertions)
│   ├── ablation_report.md          # Seeded ablation study, 108 flawed + 108 clean tables (+91.67pp)
│   └── real_data/                  # Real-data runners, per-domain reports & REAL_DATA_VALIDATION.md
├── docs/                           # Industry research playbooks, literature surveys & verification reports
│   └── README.md                   # Complete index of 35+ research & domain engineering documents
└── tests/                          # Automated unit, security, ablation & swarm integration tests
```

---

## 🤝 Contributing & License

Contributions, new domain gates, and training-pipeline integrations are welcome!
1. Run `pytest -v` to verify the test suite passes.
2. Run `python benchmark/run_benchmark.py --check` to verify benchmark gates remain green.

Licensed under the **[MIT License](./LICENSE)**.
