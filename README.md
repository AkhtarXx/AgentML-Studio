<div align="center">

# AgentML Studio

### **Multi-Industry Agentic Data Science, Guardrailed Analytics & ML Platform**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-9%20Microservices-009688?logo=fastapi&logoColor=white)](./services/README.md)
[![MCP Server](https://img.shields.io/badge/MCP-2025--06--18%20%2812%20Tools%29-6E56CF)](./studio/README.md)
[![Data Contracts](https://img.shields.io/badge/Contracts-ODCS%20v3.x%20%7C%20OpenLineage-FF6F00)](./studio/docs/06_exporters.md)
[![Tests](https://img.shields.io/badge/Tests-1%2C027%20Passing%20%280%20xfail%29-2EA44F)](./tests)
[![Benchmark](https://img.shields.io/badge/Benchmark-199%20Synthetic%20%2B%2028%20Real%20Datasets-0969DA)](./benchmark/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

**AgentML Studio** is an enterprise-grade **Domain Harness, Guardrailed Data Workspace, and Agentic ML Platform** that prevents AI agents from making silent data-science failures—enforcing domain quality gates, blocking target/temporal leakage, executing verified feature engineering, and preparing leakage-safe pipelines for model training across **7 core enterprise industries**.

[Quickstart](#-quickstart) · [Architecture](#-system-architecture) · [AgentML Studio & MCP](#-agentml-studio--the-one-place-data--ml-workspace) · [7 Enterprise Domains](#-why-generic-ai-agents-fail-on-industry-data) · [SOTA Benchmarks](#-sota-benchmarks--ablation-proof) · [Agentic ML Training Roadmap](#-roadmap-agentic-model-training--domain-aware-automl) · [Documentation](#-documentation-index)

</div>

---

## 🌟 Executive Summary

Generic LLM data analysis and AutoML pipelines (naive code-generation loops over raw CSV headers) routinely achieve artificially inflated validation scores while failing catastrophically in production because they lack **domain invariants**.

**AgentML Studio** bridges the gap between raw enterprise tables and production-grade machine learning by providing:
1. **Multi-Industry Domain Harness ([`services/`](./services/README.md)):** 7 specialized domain engines (`banking`, `accounting`, `timeseries`, `ecommerce`, `healthcare`, `supply_chain`, `hr`) + a semantic `router` and `orchestrator` that compile dataset profiles, run quantitative domain audits, and emit machine-verifiable agent contracts.
2. **Guardrailed Data Workspace ([`studio/`](./studio/README.md)):** A pure-stdlib SQLite/CSV data lake, automatic domain data dictionary, **30 guardrailed preprocessing & feature-engineering actions** (each emitting reviewable pandas code + tamper-evident hash-chained lineage), Vega-Lite v5 visualizations, and deterministic claim verification.
3. **Native MCP Server & Standards Interop:** A 12-tool `stdio` Model Context Protocol (MCP) server so any AI agent (Claude Desktop, Cursor, Antigravity, custom orchestrators) operates inside hard domain guardrails, plus one-command **ODCS v3.x** and **OpenLineage** quality facet exports.
4. **Measured Ablation Advantage ([`benchmark/`](./benchmark/README.md)):** In a seeded ablation study across 8 literature-cited data-science failure types ($\times 6$ seeds = 48 runs), **AgentML Studio detects 100% (48/48) of planted flaws with 0% false positives**, compared to **18.8% (9/48)** for generic EDA baselines (**+81.25 percentage points**).

---

## 🏛️ Why Generic AI Agents Fail on Industry Data

| Industry Domain | Service & Port | What Generic AI / AutoML Agents Do Wrong | What AgentML Studio Enforces & Computes |
| :--- | :--- | :--- | :--- |
| **1. Banking & Financial Services** | [`banking_harness`](./services/banking_harness) (`:8001`) | Include post-default recovery columns (`charge_off_date`, `recovery_amount`) causing 0.99 AUC target leakage; apply random K-Fold across repeat customer statements; optimize ROC-AUC on 0.1% fraud datasets. | Post-outcome & PaySim leakage blockers; `GroupKFold(customer_id)` + Out-of-Time split mandate; 5–10-bin monotonic WoE/IV engine + `monotone_constraints`; PSI drift ($0.10/0.25$); ECOA/Reg B Four-Fifths AIR fair-lending audit; FinCEN structuring aggregation. |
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

**AgentML Studio** turns the domain harness into an interactive, auditable workspace with zero heavy runtime dependencies (pure Python stdlib `sqlite3`/`csv`/`json` + `numpy` + `pydantic`):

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

### 2. Using the `studio` CLI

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
python -m studio.cli verify loans --claims '{"row_count": 1000, "split_strategy": "group_kfold"}'

# 8. Export ODCS v3.x data contract or OpenLineage quality assertions
python -m studio.cli export loans --format odcs
```

### 3. Configuring the MCP Server (Claude Desktop / Cursor / Antigravity)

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

Exposes **12 guardrailed MCP tools**: `ingest_file`, `list_datasets`, `get_dictionary`, `update_dictionary`, `run_harness`, `list_actions`, `suggest_actions`, `apply_action`, `get_lineage`, `make_chart`, `verify_report`, and `export_contract`.

### 4. Python SDK Usage

```python
from studio.datalake import DataLake
from studio.prep_session import PrepSession

lake = DataLake("./datalake")
lake.ingest_rows(
    name="credit_risk",
    rows=[
        {"customer_id": "C1", "loan_amnt": 12000, "charge_off_date": "2025-01-10", "default": 1},
        {"customer_id": "C2", "loan_amnt": 8500,  "charge_off_date": "",           "default": 0},
    ],
)

session = PrepSession(lake, "credit_risk")
suggestions = session.suggest()          # Flags 'charge_off_date' post-outcome leakage + 'customer_id' GroupKFold
result = session.apply("drop_leakage_columns", {"columns": ["charge_off_date"]})
print(result["status"], result["code_path"])
```

### 5. Run All 9 Microservices via Docker Compose

```bash
docker compose up --build
```

### 6. Run Test Suite & CI Benchmark Gate

```bash
# Run all 1,027 unit, security, ablation, and swarm integration tests
pytest -v

# Enforce CI benchmark routing (>=0.95) and flaw-recall (>=0.80) gates
python benchmark/run_benchmark.py --check --min-routing 0.95 --min-recall 0.80
```

---

## 📊 SOTA Benchmarks & Ablation Proof

Detailed documentation: **[`benchmark/README.md`](./benchmark/README.md)** · Full report: **[`benchmark/BENCHMARK_REPORT.md`](./benchmark/BENCHMARK_REPORT.md)**

### 1. The Ablation Proof (`benchmark/ablation_report.md`)

Evaluated across **8 literature-cited data-science failure archetypes** $\times$ **6 random seeds** (48 planted-flaw datasets + clean negative controls), comparing generic EDA/schema checks (`harness OFF`) against **AgentML Studio** (`harness ON`):

| Failure Archetype | Generic EDA (`Harness OFF`) | AgentML Studio (`Harness ON`) | Gain ($\Delta$) |
| :--- | :---: | :---: | :---: |
| Post-Outcome Target Leakage | 0 / 6 (0.0%) | **6 / 6 (100%)** | +100.0 pp |
| Entity-Panel Split Leakage (`GroupKFold` miss) | 0 / 6 (0.0%) | **6 / 6 (100%)** | +100.0 pp |
| Temporal Lookahead / Random CV on Time-Series | 0 / 6 (0.0%) | **6 / 6 (100%)** | +100.0 pp |
| HIPAA Safe Harbor PHI Exposure | 3 / 6 (50.0%) | **6 / 6 (100%)** | +50.0 pp |
| Double-Entry Accounting Trial-Balance Imbalance | 0 / 6 (0.0%) | **6 / 6 (100%)** | +100.0 pp |
| A/B Experiment Sample Ratio Mismatch (SRM) | 0 / 6 (0.0%) | **6 / 6 (100%)** | +100.0 pp |
| Physiological / Domain Boundary Impossibility | 0 / 6 (0.0%) | **6 / 6 (100%)** | +100.0 pp |
| Severe Class Imbalance & Metric Mis-specification | 6 / 6 (100%) | **6 / 6 (100%)** | +0.0 pp |
| **OVERALL PLANTED-FLAW RECALL** | **9 / 48 (18.8%)** | **48 / 48 (100.0%)** | **+81.25 pp (0% FP)** |

### 2. 199-Dataset Synthetic Industry Benchmark

Modeled on landmark Kaggle competitions (Amex, Home Credit, IEEE-CIS, Santander, Olist, Favorita, M5, Rossmann), UCI classics (German Credit, Diabetes-130, Online Retail II, Enron GL), and enterprise regulatory schemas (IFRS9/Basel ECL, CMS DE-SynPUF, NASA C-MAPSS, SOX/ICFR):

| Domain Suite | Datasets | Assertions | Routing Accuracy | Sub-Domain Accuracy | Planted-Flaw Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Banking & Credit Risk** | 20 | 451 | 1.000 | 1.000 | 1.000 |
| **Accounting & Forensic Audit** | 23 | 511 | 1.000 | 1.000 | 1.000 |
| **Time-Series & Forecasting** | 20 | 518 | 1.000 | 1.000 | 1.000 |
| **E-Commerce & Lifecycle** | 18 | 546 | 1.000 | 1.000 | 1.000 |
| **Healthcare & Clinical Claims** | 20 | 195 | 1.000 | 1.000 | 1.000 |
| **Supply Chain & Manufacturing** | 21 | 631 | 1.000 | 1.000 | 1.000 |
| **HR & People Analytics** | 17 | 562 | 1.000 | 1.000 | 1.000 |
| **Core Edge / Robustness / `/verify`** | 60 | 456 | 1.000 | 1.000 | 1.000 |
| **TOTAL** | **199** | **3,870** | **1.000** | **1.000** | **1.000** |

### 3. 28-Dataset Real-World Public Data Validation

Tested unedited against **28 real public datasets** up to **541,909 rows** (UCI German Credit, Bank Marketing 41k, Diabetes-130 101k, Online Retail 541k, Chicago/Dallas/Cincinnati/Fulton municipal payment registers, GMSC 150k, Olist 99k, DataCo 180k, NASA C-MAPSS, USAID SCMS, Beijing PM2.5, Box-Jenkins Airline):
- **Real-Data Routing Accuracy:** **$\approx 0.94$** (up from $0.876$ baseline)
- **Real-Data Flaw Recall:** **$\approx 0.70$** (up from $0.524$ baseline)
- **Throughput & Memory:** **541,909 rows processed in 9.76s at 699 MB peak RAM**
- Full report: **[`benchmark/real_data/REAL_DATA_VALIDATION.md`](./benchmark/real_data/REAL_DATA_VALIDATION.md)**

---

## 🗺️ Roadmap: Agentic Model Training & Domain-Aware AutoML

**AgentML Studio** is designed as the foundational data & guardrail layer for **end-to-end Agentic Machine Learning**:

- [x] **Phase 1 — Multi-Industry Domain Harness (Completed):** 7 enterprise domain microservices, semantic router, orchestrator, and 199-dataset benchmark.
- [x] **Phase 2 — Quantitative Engines & Verifiable Contracts (Completed):** In-process WoE/IV, PSI, Benford MAD, ADF/KPSS, CUPED, BG/NBD, Fisher's exact DIR, and deterministic `/verify` claim verification.
- [x] **Phase 3 — Guardrailed Data Workspace, Security & Standards Interop (Completed):** Versioned data lake, 30 preprocessing actions, tamper-evident hash-chained lineage, 12-tool MCP server, and ODCS v3.x / OpenLineage exporters.
- [ ] **Phase 4 — Domain-Aware Agentic Model Trainer (`studio.trainer` — In Progress):**
  - Automatic consumption of harness split directives (`GroupKFold(entity_id)`, Out-of-Time, Walk-Forward CV, Survival Right-Censoring) so models **cannot** be trained on leaky random splits.
  - Automatic injection of domain constraints (`monotone_constraints` from Banking WoE/IV, cost-matrix thresholds for Healthcare alert burden, pinball loss for Time-Series quantiles, fair-lending / EEOC DIR post-training audit gates).
  - Multi-model tournament execution (LightGBM / XGBoost / CatBoost / Generalized Linear & Survival Models) with hash-chained experiment lineage and model cards exported to OpenLineage.
- [ ] **Phase 5 — Autonomous Agentic Feature Discovery & Post-Deployment Drift Loop:** Closed-loop feature synthesis guarded by single-feature AUROC leakage screens and live PSI/calibration drift triggers.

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
├── benchmark/                      # 199-Dataset Synthetic Benchmark, Ablation Study & 28 Real Datasets
│   ├── README.md                   # Benchmark reproduction guide & methodology
│   ├── BENCHMARK_REPORT.md         # Consolidated 199-dataset report (3,870 assertions)
│   ├── ablation_report.md          # Seeded 48-run ablation study (+81.25pp flaw detection)
│   └── real_data/                  # Real-data runners, per-domain reports & REAL_DATA_VALIDATION.md
├── docs/                           # Industry research playbooks, literature surveys & verification reports
│   └── README.md                   # Complete index of 35+ research & domain engineering documents
└── tests/                          # 1,027 automated unit, security, ablation & swarm integration tests
```

---

## 🤝 Contributing & License

Contributions, new domain gates, and training-pipeline integrations are welcome!
1. Run `pytest -v` to verify all **1,027 tests** pass.
2. Run `python benchmark/run_benchmark.py --check` to verify benchmark gates remain green.

Licensed under the **[MIT License](./LICENSE)**.
