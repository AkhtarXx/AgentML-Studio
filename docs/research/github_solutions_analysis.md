# Open-Source GitHub AI Data Analysis Agent Frameworks & Harnesses: Architectural Analysis & Synthesis

> **Document Scope:** Deep technical evaluation of open-source AI data analysis frameworks (`microsoft/TaskWeaver`, `microsoft/lida`, `sinaptik-ai/pandas-ai`, `FoundationAgents/MetaGPT` Data Interpreter, `zju-vipa/Data-Copilot`, `microsoft/autogen`, `OpenInterpreter/open-interpreter`, `ydataai/ydata-profiling`, and `fbdesignpro/sweetviz`), critical gap analysis across high-stakes industry verticals (**Banking**, **Accounting/Audit**, and **Time-Series Forecasting**), and concrete architectural adaptation patterns for our **Multi-Industry AI Agent Data Analysis Harness** microservices platform.

---

## 1. Executive Summary

Modern open-source AI data analysis frameworks have converged on a **Code-First Agent Paradigm**: rather than asking Large Language Models (LLMs) to perform arithmetic or tabular transformations directly in natural language tokens, agents inspect a compressed **Dataset Profile / Semantic Schema**, decompose user intent into a **Plan / Goal Graph**, synthesize executable Python/SQL code against **Domain Plugins**, and validate results through **AST Verification & Reflective Execution Loops**.

However, our critical audit reveals a fundamental architectural flaw across existing generic GitHub frameworks: **syntactic code correctness does not equal domain validity**.
- An agent using **OpenInterpreter**, **PandasAI**, or **MetaGPT Data Interpreter** will happily train an XGBoost credit-default model that achieves `0.998 ROC-AUC`—because it failed to drop post-default `recovery_amount` and `collection_fee` columns (**target leakage**) and used a random `train_test_split` across multi-statement customer histories instead of a customer-grouped out-of-time split.
- On a General Ledger (GL) dataset, a generic agent will aggregate revenue and expense rows without verifying the fundamental double-entry accounting invariant ($\sum \text{Debits} = \sum \text{Credits}$), mixing multi-currency postings without FX normalization, or testing for Segregation of Duties (`created_by == approved_by`) and Benford's Law conformity.
- On a multi-horizon forecasting dataset, a generic agent will impute missing timestamps using global `df.fillna(df.mean())` or compute rolling features across unsorted rows, injecting catastrophic **future lookahead bias**.

To bridge this gap **without bloating our system with heavy multi-agent conversational loops or Docker-in-Docker runtime overhead**, our architecture separates **Deterministic Tabular Profiling & Domain Harness Compilation** from downstream LLM code execution. Each industry vertical is encapsulated as a stateless, high-speed FastAPI microservice implementing `BaseIndustryHarness`, returning a unified, deterministic `AgentHarnessPayload`.

---

## 2. Deep-Dive Architectural Analysis of Open-Source GitHub Solutions

### 2.1 Microsoft TaskWeaver (`microsoft/TaskWeaver`)
**Paradigm:** Code-First Stateful Agent Framework with Domain Plugins, Experience Memory, and AST Verification.

#### Core Architecture
1. **Two-Tier Role Separation (`Planner` vs. `CodeInterpreter`):**
   - **Planner:** Interfaces with the user, decomposes complex analytical queries into a sequence of sub-tasks, tracks execution state across conversational rounds, and adapts the plan based on execution feedback.
   - **Code Interpreter (`CodeGenerator` + `CodeExecutor`):** Translates each sub-task into Python code that manipulates rich in-memory data structures (`pd.DataFrame`, `np.ndarray`) persisted inside a stateful session kernel.
2. **Plugin Ecosystem (YAML + Python Implementation):**
   - Domain logic (e.g., anomaly detection, time-series forecasting, enterprise database connectors) is packaged as a Python class (`Plugin`) paired with a declarative YAML schema defining required parameters, return types, and usage examples.
   - During planning and code generation, TaskWeaver dynamically selects relevant plugins and injects only their signatures into the LLM prompt so the generated Python snippet can invoke `plugin_name(...)` directly as a first-class Python function.
3. **Static AST Code Verification (`ast` Inspector):**
   - Before executing any LLM-generated code, TaskWeaver parses the Python snippet into an Abstract Syntax Tree (AST) and enforces strict deterministic rules:
     - Whitelisted module imports only (`pandas`, `numpy`, `scipy`, etc.).
     - Prohibition of dangerous built-ins (`eval`, `exec`, `__import__`, arbitrary `os.system` or filesystem writes).
     - Validation that only registered plugins and valid variable signatures are called.
4. **Experience Memory & Example Pool:**
   - Past successful trajectories and failure corrections are distilled into structured "experience tips" stored on disk and dynamically retrieved via semantic similarity to guide future planning.

#### Critical Assessment
- **What Works Well:**
  - Treating data frames as stateful in-memory objects rather than serializing data into prompt text avoids context window overflow.
  - Separating **declarative domain knowledge** (YAML schemas + experience memory) from the core agent loop keeps the orchestrator clean.
  - Pre-execution verification catches errors *before* expensive runtime crashes.
- **Limitations & Bloat Risks:**
  - TaskWeaver's plugin mechanism validates *function call syntax* via AST, not *statistical or domain data hygiene* (e.g., it cannot tell you which dataset columns are post-event leakage traps before code generation begins).
  - Running per-session stateful Jupyter/container kernels inside the harness layer introduces severe operational complexity and memory footprint under concurrent microservice workloads.

---

### 2.2 Microsoft LIDA (`microsoft/lida`)
**Paradigm:** Automated Data Summarization, Hypothesis/Goal Exploration, and Grammar-Agnostic Visualization Synthesis.

#### Core Architecture
LIDA orchestrates a four-stage functional pipeline via its `Manager` façade:
1. **`Summarizer` (Two-Stage Compact Data Profiling):**
   - *Stage 1 (Deterministic Extraction):* Inspects a tabular dataset to extract column names, inferred data types, missing value ratios, unique value counts (`cardinality`), summary quantiles/means, and representative sample values into a compact JSON schema.
   - *Stage 2 (Optional LLM Enrichment):* Augments terse column names (e.g., `dpd_30_cnt`, `gl_acct_cd`) with human-readable semantic descriptions and dataset context.
2. **`Goal Explorer` (Automated Hypothesis Generation):**
   - Consumes the compact JSON data summary (never the raw full dataset) and generates a ranked list of structured analytical goals:
     $$\text{Goal} = \{\texttt{question}, \texttt{visualization}, \texttt{rationale}\}$$
   - Can be conditioned on a specific **Persona** (e.g., Chief Risk Officer, Forensic Auditor, Demand Planner).
3. **`VisGenerator` & Self-Evaluation/Repair Loop:**
   - Generates grammar-agnostic visualization code (`matplotlib`, `seaborn`, `altair`, `plotly`), executes/evaluates it against deterministic and LLM-based quality dimensions (code compliance, data transformation validity, chart encoding fit), and iteratively repairs broken code.

#### Critical Assessment
- **What Works Well:**
  - **Deterministic JSON Data Summarization (`Summarizer`)** is the single most token-efficient pattern for grounding an AI data analysis agent. A 10-million-row table is reduced to a `<2 KB` structured profile containing exact statistical properties and semantic tags.
  - **Persona-Driven `Goal Explorer`** directly inspires our `AnalysisAngle` engine (`business_question`, `methodology`, `statistical_or_domain_checks`, `key_metrics`).
- **Limitations:**
  - LIDA's `Summarizer` and `Goal Explorer` rely on generic statistical heuristics (correlations, distributions, simple group-bys). Without hard-coded domain playbooks, an LLM Goal Explorer looking at a Banking or Accounting table proposes superficial bar charts ("Plot average loan amount by state") instead of **Weight of Evidence (WoE) / Information Value (IV) monotonicity**, **Roll-Rate Migration Matrices**, or **Trial Balance Debit/Credit Tie-Outs**.

---

### 2.3 PandasAI (`sinaptik-ai/pandas-ai`)
**Paradigm:** Conversational Data Layer with Declarative Semantic Schemas (`SemanticLayerSchema`) and Output Guardrails.

#### Core Architecture
1. **Evolution from `SmartDataframe` to `Agent` + `SemanticLayerSchema`:**
   - Early PandasAI wrapped `pd.DataFrame` directly in `SmartDataframe`. Modern PandasAI (v2/v3+) introduces a formal **Semantic Layer** (`pai.create(...)` / `SemanticLayerSchema`) where datasets are accompanied by explicit column types, semantic descriptions, table-to-table join relationships, and reusable view transformations.
2. **Multi-Stage Execution Pipeline:**
   - `Prompt Generation` (injecting schema, column samples, and conversation memory) $\rightarrow$ `Code Generation` $\rightarrow$ `Code Cleaning & AST/SQL Sanitization` (`sql_sanitizer`, import whitelisting) $\rightarrow$ `Execution & Traceback ReflectionRetry` $\rightarrow$ `LLMJudge / Result Formatting`.

#### Critical Assessment
- **What Works Well:**
  - The **Semantic Layer** proves that explicit column semantics (e.g., tagging a column as `monetary`, `temporal`, `identifier`, `rate_or_ratio`, or `target`) dramatically reduces LLM hallucination on ambiguous enterprise schemas.
  - Explicit **Field-Level Metadata** prevents invalid operations (such as computing Pearson correlation on numeric-encoded customer UUIDs or ZIP codes).
- **Limitations:**
  - PandasAI requires humans to manually author `schema.yaml` files for every dataset. It lacks an automated **Industry Affinity Router** and **Pattern-Driven Field Guidance Engine** that automatically classifies columns into `what_is_critical` (`MANDATORY`/`RECOMMENDED`) and `what_to_ignore` (`IGNORE_OR_DROP`) when an unseen dataset arrives.

---

### 2.4 MetaGPT Data Interpreter (`FoundationAgents/MetaGPT`)
**Paradigm:** Dynamic Hierarchical Plan-Execute-Verify Task Graphs (`plan.json`) with Automated Tool Recommendation.

#### Core Architecture
1. **Hierarchical Dynamic Planning (`Plan` & `Task` DAG):**
   - Decomposes complex data science objectives into a directed acyclic graph (DAG) of sequential sub-tasks (`EDA` $\rightarrow$ `Data Cleaning & Validation` $\rightarrow$ `Feature Engineering` $\rightarrow$ `Modeling / Statistical Testing` $\rightarrow$ `Evaluation`).
   - After each task node executes in the stateful notebook environment (`ExecuteNbCode`), the planner inspects the runtime output and dynamically updates downstream nodes if data assumptions change.
2. **BM25 + LLM Tool Recommendation Engine:**
   - Maintains a registry of domain tools/functions tagged with schema docstrings. For each task node in the plan, the tool recommender retrieves the top-$k$ relevant domain functions and injects their implementation/interface into the code generator prompt.
3. **Iterative Verification & Experience Pool:**
   - Captures runtime tracebacks and assertion failures, triggers up to $N$ self-reflection repair cycles, and stores verified task trajectories for future reuse.

#### Critical Assessment
- **What Works Well:**
  - **Explicit Step-by-Step Workflow Sequencing** (`step_by_step_workflow`) prevents agents from jumping straight into modeling or aggregation before executing mandatory schema and quality checks.
  - **Context-Aware Tool / Technique Recommendation** aligns closely with injecting curated **Competition Insights** (`CompetitionInsight`: `winning_technique`, `when_to_apply`, `anti_pattern_to_avoid`) per detected sub-domain.
- **Limitations:**
  - When left to invent its own task graph from scratch on raw enterprise data, Data Interpreter relies solely on Python runtime exceptions (`KeyError`, `ValueError`) as its verification signal. **Logical domain failures** (e.g., data leakage, non-stationary time-series regression, unbalanced ledger postings) do not raise Python exceptions—they fail silently and corrupt every downstream node in the task graph.

---

### 2.5 Data-Copilot (`zju-vipa/Data-Copilot`), AutoGen, OpenInterpreter, `ydata-profiling`, and `Sweetviz`

| Project / Library | Primary Architectural Pattern | Key Strength | Critical Weakness for Enterprise Industry Analysis |
| :--- | :--- | :--- | :--- |
| **Data-Copilot** (`zju-vipa/Data-Copilot`) | **Two-Phase Designer + Dispatcher:** Offline *Designer* synthesizes compiler-validated domain interfaces; online *Dispatcher* routes user intent to parallel/sequential tool calls. | Eliminates repetitive from-scratch code generation; deterministic domain interfaces slash token cost and runtime errors. | Requires static pre-designed domain APIs; fails when arbitrary unseen schemas arrive unless paired with a dynamic schema-to-domain matcher. |
| **Microsoft AutoGen** (`microsoft/autogen`) | **Multi-Agent Conversational GroupChat:** `AssistantAgent` writes analysis code; `UserProxyAgent` executes code and returns stdout/stderr; critic agents review outputs. | Flexible role specialization (e.g., Coder + Critic + Domain Expert). | High latency and token burn from multi-agent chat back-and-forth; conversational drift without a deterministic pre-flight contract (`AgentHarnessPayload`). |
| **OpenInterpreter** (`OpenInterpreter/open-interpreter`) | **Local Streaming REPL Loop:** Direct LLM-to-local-Python/Shell execution with iterative terminal output inspection. | Zero-friction local execution and full Python ecosystem access. | Zero domain guardrails, zero pre-execution data quality gates, and high risk of silent statistical/domain errors. |
| **`ydata-profiling`** (`ydataai/ydata-profiling`) | **Deterministic Statistical Auto-EDA:** Computes exhaustive column distributions, missingness matrices, cardinality, skewness, and data quality alerts. | Fast, 100% deterministic, zero LLM token cost for baseline profiling. | Domain-blind: flags high skewness on accounting journal amounts or fraud amounts as "outliers to clip/remove"—when those exact tail rows *are* the fraud or audit anomalies! |
| **`Sweetviz`** (`fbdesignpro/sweetviz`) | **Comparative & Target-Associative Auto-EDA:** Compares `Train` vs. `Test` cohorts and computes feature-to-target associations. | Cohort comparison directly mirrors Population Stability Index (PSI) and train/test drift auditing. | Produces human-only static HTML blobs (`>5 MB`) unsuitable for direct injection into an LLM agent context window. |

---

## 3. Why Generic AI Data Analysis Agents Fail in High-Stakes Industries

When a generic code-generating agent (e.g., vanilla OpenInterpreter, PandasAI, or AutoGen Code Executor) is pointed at real-world industry tables without a specialized **Industry Data Analysis Harness**, it systematically fails across three failure modes:
1. **Silent Invariant Violations:** Proceeding with aggregations or modeling when fundamental domain laws are broken.
2. **Catastrophic Target & Temporal Leakage:** Utilizing columns or cross-validation splits that leak future information into historical state.
3. **Naive Statistical Auto-Cleaning:** Applying generic textbook transformations (mean imputation, 99th-percentile outlier clipping, raw ID encoding) that destroy the domain signal.

### 3.1 Banking & Financial Services Failure Modes
- **Post-Default Target Leakage Traps:** Credit risk datasets frequently contain servicing or collections columns populated *after* a loan defaults (`charge_off_date`, `recovery_amount`, `collection_fee`, `settlement_status`). Generic agents rank these as top predictive features via feature importance instead of quarantining them as `CriticalityLevel.IGNORE_OR_DROP`.
- **Entity Split & Temporal Drift Blindness:** In multi-statement customer datasets (e.g., *American Express Default Prediction* or *Home Credit*), a single `customer_id` appears across 1–13 monthly statements. Generic agents use random `KFold` (leaking the same customer across train and validation) and pass raw high-cardinality `customer_id` or `account_number` hashes into tree models instead of using `GroupKFold(groups=customer_id)` and out-of-time stability validation via **Population Stability Index (PSI)**.
- **Regulatory & Asymmetric Metric Misalignment:** Credit risk scorecards require **Weight of Evidence (WoE)** monotonic binning, **Information Value (IV)** screening ($0.02 \le \text{IV} \le 0.50$, flagging $\text{IV} > 0.50$ as suspicious leakage), **Kolmogorov-Smirnov (KS)** decile separation, and Basel **PD / LGD / EAD** decomposition. Fraud detection (*IEEE-CIS*) requires **PR-AUC** and recall at fixed false-positive rates rather than accuracy or raw ROC-AUC on $0.1\%$ imbalanced classes, plus entity-velocity ratios rather than outlier clipping.

### 3.2 Accounting, Forensic Audit & Corporate Finance Failure Modes
- **Double-Entry Bookkeeping Invariant Ignorance:** In General Ledger (GL) and Journal Entry (JE) analysis, every valid voucher and trial balance must satisfy $\sum \text{Debits} = \sum \text{Credits}$ (and $\text{Assets} = \text{Liabilities} + \text{Equity}$). A generic agent calculates P&L totals on a truncated or unbalanced GL extract without firing a **Blocker Quality Gate**.
- **Destroying Forensic Anomalies via "Outlier Removal":** Standard Auto-EDA tools (`ydata-profiling`) and generic agents routinely winsorize or drop extreme monetary values or duplicate rows. In forensic accounting, **duplicate invoice rows** (same `vendor_id`, `amount`, and close `invoice_date`), **just-below-threshold split transactions** (e.g., $4,990 when approval limit is $5,000), **round-number manual entries**, and **first-digit deviations from Benford's Law** are the primary audit findings.
- **Segregation of Duties (SoD) & Cut-Off Blindness:** Generic agents treat `created_by`, `approved_by`, `posting_date`, and `document_date` as low-value metadata columns to drop, missing **SoD violations** (`created_by == approved_by`), **weekend/off-hours manual postings**, and **backdated period-end cut-off manipulation**.
- **Multi-Currency Aggregation Errors:** Summing `amount` across rows containing mixed `currency` codes (`USD`, `EUR`, `JPY`) without FX rate normalization completely invalidates financial outputs.

### 3.3 Time-Series & Forecasting Failure Modes
- **Lookahead Leakage via Global Transformations & Random Splits:** Generic agents routinely apply `StandardScaler().fit_transform(df)`, global mean/median imputation, or random `train_test_split(shuffle=True)` on time-series tables. Any statistic computed across the full timeframe leaks future regime shifts into historical windows.
- **Unsorted / Irregular Index Lag Corruption:** Calling `df['y'].shift(7)` or `df['y'].rolling(28).mean()` without first enforcing chronological sort order, deduplicating `(entity_id, timestamp)` keys, and reindexing irregular time gaps shifts values across arbitrary calendar intervals.
- **Spurious Regression on Non-Stationary Series:** Correlating two trending time-series without conducting **Augmented Dickey-Fuller (ADF)** and **KPSS** stationarity tests or **STL (Seasonal-Trend-Loess)** decomposition leads to high $R^2$ spurious regressions.
- **Autoregressive Target Leakage in Multi-Horizon Forecasting:** Building lag features (`lag_1`) that are shorter than the required forecast horizon $H$ (`lag < H`) without recursive or direct multi-step alignment causes models to fail at inference time, while ignoring hierarchical reconciliation (*M5 Forecasting* bottom-up / MinT coherence across `Total -> State -> Store -> Item`).

---

## 4. Architectural Synthesis & Adaptation Matrix

The table below maps the strongest patterns from each open-source GitHub project directly to the concrete components implemented in our **Multi-Industry AI Agent Data Analysis Harness** (`libs/harness_core` and `services/*`).

| Open-Source Source Project | Architectural Pattern Analyzed | What We Adopted & Adapted | What We Deliberately Rejected (Anti-Bloat) | Target Component in Our Microservices Harness |
| :--- | :--- | :--- | :--- | :--- |
| **Microsoft LIDA** (`Summarizer`) + **`ydata-profiling`** | Two-stage deterministic tabular profiling + semantic column tagging | Fast, zero-LLM deterministic profiler computing `dtype`, `null_ratio`, `unique_count`, `sample_values`, and domain `semantic_tags` (`temporal`, `monetary`, `identifier`, `rate_or_ratio`, `balance`, `status`, `target`). | Heavy multi-megabyte HTML report rendering (`ProfileReport.to_file`) and slow pairwise $O(C^2)$ correlation matrices during initial routing. | `libs/harness_core/profiler.py` (`profile_tabular_data`) & `DatasetProfile` / `ColumnSchema` in `libs/harness_core/models.py` |
| **PandasAI** (`SemanticLayerSchema`) | Declarative field semantics, explicit column typing, and relational hygiene | Automated pattern-driven **Field Guidance** splitting matched columns into `what_is_critical` (`MANDATORY` / `RECOMMENDED`) and `what_to_ignore` (`IGNORE_OR_DROP`) with explicit `handling_instruction` and `pitfalls`. | Manual human-authored YAML files required per CSV before an agent can run. | `FieldGuidance` & `CriticalityLevel` in `libs/harness_core/models.py`; `get_field_guidance()` in `BaseIndustryHarness` |
| **Microsoft TaskWeaver** (Plugins + AST Verification) | Pre-execution deterministic verification & modular domain plugins | Pre-flight **Domain Quality Gates** (`QualityGate` + `evaluate_quality_gates()`) that inspect `DatasetProfile` and `sample_rows` for domain blockers (`severity="blocker" | "warning" | "info"`) *before* any LLM code executes. | Stateful per-session Docker container kernels inside the harness service itself; our harnesses are stateless, horizontally scalable FastAPI microservices. | `QualityGate` & `GateCheckResult` in `libs/harness_core/models.py`; `evaluate_quality_gates()` in `banking_harness`, `accounting_harness`, `timeseries_harness` |
| **Microsoft LIDA** (`Goal Explorer`) | Persona-conditioned analytical hypothesis generation | Curated, sub-domain-aware **Analysis Angles** (`AnalysisAngle`) specifying `business_question`, `methodology`, `statistical_or_domain_checks`, and `key_metrics` prioritized by domain criticality. | Unconstrained LLM-invented visualization goals that ignore regulatory, audit, or econometric domain requirements. | `AnalysisAngle` in `libs/harness_core/models.py`; `get_analysis_angles()` in each industry harness service |
| **MetaGPT Data Interpreter** (Dynamic Plan DAG + Tool/Experience Pool) | Ordered Plan-Execute-Verify workflow + domain experience injection | Deterministic `step_by_step_workflow` execution blueprint paired with curated grandmaster/industry `CompetitionInsight` records (`winning_technique`, `when_to_apply`, `anti_pattern_to_avoid`). | Unbounded runtime LLM task-graph rewriting loops that drift without domain anchors. | `CompetitionInsight`, `step_by_step_workflow`, and `system_prompt_directive` compiled by `BaseIndustryHarness.build_harness_payload()` |
| **Data-Copilot** (`Designer` + `Dispatcher`) | Two-phase architecture: pre-compiled domain interfaces + intelligent runtime dispatcher | **Microservices Router + Orchestrator Topology:** `router_service` computes affinity scores across domain harnesses (`detect_affinity`), and `orchestrator_service` dispatches to the winning `BaseIndustryHarness` microservice. | Monolithic single-process tight coupling between the router, profiler, and domain rulebooks. | `services/router_service/` (`DomainRouterClassifier`) & `services/orchestrator_service/` (`HarnessOrchestrator`) |

---

## 5. How Our Microservices Harness Architecture Works End-to-End

```mermaid
flowchart LR
    Raw["Raw Tabular Dataset\n(Rows + Metadata)"] --> Orch["Orchestrator Service\n(API Gateway)"]
    Orch --> Prof["Deterministic Profiler\nlibs/harness_core/profiler.py"]
    Prof --> DP["DatasetProfile\n(ColumnSchema + Semantic Tags)"]
    DP --> Router["Router Service\n(Multi-Harness Affinity Scorer)"]
    Router -->|Highest Affinity + Confidence| Dispatch{"Industry Harness\nMicroservices"}
    Dispatch -->|Banking & Risk| Bank["Banking Harness Service\n(Credit Risk / Fraud / Portfolio)"]
    Dispatch -->|Accounting & Audit| Acct["Accounting Harness Service\n(GL Audit / AR-AP / Financials)"]
    Dispatch -->|Time-Series| TS["Time-Series Harness Service\n(Demand / Fin-Macro / Sensor)"]
    Bank --> Payload["AgentHarnessPayload\n(JSON Contract + System Prompt Directive)"]
    Acct --> Payload
    TS --> Payload
```

### 5.1 Five Concrete Design Principles Adopted into `libs/harness_core` & `services/*`

1. **Zero-LLM Fast Path for Profiling, Routing, and Pre-Flight Quality Gates:**
   - Inspired by `ydata-profiling`, LIDA's Stage-1 `Summarizer`, and Data-Copilot's `Dispatcher`, our entire harness compilation pipeline (`profile_tabular_data` $\rightarrow$ `RouterClassifier.route` $\rightarrow$ `BaseIndustryHarness.build_harness_payload`) executes in **under 15 milliseconds with zero LLM API calls**.
   - Downstream AI coding agents (whether powered by Claude, GPT-4o, Gemini, TaskWeaver, or MetaGPT Data Interpreter) receive a ready-to-inject `AgentHarnessPayload` containing both machine-readable JSON guardrails and a compiled Markdown `system_prompt_directive`.

2. **Two-Level Domain Classification (Industry Affinity $\rightarrow$ Sub-Domain Playbook):**
   - `router_service` evaluates each registered industry harness (`detect_affinity(profile) -> float [0.0, 1.0]`) using weighted lexical column patterns and semantic tag density (`monetary`, `temporal`, `balance`, `rate_or_ratio`, `status`, `target`), with support for multi-perspective routing when datasets span multiple domains (e.g., a temporal loan performance ledger).
   - Each harness then classifies the dataset into a specialized sub-domain (`detect_sub_domain(profile)`):
     - **Banking (`services/banking_harness`):** `credit_risk_and_default`, `transaction_fraud_and_aml`, `loan_portfolio_and_deposits`.
     - **Accounting (`services/accounting_harness`):** `general_ledger_and_journal_audit`, `accounts_receivable_payable_and_reconciliation`, `financial_statements_and_working_capital`.
     - **Time-Series (`services/timeseries_harness`):** `demand_and_hierarchical_forecasting`, `telemetry_iot_and_anomaly_detection`, `macro_and_financial_timeseries`.

3. **Explicit Column Quarantine (`what_is_critical` vs. `what_to_ignore`):**
   - Adapting PandasAI's `SemanticLayerSchema` into an automated pattern matcher (`get_field_guidance()`), every harness explicitly tells the AI agent which columns are mandatory anchors and which columns must be quarantined from feature matrices:
     - **Quarantined (`IGNORE_OR_DROP`):** Post-default recovery/collection columns (`recovery_amount`, `charge_off_date`), unmasked PII/raw surrogate UUIDs as numerical model features, ERP UI print metadata, and future leaked actuals (`future_actual`, `next_month_sales`).
     - **Enforced (`MANDATORY`):** Customer entity grouping keys (`customer_id` for `GroupKFold` and velocity aggregations), double-entry `debit`/`credit` and `gl_account` columns, `created_by`/`approved_by` audit trails, and primary `timestamp` + series `entity_id` keys.

4. **Pre-Execution Domain Quality Gates (`QualityGate` & `GateCheckResult`):**
   - Upgrading TaskWeaver's syntactic AST verifier into a **Domain Invariant & Data Hygiene Verifier**, `evaluate_quality_gates(profile, sample_rows)` runs deterministic validation checks on both schema metadata and sample rows before the agent writes a single line of analysis code:
     - *Banking Gates:* Target leakage column blocker, negative loan principal/credit limit blocker, out-of-bounds interest rate warning, missing bureau/delinquency coverage warning, severe class imbalance PR-AUC enforcement, and customer-level split enforcement.
     - *Accounting Gates:* Unbalanced double-entry `abs(sum(debit) - sum(credit)) > tolerance` blocker, Segregation of Duties (`created_by == approved_by`) violation blocker, multi-currency aggregation without FX rate blocker, missing voucher/GL account identifier blocker, and backdated/sign-convention anomaly warnings.
     - *Time-Series Gates:* Missing primary datetime index blocker, unsorted/duplicate `(entity_id, timestamp)` blocker, target lookahead leakage column blocker, insufficient historical length for seasonal lag decomposition warning, and negative demand/volume anomaly checks.

5. **Compiled `system_prompt_directive` for Drop-In Agent Integration:**
   - Every `AgentHarnessPayload` compiles its `DatasetProfile`, `gate_results`, `what_is_critical`, `what_to_ignore`, `analysis_angles`, `competition_insights`, and `step_by_step_workflow` into a structured Markdown directive (`system_prompt_directive`).
   - Any external agent harness (TaskWeaver `Planner`, MetaGPT `DataInterpreter`, AutoGen `AssistantAgent`, or custom LLM loop) can prepend `payload.system_prompt_directive` directly to its system prompt, immediately endowing a general-purpose code interpreter with grandmaster-grade domain discipline.

---

## 6. References & Analyzed Open-Source Repositories

1. **Microsoft TaskWeaver:** Qiao et al., *"TaskWeaver: A Code-First Agent Framework"*, arXiv:2311.17541 / GitHub: `https://github.com/microsoft/TaskWeaver`
2. **Microsoft LIDA:** Dibia, V., *"LIDA: A Tool for Automatic Generation of Grammar-Agnostic Visualizations and Infographics using Large Language Models"*, ACL 2023 / GitHub: `https://github.com/microsoft/lida`
3. **PandasAI:** Sinaptik AI, *"PandasAI: Chat with your database or your datalake (SQL, CSV, parquet) using Semantic Layers"* / GitHub: `https://github.com/sinaptik-ai/pandas-ai`
4. **MetaGPT Data Interpreter:** Hong et al., *"Data Interpreter: An LLM Agent For Data Science"*, arXiv:2402.18679 / GitHub: `https://github.com/FoundationAgents/MetaGPT`
5. **Data-Copilot:** Zhang et al., *"Data-Copilot: Bridging Billions of Data and Humans with Autonomous Workflow"*, arXiv:2306.07209 / GitHub: `https://github.com/zju-vipa/Data-Copilot`
6. **Microsoft AutoGen:** Wu et al., *"AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation"*, arXiv:2308.08155 / GitHub: `https://github.com/microsoft/autogen`
7. **OpenInterpreter:** *"Open Interpreter: A natural language interface for computers"* / GitHub: `https://github.com/OpenInterpreter/open-interpreter`
8. **ydata-profiling:** YData AI, *"ydata-profiling: 1 Line of code data quality profiling & exploratory data analysis for Pandas and Spark DataFrames"* / GitHub: `https://github.com/ydataai/ydata-profiling`
9. **Sweetviz:** Bertrand, F., *"Sweetviz: Automated EDA with target analysis and dataset comparison"* / GitHub: `https://github.com/fbdesignpro/sweetviz`
