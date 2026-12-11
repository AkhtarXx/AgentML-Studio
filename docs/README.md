# AgentML Studio — Research, Playbooks & Architecture Documentation

The `docs/` directory contains the domain engineering research, competition playbooks, literature syntheses, and verification reports that underpin **[AgentML Studio](../README.md)**.

---

## 📚 Documentation Map

### 0. Current guides
- **[`research_eda_feature_engineering.md`](./research_eda_feature_engineering.md)** — cited EDA, feature engineering and validation methods, and which ones the notebook API ships.
- **[`METHODOLOGY.md`](./METHODOLOGY.md)** — the claim-trace page: banned folk numbers with their myth-traces, the verified-numbers appendix, anti-hype positioning, honest limitations.
- **[`THREAT_MODEL.md`](./THREAT_MODEL.md)** — attack classes vs. shipped defenses, the execution model, and honest limits ("detects and masks ≠ immune").
- **[`../studio/docs/`](../studio/docs/)** — lake, actions, executor, charts, MCP/CLI, exporters and warehouse guides.

### 1. Verification & Architecture Specs
- **[`VERIFICATION_REPORT.md`](./VERIFICATION_REPORT.md)** — historical (2026-11-27) Round 7 verification report across security hardening, honest regulatory citations, ODCS/OpenLineage exporters, and the 48-run ablation study.
- **[`swarm/declarative_gates_spec.md`](./swarm/declarative_gates_spec.md)** — Specification for the declarative quality-gate engine and PHI-redacting evidence capture.
- **[`swarm/SOTA_ROADMAP.md`](./swarm/SOTA_ROADMAP.md)** — Next-generation roadmap items for domain-aware analytics and agentic machine learning.

### 2. Industry Best-Practice Playbooks (`swarm/research/`)
Eight code-verified industry engineering reports mapping authoritative regulations, statistical formulas, and failure modes to harness quality gates:
- **[`00_MASTER_GAP_ANALYSIS.md`](./swarm/research/00_MASTER_GAP_ANALYSIS.md)** — Master synthesis of generic AI agent failure modes vs. domain invariants.
- **[`banking_best_practices.md`](./swarm/research/banking_best_practices.md)** — Basel/IFRS9, monotonic WoE/IV, PSI drift, ECOA/Reg B fair lending, FinCEN structuring.
- **[`accounting_best_practices.md`](./swarm/research/accounting_best_practices.md)** — ISA 240, SOX ICFR, Nigrini two-digit Benford MAD, fuzzy duplicate payments, 3-way match.
- **[`timeseries_best_practices.md`](./swarm/research/timeseries_best_practices.md)** — Walk-forward validation, ADF/KPSS stationarity, M5 wide grids, hierarchical reconciliation, pinball/WIS.
- **[`ecommerce_best_practices.md`](./swarm/research/ecommerce_best_practices.md)** — Multi-arm SRM $\chi^2$, CUPED variance reduction, BG/NBD + Gamma-Gamma CLV, IAB bot filtration.
- **[`healthcare_best_practices.md`](./swarm/research/healthcare_best_practices.md)** — 45 CFR §164.514 HIPAA Safe Harbor screening, clinical calibration (Brier/ECE), alert fatigue, CMS upcoding.
- **[`supply_chain_best_practices.md`](./swarm/research/supply_chain_best_practices.md)** — Stockout censorship, OTIF conventions, cold-chain excursions, $C_{pk}$ capability, bullwhip ratio, C-MAPSS RUL.
- **[`hr_best_practices.md`](./swarm/research/hr_best_practices.md)** — Fisher's exact EEOC Disparate Impact Ratio, NYC Local Law 144 AEDT audits, survival right-censoring, EU pay equity.
- **[`agent_harness_best_practices.md`](./swarm/research/agent_harness_best_practices.md)** — Machine-verifiable agent contracts (`agent_checklist`, `/contract`, `/verify`).

### 3. Round 7 Deep-Dive Research Corpus (`research/round7/`)
15 specialized research lanes (410 findings) covering practitioner pain points, academic data-leakage literature, security/governance, and data-contract standards:
- **[`00_MASTER_REPORT.md`](./research/round7/00_MASTER_REPORT.md)** & **[`IMPLEMENTATION_PLAN.md`](./research/round7/IMPLEMENTATION_PLAN.md)**
- [`01_reddit_core.md`](./research/round7/01_reddit_core.md) · [`02_reddit_domains.md`](./research/round7/02_reddit_domains.md) · [`03_hn_experts_blogs.md`](./research/round7/03_hn_experts_blogs.md)
- [`04_academic_leakage_dataquality.md`](./research/round7/04_academic_leakage_dataquality.md) · [`05_llm_data_agent_benchmarks.md`](./research/round7/05_llm_data_agent_benchmarks.md) · [`06_surveys_industry_reports.md`](./research/round7/06_surveys_industry_reports.md)
- [`07_banking_finance.md`](./research/round7/07_banking_finance.md) · [`08_accounting_audit.md`](./research/round7/08_accounting_audit.md) · [`09_healthcare.md`](./research/round7/09_healthcare.md) · [`10_ecommerce_timeseries.md`](./research/round7/10_ecommerce_timeseries.md) · [`11_supplychain_hr.md`](./research/round7/11_supplychain_hr.md)
- [`12_competitors_llm_analytics.md`](./research/round7/12_competitors_llm_analytics.md) · [`13_dataquality_tools_semantic_layer.md`](./research/round7/13_dataquality_tools_semantic_layer.md) · [`14_security_privacy_governance.md`](./research/round7/14_security_privacy_governance.md) · [`15_stats_methodology_kaggle.md`](./research/round7/15_stats_methodology_kaggle.md)

### 4. 2026 Practitioner Research & Implementation Record (`research/2026-practitioner-research/`)
18 fact-based research reports (~480 findings), a 6-expert review panel (~74 verdicts), the consensus slate, and the full Wave 0–2 implementation + independent review record:
- **[`00_MASTER_INDEX.md`](./research/2026-practitioner-research/00_MASTER_INDEX.md)** · **[`99_SYNTHESIS.md`](./research/2026-practitioner-research/99_SYNTHESIS.md)** — the mission index and the pain→evidence→feature synthesis
- **[`expert-reviews/99_CONSENSUS_SLATE.md`](./research/2026-practitioner-research/expert-reviews/99_CONSENSUS_SLATE.md)** — the cross-panel consensus and the 3-wave build order
- **[`expert-reviews/implementation/`](./research/2026-practitioner-research/expert-reviews/implementation/)** — per-batch implementation reports (Wave 0/1/2) and the R7/R8/R9 independent reviews

### 5. Foundational Competition & Ecosystem Surveys (`research/`)
- **[`github_solutions_analysis.md`](./research/github_solutions_analysis.md)** — Architectural comparison of TaskWeaver, LIDA, PandasAI, MetaGPT, and Data-Copilot.
- **[`competition_notebooks_playbooks.md`](./research/competition_notebooks_playbooks.md)** — Winning Kaggle & Grandmaster patterns for Banking, Accounting, and Time-Series.
- **[`additional_industries_playbooks.md`](./research/additional_industries_playbooks.md)** — Winning patterns for E-Commerce, Healthcare, Supply Chain, and HR.

### 6. Lab research for AgentML Studio improvements

The [country research index](./research/country-lab-research/README.md) links separate South Korea, USA, and China dossiers. The [implementation and evaluation plan](./research/country-lab-research/IMPLEMENTATION-PLAN.md) connects the papers to code paths, dependencies, and acceptance tests.

The [additional lab review](./research/additional-labs/README.md) adds lab-level files for linked tables, nested JSON, table and text, graphs, forecasting, and multimodal data. The [implementation map](./research/additional-labs/IMPLEMENTATION.md) tracks the corresponding code and tests.
