# Research for AgentML Studio improvements

**Reviewed 4 December 2026 against AgentML Studio v0.7.0 at `86dfaf4`.** The first engineering priority is a verifiable split and training-data boundary. It gives improvements to imputation, model selection, feature discovery, and synthetic augmentation a common way to demonstrate that they work on data the candidate never saw during fitting.

## Country dossiers

- [South Korea](SOUTH-KOREA.md) covers missing-value imputation, feature engineering, limited-label learning, mixed-type generation, and the analyzer and verifier stages of a data agent.
- [USA](USA.md) covers data validation, column semantics, imputation, label review, tabular AutoML, model reporting, generation, privacy, and executable agent evaluation.
- [China](CHINA.md) covers data-agent planning and evaluation, temporal imputation, relational generation, and budgeted search over ML pipelines.

Country placement follows affiliations on each paper. The dossiers identify international collaborations, publication status, and named research groups where the institution, paper, or author project documents them. Research results retain their original datasets, comparators, and limits. Repository changes and acceptance tests are proposals. The [implementation and evaluation plan](IMPLEMENTATION-PLAN.md) links each proposal to paper IDs, source files, dependencies, and a testable outcome.

## What is already in the repository

| Component | Current behavior | Improvement supported by the research |
| --- | --- | --- |
| Profiling and routing | Names, values, semantic tags, target resolution, and domain affinity feed seven specialized harnesses and a general fallback. | Versioned schema context, evidence for uncertain semantic roles, and drift comparisons against an approved reference. |
| Preparation | The action registry includes sentinel conversion, statistic imputation, split, and transform actions. The executor records gate diffs, generated code, and lineage. | Fit state tied to a train partition, missingness masks and candidate comparisons, and reproducible feature provenance. |
| Verification | The report contract supports structured claims. The verifier recomputes supported metrics and checks split descriptions using dataset evidence. | Verify actual partition membership, fit provenance, and feature timing from artifacts. |
| Agent tools | The MCP server exposes a deterministic ingest, analyze, suggest, apply, chart, and verify workflow. | Add a bounded planning loop on top of those tools, with executable outcome checks. |
| Training and data scarcity | Domain harnesses emit workflow and split guidance. The trainer is on the roadmap. | Add an optional baseline trainer, then evaluate advanced feature engineering, scarce-label approaches, and synthetic augmentation as separate experiments. |

[Project roadmap](../../../README.md#L239) · [Core profiler](../../../libs/harness_core/profiler.py) · [Prep session](../../../studio/prep_session.py) · [Verifier](../../../services/orchestrator_service/verification.py) · [MCP tools](../../../studio/mcp_server.py)

## Baseline checks that affect implementation

- A whole-table mean imputed `102` on the fixture `[2, 4, null, 300]`. The training partition `[2, 4, null]` imputed `3`. The current action intentionally fits on the rows it receives. The training path needs to control that input and retain the fitted state. [Statistic imputation](../../../studio/actions/missing.py#L238)
- The split action rejects simultaneous `group_column` and `time_column`. The report model also defaults the declaration `fit_on_train_only` to `True` when the field is omitted. Use a split manifest to establish what the pipeline actually executed. [Split action](../../../studio/actions/split.py#L100) · [Split claim model](../../../services/orchestrator_service/verification.py#L58)
- The source-tree CLI runs. An isolated wheel reproduced a startup error because the runtime imports `benchmark.real_data.runner`, which package discovery omits. The README's abbreviated claim object also fails the parser. The parser accepted a typed metric such as `[{"name":"row_count","value":1000}]`. [Runtime import](../../../studio/datalake.py#L74) · [Package configuration](../../../pyproject.toml#L49) · [Claim parser](../../../studio/mcp_server.py#L192)
- The previous checkout verification produced **1,027 passing tests and one Windows symlink skip**. The synthetic report aggregates **213 modeled datasets and 4,523 reported assertions**. The seeded ablation compares deterministic detectors on 48 planted flaws and 48 clean controls. The future agent-level experiment has its own task corpus and scoring protocol. [Synthetic report](../../../benchmark/BENCHMARK_REPORT.md#L6) · [Ablation conditions](../../../benchmark/ablation_report.md#L25) · [Real-data report](../../../benchmark/real_data/REAL_DATA_VALIDATION.md)

## Implementation sequence

1. Make the packaged entry points reproducible, then add split artifacts and a fit boundary.
2. Enhance schema and missingness evidence, train a small reproducible baseline, and verify each stage against its artifact.
3. Evaluate feature engineering, temporal imputation, limited-label learning, and synthetic augmentation as optional candidates against those baselines.
4. Measure whether a bounded agent loop improves task correctness on unseen datasets with matched models and budgets.

The [implementation and evaluation plan](IMPLEMENTATION-PLAN.md) includes the build order, acceptance tests, and evidence to retain for each change.
