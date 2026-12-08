# AgentML Studio implementation and evaluation plan

**Research baseline 4 December 2026.** The action IDs below connect the [country dossiers](README.md#country-dossiers) to code changes and release checks. The order reflects dependencies and current code evidence. Paper scores describe their original experiments. AgentML comparisons use the frozen protocol below.

## Implementation status

- **A1 implemented.** The wheel includes the shared table I/O module, and current quickstart claims and benchmark totals match their sources.
- **A2–A5 baseline workflow implemented.** Versioned splits and fold-local fitted preprocessing feed a CPU trainer. The CLI also compares versions, exports drift checks, and measures masked-cell recovery. The trainer selects on inner validation and records the real holdout results for replay. [Training preparation](../../../studio/docs/05_mcp_cli.md#training-preparation) · [Regression tests](../../../tests/test_training_prep.py)
- **A6–A9 baseline experiments implemented.** Allowlisted feature proposals and advisory label review, past-only and offline spatial-temporal repair, train-only synthetic augmentation and few-label comparisons, and dependency-checked execution with independent artifact grading each have CLI entry points. [Workflow guide](../../../studio/docs/05_mcp_cli.md#reference-drift-and-imputation-evaluation) · [Roadmap tests](../../../tests/test_roadmap_workflows.py)

The baseline experiments use local CPU methods. The [recorded public-data smoke run](../../../benchmark/roadmap_smoke.json) pins a Bank Marketing sample and a Beijing PM2.5 subset. On the 24 masked Beijing observations, the training median had MAE 53.79 and offline interpolation had MAE 54.08 in micrograms per cubic meter. Paper-specific neural comparators, formal differential privacy, larger transfer studies, and a matched live LLM agent study remain research work. Claims of generalization require those measurements.

## First release slice

### A1 Packaged entry points and benchmark provenance

**Current evidence.** The wheel excludes a module imported at CLI startup. The README's sample verification claim fails parsing, and its synthetic total predates the committed aggregate. [Package discovery](../../../pyproject.toml#L49) · [Import](../../../studio/datalake.py#L74) · [Parser](../../../studio/mcp_server.py#L192) · [Committed aggregate](../../../benchmark/BENCHMARK_REPORT.md#L6)

**Build.** Move the shared file/download helpers into the runtime package or select equivalent runtime helpers. Keep benchmark entry points using the same behavior. Align verification examples with the parser and label benchmark totals by suite and artifact.

**Acceptance tests.** Build and install the wheel outside the repository. Run CLI help, local CSV ingest, dictionary, harness, and a documented verification command with one true and one false metric. Initialize the MCP server from the wheel. Recompute benchmark summary totals from pinned artifacts.

### A2 Split manifest and fitted transform state

**Evidence.** Kapoor and Narayanan identify whole-dataset preprocessing, duplicate overlap, temporal order, and shared entities as distinct leakage modes. The scikit-learn guide describes how to fit transformations on training data and apply the same fitted transform to held-out data. [Patterns paper, leakage taxonomy](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/) · [scikit-learn preprocessing guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

**Build.** Derive one partition manifest from a fixed dataset version. Record the dataset content hash, target, unit and time keys, partition assignment, cutoff and optional gap, exclusions, and seed. Support group and time constraints together where the prediction task requires both. Record how groups crossing a cutoff are assigned or excluded. Fit imputation, encoding, feature selection, and any resampling within each training fold. Save fitted state and input partition hashes for verification. Reuse [split](../../../studio/actions/split.py), [lineage](../../../studio/lineage.py), and [verification](../../../services/orchestrator_service/verification.py). Preserve interactive prep behavior through its existing entry point.

**Acceptance tests.** Changing an extreme holdout value leaves fitted imputation and category states unchanged. A repeated-entity fixture gives zero forbidden overlap. A temporal fixture with tied boundaries obeys its declared cutoff and gap. A corrupt hash or contradictory manifest is rejected. For an absent artifact, report the execution claim as unverifiable. Replaying a fixed version and seed returns the same assignments, with a row-count reconciliation across all outputs and exclusions.

### A3 Dictionary and drift evidence

**Evidence.** US-01 uses schemas and reference distributions to surface anomalies and training-serving skew. US-09 demonstrates the value of table context for semantic column typing on its labeled corpus. The source-tree router and profiler already produce tags, candidate targets, and low-evidence fallback. [USA research](USA.md) · [Profiler](../../../libs/harness_core/profiler.py) · [Router](../../../services/router_service/classifier.py)

**Build.** Extend the dictionary with approved schema revisions, explicit role and unit overrides, and provenance for suggested roles. Preserve abstention for uncertain headers. Compute version-to-reference deltas for schema, missingness, and selected distributions. Surface the reference version, sample scope, counts, and threshold provenance. Continue to export compatible checks through [ODCS and OpenLineage](../../../studio/exporters.py).

**Acceptance tests.** On clean controls and planted alias, unit, type, label, and distribution shifts, report routing accuracy, macro-F1 by role, coverage and error among accepted predictions, and false alerts per dataset. A disjoint family of held-out source schemas tests transfer. An ambiguous column yields an abstention or review request. Changing a reference produces a traceable comparison and keeps historical reports reproducible.

### A4 Missing-data profiling and baseline imputation

**Evidence.** KR-01, KR-05, and US-02 support evaluating imputation using deliberately withheld known values and preserving missingness information. CN-03 and CN-04 provide experimental methods for temporal and spatial data. Their retrospective use of surrounding observations requires a different evaluation mode from causal forecasting. [South Korea research](SOUTH-KOREA.md) · [USA research](USA.md) · [China research](CHINA.md)

**Build.** Extend the existing missingness findings and actions with masks for originally missing, recognized sentinel, invalid, and model-filled values. Profile null patterns by entity or period when available. Offer train-only median/mode and explicit missingness indicators as initial comparisons. Add past-only baselines for forecasts and a separate offline reconstruction mode. Store method, unit, original mask provenance, learned state, and unresolved columns. Treat conclusions about why data are missing as hypotheses when only observations are available. [Missing actions](../../../studio/actions/missing.py) · [Core diagnostics](../../../libs/harness_core/sota_stats.py)

**Acceptance tests.** Use seeded random, covariate-dependent, and contiguous-gap masking on observed cells. Report MAE in original units for numeric cells and accuracy for categorical cells, stratified by availability and missingness rate. Also compare downstream performance on the same untouched holdout. Preserve observed cells and original masks. A future-only impulse has zero influence on earlier causal imputations. An all-missing train column returns an explicit unresolved result. Require A2 for pipeline fitting.

### A5 Minimal domain-aware trainer and run report

**Evidence.** US-06, CN-06, and CN-07 show tabular model selection and budgeted search designs. KR-09 motivates changing one pipeline component at a time during an experimental search. US-08 supports recording intended use, evaluation context, and disaggregated results. AMLB compares models using accuracy, timing, and failures. [South Korea research](SOUTH-KOREA.md) · [USA research](USA.md) · [China research](CHINA.md) · [AMLB paper](https://www.jmlr.org/papers/v25/22-0493.html)

**Build.** Add the optional `studio.trainer` entry point described in the project roadmap and expose the first workflow through the CLI. Begin with one naive predictor and readable CPU baselines for supported classification and regression tasks. Use A2 artifacts, record fold scores, model and transformation configuration, software versions, time, budget, and relevant subgroup support. Reserve optional ensemble or hyperparameter optimization adapters for comparisons under matched resource limits. Tie consequential domain metrics to stated prediction horizons and decision contexts. [Project roadmap](../../../README.md#L239) · [CLI](../../../studio/cli.py)

**Acceptance tests.** A small deterministically seeded training task records dataset version, partitions, model artifact, and recomputable scores. Selection follows validation results with the final holdout sealed. A timed-out candidate receives an explicit outcome and the completed baseline stays available. Include prevalence references and calibration for imbalanced classification when the task requires probabilities. Subgroups with insufficient support are labeled or suppressed under the existing policy. Require A2 and baseline A4.

## Research candidates after the first slice

### A6 Guarded feature discovery and label review

**Evidence.** KR-03 and KR-07 evaluate automated feature proposals. US-03 uses out-of-sample predictions to prioritize likely label issues. CN-08 evaluates improving existing human-authored pipelines, while CN-09 studies allocating cleaning work over a selected subset under a budget. [South Korea research](SOUTH-KOREA.md) · [USA research](USA.md) · [China research](CHINA.md)

**Build and test.** Start with an allowlist of timestamp, unary, pairwise, and lag operations whose dependencies and availability are known. Persist the expression, source fields, availability times, and fold-specific fit state. Compare a reviewed human recipe, a no-new-feature baseline, and allowlisted variants at identical budgets. For likely mislabeled rows, compute out-of-fold evidence and propose review with corroborating signals. Plant a post-outcome feature and future-dependent rolling statistic and require both to be refused. Plant known label flips and measure precision and recall of the review queue, including a clean control and rare-class false-positive rate. For budgeted repair, compare targeted review with random review at the same budget and full review as a separate reference. Track coverage of rare groups. Original labels remain authoritative until an accepted correction creates a new version. Require A2 and A5.

### A7 Advanced temporal imputation

**Evidence.** CN-03 studies bidirectional recurrent imputation and CN-04 studies conditional spatial-temporal diffusion. The papers motivate offline reconstruction experiments with realistic gaps and a known graph. [China research](CHINA.md)

**Build and test.** Start with A4's simple temporal baselines. Offer advanced methods behind an optional adapter only for the evaluation mode supported by its inputs. Use stations or entities held out separately from future blocks when estimating transfer. Compare error by gap length and site as well as downstream forecast accuracy, runtime, and memory. Report offline and causal tracks independently. Require A2 and A4.

### A8 Scarce-data experiments and synthetic augmentation

**Evidence.** KR-06 distinguishes few labels with unlabeled support. KR-04, KR-05, KR-08, US-04, and CN-05 evaluate mixed-type or conditional generation, including missingness and structural dependencies. US-05 and NIST describe formal privacy mechanisms and evaluation conditions. [South Korea research](SOUTH-KOREA.md) · [USA research](USA.md) · [China research](CHINA.md) · [NIST SP 800-226 §3.6](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-226.pdf#page=56)

**Build and test.** Freeze separate scenarios for few labels, rare classes, and small datasets. Compare real-only, simple reweighting or resampling, and one constrained generator at a time. Fit generators inside the training partition. Attach provenance and a synthetic marker, and preserve observed-versus-imputed status. On an untouched real holdout, compare train-on-real, train-on-synthetic, and real-plus-synthetic variants. Report subgroup support, rare-category and tail fidelity, distribution and relationship error, field and key constraints, utility, runtime, and memorization diagnostics. A candidate can advance only within preregistered fidelity, utility, and risk limits. A differential privacy claim requires a formal mechanism and an explicit privacy unit, parameters, and accounting. Require A2, A4, and A5. Gate and verify synthetic lineage independently of model score.

### A9 Bounded agent loop and executable completion tests

**Evidence.** KR-02 isolates the analyzer and verifier components in its task setting. CN-01 uses dependencies between data-work tasks, CN-02 grades resulting artifacts, and US-07 uses execution and outcome validation on research tasks. CN-10 studies preparation guided by a natural-language question in table question answering. This supports testing task-conditioned suggestions in AgentML. [South Korea research](SOUTH-KOREA.md) · [China research](CHINA.md) · [USA research](USA.md)

**Build and test.** Start from existing MCP tools and verifiable Studio results. Pass a typed objective with the target, prediction time, and entity grain where relevant into prep suggestions. On the same dataset, compare plans for a historical audit and a future prediction task. An ambiguous target or entity key should trigger a focused clarification before a dependent mutation. Represent plan steps with input versions, dependencies, allowed actions, artifact expectations, and a completion check. Stop at agreed budget limits or blocking evidence. Use immutable attempt records for accepted, rejected, and recoverable steps. Grade required artifacts and recomputable claims, including ambiguous objectives and planted train/test errors. With the same model, tasks, seeds when available, and token/time/tool budgets, compare unguided access to standard data tools, harness-enabled tools, and harness tools plus the bounded loop. Report task success, silent failure, unnecessary actions, clarification usefulness, and cost. Use the existing deterministic ablation as a regression suite. [Current ablation](../../../benchmark/ablation_report.md)

## Evaluation protocol

1. **Pin the evaluation inputs.** Record source URL, source timestamp or published version, license, bytes hash, selected schema, prediction time, exclusions, split manifest, metric definition, package versions, hardware, and resource ceilings. Keep calibration or selection on validation folds. Freeze the scoring rubric and improvement thresholds before inspecting the final holdout.
2. **Start with distinct task families.** Use generated fixtures for exact behavior and actual source datasets for transfer checks. Start with the date-ordered Bank Marketing variant and remove features unavailable at the chosen prediction time. Use patient-grouped early-readmission evaluation on Diabetes 130-US Hospitals with explicit feature availability. Use Beijing Multi-Site Air Quality for contiguous gaps and chronology. A small pinned OpenML task subset provides general tabular controls. Separate development and holdout dataset families where measuring cross-dataset transfer. [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) · [UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) · [UCI Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) · [OpenML benchmarking suites](https://docs.openml.org/benchmark/)
3. **Keep comparisons paired.** Use the same partitions, masks, preprocessing information, and resource budgets across candidates. Record per-task and per-split scores and failures. Select uncertainty estimates that respect the test unit, such as paired resampling of entities for grouped tasks. Report insufficient effective sample size when it limits conclusions. Publish candidate regressions alongside gains.
4. **Retain implementation evidence.** Record the action ID, source IDs, intended behavior change, concrete test identifiers, gate outcome, baseline and candidate artifact paths, and decision to adopt, revise, or defer. Reuse the existing [benchmark layout](../../../benchmark/README.md). Keep sensitive and individual-level data out of committed artifacts.

## Compatibility with previous research

The [Round 7 roadmap](../round7/IMPLEMENTATION_PLAN.md) prioritized deterministic validation, exporters, and evidence-based recommendations. The country review carries those features forward. It adds a training boundary and treats synthetic data as an experimental scarcity intervention because the current project scope includes studying it. Privacy claims and production efficacy require their own evidence.
