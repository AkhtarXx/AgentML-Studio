# China Lab Research for AgentML Studio

Reviewed 2026-12-04 against AgentML Studio v0.7.0 at commit `86dfaf4`. These ten papers have at least one verified mainland-China institutional affiliation. Cross-border collaborators are identified from the publication. Paper results refer to the authors’ experiments. Acceptance checks below are proposed AgentML evaluations.

The nearest-term work is to strengthen the existing preprocessing and report-verification loop with a typed plan, reproducible artifact evidence, and leakage-safe missing-data evaluation. A fixed baseline and split manifest also give the future trainer, synthetic-data generator, and repair-budget optimizer the same way to demonstrate improvement.

## Research groups and papers

| Group or institution on the paper | Research relevant to AgentML Studio |
| --- | --- |
| DeepWisdom research collaboration with Fudan University, SIAT-CAS, Tsinghua University, CUHK-Shenzhen and others | [CN-01](#cn-01-data-interpreter) · [Foundation Agents publication list](https://foundationagents.org/papers/) |
| CAS Institute of Automation’s Key Laboratory of Cognition and Decision Intelligence for Complex Systems, UCAS and Shanghai Artificial Intelligence Laboratory | [CN-02](#cn-02-da-code) · [Official DA-Code project](https://da-code-bench.github.io/) |
| Tsinghua University and ByteDance AI Lab | [CN-03](#cn-03-brits) · [NeurIPS paper affiliation block](https://papers.neurips.cc/paper/7911-brits-bidirectional-recurrent-imputation-for-time-series.pdf#page=1) |
| Beihang University State Key Laboratory of Software Development Environment | [CN-04](#cn-04-pristi) · [Beihang laboratory profile](https://scse.buaa.edu.cn/info/1127/2316.htm) |
| Renmin University of China, Tsinghua Database Group contributors, Beijing Institute of Technology, Harbin Institute of Technology and HKUST Guangzhou contributors | [CN-05](#cn-05-relddpm), [CN-08](#cn-08-haipipe), [CN-09](#cn-09-goodcore), [CN-10](#cn-10-autoprep) · [Tsinghua publications](https://dbgroup.cs.tsinghua.edu.cn/ligl/publications.html) · [Renmin DataLab](https://www.ruc-datalab.com/) |
| Peking University, including the Key Laboratory of High Confidence Software Technologies and the DAIR AutoML team | [CN-06](#cn-06-volcanoml), [CN-07](#cn-07-openbox) · [PKU OpenBox project announcement](https://bda.pku.edu.cn/info/1003/2281.htm) · [DAIR project repository](https://github.com/PKU-DAIR/open-box) |

## CN-01 Data Interpreter

**Paper and provenance.** Hong et al., *Data Interpreter: An LLM Agent For Data Science*, Findings of ACL 2025. The paper lists DeepWisdom, Fudan, HKUST Guangzhou, SIAT-CAS, Xiamen, ECNU, BJUT, Hohai, Tsinghua and CUHK-Shenzhen among the contributors. This is a cross-border collaboration that also includes Université de Montréal and Mila, HKU, KAUST, Notre Dame, Yale and NUS. [Proceedings](https://aclanthology.org/2025.findings-acl.1016/) · [Full paper](https://aclanthology.org/2025.findings-acl.1016.pdf)

**Evidence.** The authors organize work in a dependency graph, run and verify small steps progressively, and revise the graph during execution. In Table 8’s four-task ML ablation, their comprehensive score averaged 0.37 with code execution alone, 0.85 with iterative graph refinement added, and 0.94 with programmable node generation also enabled. Those are combined completion and performance scores on the authors’ tasks. The ablation does not isolate the value of a graph in AgentML’s typed-action setting. [Paper §3 and Table 8](https://aclanthology.org/2025.findings-acl.1016.pdf)

**AgentML application · P0 enhancement.** Extend the current ordered `run_recipe` workflow with a typed dependency plan over registered actions. A node binds a versioned input, declared output, parameters, preconditions, and expected evidence. Preserve guard decisions and append each verdict to lineage. Allow a revised plan to reuse verified nodes only when their immutable input and parameter hashes still match. Start with deterministic node checks and event records. [Recipe executor](../../../studio/executor.py#L294) · [Prep guard](../../../studio/prep_session.py#L135) · [Lineage types](../../../studio/types.py#L57)

**Acceptance.** Use a fixed four-node fixture with two independent branches and a merge. Reject a cycle and an unknown action up front. When the target-dropping branch blocks, record its evidence, skip its dependents, and retain the successful independent branch. After a bounded revision, reuse the unaffected branch, rerun changed dependents, and emit the same output hashes for identical inputs. Compare verified completion and repeated node executions with the existing linear recipe on identical fixtures.

## CN-02 DA-Code

**Paper and provenance.** Huang et al., *DA-Code: Agent Data Science Code Generation Benchmark for Large Language Models*, EMNLP 2024. The affiliation block lists the Key Laboratory of Cognition and Decision Intelligence for Complex Systems at CAS’s Institute of Automation, UCAS, Shanghai Artificial Intelligence Laboratory, Microsoft Research Asia, and UC Davis. [Proceedings](https://aclanthology.org/2024.emnlp-main.748/) · [Full paper](https://aclanthology.org/2024.emnlp-main.748.pdf)

**Evidence.** The 500-task benchmark evaluates executable data wrangling, exploratory analysis, and ML tasks. In Table 3, GPT-4 with the paper’s baseline agent had 99.4% completion, 76.8% executable-code rate, and an overall score of 30.5 on the paper’s 0–100 scale. The gaps motivate evaluating artifacts and correctness separately from execution. The model, tools, and grading setup are specific to the paper. [Paper §§2–4 and Table 3](https://aclanthology.org/2024.emnlp-main.748.pdf)

**AgentML application · P0 enhancement.** Add version-pinned, original golden tasks to the existing benchmark structure. Grade table keys, row/column constraints, metrics within tolerance, leak-free splits, lineage chain, and final report claims against expected artifacts. Retain the currently supported claim shapes and allow the verifier to take trusted artifact identifiers when available. [Claim verifier](../../../services/orchestrator_service/verification.py#L537) · [Studio tool bindings](../../../studio/mcp_server.py#L336) · [Existing ablation test](../../../tests/test_harness_ablation.py)

**Acceptance.** On four small fixtures, grade a correct file, an executable but semantically wrong result, an output with an amended claim or digest, and a missing artifact. Require explicit correctness, execution, verification, and refusal counters. Include a deliberately invalid duplicate join and a plausible but leaky split. Keep task fixtures distinct from any later agent prompts or tuning examples.

## CN-03 BRITS

**Paper and provenance.** Cao et al., *BRITS: Bidirectional Recurrent Imputation for Time Series*, NeurIPS 2018. The paper lists Tsinghua and ByteDance AI Lab with Duke University in the US. [Full proceedings paper](https://papers.neurips.cc/paper/7911-brits-bidirectional-recurrent-imputation-for-time-series.pdf) · [Authors’ implementation](https://github.com/caow13/BRITS)

**Evidence.** BRITS models missing masks, time since observation, and multiple correlated variables. On the paper’s health dataset, about 78% of the original measurements were missing and the authors removed 10% of observed measurements for imputation evaluation. Table 1 reports 0.278 MAE for BRITS versus 0.367 for KNN and 0.461 for mean fill on that setup. These numbers depend on the paper’s representation and masking. Using observations after the prediction time would change a forecasting problem, so bidirectional models fit retrospective repair scenarios only. [Paper §§4–5 and Table 1](https://papers.neurips.cc/paper/7911-brits-bidirectional-recurrent-imputation-for-time-series.pdf)

**AgentML application · P1 enhancement.** Produce a missingness audit with original null and sentinel flags, time since observation, and gap-length summaries per entity. Keep existing statistic fills as benchmarks. Add train-only fit/transform semantics and a past-only forward-fill policy. Evaluate a BRITS-style adapter separately for retrospective repair if simple baselines leave a material gap. [Missing actions](../../../studio/actions/missing.py) · [Train/test action](../../../studio/actions/split.py#L58) · [Time grid audit](../../../services/timeseries_harness/harness.py#L2806)

**Acceptance.** Fix entity/time splits and seeds. Mask known observed values using point and contiguous-block patterns. Preserve original observed values and masks. Change every value after the inference cutoff and require identical predictions/fills at or before the cutoff in forecasting mode. Report error only on withheld known cells, plus downstream validation metric, unresolved gap count, and performance by gap length. Evaluate retrospective repair as a separate task.

## CN-04 PriSTI

**Paper and provenance.** Liu et al., *PriSTI: A Conditional Diffusion Framework for Spatiotemporal Imputation*, IEEE ICDE 2023. The paper lists Beihang’s State Key Laboratory of Software Development Environment and the University of Central Florida as coauthor affiliations. [Publication DOI](https://doi.org/10.1109/ICDE55515.2023.00150) · [Full author manuscript](https://arxiv.org/pdf/2302.09746)

**Evidence.** The model uses time-series context and graph information from sensor locations/relationships. On METR-LA block missingness at 16.6% in Table III, the authors report MAE 1.86 for PriSTI and 1.98 for CSDI. They tested AQI-36, METR-LA and PEMS-BAY across simulated or known failure patterns. The result is specific to a topology and masked-data protocol. It does not show value for unrelated rows or forecast-time lookahead. [Paper §IV and Tables III–IV](https://arxiv.org/pdf/2302.09746)

**AgentML application · P2 experiment.** Add an optional graph-aware imputation adapter after CN-03. Require a validated, versioned sensor graph and an explicit reconstruction versus forecasting mode. Add an uncertainty output for supported probabilistic adapters and review low-confidence fills before promotion. [Time-series harness](../../../services/timeseries_harness/harness.py) · [Versioned data registration](../../../studio/datalake.py#L1018)

**Acceptance.** Compare causal univariate and spatial-neighbor baselines with graph-enabled and shuffled-graph runs on identical held-out point and sensor-outage masks. Test fixed snapshot and graph reproducibility. Report masked-cell MAE, uncertainty coverage or CRPS where supported, runtime, and subgroup error. Reject an unknown sensor mapping, future-only timestamps in forecasting mode, and any attempt to revise observed cells.

## CN-05 RelDDPM

**Paper and provenance.** Liu et al., *Controllable Tabular Data Synthesis Using Diffusion Models*, Proceedings of the ACM on Management of Data, SIGMOD 2024. The affiliation block lists Renmin University of China, Tsinghua University, and HKUST Guangzhou. [Publication DOI](https://doi.org/10.1145/3639283) · [Full paper on Tsinghua’s publication site](https://dbgroup.cs.tsinghua.edu.cn/ligl/papers/SIGMOD24-Gen.pdf)

**Evidence.** RelDDPM uses controllers to condition mixed-type synthetic rows and can condition rows on other tables. On Default, Shoppers and WeatherAUS, the paper compared MLPs trained on synthetic versus real rows and evaluated both on the same real test data. For Shoppers, Table 2 reports an absolute F1 difference of 0.007 for RelDDPM and 0.076 for TabDDPM. This measures a utility gap for one evaluation setup. Privacy and effectiveness of minority augmentation require separate tests. [Paper §5 and Table 2](https://dbgroup.cs.tsinghua.edu.cn/ligl/papers/SIGMOD24-Gen.pdf)

**AgentML application · P2 new feature.** Build a generator-independent synthetic-table evaluation interface before adding diffusion. Fit on the immutable training partition, register output as a labeled synthetic version, and validate types, allowed combinations, keys, and applicable domain gates. Record seed, settings, schema/constraint version, source and output digests, and row origin. Add conditional generation only when controls can be satisfied on that input. [DataLake](../../../studio/datalake.py#L1018) · [Lineage record](../../../studio/types.py#L57) · [Quality result models](../../../libs/harness_core/models.py)

**Acceptance.** Compare real-only training, a seeded resampling baseline, and real-plus-synthetic augmentation on one untouched real outer holdout. Use a predeclared metric such as PR-AUC for rare positives, class/segment recall, and calibration. Include invalid categorical pairs and impossible requests, exact/near duplicate checks and nearest-neighbor distance distributions relative to real holdout, and overlap by entity. Identifiers and restricted features stay outside the generator. Treat these empirical screens as risk indicators. Any formal privacy guarantee requires a separately validated mechanism.

## CN-06 VolcanoML

**Paper and provenance.** Li et al., *VolcanoML: Speeding up End-to-End AutoML via Scalable Search Space Decomposition*, PVLDB 2021. The authors list Peking University’s Key Laboratory of High Confidence Software Technologies and Peking University Qingdao, plus Alibaba, ETH Zürich, and Microsoft Research Redmond. [Publication DOI](https://doi.org/10.14778/3476249.3476270) · [Full proceedings paper](https://www.vldb.org/pvldb/vol14/p2167-li.pdf)

**Evidence.** VolcanoML decomposes a combined preprocessing, model, and hyperparameter search into smaller subspaces. In §5.2, in the authors’ OpenML study, VolcanoML beat auto-sklearn on 25 of 30 classification and 17 of 20 regression tasks. They reported held-out balanced accuracy or MSE and used repeated runs. Different learner catalogs, split policies and compute limits can change the rankings. [Paper §§3–5 and Figure 4](https://www.vldb.org/pvldb/vol14/p2167-li.pdf)

**AgentML application · P1 new feature.** Add a local trainer baseline with a narrow allowlist of model families and preprocessing operators. Have the harness provide the split policy and candidate exclusions. Fit learned transforms inside each training fold, compare candidates on inner validation only, and record preprocessing state, dataset version, split manifest, seeds, and model outputs. Start with a fixed baseline and small seeded search, then try modular search under the same budget. [Training roadmap](../../../README.md#L239) · [Split claims](../../../services/orchestrator_service/verification.py#L58) · [Host split action](../../../studio/actions/split.py#L58)

**Acceptance.** Run fixed offline classification and regression fixtures with specified metric, grouped or time split, seed, and trial budget. Change a holdout-only feature or label and verify that fitted hashes, selected candidate IDs, and trial decisions remain unchanged. Recompute scores from saved prediction artifacts. Compare the fixed baseline with the seeded search under an identical budget.

## CN-07 OpenBox

**Paper and provenance.** Li et al., *OpenBox: A Generalized Black-box Optimization Service*, KDD 2021. The contributing institutions include Peking University, Alibaba Group, ETH Zürich and Microsoft Research. Peking University’s DAIR AutoML team identifies itself as OpenBox’s development group. [Publication DOI](https://doi.org/10.1145/3447548.3467061) · [Full author-hosted paper](https://pages.cs.wisc.edu/~wentaowu/papers/kdd21-openbox.pdf) · [Peking University lab announcement](https://bda.pku.edu.cn/info/1003/2281.htm)

**Evidence.** The paper separates optimization objectives from feasibility constraints and describes timing budgets and resource allocation. It tests constraints on synthetic functions and tuning across 25 OpenML datasets. The reported parallel speedup is for a LightGBM Optdigits experiment with a 600-second budget and eight workers. The result does not establish that Bayesian search or parallelism is the best choice for Studio’s initial workload. [Paper §§2–3, 6 and Figures 8–11](https://pages.cs.wisc.edu/~wentaowu/papers/kdd21-openbox.pdf)

**AgentML application · P1 enhancement to the proposed trainer.** Preserve feasibility and a trial budget as first-class requirements from CN-06. Record pass/fail evidence and no-feasible-candidate outcomes independently of validation scores. Start with a local sequential runner. Optional optimization against accuracy, calibration, runtime or model size can use the same trial interface once baseline runs are comparable. [Quality result models](../../../libs/harness_core/models.py) · [Prep gate implementation](../../../studio/prep_session.py#L135)

**Acceptance.** With seeded candidates and a controlled clock, ensure a higher-scoring trial that breaches a hard constraint cannot win. Ensure budget expiration gives a clear status, completed trials remain auditable, and no new trial starts. Include a run with no feasible trial. If later comparing optimizers, report validated utility versus trial count and elapsed time at the same resource limits.

## CN-08 HAIPipe

**Paper and provenance.** Chen et al., *HAIPipe: Combining Human-generated and Machine-generated Pipelines for Data Preparation*, Proceedings of the ACM on Management of Data, SIGMOD 2023. The paper lists Renmin, Beijing Institute of Technology, Tsinghua and HKUST Guangzhou, with QCRI in Qatar as a joint affiliation. [Publication DOI](https://doi.org/10.1145/3588945) · [Full paper on Tsinghua’s publication site](https://dbgroup.cs.tsinghua.edu.cn/ligl/papers/haipipe-acm.pdf)

**Evidence.** The authors extracted 1,418 pipelines spanning 462 datasets from a filtered collection of Kaggle tabular-classification notebooks. In Table 2’s held-out experiment, average accuracy was 0.862 for combined pipelines, 0.847 for human-only pipelines and 0.816 for machine-only pipelines. The notebooks, task eligibility rules, model types, and accuracy objective limit extrapolation. [Paper §6 and Table 2](https://dbgroup.cs.tsinghua.edu.cn/ligl/papers/haipipe-acm.pdf)

**AgentML application · P1 enhancement.** Let users lock validated domain-specific recipe steps while comparing a few reviewed suggestions in temporary branches. Rank allowlisted alternatives on inner validation folds and show blocker differences, timing, and lineage previews before a user promotes any result. CN-01 supplies execution evidence and CN-06 supplies split-aware scoring. [Harness-driven action suggestions](../../../studio/prep_session.py#L259) · [Registered actions](../../../studio/actions/registry.py) · [Executor](../../../studio/executor.py)

**Acceptance.** Starting from one reviewed recipe, compare that exact recipe, a bounded automatic candidate, and a combined candidate under identical data splits. Assert that mandatory steps retain order and parameters, that blocked candidates cannot be promoted, and that a preview leaves the active dataset version untouched. The report must support keeping the reviewed recipe when alternatives do not improve the predeclared metric.

## CN-09 GoodCore

**Paper and provenance.** Chai et al., *Cost-effective Missing Value Imputation for Data-effective Machine Learning*, ACM Transactions on Database Systems, 2025. The paper lists Beijing Institute of Technology, Tsinghua, Renmin, Harbin Institute of Technology, and HKUST Guangzhou. [Publication DOI](https://doi.org/10.1145/3716376) · [Full paper on Tsinghua’s publication site](https://dbgroup.cs.tsinghua.edu.cn/ligl/papers/TODS25-Coreset.pdf)

**Evidence.** GoodCore prioritizes a representative subset for imputation and training by considering uncertainty about missing values. In the paper’s Adult benchmark, Table 2 records a repair cost of 63 tuples for the human-in-the-loop GoodCore variant, 81 for a select-then-repair comparator, and 10,752 for a repair-all-then-select comparator. Repair counts depend on dataset missingness and protocol and do not measure how a real user would correct unknown values. [Paper §7 and Table 2](https://dbgroup.cs.tsinghua.edu.cn/ligl/papers/TODS25-Coreset.pdf)

**AgentML application · P2 new feature.** Add a budgeted review queue over training rows. Start with coverage and missingness-based ranking. Keep a seeded stratified sample as a baseline and expose row coverage, class/group counts, correction confidence, and review actions. Treat observed, reviewed, imputed, and synthetic rows as different provenance values. Introduce a gradient-based implementation only if the simpler baseline leaves a measured gap. [Existing sampling action](../../../studio/actions/reshape.py#L307) · [Missing actions](../../../studio/actions/missing.py) · [Lineage types](../../../studio/types.py#L57)

**Acceptance.** On controlled missingness and class-imbalance fixtures, compare no repair, random or stratified review at the same row budget, prioritized review, and an available full-repair reference. Keep all evaluation rows outside selection. Report downstream performance, cost, and minority/slice coverage. Reject selection that violates explicit split isolation or predeclared minimum representation. When a real value has no ground truth, record a reviewer decision or an unresolved status.

## CN-10 AutoPrep

**Paper and provenance.** Fan et al., *AutoPrep: Natural Language Question-Aware Data Preparation with a Multi-Agent Framework*, PVLDB 2025. The authors list Renmin University of China, HKUST Guangzhou, Tsinghua University, and the University of Arizona. [Full proceedings paper](https://www.vldb.org/pvldb/vol18/p3504-fan.pdf) · [Renmin DataLab implementation](https://github.com/ruc-datalab/AutoPrep)

**Evidence.** AutoPrep separates a question-aware logical preparation plan from executable operations. The authors use it to normalize inconsistent values, derive needed fields, and filter irrelevant columns. In §6.2 and Table 2, adding AutoPrep to NL2SQL increased answer accuracy by averages of 12.22 percentage points on WikiTQ and 13.23 on TabFact across the four reported backbones. These are table question-answering results. The paper did not evaluate training-fold leakage or Studio's registered actions. [Paper §6.2 and Table 2](https://www.vldb.org/pvldb/vol18/p3504-fan.pdf)

**AgentML application · P1 enhancement.** Give current action suggestions an optional task intent with requested output, unit of analysis, target, entity, cutoff, and acceptable transformations. Resolve fields against the dictionary and harness evidence, then map the intended steps to allowlisted actions with preconditions and previewed effects. Ask for explicit information when plausible target, key, or time fields conflict. CN-01 can execute the resulting typed plan. [Action suggestions](../../../studio/prep_session.py#L259) · [Profiler](../../../libs/harness_core/profiler.py#L961) · [Action registry](../../../studio/actions/registry.py)

**Acceptance.** Use identical source data with two distinct tasks, such as a daily revenue summary and a future-return prediction. Require task-appropriate plans, flag ambiguous target, time, and entity keys, and verify that an explicit cutoff removes post-outcome inputs from the prediction plan. Compare exact normalized values, output row grain, and verified metrics with the current dataset-only suggestions. Confirm the preview leaves the source version untouched.


## Suggested order

1. Add CN-02 artifact graders alongside CN-01’s typed workflow for guarded actions. Reuse existing gate and lineage tests as regression checks.
2. Start CN-03’s missingness baselines and CN-06’s small trainer on one split manifest. Bind profile, fit, validation, and report evidence to that manifest before ranking candidates.
3. Combine CN-07 budget controls with CN-08 previewed human-plus-machine plans and CN-10 task-aware suggestions in that trainer workflow. Compare against the original recipe and fixed-model baseline.
4. Evaluate CN-05 conditional generation and CN-09 targeted review as independent data-scarcity experiments over an untouched real holdout. Schedule CN-04 only for datasets with a meaningful, validated sensor topology.

TabSyn’s publication lists University of Illinois at Chicago, AWS, and George Mason University. SAITS’s publication lists Concordia University in Montréal and Ciena in Ottawa. Both can appear as technical comparators when needed. The China-linked primary evidence for their topics in this dossier is RelDDPM, BRITS, and PriSTI. [TabSyn affiliation block](https://proceedings.iclr.cc/paper_files/paper/2024/file/e9750610639c3e7a849cff746bf60dbd-Paper-Conference.pdf#page=1) · [SAITS author manuscript](https://arxiv.org/html/2202.08516v5)
