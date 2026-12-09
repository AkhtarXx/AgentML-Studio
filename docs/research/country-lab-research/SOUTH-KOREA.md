# South Korea research for AgentML Studio

Reviewed 4 December 2026 against AgentML Studio commit `86dfaf4`. Nine papers cover missing-data assessment, workflow verification, feature engineering, synthetic-data evaluation, and model training. The clearest first steps are a repeatable imputation benchmark (KR-01) and evidence that a training run respected its data splits (KR-02 and KR-09). The experiments below are the papers' results. The AgentML changes and acceptance checks are proposals.

## Labs and affiliations

| Lab or institutional group | Papers |
| --- | --- |
| Yonsei University Machine Learning Lab and Department of Statistics and Data Science | KR-01 and KR-05. The lab publication list contains both papers. [Yonsei ML Lab publications](https://ml.yonsei.ac.kr/publications) |
| KAIST Algorithmic General Intelligence Laboratory and Kim Jaechul Graduate School of AI | KR-02, KR-03, KR-06 and KR-09. KAIST's lab site uses AGI-LAB. KR-02 and KR-09 are joint with Google Cloud, KR-03 includes Yonsei, and KR-06 includes LG AI Research. [KAIST lab](https://alinlab.kaist.ac.kr/) · [Lab publications](https://alinlab.kaist.ac.kr/publications.html) |
| Yonsei University Big Data Analytics Lab at publication | KR-04. The paper gives the department affiliation and the university brochure identifies the lab and lists CoDi. [Lab brochure, printed p. 58](https://computing.yonsei.ac.kr/download/brochure_2023.pdf#page=30) |
| Gwangju Institute of Science and Technology (GIST), KDI School of Public Policy and Management, and KAIST | KR-07. These are the author affiliations in the preprint. [Preprint author block](https://arxiv.org/html/2506.20357v1) |
| Korea University Data Mining & Quality Analytics Lab (DMQA) | KR-08. The paper gives the department affiliation. The lab identifies both authors in its professor profile and first-author seminar. [DMQA Lab](https://dmqa.korea.ac.kr/) · [Seoung Bum Kim profile](https://dmqa.korea.ac.kr/members/professor) · [Jihyun Yun's seminar, p. 2](https://dmqa.korea.ac.kr/uploads/seminar/Tabular%20Data%20Generation%20-%20Practical%20Challenges%20%26%20Foundational%20Approaches.pdf#page=2) |

## Current implementation

The profiler reports per-column null ratios. Studio supports sentinel-to-null conversion and mean, median or mode filling. The statistic action learns from the rows supplied to it. The split action returns one requested partition and accepts either a group column or a time column. The verifier checks whether a declared split is consistent with submitted row evidence, and it treats chronological boundaries as unverifiable from a row sample. A first milestone can build on this with saved partition membership and fitting evidence. [Profiler](../../../libs/harness_core/profiler.py) · [Missing-data actions](../../../studio/actions/missing.py) · [Split action](../../../studio/actions/split.py) · [Split claim verifier](../../../services/orchestrator_service/verification.py)

## KR-01 Proportionally masked imputation

**Paper.** Jungkyu Kim, Kibok Lee and Taeyoung Park, *To Predict or Not to Predict? Proportionally Masked Autoencoders for Tabular Data Imputation*, AAAI 2025. PMAE uses observed column proportions to set masking probabilities. Table 2 reports 44.2 for PMAE-mix, 38.3 for KNN and 13.2 for mean/mode on the scaled mixed-type imputation metric, averaged across nine benchmarks, three missingness patterns under simulated MNAR, and ten seeds. The composite uses categorical exact-match accuracy and numerical R². Recovery of genuinely unobserved values requires independent ground truth. [AAAI record](https://doi.org/10.1609/aaai.v39i17.33967) · [Full text, Table 2 and Appendix B](https://arxiv.org/html/2412.19152v1)

**AgentML proposal.** Enhance profiler and data dictionary output with observed counts and recurring combinations of missing fields. Compare current mean/median/mode with candidate imputers by hiding known cells in versioned fixtures. A PMAE adapter would be an optional dependency after the training interface can record where it fitted.

**Acceptance.** Compare uniform, observed-feature-dependent, and simulated value-dependent masks on fixed split IDs and seeds. Report numeric MAE/R² and categorical exact match with cell counts. Cover blanks, sentinels, legitimate zero, all-missing columns, and preservation of observed cells. Perturb validation-only rows and verify the fitted training artifact hash stays the same.

## KR-02 Bounded analysis and verification

**Paper.** Jaehyun Nam, Jinsung Yoon, Jiefeng Chen, Rajarishi Sinha, Jinwoo Shin and Tomas Pfister, *DS-STAR: Data Science Agent for Solving Diverse Tasks across Heterogeneous Formats and Open-Ended Queries*, TMLR 2026, a KAIST and Google Cloud collaboration. The system summarizes files and refines plans after checking results. DABStep-hard accuracy was 45.24% with the full system, 34.66% in the condition without the plan-verifier component, and 26.98% without the analyzer. The verifier condition also changes the planning protocol. The open-ended report experiments use LLM preference judging. [Full text, sections 3–5 and Table 4](https://arxiv.org/html/2509.21825v4) · [KAIST lab publication J37](https://alinlab.kaist.ac.kr/publications.html)

**AgentML proposal.** Put an optional planner over the existing orchestrator, action registry and report verifier. Bind each proposed action and claim to a dataset version and evidence identifier. Permit bounded revision or a request for clarification when a target, unit, or split is ambiguous. Track qualitative plan review and reproducible claim status independently. Start with a deterministic test planner and recorded tool responses.

**Acceptance.** A fixed task with a planted leakage column and a stale row-count claim must produce a revision or unresolved status. Check that rejected actions create no data version, that only registered actions run, that the loop stops at its budget, and that a changed dataset invalidates an old result. Measure planner quality as its own experiment in addition to the existing harness-detection ablation.

## KR-03 Evidence-guided feature engineering

**Paper.** Jaehyun Nam, Kyuyoung Kim, Seunghyuk Oh, Jihoon Tack, Jaehyung Kim and Jinwoo Shin, *Optimized Feature Generation for Tabular Data via LLMs with Decision Tree Reasoning* (OCTree), NeurIPS 2024. Short decision-tree summaries give an LLM feedback about candidate transformations. Table 5 reports mean XGBoost error of 18.30 for the baseline and 17.45 for standalone OCTree across 22 datasets, a reported 4.6% relative error reduction. Outcomes vary by dataset and model. The paper's 60/20/20 protocol uses time-based partitions for the two described time-series regression tasks. [NeurIPS paper, sections 3–4 and Table 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/a7ebe2e8d8cfd2fcec6cd77f9e6fd34d-Paper-Conference.pdf) · [KAIST institutional record](https://pure.kaist.ac.kr/en/publications/optimized-feature-generation-for-tabular-data-via-llms-with-decis/)

**AgentML proposal.** Add a candidate format recording typed operations, input columns, units and availability at prediction time. Reuse Studio transform actions and evaluate candidates against a fixed model baseline. This depends on KR-09 for split and fit artifacts. Fit rule discovery and transformations inside the training partition.

**Acceptance.** Plant a post-outcome feature and a valid ratio. Reject the leaked input and invalid units, handle zero denominators consistently, and replay an accepted transformation from its recorded action specification. Validation decides candidate selection and the sealed test split supplies the final comparison. Include per-dataset deltas and candidate counts.

## KR-04 Mixed-type synthesis and coverage

**Paper.** Chaejeong Lee, Jayoung Kim and Noseong Park, *CoDi: Co-evolving Contrastive Diffusion Models for Mixed-type Tabular Synthesis*, ICML 2023. Separate categorical and continuous diffusion models condition on each other. Table 2 reports average coverage of 0.6931 for CoDi and 0.5771 for STaSy on the study data. This nearest-neighborhood diversity metric is part of an evaluation with 11 real datasets and eight baselines. The paper flags the main model's dependence on mixed types. Coverage supplies one diversity statistic. Release of synthetic data requires its own evidence. [ICML proceedings](https://proceedings.mlr.press/v202/lee23i.html) · [Full paper, section 4 and Limitations](https://proceedings.mlr.press/v202/lee23i/lee23i.pdf)

**AgentML proposal.** Create a generator-independent benchmark before selecting a generator. Fit providers on real training rows. Measure categorical support, numeric quantiles, mixed-type dependence, domain gates, train-on-synthetic/test-on-real utility, and runtime. Use a bootstrap and an independent-column sampler as comparison providers. Save each generated output as its own DataLake version with the source split, generator, seed and code version.

**Acceptance.** A shuffled-column control should preserve marginal histograms while failing a planted cross-column rule. A memorizing provider should trigger duplicate and near-copy screening. Use an untouched real holdout under the same evaluator for all providers, including a train-on-real baseline. A similarity screen supplies audit evidence without a formal privacy guarantee.

## KR-05 Synthesis with incomplete training data

**Paper.** Jungkyu Kim, Taeyoung Park and Kibok Lee, *AugMask: Training Diffusion Models on Incomplete Tabular Data via Stochastic Augmentation and Masking*, ICML 2026. AugMask supplies stochastic fills as model inputs and computes its denoising loss only on originally observed values. The authors report that adapted diffusion backbones can match or outperform specialized missing-aware baselines on sample fidelity and downstream utility. The experiments vary missingness on six tabular datasets under MCAR and MAR. Applications with plausible MNAR need their own evaluation. [ICML proceedings](https://proceedings.mlr.press/v306/kim26bh.html) · [Full-text methods and experiments](https://arxiv.org/html/2606.03347v1) · [Author implementation and reproduction settings](https://github.com/normal-kim/AugMask)

**AgentML proposal.** Preserve a source observation mask alongside every input version and distinguish observed, explicitly imputed and synthetic values in metadata. Prototype observed-only supervision in a generator adapter after KR-01's masks and KR-04's evaluation exist.

**Acceptance.** Instrument the objective to verify that supervision excludes every originally missing coordinate, even when its input is filled. On seeded MCAR/MAR fixtures, compare mean/mode and stochastic filler crossed with all-entry and observed-only loss, using the same splits and backbone. Record the number of stochastic fills because the released code defaults to five and the paper used one. Record failures at high missing fractions or when columns have no support.

## KR-06 Few-label learning from unlabeled tables

**Paper.** Jaehyun Nam, Jihoon Tack, Kyungmin Lee, Hankook Lee and Jinwoo Shin, *STUNT: Few-shot Tabular Learning with Self-generated Tasks from Unlabeled Tables*, ICLR 2023. STUNT generates labels from clusters over selected input columns and uses these tasks for meta-learning and pseudo-validation. On eight OpenML-CC18 benchmarks, Table 1 reports mean test accuracy of 63.88% versus 59.89% for the strongest compared baseline at one label per class, and 74.77% versus 72.19% at five labels per class. The setup assumes abundant unlabeled rows. [ICLR paper and results](https://arxiv.org/html/2303.00918) · [KAIST institutional record](https://pure.kaist.ac.kr/en/publications/stunt-few-shot-tabular-learning-with-self-generated-tasks-from-un/)

**AgentML proposal.** Add a label-availability diagnostic alongside class imbalance reporting. Include seeded 1-, 5-, and 10-label-per-class tracks in a scarce-label trainer benchmark. Start with a supervised baseline, then test an optional semi-supervised adapter. Log the labeled training rows and the unlabeled fitting pool separately.

**Acceptance.** Check for class support at each label budget and keep holdout rows outside all fitting and pseudo-validation pools. Surface an unsupported training request if no labels are available. Compare repeated holdout accuracy, macro-F1 and variability over seeds before claiming scarce-label gains.

## KR-07 Diversity of feature proposals

**Paper.** Sungwon Han, Sungkyu Park and Seungeon Lee, *Tabular Feature Discovery With Reasoning Type Exploration* (REFeat), 2025 arXiv preprint. A bandit chooses among six prompting strategies using validation reward. Table 2 reports a mean relative gain of 5.42% and median gain of 0.85% over original features for adaptive selection with XGBoost, compared with 4.73% and 0.53% for uniform selection. The experiments use 59 OpenML datasets spanning classification and regression. Section 7 notes the need for multiple LLM interactions and leaves unseen-domain generalization open. [Author preprint, sections 3, 4 and 7](https://arxiv.org/html/2506.20357v1)

**AgentML proposal.** Extend KR-03 after its fixed proposal baseline exists. Compare candidate categories such as time-window summaries, safe ratios and domain aggregates under the same validation budget. Save the proposal rationale, accepted operator and scores as metadata.

**Acceptance.** Hold seeds, model, candidate count and evaluation budget constant across fixed, uniform and adaptive policies. Deduplicate equivalent rules and reject candidates that reference held-out values or future timestamps. Report paired mean and median utility changes, performance distribution, cost and rejected candidates.

## KR-08 Rare-category and tail fidelity

**Paper.** Jihyun Yun and Seoung Bum Kim, *Consistency-driven Diffusion for Robust Tabular Data Synthesis* (TabCL), Journal of the Korean Institute of Industrial Engineers, 2025. The method combines latent diffusion, contrastive learning and consistency regularization. In Table 7, XGBoost trained on TabCL-generated Adult data achieved AUC 0.911 on the real test data, versus 0.927 with real training data. On Beijing, the corresponding RMSE values were 0.531 and 0.423. The table reports five-run means on four classification and two regression datasets. These results motivate per-dataset utility reporting alongside the paper's distribution comparisons. [Journal article](https://doi.org/10.7232/JKIIE.2025.51.6.439) · [Full paper, Table 7](https://www.jkiie.org/xml/48131/48131.pdf#page=13)

**AgentML proposal.** Extend KR-04's benchmark to show rare-level coverage, extreme quantiles and metric slices by support. Check invalid values against the parent schema and domain gates. Keep distribution fidelity and release evidence in the run manifest.

**Acceptance.** Use a control that drops a valid rare level and clips an important continuous tail. The report must surface both differences despite stable aggregate metrics. Record slice counts and compare with a real-trained model. For sensitive slices with insufficient support, mark estimates unavailable and avoid displaying rare examples.

## KR-09 Budgeted training experiments

**Paper.** Jaehyun Nam, Jinsung Yoon, Jiefeng Chen, Jinwoo Shin, Sercan Ö. Arık and Tomas Pfister, *MLE-STAR: Machine Learning Engineering Agent via Search and Targeted Refinement*, NeurIPS 2025, with Google Cloud and KAIST affiliations. The method retrieves candidates, refines individual pipeline components and evaluates ensembles. Using Gemini 2.0 Flash, Table 1 reports a 43.9% any-medal rate for MLE-STAR and 25.8% for AIDE on MLE-bench Lite. The 63.6% MLE-STAR result uses Gemini 2.5 Pro. Table 4 reports 43.9% for both simple averaging and the proposed ensemble in the Gemini 2.0 Flash ablation. Kaggle competition outcomes measure benchmark task performance. Deployment and domain rule adherence require dedicated tests. [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2025/file/a9619dd0f0d54a5cf7734add1dc38cd1-Paper-Conference.pdf) · [Full text, Tables 1 and 4](https://arxiv.org/html/2506.15692)

**AgentML proposal.** Build a deterministic tabular runner with package-pinned baseline estimators. Record the dataset digest, partitions, seed, fit scope, metric and trained artifact. Run experiments that change one typed pipeline component within a fixed trial/runtime budget. Store the run manifest alongside DataLake lineage and let `/verify` inspect actual partition membership and fitting evidence when present.

**Acceptance.** On fixed classification/regression and entity/temporal fixtures, replay the recorded run and compare split membership and metrics. Reject forged fit scope, cross-fold entity overlap and out-of-order temporal splits. Keep claims unverifiable when the required evidence is missing. Log per-stage differences and establish a simple fixed baseline before evaluating agent selection or ensembles.

## Implementation order

1. Save the source observation mask, partition memberships and train-only fitting evidence (KR-01, KR-02, KR-09).
2. Measure simple imputation and training baselines. Test bounded planning and typed feature proposals independently against their own baselines (KR-01, KR-02, KR-03, KR-09).
3. Add generator-independent evaluation, then evaluate candidate providers for mixed types, missingness, and tail coverage (KR-04, KR-05, KR-08).
4. Evaluate scarce-label learning and adaptive feature search after the standard baselines and fixed-budget comparisons are available (KR-06, KR-07).

Retain the data version, seeds, split manifest, metric specification, per-slice sample counts and comparable baseline for each experiment. Real-world claims about AgentML Studio require results from the proposed local checks and domain-specific evaluations.
