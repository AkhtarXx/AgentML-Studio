# L04 - Academic studies on data leakage, ML pitfalls and data-quality validation (2015-2026)
Collected: 2026-11-26/27 · Agent: L04-academic-leakage · Sources opened: ~22 (full text: Kapoor arXiv PDF, Rosenblatt Nat Commun via EuropePMC, Roberts arXiv PDF, EEG-leakage Frontiers; abstract-level via OpenAlex/arXiv for the rest) · Searches run: ~30
STATUS: DRAFT 2 (21 findings). Research stopped here for budget; the Not-found list is what remains. No rate limit was hit this session after resume.

## Top takeaways (ranked by impact on our project)
- Leakage severity is NOT uniform. Controlled studies (Rosenblatt 2024; Sharma 2026 preprint) show label-dependent steps (feature selection or target encoding before split) and duplicated subjects/rows inflate hugely, while global scaling/imputation and site correction are near zero. Our gates should carry severity tiers instead of one "leakage" flag.
- Group/subject leakage is the largest measured inflator in practice: EEG subject-vs-segment split 99.8% vs 53.0% accuracy (chance); 20% duplicated subjects inflates r by up to 0.14. A deterministic "same entity in train and test" check (patient_id, customer_id, device) is the highest-value gate.
- Most leakage cannot be seen by reading the report/paper; Kapoor & Narayanan found none of the civil-war errors detectable from text, but all detectable with a structured info sheet. That supports our "machine-checkable contract" design, but means /verify must demand the split procedure as structured fields, not prose.
- Public/"Frankenstein" and source-confounded datasets (Roberts 2021) cause leakage upstream of any split: duplicates across merged sources and class-correlated acquisition source. Gates: cross-source duplicate hashing, and a "can the label be predicted from metadata columns alone" probe.
- Temporal leakage is quantified: pre-split windowing gave up to 20.5% RMSE gain under 10-fold CV, under 5% with 2/3-way chronological splits (arXiv 2512.06932, abstract-level). New 2025-26 work extends it to time-series foundation models and LLM backtests (pretraining overlap), which a table-level harness cannot see; document as out of scope.
- 2025-26 detection tools (Datalog static slicing + structured LLM prompts: +22%/+15% F1 over prior SOTA; active-learning code classifiers F2 0.72) work on CODE, not data. Our harness checks data and agent reports; a code-slice leakage check on agent-written pipelines is a plausible new gate.
- Base rates are high: 17 fields/329 papers (Kapoor), 54/61 high risk of bias (Roberts), all 232 COVID models high/unclear risk (Wynants), 27% of 63 EEG papers avoided subject leakage. Soften any README claim implying leakage is rare or that one checklist catches it.
- Error-detection research (Raha/Baran: ~20 labeled tuples; LLM-induced decision trees +16.1% F1) is about cell-level errors; our domain gates target semantic traps. No need to chase these; do not claim parity.
- Evidence caveat: several severity claims rest on single-author preprints or abstract-level reads (marked below).

## Findings

### F1 - Leakage affects 17 fields / 329 papers; 8-type taxonomy; info sheets would have caught every civil-war error
- Year / type: 2023 Patterns (arXiv 2022), survey + reproducibility study
- Source: Kapoor & Narayanan, "Leakage and the reproducibility crisis in ML-based science", arXiv:2207.07048 (PDF read) / Patterns doi:10.1016/j.patter.2023.100804.   Verified: yes (arXiv text; Patterns page returned 403)
- Evidence: Survey of 20 papers across 17 fields collectively affecting 329 papers; taxonomy of 8 leakage types (incl. no test set, preprocessing on train+test, feature selection on train+test, duplicates, illegitimate features, temporal leakage, non-independence, sampling bias). Civil-war case: 124 papers found, 12 had train/test split plus full code+data; errors in 4 of 12, exactly the 4 claiming complex ML beats logistic regression. After correction ML no better than LR except Wang (2019), AUC gap 0.14 -> 0.01. 9 of 12 had no significance tests/uncertainty. Authors state none of these errors could be caught by reading the papers.
- Pain point / failure mode: Leakage invisible in prose; reviewers cannot see it; headline "ML >> LR" claims vanish.
- Implication for our harness: Make /verify require a structured split-procedure declaration (split unit, fit-on-train-only transforms, feature provenance). Use the 8-type taxonomy as the leakage finding vocabulary. Add "ML vs simple-baseline" check: require a baseline comparison and a CI.

### F2 - Feature selection and repeated subjects drastically inflate; site correction barely
- Year / type: 2024 paper (Nat Commun)
- Source: Rosenblatt et al., "Data leakage inflates prediction performance in connectome-based machine learning models", PMC10901797 via EuropePMC full text.   Verified: yes
- Evidence: Five leakage forms, four datasets, three phenotypes (HCPD focus; 100 iterations of 5-fold CV). Leaky feature selection: age dr=0.03, matrix reasoning dr=0.17, attention problems dr=0.47 (r from 0.01 chance-level to 0.48). Leaky site correction dr in [-0.01,0]; leaky covariate regression sometimes decreased performance. Duplicated subjects (5/10/20%) inflated performance, up to dr=0.14 at 20%. Family leakage small in some cases. Weak-baseline tasks and small datasets suffer most. Also notes a retracted suicide-ideation prediction paper (254 citations) had no predictive power once feature-selection leakage was removed.
- Pain point / failure mode: Leakage turns null results into publishable ones precisely where signal is weakest.
- Implication for our harness: Severity-tier the leakage gate (feature-selection-on-all-data and duplicate-entity = critical; scaling/site-correction = info). Flag more strongly when baseline performance is near chance and n is small. Cheap deterministic check: duplicate-row/entity rate across split.

### F3 - Subject-level vs segment-level split: 99.8% -> 53.0% accuracy (chance)
- Year / type: 2024 paper
- Source: "Data leakage in deep learning studies of translational EEG", Frontiers in Neuroscience, doi:10.3389/fnins.2024.1373515.   Verified: yes (page text read; last ~36k chars of page unread)
- Evidence: Alzheimer's vs SCI, 49+49 subjects, 2 s segments: segment-holdout 99.8% (CI 99.1-100) vs subject-holdout 53.0% (43.1-64.8), ~47 point gap, subject-based not distinguishable from chance. Seizure task (14 patients): 79.1% vs 65.1%. Of 63 reviewed papers only 17 (27%) clearly avoided subject leakage (~39 used segment splits is the fetch tool's own tally, not the paper's statement). Only two datasets, untuned architectures.
- Pain point / failure mode: Repeated-measures rows treated as independent.
- Implication for our harness: Gate: when an entity-id-like column (patient_id, customer_id, user_id, device) exists and rows-per-entity > 1, require split-by-entity; compute id overlap between train/test and fail on any. Healthcare and HR lanes especially.

### F4 - COVID imaging ML: none of 61-62 models clinically usable; source confounding, paediatric controls, Frankenstein datasets
- Year / type: 2021 Nature Machine Intelligence (arXiv Aug 2020), systematic review
- Source: Roberts et al., "Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans", arXiv:2008.06388 (PDF read); doi:10.1038/s42256-021-00307-0.   Verified: yes
- Evidence: 2,212 studies found, 415 after screening, 61 (arXiv text; published abstract says 62) after quality screening; "none of the models identified are of potential clinical use". PROBAST: 54/61 high risk in at least one domain; 45/61 high risk for participants; 16/61 used the Kermany paediatric pneumonia set (ages 1-5) as controls, so models may be detecting child vs adult. Cited Maguolo et al.: excluding the lung region, dataset source identifiable at AUC 0.92-0.9997 while COVID "diagnosed" at AUC 0.68. Frankenstein datasets: a combined dataset included a component that already contained another component, so train/test overlapped unknowingly. Papers often did not describe patient-level splits.
- Pain point / failure mode: Upstream dataset-construction leakage, confounded acquisition source, duplicates across merged repositories.
- Implication for our harness: New gates: (a) cross-source duplicate detection when several files/sources are merged; (b) "metadata-only predictability" probe (train on source/site/age columns alone; if it predicts the label well, flag confounding); (c) demographic-mismatch check between label classes.

### F5 - Wynants BMJ living review: all 232 COVID prediction models high/unclear risk of bias
- Year / type: 2020 BMJ, living systematic review
- Source: Wynants et al., "Prediction models for diagnosis and prognosis of covid-19: systematic review and critical appraisal", doi:10.1136/bmj.m1328 (abstract via OpenAlex; BMJ page timed out).   Verified: partial (abstract only)
- Evidence: 37,421 titles screened; 169 studies, 232 models; C-index of strongest validation ranged 0.71-0.99 (general population), 0.65 to >0.99 (diagnostic), 0.54-0.99 (prognostic); all models rated high or unclear risk of bias (PROBAST). Abstract text returned was truncated, so the full list of reasons is not read.
- Pain point / failure mode: Implausibly high c-indices coexist with biased cohorts.
- Implication for our harness: A "too good to be true" gate (AUC/C-index > ~0.95 on a clinical/hr/banking target triggers mandatory leakage and selection-bias review) is plausible. Heuristic, not proof.

### F6 - Pre-split windowing in time series: up to 20.5% RMSE gain under 10-fold CV
- Year / type: 2025 arXiv paper
- Source: "Hidden Leaks in Time Series Forecasting: How Data Leakage Affects LSTM Evaluation Across Configurations and Validation Strategies", arXiv:2512.06932.   Verified: partial (abstract only)
- Evidence: Input-output sequences built before partitioning; RMSE Gain up to 20.5% at extended lag steps in 10-fold CV; typically under 5% for 2-way/3-way splits; smaller input windows and longer lags raise sensitivity.
- Pain point / failure mode: Windows constructed before split; random k-fold on sequences.
- Implication for our harness: timeseries gate: block random/k-fold CV on time-indexed data; require chronological split with windows built after the split. Moderate effect with proper splits, so "warn" for overlapping windows, "fail" for random shuffle.

### F7 - Severity-aware benchmark: target encoding +2.42pp AUC, feature selection +1.93pp, duplicates +1.52pp; scaling/imputation ~0
- Year / type: 2026 arXiv preprint, single author
- Source: Sharma, "Not All Data Leakage Is Equal: A Controlled Benchmark of Evaluation Inflation in Tabular Classification", arXiv:2611.18598 (abstract page).   Verified: partial (abstract only; not peer reviewed)
- Evidence: 6 public datasets + 2 synthetic, 3 model families, 5 repeated splits, 600 paired comparisons; average ROC-AUC inflation (cluster-bootstrap 95% CI): target encoding +2.42pp (0.62-4.89), supervised feature selection +1.93pp (0.63-3.39), duplicates +1.52pp (0.40-2.80); global standardization and median imputation near zero in iid settings. Target-encoding leakage grows sharply with sparse categories.
- Pain point / failure mode: Treating every pre-split transform as equally dangerous.
- Implication for our harness: Supports tiering; counterweight to claims that every preprocessing-before-split is serious. Averages on iid tabular data; small-n and sparse-category cases are worse (F2). Cite as preprint.

### F8 - Static analysis of 100,000+ public notebooks: leakage "pervasive"
- Year / type: 2022 paper (ASE)
- Source: Yang, Brower-Sinning, Lewis, Kaestner, "Data Leakage in Notebooks: Static Detection and Better Processes", doi:10.1145/3551349.3556918 (abstract via OpenAlex).   Verified: partial (abstract only; author list from memory, not checked; prevalence percentage not read)
- Evidence: Static analysis detects common forms of leakage; leakage found pervasive among over 100,000 analyzed public notebooks. Exact prevalence UNVERIFIED.
- Pain point / failure mode: Leakage introduced by routine poor practice in notebooks.
- Implication for our harness: Rule-based code gates are cheap; a leakage lint on agent-generated pipelines is feasible (fit before split, overlap, repeated test-set reuse).

### F9 - 2026: static slicing + structured LLM prompts beat end-to-end prompting for leakage detection
- Year / type: 2026 paper (ACM, doi:10.1145/3808199)
- Source: "Improving Data Leakage Detection in Machine Learning Notebooks through Static Slicing and Structured LLM Prompts".   Verified: partial (abstract via OpenAlex; ACM page 403)
- Evidence: Datalog slices per train/eval pair plus structured step-by-step prompts; F1 +22% for preprocessing leakage and +15% for overlap leakage over previous state of the art on a curated Kaggle/GitHub notebook benchmark; slicing substantially beats end-to-end prompting. Absolute F1 UNVERIFIED.
- Pain point / failure mode: Static rules miss open-coded manipulations; raw LLM review is unreliable.
- Implication for our harness: If we use an LLM to review agent code, give it a program slice, not the notebook. Deterministic slice first, LLM only for reasoning.

### F10 - Low-shot leakage classifiers on code: active learning F2 0.72, annotations 1,523 -> 698
- Year / type: 2025 paper (PeerJ CS)
- Source: "Data leakage detection in machine learning code: transfer learning, active learning, or low-shot prompting?", doi:10.7717/peerj-cs.2730 (abstract).   Verified: partial
- Evidence: Active learning achieved F-2 0.72 and cut needed annotated samples from 1,523 to 698; abstract says it outperformed transfer learning and low-shot prompting.
- Pain point / failure mode: Few labelled leakage examples.
- Implication for our harness: Prompting alone is a weak leakage detector; absolute performance modest. Prefer deterministic rules plus slicing.

### F11 - Pitfall catalogues: Lones guide (5 pipeline stages) and security-ML study (30 papers)
- Year / type: Lones 2021 arXiv, v5 Aug 2024, Patterns 2024; Arp et al. 2024 ACM
- Source: Lones, "Avoiding common machine learning pitfalls", arXiv:2108.02497, doi:10.1016/j.patter.2024.101046; "Pitfalls in Machine Learning for Computer Security", doi:10.1145/3643456.   Verified: partial (abstract level)
- Evidence: Lones covers before model building, building, evaluating, comparing, reporting. The security paper studied 30 top-tier security papers, found pitfalls widespread and showed experimentally that individual pitfalls produce unrealistic performance (specific numbers UNVERIFIED).
- Pain point / failure mode: Checklists exist but are manual.
- Implication for our harness: Our machine-checkable gates are the automation of these lists; borrow pitfall names as gate IDs.

### F12 - Time-series foundation models: sample overlap and correlated-series temporal overlap
- Year / type: 2025 arXiv
- Source: "Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges", arXiv:2510.13654.   Verified: partial (abstract only; no numbers there)
- Evidence: Two leakage kinds: train-test sample overlap when datasets are reused, and temporal overlap of correlated series across splits; warns of overly optimistic estimates.
- Pain point / failure mode: Cross-series leakage; unverifiable pretraining corpora.
- Implication for our harness: In timeseries lane, check cross-series split (series A in train correlated with series B in test over the same dates). Pretraining-corpus leakage cannot be checked from a table; doc caveat only.

### F13 - LLM backtests: naive pre/post-cutoff contamination check is uninformative
- Year / type: 2026 arXiv
- Source: "Temporal Leakage in LLM Backtesting: Measurement, Validation, and Adjusted Scores", arXiv:2608.02985.   Verified: partial (abstract only)
- Evidence: Four flagship models fail the naive check on questions resolved after their cutoffs (recency artefact); proves passive backtests cannot separate leakage from skill; proposes known-cutoff boundary test and matched clean control. No effect magnitudes in the abstract.
- Pain point / failure mode: LLM-generated forecasts/labels look skilful through memorization.
- Implication for our harness: Doc caveat: an LLM agent's "backtest accuracy" on historical data is not evidence of skill.

### F14 - Temporal CV scheme changes model rankings (anomaly detection)
- Year / type: 2025 arXiv
- Source: "Temporal cross-validation impacts multivariate time series subsequence anomaly detection evaluation", arXiv:2506.12183.   Verified: partial (abstract only)
- Evidence: Walk-forward vs sliding window compared on AUC-PR; sliding window gives higher median AUC-PR and lower variance; random forest stable, others vary; model ranking can shift. No numbers in abstract.
- Pain point / failure mode: Benchmark conclusions depend on validation scheme.
- Implication for our harness: Record the CV scheme in the verifiable report; do not compare models across different schemes.

### F15 - Data smells: 14 recurring smells across 25 public datasets
- Year / type: 2022 paper (CAIN)
- Source: "Data smells in public datasets", doi:10.1145/3522664.3528621 (abstract).   Verified: partial
- Evidence: Analysed 25 public datasets and identified 14 data smells (code-smell analogy; early signs of technical debt).
- Pain point / failure mode: Recurring quality issues in popular public data.
- Implication for our harness: A ready-made smell list for deterministic profiling checks; diff against our existing gates for gaps.

### F16 - LLM data cleaning 2025: Cocoon and AutoDCWorkflow
- Year / type: 2025 papers
- Source: "Data Cleaning Using Large Language Models" (Cocoon), ICDEW 2025, doi:10.1109/icdew67478.2025.00008; "AutoDCWorkflow", EMNLP Findings 2025, doi:10.18653/v1/2025.findings-emnlp.410 (abstracts).   Verified: partial
- Evidence: Cocoon combines statistical detection with LLM semantic understanding and decomposes cleaning because one-step cleaning is too complex for current LLMs; claims to beat state-of-the-art systems (numbers UNVERIFIED). AutoDCWorkflow generates OpenRefine operations; benchmark of 142 purposes over 96 tables; judges purpose answer, value match and workflow similarity; open models (Llama 3.1, Mistral, Gemma 2) improve quality over baseline.
- Pain point / failure mode: One-shot LLM cleaning unreliable; need logged operations.
- Implication for our harness: Decomposed, operation-logged cleaning matches our guarded actions. The "purpose answer" metric (does the cleaned table give the right answer) is a good test design for studio.

### F17 - Error detection/correction research: Raha, Baran, LLM-induced trees
- Year / type: 2019 SIGMOD, 2020 PVLDB, 2025 arXiv
- Source: Raha doi:10.1145/3299869.3324956; Baran doi:10.14778/3407790.3407801; TreeED/ForestED arXiv:2512.07246.   Verified: partial (abstracts)
- Evidence: Raha and Baran beat prior systems using no more than ~20 labeled tuples per dataset; TreeED/ForestED report average F1 +16.1% over the best baseline (baselines and datasets not stated on the abstract page).
- Pain point / failure mode: Hand-set rules and thresholds for every new dataset.
- Implication for our harness: Cell-level semi-supervised tools are not our niche. Cite as prior art; do not claim parity.

### F18 - Surveys: data-centric AI (Zha et al. 2025; Whang et al. 2023)
- Year / type: surveys
- Source: Zha et al., "Data-centric Artificial Intelligence: A Survey", doi:10.1145/3711118; Whang et al., "Data collection and quality challenges in deep learning: a data-centric AI perspective", doi:10.1007/s00778-022-00775-9.   Verified: partial (Zha abstract read; Whang abstract not returned)
- Evidence: Zha organises three goals: training data development, inference data development, data maintenance; tabulates benchmarks. Whang content UNVERIFIED beyond title.
- Implication for our harness: Taxonomy for roadmap labelling only.

### F19 - Hidden technical debt: data dependencies, hidden feedback loops, undeclared consumers
- Year / type: 2015 paper (NeurIPS)
- Source: Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015, abstract page proceedings.neurips.cc/.../86df7dcfd896fcaf2674f757a2463eba-Abstract.html.   Verified: partial (abstract only; full text download stalled)
- Evidence: Real-world ML systems often carry "massive ongoing maintenance costs"; risk factors named: boundary erosion, entanglement, hidden feedback loops, undeclared consumers, data dependencies, configuration issues, changes in the external world, system-level anti-patterns. No quantitative effect sizes (position paper).
- Pain point / failure mode: Silent upstream data changes and feedback loops.
- Implication for our harness: Supports drift/PSI gates and "unchanged-schema, changed-meaning" warnings; position paper, so cite for framing only, not for numbers.

### F20 - Deequ/VLDB 2018: declarative "unit tests for data", incremental metrics, constraint suggestion, anomaly detection
- Year / type: 2018 paper (PVLDB)
- Source: Schelter, Lange, Schmidt, Celikel, Biessmann, Grafberger, "Automating Large-Scale Data Quality Verification", PVLDB 11(12) p1781 (PDF read locally).   Verified: yes
- Evidence: Declarative API combining standard constraints with user-defined code ("unit tests" for data) compiled to Spark aggregation queries; incremental validation on growing datasets; ML used for constraint suggestion, column "predictability" estimation and anomaly detection on historic data-quality time series; evaluated on datasets up to ~120 million records. Learnings section: a shared data-quality library gives teams a common vocabulary and lets producers reuse consumers' checks. It validates data shape and statistics, not domain semantics.
- Pain point / failure mode: Teams re-implement ad-hoc validation; no schema in schema-on-read lakes.
- Implication for our harness: Our gates are the domain-semantic layer above this; the "producer adopts consumer's checks" insight suggests exporting our gates as a reusable contract. Earlier lane already covered Deequ's NeurIPS-workshop paper; this adds the VLDB system details.

### F21 - Genomics pitfalls: data structure biases evaluation (abstract-level only)
- Year / type: 2022 review (Nature Reviews Genetics)
- Source: Whalen, Schreiber, Noble, Pollard, "Navigating the pitfalls of applying machine learning in genomics", doi:10.1038/s41576-021-00434-9 (abstract via Europe PMC record; not open access via DOI).   Verified: partial (abstract only; author list from memory, unchecked)
- Evidence: Abstract says the statistical assumptions of ML models and evaluations often do not hold for biological systems and that data structure can bias performance estimates; no numbers read. A free copy exists via escholarship.org (not opened).
- Implication for our harness: Same family as F2/F3 (non-independent samples; homologous sequences). No action beyond supporting entity/group-overlap gates.

## Contradictions & caveats
- Rosenblatt 2024 and Sharma 2026 both find some textbook leakage (global scaling, imputation, site correction) has near-zero effect; Kapoor treats all as errors. Both can be right: always incorrect, not always consequential.
- Roberts: 61 included papers in arXiv text vs 62 in the published abstract.
- Effect sizes depend on baseline signal and n (Rosenblatt): weak-signal tasks are inflated most.
- Sharma 2026 is a single-author preprint, abstract only. Hidden-Leaks LSTM numbers abstract-only.
- EEG paper uses two datasets and untuned models; the ~47 point gap is an upper-end illustration.
- Wynants/Roberts reviews cover a pandemic-era rush; base rates may overstate normal practice.

## Gaps vs our project
- Academics show group/entity overlap, source confounding and cross-source duplicates dominate; check our code for entity-overlap and metadata-predictability gates (not verified here).
- No code-slice leakage check for agent-written pipelines (F8-F10).
- Severity tiering absent in leakage findings (F2, F7).
- Nobody asked for: generic cell-level error-detection parity (F17).

## Not found / could not verify (this draft)
- Not opened: Sculley 2015 full text (abstract only), Polyzotis SIGMOD 2018, Whalen 2022 full text (Nature redirect), Breck 2019 text, adversarial-validation primary source (only a 2022 credit-scoring paper title found), Bergmeir abstract, Yang prevalence percentages, Arp effect sizes. Sambasivan and Northcutt were covered by an earlier lane and not re-opened.
