# Feature Engineering Correctness, Point-in-Time Data & Training-Serving Consistency: Fact-Based Research Report for AgentML Studio

**Research agent scope:** FE correctness & the feature-store / point-in-time literature
**Date:** 2026-12-11

---

## Methodology

- **18 web searches** executed across all 8 assigned scope areas; **10 pages fetched and read directly** (Feast docs, Tecton docs, FastML part II, Max Halford, Chip Huyen, hibug.me churn case study, Basant Bhattarai fraud case study, Hopsworks pytest methodology, arXiv 2508.13932, arXiv 2503.14434). These are tagged **[VERIFIED]**.
- All other evidence is verbatim text returned by search-engine page rendering of primary sources; tagged **[SNIPPET]**. Quotes are ≤25 words. Where an author name could not be seen in retrieved excerpts, it is explicitly flagged rather than guessed.
- CAAFE was excluded per instructions (covered by another agent). No paper, number, or URL was invented; anything not directly evidenced is marked UNVERIFIED.

---

## Findings

### A. Feature stores, point-in-time correctness, and documented PIT-join failures

---

**F1 — Uber Michelangelo: origin of the feature store and of "same code path" consistency (2017)**
- **Year:** 2017 (blog); 2017 (companion PMLR paper)
- **Source:** Jeremy Hermann & Mike Del Balso, Uber Engineering Blog, Sept 5, 2017; companion paper: Li Erran Li, Eric Chen, Jeremy Hermann, Pusheng Zhang, Luming Wang, "Scaling Machine Learning as a Service," PMLR v67. **[SNIPPET]**
- **URL:** https://www.uber.com/us/en/blog/michelangelo-machine-learning-platform/ ; https://proceedings.mlr.press/v67/li17a.html
- **Evidence:** "Finding good features is often the hardest part of machine learning"; "At the moment, we have approximately 10,000 features in Feature Store"; the DSL's "same expressions are applied at training time and prediction time."
- **Pain point:** No standard, reproducible pipelines for training/prediction data; features computed twice (offline HDFS/Spark vs online Cassandra) drift apart.
- **Implication for AgentML Studio:** The founding industry document frames AgentML's exact thesis — features defined once and replayed identically at train/predict time. The differentiator left open by Michelangelo is *verified* (not just intended) consistency.

---

**F2 — Michelangelo Palette: training-serving skew called "extremely hard to debug"; PIT joins named as the core operation (2018–2019)**
- **Year:** 2018 (blog), 2019 (InfoQ/QCon talk + Feature Store Summit)
- **Source:** Uber Engineering, "Scaling Machine Learning at Uber with Michelangelo" (Nov 2, 2018); InfoQ, "Michelangelo Palette: A Feature Engineering Platform at Uber" (May 2019). **[SNIPPET]**
- **URL:** https://www.uber.com/us/en/blog/scaling-michelangelo/ ; https://www.infoq.com/presentations/michelangelo-palette-uber/
- **Evidence:** "training/serving skew, which is extremely hard to debug in our experience and should be avoided"; "you want to take feature rows and join it, not only using a given key, but also a given point in time."
- **Implication:** AgentML's asof_join + [t−w, t) history features address the same requirement at notebook scale; the auditable-correctness angle is where AgentML can go beyond Uber's 2019 state of practice.

---

**F3 — Feast: point-in-time joins semantics, TTL, and backfill-leak filtering (2019–present)**
- **Year:** 2019 (Google Cloud/GO-JEK launch); docs current 2026
- **Source:** Willem Pienaar (GO-JEK) & Tim Sell, Google Cloud Blog, Jan 18, 2019; Feast docs "Point-in-time joins." **[VERIFIED]** (docs fetched)
- **URL:** https://docs.feast.dev/getting-started/concepts/point-in-time-joins
- **Evidence:** "Feast is able to join features from one or more feature views onto an entity dataframe in a point-in-time correct way"; `filter_by_created_timestamp=True` "is useful to keep backfilled values from leaking into training data."
- **Pain point:** Historical training joins must scan backward per entity-timestamp up to TTL; backfilled/corrected values silently leak into training rows unless a *created* timestamp is also constrained.
- **Implication:** AgentML's `allow_exact_matches=False` matches Feast's strict "value strictly before event" semantics. The open gap AgentML could close: a *second time axis* (created/available timestamp) on versioned lake tables, on by default, so backfills and late corrections can't leak — Feast makes this opt-in.

---

**F4 — Tecton: PIT correctness as a hard requirement; availability-time (`_effective_timestamp`) modeling (2021–present)**
- **Year:** 2021–2026 (docs); Tecton founded 2019 by Uber Michelangelo alumni
- **Source:** Tecton documentation, "Construct Training Data." **[VERIFIED]** (fetched)
- **URL:** https://docs.tecton.ai/docs/reading-feature-data/reading-feature-data-for-training/constructing-training-data
- **Evidence:** "Failing to do so will lead to inflated offline performance metrics that the model will not achieve online"; "The `_effective_timestamp` is the earliest time the feature will be available in the online store for inference."
- **Pain point:** Features computed from batch jobs become available *after* their event time (job start + `data_delay`), so pure event-time ASOF joins are still optimistic.
- **Implication:** AgentML's [t−w, t) windows use event time only. Adding an optional per-source "availability delay"/created-time parameter to the versioned lake + asof_join would replicate Tecton's most subtle correctness feature without the platform.

---

**F5 — Hopsworks & Databricks: mainstream engines lack temporal joins; documented wrong-value example (2023–2024)**
- **Year:** 2024 (Hopsworks SIGMOD paper); 2026 (Databricks docs)
- **Source:** de la Rúa Martínez et al., Jim Dowling, "The Hopsworks Feature Store for Machine Learning," SIGMOD '24 Companion, pp. 135–147; Databricks docs "Point-in-time feature joins." **[SNIPPET]**
- **URL:** https://dl.acm.org/doi/10.1145/3626246.3653389 ; https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series
- **Evidence:** Hopsworks: "many data warehouses and data processing engines, including Spark, do not support temporal joins, which leads to complex, error-prone join queries." Databricks: "the co2 reading of 630 was taken at 8:52, after the observation of the ground truth at 8:50" — "The future data is 'leaking'."
- **Implication:** AgentML's built-in `asof_join` is a genuine differentiator versus hand-written pandas/SQL; the bitemporal extension remains open even in commercial systems.

---

**F6 — Feathr (LinkedIn/Microsoft): PIT join is "the most crucial operation"; 3× pipeline speedups (2023)**
- **Year:** 2023
- **Source:** Camacho-Rodríguez et al., "Optimizing Data Pipelines for Machine Learning in Feature Stores," PVLDB 16(13): 4230–4239. **[SNIPPET]**
- **URL:** https://www.vldb.org/pvldb/vol16/p4230-camacho-rodriguez.pdf
- **Evidence:** "the point-in-time join (also referred to as PIT or ASOF join) stands out as the most crucial operation for generating training datasets"; "failing to do so could result in significant differences in accuracy between training and inference."
- **Implication:** AgentML's SQL-equivalent semantics ([t−w, t)) match Feathr's formal left-PIT-join definition; AgentML could publish its join semantics as a formal spec, which OSS feature stores typically don't.

---

**F7 — Documented PIT-join bug #1 (churn): 0.97 validation AUC → 0.68 in production (2025)**
- **Year:** 2025 (published June 25, 2025)
- **Source:** Ryan Pham, hibug.me engineering case study (Snowflake/pandas/LightGBM stack). **[VERIFIED]** (fetched)
- **URL:** https://www.hibug.me/feature-leakage-point-in-time-joins
- **Evidence:** "A churn model reached 0.97 AUC in validation and 0.68 in production." Root cause: features joined "as of today, not as of the label date" — support tickets opened Mar 10–17 and a Mar 12 downgrade appeared in a Mar 1 prediction row. After switching to `ASOF JOIN` on `computed_at`: validation 0.81, production 0.79.
- **Pain point:** Snapshot-only feature tables joined to historical labels are "syntactically fine"; "Random train/validation splits hide the problem completely."
- **Implication:** The single-feature AUC > 0.9 canary and the leaky-canary-must-be-caught test are cheap, deterministic gates AgentML could add to its ~90 findings — they directly operationalize "too good to be true."

---

**F8 — Documented PIT-join bug #2 (fraud, measured end-to-end): naive join wins validation, loses the future (2026)**
- **Year:** 2026 (published Oct 14, 2026; updated Dec 3, 2026)
- **Source:** Basant Bhattarai, "Validation picked the fraud model that had read the future" (realtime-ml open-source system; 874,446 synthetic payments, fixed seed, 0.80% fraud; Feast + Kafka + LightGBM). **[VERIFIED]** (fetched)
- **URL:** https://basantbhattarai.com.np/writing/realtime-ml-point-in-time-leakage/
- **Evidence:** "The naive join wins validation and loses the future by a wide margin": naive 0.746 validation AUC-PR → 0.363 next two weeks; point-in-time 0.681 → 0.941. "100% of the naive training rows took their customer features from a row stamped after the transaction."
- **Pain point #1 (shared validation leak):** "A validation set built by the same join inherits the same leak… it will vote for it." **Pain point #2 (label maturity):** with chargebacks arriving at median 7-day delay (15% never), training on all rows with labels-known-today gave measured AUC-PR 0.158 and cost 11.8 points of cost saving vs the 14-day-matured default (0.681 → 0.941 true). **Pain point #3:** feature/score PSI never fired on a tactics drift that cost 3–9 recall points (fraud = 0.8% of traffic; max feature PSI 0.05).
- **Implication:** The strongest measured case for two AgentML gates: (1) per-row timestamp audit as a deterministic leakage gate, (2) label-maturity metadata ("label available at") on training rows with configurable maturation windows per domain harness (fraud/credit harnesses especially).

---

**F9 — Formal foundations: bi-temporal semantics, SQL:2011 AS OF, and the correction-leak problem (1996–2023)**
- **Year:** 1996/1999 (Jensen & Snodgrass); SQL:2011; 2023 (practitioner analysis)
- **Source:** Christian S. Jensen & Richard T. Snodgrass, "Semantics of Time-Varying Information" (Univ. of Arizona TR); practitioner analysis by MerceMay (2023). **[SNIPPET]**
- **URL:** https://www2.cs.arizona.edu/~rts/pubs/ISJune96.pdf ; https://mercemay.com/articles/machine-learning/feature-engineering/point-in-time-feature-assembly/
- **Evidence:** "One common case is that of a bitemporal relation, in which facts are associated with exactly one valid time and one transaction time." MerceMay: "a model trained on the table's contents today will use Friday's correction for an event on Wednesday, which is a leak of a day."
- **Implication:** AgentML's versioned data lake is the natural place to carry both `event_time` and `created_time` (and `label_available_time`) as first-class columns, making the strict bitemporal guarantee that vendors describe-but-don't-ship.

### B. Training-serving skew

---

**F10 — Sculley et al.: hidden technical debt — glue code, pipeline jungles, prediction bias (2015)**
- **Year:** 2015
- **Source:** D. Sculley, Gary Holt, Daniel Golovin, et al., "Hidden Technical Debt in Machine Learning Systems," NeurIPS 2015, pp. 2503–2511. **[SNIPPET]**
- **URL:** https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf
- **Evidence:** "a mature system might end up being (at most) 5% machine learning code and (at least) 95% glue code"; "Pipeline jungles often appear in data preparation."
- **Implication:** AgentML's "FE as 30 versioned, individually testable actions" is a direct structural answer to pipeline jungles — the unit of testing becomes the action, not the end-to-end notebook.

---

**F11 — Breck et al., ML Test Score: training-serving skew is "the most important and least implemented" test (2017)**
- **Year:** 2017
- **Source:** Eric Breck, Shanqing Cai, Eric Nielsen, Michael Salib, D. Sculley, "The ML test score: A rubric for ML production readiness and technical debt reduction," IEEE Int'l Conf. on Big Data 2017. **[SNIPPET]**
- **URL:** https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/
- **Evidence:** "Perhaps the most important and least implemented test is the one for training/serving skew (Monitor 3)"; "In a survey of several dozen teams at Google, none of these tests was implemented by more than 80% of teams."
- **Implication:** AgentML can mechanically implement several rubric items as gates (feature code tested, schema invariants, skew detection between split portions) — sell "ML Test Score automation" for the data/feature sections.

---

**F12 — Google's data-validation line: skew taxonomy ("time travel"), the L∞ metric, and a measured 2% win (2017–2020)**
- **Year:** 2017 (SIGMOD tutorial; TFX KDD), 2019 (MLSys), 2020 (TFDV KDD)
- **Source:** (a) Polyzotis, Roy, Whang, Zinkevich, "Data Management Challenges in Production Machine Learning," SIGMOD 2017; (b) Baylor et al., "TFX," KDD 2017; (c) Breck, Zinkevich, Polyzotis, Whang, Roy, "Data Validation for Machine Learning," MLSys 2019. **[SNIPPET]**
- **URL:** https://mlsys.org/Conferences/2019/doc/2019/167.pdf
- **Evidence:** "The deviation between serving and training data (often referred to as training-serving skew) is a major source of problems in production machine learning pipelines." MLSys: "A more interesting mechanism through which feature skew occurs is termed time travel" (querying a non-static DB inflates e.g. click counts at training time). TFX at Google Play: "removing this skew improved the app install rate on the main landing page of the app store by 2%."
- **Implication:** The 2% number is the best evidence that AgentML's skew-oriented gates have measurable ROI; "time travel" gives AgentML a citable name for the failure its [t−w, t) windows prevent.

---

**F13 — OpenMLDB: window-boundary ambiguity as a named root cause of skew; unified execution plan (2023)**
- **Year:** 2023
- **Source:** Hao Zhang, Jun Yang, Cheng Chen, Siqi Wang, Jiashu Li, Mian Lu (Fourth Paradigm), "Principles and Practices of Real-Time Feature Computing Platforms for ML," Communications of the ACM 66(7): 77–78. **[SNIPPET]**
- **URL:** https://cacm.acm.org/research/principles-and-practices-of-real-time-feature-computing-platforms-for-ml/
- **Evidence:** "different interpretations of window boundary (that is, inclusive or exclusive), variations in handling empty values, or diverse operator definitions" cause feature inconsistency and training-serving skew.
- **Implication:** The strongest published argument for AgentML's design choice (single action implementation, window semantics fixed as [t−w, t), `allow_exact_matches=False`); AgentML can cite CACM 66(7) when documenting why its window boundary is exclusive-by-default.

### C. Data snooping / leakage in feature engineering & target encoding

---

**F14 — Kaufman, Rosset & Perlich: the formal treatment — legitimacy, no-time-machine, learn-predict separation (2011/2012)**
- **Year:** 2011 (KDD), 2012 (TKDD)
- **Source:** Shachar Kaufman, Saharon Rosset, Claudia Perlich, "Leakage in data mining: Formulation, detection, and avoidance," ACM TKDD 6(4), Article 15. **[SNIPPET]**
- **URL:** https://dl.acm.org/doi/10.1145/2382577.2382579
- **Evidence:** "Deemed 'one of the top ten data mining mistakes'"; "The prevailing example for this type of leakage is what we call the no-time-machine requirement"; "Updates to database records are usually not time stamped and not stored separately" — and this loss "is often the source of all evil."
- **Implication:** Kaufman et al. is the theoretical foundation of AgentML's temporal-leakage gates; the "legitimacy tag" concept maps exactly to AgentML carrying event-time (and, per F9, created-time) metadata per row.

---

**F15 — Chip Huyen: "Point-in-time correctness means no data leakage"; production-first backfilling (2022)**
- **Year:** 2022 (blog; book *Designing Machine Learning Systems*, O'Reilly, ch. 5 "Data Leakage")
- **Source:** Chip Huyen, "Introduction to streaming for data scientists" (Aug 3, 2022). **[VERIFIED]** (blog fetched)
- **URL:** https://huyenchip.com/2022/08/03/stream-processing-for-data-scientists.html
- **Evidence:** "Point-in-time correctness refers to a system's ability to accurately perform a computation as it would've happened at any time in the past"; "Point-in-time correctness means no data leakage."
- **Implication:** AgentML's replayable training + hash-verified splits implement the "backfill with pinned logic" requirement in notebook form; Huyen's framing is quotable in AgentML docs.

---

**F16 — Target encoding practice: additive smoothing (Halford 2018) and sklearn's cross-fitting + `smooth='auto'` (2018–2024)**
- **Year:** 2018 (Halford); sklearn TargetEncoder since 1.3 (2023)
- **Source:** Max Halford, "Target encoding done the right way" (Oct 13, 2018); scikit-learn `TargetEncoder` documentation & cross-fitting example. **[VERIFIED]** (Halford post fetched)
- **URL:** https://maxhalford.github.io/blog/target-encoding/ ; https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html
- **Evidence:** Halford: "The problem of target encoding has a name: over-fitting"; on the smoothing weight m: "setting it to something like 300 works well in most cases." sklearn: "To prevent overfitting, `TargetEncoder.fit_transform` uses an internal cross fitting scheme"; in the docs' ablation, a model trained without cross-fitting scores **0.858 on train vs 0.634 on test**.
- **Implication:** AgentML's OOF TE "matching sklearn `smooth='auto'`" matches the *de-facto standard semantics* — a gate that checks the TE path used `fit_transform`-equivalent cross-fitting would catch the classic silent bypass.

---

**F17 — Measured TE optimism: naive CV 0.846 vs 0.733 on new rows (+0.113 optimism); smoothing stress tests (2025–2026)**
- **Year:** 2025–2026 (book companion, "Winning Kaggle the Reproducible Way", ch. 9 & 26)
- **Source:** Karpeles companion (interactive chapter workbooks, seeded synthetic experiments: 300 categories × 2–9 rows, logistic regression, 4,000 held-out new rows). **[SNIPPET]**
- **URL:** https://karpeles.com/companions/winning-kaggle-the-reproducible-way/09-target-encoding-without-leakage/reader.html
- **Evidence:** "the naive pipeline reports 0.846 but scores 0.733 on new rows, 0.846 - 0.733 = 0.113 of optimism"; nested/CV-fitted encoders land within 0.003–0.008 of their new-row scores. Ch. 26: "On rare categories (6.7% of new rows) no smoothing scores 0.695 against 0.621 at m = 10" (log loss).
- **Implication:** AgentML's OOF TE should (a) document which boundary it enforces, (b) expose rare-category sub-population metrics in harness reports.

---

**F18 — 2026 leakage-severity benchmarks: TE is the worst mechanism; sparse categories amplify it (2026)**
- **Year:** 2026
- **Source:** Ankit Sharma (IIIT Bangalore), "Not All Data Leakage Is Equal: A Controlled Benchmark of Evaluation Inflation in Tabular Classification," arXiv:2611.18598 — 600 paired comparisons, 8 datasets, cluster-bootstrap CIs. **[SNIPPET]** Also: "Which Leakage Types Matter? A Quantitative Landscape Across 2,047 Benchmark Datasets," arXiv:2604.04199 — *authorship not captured in retrieved excerpts [UNVERIFIED authors]*. **[SNIPPET]**
- **URL:** https://arxiv.org/abs/2611.18598
- **Evidence:** "global target encoding increased ROC-AUC by 2.42 percentage points on average (95% cluster-bootstrap CI 0.62–4.89)"; global supervised feature selection +1.93; duplicate contamination +1.52; global scaling ≈ 0 (−0.01). Stress test: "mean AUC inflation is 5.87 points when categories contain about two observations," falling to 0.61 at ~50 observations.
- **Implication:** Direct evidence for ranking AgentML's gates by expected damage: (1) target-encoding/duplicate gates first, (2) feature-selection-inside-folds gate, (3) scaling/imputation in a low-severity tier. The sparse-category curve justifies a rare-category TE stress gate.

### D. Adversarial validation

---

**F19 — FastML: origin of adversarial validation, with baseline and drift AUCs (2016)**
- **Year:** 2016
- **Source:** Zygmunt Zając, FastML, "Adversarial validation, part one" (May 23, 2016) & "part two" (June 8, 2016). **[VERIFIED]** (part two fetched)
- **URL:** https://fastml.com/adversarial-validation-part-one/ ; https://fastml.com/adversarial-validation-part-two/
- **Evidence:** Santander (in-distribution): LR/RF AUC ≈ 49.82–50.05%. Numerai (drifted): "instead of 0.5, we get 0.87 AUC, meaning that the model is able to classify the examples pretty well." Selecting the 5,000 most test-like training rows as validation made validation track the private leaderboard.
- **Implication:** AgentML can productize this as a deterministic harness finding: adversarial-AUROC per split (flag ≥ ~0.8), plus the drift-feature ranking MaLTA formalized.

---

**F20 — Uber MaLTA: adversarial validation as a production concept-drift tool, with measured gains (2020)**
- **Year:** 2020
- **Source:** Pan et al. (Uber), "Adversarial Validation Approach to Concept Drift Problem in User Targeting Automation Systems at Uber," arXiv:2004.03045. **[SNIPPET]**
- **URL:** https://arxiv.org/abs/2004.03045
- **Evidence:** "The adversarial classifier built with Training and Test1 dataset has a perfect (100%) AUC score, which indicates that concept drift problem exists across different time snapshots." Their automated feature-selection variant "achieves 3.9% increase in average test AUC scores (closing gap by 6.3%) over the baseline," dropping features from 309 to 281.
- **Implication:** AgentML harnesses can compute adversarial AUROC by default and offer MaLTA-style "drop top-K drift features" as a suggested remediation, with the measured expectation of a few-point test-AUC gain in drifted settings.

### E. Deep Feature Synthesis, AutoFE, and critiques

---

**F21 — Kanter & Veeramachaneni: Deep Feature Synthesis; DFS beats 615/906 teams; Featuretools time-bounds (2015–2017)**
- **Year:** 2015 (DSAA paper); 2017 (fraud application, arXiv 1710.07709)
- **Source:** James Max Kanter & Kalyan Veeramachaneni (MIT CSAIL), "Deep feature synthesis: Towards automating data science endeavors," IEEE DSAA 2015. **[SNIPPET]**
- **URL:** https://www.maxkanter.com/papers/DSAA_DSM_2015.pdf
- **Evidence:** "Our approach beats 615 teams in these data science competitions"; "in the best case, with an ongoing competition, we beat 85.6% of the teams." HDI on Featuretools: "By putting mechanisms in place to control time bounds over what data goes into feature engineering… Featuretools enables reliable model development."
- **Implication:** AgentML's point-in-time history features with [t−w, t) windows are exactly "DFS with mandatory cutoff discipline" — the claim raw DFS/Featuretools leaves to the user.

---

**F22 — AutoFeat: exponential feature-space growth and its overfitting risk, mitigated by L1 noise-filtering (2019)**
- **Year:** 2019
- **Source:** Franziska Horn (TU Berlin), Robert Pack, Michael Rieger (BASF), "The autofeat Python Library for Automated Feature Engineering and Selection," ECML PKDD 2019 workshops. **[SNIPPET]**
- **URL:** https://arxiv.org/abs/1901.07329
- **Evidence:** With only 3 original features: first step ≈ 20 new features, second ≈ 750, "and after a third step… the feature space has grown to include over 4000 features." "With three feature engineering steps, the model can overfit on the training data."
- **Implication:** AgentML can adopt the noise-feature control as a *gate*: append shuffled copies during feature-selection checks and require their importance to dominate any candidate feature's.

---

**F23 — AutoFE usability survey: 43 of 53 methods unusable; none support time/memory constraints; transductive-vs-inductive confusion (2025)**
- **Year:** 2025
- **Source:** Bastian Schäfer, Lennart Purucker, Maciej Janowski, Frank Hutter, "How Usable is Automated Feature Engineering for Tabular Data?", arXiv:2508.13932, accepted at AutoML 2025. **[VERIFIED]** (abstract fetched)
- **URL:** https://arxiv.org/abs/2508.13932
- **Evidence:** "a total of 43 methods we found in the literature are not usable at all" (26 have no code; of 27 with code, only 16 ran); "no method allows users to set time and memory constraints"; only 10/27 documented; 20/27 are inductive-only.
- **Implication:** AgentML Studio — versioned, documented, deterministic, MCP/CLI-driven — is plausibly *the* answer to this survey's call; a citable market-need statement for an open-source guardrailed FE platform.

---

**F24 — Statistical tests for auto-generated features via selective inference (2024/2025)**
- **Year:** 2024 (arXiv), 2025 (AISTATS)
- **Source:** Tatsuya Matsukawa, Tomohiro Shiraishi, Shuichi Nishino, Teruyuki Katsuoka, Ichiro Takeuchi, "Statistical Test for Auto Feature Engineering by Selective Inference," AISTATS 2025, PMLR v258, pp. 3214–3222. **[SNIPPET]**
- **URL:** https://arxiv.org/abs/2410.19768
- **Evidence:** "The proposed test can quantify the statistical significance of the generated features in the form of p-values, enabling theoretically guaranteed control of the risk of false findings."
- **Implication:** An aspirational direction for AgentML's findings: report per-feature validity signals (p-values under selection) rather than only "gate passed/failed."

### F. Time spent on feature engineering

---

**F25 — How much time does FE actually take? The "80% myth" vs. measured 26–45% (2016–2022)**
- **Year:** 2016 (CrowdFlower), 2018 (Kaggle survey), 2020/2022 (Anaconda), 2020 (Dodds fact-check)
- **Source:** Leigh Dodds (Jan 31, 2020); Anaconda SODS 2020 via InfoWorld; Bob Hayes analysis of Kaggle 2018. **[SNIPPET]**
- **URLs:** https://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data-turns-out-no/ ; https://www.infoworld.com/article/2258879/for-data-scientists-drudgery-is-still-job-1.html
- **Evidence:** InfoWorld on Anaconda 2020: "data loading and cleaning took up 19% and 26% of their time, respectively—almost half of the total." Hayes on Kaggle 2018: "data scientists spend about 40% of gathering and cleaning data." Kaggle grandmaster Xavier Conort: "We spent most of our efforts in feature engineering."
- **Implication:** AgentML's marketing can use the defensible range (a quarter to nearly half of project time on data prep/FE, > all modeling combined) while explicitly debunking the 80% myth — a credibility move consistent with a fact-based platform.

### G. 2024–2026: LLM-based feature engineering & feature testing

---

**F26 — LLM-based FE 2024–2026 (non-CAAFE): FeatLLM, LLM-FE, OPTFE, FeRG-LLM, LLM-Select (2024–2026)**
- **Year:** 2024–2026
- **Source:** (a) Han, Yoon, Arik, Pfister, "FeatLLM," ICML 2024; (b) Abhyankar, Shojaee, Reddy (Virginia Tech), "LLM-FE," arXiv:2503.14434, TMLR 2025; (c) "OPTFE," arXiv:2406.08527; (d) "FeRG-LLM," arXiv:2503.23371; (e) Jeong, Lipton, Ravikumar (CMU), "LLM-Select," arXiv:2407.02694. **[VERIFIED]** (LLM-FE abs fetched); others **[SNIPPET]**
- **URLs:** https://proceedings.mlr.press/v235/han24f.html ; https://arxiv.org/abs/2503.14434 ; https://arxiv.org/abs/2407.02694
- **Evidence:** FeatLLM: "significantly (10% on average) outperforming alternatives such as TabLLM and STUNT." LLM-Select: "they are capable of selecting the most predictive features, with performance rivaling the standard tools of data science." LLM-FE: "LLM-FE formulates feature engineering as a program search problem."
- **Pain point:** None of these works addresses point-in-time correctness, temporal leakage, or leakage-safe evaluation of LLM-suggested features — validation-score-driven selection is itself the leakage vector.
- **Implication:** AgentML should treat any LLM-suggested feature action exactly like a human one: route it through the same temporal-leakage gates, OOF discipline, and harness evaluation. "LLM proposes, deterministic gates dispose" is a unique, defensible position no 2024–2026 LLM-FE paper occupies.

---

**F27 — Feature testing & validation: pytest for features (Hopsworks), ML Test Score Data #7, gate (CIKM), NBTestGen (ASE 2026), Deepchecks (2022)**
- **Year:** 2017–2026
- **Source:** (a) Jim Dowling (Hopsworks), "Testing feature logic, transformations, and feature pipelines with pytest" (Apr 26, 2022) **[VERIFIED]** (fetched); (b) ML Test Score Data test 7 **[SNIPPET]**; (c) Shankar, Fawaz, Gyllstrom, Parameswaran, "gate," CIKM 2023 **[SNIPPET]**; (d) Yao, Nimje, Viswanath, Dutta (Cornell et al.), "NBTestGen/NBTest," ASE 2026 (arXiv:2509.13656) **[SNIPPET]**; (e) ICSE-SEIP 2021 adoption study; (f) Deepchecks, arXiv:2203.08491 (2022). **[SNIPPET]**
- **URLs:** https://www.hopsworks.ai/post/testing-feature-logic-transformations-and-feature-pipelines-with-pytest ; https://dl.acm.org/doi/10.1145/3583780.3614786 ; https://arxiv.org/abs/2509.13656
- **Evidence:** Hopsworks: "Unit tests for feature engineering validate that the code that computes your feature correctly implements the specification"; `gate`: "giving a 2.1× average improvement in precision over the baseline from prior work." NBTestGen: "generates a total of 21542 assertions (36.82 on average per notebook)" across 585 Kaggle notebooks, killing 72.21% of ML-specific mutations; SHAP adopted it in CI.
- **Pain point:** Feature code looks "simple enough to not need unit tests," but "bugs in features may be almost impossible to detect once they have entered the data generation process" (ML Test Score).
- **Implication:** AgentML's 30 versioned actions + ~90 deterministic gates can close this gap concretely: each action ships with (1) generated unit tests, (2) property assertions, and (3) a single-implementation contract that makes the ML-Test-Score skew test pass by construction.

---

## Top 5 AgentML Studio opportunities (ranked, with evidence)

**1. Add a second time axis: label maturity + feature availability (created/available) timestamps — beyond event-time-only PIT joins.**
AgentML already guarantees event-time correctness ([t−w, t), `allow_exact_matches=False`). The literature shows the *remaining* leaks live on the second axis: Tecton's `_effective_timestamp` (F4); Feast's optional `filter_by_created_timestamp` (F3); the correction-leak "leak of a day" (F9); and the most damaging measured case — label maturity: training on rows with labels-known-today measured AUC-PR 0.158 vs 0.930 with 14-day-matured labels, ruining thresholds and costing 11.8 points of fraud-cost savings (F8). Concretely: store `created_time` on versioned lake rows and `label_available_time` on labels; add gates "no training row's feature created after its event" and "labels matured ≥ N days before threshold selection," with N a per-harness parameter.

**2. Ship the per-row PIT audit and join self-verification as first-class deterministic gates.**
F8 shows the audit is "one comparison per row" — 100% of naive rows read the future, and "a point-in-time join cannot produce a single such row" — plus a third test "checks Feast's historical retrieval against `pandas.merge_asof`… so the point-in-time join is itself verified rather than trusted." AgentML's temporal-leakage gates should include: (a) assert `feature_source_timestamp < event_timestamp` on every training row, (b) differential-test AgentML's `asof_join` against `pandas.merge_asof`, and (c) hibug's leaky-canary (F7): a deliberately shifted-label feature *must* trip the leakage detector in CI. This converts AgentML's correctness from a claim into a continuously proven property — which no surveyed vendor does.

**3. Productize adversarial validation as a drift gate with feature attribution.**
Origin evidence: FastML's Numerai 0.87 AUC train/test separation and validation repair (F19); industrial validation: Uber MaLTA's ~100% adversarial AUC across time snapshots with AV-driven feature pruning yielding "+3.9% test AUC (closing gap by 6.3%), 309→281 features" (F20). AgentML harnesses already build temporal/entity-grouped splits; adding "train-vs-holdout separation AUROC + top drift features" as a deterministic finding (flag ≥ ~0.8) detects the covariate-shift failure mode that entity-grouping cannot fix — with published, measured precedent for both the detection threshold and the remediation value.

**4. Introduce severity-ranked leakage gates, led by a single-feature-AUC canary and TE/duplicate stress tests.**
F18's controlled benchmark gives the ranking: target encoding before split +2.42 AUC (worst), supervised feature selection +1.93, duplicate contamination +1.52, scaling/imputation ≈ 0 — and TE inflation reaches 5.87 AUC points at ~2 observations/category. F17 quantifies the TE optimism the naive pipeline hides (CV 0.846 vs 0.733 true). F7 contributes the cheap canary: warn "when any single feature alone achieves AUC above 0.9." AgentML should tier its gates accordingly and add two stress tests per harness: encode a random column (assert AUC stays ≈ 0.5) and a rare-category TE probe.

**5. Bundle auto-generated feature unit tests and contracts with every versioned action.**
Evidence chain: ML Test Score Data #7 + skew as "the most important and least implemented test" (F11); Hopsworks' manual pytest methodology (F27); NBTestGen's automated assertions (21,542 over 585 notebooks, 72.21% mutation kill, SHAP CI adoption) (F27); the usability survey showing the AutoFE ecosystem cannot serve practitioners (43/53 unusable, 0/27 with resource constraints) (F23); and Sculley's pipeline-jungle diagnosis (F10). AgentML's 30 versioned actions are the ideal unit: each ships with generated unit tests, property invariants, and a defined-once contract — making AgentML the first tool where the ML Test Score's data/feature section is *passed by construction*.

---

## Sources (all URLs)

**Feature stores & PIT correctness**
1. https://www.uber.com/us/en/blog/michelangelo-machine-learning-platform/
2. https://proceedings.mlr.press/v67/li17a.html
3. https://www.uber.com/us/en/blog/scaling-michelangelo/
4. https://www.infoq.com/presentations/michelangelo-palette-uber/
5. https://docs.feast.dev/getting-started/concepts/point-in-time-joins **[fetched]**
6. https://cloud.google.com/blog/products/ai-machine-learning/introducing-feast-an-open-source-feature-store-for-machine-learning
7. https://docs.tecton.ai/docs/reading-feature-data/reading-feature-data-for-training/constructing-training-data **[fetched]**
8. https://dl.acm.org/doi/10.1145/3626246.3653389 (Hopsworks, SIGMOD '24)
9. https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series
10. https://www.vldb.org/pvldb/vol16/p4230-camacho-rodriguez.pdf (Feathr, PVLDB 2023)

**Documented PIT-join failure cases**
11. https://www.hibug.me/feature-leakage-point-in-time-joins **[fetched]**
12. https://basantbhattarai.com.np/writing/realtime-ml-point-in-time-leakage/ **[fetched]**
13. https://mercemay.com/articles/machine-learning/feature-engineering/point-in-time-feature-assembly/

**Temporal databases**
14. https://www2.cs.arizona.edu/~rts/pubs/ISJune96.pdf
15. https://www2.cs.arizona.edu/people/rts/pubs/TKDEJan99.pdf

**Training-serving skew & ML debt**
16. https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf (Sculley 2015)
17. https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/ (Breck 2017)
18. https://mlsys.org/Conferences/2019/doc/2019/167.pdf (Breck, MLSys 2019)
19. https://dl.acm.org/doi/10.1145/3097983.3098021 (TFX, KDD 2017)
20. https://dl.acm.org/doi/10.1145/3035918.3054782 (Polyzotis, SIGMOD 2017)
21. https://cacm.acm.org/research/principles-and-practices-of-real-time-feature-computing-platforms-for-ml/ (OpenMLDB, CACM 2023)

**Leakage & target encoding**
22. https://dl.acm.org/doi/10.1145/2382577.2382579 (Kaufman, TKDD 2012)
23. https://maxhalford.github.io/blog/target-encoding/ **[fetched]**
24. https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html
25. https://karpeles.com/companions/winning-kaggle-the-reproducible-way/09-target-encoding-without-leakage/reader.html
26. https://arxiv.org/abs/2611.18598 (Sharma, 2026)
27. https://arxiv.org/abs/2604.04199 (2026; authorship UNVERIFIED)
28. https://huyenchip.com/2022/08/03/stream-processing-for-data-scientists.html **[fetched]**
29. https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/ch05.html

**Adversarial validation**
30. https://fastml.com/adversarial-validation-part-one/
31. https://fastml.com/adversarial-validation-part-two/ **[fetched]**
32. https://arxiv.org/abs/2004.03045 (Uber MaLTA, 2020)

**DFS / AutoFE / LLM FE**
33. https://www.maxkanter.com/papers/DSAA_DSM_2015.pdf (Kanter 2015)
34. https://arxiv.org/abs/1901.07329 (AutoFeat)
35. https://arxiv.org/abs/2508.13932 (Schäfer 2025) **[fetched]**
36. https://arxiv.org/abs/2410.19768 ; https://proceedings.mlr.press/v258/matsukawa25a.html (AISTATS 2025)
37. https://proceedings.mlr.press/v235/han24f.html (FeatLLM, ICML 2024)
38. https://arxiv.org/abs/2503.14434 (LLM-FE, TMLR) **[fetched]**
39. https://arxiv.org/abs/2407.02694 (LLM-Select)

**Feature testing & data validation**
40. https://www.hopsworks.ai/post/testing-feature-logic-transformations-and-feature-pipelines-with-pytest **[fetched]**
41. https://arxiv.org/abs/2509.13656 (NBTestGen, ASE 2026)
42. https://dl.acm.org/doi/10.1145/3583780.3614786 (gate, CIKM 2023)
43. https://doi.org/10.1109/icse-seip52600.2021.00034 (ICSE-SEIP 2021)
44. https://arxiv.org/abs/2203.08491 (Deepchecks, 2022)

---

**Caveats:** Quotes tagged [SNIPPET] are verbatim from search-engine-rendered primary pages but were not fetched directly in this session. The hibug.me and Bhattarai case studies are practitioner accounts (the latter explicitly notes its absolute numbers describe a fixed-seed synthetic generator). Survey time-share numbers are self-reported and category definitions differ across surveys. Two 2026 arXiv items had authorship not visible in retrieved excerpts and are flagged accordingly rather than guessed.
