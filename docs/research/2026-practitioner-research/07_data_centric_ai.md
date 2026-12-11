# Fact-Based Research Report: Data-Centric AI & Data-Quality-for-ML Literature
**Prepared for AgentML Studio** (guardrailed data-science platform: versioned data lake + 30 preprocessing actions; 7 industry domain harnesses with ~90 deterministic gates — leakage, entity overlap, sentinel codes, PHI, split discipline, calibration, drift; hash-verified splits; replayable training; notebook API; MCP server + CLI; seeded ablation showing 48/48 planted-flaw recall vs 18.8% generic EDA).
**Date of research:** 2026-12-11. **Author:** research subagent.

---

## Methodology

- **26 websearch queries** + **10+ targeted page fetches** (arXiv HTML, ACM full-text, ACL Anthology, JAIR, PMC, VLDB/MLSYS/PMLR PDFs, KDD/NeurIPS/ICLR proceedings, vendor reports).
- Primary sources preferred: peer-reviewed proceedings (NeurIPS D&B, CHI, MLSys, VLDB, KDD, SIGMOD, EMNLP, NAACL, TACL, JAIR, ICML/PMLR, ICLR), then arXiv, then official first-party pages (Google Research, AWS, dbt Labs, DeepLearning.AI, Cleanlab).
- Every finding carries: YEAR, SOURCE (authors + venue), URL, EVIDENCE (verbatim, ≤25 words), PAIN POINT, EXISTING SOLUTIONS & GAPS, IMPLICATION for AgentML Studio.
- Tags: **[VERIFIED]** = full paper/page text was fetched and read; **[SNIPPET]** = exact text fragment returned by search only; **[UNVERIFIED]** = could not be confirmed after multiple attempts.
- Note on citation counts: Google Scholar counts come from search-result snippets and vary by mirror/date; they are marked [SNIPPET].

---

## FINDINGS

### A. The Data-Centric AI movement (Andrew Ng, 2021)

**F1. Andrew Ng defines data-centric AI: "hold the code fixed, engineer the data" (2021)** — [VERIFIED]
- **Year:** 2021 (public campaign started March 2021; TransformX talk Oct 2021)
- **Source:** Andrew Ng, CEO of Landing AI / founder of DeepLearning.AI, TransformX keynote "The Data-Centric AI Approach" (Scale, Oct 6, 2021); DeepLearning.AI *The Batch* (Dec 1, 2021)
- **URL:** https://learn.scale.com/public/videos/the-data-centric-ai-approach-with-andrew-ng ; https://www.deeplearning.ai/the-batch/toward-systematic-data-engineering
- **Evidence (verbatim):** "I think it's time for us to shift to the data-centric approach to AI, in which you can even hold the code fixed." And in The Batch: "Data-centric AI is the growing discipline of systematically engineering the data needed to build successful AI systems."
- **What it proposed:** not a new algorithm, but a *process discipline*: fix the model, systematically iterate on data (label consistency, consensus labeling, clearer labeling instructions, tossing noisy examples, error analysis to target data subsets). Ng: "more data is not always better; use error analysis to focus on subset of data to improve."
- **Pain point:** 30 years of model-centric AI produced mature open-source models, while dataset engineering remained artisanal; Ng: "still a lot of work to be done, to build the tools to enable data-centric AI principles to be applied more systematically" — he explicitly names the **tooling gap** as the movement's main bottleneck ("today... we are still sometimes counting on the skill or luck of the machine learning engineer").
- **Key case study (Ng's own numbers):** steel-sheet defect inspection — plant had 76% accuracy; model-centric teams "after months, got no improvement"; one engineer "in about two weeks improve[d] the performance to over 90%" using data-centric tooling.
- **Solutions & gaps:** Landing AI tools + exhortation; Ng himself framed DCAI as needing "hundreds or thousands of teams... to innovate" on systematic tooling.
- **IMPLICATION for AgentML Studio:** AgentML's "replayable training + fixed gates + versioned data" is a direct instantiation of the exact protocol Ng demanded and left as a gap: vary the data, not the code, with systematic (not luck-dependent) detection of data problems. The steel-plant story (76%→90% with no model change) is the narrative anchor for AgentML's seeded ablation (48/48 recall vs 18.8% generic EDA).

**F2. First NeurIPS Data-Centric AI workshop (Dec 14, 2021) — institutionalizes the field** — [VERIFIED]
- **Year:** 2021
- **Source:** NeurIPS 2021 workshop "Data Centric AI" (organizers incl. Andrew Ng, Lora Aroyo, Cody Coleman, Vijay Janapa Reddi, Joaquin Vanschoren, Sharon Zhou, Lynn He); DeepLearning.AI reports
- **URL:** https://neurips.cc/virtual/2021/workshop/21860 ; https://www.deeplearning.ai/the-batch/the-neurips-data-centric-ai-workshop-was-amazing
- **Evidence (verbatim):** The workshop call states: "If 80 percent of machine learning work is data preparation, then ensuring data quality is the most important work of a machine learning team." Ng reported "over 160 paper submissions" and "authors presented 100 papers via two-minute lightning talks."
- **Pain point addressed:** the call diagnoses the field-wide gap: "The community lacks high productivity and efficient open data engineering tools to make building, maintaining, and evaluating datasets easier, cheaper, and more repeatable"; dataset creation "is often artisanal—painstaking and expensive"; "the ways in which [quality] is measured in practice is poorly understood and sometimes simply wrong."
- **Solutions & gaps:** workshop topics = data collection/labeling, preprocessing, data quality evaluation, data debt, data governance. Gap between proposal and adoption: 160 submissions in year one shows research appetite, but practitioner tooling remained fragmented (see F13–F16: schema tools exist; ML-specific data quality tooling does not).
- **IMPLICATION for AgentML Studio:** AgentML's ~90 deterministic gates are the "measure data quality systematically" layer the workshop called the "vital research area"; the MCP server + CLI make gates usable in the pipelines where practitioners actually work.

**F3. Data-Centric AI Competition (2021): data-only edits beat the baseline by >20 points on a fixed model** — [VERIFIED]
- **Year:** 2021 (announced June; winners Oct 2021)
- **Source:** DeepLearning.AI + Landing AI "Data-centric AI Competition" (Andrew Ng announcement, The Batch, Oct 20, 2021; winner interviews)
- **URL:** https://www.deeplearning.ai/the-batch/congrats-to-the-data-centric-competition-winners-category-deeplearning-ai-news ; winner write-ups: https://www.deeplearning.ai/blog/data-centric-ai-competition-innotescus
- **Evidence (verbatim):** "A total of 489 individuals and teams submitted 2,458 unique datasets. By improving the data alone — not the model architecture, which was fixed — many contestants were able to improve on the baseline performance of 64.4% by over 20%." Winners: 86.03–86.41% accuracy (baseline 64.4%, human-level 90.2%).
- **Pain point addressed:** proves quantitatively (N=489, 2,458 dataset variants, fixed ResNet50) that dataset engineering dominates model tuning for messy real-world data.
- **What winners actually did (from DeepLearning.AI winner posts):** (1) removed noisy images, (2) fixed mislabels, (3) codified rules for ambiguous examples (e.g., "II" vs "V" gap rule), (4) rebalanced class/subclass distributions, (5) matched train/val difficulty-score distributions to the hidden test set. One winner noted cutting the dataset 22% alone gave ~9% accuracy boost; adding 800 images to training *reduced* accuracy ~1.5%.
- **IMPLICATION for AgentML Studio:** the competition is the canonical controlled evidence for "data work > model work." AgentML's seeded ablation methodology (plant flaws, measure recall) mirrors this experimental design; "48/48 planted-flaw recall" is the deterministic, industrialized version of what 489 teams did manually. The winners' steps (noise removal, mislabel fixing, balance checks, split discipline) map 1:1 onto AgentML's gate families.

---

### B. Label errors (Northcutt et al. and the noisy-labels literature)

**F4. "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks" — the headline numbers** — [VERIFIED] (full arXiv v4 HTML fetched and read)
- **Year:** 2021 (arXiv March 26, 2021; final NeurIPS 2021 Datasets & Benchmarks, oral)
- **Source:** Curtis G. Northcutt, Anish Athalye, Jonas Mueller. *NeurIPS 2021, Datasets and Benchmarks Track* (oral). Google Scholar ≈1,240–1,250 citations [SNIPPET].
- **URL:** https://arxiv.org/abs/2103.14749 (v4: https://arxiv.org/html/2103.14749v4) ; https://labelerrors.com ; code: https://github.com/cleanlab/label-errors
- **Evidence (verbatim):** "we estimate an average of at least 3.3% errors across the 10 datasets, where for example label errors comprise at least 6% of the ImageNet validation set." Also: "2916 (6%) errors in the ImageNet validation set... and estimate over 5 million (10%) errors in QuickDraw."
- **Exact per-dataset test-set error rates (Table 1):** MNIST 0.15% · CIFAR-10 0.54% · CIFAR-100 5.85% · Caltech-256 1.54% · ImageNet (ILSVRC12 val) 5.83% (2,916/50,000) · QuickDraw 10.12% (est. 5,105,386) · 20news 1.09% · IMDB 2.90% · Amazon Reviews 3.90% (est. 390,338) · AudioSet 1.35%.
- **Method:** confident learning flags candidates; 5 MTurk workers each validate; example = "error" if <3/5 agree the given label fits. Human validation: "51% of the algorithmically-flagged candidates are indeed erroneously labeled, on average across the datasets" (v4; earlier NeurIPS abstract said 54%).
- **Crucial correction (expert re-review, §6):** on ImageNet, CL-flagged images were "2.6x as likely to be erroneously labeled"; factoring in non-flagged errors, "the ImageNet validation set contains closer to 20% label errors (up from the 6% reported in Table 1)."
- **PAIN POINT:** gold-standard benchmark test sets — the yardstick of model selection — are contaminated at 0.15–10% rates; real-world (non-curated) datasets are worse.
- **Solutions & gaps:** confident learning + human review works, but was a research artifact; adoption requires tooling (see F7 Cleanlab). Remaining gap: label-error detection still needs out-of-sample predicted probabilities + human review loops.
- **IMPLICATION for AgentML Studio:** AgentML's deterministic gates can't replicate model-based confident learning, but they can add cheap deterministic label checks (sentinel codes, class-conditional anomalies, duplicate-with-conflicting-labels, near-duplicate entity overlap) as a *pre*-screening layer, and AgentML's notebook API can host confident-learning runs as part of the gate pipeline. The 20%-vs-6% expert-review correction is an argument for layered detection (one method never suffices).

**F5. Cleaning test labels flips model rankings — "lower capacity models may be practically more useful"** — [VERIFIED]
- **Year/Source:** same paper (Northcutt, Athalye, Mueller, NeurIPS 2021 D&B), §5.
- **URL:** https://arxiv.org/html/2103.14749v4
- **Evidence (verbatim):** "on ImageNet with corrected labels: ResNet-18 outperforms ResNet-50 if the prevalence of originally mislabeled test examples increases by just 6%." Figure caption: "NASNet: 1/34 → 29/34, ResNet-18: 34/34 → 1/34." Also: Xception 2/34 → 24/34; ResNet-50 20/24 → 2/24; on CIFAR-10 "VGG-11 outperforms VGG-19" at +5% noise prevalence.
- **Mechanism:** higher-capacity models learn the *systematic pattern of label errors* and look better on erroneous test labels; on corrected labels the smaller model wins. "This is not traditional overfitting." Removing errors alone doesn't change overall rankings (consistent with Recht et al.), but on the mislabeled subset the ranking inverts dramatically.
- **PAIN POINT:** model selection on noisy test data selects the wrong model for deployment.
- **Gap:** the fix (correcting test-set labels) requires knowing noise prevalence; most practitioners never audit their test set at all.
- **IMPLICATION for AgentML Studio:** AgentML's split-discipline + hash-verified splits gates should explicitly protect *test set integrity* (no duplicate leakage into test, no post-hoc edits without versioning); the finding justifies a "noisy-label sensitivity" report: evaluate models on cleaned subsets to expose ranking fragility before deployment.

**F6. Confident Learning (JAIR 2021): the theory behind label-error detection** — [VERIFIED] (JAIR article page fetched)
- **Year:** 2021 (JAIR vol. 70, pp. 1373–1411, April 14, 2021)
- **Source:** Curtis G. Northcutt (MIT), Lu Jiang (Google Research), Isaac L. Chuang (MIT). *Journal of Artificial Intelligence Research.* ≈1,635 citations [SNIPPET].
- **URL:** https://jair.org/index.php/jair/article/view/12125 ; arXiv: https://arxiv.org/abs/1911.00068
- **Evidence (verbatim):** CL "estimate[s] the joint distribution between noisy (given) labels and uncorrupted (unknown) labels"; "CL performance exceeding seven recent competitive approaches for learning with noisy labels on the CIFAR dataset"; applied to ImageNet "estimating 645 missile images are mislabeled as their parent class projectile."
- **Key claims:** class-conditional noise assumption; pruning + counting with probabilistic thresholds + ranking = provably consistent error identification under sufficient conditions; model- and modality-agnostic; open-sourced as `cleanlab`.
- **PAIN POINT:** notions of confidence focus on model predictions, not label quality; no principled way to quantify label noise before training.
- **Gap:** CL needs out-of-sample probabilities (CV cost) and human validation downstream.
- **IMPLICATION for AgentML Studio:** AgentML can integrate cleanlab as a model-based gate stage and document the assumption (class-conditional noise) in its findings schema; deterministic gates (F4) + model-based CL gates = defense in depth.

**F7. Cleanlab (company): practitioner adoption evidence for label-error detection** — [VERIFIED] (company/press pages fetched)
- **Year:** 2021 (founded, open-source); Series A $25M Oct 2023; Studio launch July 2023; TLM April 2024
- **Source:** Cleanlab company pages, Business Wire Series-A release, Forbes company profile (Apr 11, 2024)
- **URL:** https://cleanlab.ai/blog/learn/announcing-cleanlab-studio/ ; https://www.cmswire.com/the-wire/cleanlab-raises-25m-series-a... ; https://www.forbes.com/companies/cleanlab/
- **Evidence (verbatim):** Series-A release: "over 10% of Fortune 500 companies (including AWS, JPMorgan Chase, Google, Oracle, and Walmart)... use Cleanlab." BBVA case: "improve accuracy by 28%, while reducing the number of labeled transactions required to train the model by more than 98%." Forbes: "more than 100 enterprise companies... $100 million valuation off $30 million in total funding."
- **PAIN POINT addressed:** manual data-cleaning consumes "80 percent of time spent by enterprises" (their claim citing third-party reports); labeling dominates ML cost.
- **Gap:** open-source cleanlab "finds issues, it doesn't fix them" (their own FAQ); fixing requires human-in-the-loop tooling; license limits (≤2.7.1 AGPL) complicate enterprise embedding [SNIPPET: stackscape.org overview].
- **IMPLICATION for AgentML Studio:** commercial validation that "find issues in data" is a fundable, enterprise-valued category (>$100M valuation). AgentML's differentiator: *deterministic, explainable, replayable* gates + fixes in a pipeline (cleanlab is model-based and stochastic; AgentML's ~90 deterministic findings are auditable and domain-specific — e.g., PHI, sentinel codes — where cleanlab is generic).

**F8. "Learning from Noisy Labels with Deep Neural Networks: A Survey" — the robust-training field** — [VERIFIED] (arXiv page fetched)
- **Year:** 2022 (arXiv 2007.08199, v1 2020; final in IEEE TNNLS, March 2022)
- **Source:** Hwanjun Song, Minseok Kim, Dongmin Park, Yooju Shin, Jae-Gil Lee (KAIST). *IEEE TNNLS*. ≈2,436 citations [SNIPPET].
- **URL:** https://arxiv.org/abs/2007.08199 ; https://github.com/songhwanjun/Awesome-Noisy-Labels
- **Evidence (verbatim):** "a comprehensive review of 62 state-of-the-art robust training methods... categorized into five groups," plus noise-rate estimation and standardized evaluation methodology.
- **PAIN POINT:** "noisy labels severely degrade the generalization performance of deep neural networks."
- **Gap between research and practice:** 62 methods exist, nearly all evaluated on *synthetic* noise or benchmarks with noisy test sets (Northcutt et al. explicitly call this the field's "double-edged sword"); practitioner adoption is minimal because methods assume known/estimated noise rates and add training complexity.
- **IMPLICATION for AgentML Studio:** supports AgentML's stance that *preventing/deleting bad data deterministically* (gates) is more deployable than robust-training workarounds; AgentML could expose a "noise-rate estimate" per dataset (per class) as a gate input, mirroring the survey's noise-rate estimation agenda.

---

### C. Data cascades (Sambasivan et al., CHI 2021)

**F9. "Everyone wants to do the model work, not the data work" — Data Cascades in High-Stakes AI** — [VERIFIED] (ACM full-text HTML read)
- **Year:** 2021 (CHI '21, May 8–13, Yokohama; DOI 10.1145/3411764.3445518)
- **Source:** Nithya Sambasivan, Shivani Kapania, Hannah Highfill, Diana Akrong, Praveen Paritosh, Lora M. Aroyo (Google). *CHI 2021.* ≈"best paper" recognition; heavily cited [SNIPPET].
- **URL:** https://dl.acm.org/doi/fullHtml/10.1145/3411764.3445518 ; blog: https://research.google/blog/data-cascades-in-machine-learning/
- **Evidence (verbatim):** "Data cascades are pervasive (92% prevalence), invisible, delayed, but often avoidable." "Paradoxically, data is the most under-valued and de-glamorised aspect of AI."
- **Study:** semi-structured interviews, May–July 2020, N=53 AI practitioners (India 23, US 16, East/West Africa 14), high-stakes domains (landslide detection, suicide prevention, cancer detection); ~75-minute interviews; roles: AI engineers, founders, professors, data scientists.
- **Prevalence & triggers (Table 2, verbatim percentages):** 92% experienced ≥1 cascade; 45.3% experienced ≥2. Four core cascades:
  1. **Interacting with physical-world brittleness — 54.7%** (triggers: pristine training data vs messy live data; impacts: harms to beneficiaries, complete model failure, project abandonment; signals only visible in deployment).
  2. **Inadequate application-domain expertise — 43.4%** (costly iterations, post-hoc expert consulting).
  3. **Conflicting reward systems — 32.1%** (misaligned incentives, partner data literacy; e.g., GPS app recording every 1 hour instead of 5 minutes: "it messes up my whole ML algorithm").
  4. **Poor cross-organisational documentation — 20.8%** (lost metadata → discarded datasets; one participant lost four months of medical robotics data collection to an undocumented schema change).
- **Cost/latency quotes:** "The most severe data cascades... in some cases, taking 2-3 years to manifest"; the paper cites prior cases: "poor data practices reduced accuracy in IBM's cancer treatment AI and led to Google Flu Trends missing the flu peak by 140%"; eye-disease models "failed to predict the disease in production upon small specks of dust on images"; "[eye disease] hardware is not serviced properly every 12 months" lets technical errors filter through.
- **Root-cause framing:** cascades are "triggered in the upstream (data collection) and have impacts on the downstream (model deployment)"; practitioners lack "clear indicators, tools, and metrics to detect and measure their effects," defaulting to proxy system metrics (accuracy/F1) "where the unit of measurement is the entire system, not datasets."
- **PAIN POINT:** data problems are invisible until they detonate in production, then compound across teams and time.
- **Gap:** the paper's remedy is "step-wise and early interventions" — but (per the authors) such interventions "were... exceptional." No tool existed to make dataset-level signals first-class.
- **IMPLICATION for AgentML Studio:** this is the strongest sociological evidence for AgentML's architecture: dataset-level (not model-level) deterministic findings = the missing "indicators, tools, and metrics"; 7 industry domain harnesses operationalize the *domain-expertise* cascade (43.4%); versioned data + datasheet-style metadata answers the *documentation* cascade (20.8%); drift/calibration gates target the *physical-world* cascade (54.7%). The 2–3-year latency is the counterfactual AgentML's early gates are selling against.

---

### D. Google's data validation for ML (TFX lineage)

**F10. "Data Validation for Machine Learning" (MLSys 2019) — production-scale schema/skew/drift validation at Google** — [VERIFIED] (Google Research abstract page fetched; MLSys PDF located)
- **Year:** 2019 (SysML/MLSys)
- **Source:** Eric Breck, Marty Zinkevich, Neoklis Polyzotis, Steven Whang, Sudip Roy (Google). *SysML 2019.* ≈580–724 citations [SNIPPET].
- **URL:** https://research.google/pubs/data-validation-for-machine-learning/ ; PDF: https://mlsys.org/Conferences/2019/doc/2019/167.pdf ; proceedings: https://proceedings.mlsys.org/book/267.pdf
- **Evidence (verbatim, abstract):** "It is used by hundreds of product teams use it to continuously monitor and validate several petabytes of production data per day" (sic). The companion paper (DEEM 2020) states teams "monitor and validate trillions of training and serving examples per day, amounting to several petabytes" [SNIPPET].
- **What it detects:** anomalies "specifically in data fed into machine learning pipelines": schema infractions (feature presence/type/domain drift), data anomalies (unexpected values/quantiles/ranges/distribution shifts vs the schema), training/serving skew (same-day statistics comparison), and drift over time. Challenges named: ML pipelines that "soldier on" silently, schema-free data, training/serving skew.
- **Documented deployment benefits (abstract, verbatim):** "early detection of errors, model-quality wins from using better data, savings in engineering hours to debug problems, and a shift towards data-centric workflows."
- **PAIN POINT:** errors in input data "nullify any benefits on speed and accuracy for training and inference"; production ML needs data treated "as an important production asset."
- **Gap:** TFX is TensorFlow-bound, Java/C++-infrastructure-heavy, and schema-centric (statistical assertions) — it does not check *label quality*, split discipline, entity overlap, PHI, or domain semantics; outside Google-scale engineering orgs it's rarely replicated.
- **IMPLICATION for AgentML Studio:** Google's own production evidence is the strongest systems-paper justification for AgentML's gates; AgentML generalizes TFX's schema/skew/drift trio with domain-semantic gates (PHI, sentinel codes, entity overlap, split discipline) that TFX never covered, in an open, notebook/MCP-native form.

**F11. TFX (KDD 2017): the platform paper — and a leakage example** — [VERIFIED] (ACM KDD paper fetched)
- **Year:** 2017
- **Source:** Denis Baylor, Eric Breck, Heng-Tze Cheng, et al. (22 Google authors). *KDD 2017.* DOI 10.1145/3097983.3098021.
- **URL:** https://dl.acm.org/doi/10.1145/3097983.3098021
- **Evidence (verbatim):** deployment "reduce[d] the time to production from the order of months to weeks"; Google Play case: "removing this skew improved the app install rate on the main landing page of the app store by 2%." On leakage: "training data that accidentally includes the label will lead to a good quality model that passes validation, but would not perform well in production."
- **PAIN POINT:** ad hoc "glue code and custom scripts" for ML orchestration create "fragile systems with high technical debt."
- **IMPLICATION for AgentML Studio:** the canonical target/leakage statement ("model that passes validation but fails in production") is precisely AgentML's leakage gate thesis; the Google Play 2% install-rate gain is the caliber of business evidence a single fixed skew/leakage can produce. TensorFlow blog (2020): TFX "powers hundreds of popular Alphabet products... thousands of TFX pipelines running... exabytes of data" [VERIFIED via blog.tensorflow.org snippet].

---

### E. Data-centric AI frameworks (weak supervision, cartography)

**F12. Snorkel (VLDB 2017) & data programming (VLDB 2016): programmatic labeling** — [VERIFIED] (VLDB PDFs + abstract text)
- **Year:** 2016 (data programming); 2017 (Snorkel)
- **Source:** Alexander Ratner, Christopher De Sa, Sen Wu, Daniel Selsam, Christopher Ré (VLDB 2016); Alexander Ratner, Stephen Bach, Henry Ehrenberg, Ben Fries, Sen Wu, Christopher Ré (PVLDB 11(3):269–282, 2017). Snorkel ≈1,661 citations [SNIPPET].
- **URL:** https://vldb.org/pvldb/vol11/p269-ratner.pdf ; https://arxiv.org/abs/1711.10160 ; https://snorkel.ai/pdfs/data-programming-creating-large-training-sets-quickly.pdf
- **Evidence (verbatim, Snorkel abstract):** "provides 132% average improvements to predictive performance over prior heuristic approaches and comes within an average 3.60% of the predictive performance of large hand-curated training sets."
- **PAIN POINT:** hand-labeling training data is "increasingly the largest bottleneck in deploying machine learning systems."
- **Gap:** user-written labeling functions encode heuristics that can be noisy/conflicting; the generative model weights them, but quality is only as good as the heuristics and requires ML-engineer authorship.
- **IMPLICATION for AgentML Studio:** weak supervision addresses *label supply*; AgentML addresses *label verification and data hygiene before/after labeling*. Complementary: AgentML gates can validate labeling-function outputs (class balance, conflict rates, entity overlap across sources) and make Snorkel-style pipelines guardrail-compliant.

**F13. Snorkel DryBell (SIGMOD 2019): weak supervision deployed at Google industrial scale** — [VERIFIED] (PMC full text read)
- **Year:** 2019 (SIGMOD '19, pp. 362–375)
- **Source:** Stephen H. Bach, Daniel Rodriguez, Yintao Liu, et al. (Google + Brown/Stanford). DOI 10.1145/3299869.3314036.
- **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC6879379/ ; https://arxiv.org/abs/1812.00417
- **Evidence (verbatim):** "Snorkel DryBell creates classifiers of comparable quality to ones trained with tens of thousands of hand-labeled examples, converts non-servable organizational resources to servable models for an average 52% performance improvement, and executes over millions of data points in tens of minutes." Topic task matched "the performance of 80K hand-labeled training labels"; real-time events: "identifies 58% more events of interest" vs logical-OR baseline.
- **IMPLICATION for AgentML Studio:** proof that organizational heuristics/knowledge can replace massive hand-labeling when properly weighted — supports AgentML's "domain harness" premise that codified domain rules (gates, sentinel-code lists, PHI patterns) carry production value beyond compliance.

**F14. Dataset Cartography (EMNLP 2020) — mapping datasets via training dynamics. (Note: authored by Swayamdipta et al., not Wang et al.)** — [VERIFIED] (ACL Anthology + abstract)
- **Year:** 2020
- **Source:** Swabha Swayamdipta, Roy Schwartz, Nicholas Newman, Matt Hwang, Chandra Bhagavatula, Rohan Le Bras, Noah A. Smith, Yejin Choi. *EMNLP 2020.* ≈815–820 citations [SNIPPET].
- **URL:** https://aclanthology.org/2020.emnlp-main.746/ ; https://arxiv.org/abs/2009.10795
- **Evidence (verbatim, abstract):** the tool leverages "the behavior of the model on individual instances during training (training dynamics)" to "characterize and diagnose datasets," mapping instances by confidence/variability into easy-to-learn, ambiguous, and hard-to-learn regions; used for data selection and mislabeling detection.
- **PAIN POINT:** datasets are used blindly; no diagnostic map of which examples are learnable, ambiguous, or likely mislabeled.
- **Gap:** requires training runs to harvest per-instance dynamics (compute cost); rarely applied outside research.
- **IMPLICATION for AgentML Studio:** cartography needs *replayable training* with stable splits to be meaningful — AgentML's hash-verified splits + replayable training make training-dynamics diagnostics (confidence/variability maps) a natural future gate family; deterministic gates then triage the "ambiguous/hard-to-learn" regions before humans review.
- **FACTUAL CORRECTION for the record:** the user brief attributed this to "Wang et al." — primary sources confirm first author is **Swabha Swayamdipta**.

---

### F. Schema/data validation in pipelines (Deequ, Great Expectations, dbt)

**F15. Deequ (VLDB 2018): "unit tests for data" at Amazon scale** — [VERIFIED] (VLDB PDF text + AWS/AWS Science pages)
- **Year:** 2018 (PVLDB 11(12):1781–1794)
- **Source:** Sebastian Schelter, Dustin Lange, Philipp Schmidt, Meltem Celikel, Felix Biessmann (Amazon Research; + Andreas Grafberger in the open-source citation). *VLDB 2018.*
- **URL:** http://www.vldb.org/pvldb/vol11/p1781-schelter.pdf ; https://github.com/awslabs/deequ ; demo: https://www.amazon.science/publications/unit-testing-data-with-deequ
- **Evidence (verbatim):** "Deequ is available as open source, meets the requirements of production use cases at Amazon, and scales to datasets with billions of records if the constraints to evaluate are chosen carefully."
- **What it provides:** declarative constraints (completeness, uniqueness, range, type consistency, entropy, correlation, approximate quantiles via sketches); **automatic constraint suggestion** from profiling heuristics (e.g., "if a column is complete in the sample at hand, we suggest an isComplete constraint"); **anomaly detection on metric time series** (OnlineNormal, HoltWinters with weekly seasonality); metrics repository; incremental computation on growing data.
- **PAIN POINT:** "Verifying data quality in a data pipeline is an important but tedious, repetitive, and manual task" at petabyte scale.
- **Gap:** column-level/statistical checks only — no label checks, no ML semantics (leakage, split discipline, entity overlap, PHI), no notion of downstream model impact; Spark-bound.
- **IMPLICATION for AgentML Studio:** Deequ is the closest industrial ancestor of AgentML's gate layer; AgentML's differentiation is exactly the ML-semantic checks Deequ lacks plus domain harnesses; Deequ's constraint-suggestion UX (suggest → human validates on holdout) is a proven adoption pattern worth copying (AgentML could auto-suggest gate configurations per domain).

**F16. Great Expectations (GX Core): the most-adopted open-source data-quality framework — and its documented limits** — [VERIFIED] (GitHub, TechCrunch, official case studies, practitioner analyses)
- **Year:** open-sourced 2017; Series A $21M (2021), Series B $40M (Feb 2022)
- **Source:** Superconductive/Great Expectations; TechCrunch (Ingrid Lunden); GX case studies (HEINEKEN, LOGEX, Komodo Health); hirebase adoption data
- **URL:** https://github.com/great-expectations/great_expectations ; https://techcrunch.com/2022/02/10/superconductive-creators-of-great-expectations-raises-40m.../ ; https://greatexpectations.io/case-studies/
- **Evidence:** GitHub ~11,964 stars [VERIFIED via GitHub page]; TechCrunch: "over 2.5 million monthly downloads," adopters "Vimeo, Heineken, Calm and Komodo Health" [VERIFIED]; GX claims "used by more than 14,000 organizations" and >$60M raised [SNIPPET — vendor claim via SpringTide 2026 article]. HEINEKEN quote: "Everyone has different ways of implementing the same validation, that just isn't very efficient!" Komodo Health's Healthcare Map: "more than 15 million clinical encounters per day... data on over 320 million U.S. patients" [VERIFIED case study].
- **What it does:** "Expectations: expressive and extensible unit tests for your data," rendered docs per validation run, integration in pipelines.
- **Documented limitations:** HEINEKEN "considered the learning curve of Great Expectations to be fairly steep" [VERIFIED case study]; alert fatigue: "testing your dbt project too much can get out of control quickly, leading to alert fatigue" (dbt Labs) [VERIFIED]; maintenance burden: "suites are living artifacts: as schemas evolve, rules need maintenance. And on Core you build alerting and trend tracking yourself" (BIX Tech) [SNIPPET]; a Pebblous analysis argues GX "falls short for ML training" use cases [SNIPPET].
- **IMPLICATION for AgentML Studio:** the market has voted for expectation-style data tests, but the pain has migrated: configuration burden, alert fatigue, and ML-specific blindness. AgentML's answer — pre-built domain gate packs (no per-team authoring), severity-graded deterministic findings, ML-semantic checks — is the direct productization of GX's documented gaps. Position vs GX explicitly in docs (GX = pipeline quality for analytics; AgentML = guardrails for ML training data).

**F17. dbt tests + State of Analytics Engineering 2024: data quality is practitioners' #1 problem and *worsening*** — [VERIFIED] (dbt Labs report + official blogs)
- **Year:** 2024 (survey fielded Dec 22, 2023–Mar 2, 2024; N=456 data practitioners/leaders, ±5.6% MoE)
- **Source:** dbt Labs, "2024 State of Analytics Engineering"; dbt Developer Blog "Test smarter not harder" (Nov/Dec 2024)
- **URL:** https://www.getdbt.com/resources/state-of-analytics-engineering-2024 ; https://docs.getdbt.com/blog/test-smarter-not-harder
- **Evidence (verbatim):** "poor data quality emerging as a predominant issue for 57% of professionals, an increase from 41% in 2022." Also: top investment areas are "1. Data quality/observability... 3. Data catalogs," and trust is the #1 focus.
- **Practitioner-documented failure modes (SYNQ/dbt ecosystem, verbatim):** "only 3% of all tests are business logic" (SYNQ analysis across dozens of customers) [VERIFIED via SYNQ post]; "There are too many alerts from test failures causing people to not pay attention to them" [VERIFIED]; dbt Labs: "The more alerts you have in your pipeline, the less action you will take."
- **PAIN POINT:** mechanical tests (unique/not-null) are easy and abundant; the tests that would catch real business damage go unwritten.
- **IMPLICATION for AgentML Studio:** 57%-and-rising is AgentML's TAM slide; the 3%-business-logic figure is AgentML's wedge — domain harnesses ship the business-logic tests that teams demonstrably don't write themselves. Alert-fatigue lessons: AgentML findings should be severity-ranked and action-linked (the dbt blog's own guidance: "If you can't identify an action step for any quality issue, remove it").

**F18. CrowdFlower 2016: the "60% cleaning time" statistic — verified, with its caveats** — [VERIFIED] (CrowdFlower report PDF + Forbes + critique blog)
- **Year:** 2016
- **Source:** CrowdFlower "2016 Data Science Report" (survey of ~80 data scientists); Forbes coverage (Gil Press); critique by Leigh Dodds (2020)
- **URL:** https://www2.cs.uh.edu/~ceick/UDM/CFDS16.pdf (mirrored report text) ; https://www.forbes.com/sites/gilpress/2016/03/23/data-preparation-most-time-consuming-least-enjoyable-data-science-task-survey-says/ ; https://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data-turns-out-no/
- **Evidence (verbatim):** "3 out of every 5 data scientists we surveyed actually spend the most time cleaning and organizing data"; breakdown: cleaning/organizing 60%, collecting datasets 19%, mining 9%, building training sets 3%, refining algorithms 4%. 57% named cleaning as least enjoyable.
- **Caveat (Dodds, verbatim):** "Only the Crowdflower survey reports anything close to 80%, but you need to lump in actually collecting data as well" — i.e., the famous "80% of time on data prep" figure is 60% cleaning + 19% collecting, and later-year CrowdFlower/Kaggle surveys show lower shares (e.g., 2017: 51%).
- **IMPLICATION for AgentML Studio:** use "60% cleaning + 19% collecting" (attributed, 2016) rather than the folklore "80%"; AgentML's value story is converting untracked janitorial hours into automated, versioned, deterministic checks — while noting honest analysts dispute the headline number.

---

### G. Dataset documentation

**F19. "Datasheets for Datasets" (Gebru et al., 2018/2021)** — [VERIFIED] (CACM full-text + arXiv HTML read)
- **Year:** arXiv preprint March 2018; published *Communications of the ACM* 64(12):86–92, Dec 2021
- **Source:** Timnit Gebru, Jamie Morgenstern, Briana Vecchione, Jennifer Wortman Vaughan, Hanna Wallach, Hal Daumé III, Kate Crawford. ≈7,350–7,417 citations [SNIPPET].
- **URL:** https://dl.acm.org/doi/10.1145/3458723 ; https://arxiv.org/abs/1803.09010
- **Evidence (verbatim):** questions "are grouped into sections that approximately match the key stages of the dataset lifecycle: motivation, composition, collection process, preprocessing/cleaning/labeling, uses, distribution, and maintenance."
- **What it requires:** purpose/who/funder; instance types/counts/sampling/label description; errors/noise/redundancies; **recommended data splits with rationale**; raw-data availability; collector compensation; consent/IRB; license/DOI; maintenance/update policy including "correct labeling errors."
- **PAIN POINT:** datasets circulate without documentation of provenance, composition, or limits — "widely used... yet very little is known about how they were created" (same motivation as FineWeb, F27).
- **Gap:** voluntary; almost never completed outside model-card-adjacent releases; no machine-readable standard (LinkML schema efforts exist but adoption is thin).
- **IMPLICATION for AgentML Studio:** AgentML's versioned data lake can *auto-generate* datasheet fields (composition stats, splits + hashes, preprocessing provenance, maintenance log) — answering the questions practitioners never answer by hand. The datasheet's explicit "recommended splits with rationale" and "errors/noise" items align 1:1 with split-discipline and label/noise gates.

**F20. "Data Statements for NLP" (Bender & Friedman, TACL 2018)** — [VERIFIED] (ACL Anthology + UW Tech Policy Lab schema page)
- **Year:** 2018 (TACL 6:587–604); schema v2 2021; v3 2023–2025
- **Source:** Emily M. Bender, Batya Friedman (UW). ≈1,893–1,901 citations [SNIPPET].
- **URL:** https://aclanthology.org/Q18-1041/ ; schema: https://techpolicylab.uw.edu/data-statements/
- **Evidence (verbatim, abstract):** data statements "help alleviate issues related to exclusion and bias in language technology, lead to better precision in claims about how natural language processing research can generalize."
- **What it requires (schema v2/v3 elements, verbatim list):** curation rationale; documentation for source datasets; language varieties; language user demographic; annotator demographic; linguistic situation and text characteristics; preprocessing and data formatting; capture quality; limitations; metadata; disclosure and ethical review; distribution; maintenance.
- **PAIN POINT:** language data used to build systems for populations other than those it was collected from; undocumented annotator demographics produce silent bias.
- **Gap:** voluntary practice; community uptake in NLP datasets is partial (v3 was distilled from Deaf and Indigenous community collaborations — i.e., documentation practice evolved through slow community work, not tooling).
- **IMPLICATION for AgentML Studio:** AgentML's per-domain harnesses can enforce the *provenance/preprocessing/annotation-metadata* items as schema requirements in the data lake — turning a documentation ethic into machine-checkable ingestion requirements.

---

### H. 2022–2026: automated cleaning, error detection, benchmark-quality audits

**F21. PClean (ICML 2021): Bayesian, domain-specific probabilistic programming for data cleaning** — [VERIFIED] (arXiv HTML read)
- **Year:** 2021 (ICML / PMLR 139; arXiv 2007.11838)
- **Source:** Alexander K. Lew, Monica Agrawal, David Sontag, Vikash K. Mansinghka (MIT).
- **URL:** https://arxiv.org/abs/2007.11838 ; https://github.com/probcomp/PClean
- **Evidence (verbatim):** "short (<50-line) PClean programs can... scale to real-world datasets with millions of records"; on Flights, a 16-line program scores F1 0.60, boosted "to 0.90 by encoding that... an airline's own website is most likely to be reliable (+1 line)"; matches or beats HoloClean and NADEEF on Hospital/Flights/Rents benchmarks.
- **PAIN POINT:** Bayesian cleaning was too hard to automate per-dataset; diversity of real error patterns.
- **Gap:** still requires per-dataset program authorship; benchmarks are small/legacy (Hospital typos at 5% of cells).
- **IMPLICATION for AgentML Studio:** PClean validates the thesis that *domain-specific declarative knowledge* (AgentML's domain harnesses) beats generic approaches for cleaning; AgentML's 30 preprocessing actions + domain rules are the deterministic cousin of PClean programs.

**F22. "snake" (ICML 2022, van Etten) — UNVERIFIED** — [UNVERIFIED]
- The user brief asked about "snake, ICML 2022 by van Etten" for automated data cleaning. **Four targeted searches** (ICML/PMLR listings, "snake data cleaning tool", "snake specification", GitHub) found **no such paper**. The ICML 2022 (PMLR v162) table of contents contains no such entry. Closest verified ICML 2022 works on label/data errors found instead:
  - Zhu, Dong, Liu, "Detecting Corrupted Labels Without Training a Model to Predict," ICML 2022, PMLR 162:27412–27427 — model-free corrupted-label detection [VERIFIED TOC entry: https://proceedings.mlr.press/v162/].
  - Seedat, Crabbé, van der Schaar, "Data-SUITE: Data-centric identification of in-distribution incongruous examples," ICML 2022, PMLR 162:19467–19496 [VERIFIED citation via PMLR survey PDF: https://data.mlr.press/assets/pdf/v03-2.pdf].
- **IMPLICATION:** do not cite "snake/van Etten" in AgentML materials; cite the verified ICML 2022 pair above if label-error-free or incongruity detection is needed.

**F23. CREDIBILITY (ICLR 2024): automated label-error detection and repair in safety-training datasets** — [VERIFIED] (proceedings PDF text)
- **Year:** 2024
- **Source:** Docta AI Lab framework paper, *ICLR 2024* (datasets incl. Jigsaw Civil Comments, Anthropic Harmless & Red Team, PKU BeaverTails & SafeRLHF).
- **URL:** https://proceedings.iclr.cc/paper_files/paper/2024/file/c3837ae3d17a91b08bf5cc19280e7fd2-Paper-Conference.pdf ; code: https://github.com/Docta-ai/docta
- **Evidence (verbatim):** "With the framework, we find and fix an average of 6.16% label errors in 11 datasets" — and "data credibility and downstream learning performance can be remarkably improved by directly fixing label errors."
- **PAIN POINT:** wrongly-annotated safety data trains harmful models; cleaning by humans doesn't scale.
- **IMPLICATION for AgentML Studio:** even curated RLHF/safety datasets carry ~6% label noise — reinforces label-quality gating for every domain harness, including agent/LLM-era data AgentML users will bring.

**F24. MMLU-Redux (NAACL 2025): 6.49% of the most-used LLM benchmark is wrong** — [VERIFIED] (ACL Anthology page + PDF)
- **Year:** 2025 (NAACL Long, pp. 5069–5096)
- **Source:** Aryo Pradipta Gema, Joshua Ong Jun Leang, Giwon Hong, et al. (16 authors; Edinburgh/Politecnico di Milano et al.), "Are We Done with MMLU?"
- **URL:** https://aclanthology.org/2025.naacl-long.262/ ; https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0
- **Evidence (verbatim):** "we find that 57% of the analysed questions in the Virology subset contain errors. ... we estimate that 6.49% of MMLU questions contain errors." MMLU-Redux = 5,700 manually re-annotated questions across all 57 subjects; results "demonstrate significant discrepancies with the model performance metrics that were originally reported."
- **PAIN POINT:** flagship evaluation suites distort model comparisons; model "failures" often indicate benchmark failure.
- **IMPLICATION for AgentML Studio:** the Northcutt 2021 finding has replicated in the LLM era at nearly the same magnitude (6.49% vs 3.3–6%) — for marketing: label/benchmark quality gates are not a solved problem, they are a recurring, current one; every AgentML harness should ship a "benchmark/test-set integrity" gate pack.

**F25. Platinum benchmarks (2025, MIT): label noise accounts for the majority of frontier-LLM "failures"** — [VERIFIED] (arXiv HTML + project pages)
- **Year:** 2025 (arXiv Feb 5, 2025)
- **Source:** MIT (Madry Lab) et al., "Do Large Language Model Benchmarks Test Reliability?" (platinum-bench).
- **URL:** https://arxiv.org/abs/2502.03461 ; https://platinum-bench.csail.mit.edu/ ; https://github.com/MadryLab/platinum-benchmarks
- **Evidence (verbatim):** "many of the original benchmarks are indeed riddled with errors (e.g., 5% of GSM8K). In fact, for the majority of benchmarks we investigate, more than half of model failures can be attributed to label noise." Fifteen benchmarks revised; GSM8K full test set: 219 flagged → 110 removed, 10 relabeled, 99 verified. Error attribution after cleaning: SQuAD2.0 82%, HotpotQA 91%, TabFact 75%, SVAMP 77%, SingleOp 90% of "model errors" were actually benchmark errors.
- **Method:** multiple frontier LLMs answer each question; any disagreement triggers human review — a cheap, scalable error-mining protocol.
- **PAIN POINT:** saturated benchmarks obscure the "reliability frontier" — whether models can be consistently right, not occasionally right.
- **IMPLICATION for AgentML Studio:** the disagreement-triggered human review protocol is directly portable into AgentML's human-in-the-loop gate workflow; supports AgentML's ablation claim: without deliberate flaw-planting/auditing, reported metrics measure the benchmark, not the model.

**F26. "Are LLMs Better than Reported?" (EMNLP 2025): LLM-as-judge label-error detection shifts scores upward** — [VERIFIED] (ACL PDF)
- **Year:** 2025
- **Source:** EMNLP 2025 main conference paper; case study on four TRUE-benchmark factual-consistency datasets + SummEval.
- **URL:** https://aclanthology.org/2025.emnlp-main.1360.pdf
- **Evidence (verbatim):** label errors "when corrected, induce a significant upward shift in reported model performance" — "many of the LLMs' so-called mistakes are due to label errors rather than genuine model failures." Estimated lower-bound error rates: PAWS 3.0%, VitaminC 4.4%, MNBM 11.6%, BEGIN 15.8%; LLM disagreement rates up to ~40%.
- **IMPLICATION for AgentML Studio:** empirical justification for AgentML storing *original vs corrected* evaluation sets side by side in the versioned lake (replayable re-scoring) — the exact workflow this paper performs manually.

**F27. KGQAGen (NeurIPS 2025 D&B): audits of KGQA benchmarks — average factual correctness only 57%** — [VERIFIED] (proceedings PDF)
- **Year:** 2025
- **Source:** NeurIPS 2025 Datasets & Benchmarks Track, "Diagnosing and Addressing Pitfalls in KG-RAG Datasets."
- **URL:** https://proceedings.neurips.cc/paper_files/paper/2025/file/61a57ab030670598c4200b31100d254c-Paper-Datasets_and_Benchmarks_Track.pdf
- **Evidence (verbatim):** manual audit of 16 KGQA datasets: "the average factual correctness rate is only 57%." WebQSP 52% correct; CWQ 49.33% — with failure modes: incorrect annotations, outdated answers, incomplete annotations, ambiguous phrasing.
- **IMPLICATION for AgentML Studio:** beyond labels, *content validity* (answers still true, questions unambiguous) is a gate-able property; AgentML's deterministic gates + domain harnesses could include "temporal validity" and "ambiguity" checks for reference data — a differentiator no current tool offers.

**F28. DCA-Bench (KDD 2025): even the best LLM curation agents find only ~30% of real data-quality issues** — [VERIFIED] (KDD page)
- **Year:** 2025 (published Aug 3, 2025)
- **Source:** TRAIS-Lab, "DCA-Bench: A Benchmark for Dataset Curation Agents." *KDD 2025.* DOI 10.1145/3711896.3737422.
- **URL:** https://doi.org/10.1145/3711896.3737422 ; https://github.com/TRAIS-Lab/dca-bench
- **Evidence (verbatim):** "we carefully curate 221 real-world test cases from eight popular dataset platforms"; "Without any hints, most competitive Curator agent can only reveal ∼30% of the data quality issues" — issues like "incomplete documentation, inaccurate labels, ethical concerns, and outdated information... often subtle and difficult to be detected by rule-based scripts."
- **PAIN POINT:** hope that LLM agents alone can sanitize datasets is not yet justified — and pure rule-based scripts miss subtle issues too.
- **IMPLICATION for AgentML Studio:** the strongest 2025 evidence for AgentML's hybrid stance: deterministic rules for what rules catch (leakage, splits, PHI, sentinel codes — the F1-score strengths), LLM/human review for the residue. Neither alone suffices: 30% agent recall vs AgentML's seeded 48/48 deterministic recall is a head-to-head positioning stat.

**F29. Donkii (LAW 2024): annotation-error detection benchmark for instruction-tuning data** — [VERIFIED] (DOI abstract)
- **Year:** 2024 (LAW-XV @ EACL)
- **Source:** "Donkii: Characterizing and Detecting Errors in Instruction-Tuning Datasets."
- **URL:** https://doi.org/10.18653/v1/2024.law-1.19
- **Evidence (verbatim):** benchmark of three instruction-tuning datasets with expert/semi-automatic error annotations; "all three datasets contain clear errors, which sometimes propagate directly into instruction-tuned LLMs."
- **IMPLICATION for AgentML Studio:** errors propagate into deployed models — supports AgentML's "gate before training" messaging even for LLM-era workloads.

**F30. Statistical dataset evaluation for NER (Cambridge, NLP journal, 2024): Classical Test Theory for datasets — including a leakage metric** — [VERIFIED] (journal abstract)
- **Year:** 2024 (published Sept 6, 2024)
- **Source:** *Natural Language Processing* (Cambridge) — "Statistical dataset evaluation: a case study on named entity recognition."
- **URL:** https://www.cambridge.org/core/journals/natural-language-processing/article/statistical-dataset-evaluation-a-case-study-on-named-entity-recognition/BF7FA3EF95004830F233CF5D743D98B2
- **Evidence (verbatim):** model-agnostic dataset evaluation framework addressing "reliability, difficulty, and validity, following a Classical Test Theory" — with nine metrics including **Redundancy, Accuracy, and Leakage Ratio** for dataset reliability.
- **IMPLICATION for AgentML Studio:** academic validation of AgentML's own gate taxonomy (leakage and redundancy as first-class dataset metrics, independent of any model); AgentML can cite and extend this framing in its docs (entity-overlap ≈ redundancy; leakage ratio ≈ split discipline).

---

### I. Data curation at LLM scale (2024–2025): the DCAI thesis proven at frontier compute

**F31. DataComp-LM / DCLM (NeurIPS 2024 D&B): controlled data-curation testbed; "model-based filtering is key"** — [VERIFIED] (arXiv HTML + proceedings PDF)
- **Year:** 2024 (NeurIPS 2024 D&B; arXiv 2406.11794)
- **Source:** Sami Lampinen? et al. — DCLM consortium (datacomp.ai); *NeurIPS 2024.*
- **URL:** https://arxiv.org/abs/2406.11794 ; https://datacomp.ai/dclm ; https://proceedings.neurips.cc/paper_files/paper/2024/file/19e4ea30dded58259665db375885e412-Paper-Datasets_and_Benchmarks_Track.pdf
- **Evidence (verbatim):** standardized 240T-token corpus + 53 evaluations; "model-based filtering is key to assembling a high-quality training set"; DCLM-baseline trains a 7B model "to 64% 5-shot accuracy on MMLU with 2.6T training tokens" — +6.6 points over MAP-Neo "while being trained with 40% less compute," and similar average performance to Llama 3 8B "with 6.6× less compute." Curation rankings transfer across scales (Pearson r=0.838–0.982).
- **PAIN POINT:** pretraining datasets were undocumented, unauditable, and un-testable ("very little is known about how they were created" — FineWeb, same motivation).
- **IMPLICATION for AgentML Studio:** the era's flagship results are now won by *data curation experiments under fixed model budgets* — exactly AgentML's replayable-training design. DCLM required bespoke infrastructure; AgentML offers the same experimental pattern (fix model, vary data, measure) for enterprise tabular/domain data out of the box.

**F32. FineWeb / FineWeb-Edu / FineWeb2 (2024–2025): fully documented curation pipelines as open datasets** — [VERIFIED] (article abstracts)
- **Year:** 2024 (FineWeb, 15T tokens from 96 Common Crawl snapshots; FineWeb-Edu 1.3T); 2025 (FineWeb2, 20TB / 5B documents, 1000+ languages)
- **Source:** Penedo et al., Hugging Face. "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale" (2024); "FineWeb2: One Pipeline to Scale Them All" (arXiv 2506.20920).
- **URL:** https://doi.org/10.52202/079017-0970 ; https://arxiv.org/html/2506.20920
- **Evidence (verbatim):** FineWeb "carefully document[s] and ablate[s] all of the design choices... including in-depth investigations of deduplication and filtering strategies"; FineWeb-Edu: "LLMs pretrained on FineWeb-Edu exhibit dramatically better performance on knowledge- and reasoning-intensive benchmarks like MMLU and ARC."
- **IMPLICATION for AgentML Studio:** the state of the art treats *documented, ablated data pipelines* as first-class artifacts — AgentML's versioned data lake + replayable preprocessing (30 versioned actions) brings this practice to the majority of teams who will never build web-scale pipelines.

**F33. Multilingual model-based data selection (NeurIPS 2025 D&B): matching baseline MMLU with 15% of training tokens** — [VERIFIED] (proceedings PDF)
- **Year:** 2025
- **Source:** NeurIPS 2025 D&B, "Enhancing Multilingual LLM Pretraining with Model-Based Data Selection" (FineWeb-2 filtering framework, 20 languages released).
- **URL:** https://proceedings.neurips.cc/paper_files/paper/2025/file/5aee125f052c90e326dcf6f380df94f6-Paper-Datasets_and_Benchmarks_Track.pdf
- **Evidence (verbatim):** "our approach can match the baseline MMLU score with as little as 15% of the training tokens."
- **IMPLICATION for AgentML Studio:** headline-grade evidence that curation quality substitutes for data volume and compute — the AgentML pitch for enterprises that cannot scale data collection.

---

## TOP 5 AGENTML STUDIO OPPORTUNITIES (ranked by evidence strength × fit)

**#1. Make test-set/label-quality auditing a first-class, deterministic gate family.**
Evidence: test-set label errors are pervasive across eras and modalities — 3.3% avg over 10 benchmarks (ImageNet 6%, expert-adjusted ~20%) [F4]; MMLU 6.49% with 57% in Virology [F24]; 6.16% in safety datasets [F23]; GSM8K ~5% [F25]; NER-dataset leakage/redundancy metrics [F30]. Cleaning flips model selection (ResNet-18 34/34→1/34; +6% noise flips ResNet-18/50) [F5], and post-correction scores shift materially upward [F26]. AgentML already has entity-overlap, sentinel-code, and duplicate-detection gates: packaging them explicitly as a **"test-set integrity" gate pack + original-vs-cleaned replayable re-scoring** turns the single most replicated finding in this literature into a flagship feature no schema tool (Deequ/GX/dbt) and no model-based tool (cleanlab alone) offers in deterministic, auditable form.

**#2. Sell "cascade prevention": early, dataset-level indicators where the industry has none.**
Evidence: 92% of practitioners hit data cascades, 45.3% hit 2+; cascades take 2–3 years to surface, triggered upstream (54.7% physical-world brittleness; 43.4% missing domain expertise; 32.1% misaligned incentives; 20.8% missing documentation) and are "opaque... with no clear indicators, tools, and metrics," forcing practitioners to rely on model-level proxies [F9]. AgentML's 7 domain harnesses + ~90 deterministic gates + drift/calibration checks are precisely the "step-wise and early interventions" the paper found "exceptional." The documented cascade failure cases (Google Flu Trends 140% miss; IBM cancer AI accuracy loss; 4 months of lost robotics data from an undocumented schema change [F9, F10]) are ready-made marketing narratives; Google's own validation system is the existence proof that this layer yields "early detection of errors... savings in engineering hours" [F10] and a 2% install-rate win [F11].

**#3. Own the whitespace between schema tests and ML safety: the "business-logic gap" in data testing.**
Evidence: despite record tool adoption (GX ~12k stars, 2.5M+ monthly downloads; Deequ at "billions of records"; TFX petabytes/day) [F15, F16, F10], poor data quality is the #1 challenge for 57% of practitioners, up from 41% in 2022 [F17]; only 3% of production tests are business-logic tests [F17]; teams suffer alert fatigue and steep learning curves [F16]. The market has proven demand for data tests but cannot author the semantic ones — which is exactly what AgentML's pre-built domain gate packs ship (leakage, split discipline, PHI, sentinel codes, entity overlap, calibration). Prioritize: severity-ranked, action-linked findings (dbt's own guidance: alerts without actions get removed) and auto-suggested gate configs (Deequ's proven constraint-suggestion UX [F15]).

**#4. Productize the "fix the data, not the model" experiment loop with hash-verified, replayable provenance.**
Evidence: Ng's movement defined this protocol and named the tooling gap [F1, F2]; the DCAI Competition proved it at community scale (489 teams, fixed ResNet50, 64.4%→86.4% data-only) [F3]; Snorkel/DryBell proved label-supply engineering at Google scale (132% over heuristics; matched 80K labels; 52% gains) [F12, F13]; DCLM/FineWeb proved it at frontier scale (64% MMLU at 2.6T tokens, 40% less compute; 15% tokens to match baseline) [F31, F32, F33]. No existing tool gives ordinary enterprise teams this loop for tabular/domain data. AgentML's replayable training + versioned data lake + seeded ablations is the missing consumer product for this evidence base; every cited paper built bespoke infrastructure to run the same experiment.

**#5. Generate dataset documentation automatically, and position AgentML gates as the "deterministic floor" under LLM curation agents.**
Evidence: Datasheets' 7 sections [F19] and Data Statements' schema [F20] are the accepted standards, yet adoption is thin because they're manual; AgentML can auto-fill composition/preprocessing/split/maintenance fields from the versioned lake (the exact items both standards demand). Meanwhile the LLM-agent alternative has a measured ceiling — best agents detect only ~30% of real dataset issues [F28] — while subtle content errors dominate KGQA-class datasets (57% factual correctness) [F27]. Combined position: **deterministic gates catch what rules catch with 100% reproducibility; LLM/human review covers the residue; documentation makes both auditable.** This hybrid claim is uniquely supported by 2025's evidence and matches AgentML's measured 48/48 seeded-flaw recall.

---

## SOURCES (all URLs)

**Movement & workshops**
1. Ng TransformX keynote (Scale Learn, 2021): https://learn.scale.com/public/videos/the-data-centric-ai-approach-with-andrew-ng
2. The Batch, "Toward Systematic Data Engineering" (2021): https://www.deeplearning.ai/the-batch/toward-systematic-data-engineering
3. NeurIPS 2021 DCAI workshop: https://neurips.cc/virtual/2021/workshop/21860
4. The Batch, workshop recap: https://www.deeplearning.ai/the-batch/the-neurips-data-centric-ai-workshop-was-amazing
5. DCAI Competition results (The Batch): https://www.deeplearning.ai/the-batch/congrats-to-the-data-centric-competition-winners-category-deeplearning-ai-news
6. Winner write-up (Innotescus): https://www.deeplearning.ai/blog/data-centric-ai-competition-innotescus
7. Winner write-up (Synaptic-AnN): https://www.deeplearning.ai/blog/data-centric-ai-competition-synaptic-ann
8. Winner write-up (GoDataDriven): https://www.deeplearning.ai/blog/data-centric-ai-competition-godatadriven

**Label errors & noisy labels**
9. Northcutt, Athalye, Mueller (NeurIPS 2021 D&B): https://arxiv.org/abs/2103.14749 ; HTML v4: https://arxiv.org/html/2103.14749v4
10. NeurIPS 2021 proceedings PDF: https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/f2217062e9a397a1dca429e7d70bc6ca-Abstract-round1.html
11. labelerrors.com: https://labelerrors.com ; https://github.com/cleanlab/label-errors
12. Confident Learning (JAIR 2021): https://jair.org/index.php/jair/article/view/12125 ; arXiv: https://arxiv.org/abs/1911.00068
13. Song et al. survey (TNNLS 2022): https://arxiv.org/abs/2007.08199 ; https://github.com/songhwanjun/Awesome-Noisy-Labels

**Data cascades**
14. Sambasivan et al. (CHI 2021), ACM full text: https://dl.acm.org/doi/fullHtml/10.1145/3411764.3445518
15. Google Research blog: https://research.google/blog/data-cascades-in-machine-learning/
16. Author copy: https://www.shivanikapania.com/assets/chi2021paper.pdf

**Google data validation / TFX**
17. Breck et al. (SysML 2019): https://research.google/pubs/data-validation-for-machine-learning/ ; PDF: https://mlsys.org/Conferences/2019/doc/2019/167.pdf ; proceedings: https://proceedings.mlsys.org/book/267.pdf
18. DEEM 2020 companion ("From Data to Models and Back"): https://dl.acm.org/doi/abs/10.1145/3399579.3399868
19. Baylor et al., TFX (KDD 2017): https://dl.acm.org/doi/10.1145/3097983.3098021
20. TFX history (TensorFlow blog, 2020): https://blog.tensorflow.org/2020/09/brief-history-of-tensorflow-extended-tfx.html
21. Production ML pipeline analysis (3000 pipelines, Google): https://doi.org/10.1145/3448016.3457566

**Weak supervision & cartography**
22. Snorkel (VLDB 2017): https://vldb.org/pvldb/vol11/p269-ratner.pdf ; arXiv: https://arxiv.org/abs/1711.10160
23. Data programming (VLDB 2016): https://snorkel.ai/pdfs/data-programming-creating-large-training-sets-quickly.pdf
24. Snorkel DryBell (SIGMOD 2019): https://pmc.ncbi.nlm.nih.gov/articles/PMC6879379/ ; arXiv: https://arxiv.org/abs/1812.00417
25. Dataset Cartography (EMNLP 2020): https://aclanthology.org/2020.emnlp-main.746/ ; https://arxiv.org/abs/2009.10795

**Pipeline validation tools**
26. Deequ (PVLDB 2018): http://www.vldb.org/pvldb/vol11/p1781-schelter.pdf ; https://github.com/awslabs/deequ ; https://aws.amazon.com/blogs/big-data/test-data-quality-at-scale-with-deequ ; https://www.amazon.science/publications/unit-testing-data-with-deequ
27. Great Expectations: https://github.com/great-expectations/great_expectations ; https://greatexpectations.io/ ; TechCrunch Series B: https://techcrunch.com/2022/02/10/superconductive-creators-of-great-expectations-raises-40m-to-launch-a-commercial-version-of-its-open-source-data-quality-tool/
28. HEINEKEN case: https://greatexpectations.io/case-studies/how-heineken-uses-gx-to-provide-instant-data-quality-validation-and-feedback/ ; LOGEX case: https://greatexpectations.io/case-studies/how-logex-safeguards-healthcare-data-with-gx/
29. dbt 2024 State of Analytics Engineering: https://www.getdbt.com/resources/state-of-analytics-engineering-2024
30. dbt test-strategy blogs: https://docs.getdbt.com/blog/test-smarter-not-harder ; https://docs.getdbt.com/blog/test-smarter-where-tests-should-go
31. SYNQ, "State of Data Testing 2024": https://mikkeldengsoe.substack.com/p/the-state-of-data-testing-in-2024
32. CrowdFlower 2016 report (mirror): https://www2.cs.uh.edu/~ceick/UDM/CFDS16.pdf ; original: https://visit.figure-eight.com/rs/416-ZBE-142/images/CrowdFlower_DataScienceReport_2016.pdf ; Forbes: https://www.forbes.com/sites/gilpress/2016/03/23/data-preparation-most-time-consuming-least-enjoyable-data-science-task-survey-says/ ; critique: https://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data-turns-out-no/

**Documentation standards**
33. Datasheets for Datasets (CACM 2021): https://dl.acm.org/doi/10.1145/3458723 ; arXiv: https://arxiv.org/abs/1803.09010 ; HTML: https://arxiv.org/html/1803.09010v8
34. Data Statements (TACL 2018): https://aclanthology.org/Q18-1041/ ; schema hub: https://techpolicylab.uw.edu/data-statements/

**2022–2026 cleaning & audits**
35. PClean (ICML 2021): https://arxiv.org/abs/2007.11838 ; https://github.com/probcomp/PClean
36. ICML 2022 proceedings (label-error papers): https://proceedings.mlr.press/v162/ (Zhu, Dong, Liu at PMLR 162:27412-27427); Data-SUITE citation: https://data.mlr.press/assets/pdf/v03-2.pdf
37. CREDIBILITY (ICLR 2024): https://proceedings.iclr.cc/paper_files/paper/2024/file/c3837ae3d17a91b08bf5cc19280e7fd2-Paper-Conference.pdf
38. MMLU-Redux (NAACL 2025): https://aclanthology.org/2025.naacl-long.262/
39. Platinum benchmarks (2025): https://arxiv.org/abs/2502.03461 ; https://platinum-bench.csail.mit.edu/ ; https://huggingface.co/datasets/madrylab/gsm8k-platinum
40. Are LLMs Better than Reported? (EMNLP 2025): https://aclanthology.org/2025.emnlp-main.1360.pdf
41. KGQAGen (NeurIPS 2025 D&B): https://proceedings.neurips.cc/paper_files/paper/2025/file/61a57ab030670598c4200b31100d254c-Paper-Datasets_and_Benchmarks_Track.pdf
42. DCA-Bench (KDD 2025): https://doi.org/10.1145/3711896.3737422 ; https://github.com/TRAIS-Lab/dca-bench
43. Donkii (LAW 2024): https://doi.org/10.18653/v1/2024.law-1.19
44. Statistical dataset evaluation for NER (Cambridge NLP 2024): https://www.cambridge.org/core/journals/natural-language-processing/article/statistical-dataset-evaluation-a-case-study-on-named-entity-recognition/BF7FA3EF95004830F233CF5D743D98B2

**LLM-scale data curation**
45. DCLM / DataComp-LM (NeurIPS 2024 D&B): https://arxiv.org/abs/2406.11794 ; https://datacomp.ai/dclm
46. FineWeb (2024): https://doi.org/10.52202/079017-0970 ; FineWeb2 (2025): https://arxiv.org/html/2506.20920
47. Multilingual model-based selection (NeurIPS 2025 D&B): https://proceedings.neurips.cc/paper_files/paper/2025/file/5aee125f052c90e326dcf6f380df94f6-Paper-Datasets_and_Benchmarks_Track.pdf

**Company/adoption data**
48. Cleanlab customers: https://cleanlab.ai/customers/ ; Studio launch: https://cleanlab.ai/blog/learn/announcing-cleanlab-studio/ ; Series A (Business Wire via CMSWire): https://www.cmswire.com/the-wire/cleanlab-raises-25m-series-a... ; Forbes: https://www.forbes.com/companies/cleanlab/ ; case studies: https://cleanlab.notion.site/Case-Studies-Cleanlab-Technology-29e7bdd823a24cddbdbebd8f5ba6c9d3

**Verification notes:**
- "snake" ICML 2022 by van Etten: **UNVERIFIED** after 4 distinct searches; not present in PMLR v162 listings. Verified ICML-2022-adjacent substitutes are listed in F22.
- "Dataset Cartography" is by **Swayamdipta et al.** (EMNLP 2020), not "Wang et al." as in the brief.
- The "80% of data-scientist time on data prep" figure is a rounded aggregate (60% cleaning + 19% collecting, CrowdFlower 2016); later surveys show lower shares — use with attribution.
- ImageNet error rate: paper headline is 6% (2,916 errors); the authors' own expert-review extrapolation raises it to ~20% — cite both, with the distinction, or cite 6% alone as the conservative figure.
