# FACT-BASED EVIDENCE REPORT: Data Leakage & Evaluation Pitfalls in Machine Learning
**Prepared for:** AgentML Studio (guardrailed data-science platform) — research subagent report
**Date compiled:** 2026-12-11 · **Scope:** leakage & evaluation-pitfall literature, 2001–2026
**Verification tags:** [VERIFIED] = primary source fetched/read; [SNIPPET] = confirmed via secondary source snippet only; [UNVERIFIED] = could not be confirmed to exist

---

## 1. Methodology

- **Search strategy.** Extensive `websearch` queries per assigned topic (leakage taxonomy, reproducibility surveys, metric-learning evaluation, time-series CV, backtest overfitting, duplicates/contamination, adversarial validation, nested CV, preprocessing leakage, 2024–2026 data-bug surveys), followed by `webfetch` of primary sources (ACM, Cell/PMC, arXiv HTML, JMLR, PMLR, MDPI, Springer, Nature, FastML, scikit-learn docs).
- **Primary-source rule.** Every quantitative claim below was traced to the primary paper wherever possible. Where only a secondary source could be read, the finding is tagged [SNIPPET] and the citing source is given.
- **Negative-result reporting.** One assigned reference could not be verified to exist (see F9); this is reported honestly rather than papered over. Where the mission brief's details differ from the verified record (e.g., venue of the Musgrave paper), the verified record is reported.
- **Tools.** All quotes ≤25 words, verbatim from fetched text.

---

## 2. Findings

### PART A — Foundational leakage literature

---

**F1. The foundational leakage paper: taxonomy, detection, and avoidance**
- **Year:** 2011 (KDD) / 2012 (TKDD, extended) · **Tag:** [VERIFIED]
- **Source:** Shachar Kaufman, Saharon Rosset, Claudia Perlich, Ori Stitelman, "Leakage in Data Mining: Formulation, Detection, and Avoidance," *ACM TKDD* 6(4), Article 15, Dec 2012 (KDD'11 version: pp. 556–563). ~617–834 citations.
- **URL:** https://dl.acm.org/doi/10.1145/2382577.2382579 · KDD'11: https://dl.acm.org/doi/10.1145/2020408.2020496
- **Evidence:** "Deemed 'one of the top ten data mining mistakes', leakage is the introduction of information about the data mining target that should not be legitimately available to mine from."
- **Key content (verbatim, from fetched text):**
  - Trivial example: a model using the target as input concludes "it rains on rainy days."
  - Famous examples: INFORMS 2008 pneumonia challenge (target embedded as special feature values; removal left traces — "a record with all condition codes missing"); KDD-Cup 2008 breast cancer (patient ID correlated with target); IJCNN 2011 Social Network Challenge winner "eventually uses some of the targets themselves for inference"; IBM "Websphere" high-entropy token example.
  - Taxonomy: **leakage in features** (no-time-machine violations) vs. **leakage in training examples** (non-IID/correlated records); links design-decision leakage in time series to "data snooping / dredging."
  - Prescriptions: **legitimacy tags** + **"learn-predict separation"** (time-stamped cut between train and evaluation); detection via "surprising" EDA patterns (e.g., "the 'patient id' is so strongly correlated with the target is surprising"), surprising post-model feature behavior, surprising overall performance vs. priors, and early in-field testing.
  - Critical caveat for detection: "these methods … all require some degree of domain knowledge."
  - Multi-leak warning: "Usually, where there is one leaking feature, there are more."
- **Pain point:** Leakage is subtle, pervasive, multi-source, and manual detection is domain-knowledge-bound — precisely why it persists 15 years later.
- **Existing solutions & gaps:** Kaufman et al. prescribe *practices* (tagging, separation) and *manual heuristics* (surprise-based EDA); no automated screening tool is proposed. Gap: deterministic, tool-driven implementation of the "surprising single-feature signal" check.
- **Implication for AgentML Studio:** This is the direct intellectual ancestor of AgentML's **AUROC-based single-feature screens** — Kaufman's "is this feature *surprisingly* predictive?" is exactly what a per-feature AUROC sentinel screen operationalizes deterministically, removing the domain-knowledge bottleneck they identify.

---

**F2. The reproducibility-crisis synthesis: 294 papers, 8 leakage types**
- **Year:** 2023 · **Tag:** [VERIFIED]
- **Source:** Sayash Kapoor & Arvind Narayanan (Princeton), "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns* 4(9):100804, Sept 8, 2023. 2,122+ citations (Semantic Scholar).
- **URL:** https://www.cell.com/patterns/fulltext/S2666-3899(23)00159-9 · open full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/ · DOI: 10.1016/j.patter.2023.100804
- **Evidence:** "Our survey of prior reviews shows leakage affects 294 papers across 17 scientific fields."
- **Key verified facts:**
  - Survey of **22 prior review papers across 17 fields**, "collectively affecting 294 papers"; "data leakage is a pitfall in every single case"; authors call it "a lower bound."
  - **Eight-type taxonomy:** [L1] no clean train/test separation — L1.1 no test set, L1.2 pre-processing on train+test, L1.3 feature selection on train+test, **L1.4 duplicates**; [L2] illegitimate features (proxy of outcome); [L3] test set ≠ distribution of interest — **L3.1 temporal leakage, L3.2 non-independence between train/test samples, L3.3 sampling bias.**
  - **Civil-war case study:** of 12 papers with code+data, "errors in 4 of the 12 papers — exactly the 4 papers that claimed superior performance of complex ML models"; after fixing leakage, "complex ML models perform no better than baseline LR models … except Wang, where the difference between the AUC … drops from 0.14 to 0.01." Errors included: "Muchlinski et al. impute the training and test data together," "Colaresi and Mahmood and Wang incorrectly reuse an imputed dataset," "Kaufman et al. use proxies for the target variable."
  - **Also:** "9 of the 12 papers … included no significance tests or uncertainty quantification"; Blair & Sambanis' AUC 0.85 has bootstrapped 95% CI of 0.66–0.95.
  - **Mitigation proposed:** "model info sheets" — **21 questions** researchers must answer to justify absence of each leakage type.
  - Note on the mission's "aggregate accuracy inflation %": the paper reports per-case inflation (AUC gap 0.14 → 0.01 in Wang) and "wildly overoptimistic conclusions" in places, but **no single aggregate inflation percentage across all 294 papers** — that number does not exist in the paper.
- **Pain point:** Leakage is the *common denominator* of a cross-disciplinary reproducibility crisis; per-field reviews found majorities of papers affected (e.g., law: 156/171 papers in Medvedeva et al.'s review, per the authors' table).
- **Existing solutions & gaps:** Model info sheets are a *reporting* intervention — self-reported, paper-stage, unverifiable without code. Authors themselves note: "there are no systemic solutions that have been deployed for these failures."
- **Implication for AgentML Studio:** AgentML's screens map 1:1 onto Kapoor's taxonomy (single-feature AUROC → L2; entity/group splits → L3.2/L1.4; temporal checks → L3.1; split replay → L1.2/L1.3). AgentML converts the info sheet from a self-report into a **deterministic runtime check** — exactly the missing "systemic solution."

---

**F3. The running failure census (updated): 648 affected papers**
- **Year:** 2024 (update) · **Tag:** [VERIFIED]
- **Source:** Kapoor & Narayanan, running list "Data leakage causes reproducibility failures in ML-based science" (Princeton).
- **URL:** https://reproducible.cs.princeton.edu/
- **Evidence:** "We find 41 papers from 30 fields where errors have been found, collectively affecting 648 papers … (Table updated in May 2024)."
- **Pain point:** The affected-paper count more than doubled within a year of the Patterns paper; new fields (dermatology: "No train-test split; Duplicates across train-test split" in Abhishek et al. 2024) keep being added.
- **Existing solutions & gaps:** Census documents; does not detect anything by itself.
- **Implication for AgentML Studio:** Third-party ammunition for market-facing claims: an actively growing, curated corpus of documented failure cases that AgentML's screens are designed to catch.

---

**F4. REFORMS — consensus checklist (32 questions, 19 researchers)**
- **Year:** 2024 · **Tag:** [VERIFIED]
- **Source:** Kapoor, Cantrell, Peng, Pham, Bail, Gundersen, Hofman, Hullman, Lones, Malik, Nanayakkara, Poldrack, Raji, Roberts, Salganik, Serra-Garcia, Stewart, Vandewiele, Narayanan, "REFORMS: Consensus-based Recommendations for Machine-learning-based Science," *Science Advances* 10(18):eadk3452, May 1, 2024.
- **URL:** https://www.science.org/doi/full/10.1126/sciadv.adk3452 · https://reforms.cs.princeton.edu/
- **Evidence:** "It consists of 32 questions and a paired set of guidelines. REFORMS was developed on the basis of a consensus of 19 researchers."
- **Key content:** Eight modules (study design, computational reproducibility, data quality, data preprocessing, modeling, **data leakage**, results/interpretation, communication). The data-leakage module operationalizes Kapoor's taxonomy; the preprocessing module cites Vandewiele et al. (oversampling before splitting caused "widespread errors in pre-term birth detection").
- **Pain point:** Checklists are paper-submission artifacts; adherence is voluntary and unverifiable at submission.
- **Existing solutions & gaps:** Journals *could* require it; adoption is the open gap.
- **Implication for AgentML Studio:** REFORMS gives AgentML a field-validated checklist semantics to implement as executable invariants — "REFORMS, but enforced by the pipeline instead of promised by the author."

---

**F5. 2025 survey of leakage scenarios (test-to-train taxonomy, nested CV)**
- **Year:** 2025 · **Tag:** [VERIFIED]
- **Source:** L. Sasse, E. Nicolaisen-Sobesky, J. Dukart, S.B. Eickhoff, M. Götz, S. Hamdan, V. Komeyer, A. Kulkarni, J.M. Lahnakoski, B.C. Love, F. Raimondo, K.R. Patil, "Overview of leakage scenarios in supervised machine learning," *Journal of Big Data* 12:135, May 29, 2025.
- **URL:** https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01193-8
- **Evidence:** "ML pipelines may contain leakage typically resulting in overoptimistic performance estimates and failure to generalize to new data."
- **Key content:** User-centric taxonomy (test-to-train leakage via no separation, dependent samples, **pre-processing before splitting**, improper model selection); demonstration that ungrouped siblings in Human Connectome Project CV inflate prediction (grouping siblings lowers accuracy); prescribes nested CV ("any decision made on data requires … more data, that was not involved in making the decision"); documents the retracted youth-suicidality study (see F8).
- **Pain point:** Leakage occurs "in subtle ways which are difficult to pinpoint"; even experts and open-source code exhibit it.
- **Existing solutions & gaps:** The survey is educational; it does not ship tooling.
- **Implication for AgentML Studio:** Confirms demand for tool-enforced separation; the sibling example is a concrete spec case for AgentML's **entity/group split verification**.

---

**F6. Guiding questions for biological ML (Nature Methods)**
- **Year:** 2024 · **Tag:** [SNIPPET — citation confirmed via F5's reference list]
- **Source:** Bernett, Blumenthal, Grimm, Haselbeck, Joeres, Kalinina, et al., "Guiding questions to avoid data leakage in biological machine learning applications," *Nature Methods* 21(8):1444–1453, 2024.
- **URL:** cited in F5 (https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01193-8, ref. 30)
- **Evidence:** (title) "Guiding questions to avoid data leakage in biological machine learning applications."
- **Pain point:** Bio-ML field needed its own leakage guidance — field-specific variants keep being re-derived, echoing Kapoor's "each research community has independently rediscovered these pitfalls."
- **Implication for AgentML Studio:** Domain-specific checklists (biology, medicine, law…) are converging on the same checks; a domain-parameterized platform can serve all of them from one engine.

---

**F7. Label leakage in healthcare: the "no time machine rule" is not enough**
- **Year:** 2023 · **Tag:** [VERIFIED]
- **Source:** Sharon E. Davis, Michael E. Matheny, Suresh Balu, Mark P. Sendak, "A framework for understanding label leakage in machine learning for health care," *JAMIA* 31(1):274–280 (online Sept 5, 2023). DOI: 10.1093/jamia/ocad178.
- **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC10746313
- **Evidence:** "avoiding label leakage … requires more nuance than the common advice of applying 'no time machine rule.'"
- **Key content:** Three leakage types — **aggregation-based** (site-level; patient-level: "the same patient is represented in both training and validation datasets"), **timing-based** (e.g., diagnosis codes finalized weeks after discharge), **association-based** (deterministic proxies: a pneumothorax model where positives had visible chest tubes). Argues some apparent leaks (planned-procedure inputs) are *appropriate* depending on model cadence/perspective/applicability.
- **Pain point:** Leakage is not just temporal — proxy outcomes and partition-level contamination need explicit reasoning, which practitioners skip.
- **Existing solutions & gaps:** A *conceptual* framework; no automation.
- **Implication for AgentML Studio:** (1) validates entity-level (patient-level) split checks as a distinct, named failure class; (2) warns that sentinel screens should support domain-argument overrides ("this leak is intentional") — a guardrail AgentML should expose rather than hard-fail.

---

**F8. A retraction caused by leakage: the youth-suicidality model**
- **Year:** 2017 (paper) / 2023 (retraction-era commentary) · **Tag:** [SNIPPET — confirmed via F5 and F5's citations]
- **Source:** Just et al., "Machine learning of neural representations of suicide and emotion concepts identifies suicidal youth," *Nature Human Behavior* 1:911 (2017, later retracted); retraction-era analysis: Verstynen & Kording, "Overfitting to 'predict' suicidal ideation," *Nat Hum Behav* (2023); Dukart et al., *Nat Hum Behav* 5:431 (2021).
- **URL:** cited in F5 (https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01193-8, refs. 20, 31, 32)
- **Evidence (from F5):** "This paper was retracted because it relied on leakage-prone feature selection leading to an overfitted model." (The study had claimed 91% accuracy.)
- **Pain point:** Feature-selection leakage can carry a paper to *Nature Human Behavior* before collapse — top journals don't catch it.
- **Implication for AgentML Studio:** The strongest narrative case for pre-submission automated screening; a single deterministic feature-selection-ordering check would have flagged this class of error.

---

### PART B — Model-comparison malpractice & unfair evaluation

---

**F9. "Looking at the Baby, Not the Bathwater" — could not be verified to exist**
- **Year:** n/a · **Tag:** [UNVERIFIED]
- **Source searched for:** Oliveira, Kim, et al., "Looking at the Baby, Not the Bathwater," NeurIPS 2021 (as given in mission brief).
- **Result:** No paper with this title exists in arXiv's cs.LG (API query `ti:"Looking at the Baby"` → 0 results; `all:"bathwater" AND cat:cs.LG` → only 2 unrelated papers), nor on OpenReview (API search "bathwater" → only Schwartz & Stanovsky 2022 and Cinà et al. 2023). **The citation appears garbled; I refuse to fabricate its contents.**
- **Verified substitutes covering the same ground (statistical malpractice in model comparison):**
  1. **Liao, Taori, Raji, Schmidt — "Are We Learning Yet? A Meta-Review of Evaluation Failures Across Machine Learning," NeurIPS 2021 Datasets & Benchmarks.** URL: https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/757b505cfd34c64c85ca5b5690ee5293-Paper-round2.pdf · Meta-review of **107 survey papers**; taxonomy of internal/external validity failures: "comparisons to insufficient baselines or overfitting from test set re-use, both … invalidate claimed improvements"; documents contaminated data (see F19), BLEU score manipulations "of as much as 1.8 BLEU" vs a 0.14 BLEU #1-vs-#2 gap. [VERIFIED]
  2. **Marie, Fujita, Rubino — "Scientific Credibility of Machine Translation Research: A Meta-Evaluation of 769 Papers," ACL-IJCNLP 2021.** URL: https://aclanthology.org/2021.acl-long.566/ · Evidence: "An increasing number of MT evaluations exclusively rely on differences between BLEU scores … without performing any kind of statistical significance testing nor human evaluation, while at least 108 metrics claiming to be better than BLEU have been proposed." [VERIFIED]
  3. **Agarwal, Schwarzer, Castro, Courville, Bellemare — "Deep Reinforcement Learning at the Edge of the Statistical Precipice," NeurIPS 2021 (Outstanding Paper Award).** URL: https://arxiv.org/abs/2108.13264 · Evidence: results "compare point estimates … ignoring the statistical uncertainty implied by the use of a finite number of training runs"; shows conclusions flip under proper statistics (Atari 100k case study). [VERIFIED]
- **Pain point (all three):** bad baselines, no significance tests, non-comparable metrics, and point-estimate comparisons systematically distort which model "wins."
- **Implication for AgentML Studio:** Model-comparison hygiene (tuned baselines, seed-aware uncertainty, multiple-run statistics) belongs in the guardrail set alongside leakage screens — Musgrave (F10) shows inflated gains evaporate under fair tuning.

---

**F10. A Metric Learning Reality Check — claimed gains were evaluation artifacts**
- **Year:** 2020 · **Tag:** [VERIFIED] — **note: published at ECCV 2020, not ICML 2020 as given in the mission brief.**
- **Source:** Kevin Musgrave (Cornell Tech), Serge Belongie, Ser-Nam Lim (Facebook AI), *ECCV 2020*, LNCS 12370, pp. 681–699; arXiv:2003.08505 (Mar 2020).
- **URL:** https://arxiv.org/abs/2003.08505 · https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123700681.pdf
- **Evidence:** "We find flaws in the experimental methodology of numerous metric learning papers, and show that the actual improvements over time have been marginal at best."
- **Key verified numbers:**
  - Papers claimed "relative improvements exceeding 100% when compared with the contrastive loss, and nearing 50% when compared with the triplet loss" — traced to badly implemented baselines (the lifted-structure paper sampled N/2 pairs / N/3 triplets, and set the triplet margin to 1 "whereas the optimal value tends to be around 0.1"). Most papers "simply keep citing the low numbers."
  - With fair tuning, "the trend appears to be a relatively flat line" — 2006 losses ≈ 2019 losses.
  - Architecture confound alone: pretrained P@1 on CUB200 = 41.1 (GoogleNet), 51.1 (BN-Inception), 48.7 (ResNet50) — a ~10 pp swing unrelated to the proposed method.
  - Undisclosed trick: frozen BatchNorm "results in a 2 point performance boost on the CUB200 dataset" in one 2019 paper's code, unmentioned in the paper.
  - Practice: "The majority of papers … best test set accuracy … is reported. In other words, there is no validation set" — direct test-set feedback.
  - Remedy: cross-validated Bayesian hyperparameter tuning, class-disjoint 4-fold CV, 10 runs with confidence intervals, MAP@R metric.
- **Pain point:** Entire research subfield's progress curve was an artifact of unequal tuning budgets, confounded architectures, and test-set model selection.
- **Implication for AgentML Studio:** The canonical case that **fair-tuning + equal-budget evaluation must be enforced by infrastructure**, not left to authors. Supports AgentML's seeded, replayable evaluation design (identical budgets and protocols for all compared models).

---

**F11. Nested cross-validation is *necessary* — the canonical result**
- **Year:** 2010 · **Tag:** [VERIFIED]
- **Source:** Gavin C. Cawley & Nicola L. Talbot, "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation," *JMLR* 11(70):2079–2107.
- **URL:** https://www.jmlr.org/papers/v11/cawley10a.html
- **Evidence:** "the degradation in performance due to over-fitting the model selection criterion can be surprisingly large."
- **Key verified content:**
  - "the effects of this form of over-fitting are often of comparable magnitude to differences in performance between learning algorithms."
  - Section 5: "The scale of the bias observed on some data sets is much larger than the difference in performance between learning algorithms, and so one could easily draw incorrect inferences."
  - Measured bias (their benchmark table, internal-vs-external estimates): banana 0.140 pp, **breast cancer 1.190 pp**, diabetes 0.165 pp, flare-solar 0.189 pp, german 0.219 pp, heart 0.235 pp — i.e., up to ~1.2 pp of pure selection bias, on benchmarks where inter-algorithm gaps are often a fraction of a point.
  - Prescription: "treat both training and model selection together, as integral parts of the model fitting procedure and ensure they are never performed separately" — i.e., **nested CV**; the same data used to tune hyperparameters (or target-encode, or select features) cannot estimate the resulting model's performance.
- **Pain point:** Hyperparameter/tuning leakage — the most common "silent" evaluation bias in applied ML; scikit-learn's own docs cite this paper for nested CV.
- **Implication for AgentML Studio:** AgentML should treat "tuned and evaluated on the same folds" as a deterministic red flag (nested-CV verification), extending naturally to **target-encoding leakage**, which is the same failure class (statistics computed on data later used for evaluation).

---

**F12. scikit-learn's own measured demo of preprocessing leakage**
- **Year:** current documentation (feature verified Dec 2026) · **Tag:** [VERIFIED]
- **Source:** scikit-learn User Guide §12, "Common pitfalls and recommended practices" (data leakage section).
- **URL:** https://scikit-learn.org/stable/common_pitfalls.html
- **Evidence:** "The general rule is to never call `fit` on the test data."
- **Key verified numbers:** with pure-noise features (expected accuracy ≈ 0.5): `SelectKBest` on the full dataset before splitting → accuracy **0.76**; correct (fit on train only) → **0.50**. Scaling mistake example: MSE **62.80** (untransformed test) vs **0.90** (transformed). Rules: split first; `fit_transform` on train, `transform` on test; use Pipelines.
- **Pain point:** The most-used ML library documents that a single ordering mistake (scale/impute/select-features before split) inflates accuracy by 26 pp on pure noise — yet nothing stops users from making it.
- **Existing solutions & gaps:** `Pipeline` prevents it *if used correctly*; nothing audits an existing notebook/pipeline for the wrong order.
- **Implication for AgentML Studio:** Pipeline-order auditing (split-before-fit invariant) is a high-frequency, high-value deterministic check — AgentML's sentinel-code detection should flag `fit`-on-full-data patterns by static inspection, not just by outcome.

---

**F13. Adversarial validation: origin and measured use**
- **Year:** 2016 (verifiable written origin) · **Tag:** [VERIFIED] (Owen-Zhang attribution [UNVERIFIED])
- **Source:** Zygmunt Zając, "Adversarial validation, part one" (FastML, May 23, 2016) and "part two" (June 8, 2016); popularized by Zak Jost (KDnuggets, Feb 2020) with the IEEE-CIS Fraud Detection Kaggle case; academic extension: "An Improved Cross-Validated Adversarial Validation Method" (Springer, 2023).
- **URLs:** https://fastml.com/adversarial-validation-part-one · http://fastml.com/adversarial-validation-part-two/ · https://blog.zakjost.com/post/adversarial_validation · https://link.springer.com/chapter/10.1007/978-3-031-40283-8_29
- **Evidence:** "We propose a method … training a probabilistic classifier to distinguish train/test examples" (AUC ≈ 0.5 ⇒ same distribution).
- **Key verified numbers:** FastML Santander case: train/test indistinguishable, classifier AUC ≈ 0.50 ("logistic regression / AUC: 49.82%"); Numerai case: classifier AUC **0.87** → validation built from most-test-like training rows. Jost's fraud-detection case: adversarial AUC **0.917**, dropping to **0.906** after removing the leaky `TransactionDT` column.
- **Note:** the technique is often attributed to Kaggle grandmaster Owen Zhang (~2015, Kaggle forums); no canonical written source could be verified, so that attribution remains [UNVERIFIED]. The FastML posts are the earliest verifiable written description found.
- **Pain point:** Train/test distribution mismatch silently invalidates validation; practitioners had only eyeballing before this.
- **Implication for AgentML Studio:** Adversarial validation *is* a deterministic, automatable screen (train a classifier to separate train vs test; report AUROC + top distinguishing features). AgentML can run it by default — its output doubles as a **sentinel-feature detector** (the features that separate splits are often the leaks).

---

### PART C — Time-series evaluation pitfalls

---

**F14. Cross-validation for time series: the blocked-CV standard**
- **Year:** 2012 · **Tag:** [VERIFIED]
- **Source:** Christoph Bergmeir & José M. Benítez, "On the use of cross-validation for time series predictor evaluation," *Information Sciences* 191:192–213. ~1,964 citations (OpenAlex).
- **URL:** https://www.sciencedirect.com/science/article/pii/S0020025511006773 · DOI: 10.1016/j.ins.2011.12.028
- **Evidence:** "No practical consequences of the theoretical flaws were found during our study, but the use of cross-validation techniques led to a more robust model selection."
- **Key content:** Six model-selection procedures on synthetic + real series; recommendation: "the use of a blocked form of cross-validation for time series evaluation became the standard procedure, thus using all available information and circumventing the theoretical problems."
- **Pain point:** Practitioners either blindly apply K-fold CV (temporal leakage: "future data is used to predict the past") or waste data with a single holdout.
- **Implication for AgentML Studio:** Supports AgentML offering a **blocked/blocked-with-embargo split generator** as a default for timestamped data, alongside replayable splits.

---

**F15. When K-fold CV is actually valid for time series (the nuance)**
- **Year:** 2018 · **Tag:** [VERIFIED]
- **Source:** Bergmeir, Hyndman, Koo, "A note on the validity of cross-validation for evaluating autoregressive time series prediction," *Computational Statistics & Data Analysis* 120:70–83.
- **URL:** https://www.sciencedirect.com/science/article/pii/S0167947317302384 · DOI: 10.1007/s10994-020-05910-7 (sic; correct DOI for this paper: 10.1016/j.csda.2017.11.003) · free preprint: https://robjhyndman.com/papers/cv-wp.pdf
- **Evidence:** "for purely autoregressive models, the use of standard K-fold CV is possible provided the models considered have uncorrelated errors."
- **Pain point:** Blanket "never use CV on time series" is itself wrong in the ML-on-autoregressive-features regime — nuance matters for tooling defaults.
- **Implication for AgentML Studio:** A guardrail tool earns trust by encoding the *conditions* (uncorrelated residuals / stationary series), not blanket prohibitions — mirrors the honest-map philosophy of this report.

---

**F16. Large empirical comparison of time-series performance estimators**
- **Year:** 2020 · **Tag:** [VERIFIED]
- **Source:** Vitor Cerqueira, Luis Torgo, Igor Mozetič, "Evaluating time series forecasting models: an empirical study on performance estimation methods," *Machine Learning* 109:1997–2028.
- **URL:** https://link.springer.com/article/10.1007/s10994-020-05910-7
- **Evidence:** "when the time series are non-stationary, the most accurate estimates are produced by out-of-sample methods, particularly the holdout approach repeated in multiple testing periods."
- **Key numbers:** 174 real-world series (97 stationary, 77 non-stationary) + synthetic; blocked CV best for stationary series; **Rep-Holdout** (repeated out-of-sample with multiple testing periods) best for non-stationary; standard randomized K-fold worst.
- **Pain point:** "Currently, there is no consensual approach" — practitioners pick estimation methods that quietly leak.
- **Implication for AgentML Studio:** Empirical backing for split-recommendation logic keyed on stationarity tests; also validates "multiple testing periods" as replayable-split design.

---

**F17. Backtest overfitting & data snooping in finance (two-part finding)**
- **Year:** 2014 + 2017 · **Tag:** [VERIFIED]
- **Source:**
  - Bailey, Borwein, López de Prado, Zhu, "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance," *Notices of the AMS* 61(5):458–471, May 2014. URL: https://www.davidhbailey.com/dhbpapers/backtest-pseudo.pdf
  - Bailey, Borwein, López de Prado, Zhu, "The Probability of Backtest Overfitting," *Journal of Computational Finance* 20(4):39–69, 2017. URL: https://www.risk.net/journal-of-computational-finance/2471206/the-probability-of-backtest-overfitting · open: https://escholarship.org/content/qt4w1110bb/qt4w1110bb.pdf
- **Evidence (2014):** "if only five years of daily market data are available, and if 45 or more independent variations of a strategy are tried, it is more than likely that the best strategy selected … has a Sharpe ratio of 1.0 or better." Demonstrated a "seasonal" strategy with Sharpe **1.27** (PSR-stat 2.83, <1% probability of true SR ≤ 0) "despite the fact that no true seasonal effect exists" — on 1,000 days of *pure random walk*.
- **Evidence (2017):** PBO defined as "the conditional probability that this strategy underperforms the median OOS while remaining optimal IS"; "Standard statistical techniques … such as hold-out, tend to be unreliable … in the context of investment backtests."
- **Pain point:** Repeated evaluation against one historical path = selection bias under multiple testing; hold-out does not fix it because it ignores the number of trials.
- **Implication for AgentML Studio:** Quantifies *why* replayable, trial-counted evaluation matters: any platform that lets users re-evaluate against the same split repeatedly needs a trial ledger and overfitting-probability reporting (CSCV/PBO-style) — a natural extension of AgentML's replayable splits.

---

**F18. Multiple-testing inflation in factor research (finance's leakage analogue)**
- **Year:** 2016 · **Tag:** [VERIFIED]
- **Source:** Campbell R. Harvey, Yan Liu, Heqing Zhu, "…and the Cross-Section of Expected Returns," *Review of Financial Studies* 29(1):5–68.
- **URL:** https://academic.oup.com/rfs/article-abstract/29/1/5/1843824 · working paper: https://www.nber.org/system/files/working_papers/w20592/w20592.pdf
- **Evidence:** "We argue that a newly discovered factor today should have a t-statistic that exceeds 3.0."
- **Key numbers:** 313 papers, 316 factors catalogued; estimated >1,300 factors actually tried; "of the 296 published significant factors, 158 would be considered false discoveries under Bonferroni, 142 under Holm, 132 under BHY (1%), and 80 under BHY (5%)."
- **Pain point:** Standard significance thresholds are meaningless under massive unrecorded search.
- **Implication for AgentML Studio:** Generalizes beyond finance: any ML workflow iterating on one dataset needs search-aware significance (trial counts, corrected thresholds) — a guardrail feature directly transferable to AgentML's ablation reporting.

---

### PART D — Duplicates & test-set contamination

---

**F19. Duplicates in CIFAR: measured inflation from test-train overlap**
- **Year:** 2020 · **Tag:** [VERIFIED]
- **Source:** Björn Barz & Joachim Denzler, "Do We Train on Test Data? Purging CIFAR of Near-Duplicates," *Journal of Imaging* 6(6):41.
- **URL:** https://www.mdpi.com/2313-433X/6/6/41
- **Evidence:** "3.3% and 10% of the images from the test sets of these datasets have duplicates in the training set."
- **Key numbers:** CIFAR-100: 891 test images with training duplicates + 104 within-test duplicates; ResNet-110 error on the duplicate subset: **0% (CIFAR-10) / 2.9% (CIFAR-100)** vs **5.3% / 26.1%** on the full test set — near-perfect memorized scores. After replacing duplicates (ciFAIR): error rises on average **0.41 pp (CIFAR-10) / 2.73 pp (CIFAR-100)**, relative gap up to ~12–14% per model; rankings mostly preserved.
- **Pain point:** Benchmark scores on the most-used vision datasets were partly memorization; exact-duplicate removal is insufficient (near-duplicates dominate).
- **Implication for AgentML Studio:** Concrete validation of **duplicate/near-duplicate train-test overlap screens** — the deterministic check with one of the cleanest measured effect sizes in this literature.

---

**F20. Fresh test sets: accuracy drops of 11–14 pp on ImageNet (with a caveat)**
- **Year:** 2019 · **Tag:** [VERIFIED]
- **Source:** Benjamin Recht, Rebecca Roelofs, Ludwig Schmidt, Vaishaal Shankar, "Do ImageNet Classifiers Generalize to ImageNet?" *ICML 2019*, PMLR 97:5389–5400.
- **URL:** https://proceedings.mlr.press/v97/recht19a.html
- **Evidence:** "accuracy drops of 3% - 15% on CIFAR-10 and 11% - 14% on ImageNet."
- **Key nuance (honest reporting):** the drop "amounts to approximately five years of progress," but the authors attribute it to slightly **harder images**, not adaptive overfitting: "accuracy drops are not caused by adaptivity, but by the models' inability to generalize to slightly 'harder' images."
- **Pain point:** Test-set brittleness: minute changes in data-collection minutiae move headline accuracy by >10 pp — enough to invalidate "human-level" claims.
- **Implication for AgentML Studio:** Supports sensitivity/robustness screens (evaluate on perturbed re-splits of the test data); also a caution for AgentML's own claims: distribution sensitivity means any evaluation claim must specify the exact sampling protocol (which replayable splits provide).

---

**F21. Test-train overlap in open-domain QA: 61 pp performance gap**
- **Year:** 2021 · **Tag:** [VERIFIED]
- **Source:** Lewis, Perez, Piktus, et al., "Question and Answer Test-Train Overlap in Open-Domain Question Answering Datasets," EACL 2021, pp. 1000–1008.
- **URL:** https://aclanthology.org/2021.eacl-main.86.pdf
- **Evidence:** "30% of test-set questions have a near-duplicate paraphrase in their corresponding train sets. In addition … 60–70% of answers … also present in the train sets."
- **Key numbers:** answer overlap: NQ 63.6%, TriviaQA 71.7%, WebQuestions 57.9%; question overlap: 32.5%/33.6%/27.5%; "mean absolute performance difference of 61% between repeated and non-repeated data."
- **Pain point:** Benchmark headline numbers conflate memorization and generalization.
- **Implication for AgentML Studio:** Overlap-stratified score reporting (score on seen-like vs. unseen-like subsets) is a deterministic, high-contrast diagnostic AgentML can automate.

---

**F22. Train-test leakage in zero-shot IR: 69% of Robust04 queries have near-duplicates in MS MARCO**
- **Year:** 2022 · **Tag:** [VERIFIED]
- **Source:** Maik Fröbe, Christopher Akiki, Martin Potthast, Matthias Hagen, "How Train–Test Leakage Affects Zero-Shot Retrieval," *SPIRE 2022*, LNCS 13617, pp. 147–161.
- **URL:** https://link.springer.com/chapter/10.1007/978-3-031-20643-6_11
- **Evidence:** "69% of the Robust04 queries have near-duplicates in MS MARCO/ORCAS."
- **Key content:** Training on leaked-similar queries "can improve effectiveness and even change the ranking of systems," though effects shrink as leakage becomes realistic-scale.
- **Implication for AgentML Studio:** Leakage changes not just scores but *system rankings* — supporting AgentML's positioning that guardrails protect comparative claims, not just absolute numbers.

---

**F23. LLM-era contamination: measured inflation up to 14 pp**
- **Year:** 2024 · **Tag:** [VERIFIED]
- **Source:** An Open-Source Data Contamination Report for Large Language Models (Findings of EMNLP 2024).
- **URL:** https://aclanthology.org/2024.findings-emnlp.30.pdf
- **Evidence:** "inflated accuracy of up to 14% and 7% are observed on contaminated C-Eval and HellaSwag benchmarks."
- **Key numbers:** contamination levels 1%–45% across benchmarks; "data contamination has grown rapidly from 2020 to 2023 and … larger models benefit more from contaminated test sets."
- **Implication for AgentML Studio:** Contamination screening generalizes beyond classical ML; a 2020s dataset-verification tool needs test-set-in-pretraining-corpus checks (n-gram/semantic overlap), a natural sibling of AgentML's duplicate screens.

---

**F24. Audio-retrieval case study: deduplication drops R@1 from 52.2 to 21.6**
- **Year:** 2023 · **Tag:** [VERIFIED]
- **Source:** Benno Weck & Xavier Serra, "Data leakage in cross-modal retrieval training: A case study" (SoundDesc benchmark), arXiv:2302.12258.
- **URL:** https://arxiv.org/html/2302.12258v1
- **Evidence:** "a data leakage problem in the publicly available splits of SoundDesc leads to overly optimistic retrieval results."
- **Key numbers:** on duplicates-only test subset, R@1 = **52.2 (original split) vs 21.6 (deduplicated)**; group-filtered split significantly lowers scores further, "suggesting weak contamination."
- **Implication for AgentML Studio:** Demonstrates entity/group-aware (not just row-exact) dedup — mirrors AgentML's entity/group split verification on the audio modality.

---

### PART E — Entity overlap inflating metrics (medical focus)

---

**F25. Patient-level vs. slide-level splits: leakage in a *Nature Medicine* study**
- **Year:** 2020 · **Tag:** [VERIFIED]
- **Source:** Mustafa Umit Oner, Yi-Chih Cheng, Hwee Kuan Lee, Wing-Kin Sung, "Training machine learning models on patient level data segregation is crucial in practical clinical applications," medRxiv 2020.04.23.20076406 (preprint; cited by Kapoor & Narayanan 2023 and Abhishek et al.).
- **URL:** https://www.medrxiv.org/content/10.1101/2020.04.23.20076406v1
- **Evidence:** "subtle mishandling of data can introduce data leakage and gives illusively good results on the test set."
- **Key content:** Re-analysis of Coudray et al.'s *Nature Medicine* lung-cancer histopathology model: slides from the same patient's tumor split across train/test → "very good testing results on the slides that come from a patient who also has slides in the training set … quite bad on … patients … without any slides in the training set"; patient-level segregation forces generalization and shows "a significant drop."
- **Pain point:** Slide-level (or scan-level, session-level, file-level) splits pass a naive duplicate check yet leak badly — group-aware splitting is a distinct requirement.
- **Implication for AgentML Studio:** Core validation of AgentML's **entity/group split verification**: leakage lives at the *entity* level even when rows are unique.

---

**F26. Benchmark leakage audit in dermatology (DermaMNIST: 13.47% of lesions in >1 partition)**
- **Year:** 2024/2025 · **Tag:** [VERIFIED]
- **Source:** Kumar Abhishek, Aditi Jain, Ghassan Hamarneh, "Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets," arXiv:2401.14497; published in *Scientific Data* 12:196 (2025).
- **URL:** https://arxiv.org/abs/2401.14497 · https://www.nature.com/articles/s41597-025-04382-5
- **Evidence:** "1,006 of the 7,470 unique lesions (~13.47%) in the dataset being present in more than 1 partition."
- **Related verified citation (same finding):** Bussola, Marcolini, Maggio, Jurman, Furlanello, "AI Slipping on Tiles: Data Leakage in Digital Pathology," *ICPR 2021 Workshops*, LNCS 12661:167–182 — "considerably inflated performance measures when … patches from the same subject are present in training and validation partitions." URL: https://doi.org/10.1007/978-3-030-68763-2_13
- **Implication for AgentML Studio:** Real 2024–2025 examples of shipped benchmark datasets with entity leakage and duplicates — supports auditing *any* dataset+split pair on ingest, not just user-built splits.

---

**F27. Quantified leakage effects in neuroimaging (Nature Communications)**
- **Year:** 2024 · **Tag:** [VERIFIED]
- **Source:** Matthew Rosenblatt, Link Tejavibulya, Rongtao Jiang, Stephanie Noble, Dustin Scheinost, "Data leakage inflates prediction performance in connectome-based machine learning models," *Nature Communications* 15:1829.
- **URL:** https://www.nature.com/articles/s41467-024-46150-w
- **Evidence:** "Leakage via feature selection and repeated subjects drastically inflates prediction performance, whereas other forms of leakage have minor effects."
- **Key content:** Five leakage forms across four datasets, three phenotypes; **feature-selection and repeated-subject (sibling/twin) leakage inflate drastically**; whole-dataset covariate correction *deflated* performance (leakage can be pessimistic too — nuance); "small datasets exacerbate the effects of leakage." Yale press: with feature leakage "the model's predictions were strong, producing what would be a significant result. But in reality … prediction performance is poor."
- **Implication for AgentML Studio:** (1) empirical support for AgentML's two flagship screens (single-feature selection-order check + group split check) being the *highest-yield* checks; (2) a warning that leakage detection must handle both inflation and deflation; (3) small-data regime is where the tool matters most.

---

### PART F — 2024–2026 engineering & "silent failure" surveys (consolidated finding)

---

**F28. Data bugs, silent failures, and leakage-detection tooling in ML engineering (2024–2026)**
- **Tags:** [VERIFIED] per item below.
- **Items:**
  1. **Karlaš, Salimi, Schelter — "Navigating Data Errors in Machine Learning Pipelines: Identify, Debug, and Learn," ICDE 2025 tutorial (pp. 4523–4529) and SIGMOD 2025 companion.** Evidence: "Addressing data errors such as wrong, missing, noisy, biased, or out-of-distribution values has become a crucial part of the machine learning (ML) development lifecycle." URLs: https://www.computer.org/csdl/proceedings-article/icde/2025/360300e523/26FZCKhQ9d6 · https://dl.acm.org/doi/10.1145/3722212.3725636
  2. **ML notebook crashes — IEEE TSE 51(7):2181–2196 (2025), DOI 10.1109/TSE.2025.3574500.** 64,031 notebooks, 92,542 crashes; "ML bugs account for 67.7% of ML notebook crashes"; root causes: API misuse 25%, **data confusion 20%**, notebook-specific 20%; "70.8% occur during data preparation, model training, and evaluation/prediction." URL: https://ieeexplore.ieee.org/document/11022755
  3. **Provenance-based screening of data-preparation pipelines — *Datenbank-Spektrum* (2024).** Detects train/test leakage in pipeline code: an off-by-one temporal predicate (`>=` vs `>`) yielded "81 overlapping records between the train and test data" — automatically found from provenance. URL: https://link.springer.com/article/10.1007/s13222-024-00483-4
  4. **Alturayeef & Hassine — "Data leakage detection in machine learning code," *PeerJ Computer Science* 11:e2730 (2025).** A 2025 paper specifically on static detection of leakage in ML code (surveying Kaufman-style detection + code analysis). URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11935776/
  5. **MLOps multivocal review — *ACM Computing Surveys* 58(2) (2025).** Practitioners report "pipelines are prone to silent failures caused by data quality issues … such as schema-drift, increasing nulls, change of units, change of value standards." URL: https://dl.acm.org/doi/full/10.1145/3747346
- **Pain point (consolidated):** "silent failures" is the industry's own term; 20% of notebook crashes are data confusion; leakage specifically arises from *code-level* errors (split predicates, fit ordering) that no current mainstream tool catches automatically.
- **Existing solutions & gaps:** Tutorials, unit-test libraries, provenance prototypes — all academic or semi-manual; none ships deterministic planted-flaw-validated leakage screens to practitioners.
- **Implication for AgentML Studio:** The 2024–2026 literature independently converges on AgentML's thesis (deterministic, pipeline-integrated failure detection), and validates the technical route (static/provenance analysis of split + fit code) — while confirming the deployment gap AgentML fills.

---

## 3. Top 5 AgentML Studio opportunities (ranked, with evidence)

**#1 — Deterministic single-feature AUROC / sentinel screens (automate Kaufman's "surprise" test).**
Kaufman et al. prescribe surprise-based detection — "the 'patient id' is so strongly correlated with the target is surprising" — but concede detection methods "all require some degree of domain knowledge" (F1). Kapoor's L2 illegitimate-features class (anti-hypertensive drug → hypertension; F2, F7), the retracted suicidality paper (F8), and scikit-learn's 0.76-vs-0.50 noise demo (F12) are all single-feature or feature-selection artifacts a per-feature AUROC screen catches deterministically. Rosenblatt et al. empirically show feature-selection leakage is one of the two "drastic" inflators (F27). **Honest note:** AgentML's 48/48 planted-flaw recall is the platform's own measurement; the literature supports the *mechanism* (these failure classes exist, are high-impact, and are routinely missed), but no published paper quantifies generic-EDA detection rates — that comparison is AgentML's contribution, not literature-validated.

**#2 — Entity/group split verification (the highest-yield split-class check).**
Patient-level (F25), tile-level (F26, Bussola), sibling/twin (F27), lesion-level 13.47% leakage in a published benchmark (F26), duplicates as Kapoor's L1.4 (F2), CIFAR 10% duplicate contamination (F19), QA 30% question overlap (F21). Every verified source agrees: row-unique splits still leak at the entity level, and this *drastically inflates* scores. AgentML's entity/group split verification + duplicate screens address exactly the failure class the 2021–2025 audits keep rediscovering.

**#3 — Replayable, protocol-pinned splits (split provenance as a first-class artifact).**
Recht's 11–14 pp ImageNet drops from *resampling minutiae* (F20), Musgrave's finding that rankings rest on unequal budgets and test-set model selection (F10), Bailey's trial-count-dependent backtest overfitting (F17), Harvey's 316-factor false-discovery arithmetic (F18), and the provenance-screening demonstration that a one-character predicate error creates 81 leaked rows (F28.3) all argue the same thing: **the split and evaluation protocol must be recorded, replayed, and trial-counted.** AgentML's replayable splits are the direct product answer; adding trial-ledger/significance-aware reporting (PBO-style) is the literature-suggested extension.

**#4 — Time-series split intelligence (temporal leakage as a configured default, not a user choice).**
Kapoor L3.1 temporal leakage (F2), Bergmeir & Benítez blocked CV (F14), the Bergmeir–Hyndman–Koo validity conditions (F15), Cerqueira's stationarity-keyed recommendations (F16). The literature gives *conditional* rules (blocked CV if stationary/uncorrelated-errors; repeated OOS if non-stationary) — a tool that detects timestamps, tests stationarity, and *enforces* the right split type converts three papers of nuance into one default behavior. This is a differentiated, defensible guardrail class.

**#5 — Turn paper-stage checklists into runtime enforcement (close the "no deployed solutions" gap).**
Kapoor & Narayanan's model info sheets (21 questions) and REFORMS (32 questions) are self-reported paper artifacts — their authors state "there are no systemic solutions that have been deployed" (F2, F4). Davis et al. show leakage reasoning needs domain parameters (intentional leaks, cadence, perspective) — so enforcement must allow justified exceptions, not hard fails (F7). AgentML's opportunity is to be the **executable counterpart** of REFORMS/model info sheets: every checklist question that can be checked deterministically (separation, duplicates, groups, temporal order, tuning-before-test) becomes a screen; every question that can't becomes a documented, versioned justification field — with the audit trail that reviewers, REFORMS, and JAMIA-style frameworks currently lack.

---

## 4. Sources (all URLs)

**Foundational / surveys**
1. Kaufman, Rosset, Perlich, Stitelman (2012), ACM TKDD — https://dl.acm.org/doi/10.1145/2382577.2382579
2. Kaufman, Rosset, Perlich (2011), KDD'11 — https://dl.acm.org/doi/10.1145/2020408.2020496
3. Kaufman KDD'11 PDF mirror — https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf
4. Kapoor & Narayanan (2023), Patterns — https://www.cell.com/patterns/fulltext/S2666-3899(23)00159-9
5. Kapoor & Narayanan (2023), PMC full text — https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/
6. Kapoor & Narayanan failure census — https://reproducible.cs.princeton.edu/
7. Kapoor et al. (2024), REFORMS, Science Advances — https://www.science.org/doi/full/10.1126/sciadv.adk3452
8. REFORMS site — https://reforms.cs.princeton.edu/
9. Sasse et al. (2025), Journal of Big Data — https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01193-8
10. Davis, Matheny, Balu, Sendak (2023), JAMIA — https://pmc.ncbi.nlm.nih.gov/articles/PMC10746313

**Model comparison / evaluation malpractice**
11. Liao, Taori, Raji, Schmidt (2021), NeurIPS D&B — https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/757b505cfd34c64c85ca5b5690ee5293-Paper-round2.pdf
12. Marie, Fujita, Rubino (2021), ACL — https://aclanthology.org/2021.acl-long.566/
13. Agarwal et al. (2021), NeurIPS — https://arxiv.org/abs/2108.13264
14. Musgrave, Belongie, Lim (2020), ECCV — https://arxiv.org/abs/2003.08505 ; https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123700681.pdf
15. Cawley & Talbot (2010), JMLR — https://www.jmlr.org/papers/v11/cawley10a.html
16. scikit-learn common pitfalls — https://scikit-learn.org/stable/common_pitfalls.html
17. FastML adversarial validation part 1 — https://fastml.com/adversarial-validation-part-one
18. FastML adversarial validation part 2 — http://fastml.com/adversarial-validation-part-two/
19. Jost, adversarial validation — https://blog.zakjost.com/post/adversarial_validation
20. Improved CV adversarial validation (2023) — https://link.springer.com/chapter/10.1007/978-3-031-40283-8_29

**Time series / finance**
21. Bergmeir & Benítez (2012), Information Sciences — https://www.sciencedirect.com/science/article/pii/S0020025511006773
22. Bergmeir, Hyndman, Koo (2018), CSDA — https://www.sciencedirect.com/science/article/pii/S0167947317302384 ; preprint https://robjhyndman.com/papers/cv-wp.pdf
23. Cerqueira, Torgo, Mozetič (2020), Machine Learning — https://link.springer.com/article/10.1007/s10994-020-05910-7
24. Bailey et al. (2014), Notices of the AMS — https://www.davidhbailey.com/dhbpapers/backtest-pseudo.pdf
25. Bailey et al. (2017), J. Computational Finance — https://www.risk.net/journal-of-computational-finance/2471206/the-probability-of-backtest-overfitting ; https://escholarship.org/content/qt4w1110bb/qt4w1110bb.pdf
26. Bailey et al., online BODT paper — https://www.davidhbailey.com/dhbpapers/overfitting.pdf
27. Harvey, Liu, Zhu (2016), RFS — https://academic.oup.com/rfs/article-abstract/29/1/5/1843824 ; https://www.nber.org/system/files/working_papers/w20592/w20592.pdf

**Duplicates / contamination**
28. Barz & Denzler (2020), Journal of Imaging — https://www.mdpi.com/2313-433X/6/6/41
29. Recht et al. (2019), ICML — https://proceedings.mlr.press/v97/recht19a.html
30. Lewis et al. (2021), EACL — https://aclanthology.org/2021.eacl-main.86.pdf
31. Elangovan, He, Verspoor (2021), EACL — https://aclanthology.org/2021.eacl-main.113
32. Fröbe et al. (2022), SPIRE — https://link.springer.com/chapter/10.1007/978-3-031-20643-6_11
33. Yang et al. (2024), Findings EMNLP — https://aclanthology.org/2024.findings-emnlp.30.pdf
34. Weck & Serra (2023), arXiv — https://arxiv.org/html/2302.12258v1

**Entity overlap / medical**
35. Oner et al. (2020), medRxiv — https://www.medrxiv.org/content/10.1101/2020.04.23.20076406v1
36. Abhishek, Jain, Hamarneh (2024/25) — https://arxiv.org/abs/2401.14497 ; https://www.nature.com/articles/s41597-025-04382-5
37. Bussola et al. (2021), ICPR Workshops — https://doi.org/10.1007/978-3-030-68763-2_13
38. Rosenblatt et al. (2024), Nature Communications — https://www.nature.com/articles/s41467-024-46150-w

**2024–2026 engineering surveys / tooling**
39. Karlaš, Salimi, Schelter (2025), ICDE — https://www.computer.org/csdl/proceedings-article/icde/2025/360300e523/26FZCKhQ9d6 ; SIGMOD — https://dl.acm.org/doi/10.1145/3722212.3725636
40. ML notebook crashes (2025), IEEE TSE — https://ieeexplore.ieee.org/document/11022755
41. Provenance-based pipeline screening (2024) — https://link.springer.com/article/10.1007/s13222-024-00483-4
42. Alturayeef & Hassine (2025), PeerJ CS — https://pmc.ncbi.nlm.nih.gov/articles/PMC11935776/
43. MLOps review (2025), ACM CSUR — https://dl.acm.org/doi/full/10.1145/3747346

**Secondary citations confirmed through fetched sources (no direct URL fetched)**
44. Bernett et al. (2024), Nature Methods 21(8):1444–1453 — cited in Sasse et al. (#9)
45. Verstynen & Kording (2023), Nature Human Behaviour; Just et al. (2017, retracted) — cited in Sasse et al. (#9)
46. Vandewiele et al. (2021), Artificial Intelligence in Medicine 111 — cited in REFORMS (#8)
47. Medvedeva et al. (2023), NLLP — cited in Kapoor & Narayanan (#6)
48. Beyer et al. — via Recht et al. context (not independently verified; omitted from findings)

**Verification negatives (reported for transparency)**
- "Looking at the Baby, Not the Bathwater" (Oliveira, Kim, …, NeurIPS 2021): **not found** on arXiv (API: 0 results for `ti:"Looking at the Baby"`; `all:"bathwater" AND cat:cs.LG` → 2 unrelated papers) or OpenReview (API search "bathwater" → only Schwartz & Stanovsky 2022; Cinà et al. 2023). Treated as garbled reference (F9).
- Owen Zhang as originator of adversarial validation: no canonical written source found → [UNVERIFIED]; FastML 2016 posts used as earliest verifiable source.
- Musgrave et al. venue: **ECCV 2020** (Springer LNCS 12370, pp. 681–699), not ICML 2020 as given in the mission brief.
- Kapoor & Narayanan "aggregate accuracy inflation %": no single aggregate percentage exists in the Patterns paper; per-case numbers reported instead (F2).
