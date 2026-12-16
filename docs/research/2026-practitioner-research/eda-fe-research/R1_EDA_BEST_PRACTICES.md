# R1 — EDA & Preprocessing Best-Practice Research (Wave-12, research-first)

**Agent:** Wave-12 R1 (EDA & Preprocessing) · **Date:** 2026-12-16 · **Worktree:** `wave12-r1-eda-research` from main @ bd36918
**Mandate (product owner, W12-R1 brief):** "When a dataset comes, the FIRST step is preprocessing + EDA — what are the BEST things to do in that part? Ask experts, look for studies, papers, real examples, real notebooks — then we do the same."

**Verification discipline:** every external claim is tagged **[V]** = year + URL + verbatim quote ≤25 words, fetched or snippet-verified from the primary source this session, or already **[VERIFIED]** in our own prior research docs (05/06, which fetched the primary source). **[U]** = could not be verified; no claims rest on those. Internal file:line references point at this worktree.

**Source count: 29 [V] external sources + 7 internal evidence files.**

---

## 1. The day-one EDA canon — what frameworks, teaching, and field studies say seniors look at first

### 1.1 The taught canon: Peng & Matsui's EDA checklist is the cleanest published "day-one" order

The most-cited modern statement of the first-15-minutes is the "EDA Checklist" chapter of *The Art of Data Science*. It is explicitly a checklist of "things to do when embarking on" analysis:

> "In this section we will run through an informal 'checklist' of things to do when embarking on an exploratory data analysis." — Peng & Matsui, *The Art of Data Science*, 2017 [V] https://bookdown.org/rdpeng/artofdatascience/exploratory-data-analysis-checklist-a-case-study.html

Their nine steps, verbatim from the fetched page, in order:

1. Formulate your question
2. Read in your data
3. Check the packaging
4. Look at the top and the bottom of your data
5. Check your "n"s
6. Validate with at least one external data source
7. Make a plot
8. Try the easy solution first
9. Follow up

**Why this matters for us:** the checklist *starts with the question* (→ our GOAL step, §4), and its first five items are pure Orient (packaging, head/tail, n-count sanity) — before any plotting. The underlying engine of the whole book is the "epicycle":

> "Setting expectations, Collecting information (data), comparing the data to your expectations, and if the expectations don't match" — *revise* — Peng & Matsui, 2017 [V] https://bookdown.org/rdpeng/artofdatascience/applying-the-epicycle-of-analysis-process.html

That is a formal statement of exactly what our three seniors called "the LOOP": expect → look → compare → revise, repeated. Our tool should *pre-load the expectation side* of the epicycle (auto-generated expectations: grain, n, target share) so the human only does the compare/revise half.

### 1.2 The empirical canon: field studies of real analysts put profiling before modeling — and inside a loop

The interview-study literature (already [VERIFIED] in our 05_data_work_ethnographies.md) says enterprise analysts' work is five tasks with profiling as a first-class stage, not an afterthought:

> "Our model includes five high-level tasks: discovery, wrangling, profiling, modeling and reporting." — Kandel, Paepcke, Hellerstein, Heer, IEEE VAST 2012 [V] http://cs.cmu.edu/~pavlo/courses/fall2013/static/papers/2012-EnterpriseAnalysisInterviews.pdf

Profiling, per the same paper's dissertation elaboration, is "inspecting data for outliers or errors and examining the distributions of values within fields" — Kandel dissertation, 2013 [V] https://hci.stanford.edu/publications/2013/kandel_dissertation.pdf. Two quotes our 05 doc verified from the primary PDF still headline the case:

> "I spend more than half of my time integrating, cleansing and transforming data without doing any actual analysis." — analyst in Kandel et al. 2012, [VERIFIED] in docs/research/2026-practitioner-research/05_data_work_ethnographies.md F1

> "In practice it tends not to be just data prep, you are learning about the data at the same time." — Kandel et al. 2012, [VERIFIED] ibid. F2

And the effort split is still current — Anaconda's 2,360-respondent survey: "Respondents reported that on average 45% of their time is spent getting data ready (loading and cleansing)." — Anaconda, 2020 [V] https://www.anaconda.com/resources/whitepaper/state-of-data-science-2020, [VERIFIED] in 05 F4.

**Implication:** a day-one surface that only reports hygiene *findings* answers "is this data safe?" but skips the stage (profiling/orienting) where seniors spend the first hours. This is exactly the Panel-3 verdict: "the flow is pipeline-shaped; a senior's day-one is a LOOP."

### 1.3 Grain and keys come first: dimensional-modeling practice treats "what is one row?" as the binding question

Kimball makes grain the pivotal declaration of any data design, and the four-step order puts it second only to choosing the business process:

> "Declaring the grain is the pivotal step in a dimensional design. The grain establishes exactly what a single fact table row represents." — Kimball Group [V] https://kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/grain

> "1. Select the business process. 2. Declare the grain. 3. Identify the dimensions. 4. Identify the facts" — Kimball Group, 2013 PDF [V] https://kimballgroup.com/wp-content/uploads/2013/08/2013.09-Kimball-Dimensional-Modeling-Techniques11.pdf

Modern dbt practice operationalizes grain as a uniqueness test: "One test we treat as non-negotiable on every model: a grain check." — Kaizen Gaming engineering blog, 2024 [V] https://medium.com/kaizen-gaming-tech-blog/testing-in-dbt-our-playbook-for-data-quality-at-kaizen-gaming-92c826970dcd

**Implication:** Orient output must lead with "one row per WHAT?" — unique key found or not, entity repetition (rows-per-customer), and time coverage. Our `eda.py` already computes all three (`_grain`, `_entity`, `_time_span`, studio/eda.py:215-262); the seniors just can't see it from the CLI (audit gap #1).

### 1.4 Target-first: the target is studied before the features

The classic notebooks and the auto-EDA tools both put the dependent variable at the front of EDA, not the back:

- Marcelino's House-Prices notebook studies `SalePrice` as its own step before touching any feature: "Univariable study. We'll just focus on the dependent variable ('SalePrice') and try to know a little bit more about it." — 2017 [V] (see §5).
- Sweetviz is *built around* the target: "The system is built around quickly visualizing target values and comparing datasets." — Sweetviz README, 2026 [V] https://github.com/fbdesignpro/sweetviz
- The leakage literature adds the alarm: a single feature that "too well" predicts the target is the classic leak signature. "Usually, where there is one leaking feature, there are more" and "the 'patient id' is so strongly correlated with the target is surprising" — Kaufman et al., ACM TKDD, 2012 [V] https://dl.acm.org/doi/10.1145/2382577.2382579 (both [VERIFIED] in our 06_leakage_papers.md F1).

**Implication:** Orient must include (a) target summary (kind, class share, rare-class warning) and (b) a ranked feature→target signal list with an explicit "too strong: leak?" flag. `eda.py` has both (`_target_links` with `suspicious: strength > 0.95`, studio/eda.py:265-316; rare-target note <5%, :207-208).

### 1.5 Missingness is signal, not noise: MCAR/MAR/MNAR and the indicator rule

The Rubin taxonomy is the standard decision frame:

> "According to Rubin (1976), there are three mechanisms under which missing data can occur" — MCAR, MAR, MNAR. — Heymans & Eekhout, *Principled missing data methods for researchers*, 2013 [V] https://pmc.ncbi.nlm.nih.gov/articles/PMC3701793

> "If the probability of being missing is the same for all cases, then the data are said to be missing completely at random" — van Buuren, *Flexible Imputation of Missing Data* (web ed.), 2018 [V] https://stefvanbuuren.name/fimd/sec-MCAR.html

> "If neither MCAR nor MAR holds, then we speak of missing not at random (MNAR)" — van Buuren, 2018 [V] same URL

> "Strategies to handle MNAR are to find more data about the causes for the missingness, or to perform what-if analyses" — van Buuren, 2018 [V] same URL

Decision rules that follow (used in §3.2): co-missing structure and missing→target predictivity are the *diagnostics you run first*, because the mechanism decides what imputation can even claim to fix. `eda.py::_missingness` already computes both: co-missing pairs (Jaccard ≥ 0.9 → "likely one upstream source or join", studio/eda.py:361-372) and a missingness→target AUROC (≥ 0.6 → "missing-not-at-random; keep a missing flag", :373-385, notes :187-189).

### 1.6 The sentinel hunt: impossible values that are secretly missing

Real datasets encode missing as in-range numbers. Three independent conventions prove the point:

> "Values of `-1` indicate that the feature was missing from the observation." — Porto Seguro's Safe Driver Prediction, Kaggle, 2017 [V] https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/data

> "9's in a field (e.g.9999) indicate missing data or data that has not been received" — NOAA NCEI GHCN-Daily documentation [V] https://ncei.noaa.gov/pub/data/cdo/documentation/GHCND_documentation.pdf

> "In the following example, we will use `-1` as missing values" — scikit-learn MissingIndicator docs (integer placeholder support) [V] https://scikit-learn.org/stable/modules/impute.html#marking-imputed-values

**Implication:** day-one must scan for (a) null-like *strings* ("NA", "?", "-", "N/A" — `eda.py:24` `_NULLS`, flagged per column at :164-166; `charts.py:143-157` keeps the same token set on purpose), (b) dominant impossible numeric values at the extremes (−1 family, −9999/9999 family) on columns whose minimum equals a known sentinel, and (c) numbers stored as text (currency, commas — :131-133, :144-147). Our own campaign already lived this: KC14b Porto −1 sentinel re-run and the Analyst catching a sentinel on charts that screens missed (audit #3).

---

## 2. Automated-EDA tools compared — what they SHOW, and the industry minimum surface they converge on

Four tools define the auto-EDA mainstream. What each chooses to show is the evidence; the overlap is the de-facto minimum EDA surface.

### 2.1 ydata-profiling (formerly pandas-profiling) — the full-report baseline

Report contents, verbatim from the README (sections named identically in the UI tabs):

> "Overview: mostly global details about the dataset (number of records, number of variables, overall missigness [sic] and duplicates, memory footprint)" — ydata-profiling README [V] https://github.com/ydataai/ydata-profiling

> "Alerts: a comprehensive and automatic list of potential data quality issues (high correlation, skewness, uniformity, zeros, missing values, constant values, between others)" — same README [V]

Key features list: type inference; warnings; univariate descriptive stats + histograms; multivariate correlations, "a detailed analysis of missing data, duplicate rows, and visual support for variables pairwise interaction"; time-series (ACF/PACF, seasonality); text analysis; dataset comparison. The SIGMOD DataPrep paper cross-confirms the classic section layout:

> "The report has five main sections: Overview, Variables, Interactions, Correlation, and Missing Values." — Peng et al., DataPrep.EDA, SIGMOD 2021 [V] https://arxiv.org/html/2104.00841v2

### 2.2 DataPrep.EDA — task-centric, and the only one with a peer-reviewed statement of the task set

The SIGMOD'21 paper names the five recurring EDA tasks — and they read like a checklist of what any day-one surface must cover:

> "EDA often involves" — "**Overview** … **Correlation Analysis** … **Missing Value Analysis** … **Univariate Analysis** … **Bivariate Analysis**" — Peng et al., 2021 [V] https://arxiv.org/html/2104.00841v2 (§3.1, "we identify five common EDA tasks")

Its missing-value default view is the missingno lineage made explicit:

> "plot_missing(df) creates four visualizations (bar chart, missing spectrum plot, nullity correlation heatmap, and dendrogram)" — Peng et al., 2021 [V] ibid. §5.2

And the paper's stated reason to exist is *interactivity*, which validates our seniors' LOOP complaint against one-shot profile reports:

> "This is suffering as EDA is an *iterative* process." — Peng et al., 2021 [V] ibid. §1 (on pandas-profiling's monolithic report)

API: `plot(df)` overview, `plot(df, col)` univariate, `plot(df, col1, col2)` bivariate, plus `plot_correlation` / `plot_missing` — i.e., the same loop granularity our planned `rate_by` gives (question in, one answer out, seconds later).

### 2.3 Sweetviz — target-centric and comparison-centric

> "The system is built around quickly visualizing target values and comparing datasets." — Sweetviz README, 2026 [V] https://github.com/fbdesignpro/sweetviz

> "Target analysis — Shows how a target value (e.g. 'Survived' in the Titanic dataset) relates to other features" — same README [V]

Distinctive choices: every feature's detail panel is colored *by target association* (target label as hue); "Mixed-type associations" unify Pearson (num-num), uncertainty coefficient (cat-cat) and correlation ratio (cat-num) in one associations graph; summary info per feature (type, unique, missing, duplicate rows, most frequent values); `compare()` for train-vs-test and `compare_intra()` for subpopulation comparison — both primitives our dashboard should mirror (train/test shading is already audit step 8's "train/test shading").

### 2.4 D-Tale — the interactive grid, with hygiene surfaced as one-click menus

Main menu functions, verbatim from the README TOC:

> "Describe, Outlier Detection, Custom Filter, Dataframe Functions, Merge & Stack, Summarize Data, Duplicates, Missing Analysis, Correlations, Predictive Power Score, Heat Map, Highlight Dtypes, Highlight Missing, Highlight Outliers, Highlight Range, Low Variance Flag" — D-Tale README, 2026 [V] https://github.com/man-group/dtale

Distinctive choices: everything stays attached to the *grid* (highlight missing/outliers/low-variance in place); "Describe" per column pops histograms, value counts and outlier toggles; duplicates/missing/correlations are separate views; Predictive Power Score generalizes correlation beyond linear.

### 2.5 The convergence — the industry-standard minimum EDA surface

All four tools, plus the notebooks in §5, independently show these seven things:

| # | Surface element | ydata | DataPrep | Sweetviz | D-Tale | Canonical root |
|---|---|---|---|---|---|---|
| 1 | Global overview: rows × cols, missing %, duplicates, memory | Overview tab | plot(df) stats | summary rows | ribbon + describe | Peng "check the packaging / n's" |
| 2 | Per-column type + descriptive stats + distribution (histogram/bar, Q-Q, box) | Variables | plot(df, col) | feature panels | Describe popup | DataPrep univariate task |
| 3 | **Automatic alerts list** (constant, near-constant, high-cardinality, skew, missing-heavy, outliers, duplicates) | Alerts | auto-insight icons | red highlights | Low Variance Flag / Outlier toggles | ydata Alerts (§2.1) |
| 4 | Correlations/associations matrix (mixed-type aware) | Correlations | plot_correlation | associations graph (unified) | Correlations + PPS | DataPrep correlation task |
| 5 | Missing-value view: per-column missing %, co-missing/spectrum, nullity correlation | Missing values tab | plot_missing (bar/spectrum/heatmap/dendrogram) | missing % + association to missing | Missing Analysis | Rubin/MNAR diagnostics (§1.5) |
| 6 | **Feature↔target view** (rate by feature level; target-colored distributions) | interactions.targets setting | bivariate task | target analysis (core) | — (PPS is nearest) | Sweetviz target-first (§1.4) |
| 7 | Train-vs-test / subset comparison | compare datasets | — | compare / compare_intra | instances | Sweetviz compare; audit step 8 |

Rows 1-5 are already covered by our `harness`/`check` + `eda.py` *numbers*; row 6 is what `rate_by` must become (audit gap #2: "no fast 'target rate by X?' interrogation"); row 7 is the drift/split view we half-own.

**What none of the four tools do (our differentiation):** none compute missing→target AUROC as an MNAR alarm (§1.5), none flag single-feature leak suspects against the target (Kaufman's "surprising" signal), none tie their alerts to a *split-time* no-leakage guarantee, and none version their reports into a lake with lineage. `eda.py` already computes the first two (studio/eda.py:297, :383-385).

---

## 3. Preprocessing ORDER — split-first, then fit-on-train-only; imputation + indicators; sentinel conventions

### 3.1 Split-first, not clean→encode→split: the leakage literature is unambiguous

The scikit-learn "common pitfalls" chapter is the standard practitioner reference, and it states the ordering rule twice:

> "The general rule is to never call `fit` on the test data." — scikit-learn docs, 2026 [V] https://scikit-learn.org/stable/common_pitfalls.html

> "Always split the data into train and test subsets first, particularly before any preprocessing steps." — same page [V]

> "Using the entire dataset for any pre-processing steps, such as imputation or over/under sampling, results in leakage" — Kapoor & Narayanan, *Patterns*, 2023 [V] https://par.nsf.gov/servlets/purl/10513990 (their L1.2 leakage type; "data leakage affects at least 294 studies across 17 fields")

Kapoor & Narayanan's civil-war reanalysis gives the measured cost: the four papers that claimed superior complex-model performance were exactly the four with leakage errors; after fixing, one AUC edge fell "from 0.14 to 0.01" ([VERIFIED] in our 06_leakage_papers.md F2, primary fetched).

**Our position is already correct and must not regress:** `prep split` writes a hash-verified manifest *before* any fitting; `prep fit-imputer` fits statistics "on the manifest's training rows" and `apply-imputer` takes `--partition {train,test}` (studio/cli.py:1603-1630). Panel-3 MLE rated this "production-grade already" (audit, "praised, unchanged"). The EDA-layer corollary: **Orient/Interrogate may use the full raw dataset** (they make no model-fitting decisions beyond flagging), but any *statistics that feed modeling* (imputation medians, scalers, encodings, feature selection) must stay inside the train-only regime — Interrogate results are for *understanding*, and `explore`'s signal list must never silently become a fitted preprocessing step.

### 3.2 Imputation vs missing-indicator: the decision rules

The scikit-learn imputation guide now encodes the research consensus (Le Morvan & Varoquaux, ICLR 2025):

> "Avoid dropping rows with missing values; it risks creating bias." — scikit-learn docs, 2026 [V] https://scikit-learn.org/stable/modules/impute.html

> "Start simple: constant or mean / most-frequent imputation with SimpleImputer is a strong and cheap baseline" — same page [V]

> "a missingness indicator (the `add_indicator` option …) tends to help prediction, even when values are missing completely at random" — same page [V]

> "better imputation accuracy yields only small gains in downstream predictive performance, especially with an expressive model and a missingness indicator" — Le Morvan & Varoquaux 2025, cited in scikit-learn docs [V] ibid.

Combined with van Buuren's mechanism definitions (§1.5), the practical decision table for our `prep suggest`/Interrogate notes:

| Diagnosis (from Orient) | Mechanism guess | Recommended handling |
|---|---|---|
| Missing uncorrelated with anything, low % | MCAR-ish | Simple imputation is safe; keep `add_indicator` anyway (sklearn: helps "even when… completely at random") |
| Missing tracks other columns' values (co-missing pairs, level-dependent rates) | MAR | Impute *with* the correlated columns as predictors; indicator strongly recommended |
| Missing itself predicts the target (AUROC ≥ 0.6 — `eda.py` computes this) | MNAR-ish | Keep the missing flag as a feature; do NOT silently impute it away; treat as potential leak — check availability at prediction time (`eda.py:187-189` already words it this way) |
| Column ≥ 50% missing | — | Drop vs indicator is a *human* decision; Orient must surface it (`eda.py:199-200` note already does) |

**Implication for W12-B1:** `prep suggest` should prefer `impute+indicator` actions and only propose sophisticated imputation for reconstruction goals, matching the diminishing-returns evidence; our `benchmark-imputation --sentinel` flag (studio/cli.py:1647) is the right primitive for evaluating sentinel→missing normalization before imputation.

### 3.3 Sentinel/impossible-value conventions

Two documented real-world conventions (Porto −1, NOAA −9999, §1.6) plus scikit-learn's integer-placeholder support imply the rule: **normalize sentinels to explicit missing at ingest-time understanding, but record them as a finding, and keep an indicator when the sentinel itself carries signal.** Our profiler's `_NULLS` string tokens + `charts.py` parity list already handle the string sentinels; the numeric sentinel families (−1, −9999/9999, 0-in-nonnegative contexts) are what the day-one surface must hunt: flag "min equals a known sentinel value AND a large share of rows equal it" as a *sentinel suspect* rather than an outlier story. (Our own KC14b Porto −1 re-run and the Analyst's live catch in the audit are the internal precedent; the MLE's KC12 note that −1-family handling changed results is the measured one.)

---

## 4. Goal-elicitation — what the GOAL-FIRST intake step should ask, and what auto-feasibility looks like

### 4.1 CRISP-DM puts "what does the client actually want" as task one of phase one

> "The first objective of the data analyst is to thoroughly understand, from a business perspective, what the customer really wants to accomplish" — CRISP-DM 1.0, 2000 [V] https://public.dhe.ibm.com/software/analytics/spss/support/Modeler/Documentation/14/UserManual/CRISP-DM.pdf

CRISP-DM's Business Understanding phase (first of six) then decomposes into: determine business objectives → assess situation → determine data-mining goals → produce project plan. Translated to our intake: *before* preprocessing, record (a) the business objective in the owner's words, (b) the measurable proxy, (c) constraints (cost of errors, latency, fairness, regulation).

### 4.2 AutoML platforms all elicit the same three things — in this order

- **Vertex AI (Google):** "Select your target column. The target column is the value that the model will predict." — 2026 [V] https://docs.cloud.google.com/vertex-ai/docs/tabular-data/tabular-workflows/e2e-automl-train — then choose prediction objective + optimization objective from a list implied by target type.
- **IBM Watson AutoAI:** "Under `What do you want to predict?` panel, select the `Prediction column` as `Risk`." — 2021 [V] https://ibm.github.io/ddc-2021-development-to-production/ml-model-development-autoai/running-autoai-experiment — the literal question "What do you want to predict?" is the platform's framing.
- **H2O Driverless AI:** "7. Now, select the TARGET COLUMN" — tutorial [V] https://h2oai.github.io/tutorials/automatic-ml-intro-with-driverless-ai/ (flow: dataset → target column → time/fold columns → dials).
- **DataRobot (via Snowflake quickstart):** "select a target. This is the feature that answers the question: what do you want to predict" — [V] https://quickstarts.snowflake.com/guide/automl_with_snowflake_and_datarobot

The converged intake asks: **(1) target column, (2) task/objective type, (3) optimization metric + constraints** — and every platform refuses to proceed without (1). That is the whole goal step: small, mandatory, and *it names the column that turns every subsequent EDA view target-colored* (Sweetviz §2.3).

### 4.3 Feasibility framing: Data Readiness Levels

The best-known framework for "what IS achievable given this data" is Lawrence's DRL — a shared language for how far a dataset is from usable, in three stages (accessibility → validity → readiness):

> "This position paper proposes the use of data readiness levels: it gives a rough outline of three stages of data preparedness" — Lawrence, 2017 [V] https://arxiv.org/abs/1705.02245

**Implication (W12-B1 `goal` step):** the GOAL command should (a) record objective/target/metric/constraints (CRISP-DM §4.1, platforms §4.2), and (b) emit an *auto-feasibility verdict* derived entirely from `explore()`'s existing numbers — a DRL-style statement of what this data can support:

| Feasibility question | Computed from (already in eda.py / harness) |
|---|---|
| Is there a usable target? | target column exists; `conflicting_labels` count (studio/eda.py:420-428); target missingness (censoring — sklearn: don't silently drop unknown outcomes) |
| Is the class balance learnable? | `target_summary.minority_share` < 5% → "rare target: use AUC/PR-AUC, not accuracy" (:207-208) |
| Is there any signal at all? | `signals` list non-empty (a flat signal table = "no supervised signal in these features — feasibility risk") |
| Are there leak suspects that must be resolved first? | `suspicious` signals > 0.95 AUROC (:297), missing→target AUROC ≥ 0.6 (:383-385) |
| Can we split honestly? | entity column exists → group split needed; time column exists → temporal split needed (Kapoor L3.1/L3.2; our split manifest supports --group-column/--time-column, cli.py:1606-1608) |
| Is the grain sane? | primary key found or "duplicates or event rows" (studio/eda.py:251-262) |

That table is the "feasibility-from-data" the owner asked for, and every row of it is already computed — it only needs a CLI/JSON surface and a place in the run card.

---

## 5. Real notebooks — the step orders senior-voted public EDA actually walks

### 5.1 Pedro Marcelino — "Comprehensive data exploration with Python" (House Prices), 2017

The single most-referenced EDA notebook on Kaggle. Its stated plan, verbatim (fetched mirror; canonical URL https://www.kaggle.com/code/pmarcelino/comprehensive-data-exploration-with-python, Feb 2017):

> "1. **Understand the problem.** We'll look at each variable and do a philosophical analysis about their meaning and importance for this problem. 2. **Univariable study.** We'll just focus on the dependent variable ('SalePrice')… 3. **Multivariate study.** …how the dependent variable and independent variables relate. 4. **Basic cleaning.** We'll clean the dataset and handle the missing data, outliers and categorical variables. 5. **Test assumptions.** We'll check if our data meets the assumptions required by most multivariate techniques." [V] mirror fetched: https://leandeep.com/datalab-kaggle/comprehensive-data-exploration-with-python.html

Note the actual walked order: **problem → per-variable meaning (a metadata pass with an expectation column: "Expectation… High/Medium/Low") → target distribution alone → feature↔target relationships → only then cleaning → assumption checks.** Cleaning is step 4 of 5 — *after* understanding, matching the audit's step ordering ("Repair — prep as-is but AFTER understanding").

### 5.2 Manav Sehgal — "Titanic Data Science Solutions", 2017

The companion notebook to the *Data Science Solutions* book; canonical URL https://www.kaggle.com/startupsci/titanic-data-science-solutions. Its "Analyze by describing data" section opens with a fixed question battery, verbatim:

> "Which features are available in the dataset?" … "Which features are categorical?" … "Which features are numerical?" … "Which features are mixed data types?" … "Which features may contain errors or typos?" … "Which features contain blank, null or empty values?" … "What are the data types for various features?" … "What is the distribution of numerical feature values across the samples?" [V] mirror fetched: https://prabhusiddarth.wordpress.com/2018/09/17/titanic-data-science-solutions

And the *purpose* of that battery is stated explicitly — representativeness: "This helps us determine, among other early insights, how representative is the training dataset of the actual problem domain." [V] ibid. It then proceeds: pivot-table survival rates by feature ("Analyze by pivoting features") → visualize (bar/line/scatter per feature class) → assumptions list → wrangle (drop, impute by median/mode, engineer Family/Title) → model. That is Interrogate-before-Repair, with `rate_by`-style pivots as the literal first analysis primitive.

### 5.3 The pattern both notebooks share (and the third reference)

Marcelino and Sehgal independently walk: **orient (columns/types/keys) → target alone → feature↔target pivots/plots → assumptions → repair (impute/outliers/drop) → model.** Peng's checklist (§1.1) is the taught version of the same order; Kandel's five tasks (§1.2) are the field-study version. A third highly-voted notebook, Ashwini Swain's "EDA to Prediction (DieTanic)" (https://www.kaggle.com/code/ash316/eda-to-prediction-dietanic), follows the same shape (EDA → feature engineering & cleaning → predictive modeling) per its mirrors, but I could not fetch the Kaggle original this session — structure reported **[U]** beyond the section titles.

**The convergence across §1-§5:** *understand the goal and the grain first; study the target by itself; interrogate feature↔target with fast one-question pivots/plots; treat missingness/sentinels as diagnosable mechanisms; clean only after that; and keep it a loop.* The auto-EDA tools (§2) differ only in automation of the same sequence — and their convergence list in §2.5 is the minimum surface.

---

## 6. OUR evidence join-in — the recommended Orient + Interrogate surface

### 6.1 What we already compute (and where it lives)

`studio/eda.py::explore()` (API/MCP only today — audit gap #1) already computes, values-not-names, on an even ≤50k sample (SAMPLE_ROWS, :23):

- grain: unique-key search + entity (rows-per-entity) + time span (:215-262)
- target summary: binary/multiclass/numeric + minority share (:265-316)
- feature→target signals, ranked, with `suspicious` leak flag > 0.95 (:297)
- redundant pairs (|Spearman| ≥ 0.98; 1:1 categorical mappings) (:343-358)
- missingness: co-missing pairs (J ≥ 0.9) + missing→target AUROC ≥ 0.6 (:361-385)
- over-time 3-sigma month jumps, Deequ-style (:388-417)
- conflicting labels (identical features, different labels) (:420-428)
- per-column: kind, missing %, distinct, min/median/max or top values, flags: constant / near-constant ≥ 99% / imbalanced (> 0.5 entropy deficit, *ydata-profiling's alert level*, :153-154) / mostly-missing ≥ 50% / high-cardinality / numbers-as-text / hidden null-like strings (:124-167)
- a generated "Look at:" notes list (:183-208)

`studio/charts.py` provides 8 Vega-Lite kinds — histogram, bar, time_series, scatter, box, correlation, missingness, profile_dashboard (CHART_KINDS, :114-123) — replayable specs, honest caveats, MIN_CELL_DEFAULT=5 suppression (:129-133). `studio/cli.py` has *no* `explore`/`rate_by` command (leaf list :1513-1856 verified). Panel-3 audit (docs/.../adoption-reviews/99_WORKFLOW_AUDIT_SYNTHESIS.md): gaps #1 (Orient CLI), #2 (Interrogate loop), #3 (charts bolted on: "no visual artifact is EVER stored"), plus step 8 (train/test shading) and the flow itself (steps 2-4: Orient/Interrogate/See).

### 6.2 RECOMMENDED: `studio.cli explore NAME [--target COL] [--json]` — the Orient printout

Print order mirrors the canon (§1.1-§1.6); each line traced:

```
$ studio explore churn --target churned

churn — 307,511 rows × 19 columns (explored on an even 50,000-row sample)   ← Peng "check the packaging"/"n's" [V §1.1]; eda.py:57
Grain: one row per customer_id (unique); 12,874 distinct customer_id        ← Kimball grain-first [V §1.3]; eda.py:251-262
Entity: customer_id repeats (~23.9 rows each) → split by customer_id       ← Kandel profiling [V §1.2]; Kapoor L3.2; eda.py:227-237
Time: signup_month from 2011-01 to 2014-03 (1,188 days)                     ← Peng "make a plot"; eda.py:240-248

Target: binary, 6.1% are 'yes' — RARE: use AUC/PR-AUC, not accuracy          ← Marcelino target-alone step 2 [V §5.1]; eda.py:207-208

Strongest links to the target (alone):
  n_products            0.812  numeric (AUROC)
  branch_code           0.781  category (AUROC of level rates)
  risk_score            0.968  numeric (AUROC)   <- TOO STRONG: leak?       ← Kaufman "surprising signal" [V §1.4]; eda.py:297

Missingness:
  mobile + email missing together in 11,204 rows — one upstream source?      ← co-missing J≥0.9; eda.py:366-372
  whether balance_limit is missing predicts the target (AUROC 0.71) — MNAR;  ← Rubin/van Buuren [V §1.5];
  keep a missing flag and check it is not a leak                             eda.py:383-385,187-189
Over time: 2013-07: row count jumps (28,441 vs typical 9,120) — outage or   ← Deequ-style 3σ, eda.py:388-417;
  backfill or logging change?                                                 Peng validate externally [V §1.1]
Label noise: 214 groups of identical feature rows carry different labels     ← eda.py:420-428

Columns (19): [kind | missing% | distinct | stats | flags]                   ← §2.5 rows 2-3 (ydata Variables+Alerts) [V §2.1]
  contract_length  numeric   0.0%   min 1 / median 12 / max 36
  branch_code      category  0.0%   42 distinct   [imbalanced (0.61)]         ← ydata alert level, eda.py:153-154
  fraud_flag       numeric   0.0%   2 distinct   [near-constant (99.8% one value)]
  notes           text      83.1%   2,004 distinct [mostly missing]           ← eda.py:160-161
  zip_code        text       0.0%   9,998 distinct [high cardinality]        ← eda.py:162-163
  price           text       0.0%   1,204 distinct [numbers stored as text]   ← eda.py:131-147
  status          text       0.0%   3 distinct  [144 null-like strings ('NA','?')] ← §1.6 sentinels; eda.py:164-166

Look at (top 5 of the auto notes):                                           ← Peng epicycle: pre-loaded expectations [V §1.1]
  1. risk_score alone predicts the target almost perfectly: check it exists at prediction time
  2. 2013-07 jumps: outage, backfill or logging change?
  3. branch_code carries 6x the base rate for level 'NE' → studio rate_by churn --by branch_code
  4. price holds numbers as text: parse before use
  5. notes is 83% missing: decide drop vs missing-indicator                     ← sklearn indicator rule [V §3.2]

Next: studio rate_by churn --by n_products --bins 10 | --by branch_code      ← the LOOP (audit #2; DataPrep task API [V §2.2])
      studio chart churn --kind profile_dashboard (auto-emitted at ingest)    ← audit #3 wiring
      studio goal churn --target churned    (feasibility verdict)             ← §4; W12-B1
      studio check churn                        (hygiene crown jewel — keep)  ← audit "praised, unchanged"
```

Everything in this printout is a *formatting* of numbers `eda.py` already returns in `ExploreReport.to_dict()` (studio/eda.py:50-54) — the build is the CLI leaf + this formatter. `--json` passes the dict through for MCP/notebook use.

### 6.3 RECOMMENDED: the auto-dashboard (auto-emit `profile_dashboard` at ingest)

The audit's cheapest wiring win (#3: "auto-emit profile_dashboard at ingest + finding→chart links"). Contents, each traced:

1. **Header stats block** — rows/cols/missing%/duplicates (ydata Overview [V §2.1])
2. **Target strip** — class share + rare-class caveat (sweetviz target-first [V §2.3]; eda.py target_summary)
3. **Top-signal feature↔target panels** — up to 3: numeric→binned target-rate curve, categorical→level-rate bars (the `feature_vs_target` kind, audit step 4; DataPrep bivariate task [V §2.2])
4. **Per-column histogram/bar wall** — numeric histograms, categorical top-K bars (§2.5 row 2)
5. **Missingness view** — per-column missing % + co-missing heatmap (§2.5 row 5; missingno lineage via DataPrep [V §2.2])
6. **Correlation heat map** — mixed-type aware where cheap (§2.5 row 4; sweetviz unified associations)
7. **Monthly row-count/time series** — with the 3σ jump months annotated (eda.py `_over_time`; dtale charts)
8. **Alerts panel** — the `explore` notes as ydata-style Alerts list (§2.5 row 3), each alert a **link to the panel it concerns** (audit: "finding→chart links (affected_columns)")
9. **Train/test shading** on the target strip and monthly series once a split manifest exists (audit step 8; sweetviz compare [V §2.3])
10. **Honest caveats kept** — sampling note ("explored an even sample of N rows"), suppression note (MIN_CELL_DEFAULT=5), and the wall-notes the seniors praised ("that transparency is rare and valuable")

Stored as a versioned HTML+spec sidecar (Vega-Lite spec already replayable), so the audit's "no visual artifact is EVER stored" ends at ingest time.

### 6.4 RECOMMENDED: `studio rate_by NAME --by COL [--target T] [--bins 10] [--time month]` — the Interrogate primitive

This is the "~30 iterations/day-one, each broken" fix (audit gap #2). Design:

- **What it computes:** group the (sampled/DuckDB-aggregated, never 1M-point raw) rows by `--by`:
  - numeric column → quantile bins (`--bins`, default 10 — same `_quantile_bins` eda.py already uses)
  - categorical column → levels (top 15 by count, rest → "(other)")
- **What it returns per bin/level:** `n`, `share`, `target_rate`, `lift vs overall`, `strength` (grouped AUROC — already `_grouped_auroc` in eda.py), and `n<5` cells suppressed with a footnote (MIN_CELL_DEFAULT, charts.py:133 — statistical-disclosure convention).
- **`--time month|week|quarter`:** adds per-period target-rate rows → the rate-drift view that answers "does this signal hold over time?" (audit step 8's "rate-per-time-bucket sanity view"; eda.py `_over_time` machinery).
- **Output:** a table in the terminal + one auto-registered chart sidecar (`feature_vs_target` or `agg_time_series` — the two new kinds the audit names) + append to a per-dataset **questions log** (audit step 3: "per-dataset questions log").
- **Leak discipline:** any bin whose strength is > 0.95 gets the same "TOO STRONG: leak?" marker as explore (Kaufman [V §1.4]; sklearn "never call fit on the test data" [V §3.1] — this is a *view*, never a fitted transform).
- **Why this shape:** it is Marcelino's steps 2-3 and Sehgal's pivot battery collapsed into one repeatable command ([V] §5); it is DataPrep's `plot(df, col, col2)` task granularity ([V] §2.2); and it is sweetviz's target-colored panels ([V] §2.3) — with our extras none of them have: MNAR flags, leak flags, cell suppression, and versioned, replayable outputs.

### 6.5 Where this lands in the W12 build order

All three recommendations are the audit's "Cheap" tier (days): #1 Orient CLI = a formatter over `ExploreReport`; the dashboard auto-emit = wiring chart kinds that exist; `rate_by` = one new aggregation over `_quantile_bins`/`_grouped_auroc` on the sample path. The GOAL step (§4) consumes `explore --json` for feasibility and is recorded in the run card (W12-B1). Nothing here touches the praised surfaces (screens, splits, receipts); everything here is the missing *first loop of the loop*.

---

## Source register

**External [V] (year · URL · verbatim anchor):**
1. Peng & Matsui 2017 · https://bookdown.org/rdpeng/artofdatascience/exploratory-data-analysis-checklist-a-case-study.html · "an informal 'checklist' of things to do when embarking on an exploratory data analysis" (fetched)
2. Peng & Matsui 2017 · https://bookdown.org/rdpeng/artofdatascience/applying-the-epicycle-of-analysis-process.html · "Setting expectations, Collecting information (data), comparing the data to your expectations, and if the expectations don't match" (snippet)
3. Kandel, Paepcke, Hellerstein, Heer 2012 · http://cs.cmu.edu/~pavlo/courses/fall2013/static/papers/2012-EnterpriseAnalysisInterviews.pdf · "five high-level tasks: discovery, wrangling, profiling, modeling and reporting" (snippet; primary [VERIFIED] in 05)
4. Kandel dissertation 2013 · https://hci.stanford.edu/publications/2013/kandel_dissertation.pdf · "inspecting data for outliers or errors and examining the distributions of values within fields" (snippet)
5. Anaconda 2020 · https://www.anaconda.com/resources/whitepaper/state-of-data-science-2020 · "on average 45% of their time is spent getting data ready" ([VERIFIED] in 05 F4)
6. Kimball Group (current) · https://kimballgroup.com/.../grain/ · "Declaring the grain is the pivotal step in a dimensional design" (snippet)
7. Kimball Group 2013 · https://kimballgroup.com/wp-content/uploads/2013/08/2013.09-Kimball-Dimensional-Modeling-Techniques11.pdf · "Select the business process. Declare the grain. Identify the dimensions. Identify the facts" (snippet)
8. Kaizen Gaming 2024 · https://medium.com/kaizen-gaming-tech-blog/testing-in-dbt-...-92c826970dcd · "One test we treat as non-negotiable on every model: a grain check" (snippet)
9. Peng, Wu, Lockhart, et al. 2021 (SIGMOD) · https://arxiv.org/html/2104.00841v2 · "The report has five main sections: Overview, Variables, Interactions, Correlation, and Missing Values." + "This is suffering as EDA is an *iterative* process." + five tasks + plot_missing's four visualizations (fetched)
10. ydata-profiling README (current) · https://github.com/ydataai/ydata-profiling · "Alerts: a comprehensive and automatic list of potential data quality issues (high correlation, skewness, uniformity, zeros, missing values, constant values…)" (fetched)
11. Sweetviz README 2026 · https://github.com/fbdesignpro/sweetviz · "The system is built around quickly visualizing target values and comparing datasets." (fetched)
12. D-Tale README 2026 · https://github.com/man-group/dtale · "Describe, Outlier Detection, … Duplicates, Missing Analysis, Correlations, Predictive Power Score, … Low Variance Flag" (fetched)
13. scikit-learn pitfalls docs (current) · https://scikit-learn.org/stable/common_pitfalls.html · "The general rule is to never call fit on the test data." + "Always split the data into train and test subsets first, particularly before any preprocessing steps." (fetched)
14. Kapoor & Narayanan 2023 · https://par.nsf.gov/servlets/purl/10513990 (+ *Patterns* 4(9):100804) · "Using the entire dataset for any pre-processing steps, such as imputation or over/under sampling, results in leakage" (snippet; primary [VERIFIED] in 06 F2)
15. Kaufman, Rosset, Perlich, Stitelman 2012 · https://dl.acm.org/doi/10.1145/2382577.2382579 · "Usually, where there is one leaking feature, there are more" ([VERIFIED] in 06 F1)
16. scikit-learn imputation docs (current) · https://scikit-learn.org/stable/modules/impute.html · "Avoid dropping rows with missing values; it risks creating bias." + "Start simple…" + indicator rule + Le Morvan & Varoquaux (ICLR 2025) diminishing returns (fetched)
17. Le Morvan & Varoquaux 2025 · https://arxiv.org/abs/2407.19804 (via 16) · "better imputation accuracy yields only small gains in downstream predictive performance" (fetched via sklearn docs)
18. van Buuren 2018 (FIMD web ed.) · https://stefvanbuuren.name/fimd/sec-MCAR.html · MCAR/MAR/MNAR definitions + "Strategies to handle MNAR are to find more data about the causes for the missingness, or to perform what-if analyses" (fetched)
19. Heymans & Eekhout 2013 · https://pmc.ncbi.nlm.nih.gov/articles/PMC3701793 · "According to Rubin (1976), there are three mechanisms under which missing data can occur" (snippet)
20. Porto Seguro Kaggle 2017 · https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/data · "Values of -1 indicate that the feature was missing from the observation." (snippet)
21. NOAA NCEI GHCN-Daily docs (current) · https://ncei.noaa.gov/pub/data/cdo/documentation/GHCND_documentation.pdf · "9's in a field (e.g.9999) indicate missing data or data that has not been received" (snippet)
22. CRISP-DM 1.0, 2000 · https://public.dhe.ibm.com/software/analytics/spss/support/Modeler/Documentation/14/UserManual/CRISP-DM.pdf · "The first objective of the data analyst is to thoroughly understand, from a business perspective, what the customer really wants to accomplish" (snippet)
23. Vertex AI docs (current) · https://docs.cloud.google.com/vertex-ai/docs/tabular-data/tabular-workflows/e2e-automl-train · "Select your target column. The target column is the value that the model will predict." (snippet)
24. IBM Watson AutoAI tutorial 2021 · https://ibm.github.io/ddc-2021-development-to-production/ml-model-development-autoai/running-autoai-experiment · "Under `What do you want to predict?` panel, select the `Prediction column` as `Risk`" (snippet)
25. H2O Driverless AI tutorial · https://h2oai.github.io/tutorials/automatic-ml-intro-with-driverless-ai/ · "Now, select the TARGET COLUMN" (snippet)
26. DataRobot via Snowflake quickstart · https://quickstarts.snowflake.com/guide/automl_with_snowflake_and_datarobot · "select a target. This is the feature that answers the question: what do you want to predict" (snippet)
27. Lawrence 2017 · https://arxiv.org/abs/1705.02245 · "proposes the use of data readiness levels: it gives a rough outline of three stages of data preparedness" (fetched)
28. Marcelino 2017 · https://www.kaggle.com/code/pmarcelino/comprehensive-data-exploration-with-python · five-step plan verbatim (fetched via mirror https://leandeep.com/datalab-kaggle/comprehensive-data-exploration-with-python.html)
29. Sehgal 2017 · https://www.kaggle.com/startupsci/titanic-data-science-solutions · question battery verbatim (fetched via mirror https://prabhusiddarth.wordpress.com/2018/09/17/titanic-data-science-solutions)

**[U]:** Swain "EDA to Prediction (DieTanic)" (https://www.kaggle.com/code/ash316/eda-to-prediction-dietanic) — section structure reported by mirrors, original not fetched, no verbatim asserted; Kaggle vote counts for notebooks (not verified this session).

**Internal (this worktree):** docs/research/2026-practitioner-research/adoption-reviews/99_WORKFLOW_AUDIT_SYNTHESIS.md (Panel-3 audit) · docs/research/2026-practitioner-research/05_data_work_ethnographies.md (F1-F4) · docs/research/2026-practitioner-research/06_leakage_papers.md (F1-F2) · docs/research/2026-practitioner-research/kaggle-reality-check/WAVE12_PLAN.md · studio/eda.py · studio/charts.py · studio/cli.py.
