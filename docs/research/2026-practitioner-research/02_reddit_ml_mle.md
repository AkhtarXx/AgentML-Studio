# AgentML Studio — Reddit Research: ML Engineer Pain Points (r/MachineLearning, r/MLQuestions, r/MLOps and adjacent)

**Research date:** 2026-12-11

---

## Methodology

1. **Search:** 13+ targeted web searches (Google/Bing-indexed Reddit) using queries such as `site:reddit.com/r/MachineLearning data leakage discovered`, `site:reddit.com/r/MLOps data drift production pain`, `site:reddit.com/r/mlengineering day to day work reality`, `site:reddit.com/r/mlquestions why model performance dropped`, plus adapted variants for data cleaning, experiment tracking, reproducibility, Kaggle leaderboard leakage, debugging, and MLE day-to-day reality.
2. **Fetch/verification:** www.reddit.com and old.reddit.com returned 403 ("blocked by network security") for all fetch attempts, including the JSON API and proxies. **Fallback used:** PullPush and Arctic Shift Reddit archive APIs, which returned full submission metadata (title, date, score snapshot, comment count) and full comment bodies. **[VERIFIED]** = post/comment read in full from archive. **[SNIPPET]** = quote comes only from search-result snippets and could not be independently re-fetched.
3. **Scoring caveats:** Upvote/comment counts are archive-time snapshots and may be lower than current live values. Where archives held only an initial capture (score ≈ 1), the count is omitted rather than guessed.
4. **Subreddit coverage note:** r/mlengineering returned no separately indexed thread results; its ground is covered by r/MachineLearning (which absorbs MLE-role discussion) and r/MLOps. High-signal adjacent threads from r/datascience, r/dataengineering, r/learnmachinelearning, r/cscareerquestions are included and explicitly labeled as adjacent.
5. **HN secondary check:** hn.algolia.com queries on "data scientists cleaning data" and "machine learning reproducibility" were run for corroboration.

Quote discipline: every quoted string is verbatim, ≤25 words, ellipses only where marked.

---

## THEME A — Data leakage discovered too late

### F1. Practitioners' leakage war stories: PCA/scaling on the full dataset, oversampling before CV
- **Year:** 2018
- **Source:** r/MachineLearning — "[D] Tell me about how you were a victim of data leakage in your ML project"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/965zgf/d_tell_me_about_how_you_were_a_victim_of_data/
- **Engagement:** 114 upvotes, 40 comments (snapshot)
- **Evidence [VERIFIED]:**
  - u/theed420 (59 pts): "The problem occurs when you run PCA on the *whole* dataset, before splitting into testing and training datasets."
  - u/rayven1lk (53 pts): "a lot of your 'duplicated' data points end up in the test fold and make things look great."
  - u/givdwiel (13 pts): "I could name 10+ papers that made exactly that mistake."
- **Pain point:** Leakage is the classic silent killer: nothing errors, metrics look wonderful, and the flaw surfaces only when results are questioned — sometimes post-publication or post-deployment.
- **Existing solutions & gaps:** Manual discipline ("think about how prediction time works"), sklearn Pipelines. No automatic detection; practitioners still self-report as "victims."
- **Implication for AgentML Studio:** Deterministic leakage gates (fit-on-train-only checks, duplicate/entity-overlap detection between splits) directly answer this 8-year-old, still-unsolved pain. A sentinel that flags PCA/scaling/imputation fitted pre-split is the core wedge.

### F2. "Scale before split" confusion persists — 2019 formal paper to 2026 beginner trap
- **Years:** 2019–2026 (thread cluster)
- **Sources & URLs:**
  - r/MachineLearning — "[discussion] data preprocessing before or after splitting" (2022): https://www.reddit.com/r/MachineLearning/comments/utfuzj/discussion_data_preprocessing_before_or_after/ — 22 upvotes, 12 comments [VERIFIED]. u/CENGaverK (34 pts): "if you calculate the statistics before the split, test data will affect your preprocessing and it will stop being representative of the real world."
  - r/MachineLearning — "[1901.08974] Rescaling and other forms of unsupervised preprocessing introduce bias into cross-validation" (2019): https://www.reddit.com/r/MachineLearning/comments/al3u4x/190108974_rescaling_and_other_forms_of/ — 36 upvotes, 43 comments. Lead author u/Amit_Moscovich (20 pts) [SNIPPET]: "The fact that the validation set was involved in the preprocessing can bias the results of cross-validation."
  - r/learnmachinelearning — "Data leakage from preprocessing: the same workflow in the wrong order" (2026-11-01): https://www.reddit.com/r/learnmachinelearning/comments/1xl0970/data_leakage_from_preprocessing_the_same_workflow/ [VERIFIED]. OP: "A common beginner trap that makes test scores look better than they should." OP lists the family: "Duplicate or near-duplicate rows on both sides of the split." "Splitting rows when the unit should be a person, patient or session (use grouped splits)."
- **Pain point:** The most common leakage class (statistics fitted on all data) was formalized in 2019, yet is still the #1 beginner trap in late 2026 — tooling never closed the gap.
- **Implication:** Hash-verified splits + entity-overlap gates + "fit on train only" checks map 1:1 onto this cluster. An academic paper and a 2026 tutorial describing the identical bug 7 years apart is strong positioning evidence.

### F3. Time-series and grouped splits leak silently — validation gives no error
- **Years:** 2024–2025
- **Sources & URLs:**
  - r/MachineLearning — "[D] Benefits of Purged CV in Time Series?" (2025-03-04): https://www.reddit.com/r/MachineLearning/comments/1j392dd/d_benefits_of_purged_cv_in_time_series/ — 7 upvotes, 39 comments [VERIFIED post; comments SNIPPET]. Comment: "when doing backtesting it is not so obvious as it won't raise an error, you have the previous day's data." Comment: "Purging is to make sure that labels between the train and test set are independent."
  - r/MachineLearning — "[D] Is normalizing before train-test split a data leakage in time series forecasting?" (2025-04-15): https://www.reddit.com/r/MachineLearning/comments/1jzwuiz/d_is_normalizing_before_traintest_split_a_data/ [SNIPPET]. OP: "by fitting the scaler on the full dataset, it might 'see' future data."
  - r/datascience (adjacent) — "Can data leak from the training set to the test set?" (2024-10-29): https://www.reddit.com/r/datascience/comments/1gf275t/can_data_leak_from_the_training_set_to_the_test/ — 43 comments [VERIFIED]. OP (ride-hailing driver-history features): "for the test dataset, I have computed the driver history features over the entire dataset." u/revolutionary11 (4 pts): "your test set is designed to simulate the 'future' in production and be out of sample."
- **Pain point:** Even experienced teams argue about what counts as leakage in time-based splits; backtests "won't raise an error."
- **Implication:** Split-discipline gates enforcing time-based splits and blocking future-touching aggregations are a named, differentiated capability. Entity-overlap detection matches the driver-history case (same driver on both sides).

### F4. Leakage through early stopping / model selection — inflated AUC on random data
- **Year:** 2021
- **Source:** r/MachineLearning — "[D] Data leakage by early stopping"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/kxgnk1/d_data_leakage_by_early_stopping
- **Evidence [VERIFIED]:** OP's article claim [SNIPPET]: "Selecting the early stopping point during cross-validation can result in ROC-AUC estimates exceeding 90% on random data." u/eloreaux (15 pts): "Most instances of early stopping I've seen use a validation set that is entirely separate from the final held out test set." u/nallivam: "I think this is a situation that is very common to see in industry applications."
- **Implication:** Calibration/selection-discipline findings (flag repeated test-set evaluation, holdout reuse) target a gap even seniors handle ad hoc.

### F5. Feature stores don't separate model-dependent transforms — leakage risk moves, doesn't disappear
- **Year:** 2023
- **Source:** r/mlops — "Preventing data leakage when using a feature store"
- **URL:** https://www.reddit.com/r/mlops/comments/167het6/preventing_data_leakage_when_using_a_feature_store/
- **Engagement:** 8 upvotes, 7 comments (snapshot)
- **Evidence [VERIFIED]:** OP: investigating "Databricks' feature store … to prevent the model interface from being a leaky abstraction." u/RegaCaska (5 pts): "your test set has now influenced your training process and can no longer be said to represent unseen data" u/jpdowlin (2 pts): "your feature store does not differentiate between 1. model-independent transformations … and 2. model-dependent transformations (feature scaling, encoding…)"
- **Implication:** The versioned lake with 30 named preprocessing actions can enforce the model-dependent vs independent split automatically — a governance layer feature stores lack.

---

## THEME B — "Works in the notebook, fails in production" & training-serving skew

### F6. Churn model: 90% precision offline, useless in production
- **Year:** 2024
- **Source:** r/MachineLearning — "[D] Model performs good on test, but fails in production"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/1h5nfpt/d_model_performs_good_on_test_but_fails_in/
- **Engagement:** 15 upvotes, 46 comments (snapshot)
- **Evidence [VERIFIED]:** OP: "Getting ~90% precision & ~88% recall for train, validation and test sets. However, when running in production…" u/SuddenlyBANANAS: "That or you have a data leak between your test data and your training data" u/KD_A: "the model was trained on balanced data when your churn rate is not close to balanced."
- **Pain point:** Canonical offline/online gap; community diagnosis splits between distribution mismatch and leakage, with no way to tell which without re-investigation.
- **Implication:** Train-vs-production distribution gates (prevalence shift, calibration) would have caught this pre-deployment; concrete docs case study.

### F7. Training-serving skew named a top success factor for production ML
- **Year:** 2020
- **Source:** r/MachineLearning — "[D] Factors of successful ML(Ops) after 3+ years of ML in Production"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/j1xlcm/d_factors_of_successful_mlops_after_3_years_of_ml/
- **Engagement:** 354 upvotes, 90 comments
- **Evidence [VERIFIED]:** OP's success-factor #9: "Training-Serving-Skew — TL;DR: Correctly embed preprocessing to serving, and make sure you understand up- and downstream of your data."
- **Implication:** Replayable training + versioned preprocessing means the exact chain that trained the model is the one applied at serving — directly neutralizing skew.

### F8. Upstream schema changes "silently rot" credit/fraud models
- **Year:** 2026
- **Source:** r/mlops — "How are you guys catching upstream schema drift before it silently poisons your models in production?"
- **URL:** https://www.reddit.com/r/mlops/comments/1ta021b/how_are_you_guys_catching_upstream_schema_drift/
- **Engagement:** 13 upvotes, 11 comments
- **Evidence [VERIFIED]:** OP: "the feature pipelines ingest that skewed data, and our downstream ML models (specifically credit/fraud) just silently rot in production." u/Illustrious_Echo3222: "'schema valid' and 'model-safe' are totally different bars. A pipeline can be green and still feed the model garbage." u/Tricky_Ad9372: "they push a hotfix at 4pm on a friday and forget."
- **Implication:** Precisely the sentinel story: deterministic data gates between lake and training (PHI, missingness, range, cardinality, drift vs hashed baseline).

### F9. Notebook-to-production remains an unresolved workflow argument (2021→2025)
- **Sources & URLs:**
  - r/MachineLearning — "Notebook to Production [D]" (2021-10-07): https://www.reddit.com/r/MachineLearning/comments/q344pp/notebook_to_production_d/ — 15 comments [VERIFIED]. u/Individual-Milk-8654: "definitely don't deploy the notebook to production." u/Tolstoyevskiy: "refactor it into a python function that doesn't rely on any global variables hanging around in the notebook state."
  - r/MachineLearning — "[D]How to 'productionize' a jupyter notebook in a technical interview?" (2023-09-20): https://www.reddit.com/r/MachineLearning/comments/16nwxlv/ — 32 upvotes, 24 comments [SNIPPET]
  - r/MachineLearning — "[D] ML Pipelines completely in Notebooks within Databricks, thoughts?" (2025-11-10): https://www.reddit.com/r/MachineLearning/comments/1otcqo0/ [VERIFIED]. OP: "a notebook, to me, just sounds a bit crude."
- **Pain point:** Notebooks are where ML work happens, but hidden state makes them untrustworthy as production artifacts; the same tradeoff argued for 4+ years.
- **Implication:** The notebook API (explore/check/split/fit) is positioned exactly here: notebook feel, pipeline-grade guarantees — "the notebook that is production-grade."

---

## THEME C — Data drift, silent degradation & monitoring pain

### F10. Models fail without classic "drift" — the environment adapts around the model
- **Year:** 2026
- **Source:** r/mlops — "When models fail without 'drift': what actually breaks in long-running ML systems?"
- **URL:** https://www.reddit.com/r/mlops/comments/1q1sryi/when_models_fail_without_drift_what_actually/
- **Evidence [VERIFIED]:** OP: "the model looked fine in notebooks, passed offline eval, and even behaved well in early production. The problems showed up later" u/bobbruno: "every model fails after some time. Most drift will be in input, but not all - and not all input drift is that detectable."
- **Implication:** Gates + replayable training make "retire and retrain along the same audited data path" cheap — retraining becomes a rerun, not a project.

### F11. "Every check is green, and the model has been quietly wrong for three weeks"
- **Year:** 2026
- **Source:** r/mlops — "Your model is failing and your dashboards look fine"
- **URL:** https://www.reddit.com/r/mlops/comments/1wntjzy/your_model_is_failing_and_your_dashboards_look/
- **Evidence [VERIFIED]:** OP: "Every check you have is green, and the model has been quietly wrong for three weeks."
- **Implication:** Output-quality sentinels (calibration drift, confidence-distribution shifts) as first-class gates, alerts tied to the exact training-data hash that produced the model.

### F12. Silent drift: "nothing crashes, metrics look normal, but output quality quietly degrades"
- **Year:** 2025
- **Source:** r/mlops — "[D] What monitoring actually works for detecting silent model drift in production?"
- **URL:** https://www.reddit.com/r/mlops/comments/1ppblky/d_what_monitoring_actually_works_for_detecting/
- **Evidence [VERIFIED]:** OP: "nothing crashes, metrics look normal, but output quality quietly degrades over time."
- **Existing solutions & gaps:** Evidently, NannyML — from r/mlops (2023, 16 upvotes [VERIFIED]): u/olderthanyoda: "it does seem to work, but I feel it's too clunky. Not sure what the industry standard is." Gap: opinionated, cheap, default-on monitoring.
- **Implication:** Demand confirmed for drift findings vs hashed baselines — deterministic, not statistics-PhD-required.

### F13. LLM-era teams face the same silent-regression problem
- **Year:** 2025
- **Source:** r/mlops — "How are you all catching subtle LLM regressions / drift in production?"
- **URL:** https://www.reddit.com/r/mlops/comments/1ovtr8c/how_are_you_all_catching_subtle_llm_regressions/
- **Evidence [VERIFIED]:** OP: "quiet LLM regressions—model updates or tiny prompt tweaks that subtly change behavior and only show up when downstream logic breaks."
- **Implication:** Version-pinned, replayable evaluation against fixed hashed datasets generalizes the replayable-training concept to the LLM era — a growth direction.

### F14. "~95% of AI pilots never make it to prod"
- **Year:** 2025
- **Source:** r/mlops — "Why do so many AI pilots fail to reach production?"
- **URL:** https://www.reddit.com/r/mlops/comments/1nlamgg/why_do_so_many_ai_pilots_fail_to_reach_production/
- **Evidence [VERIFIED]:** OP: "MIT reported that ~95% of AI pilots never make it to prod." (OP's attribution; treat the 95% as the OP's cited figure.)
- **Implication:** One governed explore→check→split→fit path attacks pilot-to-production mortality.

---

## THEME D — Reproducibility, data lineage & experiment-tracking failures

### F15. "Which dataset version did I use?" — data-transformation tracking is an unsolved gap
- **Year:** 2026
- **Source:** r/MachineLearning — "[D] How do you actually track which data transformations went into your trained models?"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/1qovjyh/d_how_do_you_actually_track_which_data/
- **Engagement:** 24 upvotes, 23 comments (snapshot)
- **Evidence [VERIFIED]:**
  - OP: "which dataset version did I use? Which preprocessing script? Did I merge the demographic data before or after normalization?"
  - OP: "MLflow (tracks experiments, not data transformations)"
  - OP: "Git commits (but I forget to commit datasets) … 'Just being more disciplined' (lol)"
  - u/Achilles_411: "Every solution depends on human discipline to work."
  - u/Big-Coyote-1785: "The reality is that I panic when I realize I need to go back."
- **Implication:** Versioned lake + recorded action chain + data-hash-per-run is this thread as a requirements doc; the market named the gap in its own words.

### F16. Data lineage: "most teams do it manually (or not at all)"
- **Year:** 2026
- **Source:** r/MachineLearning — "[D] How do you track data lineage in your ML pipelines?"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/1r7usv0/d_how_do_you_track_data_lineage_in_your_ml/
- **Engagement:** 18 upvotes, 22 comments (snapshot)
- **Evidence [VERIFIED]:** OP: "how many teams have no systematic way to track which data went into which model" u/whatwilly0ubuild: teams are "doing nothing and hoping nobody asks hard questions about model provenance."
- **Implication:** Automatic always-on lineage (every fit recorded against dataset hash + action chain) is a headline differentiator.

### F17. Experiment tracking: "hundreds of runs and I forget why I ran half of them"
- **Year:** 2026
- **Source:** r/MachineLearning — "[D] How do you track your experiments?"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/1r0uzf6/d_how_do_you_track_your_experiments/
- **Engagement:** 23 upvotes, 20 comments (snapshot)
- **Evidence [VERIFIED]:** OP: "after a few weeks, I always end up with hundreds of runs and forget why I ran half of them."
- **Implication:** Runs born from an explicit check/split/fit intent in a governed session answer the "why" question trackers can't.

### F18. Reproducibility is the #1 "issue nobody talks about" in ML
- **Year:** 2024
- **Source:** r/MachineLearning — "[D] What are issues in AI/ML that no one seems to talk about?"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/1dup0vs/d_what_are_issues_in_aiml_that_no_one_seems_to/
- **Engagement:** 135 upvotes, 193 comments (snapshot)
- **Evidence [VERIFIED]:** u/odd_lama (78 pts): "The vast majority of projects I come across are in no way reproducible." — "It starts with the dataset not being published in the form it is used…"
- **Implication:** Replayable training with pinned data hash + code + config is the antidote. (HN corroboration: McGill "ML Reproducibility Checklist," 160 pts, https://news.ycombinator.com/item?id=21883615.)

### F19. "I can't even match their reported baseline" — reproduction failures block progress
- **Year:** 2026
- **Sources & URLs:**
  - r/MachineLearning — "Struggling to reproduce paper results before improving them" (2026-05-05): https://www.reddit.com/r/MachineLearning/comments/1t4dkew/ — 80 upvotes, 49 comments [VERIFIED]. OP: "The issue is I can't even match their reported baseline. The paper reports ~77% accuracy" u/CountBayesie (23 pts): "The reproducibility crisis is absolutely real"
  - r/MachineLearning — "Couldn't reproduce a published paper's numbers with its own code and settings" (2026-11-02): https://www.reddit.com/r/MachineLearning/comments/1xm64of/ — 44 upvotes, 17 comments [VERIFIED]. OP: "I reran it with the authors' released code and the exact hyperparameters listed in their paper." OP: "on two benchmarks my reproduction is clearly lower, by several points, over three seeds."
- **Implication:** Exactly-replayable runs (data hash + split hash + preprocessing chain + seeds) are the antidote.

### F20. Community verdict: 4 of 7 checked claims irreproducible; demands to desk-reject codeless papers
- **Year:** 2026
- **Sources & URLs:**
  - r/MachineLearning — "Failure to Reproduce Modern Paper Claims [D]" (2026-04-15): https://www.reddit.com/r/MachineLearning/comments/1sml5fo/ — 177 upvotes, 48 comments [VERIFIED]. OP: "out of 7 checked claims, 4 were irreproducible, with 2 having active unresolved issues on Github." u/siegevjorn: "who knows if they trained on validation set a little to boost up that 1%?"
  - r/MachineLearning — "It's time to desk reject papers that don't include code that can reproduce the results [D]" (2026-08-03): https://www.reddit.com/r/MachineLearning/comments/1vei12v/ — 249 upvotes, 56 comments [VERIFIED]. OP: "Of the 5 papers that provided at least some code, 3 of them contained obvious bugs that completely invalidated the results."
  - r/MachineLearning — "Reproducibility seems to be headed towards irrelevance in ML research" (2026-09-06): https://www.reddit.com/r/MachineLearning/comments/1w92eis/ — 91 upvotes, 48 comments [VERIFIED].
- **Implication:** Deterministic gates would have caught "trained on validation" — position AgentML Studio as what artifact evaluation should require (train/val/test hashes + gate report attached to every submission).

---

## THEME E — Data prep/cleaning eats the day; "data work is the job"

### F21. "Data cleaning is easily 80% of any ML project" — and you don't know if you cleaned it right
- **Year:** 2025
- **Source:** r/MachineLearning — "[D] Data cleaning pain points? And how you solve them"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/1itahgm/d_data_cleaning_pain_points_and_how_you_solve_them/
- **Evidence [VERIFIED]:** u/khaleesi-_-: "Data cleaning is easily 80% of any ML project." — "You often don't know if you've cleaned it 'right' until you're deep into modeling."
- **Implication:** The explore→check loop turns "did I clean it right?" into deterministic gate findings *before* fit — the exact verification step this thread says is missing.

### F22. "70–90% of everyone's time" on data prep while all tooling investment goes to modeling
- **Year:** 2024
- **Source:** r/datascience (adjacent) — "why is all dev tool innovation in the AI/ML space focused on the least time consuming stuff?"
- **URL:** https://www.reddit.com/r/datascience/comments/1c0bof0/why_is_all_dev_tool_innovation_in_the_aiml_space/
- **Engagement:** 117 upvotes, 76 comments
- **Evidence [VERIFIED]:** OP: "Every DS, DE, and MLE I speak to (including myself) spends a majority of their time focused on data prep." OP: "Even though this is taking up 70-90% of everyone's time" u/living_david_aloca: "Data quality simply trumps engineering quality."
- **Implication:** AgentML Studio's positioning statement, verbatim from the market — the industry's own complaint is that nobody builds guardrailed *data* tooling.

### F23. Novices quit over cleaning: "months to finish the whole model fitting process"
- **Year:** 2023
- **Source:** r/datascience (adjacent) — "I am too slow at data cleaning…"
- **URL:** https://www.reddit.com/r/datascience/comments/104nmtj/i_am_too_slow_at_data_cleaning_it_takes_me_more/
- **Engagement:** 78 upvotes, 69 comments
- **Evidence [VERIFIED]:** u/edugomez28: "This is the job, 90% of your time is cleaning the data."
- **Implication:** Notebook-API explore + one-click versioned cleaning actions shrink the barrier that makes juniors abandon projects.

### F24. Enterprise AI bottleneck: "data prep operations," not modeling
- **Year:** 2026
- **Source:** r/mlops — "The bottleneck I keep seeing in enterprise AI isn't modeling. It's data prep operations."
- **URL:** https://www.reddit.com/r/mlops/comments/1rleld8/the_bottleneck_i_keep_seeing_in_enterprise_ai/
- **Evidence [VERIFIED]:** OP: "Teams spend most of their planning energy on model choice, but the project risk sits upstream in data prep." u/OddCryptographer2266: "most AI projects fail in data, not models" — "lineage/auditability → hardest to fix later"
- **Implication:** Supports the 7 industry-domain-harness strategy: productize the handoffs (ingest→clean→split→fit) that enterprises lose projects on.

### F25. MLE day-to-day reality: modeling is ~0–10% of the job
- **Years:** 2022–2025
- **Sources & URLs:**
  - r/MachineLearning — "[D] Professional ML engineers: How much of your day to day job involves math and proofs?" (2022-07-29): https://www.reddit.com/r/MachineLearning/comments/waxe4u/ — 224 upvotes, 101 comments [VERIFIED post]. Top comment [SNIPPET] u/globalminima (173 pts): "Only a small portion (10%) of my time is spent building/optimising models, most is spent software engineering, building APIs, cloud architecture"
  - r/MachineLearning — "[D] ML Engineers, what portion of your work is deployment pipelines vs model building?" (2024-05-17): https://www.reddit.com/r/MachineLearning/comments/1cub74b/ — 48 upvotes, 40 comments [VERIFIED post]. Top comment [SNIPPET] u/LyleLanleysMonorail (35 pts): "100% deployment pipelines. 0% model building. The modeling is for the data scientists."
  - r/MachineLearning — "[D] Is model-building really only 10% of ML engineering?" (2025-12-21): https://www.reddit.com/r/MachineLearning/comments/1przhag/ — 9 comments [VERIFIED]. u/TechySpecky (8 pts): "Most of my job is meetings, unit tests, CI pipeline stuff and fixing code." u/Celmeno: "As an ML engineer it is far less than 10%. I would be surprised if it was 1%"
- **Implication:** Buyer-persona insight: MLEs value anything that removes undifferentiated plumbing; CLI + MCP server meets them inside existing CI/automation habits.

---

## THEME F — Debugging ML models ≠ debugging software

### F26. "Bugs can take so long to find in ML" — paranoia as methodology
- **Year:** 2021
- **Source:** r/MachineLearning — "[Discussion] The most painful thing about machine learning"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/r8ce7f/discussion_the_most_painful_thing_about_machine/
- **Engagement:** 215 upvotes, 57 comments
- **Evidence [VERIFIED]:** OP: "with all other code its usually easier to test out and spot bugs quicker, but for ML its always a very long process" u/rjkaplan (145 pts, ex-Tesla Autopilot): "It pays to be paranoid. Bugs can take so long to find in ML"
- **Implication:** Encode the folklore as deterministic gates/findings — turning senior-engineer paranoia into product behavior.

### F27. The original debugging taxonomy: NaNs, init, dropout-at-test-time
- **Year:** 2016
- **Source:** r/MachineLearning — "What does 'debugging' a deep net look like?"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/46b8dz/what_does_debugging_a_deep_net_look_like/
- **Evidence [VERIFIED]:** OP: "researchers spend more time debugging deep neural nets than training them." u/benanne (15 pts): "A lot of neural net 'bugs' are related to initialisation: if you don't initialise the net properly, the training will not converge."
- **Implication:** Ten years of the same failure catalog = structural, durable demand for automated findings.

### F28. Modern debugging wish-list: OOMs with no attribution, silent NCCL hangs
- **Year:** 2025
- **Source:** r/MachineLearning — "[D] What debugging info do you wish you had when training jobs fail?"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/1px7sqm/d_what_debugging_info_do_you_wish_you_had_when/
- **Evidence [VERIFIED]:** OP (pain list): "OOMs that happen at random steps with no clear attribution… Cryptic distributed training errors (NCCL timeouts, rank mismatches)" u/maxim_karki (9 pts): "NCCL would just silently hang on one node while the others kept going.. took us 3 days to figure out it was a faulty NIC"
- **Implication:** Practitioners crave *attribution* (which input/which stage); deterministic gates provide it for the data side.

### F29. "The workflow completes but the final result is still wrong" — and data problems found too late
- **Year:** 2026
- **Sources & URLs:**
  - r/MachineLearning — "when a run is wrong but nothing actually failed, where do you start?" (2026-09-08): https://www.reddit.com/r/MachineLearning/comments/1waewc3/ — 10 comments [VERIFIED]. OP: "everything says success. no exceptions no failed tool calls… the workflow completes but the final result is still wrong"
  - r/MachineLearning — "Data-centric debugging for teams training neural nets [P]" (WeightsLab, 2026-06-21): https://www.reddit.com/r/MachineLearning/comments/1ubwcat/ [VERIFIED]. Pitch: "If you've ever spent hours debugging a training run only to discover it was a data problem all along"
- **Implication:** Pre-fit gates catch "data problem" *before* the expensive run. Competitor signal: data-centric debugging is an emerging niche.

---

## THEME G — Evaluation distrust, leaderboard leakage & metric gaming

### F30. Kaggle leakage, proven: House Prices labels scraped; Petfinder winner disqualified
- **Years:** 2020, 2023
- **Sources & URLs:**
  - r/MachineLearning — "[D] Kaggle House Price Competition Low Scores" (2023-11-14): https://www.reddit.com/r/MachineLearning/comments/17v3nr2/ — 7 comments [VERIFIED]. u/ng_guardian (15 pts): "they found the labels of the test data and are cheating by training on the test data."
  - r/MachineLearning — "[N] Kaggle Petfinder.my Contest: First Place Winner Disqualified" (2020-01-10): https://www.reddit.com/r/MachineLearning/comments/emus6a/ — 174 upvotes, 51 comments [VERIFIED]. OP: "the winner cheated by scraping data outside of the provided datasets and obfuscating that fact."
- **Implication:** Proves leakage detection is valuable even for experts; seeded-ablation (48/48) resonates with an audience that knows these scandals by name.

### F31. Leaderboard overfitting: "radically different rankings" on the private set; Baidu's test-set tuning
- **Years:** 2015, 2017
- **Sources & URLs:**
  - r/MachineLearning — "[D] How does iterative hyperparameter search not lead to overfitting?" (2017-07-09): https://www.reddit.com/r/MachineLearning/comments/6m9c1o/ — 32 upvotes, 13 comments. u/geebr (34 pts) [SNIPPET]: "seen all the time in Kaggle competitions where people engineer solutions which end up overfitting the leaderboard."
  - r/MachineLearning — "Baidu forced to withdraw last month's ImageNet test results" (2015-06-04): https://www.reddit.com/r/MachineLearning/comments/38ivnb/ — 123 upvotes, 52 comments. u/BoojumG (55 pts) [SNIPPET]: "They were tuning to the test set by making many submissions and tweaking as they went to get a better score."
- **Implication:** Validates split-discipline gates (holdout access metering, single-touch test policy); "you tuned on the test set" must be a *detection*, not a proverb.

### F32. "The test set instantly becomes a glorified validation set"
- **Year:** 2021
- **Source:** r/MachineLearning — "[D] Test set - just a glorified validation set?"
- **URL:** https://www.reddit.com/r/MachineLearning/comments/qzsrdw/d_test_set_just_a_glorified_validation_set/
- **Engagement:** 87 upvotes, 53 comments
- **Evidence [VERIFIED post]:** OP: "As soon as you tweak a single thing, doesn't the test set instantly become some kind of glorified validation set?"
- **Implication:** Meter holdout access (hash-verified, timestamped evaluations) and flag "test set consulted N times since last change" — a novel gate no commenter could name a tool for.

---

## Top 5 AgentML Studio opportunities from this research (ranked)

1. **Pre-split leakage detection as the flagship gate (F1–F5).** The oldest (2018) and freshest (Nov 2026) threads describe the *same* bug class — statistics fitted before splitting, duplicates/entities straddling splits, future-touching features — with no tooling answer named in any thread, ever. Evidence: F1 (PCA on whole dataset, 59-pt comment), F2 (2019 paper + 2026 "beginner trap"), F3 (backtests "won't raise an error"). Leakage/entity-overlap/sentinel gates + hash-verified splits are the direct answer, and the seeded 48/48 ablation is the proof format this audience already trusts (F30).

2. **Data lineage & transformation provenance — "what data went into this model?" (F15–F17).** Three separate 2026 threads independently name MLflow's gap ("tracks experiments, not data transformations"), describe panic-reconstruction ("which dataset version did I use?"), and report teams "doing nothing and hoping nobody asks." The market is asking, in writing, for versioned-lake + recorded-action-chain + data-hash-per-run; the only named competition (DVC, autolineage prototypes) is admitted to be fragile because it depends on human discipline.

3. **Production-gap gates: train-vs-serve distribution, skew, and schema sentinels (F6–F8, F11–F12).** The churn 90%-offline-fails-in-prod thread (F6), the 354-upvote training-serving-skew canon (F7), "silently rot in production" schema drift (F8), and "dashboards green, model wrong for three weeks" (F11) form a consistent demand: checks at the data/model boundary against a training-time baseline. Incumbents (Evidently, NannyML) are described as clunky with no industry standard.

4. **Notebook-native, production-grade workflow (F9, F21–F23).** The 2021→2025 notebook debate is unresolved because notebooks win on ergonomics and lose on state/order/leakage discipline; meanwhile 70–90% of time goes to data prep that "you don't know you've cleaned right until deep into modeling." explore/check/split/fit over a versioned lake is the synthesis both sides describe wanting.

5. **Replayable training as the reproducibility product (F18–F20).** High-engagement 2026 threads (177, 249, 91 upvotes) document 4/7 irreproducible claims, bugs in released code that "completely invalidated the results," and authors' own code missing published numbers. Every suggested remedy is punitive/process; none makes a run *intrinsically* replayable. Replayable training (pinned data hash + split hash + action chain + seeds) converts the community's enforcement debate into a product property.

**Honorable mention:** Data-centric debugging (F29) — "hours debugging to discover it was a data problem" — is an emerging niche where pre-fit deterministic findings are naturally ahead.

---

## Sources (all URLs)

**r/MachineLearning:** [965zgf](https://www.reddit.com/r/MachineLearning/comments/965zgf/d_tell_me_about_how_you_were_a_victim_of_data/) · [utfuzj](https://www.reddit.com/r/MachineLearning/comments/utfuzj/discussion_data_preprocessing_before_or_after/) · [al3u4x](https://www.reddit.com/r/MachineLearning/comments/al3u4x/190108974_rescaling_and_other_forms_of/) · [1j392dd](https://www.reddit.com/r/MachineLearning/comments/1j392dd/d_benefits_of_purged_cv_in_time_series/) · [1jzwuiz](https://www.reddit.com/r/MachineLearning/comments/1jzwuiz/d_is_normalizing_before_traintest_split_a_data/) · [kxgnk1](https://www.reddit.com/r/MachineLearning/comments/kxgnk1/d_data_leakage_by_early_stopping) · [1h5nfpt](https://www.reddit.com/r/MachineLearning/comments/1h5nfpt/d_model_performs_good_on_test_but_fails_in/) · [j1xlcm](https://www.reddit.com/r/MachineLearning/comments/j1xlcm/d_factors_of_successful_mlops_after_3_years_of_ml/) · [eorksx](https://www.reddit.com/r/MachineLearning/comments/eorksx/p_how_do_you_ensure_consistency_in_feature/) · [q344pp](https://www.reddit.com/r/MachineLearning/comments/q344pp/notebook_to_production_d/) · [16nwxlv](https://www.reddit.com/r/MachineLearning/comments/16nwxlv/dhow_to_productionize_a_jupyter_notebook_in_a/) · [1otcqo0](https://www.reddit.com/r/MachineLearning/comments/1otcqo0/d_ml_pipelines_completely_in_notebooks_within/) · [191rdwq](https://www.reddit.com/r/MachineLearning/comments/191rdwq/p_i_built_marimo_an_opensource_reactive_python/) · [1qovjyh](https://www.reddit.com/r/MachineLearning/comments/1qovjyh/d_how_do_you_actually_track_which_data/) · [1r7usv0](https://www.reddit.com/r/MachineLearning/comments/1r7usv0/d_how_do_you_track_data_lineage_in_your_ml/) · [1r0uzf6](https://www.reddit.com/r/MachineLearning/comments/1r0uzf6/d_how_do_you_track_your_experiments/) · [1jzjy7f](https://www.reddit.com/r/MachineLearning/comments/1jzjy7f/d_experiment_tracking_for_student_researchers/) · [1dup0vs](https://www.reddit.com/r/MachineLearning/comments/1dup0vs/d_what_are_issues_in_aiml_that_no_one_seems_to/) · [1t4dkew](https://www.reddit.com/r/MachineLearning/comments/1t4dkew/struggling_to_reproduce_paper_results_before/) · [1xm64of](https://www.reddit.com/r/MachineLearning/comments/1xm64of/couldnt_reproduce_a_published_papers_numbers_with/) · [1sml5fo](https://www.reddit.com/r/MachineLearning/comments/1sml5fo/failure_to_reproduce_modern_paper_claims_d/) · [1vei12v](https://www.reddit.com/r/MachineLearning/comments/1vei12v/its_time_to_desk_reject_papers_that_dont_include/) · [1w92eis](https://www.reddit.com/r/MachineLearning/comments/1w92eis/reproducibility_seems_to_be_headed_towards/) · [1itahgm](https://www.reddit.com/r/MachineLearning/comments/1itahgm/d_data_cleaning_pain_points_and_how_you_solve_them/) · [waxe4u](https://www.reddit.com/r/MachineLearning/comments/waxe4u/d_professional_ml_engineers_how_much_of_your_day/) · [1cub74b](https://www.reddit.com/r/MachineLearning/comments/1cub74b/d_machine_learning_engineers_what_portion_of_your/) · [1przhag](https://www.reddit.com/r/MachineLearning/comments/1przhag/d_is_modelbuilding_really_only_10_of_ml/) · [r8ce7f](https://www.reddit.com/r/MachineLearning/comments/r8ce7f/discussion_the_most_painful_thing_about_machine/) · [46b8dz](https://www.reddit.com/r/MachineLearning/comments/46b8dz/what_does_debugging_a_deep_net_look_like/) · [1px7sqm](https://www.reddit.com/r/MachineLearning/comments/1px7sqm/d_what_debugging_info_do_you_wish_you_had_when/) · [1waewc3](https://www.reddit.com/r/MachineLearning/comments/1waewc3/when_a_run_is_wrong_but_nothing_actually_failed/) · [1ubwcat](https://www.reddit.com/r/MachineLearning/comments/1ubwcat/datacentric_debugging_for_teams_training_neural/) · [17v3nr2](https://www.reddit.com/r/MachineLearning/comments/17v3nr2/d_kaggle_house_price_competition_low_scores/) · [emus6a](https://www.reddit.com/r/MachineLearning/comments/emus6a/n_kaggle_petfindermy_contest_first_place_winner/) · [6m9c1o](https://www.reddit.com/r/MachineLearning/comments/6m9c1o/d_how_does_iterative_hyperparameter_search_not/) · [38ivnb](https://www.reddit.com/r/MachineLearning/comments/38ivnb/baidu_forced_to_withdraw_last_months_imagenet_test/) · [qzsrdw](https://www.reddit.com/r/MachineLearning/comments/qzsrdw/d_test_set_just_a_glorified_validation_set/)

**r/mlops:** [1ta021b](https://www.reddit.com/r/mlops/comments/1ta021b/how_are_you_guys_catching_upstream_schema_drift/) · [167het6](https://www.reddit.com/r/mlops/comments/167het6/preventing_data_leakage_when_using_a_feature_store/) · [1q1sryi](https://www.reddit.com/r/mlops/comments/1q1sryi/when_models_fail_without_drift_what_actually/) · [1wntjzy](https://www.reddit.com/r/mlops/comments/1wntjzy/your_model_is_failing_and_your_dashboards_look/) · [1ppblky](https://www.reddit.com/r/mlops/comments/1ppblky/d_what_monitoring_actually_works_for_detecting/) · [15z3bfo](https://www.reddit.com/r/mlops/comments/15z3bfo/model_performance_in_production/) · [1ovtr8c](https://www.reddit.com/r/mlops/comments/1ovtr8c/how_are_you_all_catching_subtle_llm_regressions/) · [1nlamgg](https://www.reddit.com/r/mlops/comments/1nlamgg/why_do_so_many_ai_pilots_fail_to_reach_production/) · [1rleld8](https://www.reddit.com/r/mlops/comments/1rleld8/the_bottleneck_i_keep_seeing_in_enterprise_ai/) · [14fpw60](https://www.reddit.com/r/mlops/comments/14fpw60/data_quality/)

**Adjacent subreddits (labeled in findings):** [r/datascience 1gf275t](https://www.reddit.com/r/datascience/comments/1gf275t/can_data_leak_from_the_training_set_to_the_test/) · [r/learnmachinelearning 1xl0970](https://www.reddit.com/r/learnmachinelearning/comments/1xl0970/data_leakage_from_preprocessing_the_same_workflow/) · [r/datascience 1c0bof0](https://www.reddit.com/r/datascience/comments/1c0bof0/why_is_all_dev_tool_innovation_in_the_aiml_space/) · [r/datascience 104nmtj](https://www.reddit.com/r/datascience/comments/104nmtj/i_am_too_slow_at_data_cleaning_it_takes_me_more/)

**Hacker News (secondary):** [ML Reproducibility Checklist (160 pts, 2019)](https://news.ycombinator.com/item?id=21883615) · [Pete Warden, "The ML Reproducibility Crisis" (2018)](https://news.ycombinator.com/item?id=16618063)

---

**Research integrity notes:** (1) Reddit blocked all direct fetches; verification was done via the PullPush and Arctic Shift archive APIs — upvote counts are archive-time snapshots and may lag live values. (2) Quotes marked [SNIPPET] came from search-engine snippets of Reddit pages and could not be re-fetched independently. (3) No thread, quote, number, or URL in this report is invented; where a claim (e.g., the MIT ~95% figure) is itself an OP's assertion, it is attributed as such. (4) r/mlengineering specifically yielded no separately indexed threads in this search engine; that subreddit's themes are covered by r/MachineLearning and r/MLOps equivalents.
