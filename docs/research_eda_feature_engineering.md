# EDA, feature engineering and validation: research-backed build list

Compiled 2026-12-10 from three literature/practice reviews (papers, official docs and named
practitioner write-ups). Every item lists its source; "status" tracks what AgentML Studio ships.
Items are ordered by expected everyday value, cheap ones first.

## A. Understanding the data (EDA / validation)

| # | Check | Algorithm and defaults from the source | Status |
|---|---|---|---|
| A1 | Grain, key, entity, time span, column health, target links, redundancy | profiling + rank/grouped AUROC, Spearman | shipped: `explore()` |
| A2 | Per-feature train/test (or old/new) skew | L-infinity for categoricals (TFDV example 0.01); Jensen-Shannon / Wasserstein >= 0.1 above 1000 rows, KS / chi-square p < 0.05 below (Evidently). Breck et al. advise distances over hypothesis tests on large data. [Breck 2019](https://mlsys.org/Conferences/2019/doc/2019/167.pdf), [TFDV](https://www.tensorflow.org/tfx/data_validation/get_started), [Evidently](https://docs.evidentlyai.com/metrics/customize_data_drift) | shipped: `compare()` |
| A3 | Exact duplicates across splits; identical features with conflicting labels | hash feature columns; flag any hash with more than one label. [Kapoor & Narayanan L1.4](https://arxiv.org/pdf/2207.07048), [Shome et al. data smells](https://arxiv.org/pdf/2203.08007) | shipped: `compare()` and `explore().conflicting_labels` |
| A4 | Unseen categories and schema conformance | new/missing columns, out-of-domain categorical values, type changes; the three most common production anomalies in Breck et al.; Deequ suggestion rules [Schelter 2018](https://www.vldb.org/pvldb/vol11/p1781-schelter.pdf) | shipped: `compare()` |
| A5 | Adversarial validation | classifier train-vs-test; AUC ~0.5 = no shift; top features = drifting ones; iterate dropping. [Uber 2020](https://arxiv.org/abs/2004.03045), [follow-up](https://arxiv.org/pdf/2310.03778) | shipped: `compare()` (per-feature + 5-fold HGB AUC) |
| A6 | Missingness patterns / MNAR | co-missing column combinations; AUROC of each missing indicator vs target. [Kuhn & Johnson ch. 8](https://feat.engineering/08-Handling_Missing_Data.html) | shipped: `explore().missingness` |
| A7 | Quality metrics over time | per-period row count, missing %, mean, distinct; alert beyond k sigma (Deequ OnlineNormal) | shipped: `explore().over_time` (3 sigma or 10%) |
| A8 | Numbers stored as text / unit smells | share of values that parse as numbers in a text column [Shome et al.](https://arxiv.org/pdf/2203.08007) | shipped: column flag |
| A9 | Imbalance score | 1 - entropy / log2(k), alert > 0.5 (ydata-profiling) | shipped: column flag |
| A10 | Label noise | confident learning (cleanlab) - expensive, on request | later |
| A11 | Non-IID ordering | kNN index-gap test (cleanlab non_iid) - moderate | later |

## B. Feature engineering

| # | Technique | Algorithm / leakage control | Status |
|---|---|---|---|
| B1 | Point-in-time entity history | rolling stats over `[t - w, t)`, days since previous event | shipped: `history_features()` |
| B2 | Group aggregations relative to the group | group mean/std/count fitted on train; value minus / divided by / z-score within group. [Deotte, NVIDIA](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-kaggle-competition-with-feature-engineering-using-nvidia-cudf-pandas/), [IEEE-CIS 1st place](https://www.kaggle.com/c/ieee-fraud-detection/discussion/111453) | shipped: `Encoder(group_by, values)` |
| B3 | Out-of-fold smoothed target encoding | lambda = n/(m+n), m = var_c/var_all (smooth="auto"); 5-fold cross-fitting on train, entity-grouped folds; full-train map for test. [scikit-learn](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder), [Kuhn & Johnson ch. 5](https://feat.engineering/05-Encoding_Categorical_Predictors.html) | shipped: `Encoder(target)` (matches scikit-learn exactly) |
| B4 | Count / frequency encoding | train counts; unseen = 0. [CatBoost](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic) | shipped |
| B5 | Rare-category pooling | levels under `rare_min` share of train -> `__rare__`, unseen too (scikit-learn infrequent categories) | shipped |
| B6 | Missing indicators | `col_missing` for columns with any missing value in train ([Kuhn & Johnson ch. 8](https://feat.engineering/08-Handling_Missing_Data.html#encoding-missingness)) | shipped |
| B7 | Ordered (CatBoost) target statistics for time-ordered data | prior-smoothed stats over earlier rows only. [Prokhorenkova et al.](https://arxiv.org/abs/1706.09516) | next |
| B8 | Entity trend / recency | first-seen age, events to date, slope of value over past events. [tsfresh](https://www.sciencedirect.com/science/article/pii/S0925231218304843), [Deep Feature Synthesis](https://groups.csail.mit.edu/EVO-DesignOpt/groupWebSite/uploads/Site/DSAA_DSM_2015.pdf) | shipped: events_to_date, days_since_first, window slope |
| B9 | As-of (point-in-time) join of a feature table | `merge_asof(direction="backward", allow_exact_matches=False, tolerance=ttl)`. [pandas](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html), [Feast](https://docs.feast.dev/getting-started/concepts/point-in-time-joins) | shipped: `asof_join()` |
| B10 | Ratios and categorical crosses | user-chosen numerator/denominator, zero-safe; pairwise category concatenation ([Kuhn & Johnson ch. 7](https://feat.engineering/07-Detecting_Interaction_Effects.html)) | next |
| B11 | Cyclical date parts; Yeo-Johnson / quantile transforms | sin/cos with period; train-fitted transforms - help linear models only (trees are invariant) | later |

## C. Feature selection and honest validation

| # | Method | Defaults | Status |
|---|---|---|---|
| C1 | Permutation importance on a held-out fold | n_repeats 5 (docs examples 30); cluster correlated features first. [scikit-learn](https://scikit-learn.org/stable/modules/permutation_importance.html) | shipped: `TrainedModel.importance()` |
| C2 | PSI per feature per period | reference deciles; < 0.10 stable, 0.10-0.25 check, > 0.25 shifted (rules of thumb, inflated on small samples) | partial: `compare()` reports PSI per numeric feature; per-period PSI next |
| C3 | Null-importance selection | ~80 target-shuffled refits, empirical p-values. [Altmann 2010](https://pubmed.ncbi.nlm.nih.gov/20385727/) - heavy, on request | later |
| C4 | Purged / embargoed time CV | K blocks, purge overlapping label windows, embargo ~1%. [Bergmeir & Benitez 2012](https://dl.acm.org/doi/abs/10.1016/j.ins.2011.12.028) | later |
| C5 | Boruta, stability selection | heavy; on request | later |

Where sources disagree: drift thresholds (TFDV L-inf 0.01 vs Evidently 0.1; PSI bands are
conventions); hypothesis tests on large data over-alert (Breck et al.); adversarial validation
can false-alarm (a 5x2 CV McNemar test is suggested).
