# R2 — Feature Engineering & Encoding Research: The Encoding Decision Map, TE-OOF Discipline, Winner Evidence, AutoFE Convergence, and the Build Order
**Wave:** 12 (W12-R2, research-first) · **Base:** main @ `bd36918` · **Date:** 2026-12-16 · **Agent:** R2 (FE & Encoding)
**Directive (product owner, WAVE12_PLAN.md verbatim intent):** "Feature engineering is THE most important thing (encoding, one-hot, making data ready)... look for studies, papers, real examples, real notebooks — how the experts did it, then we do the same."
**Method:** every external claim carries [V] = year + URL + verbatim ≤25 words. Every internal claim carries a file/KC anchor. Counted the action registry myself: **34 action IDs** at bd36918 (`len(studio.actions.ACTIONS)`) — the brief's "36" is disclosed as approximate; the substance (no target/frequency/interaction/scaling action) is exact and verified.

---

## 0. Headline findings

1. **The encoding choice is a decision map, not a default — and the #1 Kaggle winner states our own arbitration law verbatim:** "you have the choice of telling LGBM that they are categorical or... treat it as numerical... Try both ways and see which gives the highest CV" (Deotte, IEEE-CIS 1st place, 2019 [V]). Our `categorical_strategy="auto"` inner-split arbitration (trainer.py:246, KC14-measured) IS this law, shipped.
2. **One-hot vs native is a GBDT-vs-linear regime split.** LightGBM's own docs: one-hot is "suboptimal for tree learners" (2025 [V]) and native Fisher-partitions "often perform better" (2025 [V]); sklearn: one-hot is for low cardinality, target encoding for high cardinality where one-hot "would inflate the feature space" (2025 [V]).
3. **Naive target encoding is the single worst-documented leakage mechanism:** +2.42 mean AUC inflation (95% CI 0.62–4.89) in the 2026 controlled benchmark [V]; sklearn's own demo shows train 0.858 vs test 0.634 without cross-fitting [V]. The fix is standardized: OOF/cross-fitting + empirical-Bayes smoothing (Micci-Barreca 2001 [V]; sklearn `fit_transform` [V]; CatBoost ordered statistics [V]).
4. **The winner notebooks converge on a small vocabulary — counts, target(OOF), interactions, group-stats — and on stating its cost honestly:** the Criteo 2014 winner admits "The hashing trick do not contribute any improvement on the leaderboard" [V]; the Porto 2017 winner's entire FE was "removed *calc, added 1-hot to *cat" [V]; the Allstate 2016 winner's best single rode "two-way... three, four, five and seven-way interactions" [V]; Deotte's 2025 wins are single models built on TE+CE+groupbys [V].
5. **Our own campaign already measured the map:** native won Amazon (+0.016 AUC), Pump-it-Up (inner 0.51522 vs 0.53921), SF Crime; one-hot won Porto (−0.0243 Gini native trap, confirmed +0.0239 by forced arbitration at KC14b); count features alone were worth **+0.01236 AUC on CTP** (KC14 §CTP); code-maps collapsed Criteo 469→79 columns (KC12b).
6. **The honest negatives matter as much:** KC11b measured native codes **amplifying** a label leak (inner 0.039 vs 1.32 one-hot) — encoding changes leak amplification, so every new encoding action must run the existing fingerprint screens. Dellinger's Home Credit TE was worth "+just under 0.001" [V, via doc 16] — TE is regime-dependent, which is exactly why it belongs in arbitration, not defaults.
7. **The AutoFE systems converge on OUR shape:** rare-pooling ("Other" ≥100 levels, AutoGluon [V]), missing-as-own-category [V], counts/frequency as a first-class operator (OpenFE's `Freq` [V]), groupby-aggregations as the strongest generator (Deotte [V]; OpenFE operators [V]) — and classic context-free AutoFE barely moves a strong GBDT stack (+0.001–0.003 on RF in CAAFE's table, 2024 [V]).
8. **The gap is wiring, not math.** `studio/encoding.py` already implements entity-grouped OOF-TE (sklearn `smooth='auto'` semantics), counts, rare pooling, missing flags and group-relative stats — planted-noise-tested (tests/test_encoding.py) — but none of it is an ACTION (34-action registry has no `target_encode`/`frequency_encode`/`interaction`/`scale`), none of it is proposed by `prep suggest`, and the trainer matrix path never sees it. The MLE audit's verdict stands: the screens DETECT in-loop TE (trainer.py:2088, :2195-2206); nothing in the vocabulary CREATES correct TE.
9. **Scaling is model-scoped, not global:** "For lightgbm/xgb it does not matter" (Jahrer, Porto winner [V]); global scaling measured ≈0 (−0.01) in the 2026 benchmark [V]; AutoGluon applies it only model-specifically [V]. Our RidgeCV arm trains on raw floats (trainer.py:1459-1483) — an arm-scoped standardize is the honest version of this action.
10. **The build order below is priced by our own comps:** frequency-encoding first (CTP: known +0.0124; zero new leakage surface), target-OOF second (Criteo/Pump-it-Up: the high-cardinality regime + the strongest screens we own), interactions third (Allstate: the residual gap IS interactions — tool 1185.68 vs winner 1109.71), scaling last (arm-scoped, CTP-linear calibration).

---

## 1. The encoding decision literature — the map

### 1.1 The origin: target encoding is empirical Bayes for high cardinality

The canonical paper is Micci-Barreca's (written on e-commerce fraud data — ZIP codes, IPs, SKUs):

- **[V] Micci-Barreca 2001**, "A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems," ACM SIGKDD Explorations 3(1):27–32, https://dl.acm.org/doi/10.1145/507533.507538 — verbatim: "The proposed method is based on a well-established statistical method (empirical Bayes) that is straightforward to implement."
- His own retrospective, **[V] Micci-Barreca 2020** (Towards Data Science, https://towardsdatascience.com/extending-target-encoding-443aa9414cae): one-hot "didn't scale well to situations where one deals with hundreds or even thousands of unique values."

Every later system cites this: sklearn's `TargetEncoder` references it as [MIC] ("The encoding scheme mixes the global target mean with the target mean conditioned on the value of the category (see [MIC])" — sklearn docs, 2025 [V], https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html), and the Cython implementation literally implements "Eq 7 from [1]" (scikit-learn source, `_target_encoder_fast.pyx` [V]).

### 1.2 The regime split: what the GBDT vendors themselves say

- **[V] LightGBM Features (2025)**, https://lightgbm.readthedocs.io/en/latest/Features.html — verbatim: "It is common to represent categorical features with one-hot encoding, but this approach is suboptimal for tree learners." And: "a tree built on one-hot features tends to be unbalanced and needs to grow very deep to achieve good accuracy."
- **[V] LightGBM Advanced Topics (2025)**, https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html — verbatim: native integer-coded categoricals with Fisher (1958) optimal partition "often performs better than one-hot encoding"; and the high-cardinality caveat: "For a categorical feature with high cardinality (#category is large), it often works best to treat the feature as numeric"; over-fitting controls: "Use min_data_per_group, cat_smooth to deal with over-fitting (when #data is small or #category is large)."
- **[V] LightGBM Parameters (2025)**, https://lightgbm.readthedocs.io/en/stable/Parameters.html — `max_cat_to_onehot` default = 4: "when number of categories of one feature smaller than or equal to max_cat_to_onehot, one-vs-other split algorithm will be used." (Even the native path degrades to one-hot-style splits for ≤4 levels — tiny cardinality is one-hot territory inside the GBDT itself.)
- **[V] LightGBM Python-Intro (2025)**, https://lightgbm.readthedocs.io/en/latest/Python-Intro.html — verbatim: "It doesn't need to convert to one-hot encoding, and is much faster than one-hot encoding (about 8x speed-up)."
- **[V] CatBoost (Prokhorenkova et al., NeurIPS 2018)**, "CatBoost: unbiased boosting with categorical features," https://arxiv.org/abs/1706.09516 — verbatim (NIPS slides): "One-hot encoding: add binary variables identifying categories. Problems: large memory requirements and computational cost, weak features" (https://github.com/catboost/catboost/blob/master/slides/2018_NIPS/Presentation.tex); the paper's diagnosis: both ordered boosting and ordered TS "were created to fight a prediction shift caused by a special kind of target leakage."
- **[V] sklearn user guide, "Target Encoder" section (2025)**, https://scikit-learn.org/stable/modules/preprocessing.html — verbatim: target encoding "is useful with categorical features with high cardinality, where one-hot encoding would inflate the feature space"; and the `OneHotEncoder` cross-reference: "This unsupervised encoding is better suited for low cardinality categorical variables as it generate one new feature per unique category."
- **[V] Johnson & Khoshgoftaar (IEEE IRI 2021)**, "Encoding Techniques for High-Cardinality Features and Ensemble Learners," https://doi.org/10.1109/IRI51335.2021.00055 — a 7,752-level procedure code: "the inclusion of the categorical feature significantly improves performance for all ensemble learners when a one-hot representation is not used."

### 1.3 What the benchmarks say (empirical comparisons)

- **[V] Springer, Computational Statistics (2022)**, "Regularized target encoding outperforms traditional methods in supervised machine learning with high cardinality features" (arXiv:2104.00629), https://link.springer.com/article/10.1007/s00180-022-01207-6 — large-scale benchmark (lasso, RF, GBDT, kNN, SVM): "regularized versions of target encoding... consistently provided the best results"; naive TE: "Simple target encoding often does not perform well with rare levels, where it tends to overfit to the training data." Its taxonomy names the families we must support: integer encoding, "the 'hashing trick' (Weinberger et al. 2009)... to randomly collapse feature levels," and "levels can be encoded by using the observed frequency of a given level in the dataset (frequency encoding)."
- The same paper relays the classic Kaggle-forum benchmark (Prokopev 2018): "They recommend combining the smoothed version of target encoding with 4- or 5-fold CV, never using simple target encoding and using indicator encoding only for small datasets" [V] — and: "Interestingly, frequency encoding did perform well in many cases" [V].
- **[V] NeurIPS 2023 Datasets & Benchmarks**, "A benchmark of categorical encoders for binary classification" (50 OpenML datasets), https://proceedings.neurips.cc/paper_files/paper/2023/file/ac01e21bb14609416760f790dd8966ae-Paper-Datasets_and_Benchmarks.pdf — verbatim: "Our results demonstrate a high sensitivity of encoder rankings to these factors" (model, metric, tuning) — the honest reason there is no universal winner, hence arbitration.
- **[V] Clerici & Nobani (2026)**, "Categorical variable encoding methods for tabular data: a benchmarking study," Int'l J. Data Science and Analytics, https://link.springer.com/article/10.1007/s41060-025-00886-w — verbatim: "a comprehensive evaluation of 26 categorical encoding techniques, benchmarked across 13 real-world datasets and 7 different machine learning algorithms."
- **[V] Hancock & Khoshgoftaar (2020)**, "Survey on categorical data for neural networks," J. Big Data 7:28, https://link.springer.com/article/10.1186/s40537-020-00305-w — verbatim: "Finding the right technique can have a significant impact on a model's performance."

### 1.4 The decision map (synthesized — this is the product surface)

| Cardinality / shape | GBDT (lightgbm/xgb) | Linear / logistic | NN | What our tool does today |
|---|---|---|---|---|
| ≤4 levels | native or one-hot (LightGBM itself switches to one-vs-other [V]) | one-hot | one-hot / pass-through | one-hot top-16 (fine) |
| ~5–100 levels | **native code maps** (Fisher partition; 8× faster [V]) | one-hot | one-hot / embedding | arbitration native-vs-onehot (KC14 law) |
| ~100–1,000 levels | native; watch `cat_smooth`/`min_data_per_group` [V]; count/TE as ADDITIONAL numeric views | **target(OOF) or frequency** [V] | embedding or target(OOF) | native if code maps fire (Criteo hex misses typing — KC12) |
| >1,000 levels / hex IDs / strings | native IF codes exist (KC12b: 469→79); else **count + TE(OOF) + rare-tag** [V] | target(OOF) + count + hash | embedding (Jahrer: one-hot + DAE) | count exists in Encoder only; TE exists in Encoder only — **not in the matrix path** |
| Numeric w/ hidden classes (quantized) | Deotte: treat-as-categorical TE/CE views [V] | — | — | absent |
| Near-unique IDs | drop (identifier screens) or count-only | drop | drop | identifier screens fire |

**The two laws the map encodes:**
1. **Regime law:** encoding choice is a function of (cardinality × model family), and the GBDT vendors both ship the split-point explicitly. There is no single best encoder — the NeurIPS 2023 benchmark's own headline is ranking sensitivity [V]. That is an argument for **measured arbitration** (what we already do for native-vs-onehot), extended to TE/count arms.
2. **Amplification law (ours):** encoding choice changes leak amplification — KC11b measured the native path carrying an 879-level oracle at inner 0.039 where one-hot sat at 1.32. Any new encoding surface must be inside the fingerprint screens, not beside them.

---

## 2. Target encoding done right

### 2.1 Why naive TE leaks — the canonical demonstrations

- **[V] sklearn cross-fitting example (2023→2025)**, https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html — verbatim output: "Model without CF on training set: 0.858486250088675 / Model without CF on test set: 0.6338211367110548"; and: "The ridge model overfits because it assigns much more weight to the uninformative extremely high cardinality ('near_unique') and medium cardinality ('shuffled') features."
- **[V] sklearn `TargetEncoder.fit` docs (2025)**, https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html — verbatim: "It is discouraged to use this method because it can introduce data leakage. Use fit_transform on training data instead." (fit-then-transform on train = the canonical silent bypass; `fit(X, y).transform(X)` ≠ `fit_transform(X, y)` is asserted three times on that page.)
- **[V] Halford (2018)**, "Target encoding done the right way," https://maxhalford.github.io/blog/target-encoding/ — verbatim: "The problem of target encoding has a name: over-fitting"; the field's default fix: "A popular way is to use cross-validation and compute the means in each out-of-fold dataset."
- **[V] Sharma (2026)**, "Not All Data Leakage Is Equal: A Controlled Benchmark of Evaluation Inflation in Tabular Classification," arXiv:2611.18598, https://arxiv.org/abs/2611.18598 — verbatim: "global target encoding increased ROC-AUC by 2.42 percentage points on average (95% cluster-bootstrap CI 0.62–4.89)" — TE before split is the WORST mechanism measured; and: "mean AUC inflation is 5.87 points when categories contain about two observations," falling to 0.61 at ~50 observations (rare categories are the amplifier). Same benchmark: **global scaling ≈ 0 (−0.01)** (repo doc 11, F18 [V]).
- **Karpeles companion workbook (2025–26, repo doc 11 F17 [V])**, https://karpeles.com/companions/winning-kaggle-the-reproducible-way/09-target-encoding-without-leakage/reader.html — verbatim: "the naive pipeline reports 0.846 but scores 0.733 on new rows, 0.846 - 0.733 = 0.113 of optimism"; nested/CV-fitted encoders land within 0.003–0.008 of their new-row scores.
- **[V] CatBoost (NeurIPS 2018)**, https://arxiv.org/abs/1706.09516 — the formal statement of the mechanism: greedy TS has "target leakage [that] leads to a conditional shift, i.e., x̂^i|y differs for training and test examples" (slides); CatBoost's ordered TS computes each row's statistic "based on data from the first i-1 objects (the first i-1 objects in some random permutation)" ([V] FAQ, https://catboost.ai/docs/en/concepts/faq) — a permutation-refinement of the same OOF idea our Encoder uses folds for.
- Kaggle-practice corroboration (repo doc 16 [V]): Home Credit's Dellinger — "target encoding added just under 0.001 to my local CV"; the S6E2 winner's in-loop/out-of-loop A/B was a wash when adversarial AUC ≈ 0.5. **TE's gain is regime-dependent; TE's leak risk is universal.** That asymmetry is why TE enters as an arbitrated candidate with screens, never a default.

### 2.2 The discipline (what "done right" means, concretely)

1. **OOF/cross-fitting for train rows** — every train row is encoded by a map fitted on the OTHER folds (sklearn `fit_transform` internal cross fitting [V]; Halford: "what many Kagglers do too" [V]; Deotte 2025: "(If COL2 is a target column, we use nested folds to prevent leakage)" [V]).
2. **Entity-grouped folds when a group/entity column is declared** — folds never split an entity (else row i's own label leaks through its own group mean). This is exactly `studio/encoding.py:189-206` (`_out_of_fold`, group-aware permutation) and exactly what the R1 expert review verified ("entity-grouped OOF maps... correct by construction, planted-noise-tested").
3. **Smoothing** — shrink level means toward the prior with weight λ = n/(m+n): **[V] Halford 2018**: "setting it to something like 300 works well in most cases"; sklearn `smooth="auto"` = empirical-Bayes m = σ²_level/σ²_y (Micci-Barreca Eq. 5/6/7 [V]); category_encoders `TargetEncoder` exposes `min_samples_leaf` (k) + `smoothing` (f) — "The curve reaches 0.5 at min_samples_leaf (parameter k in the original paper)" ([V] https://contrib.scikit-learn.org/category_encoders/targetencoder.html) — and its verbatim semantics: "features are replaced with a blend of posterior probability of the target given particular categorical value and the prior probability of the target."
4. **Unseen levels → prior; missing → its own level** (sklearn: unseen categories "are encoded with the target mean, i.e. target_mean_" [V]; our Encoder: `__missing__` level, prior fallback at encoding.py:127).
5. **The transform/serving asymmetry is legal**: train rows get OOF values; test rows get the full-train map (CatBoost FAQ's "more powerful features" note [V]; sklearn's fit_transform-then-transform contract).

### 2.3 What our code already has (the audit)

`studio/encoding.py::Encoder` (verified by reading, bd36918):
- `_target_map` (encoding.py:171-186): sklearn-`smooth='auto'`-equivalent empirical-Bayes smoothing — **the de-facto standard semantics** (doc 11 F16 [V]).
- `_out_of_fold` (encoding.py:189-206): entity-grouped, seeded 5-fold OOF train encodings.
- Counts (`{col}_count`), rare pooling (`{col}_grouped`, rare_min=0.01), missing indicators, group-relative stats (`mean/z/ratio/count_rows`) — the Deotte/OpenFE vocabulary, already coded.
- Regression-tested by `tests/test_encoding.py` (planted-noise: OOF TE stays AUC≈0.5 where the naive in-sample map separates — R1 review, doc 99_CONSENSUS_SLATE: "never flag proper OOF TE (Studio's own encoder is correct by construction, planted-noise-tested)").

**What is missing is the wiring:** no `target_encode`/`frequency_encode` action in the 34-action registry; `prep suggest` never proposes them; the trainer's matrix path (`_fit_encoder` → one-hot/code-map top-16) never calls the Encoder; the leakage screens that police TE (`detect_in_loop_target_encodings` on the whole train partition, trainer.py:2195-2206; the `core_stat_target_leakage_te_fingerprint` finding, trainer.py:2088; AUROC tiers 0.95-block/0.85–0.95-review) only ever see USER-supplied columns. The MLE audit's one-liner holds: coherent detection, absent creation.

### 2.4 The leakage-screen contract for any TE feature we create

Any TE-producing action/arm MUST (all verified present except the last two, which are the new work):
1. Fit maps on inner-train partitions only; train rows receive OOF values (encoding.py already does; the ACTION must not reimplement).
2. Group-aware folds whenever a group/entity is declared (encoding.py does).
3. Prior-fallback for unseen levels + missing-as-level (encoding.py does).
4. Run the produced columns through the EXISTING screens: train-partition in-loop fingerprint (trainer.py:2195), AUROC tiers, the planted-noise regression (tests/test_encoding.py) must stay green — the correct-OOF columns must NOT trip the fingerprint (the screen keys on in-loop signatures, not `_te` names — P2 audit's flagship note).
5. **New:** a rare-category stress assert in the action's own tests (Sharma's 2-observations-per-category probe [V] — expect inflation there; the assert documents that the screen tiers, not the user, catch it).
6. **New:** the replay artifact must freeze the fold assignment (seed + fold count) so `verify_training_run` reproduces the exact OOF values byte-identically.

---

## 3. Winner notebooks — LAW-0 real evidence (encoding was the decisive move)

**1. Criteo Display Advertising Challenge 2014 — 1st, "3 Idiots" (Juan/Zhuang/Chin), FFM 0.44463.**
- [V] Winner writeup (2014, posted 2015), https://www.kaggle.com/competitions/criteo-display-ad-challenge/writeups/3-idiots-3-idiots-solution-libffm — verbatim: "We got significant improvement (more than 0.0005) by transforming these features into a special tag" (infrequent features); and the honesty model for our reports: "The hashing trick do not contribute any improvement on the leaderboard. We apply the hashing trick only because it makes our life easier."
- [V] Winner slides (2014), http://csie.ntu.edu.tw/~r01922136/kaggle-2014-criteo.pdf — verbatim: "Numerical features (I1-I13) greater than 2 are transformed by v ← floor(log(v)^2)"; "Categorical features (C1-C26) appear less than 10 times are transformed into a special value"; "We use trees in GBDT to generate features... This approach is proposed by Xinran He et al. at Facebook."
- The count-threshold rare-tag, the log-transform of counts, GBDT-leaf features feeding FFM: **the winner's edge is FE vocabulary, not a model family** — exactly KC12c's conclusion ("FFM interactions + feature vocabulary + full 45.8M scale").
- Era anchor our KC12b already cites: LR + hashing at full 45.8M ≈ 0.46881 private ([V] Neller slides, http://cs.gettysburg.edu/~tneller/papers/talks/kaggle-and-ctrp.pdf: "Simple logistic regression with hashing trick: 0.46881 (private leaderboard)").

**2. Porto Seguro 2017 — 1st, Michael Jahrer, 0.29698.**
- [V] Winner writeup (2018), https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/writeups/michael-jahrer-1st-place-with-representation-learn — verbatim: "Basically I removed *calc, added 1-hot to *cat features. That's all I've done. No missing value replacement or something." — the comp our campaign measured as the native-categorical TRAP (KC14: −0.0243 Gini for native vs one-hot, identical folds; KC14b forced arbitration: one-hot +0.0239) was WON with one-hot. The map, not the default.
- Same writeup, on scaling: "Input normalization for gradient-based models such as neural nets is critical. For lightgbm/xgb it does not matter." [V] — and RankGauss (rank→ErfInv) as the NN-side scaler of record.

**3. Allstate Claims Severity 2016 — 1st, Bishwarup B, MAE 1109.71.**
- [V] Winner writeup (2016), https://www.kaggle.com/competitions/allstate-claims-severity/writeups/bishwarup-b-1st-place-solution — verbatim: "My best single model is an XGBoost with the two-way interactions reported on the forum along with some chosen three, four, five and seven-way interactions." And: "I chose the higher order interactions primarily based on mutual information."
- [V] 2nd place, Noskov (2016), https://www.kaggle.com/competitions/allstate-claims-severity/writeups/alexey-noskov-2nd-place-solution — verbatim: "the best way to select combinations was using excellent Xgbfi tool - just take dump of good XGB model without combinations, run Xgbfi and take some number of 2-way interactions."
- [V] 3rd place, Faron (2016), https://www.kaggle.com/competitions/allstate-claims-severity/writeups/faron-faron-s-3rd-place-solution — the encoder buffet, verbatim list: "one hot encoding, label encoding, creation of interactions (up to 4-way), target loss encoding, tf-idf encoding, ... removal of rare values, count of values."
- Our KC14c/KC14 anchor: tool 1185.68 vs winner 1109.71; the winner-technique probe (fair_obj 0.7, (1+loss)^0.25, interactions) reached 1149.20 at 94.4% depth — **the residual on this comp is interactions + target-transform vocabulary.**

**4. IEEE-CIS Fraud Detection 2019 — 1st place team; and Deotte's 2025 single-model wins (the TE/CE corpus).**
- [V] Deotte, "Feature Engineering Techniques" (2019, 1st place), https://www.kaggle.com/competitions/ieee-fraud-detection/discussion/108575 — verbatim: "Frequency encoding is a powerful technique that allows LGBM to see whether column values are rare or common." And the arbitration law: "Try both ways and see which gives the highest CV."
- [V] Deotte, Playground S4E12 1st place (2025), https://www.kaggle.com/competitions/playground-series-s4e12/writeups/chris-deotte-1st-place-single-model-feature-engine — verbatim: "More advanced is target encoding mean (i.e. TE) and count encoding (i.e. CE). We can even TE median, TE min, TE max, TE nunique"; "We give the model the original column plus 6 different representations"; "If we create all combinations of 2,3,4,5 and 6 columns we will have 145_000 new columns!"
- [V] Deotte, Backpack S5E2 1st place (2025), https://www.kaggle.com/competitions/playground-series-s5e2/writeups/chris-deotte-1st-place-single-model-feature-engine — verbatim: "The most powerful feature engineering technique is groupby aggregations"; "(If COL2 is a target column, we use nested folds to prevent leakage)"; "a single model with creative feature engineering wins this competition!"
- [V] Deotte on the DataCamp podcast (2025), https://www.datacamp.com/podcast/data-science-trends-from-2-kaggle-grandmasters — verbatim: "target encoding... that probably, yeah, the most powerful technique."
- NVIDIA's write-up of the IEEE-CIS win corroborates: target/frequency/aggregation encodings "add features that measure the rarity of features or combinations of features" ([V] NVIDIA blog 2021, https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution).

**Supporting (non-Kaggle winner but real-notebook, our own anchor):** DrivenData Pump-it-Up — the 2026 rolling #1's headline call, as captured in KC16: "native categorical encoding did most of the climb" [V via KC16, which anchors the writeup]; our blind arbitration picked native on the same shape (inner 0.51522 vs one-hot 0.53921, ward 2,092 levels) and the blend hit 93.7% depth. A top-4% public repo shows the alternative path: "The features funder, installer, subvillage, region, lga, ward, and Extraction_all had been encoded using the Binary Encoding technique" ([V] https://github.com/Sachini-Dissanayaka/DrivenData_PumpItUp, score 0.8234) — binary/Base-N encoding as the hand-rolled middle road between one-hot and native on 2k-19k-level columns.

---

## 4. Frequency/count, interactions, scaling — the three remaining vocabularies

### 4.1 Frequency/count encoding
- **Definition/lineage** ([V] feature-engine docs, 2024, https://feature-engine.trainindata.com/en/latest/user_guide/encoding/CountFrequencyEncoder.html): "Count encoding and frequency encoding are 2 categorical encoding techniques that were commonly used during data preprocessing in Kaggle's data science competitions."
- **Winner evidence:** Criteo 2014's <10-count special tag (+0.0005 [V]); Faron's "count of values" in a top-3 stack [V]; Deotte's card1_counts pattern [V]; OpenFE ships `Freq` as a first-class unary operator (Table 1: "African Race → 0.21") [V, ICML 2023, https://arxiv.org/abs/2211.12507]; the Prokopev benchmark: "frequency encoding did perform well in many cases" [V via Springer 2022].
- **Our measurement:** KC14 §CTP — "Magic's worth: +0.01236 AUC from count features alone (raw 0.893 → +counts 0.906)." The single biggest cheap win in our registry's measured gap decomposition.
- **Leakage profile:** none from the target by construction; the only discipline is train-partition-fitting (counts from train only; unseen → 0 — encoding.py already implements exactly this, encoding.py:122).

### 4.2 Interaction features
- **Winner evidence:** Allstate 1st — 2/3/4/5/7-way interactions, MI-selected [V]; Allstate 2nd — Xgbfi-mined 2-way combos re-encoded lexically [V]; Criteo — FFM = learned full-cardinality interactions, the winner's model class itself [V slides]; Deotte 2025 — 145,000 candidate column-combos searched with GPU groupbys [V].
- **AutoFE evidence:** OpenFE's operator set — "binary operators, (such as ×, ÷, min, max, GroupByThenMean)" [V] — with FeatureBoost incremental evaluation + "a two-stage pruning algorithm that performs feature pruning in a coarse-to-fine manner" [V]; its honest FAQ: "feature generation is beneficial for 50%–70% of datasets" and "the high-order features generated by the top winning teams also hardly improve the test scores" [V, https://openfe-document.readthedocs.io/en/latest/FAQ.html].
- **Our measurement:** the Allstate residual IS this vocabulary (1185.68 → 1149.20 probe → 1109.71 winner); KC12c: the Criteo residual "lives... FFM interactions + feature vocabulary + full 45.8M scale."
- **Leakage profile:** categorical concat inherits the categorical arbitration; any groupby-TARGET statistic is TE and inherits §2.4's contract wholesale (Deotte: "nested folds" [V]); search must be budget-aware (KC12b's budget-wall lesson) and inner-CV-only.

### 4.3 Scaling
- **Winner evidence:** Jahrer — "For lightgbm/xgb it does not matter" / "critical" for gradient-based NN [V]; RankGauss as the standard NN-side transform [V]; Noskov used "Standard Scalar/ Minmax scalar" among stacking preprocessings [V]; Allstate 3rd applied scaling only "for NN" [V].
- **Benchmark evidence:** Sharma 2026 — global scaling ≈ 0 (−0.01) [V]; CAAFE's AutoML models apply preprocessing model-specifically [V].
- **Our status:** the RidgeCV arm (trainer.py:1459-1483) fits raw floats with no standardization — Ridge's per-coefficient penalty is scale-sensitive, so on raw-scale matrices the effective regularization is uneven. An **arm-scoped** standardize (fit inner-train, frozen into the encoder state, GBDT arms untouched) is the honest form of this action.
- **Where it would be measured first:** CTP full-size — the linear arm won AUC (0.86006) while badly calibrated (ECE 0.335, slope 15.3, KC14d); House Prices KC1 (the linear-arm comp; the log-target gap KC1 priced).

---

## 5. AutoFE systems — what the machines converge on

- **[V] DFS / featuretools (Kanter & Veeramachaneni, DSAA 2015)**, https://doi.org/10.1109/DSAA.2015.7344858 — verbatim: "The algorithm follows relationships in the data to a base field, and then sequentially applies mathematical functions along that path to create the final feature"; results: "Our approach beats 615 teams" of 906. DFS generates AGGREGATIONS along relations — multi-table group-stats, i.e. our `groupby_aggregate`/`grouped_rolling_stats` lineage.
- **[V] OpenFE (Zhang et al., ICML 2023)**, https://proceedings.mlr.press/v202/zhang23ay.html — verbatim: "features generated by OpenFE with a simple baseline model can beat 99.3% and 99.6% data science teams respectively." Operator vocabulary includes `Freq` (frequency), `Log`, `×`, `÷`, `min`, `max`, `GroupByThenMean` [V]. Its pruning + FeatureBoost (incremental fit on residual predictions) is the search-discipline template for our interaction arm.
- **[V] AutoGluon-Tabular (Erickson et al., 2020)**, https://arxiv.org/abs/2003.06505 — verbatim: "an 'Other' category was used to handle high-cardinality features with ≥ 100 possible levels, where all rare categories were reassigned to 'Other'"; "To deal with missing discrete variables, we create an additional Unknown category rather than imputing them... we want to preserve the evidence of absence"; and "We only applied our embedding layers to categorical features with at least 4 discrete levels (others were simply one-hot encoded)". Docs (2025, https://auto.gluon.ai/stable/tutorials/tabular/tabular-essentials.html): "We actively recommend that you avoid performing operations such as missing value imputation or one-hot-encoding, as AutoGluon has dedicated logic to handle these situations automatically." — i.e. **the strongest AutoML deliberately does NOT one-hot for its GBDTs.** Its winning edge is stacking/bagging (99% of Kagglers beaten in 4h [V]), not exotic FE.
- **[V] CAAFE (Hollmann et al., ICML 2024)**, https://arxiv.org/abs/2305.03403 — verbatim: "CAAFE improves performance on 11 out of 14 datasets - boosting mean ROC AUC performance from 0.798 to 0.822" (LLM-context FE). Its benchmark table is the sharpest convergence datum we found: on Random Forest, **no-FE 0.782 → DFS 0.783 → AutoFeat 0.783 → FETCH 0.785 → OpenFE 0.785** — classic context-free AutoFE moves a strong tree stack by ~+0.001–0.003. The wins come from context (dataset description), not more operators.
- **[V] ELF-Gym (2024)**, https://arxiv.org/abs/2410.12865 — verbatim: "LLMs can semantically capture approximately 56% of the golden features, but at the more demanding implementation level this overlap drops to 13%" — LLM-FE cannot yet reproduce winner features ("they struggle to discover patterns involving multi-variable functions, custom aggregations and complex table joins").
- **[V] Mumuni & Mumuni survey (2024)**, arXiv:2403.11395, https://arxiv.org/abs/2403.11395 — situates automated categorical encoding inside AutoML preprocessing.

**The convergence (what this means for us):** the automated systems all land on (1) label/native codes for GBDTs, never user one-hot; (2) rare-level pooling (Criteo tag / AutoGluon "Other" / our `rare_min`); (3) missing-as-own-level; (4) counts/frequency as a base operator; (5) group-by aggregations as the highest-yield generator; (6) FE search ≈ +0.003 on a strong GBDT — the last percent is interactions-with-context and scale. **Our tool already ships the two hard parts the AutoFE papers don't: deterministic leakage screens and replayable, budget-honest arbitration. The missing piece is precisely the vocabulary batch below.**

---

## 6. Our measured evidence — the join table

| Measurement | Number | Source | Vocabulary item it prices |
|---|---|---|---|
| Native categorical on Amazon mirror | **+0.016 AUC** | KC5/KC14 (campaign-level line: "Porto: −0.024 Gini; Amazon: +0.016") | native codes (shipped: arbitration) |
| Native categorical on Porto | **−0.0243 Gini** (trap) / forced arbitration one-hot +0.0239 | KC14 / KC14b | arbitration-not-default law (shipped) |
| Native categorical on Pump-it-Up | inner **0.51522 vs 0.53921**; "native categorical encoding did most of the climb" [V] | KC16 | native codes (shipped, blind-validated) |
| Native codes on SF Crime 879-level oracle | inner **0.039 native vs 1.32 one-hot** — native AMPLIFIES the leak | KC11b | encode-aware screens (wave-11 backlog) |
| Count features on CTP | **+0.01236 AUC** (0.893 → 0.906) | KC14 §CTP | **frequency_encode (build #1)** |
| Criteo code-maps | **469→79 cols**, matrix 345.6M→63.2M cells; depth 66.1%→84.3% | KC12/KC12b | native codes + capacity |
| Criteo blend tiers | **no move**; residual = "FFM interactions + feature vocabulary + full 45.8M scale" | KC12c | interactions (build #3) |
| Allstate | tool 1185.68 vs probe 1149.20 (fair_obj + (1+loss)^0.25 + interactions) vs winner 1109.71 | KC14/KC14c | interactions + target-transform |
| CTP full-size linear arm | AUC **0.86006** but ECE 0.335, slope 15.3 | KC14d | arm-scoped scaling + calibration |
| Allstate log1p | **−36 MAE** alone | KC14 | target_transform (shipped: trainer.py:235) |
| CTP budget wall | 100k budget-capped 82.7% → full-size 84.57% (+1.87pp) | KC14/KC14d | budget-honest defaults (W12-B1) |
| TE screens | in-loop fingerprint + AUROC tiers, train-partition variant | trainer.py:2088, :2195-2206; P2 audit | §2.4 contract (the guard, not the creator) |
| Action registry | **34 actions; zero of target/frequency/interaction/scaling** | `len(actions.ACTIONS)` @ bd36918 | this entire build order |

---

## 7. THE BUILD ORDER — ranked vocabulary additions for prep/trainer (feeds Wave-12-C)

### #1 — `frequency_encode` / count encoding (action + trainer arm)
- **What:** train-partition count map → `{col}_count` (+ optional normalized frequency); unseen → 0; missing → own level count. Code already exists in `encoding.py:122` — this is exposure, not invention.
- **When it wins [V]:** high-cardinality columns where rarity itself is signal (Deotte IEEE-CIS [V]; OpenFE `Freq` [V]; Criteo <10-tag +0.0005 [V]; Prokopev: "frequency encoding did perform well in many cases" [V]). **Our own measurement: +0.01236 AUC on CTP.**
- **Leakage screens:** target-free by construction → no TE fingerprint exposure; counts MUST be inner-train-fitted (transform-only on validation/test) and the planted-noise test extended (random-column counts must not move AUC). Replay freezes the count table in the encoder state.
- **First comp to measure:** **CTP full-size (KC14d path)** — sealed baseline 0.86006 known, probe gain +0.0124 known → a clean publishable A/B; second: **Criteo 1M/2M rungs** (the 2014 winner's own feature family; code-maps already there, counts are additive).
- **Cost/risk:** CHEAPEST of the four; near-zero FP risk; expected our-stack gain: CTP-class comps +0.005–0.012.

### #2 — `target_encode` (OOF) (action + arbitration arm)
- **What:** expose `Encoder`'s OOF-TE as an action (`target_encode`, params: folds, smooth, group) AND as a trainer arbitration arm for high-cardinality columns (inner-split decides TE-column vs native vs one-hot — never a default).
- **When it wins [V]:** high cardinality + linear/NN arms and rare-signal columns (sklearn guide [V]; Springer 2022: "regularized versions of target encoding... consistently provided the best results" [V]; Deotte: "the most powerful technique" [V]). Honest ceiling note: Dellinger's "+just under 0.001" [V via doc 16] when LightGBM-native already covers the same ground — arbitration decides.
- **Leakage screens (the §2.4 contract, all mandatory):** OOF folds entity-grouped; smooth='auto'; prior-fallback; run the produced column through the EXISTING train-partition fingerprint + AUROC tiers; planted-noise regression must stay ≈0.5; rare-category stress test added; fold seed frozen for replay. **A global-fit TE path is a refusal, not a config.**
- **First comp to measure:** **Criteo 1M/2M** (hex 26-col high-cardinality regime; the linear/era anchor 0.46881 is exactly the TE-shaped gap; our 84.3% depth has vocabulary as the priced residual); second: **Pump-it-Up** (native already wins — measures whether TE adds diversity for the RF-dominant blend); third: an Allstate-shaped continuous target (target-loss encoding, Faron's list [V]).
- **Cost/risk:** MEDIUM (the screens exist; the discipline is contractual); expected gain: high-cardinality comps +0.002–0.01, and it unlocks the linear arm where one-hot matrices are the current ceiling.

### #3 — `interaction_features` (categorical concat pairs/triples + numeric ×,÷ with budgeted, inner-CV search)
- **What:** (a) concat 2/3-way categorical combos re-entering the arbitration as ordinary categoricals; (b) numeric pair arithmetic (×, ÷, min, max — the OpenFE operator set [V]); (c) groupby-agg stats (mean/std/count/nunique) — the Deotte "most powerful" family [V]. Search = OpenFE-style: candidate generation → successive pruning → FeatureBoost-style incremental evaluation, all inside the inner split and the budget.
- **When it wins [V]:** interaction-dominant comps — Allstate 1st's best single is interactions [V]; Criteo's winner model (FFM) IS learned interactions [V]; OpenFE beats 99.3% of teams [V]; honest bound: "beneficial for 50%–70% of datasets" [V] and high-order "hardly improve the test scores" [V] — keep order ≤3 unless measured otherwise.
- **Leakage screens:** concat combos inherit the categorical arbitration and the entity/identifier screens; any target-involving agg = TE rules (#2's contract wholesale); every candidate evaluated on inner-OOF only (Deotte: nested folds [V]); budget disclosed per KC12b/KC14 (the search is the cost — cap candidates, disclose the cap).
- **First comp to measure:** **Allstate (KC14c full-stack path)** — the measured residual (tool 1185.68 → probe 1149.20 → winner 1109.71) is interactions + target-transform; second: **Criteo** (KC12c's priced residual "FFM interactions + feature vocabulary").
- **Cost/risk:** MEDIUM-BIG (search machinery + budget plan); expected gain: Allstate-class comps −10 to −40 MAE (probe-measured territory), Criteo-class −0.005–0.02 logloss.

### #4 — `scale_features` (arm-scoped standardize / rank-gauss; NEVER a global default)
- **What:** standardize (or RankGauss [V]) fitted on inner-train, frozen into the encoder state, applied ONLY to linear/NN arms; GBDT arms byte-identical without it.
- **When it wins [V]:** linear/NN on raw-scale matrices (Jahrer: "critical" for NN, "does not matter" for lightgbm/xgb [V]); ≈0 as a global move (Sharma 2026 [V]); AutoGluon precedent: model-specific preprocessing only [V].
- **Leakage screens:** fit-on-inner-train-only (a scaler fitted on all rows is the textbook preprocessing leak — repo doc 16's frame); replay freezes mean/std.
- **First comp to measure:** **CTP full-size** (the linear arm won AUC with ECE 0.335 — the honest question is whether scaled features tighten calibration/selection); second: **House Prices KC1** (the linear-arm comp of record).
- **Cost/risk:** CHEAP but LOW expected yield on GBDT paths — build it arm-scoped, measure honestly, expect ≈0 unless the linear arm is selected.

**Fold-in (not a fifth build):** rare-level pooling (`rare_min`) and missing-as-level ride along as parameters of #1/#2 — the Criteo tag (+0.0005 [V]), AutoGluon's "Other" [V], and our `rare_min=0.01` already agree.

**Cross-cutting build item (from KC11b, mandatory with #2/#3):** the leakage screens must run on POST-encoding matrices for any new encoding action (the native-codes-amplify-oracles measurement) — i.e., the oracle-planted fixture from KC11b becomes the acceptance test for the whole vocabulary batch.

---

## 8. Source register

**External [V] (verified this session, verbatim quoted in-text):**
1. Micci-Barreca 2001 — SIGKDD Explorations 3(1) — dl.acm.org/doi/10.1145/507533.507538
2. Micci-Barreca 2020 — towardsdatascience.com/extending-target-encoding-443aa9414cae
3. sklearn TargetEncoder docs + cross-fitting example + user guide §6.3.4.2 — scikit-learn.org/stable/... (3 pages)
4. LightGBM Features / Advanced-Topics / Parameters / Python-Intro — lightgbm.readthedocs.io (4 pages)
5. CatBoost NeurIPS 2018 paper + NIPS slides + FAQ — arxiv.org/abs/1706.09516; catboost.ai/docs/en/concepts/faq
6. Halford 2018 — maxhalford.github.io/blog/target-encoding
7. category_encoders TargetEncoder — contrib.scikit-learn.org/category_encoders/targetencoder.html
8. lmassaron target_encode gist (Micci-Barreca formula-4 k/f) — gist.github.com/lmassaron/6695171ff45bae7ef7ddcdad2ad493ca
9. Springer Computational Statistics 2022 (arXiv:2104.00629) — link.springer.com/article/10.1007/s00180-022-01207-6
10. NeurIPS 2023 encoder benchmark — proceedings.neurips.cc/.../ac01e21bb14609416760f790dd8966ae
11. Clerici & Nobani 2026 — link.springer.com/article/10.1007/s41060-025-00886-w
12. Hancock & Khoshgoftaar 2020 — link.springer.com/article/10.1186/s40537-020-00305-w
13. Johnson & Khoshgoftaar IRI 2021 — doi.org/10.1109/IRI51335.2021.00055
14. 3 Idiots Criteo writeup + slides — kaggle.com/competitions/criteo-display-ad-challenge/writeups/3-idiots-3-idiots-solution-libffm; csie.ntu.edu.tw/~r01922136/kaggle-2014-criteo.pdf
15. Neller CTRP slides (LR+hashing 0.46881) — cs.gettysburg.edu/~tneller/papers/talks/kaggle-and-ctrp.pdf
16. FastML 2014 — fastml.com/vowpal-wabbit-eats-big-data-from-the-criteo-competition-for-breakfast
17. Jahrer Porto writeup — kaggle.com/competitions/porto-seguro-safe-driver-prediction/writeups/michael-jahrer-1st-place-with-representation-learn
18. Bishwarup Allstate 1st + Noskov 2nd + Faron 3rd — kaggle.com/competitions/allstate-claims-severity/writeups/... (3 pages)
19. Deotte IEEE-CIS 2019 + PS S4E12 2025 + Backpack S5E2 2025 + DataCamp podcast 2025 — kaggle.com/... (4 pages)
20. NVIDIA blog 2021 (IEEE-CIS) — developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution
21. feature-engine CountFrequencyEncoder — feature-engine.trainindata.com/en/latest/user_guide/encoding/CountFrequencyEncoder.html
22. Kanter & Veeramachaneni DSAA 2015 — doi.org/10.1109/DSAA.2015.7344858
23. OpenFE ICML 2023 (arXiv:2211.12507) + OpenFE FAQ — proceedings.mlr.press/v202/zhang23ay.html; openfe-document.readthedocs.io
24. AutoGluon 2020 (arXiv:2003.06505) + docs — arxiv.org/abs/2003.06505; auto.gluon.ai/stable/tutorials/tabular/tabular-essentials.html
25. CAAFE ICML 2024 (arXiv:2305.03403) — arxiv.org/abs/2305.03403
26. ELF-Gym 2024 (arXiv:2410.12865) — arxiv.org/abs/2410.12865
27. Mumuni & Mumuni 2024 (arXiv:2403.11395) — arxiv.org/abs/2403.11395
28. Sachini-Dissanayaka Pump-It-Up repo — github.com/Sachini-Dissanayaka/DrivenData_PumpItUp

**Internal anchors (our own, measured or file:line):** KC14 (Porto −0.0243 / CTP +0.01236 / Allstate log1p −36 MAE), KC14b (forced arbitration +0.0239), KC14d (CTP full-size 0.86006, linear ECE 0.335), KC12/KC12b (469→79, 84.3% depth, era LR anchor), KC12c ("FFM interactions + feature vocabulary"), KC16 (native win 0.51522/0.53921, 93.7% depth), KC11b (native leak amplification 0.039 vs 1.32), WAVE12_PLAN, doc 11 F16–F18, doc 16 (Dellinger/Puget quotes), P2 MLE audit, `studio/encoding.py`, `studio/trainer.py:235,246,2088,2195-2206`, `studio/actions.py` (34 actions, counted).

**UNVERIFIED/disclosed:** the brief's "36-action registry" — actual count is 34 (verified twice, bd36918); the Pump-it-Up 2026 #1 writeup quote is anchored through KC16's [V], not re-fetched here; Sharma 2611.18598's companion-paper authorship remains UNVERIFIED per doc 11 F18.
