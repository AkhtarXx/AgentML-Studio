# Completed Kaggle competition replay

Run on a standard CPU runtime in Google Colab on 4 December 2026. Each metric is a loss, so lower is better. The two M5 competitions use the same Walmart sales data and have separate predictions, metrics and winners. The basketball replay uses a different dataset and model.

## Results

| Competition | Method evaluated | Replay loss | Winner loss | Comparison |
| --- | --- | ---: | ---: | --- |
| M5 Accuracy | Studio weekly seasonal naive | 0.847017 WRMSSE | 0.520438, YJ_STU | Same final 28 days and scorer |
| M5 Accuracy | Studio last value | 1.752010 WRMSSE | 0.520438, YJ_STU | Same final 28 days and scorer |
| M5 Uncertainty | Eight-week weekday empirical quantiles | 0.234840 WSPL | 0.154200, Everyday Low SPLices | Same final 28 days and scorer |
| March Machine Learning Mania 2025 | Studio logistic baseline | 0.140140 Brier | 0.10411, mohammad odeh | Winner's published private score is a reference. Replay scores all 134 games. |

See [the machine-readable results](results_2026-12-04.json) for the per-level and per-league scores, input hashes and runtime versions.

## 100-case reality check

The [expanded Colab run](reality_check_100_2026-12-04.json) counts 100 task and holdout combinations across the three finished competitions. The two M5 tracks reuse the same Walmart data. Matching Accuracy and Uncertainty windows share sales observations, and the basketball seasons use expanding training sets, so the combined runs are correlated.

| Suite | Cases | Comparison |
| --- | ---: | --- |
| M5 Accuracy, official final period | 1 | Winning submission on the same rows and scorer |
| M5 Uncertainty, official final period | 1 | Winning submission on the same rows and scorer |
| M5 Accuracy, historical windows | 29 | Studio weekly repetition versus the mean for that weekday across the previous four weeks |
| M5 Uncertainty, historical windows | 29 | Eight-week empirical weekday quantiles versus using the weekly repeat as every quantile |
| NCAA men's tournaments | 20 | Studio model versus a fixed logistic seed-only probability |
| NCAA women's tournaments | 20 | Studio model versus a fixed logistic seed-only probability |

Weekly repetition lost to the four-week weekday mean in all 29 historical M5 Accuracy windows. The median WRMSSE was 0.9190 for weekly repetition and 0.7255 for the mean. The quantile adapter beat its repeated-point comparison in all 29 historical M5 Uncertainty windows and scored 0.23484 against the official winner's 0.15420. Studio's basketball model beat the seed-only comparison in 14 of 20 men's seasons and 15 of 20 women's seasons.

The dates and comparison methods were fixed for the batch. The 29 M5 historical windows cover days 1130 through 1941 in consecutive 28-day blocks. For each origin, forecasts, scaling and sales-dollar weights use data through the preceding day. A series with an undefined scale gets zero weight, with the remaining weights renormalized within each hierarchy level. The output includes the maximum pre-renormalization weight removed across levels. There are 24 supplemental official M5 per-level comparisons in the JSON, outside the 100-case count.

Each NCAA replay trains on earlier seasons and scores the named tournament season alone. The 2020 tournaments were canceled, so the replay includes the 20 available seasons from 2005 through 2025. The fixed seed-only comparison assigns the lower-ID team probability `1 / (1 + exp(seed_delta / 5))`. The combined 2025 Kaggle winner score remains a reference because the private game subset could not be confirmed.

Run from the source root using the five inputs below.

```sh
python -m benchmark.kaggle.reality_check /path/to/inputs
```

## Protocol

- M5 forecasts use observations through day 1941 and score days 1942 through 1969. The scorer uses the organizer's sales weights over 42,840 series across 12 aggregation levels. The Accuracy replay calls the same prediction function as Studio. The Uncertainty replay adds nine empirical quantiles per weekday, estimated independently for each series using the final eight training weeks. Both winner forecast files are scored with the same functions as the candidate predictions and checked against the official ranks workbook.
- NCAA training uses tournaments from the 2003 through 2024 seasons and holds out 2025. The features are differences between the lower and higher team IDs in seed, pre-tournament win rate and average scoring margin. Studio chooses and refits its baseline on historical data and replays the saved training result. The 2025 replay includes 67 men's and 67 women's games. Kaggle reports that its private leaderboard uses approximately 99% of test data. The exact game membership could not be verified, so the result supports no exact leaderboard gap or rank. The 2026 snapshot provides historical 2025 records and seasons beyond 2025 are excluded.
- These runs measure predictive baselines with fixed inputs and retrospective scoring. A benchmark author supplied the competition tasks, features, adapters and cutoffs. An end-to-end autonomous agent run would also have to discover, train and choose stronger models through validation.

## Reproduce

Use the repository root in a Python environment with NumPy, pandas, Pydantic and openpyxl. To run in Colab, make the repository's `libs`, `services`, `studio` and `benchmark/kaggle` Python files available in the runtime and run from that source root. The reference run transferred only Python source from those directories.

Download the five inputs to one directory using the names below.

| Local filename | Source |
| --- | --- |
| `m5.zip` | [M5 data archive used by Nixtla](https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip) |
| `accuracy-winner.zip` | [YJ_STU's winning forecasts](https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/forecasts/0001%20YJ_STU.zip) |
| `official.xlsx` | [M5 organizers' scores and ranks workbook](https://raw.githubusercontent.com/Mcompetitions/M5-methods/master/Scores%20and%20Ranks.xlsx) |
| `uncertainty-winner.csv` | [Everyday Low SPLices' forecasts from the organizers' archive](https://drive.google.com/file/d/1EutuRux4iz8huGZqGUwiHfpbULsbXKLi/view) |
| `ncaa.zip` | [Pinned NCAA historical data snapshot](https://codeload.github.com/lingmingzi/NCAA2026/zip/898f0c085cc1229f2c207818c7f6b7ac0004f0d2) |

```sh
python -m benchmark.kaggle.m5_replay /path/to/inputs
python -m benchmark.kaggle.ncaa_replay /path/to/inputs/ncaa.zip
```

## Winner methods

- YJ_STU averaged LightGBM forecasts from models trained at different product and store groupings. [M5 Accuracy organizers' paper](https://doi.org/10.1016/j.ijforecast.2021.11.013)
- Everyday Low SPLices won the probabilistic challenge. The organizers published the competition scores and forecast files used by the replay. [M5 Uncertainty organizers' paper](https://doi.org/10.1016/j.ijforecast.2021.10.009) · [M5 organizers' archive](https://github.com/Mcompetitions/M5-methods)
- Mohammad Odeh used XGBoost, engineered team features and manually adjusted some probabilities. [Winner's Kaggle write-up](https://www.kaggle.com/competitions/march-machine-learning-mania-2025/writeups/mohammad-odeh-first-place-solution) · [Final Kaggle leaderboard](https://www.kaggle.com/competitions/march-machine-learning-mania-2025/leaderboard)

## Forecasting follow-up

The follow-up evaluates a configurable seasonal average using daily M5 and hourly M4 data. For M5, the 29 historical windows select between weekly repetition and the four-week weekday mean by median WRMSSE. The final 28 days use the existing official scorer. This is a retrospective rerun of the previously viewed final period.

For M4 hourly, Studio selects among last value, seasonal naive, and seasonal mean using three historical 48-hour validation windows per series. A seasonal cycle is 24 observations. The published final 48 hourly values for each series form the holdout. The comparison reports MAE in each series' original units pooled across the dataset.

| Dataset | Validation choice | Final-period scores |
| --- | --- | --- |
| M5 daily | Mean of the past four matching weekdays | 0.73434 WRMSSE selected, 0.84702 weekly repetition, 0.52044 published winner |
| M4 hourly, 414 series | Repeat the previous 24 hours | 353.86 MAE selected, 338.53 seasonal mean, 1218.06 last value |

The M4 validation choice scored worse than the seasonal mean on the final holdout. The run kept the method selected before that comparison. See the [saved Colab results](forecast_followup_2026-12-07.json).

Add the organizers' [M4 hourly training data](https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Train/Hourly-train.csv) as `m4-hourly-train.csv` and [M4 hourly test data](https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Test/Hourly-test.csv) as `m4-hourly-test.csv` to the input directory.

```sh
python -m benchmark.kaggle.forecast_followup /path/to/inputs benchmark/kaggle/reality_check_100_2026-12-04.json
```

## Tabular model selection

Grinsztajn, Oyallon, and Varoquaux found that tree ensembles performed strongly on typical medium-sized tabular tasks in their controlled benchmark, particularly with irregular decision boundaries and uninformative features. Ke and colleagues developed LightGBM to improve the efficiency of gradient-boosted trees on larger or higher-dimensional data. Studio now offers LightGBM as a candidate alongside its simpler models. It fits preprocessing and compares candidates on the existing training and validation partitions before scoring the outer holdout. The study motivates testing this candidate across datasets. [NeurIPS 2022 tabular benchmark](https://proceedings.nips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html) · [NeurIPS 2017 LightGBM paper](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)

| Local input | Corpus and split |
| --- | --- |
| `ames.csv` | [Public copy of the Kaggle House Prices labeled data](https://d2l-data.s3-accelerate.amazonaws.com/kaggle_house_pred_train.csv). Seeded internal holdout and price MAE. |
| `arcene.zip` | [UCI ARCENE](https://archive.ics.uci.edu/static/public/167/arcene.zip). Studio trains on the original training partition and scores the published validation labels as its outer holdout. All 10,000 features are supplied. |
| `miniboone.zip` | [UCI MiniBooNE](https://archive.ics.uci.edu/static/public/199/miniboone+particle+identification.zip). Seeded internal holdout, using the original file's class counts to decode labels. |

The holdouts measure predictive performance under each replay protocol. Kaggle House Prices uses a different scoring metric for leaderboard submissions. ARCENE's original blind test labels are withheld. Studio materializes rows and the encoded feature matrix in memory. The split hasher streams canonical row JSON and preserves the existing manifest fingerprints.

On wide tables, the router evaluates the AmEx schema signature once per applicable industry scoring pass. The advisory feature-to-feature correlation checks up to 96 evenly spaced numeric columns and reports the fraction inspected. The target correlation check still examines all available numeric feature columns.

The [Colab run artifact](tabular_portfolio_2026-12-07.json) records the validation candidate scores, selected model and outer holdout result. The ARCENE run exercised 2 million input values across 10,000 columns. Its selected model scored 0.13635 validation Brier and 0.22638 outer holdout Brier. Those scores come from different partitions and show a generalization gap on the published sample. The MiniBooNE run exercised 6,503,200 input values and scored 0.04628 Brier on 26,013 held-out events. Its evaluation and deterministic replay took approximately 10 minutes and 27 seconds in the Colab run.

```sh
pip install ".[boosting]"
python -m benchmark.kaggle.tabular_portfolio /path/to/inputs --case ames
python -m benchmark.kaggle.tabular_portfolio /path/to/inputs --case arcene
python -m benchmark.kaggle.tabular_portfolio /path/to/inputs --case miniboone
```

## Kaggle agent evaluation coverage

The [coverage queue](mle_bench_coverage.json) pins the 75 tasks in MLE-bench to an upstream commit. Its grading state tracks runs using that benchmark's task split and grader. Results from the earlier local or published-data replays do not update that grading state. The queue starts the coverage inventory with a reproducible corpus of Kaggle competitions. As committed, **18 of the 75 tasks are graded and 57 are pending**; the graded tasks were chosen by the authors, mostly from the low-complexity tier. Each task's pipeline is a per-competition script written by the authors, not an autonomous agent run. [MLE-bench paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7e3767db483c942b883eb4f8cfb74e31-Abstract-Conference.html) · [Benchmark repository](https://github.com/openai/mle-bench)

### Text classification and author identification

Wang and Manning reported that bigram usefulness varied across text tasks. Studio therefore compares sparse word and character feature models by validation log loss, alongside a class-prior baseline. Vocabulary and weights are fitted on the fit partition during selection. Studio refits the selected candidate on the labeled training file and exports probabilities in class order for each prediction ID. [ACL paper](https://aclanthology.org/P12-2018/)

On Spooky Author Identification, Studio selected character n-gram logistic regression. The upstream MLE-bench grader scored **0.50988 multiclass log loss** on **1,958** held-out examples. The benchmark's published median threshold is **0.418785**, with lower scores better. MLE-bench reconstructs its holdout from the Kaggle training file, so the result is an offline benchmark score. [Saved grade](spooky_text_2026-12-07.json) · [Pinned grader](https://github.com/openai/mle-bench/blob/507f92e1138bb6e40dac5c6ee7a6758e6424bf97/mlebench/competitions/spooky-author-identification/grade.py)

The input was Kaggle's Spooky Author Identification training file, licensed CC BY 4.0 and copied from David A. Gelman's public archive at commit `248b362093b2b7adc930133620a8e2fa29795473`. The pinned upstream preparer reproduced all four public and private checksums. Studio's training command read the prepared public train and prediction files. The grading subprocess loaded the private labels after the predictions were written. [Kaggle data and license](https://www.kaggle.com/competitions/spooky-author-identification/data) · [Pinned training copy](https://github.com/DavidAGelman/SpookyAuthorID/blob/248b362093b2b7adc930133620a8e2fa29795473/train.csv)

Install `pip install ".[text]"`. Prepare the task with the pinned MLE-bench checkout and dependencies, then run offline grading from the AgentML source root. For the independent 20 Newsgroups replay, the scikit-learn loader uses the published by-date split with headers, footers and quotes filtered out. Studio selected the character model and reached **67.21% accuracy** and **1.62246 log loss** on **7,532** held-out posts across **20 topics**. [Saved replay](newsgroups_text_2026-12-07.json) · [Dataset protocol](https://scikit-learn.org/stable/auto_examples/text/plot_document_classification_20newsgroups.html)

```sh
python -m benchmark.kaggle.mle_text /path/to/mle-bench /path/to/mle-data /path/to/output
python -m benchmark.kaggle.text_replay
```

### Image classification

He and colleagues tested residual networks on 32×32 images as well as ImageNet. Studio uses a compact residual candidate alongside pooled spatial-color logistic regression and a class-prior baseline. Model selection and epoch selection use a stratified training validation split. The selected candidate is then refitted on the labeled images for the final prediction. The benchmark uses horizontal flips for training on these two datasets. [Residual network paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)

- Aerial Cactus Identification uses the public training and prediction archives from TIGER-Lab's pinned MLE-bench mirror. The pinned OpenAI grader verifies the checksummed prepared CSVs and scores the submission offline. The run records SHA-256 for the two image archives, which the upstream manifest does not cover. [Prepared mirror](https://huggingface.co/datasets/TIGER-Lab/mle-bench/commit/01a3db85f9245ba64d87ed2a1170d486ee147e1f) · [Original dataset paper](https://jivg.org/wp-content/uploads/2019/05/rp_cactus_recognition_accepted.pdf)
- CIFAR-10 uses the published 50,000-image train and 10,000-image test partitions. The runner supports the original binary archive or the pinned UofT Parquet release. [Dataset authors](https://www.cs.toronto.edu/~kriz/cifar.html) · [Pinned Parquet release](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b2714987fa478483af9968de7c934580d0bb9a2)

On Aerial Cactus, Studio selected the residual model after five validation epochs. Its validation ROC AUC was 0.99963, compared with 0.92808 for spatial color. The official grader returned **0.99972 ROC AUC** on 3,325 holdout images. This exceeded the benchmark median of 0.99910. The grader reports a medal threshold of 1.00000. [Saved grade](cactus_image_2026-12-07.json)

On CIFAR-10, validation also selected the residual model after three epochs. It scored **66.44% accuracy** and **0.98257 log loss** on the published 10,000-image holdout. The pooled-color comparison reached its optimizer iteration limit on this run. The saved holdout scores use the refitted residual model. [Saved replay](cifar_image_2026-12-07.json)

```sh
pip install ".[image]"
python -m benchmark.kaggle.image_replay cactus /path/to/mle-bench /path/to/mle-data /path/to/output --epochs 5
python -m benchmark.kaggle.image_replay cifar /path/to/cifar-10-binary.tar.gz --epochs 3
```

For the Parquet release, install `pyarrow` and pass the two downloaded partitions.

```sh
python -m benchmark.kaggle.image_replay cifar /path/to/train-00000-of-00001.parquet --test-parquet /path/to/test-00000-of-00001.parquet --epochs 3
```

### Audio classification

Studio converts WAV clips to fixed-size log-mel spectrograms and compares class-prior, pooled log-mel and convolutional candidates. Log-mel filter bank energies are a standard input for keyword spotting. The CNN processes time and frequency together. [Speech Commands paper](https://arxiv.org/abs/1804.03209) · [Keyword spotting model study](https://arxiv.org/abs/1711.07128)

- Speech Commands uses Google's published v0.01 recordings. The replay reconstructs the pinned MLE-bench file ordering and test assignment, checks the prepared CSV fingerprints and scores the generated submission with the upstream grader. Inner validation separates speakers. OpenAI documents that the pinned outer split shares speakers and its label set differs from the original Kaggle task. This grade measures the pinned offline protocol. [Google audio archive](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz) · [MLE-bench known issues](https://github.com/openai/mle-bench#known-issues)
- ESC-50 uses the authors' supplied folds, which keep fragments of the same source recording together. Model selection uses fold 4, refitting uses folds 1–4 and the independent score uses fold 5. The experiment scores one of the five folds. [ESC-50 paper and dataset](https://doi.org/10.7910/DVN/YDEPUT) · [Pinned archive](https://codeload.github.com/karolpiczak/ESC-50/zip/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6)

The ESC-50 transfer replay mean-pools the frozen YAMNet v1 frame embeddings for each clip, tunes a regularized classifier on fold 4 and compares the final score to the scratch model on fold 5. It reuses a previously scored holdout and records a fingerprint of the pretrained files. Install TensorFlow and TensorFlow Hub to run this additional experiment. [TensorFlow's audio transfer protocol](https://www.tensorflow.org/tutorials/audio/transfer_learning_audio)

The official Speech Commands MLE-bench score was **89.742% accuracy** on 6,473 clips, above the pinned silver threshold of 89.627%. The archive reconstruction found that **6,465 of 6,473** holdout clips share a speaker with training. [Saved official grade](speech_audio_2026-12-08.json)

The independent 30-word replay uses the original v0.01 validation and testing file lists and excludes the background recordings from the word classification task. It verified zero speaker overlap across all partitions and scored **88.84% accuracy** and **89.02% macro accuracy** on 6,835 clips from 189 held-out speakers. The label sets and holdout memberships differ between these speech results. [Saved speaker-disjoint replay](speech_groups_2026-12-08.json) · [Dataset paper](https://arxiv.org/abs/1804.03209)

On ESC-50 fold 5, frozen YAMNet embeddings lifted accuracy from **33.25%** to **83.25%** on the same 400 clips. The transfer replay reproduces the original data hash and selects regularization using fold 4. This comparison covers one official ESC-50 fold. [Scratch run](esc_audio_2026-12-08.json) · [Transfer run](esc_transfer_audio_2026-12-08.json)

```sh
pip install ".[audio]"
python -m benchmark.kaggle.audio_replay speech /path/to/speech_commands_v0.01.tar.gz /path/to/mle-bench /path/to/mle-data /path/to/output --epochs 3
python -m benchmark.kaggle.audio_replay speech-groups /path/to/speech_commands_v0.01.tar.gz --epochs 3
python -m benchmark.kaggle.audio_replay esc /path/to/esc.zip --epochs 12
python -m benchmark.kaggle.audio_transfer /path/to/esc.zip benchmark/kaggle/esc_audio_2026-12-08.json
```

### Numeric multiclass classification

Studio compares class priors, regularized logistic regression, shrinkage linear discriminant analysis and weighted neighbors by validation log loss. Median imputation and feature scaling are fitted inside the training partition for candidate selection. Shrinkage is a way to stabilize covariance estimates when observations are scarce relative to feature dimensions. The model uses the lowest validation loss, then refits on the labeled public partition. [Ledoit and Wolf](https://doi.org/10.1016/S0047-259X(03)00096-4)

Leaf Classification uses 192 shape, margin and texture descriptors for 99 species. The offline runner used the numeric descriptors with the four pinned prepared CSV checksums verified. Studio selected logistic regression and scored **0.06484 log loss** on 99 MLE-bench holdout rows. The pinned median was **0.108345** and the bronze threshold was **0.01526**. [Saved grade](leaf_2026-12-08.json) · [Original feature dataset](https://doi.org/10.24432/C5RG76) · [Pinned competition training table archive](https://github.com/sunsided/kaggle-leaf-classification/blob/b8373d72040c44050696f5f3ceb50c3a03fd6042/train.csv)

```sh
pip install ".[multiclass]"
python -m benchmark.kaggle.mle_numeric /path/to/mle-bench /path/to/prepared-data /path/to/output
```

### Paired document restoration

Studio compares the input scan, Sauvola local thresholding, local background normalization, and a compact encoder-decoder with a U-Net-style skip connection. The validation partition consists of complete pages. The network learns from patches and predicts at the original dimensions using overlapping tiles. The selected candidate is refitted on all labeled training pages. [Sauvola and Pietikäinen](https://doi.org/10.1016/S0031-3203(99)00055-2) · [U-Net](https://arxiv.org/abs/1505.04597)

On Denoising Dirty Documents, Studio selected the network and scored **0.04476 pixel RMSE** across **5,789,880** held-out pixels on 29 pages. Noisy inputs scored **0.15242** on the same pages. The MLE-bench bronze threshold was **0.04517**, silver was **0.02609**, and gold was **0.01794**. The runner verified both pinned prepared CSV checksums. [Saved offline grade](denoising_2026-12-08.json) · [Pinned split and scorer](https://github.com/openai/mle-bench/tree/507f92e1138bb6e40dac5c6ee7a6758e6424bf97/mlebench/competitions/denoising-dirty-documents)

The original labeled images are available in two Parquet mirrors pinned by commit. Install the `restore` extra and `pyarrow` for this replay. [Noisy pages](https://huggingface.co/datasets/joytafty/denoising-dirty-documents-train/tree/7502c330be750b55b6a0b7e11bcfb30b55c70db1) · [Clean targets](https://huggingface.co/datasets/joytafty/denoising-dirty-documents-cleaned/tree/f68cb893ee34e42e6c9c8156d803f3abdc4a6b39)

```sh
python -m benchmark.kaggle.mle_restoration noisy.parquet clean.parquet /path/to/mle-bench /path/to/mle-data /path/to/output
```

The cross-dataset replay uses the same Kaggle training partition and tests the selected model across all ten H-DIBCO 2018 handwritten pages. The runner loads H-DIBCO binary targets after inference and reports pixel RMSE and foreground micro-F1 at a fixed threshold of 0.5. Published comparisons show that method rankings change across DIBCO editions. [Official H-DIBCO archives](https://vc.ee.duth.gr/h-dibco2018/benchmark/) · [Cross-edition comparison study](https://arxiv.org/abs/2401.11831)

On 14,225,300 pixels from the ten handwritten pages, restoration reduced pixel RMSE from **0.35638** to **0.20361**. Foreground micro-F1 increased from **0.39347** to **0.41289**. The transfer improved grayscale cleanup and recovered only a small amount of foreground text at the fixed threshold. These are transfer diagnostics. The H-DIBCO competition uses its own evaluation protocol. [Saved transfer result](hdibco_transfer_2026-12-08.json)

```sh
python -m benchmark.kaggle.restoration_transfer noisy.parquet clean.parquet dibco2018_Dataset.zip dibco2018-GT.zip
```

### Wide binary classification

The NIPS 2003 challenge analysis reports competitive feature filters and kernel methods across datasets with distractor features. Cawley and Talbot show that noisy validation estimates can bias model selection. Studio uses five stratified folds for these datasets and fits mean imputation, standard deviation scaling and any supervised feature filter inside each fold. It compares a class prior, two strengths of L2 logistic regression, absolute feature-label correlation filters and an RBF SVM under a size limit. The runner scores the selected model on released validation labels after selection and refit. [Challenge analysis](https://proceedings.neurips.cc/paper_files/paper/2004/hash/5e751896e527c862bf67251a474b3819-Abstract.html) · [Model selection study](https://jmlr.org/papers/v11/cawley10a.html)

| Dataset | Training / holdout rows | Features | Selected candidate | Holdout Brier ↓ | Balanced accuracy ↑ |
| --- | ---: | ---: | --- | ---: | ---: |
| [ARCENE](https://archive.ics.uci.edu/dataset/167/arcene) | 100 / 100 | 10,000 | Strong L2 logistic | 0.11575 | 81.98% |
| [DEXTER](https://archive.ics.uci.edu/dataset/168/dexter) | 300 / 300 | 20,000 | Correlation filter, 128 features | 0.06482 | 91.67% |
| [GISETTE](https://archive.ics.uci.edu/dataset/170/gisette) | 6,000 / 1,000 | 5,000 | Correlation filter, 1,024 features | 0.01532 | 98.20% |

The earlier ARCENE trainer scored 0.22638 Brier on the same archive and holdout. This follow-up keeps that partition to measure the change and uses two more datasets to exercise the pipeline. DEXTER stores 56,167 nonzero values across its 600 rows. GISETTE exercises 35 million dense feature values. These runs use the NIPS challenge's published validation labels as holdouts. The competition's private test labels are withheld by UCI. [Saved Colab results](wide_tabular_2026-12-08.json) · [Earlier ARCENE run](tabular_portfolio_2026-12-07.json)

```sh
pip install ".[wide]"
python -m benchmark.kaggle.wide_tabular_replay arcene /path/to/arcene.zip
python -m benchmark.kaggle.wide_tabular_replay dexter /path/to/dexter.zip
python -m benchmark.kaggle.wide_tabular_replay gisette /path/to/gisette.zip
```

### Large mixed-table classification

Studio reads feature columns into typed arrays and compares histogram-boosted models on the same stratified validation rows. The baseline uses numeric and low-cardinality categorical fields. When fit data contains high-cardinality fixed-width alphanumeric fields, Studio also evaluates per-position categorical features and a distinct-character count. The selected model refits on all public training rows. [LightGBM paper](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)

The initial May 2022 replay restored the original order of DSBench's labeled Kaggle records by ID, then recreated the pinned 800,000 / 100,000 split. The reconstructed feature CSVs differed at the byte level. A follow-up retrieved the exact prepared archive and verified all five official checksums. For every training and holdout row, the audit checked IDs, target labels, string features and the float32 numeric values used by the learner. All matched. The original submission was then graded against the exact prepared files. [Input audit](tps_may_input_audit_2026-12-08.json) · [Exact archive revision](https://huggingface.co/datasets/TIGER-Lab/mle-bench/tree/9bd0d2d69793f68a57e7b148fd007898a0987abf) · [Pinned MLE-bench preparation](https://github.com/openai/mle-bench/tree/507f92e1138bb6e40dac5c6ee7a6758e6424bf97/mlebench/competitions/tabular-playground-series-may-2022)

On May 2022, modeling the positions in the fixed-width field increased validation AUC from **0.92980** to **0.98623**. The selected tree model scored **0.98653** on the pinned holdout, above the pinned leaderboard median of **0.97268** and below the bronze cutoff of **0.99818**. The run processed **27.9 million feature values**, took **8 min 13 s** for training and grading, and used **1.23 GiB peak resident memory** on Colab CPU. [Verified tree result](tps_may_verified_2026-12-08.json)

On the Machine Failures competition, Studio detected and used the six positions of `Product ID`. The AUC on validation increased from **0.95594** to **0.95882**, and the chosen model scored **0.96350 ROC AUC** and **0.84335 average precision** on 27,286 DSBench holdout rows with a 1.61% positive rate. The holdout is DSBench's published resplit. [Kaggle competition](https://www.kaggle.com/competitions/playground-series-s3e17) · [Saved holdout result](tps_s3e17_2026-12-08.json)

The optional residual neural candidate uses the same validation split as the tree models. It adds learned sine and cosine transforms of standardized numeric values and embeddings for categorical values. On May 2022 it scored **0.99418 ROC AUC** on the pinned holdout, up from **0.98653** for the tree model. It used **1.60 GiB peak resident memory** and took **13 min 28 s** on Colab CPU. The pinned leaderboard top score was **0.99833**. On Machine Failures the neural candidate scored **0.95836 ROC AUC**, below the tree holdout score of **0.96350** despite a higher score on the internal validation split. [Tabular ResNet paper](https://arxiv.org/abs/2106.11959) · [Numeric embeddings paper](https://arxiv.org/abs/2203.05556) · [Verified neural result](tps_may_neural_verified_2026-12-08.json) · [Machine Failures neural result](tps_s3e17_neural_2026-12-08.json)

The May 2022 neural candidate was added after the tree model's holdout grade on the same split, so its score is not a single-shot result.

```sh
pip install ".[large-tabular,tabular-neural]" "fsspec[http]"
python -m benchmark.kaggle.mle_hub_source tabular-playground-series-may-2022 --output /path/to/mle-data
python -m benchmark.kaggle.mle_large_tabular /path/to/mle-bench /path/to/mle-data /path/to/output --rounds 400
python -m benchmark.kaggle.mle_large_tabular /path/to/mle-bench /path/to/mle-data /path/to/neural-output --neural-epochs 16 --neural-only
python -m benchmark.kaggle.dsbench_source playground-series-s3e17 /path/to/machine-source
python -m benchmark.kaggle.mixed_dsbench /path/to/machine-source "Machine failure" --threads 1
```

### Binary text classification

The text learner can select by ROC AUC for binary tasks. Detecting Insults in Social Commentary selected character n-gram logistic regression and scored **0.90944 ROC AUC** on **2,647** held-out records. The pinned gold threshold was **0.83321**. The runner verified all five prepared CSV checksums and used text alone for prediction. This is an offline benchmark grade. [Saved grade](insults_2026-12-08.json) · [Exact public mirror revision](https://huggingface.co/datasets/TIGER-Lab/mle-bench/tree/2bfbf40c45d90bfe05f50e872526a2964608a132/data/detecting-insults-in-social-commentary/prepared) · [Pinned grader](https://github.com/openai/mle-bench/tree/507f92e1138bb6e40dac5c6ee7a6758e6424bf97/mlebench/competitions/detecting-insults-in-social-commentary)

Random Acts of Pizza uses the provided edit-aware text and only request-time account metadata. The authors found that narrative, gratitude, and asker status were predictive. Studio compared title and body n-grams, request-time activity and timing features, and the combined model. Validation AUC was **0.59932** with n-grams alone, **0.67543** with the metadata and summary features, and **0.68992** when combined. The selected model scored **0.69748 ROC AUC** on **1,162** holdout records, crossing the pinned bronze threshold of **0.69210**. [Request prediction paper](https://ojs.aaai.org/index.php/ICWSM/article/view/14547) · [Dataset field definitions](https://www.mmds.org/data/web-RedditPizzaRequests.html) · [Saved grade](pizza_2026-12-08.json)

```sh
python -m benchmark.kaggle.mle_hub_source random-acts-of-pizza --output /path/to/mle-data
python -m benchmark.kaggle.mle_pizza /path/to/mle-bench /path/to/mle-data /path/to/output
```

### Crystal property regression

Studio compares composition and tabular crystal summaries with a second representation that adds periodic neighbor distances, radial histograms, coordination counts, and bond-angle statistics. It selects Extra Trees, histogram boosting, or RBF kernel ridge separately for each target using training-only validation. The NOMAD studies compared geometric and graph representations for two properties of (Al, Ga, In) oxides. Studio's descriptors implement a simpler geometric representation. [NOMAD challenge paper](https://doi.org/10.1038/s41524-019-0239-3) · [Composition model paper](https://doi.org/10.1038/npjcompumats.2016.28)

The NOMAD runner scores the pinned MLE-bench split and can replay the original 600-row Kaggle holdout using the organizers' released labels. The private Kaggle ranking used 500 rows of the original holdout. The JDFT2D replay uses the five Matbench validation folds to check the same feature and model selection on an independent set of crystal structures and a different target, exfoliation energy. [Original NOMAD dataset](https://github.com/csutton7/nomad_2018_kaggle_dataset/tree/8ab1dd297a3692a3ec24fa9528c18bd0883ce85f) · [Matbench paper](https://doi.org/10.1038/s41524-020-00406-3)

On the pinned NOMAD split, the best non-geometry candidates scored **0.03164** validation RMSLE for formation energy and **0.09122** for bandgap. With periodic geometry, the per-target selections improved these scores to **0.02042** and **0.08182**. Their refitted predictions scored **0.04886 mean RMSLE** on the 240-crystal MLE-bench holdout, crossing the **0.05589** gold threshold. [Saved official offline grade](nomad_mle_2026-12-08.json)

The replay using the full original Kaggle holdout scored **0.05914 mean RMSLE**, with **0.02273** for formation energy and **0.09555** for bandgap. The winner's published per-target RMSLEs were **0.020** and **0.078**, so bandgap accounts for most of the gap to the paper's reference. The original holdout replay keeps the predictions independent of the target columns in the released test files. [Saved original holdout result](nomad_original_2026-12-08.json) · [Winning model results, Table 1](https://www.nature.com/articles/s41524-019-0239-3/tables/1)

On the independent JDFT2D dataset, Studio selected geometry in all five official folds. Its mean MAE was **42.60 meV/atom**, compared with **55.18** for the per-fold training median and **36.17** for the published coNGN result. [Saved five-fold result](jdft2d_2026-12-08.json) · [Published coNGN fold results](https://github.com/materialsproject/matbench/blob/main/docs_src/Full%20Benchmark%20Data/matbench_v0.1_coNGN.md#matbench_jdft2d)

```sh
pip install ".[crystal]" "fsspec[http]"
python -m benchmark.kaggle.mle_hub_source nomad2018-predict-transparent-conductors --geometry --output /path/to/mle-data
python -m benchmark.kaggle.mle_crystal mle /path/to/mle-bench /path/to/mle-data /path/to/nomad-output
python -m benchmark.kaggle.mle_crystal original /path/to/nomad-repository /path/to/original-output
python -m benchmark.kaggle.mle_crystal jdft2d /path/to/matbench_jdft2d.json.gz /path/to/matbench_v0.1_validation.json
```

### Large multiclass classification

Studio reads selected numeric CSV columns in batches into float32 arrays. The learner fits histogram-boosted multiclass trees with gradient-based sampling and records accuracy on a separate validation partition. The partition preserves training examples from all labels, including a singleton class if one exists. For the forest cover benchmarks, the replay derives the combined horizontal and vertical hydrology distances and summarizes the two published indicator groups while retaining the raw features. [LightGBM paper](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) · [UCI Covertype fields](https://archive.ics.uci.edu/dataset/31/covertype)

The December 2021 replay loaded **3.6 million** labeled rows and **400,000** holdout rows for a total of **216 million** original feature values. The model fit 3,528,000 rows and used 72,000 for validation. It scored **96.01% accuracy** on the pinned holdout, above the **95.66%** gold threshold. Peak resident memory was **3.59 GiB** and runtime was **17 min 7 s** on Colab CPU. The original competition leaderboard top score of **95.672%** comes from a different holdout. Balanced accuracy on the replay was **69.77%**. Recall for class 4 was **11.36%** across 44 rows, and class 5 had no labeled holdout rows. [Saved official grade and class details](cover_mle_2026-12-08.json)

On the original UCI Covertype cartographic data, the internal validation accuracy reached **93.86%** and the stratified, randomly drawn holdout of 116,203 rows scored **93.59% accuracy** and **90.01% balanced accuracy**. Peak resident memory was **0.84 GiB** on Colab CPU. This replay evaluates held-out rows from the available study region. [Saved UCI run](cover_uci_2026-12-08.json)

```sh
pip install ".[large-tabular]" "fsspec[http]"
python -m benchmark.kaggle.mle_hub_source tabular-playground-series-dec-2021 --output /path/to/mle-data
python -m benchmark.kaggle.mle_multiclass_histogram mle /path/to/mle-bench /path/to/mle-data /path/to/output --rounds 150
python -m benchmark.kaggle.mle_multiclass_histogram uci /path/to/covtype.data.gz --rounds 150 --threads 1
```

### Large geospatial regression

The NYC Taxi replay scans the **55,413,942** prepared training rows in chunks and retains a reproducible uniform sample without replacement. It compares the mean fare, LightGBM using coordinates and local calendar fields, and the same LightGBM with great-circle and orthogonal distances. The two tree candidates use identical training and validation rows. Fitting excludes nonfinite and nonpositive fares and fares above $500. Validation includes all finite sampled fares and grading uses the full **9,914**-row MLE-bench holdout. The $500 cap is a replay setting. The study's NYC taxi example motivates distance, year, hour and passenger count, and the fare legislation explains why time and route endpoints can carry signal. The historical fare amounts are learned from the dataset. [KU Leuven study, §4.2](https://lirias.kuleuven.be/retrieve/7d6468a2-506d-46da-8d20-ae806149238c#page=19) · [LightGBM paper](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) · [NYC Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/passengers/taxi-fare.page) · [Pinned competition split and scoring code](https://github.com/openai/mle-bench/tree/507f92e1138bb6e40dac5c6ee7a6758e6424bf97/mlebench/competitions/new-york-city-taxi-fare-prediction)

The Colab CPU run scanned the entire training file and fit on a **1.5 million**-row sample. Adding distances improved validation RMSE from **$4.68927** to **$4.45645**. Official holdout RMSE was **$4.05614**, with a median threshold of **$3.59741** and bronze at **$2.92371**. The winner's **$1.38506** comes from the original Kaggle test split. The run took **8 min 40 s** and peaked at **0.74 GiB** resident memory. The shared preprocessing was checked for exact feature parity on 20,000 original NYC rides after extraction into Studio. [Saved NYC grade](taxi_fare_2026-12-09.json)

```sh
pip install ".[large-tabular]" "fsspec[http]"
python -m benchmark.kaggle.mle_hub_source new-york-city-taxi-fare-prediction --output /path/to/mle-data
python -m benchmark.kaggle.mle_taxi_fare /path/to/mle-bench /path/to/mle-data /path/to/taxi-output
```

The independent Chicago replay uses trip-start time and the city's published pickup and drop-off centroids with the same feature and model-selection code. Feb 1–11 is the fit window, Feb 12–14 is used for model selection, and Feb 15–21 is the chronological holdout. The city reports centroids and rounds times to 15 minutes. [City of Chicago dataset](https://data.cityofchicago.org/d/ajtu-isnz)

In Chicago, adding distances changed validation RMSE from **$11.89** to **$11.88**. On **103,825** holdout trips, overall RMSE was **$13.89**, MAE was **$4.50**, and the refit mean baseline scored **$19.79 RMSE**. The **10,197** trips missing a location had **$29.62 RMSE**. All trips with recorded fares remain in the overall score. [Saved Chicago replay](chicago_taxi_2026-12-09.json)

```sh
python -m benchmark.kaggle.chicago_taxi_replay chicago-taxi.csv --download
```

### Grouped and chronological regression

The shared sequence features use only the current and preceding values from the same trajectory. Lags, differences and trapezoidal integration reset at group boundaries. Missing signal inputs stay missing in the lag features. The integration reports how much elapsed time has two observed endpoints. The Ventilator replay uses these features for lagged and integrated valve control, keeps whole breaths together, and compares the models on inspiratory rows. It requires the prepared files that match the pinned MLE-bench checksums. [Google Research and Princeton artificial-lung study](https://arxiv.org/abs/2102.06779) · [First-place feature write-up](https://github.com/Shujun-He/Google-Brain-Ventilator) · [Pinned split and scorer](https://github.com/openai/mle-bench/tree/507f92e1138bb6e40dac5c6ee7a6758e6424bf97/mlebench/competitions/ventilator-pressure-prediction)

An archive-directory audit found all named checksum files for **25 of 75** registry tasks across the two pinned mirrors. Four tasks gained a source from the selected mirror, including Ventilator Pressure Prediction and Tweet Sentiment Extraction. The manifest records name matches. The grader checks actual file hashes when a replay runs. [Saved source inventory](mle_bench_source_inventory_2026-12-09.json)

On Ventilator Pressure Prediction, history features reduced masked validation MAE from **3.858** to **1.114 cmH₂O**. The selected model scored **1.11962** on **229,046** inspiratory rows from **7,545** complete held-out breaths. The pinned median was **0.16380** and bronze was **0.13640**. The original Kaggle winner's **0.05750** was measured on another test split. The Colab CPU run read **5,432,400** training rows and used **2.15 GiB** peak resident memory in **12 min 34 s**. [Saved official grade](ventilator_sequence_2026-12-09.json)

NASA C-MAPSS uses held-out engines for model selection and predicts the remaining life at the last published test cycle for every engine. The baseline compares a current-cycle snapshot with a 172-field table that adds sensor histories. The multi-regime follow-up fits operating clusters and sensor statistics on training engines within each fold, then applies those statistics to validation engines. [NASA C-MAPSS dataset and original experiment](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) · [Regime-based normalization study](https://www.mdpi.com/2075-1702/13/6/452)

The baseline selected raw histories for FD001 and FD003 and the snapshot for FD002 and FD004. Official test RMSE by subset was **26.56**, **27.83**, **32.07**, and **38.25** cycles, respectively. [Saved NASA baseline](cmapss_sequence_2026-12-09.json)

Regime normalization improved the history candidate's validation RMSE from **32.19** to **30.87** cycles on FD002 and from **47.29** to **41.97** on FD004. The snapshot scored **30.44** and **41.12**, respectively, and remained the selected model in both subsets. [Saved NASA normalization follow-up](cmapss_regime_sequence_2026-12-09.json)

Beijing's replay forecasts PM2.5 one hour ahead using the measurements available at the forecast origin. It compares the current snapshot, past sensor values and last-observation persistence. Entire future periods are held out by target time, and each station's history resets after any timestamp gap. The replay assumes the current hour's readings are available when making the prediction. [UCI Beijing Multi-Site Air-Quality data](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)

The Beijing model selected sensor history on validation and achieved **9.35 µg/m³ MAE** across **68,536** chronologically held-out hourly readings. Last-observation persistence scored **10.60 µg/m³ MAE** on those same readings. The twelve source stations contributed **420,768** observations across fit, validation and holdout periods. [Saved Beijing result](beijing_sequence_2026-12-09.json)

```sh
pip install ".[large-tabular]"
python -m benchmark.kaggle.cmapss_replay /path/to/CMAPSSData.zip
python -m benchmark.kaggle.beijing_air_replay /path/to/beijing-air.zip
python -m benchmark.kaggle.mle_hub_source ventilator-pressure-prediction --source selected --output /path/to/prepared-data
python -m benchmark.kaggle.mle_ventilator /path/to/mle-bench /path/to/prepared-data /path/to/output
```

### Multi-label text classification

Studio hashes word and character n-grams into fixed sparse feature spaces, fits TF-IDF statistics inside training, and learns a binary linear model for each label. It compares the two representations and their equal-weight probability blend using validation macro ROC AUC. The Jigsaw scorer excludes the publicly released test rows whose labels are unavailable. [Feature hashing paper](https://doi.org/10.1145/1553374.1553516) · [Pinned Jigsaw grader](https://github.com/openai/mle-bench/blob/507f92e1138bb6e40dac5c6ee7a6758e6424bf97/mlebench/competitions/jigsaw-toxic-comment-classification-challenge/grade.py)

Jigsaw selected the character model and scored **0.97773 macro ROC AUC**, below the pinned median of **0.98079**. Its validation AUC was **0.98250**. The Colab run trained on **159,571** comments across six overlapping labels, generated predictions for **153,164** rows, and scored the **63,978** with available labels. Peak resident memory was **2.65 GiB**. [Saved official grade](jigsaw_multilabel_2026-12-08.json)

```sh
python -m benchmark.kaggle.mle_hub_source jigsaw-toxic-comment-classification-challenge --output /path/to/mle-data
python -m benchmark.kaggle.mle_multilabel /path/to/mle-bench /path/to/mle-data /path/to/jigsaw-output
```

### Pairwise response preferences

The Arena replay trains both answer orders and swaps the win labels on reversed pairs. At inference, it averages both orders after restoring their original label order. Its style model uses length, formatting, repetition and prompt overlap alongside a separate hashed lexical model. Validation groups the first normalized prompt and selects the candidate and probability temperature. Training and prediction use the same public prompt and response fields. [Chatbot Arena paper](https://proceedings.mlr.press/v235/chiang24b.html) · [Competition swap augmentation](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685) · [Format bias study](https://aclanthology.org/2025.acl-long.1308/)

The **51,729** training pairs produced a blend that scored **1.00740 log loss** on the **5,748** pinned holdout pairs. The class-prior baseline scored **1.09660**, the pinned median was **1.05212**, and bronze required **1.00283**. The winner's **0.96898** came from the original Kaggle split. Swapped probabilities matched exactly on the full replay. The **4,716** pairs with unseen first normalized prompts scored **1.01005**, and the **1,032** with seen prompts scored **0.99529**. The Colab CPU fit and grading took about **4 min 17 s** and peaked at **2.09 GiB** resident memory. [Saved Arena grade](arena_preference_2026-12-09.json)

On RewardBench v1, the Arena-trained blend correctly ranked **43.98%** of **2,973** filtered answer pairs after excluding 12 exact first-prompt matches. Choosing the longer answer scored **43.42%** and guessing between answers has **50%** expected accuracy. The external test used the Arena-selected model and temperature. [RewardBench paper](https://aclanthology.org/2025.findings-naacl.96/) · [Saved transfer result](rewardbench_preference_2026-12-09.json)

A separate fit on **16,000** Arena training pairs compared style features with frozen compact BERT embeddings on identical validation rows. The style-only MLP was selected and scored **1.04029** on the pinned holdout. The larger style and lexical blend remains the stronger measured candidate. [Saved compact-BERT comparison](arena_semantic_preference_2026-12-09.json)

```sh
pip install ".[large-tabular]" "fsspec[http]"
python -m benchmark.kaggle.mle_hub_source lmsys-chatbot-arena --source selected --output /path/to/prepared-data
python -m benchmark.kaggle.mle_arena_preference /path/to/mle-bench /path/to/prepared-data /path/to/arena-output
```

### Extractive text spans

The extractor learns start, end and token-membership scores and copies the selected character range from the original input. It compares ordered endpoint decoding, membership scoring and expected positional overlap. Tweet model selection uses the official lowercase, whitespace-token Jaccard metric on validation. The validation split groups identical normalized tweet text, and each sentiment can select a different decoder. [BERT paper](https://aclanthology.org/N19-1423/) · [Joint span decoding competition write-up](https://www.kaggle.com/competitions/tweet-sentiment-extraction/writeups/oalenkin-12th-place-predict-joint-probabilities-fo)

On **2,749** pinned test tweets, full-text copy scored **0.59324 Jaccard**, sparse extraction scored **0.67849**, and compact BERT reached **0.68533** after three epochs. BERT was fit on the training side of the grouped validation split. The sparse model was refit on the full training partition and hit its fixed iteration limit. The pinned median was **0.71378** and the original Kaggle leaderboard's best **0.73615** used another holdout. [Full-text grade](tweet_full_2026-12-09.json) · [Sparse grade](tweet_sparse_2026-12-09.json) · [Compact BERT grade](tweet_bert_2026-12-09.json). The BERT run was developed after the first holdout grade on the same split, so its score is not a single-shot result.

On SQuAD 1.1, the same sparse extractor used questions instead of sentiment labels. Validation held out Wikipedia articles and selected expected positional overlap. Training used **8,500** sampled examples for the final fit. On all **10,570** official development questions, the model achieved **31.50% F1** and **24.18% exact match**. Selecting the sentence with greatest question-word overlap scored **19.51% F1**. [SQuAD paper](https://arxiv.org/abs/1606.05250) · [Saved SQuAD replay](squad_span_2026-12-09.json)

```sh
pip install ".[span-neural]" "fsspec[http]"
python -m benchmark.kaggle.mle_hub_source tweet-sentiment-extraction --source selected --output /path/to/prepared-data
python -m benchmark.kaggle.mle_tweet_span /path/to/mle-bench /path/to/prepared-data /path/to/full-output --full-text
python -m benchmark.kaggle.mle_tweet_span /path/to/mle-bench /path/to/prepared-data /path/to/sparse-output > sparse-report.json
hf download google/bert_uncased_L-2_H-128_A-2 config.json model.safetensors vocab.txt --revision 30b0a37ccaaa32f332884b96992754e246e48c5f --local-dir /path/to/bert
python -m benchmark.kaggle.mle_tweet_bert /path/to/mle-bench /path/to/prepared-data /path/to/bert-output sparse-report.json /path/to/sparse-output/submission.csv /path/to/bert
python -m benchmark.kaggle.squad_span_replay /path/to/squad-v1.1-json-files
```

### English and Russian text normalization

Studio compares copying the input, a learned token-frequency mapping, context from adjacent tokens, and restricted numeric format rules for unseen tokens. It reserves every twentieth complete training sentence for candidate selection. The streaming reader does not construct a table of all tokens. The replay grades exact spoken-form matches and reports accuracy on validation tokens that need rewriting separately from unchanged text. [Number normalization paper](https://aclanthology.org/Q16-1036/) · [English and Russian normalization study](https://arxiv.org/abs/1611.00068)

The exact mirror provides per-partition CSV ZIP files and the official grader verifies the pinned answer and unchanged-token CSV checksums. The replay also checks each public test token and ID against the unchanged-token file before writing predictions. [Exact archive revision](https://huggingface.co/datasets/TIGER-Lab/mle-bench/tree/9bd0d2d69793f68a57e7b148fd007898a0987abf) · [Pinned English grader](https://github.com/openai/mle-bench/tree/507f92e1138bb6e40dac5c6ee7a6758e6424bf97/mlebench/competitions/text-normalization-challenge-english-language)

| Language | Fit tokens | Holdout tokens | Official accuracy | Offline threshold reached | Validation accuracy on unseen tokens that changed |
| --- | ---: | ---: | ---: | --- | ---: |
| English | 8,478,260 | 993,465 | 99.199% | Silver | 10.54% |
| Russian | 9,038,318 | 1,059,191 | 97.764% | Bronze | 2.76% |

Both runs selected context plus format rules. On internal validation tokens that needed normalization, context and rules improved English accuracy from **85.40%** with frequency alone to **87.98%**, and Russian from **79.00%** to **82.62%**. The low accuracy on previously unseen forms identifies a gap hidden by the frequency of unchanged words. [English result](normalization_en_2026-12-08.json) · [Russian result](normalization_ru_2026-12-08.json)

On the official holdout, the model correctly rendered **88.11%** of the **66,304** English tokens requiring a change and **82.23%** of the **132,391** Russian tokens requiring a change. Copying the input exactly would give **93.33%** and **87.50%** overall accuracy, respectively.

A follow-up learned numeric verbalization templates from multiple distinct training spellings. With the same splits, overall holdout accuracy increased from **99.199% to 99.536%** in English and from **97.764% to 97.986%** in Russian. Validation accuracy on unseen forms that required rewriting increased from **10.54% to 56.07%** in English and from **2.76% to 16.60%** in Russian. [English follow-up](normalization_en_templates_2026-12-08.json) · [Russian follow-up](normalization_ru_templates_2026-12-08.json) · [Covering grammar research](https://aclanthology.org/J19-2004/). This follow-up was developed after the first holdout grade on the same split, so its score is not a single-shot result.

```sh
pip install ".[text-normalization]" "fsspec[http]"
python -m benchmark.kaggle.mle_hub_source text-normalization-challenge-english-language --output /path/to/mle-data
python -m benchmark.kaggle.mle_hub_source text-normalization-challenge-english-language --public-zips --output /path/to/mle-data
python -m benchmark.kaggle.mle_text_normalization en /path/to/mle-bench /path/to/mle-data /path/to/english-output
python -m benchmark.kaggle.mle_hub_source text-normalization-challenge-russian-language --output /path/to/mle-data
python -m benchmark.kaggle.mle_hub_source text-normalization-challenge-russian-language --public-zips --output /path/to/mle-data
python -m benchmark.kaggle.mle_text_normalization ru /path/to/mle-bench /path/to/mle-data /path/to/russian-output
```

### Fine-grained image transfer

The image encoder reads photos in bounded batches, applies the published EfficientNet-B0 ImageNet preprocessing, and caches one pooled feature vector per photo. The classifier compares a class prior, a cosine centroid, and three regularized linear heads. The logit scale and candidate are chosen by training-only validation log loss. Labels are in submission column order at scoring time. The frozen weights are external ImageNet pretraining, so the replay does not establish that the upstream pretraining corpus excludes the benchmark photos. [EfficientNet paper](https://proceedings.mlr.press/v97/tan19a.html) · [Dog Breed competition](https://www.kaggle.com/competitions/dog-breed-identification)

The Oxford Flowers replay uses the published train and validation partitions as the labeled pool for Studio's internal selection. It scores the complete published test split. Its three source files come from Oxford VGG and are identified by the saved input hashes. [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)

Dog Breed Identification selected the cosine-centroid classifier from **9,199** training photos and scored **0.45684 log loss** on **1,023** holdout photos across **120 breeds**. The pinned median was **0.47205** and the bronze threshold was **0.04598**. Two exact image hashes occur in both sides of the published split. [Saved offline grade](dog_breed_transfer_2026-12-08.json)

Oxford Flowers 102 selected the ridge classifier with alpha 0.1 on **2,040** labeled photos. It reached **91.46% accuracy** and **0.34392 log loss** on the **6,149** official test photos. [Saved holdout result](flowers102_transfer_2026-12-08.json)

A single-thread Colab probe ran three forward passes on the same 32 Dog Breed images. The channels-last layout took **12.46 s**, compared with **18.30 s** in contiguous format, with a maximum absolute feature difference of **3.76 × 10⁻⁶**. The benchmark grades use the contiguous layout. [Saved CPU probe](image_transfer_layout_2026-12-08.json)

```sh
pip install ".[image-transfer]" "fsspec[http]"
python -m benchmark.kaggle.mle_hub_source dog-breed-identification --images --output /path/to/mle-data
python -m benchmark.kaggle.mle_image_transfer dogs /path/to/mle-bench /path/to/mle-data /path/to/dogs-output
python -m benchmark.kaggle.mle_image_transfer flowers /path/to/oxford-source
```

Studio also accepts ZIP archives with any image basenames and labels supplied in CSV files. The EfficientNet mode reads image members in batches and uses log loss for classifier selection.

```sh
agentml-studio image-train --encoder efficientnet-b0 --train-labels train.csv \
  --train-images train.zip --predict-ids sample.csv --predict-images test.zip \
  --id filename --target label --output predictions.json
```
