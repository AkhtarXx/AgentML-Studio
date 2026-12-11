# CAMPAIGN REGISTRY — Kaggle Validation Queue for AgentML Studio (Phase 2)
**Research date:** 2026-12-12 · **Researcher:** competition-research strategist (subagent) · **Method:** corpus first (report 16, KC1, KC2, benchmark/README), then ~35 web searches + page fetches against Kaggle pages, winner interviews, CERN/Zillow/Criteo primary sources, and GitHub/HF mirrors. No code changes.

**Evidence legend (strict):**
- **[V]** = verified this session (page fetched or full snippet read) or verified in our corpus
- **[U]** = **[UNVERIFIED]** — could not be fetched/confirmed; *never* treat as fact
- **(S)** = secondary/participant-reported source only
- Winner quotes verbatim ≤25 words, trimmed with ellipses

**Tiering convention (one honest deviation, stated):** Tier 4 = "Kaggle-auth + rules, no mirror found." A big competition that is *also* auth-blocked stays in **Tier 3** (its purpose is the scale probe) but carries an `ACCESS` flag: **PROBE-NOW** (mirror/public source verified — can start without credentials) vs **PROBE-AFTER-CREDS**. Tier 1 splits **T1-A** (accessible data verified — zero-cred) and **T1-B** (kaggle-api one-time pull, within/near our 541k-row envelope, winner documented).

---

## TIER 1-A — Tabular, runnable, verified-accessible data (Wave 1, zero credentials)

| # | Competition (year) | Domain harness | Task | Metric | Size (train × cols) | Data access | Winner solution & score | Why queued |
|---|---|---|---|---|---|---|---|---|
| 1 | **Give Me Some Credit** (2011) — *done* | banking | binary | AUC | 150,000×12 (~7.5MB) [V,KC2] | GitHub mirror `jxchen/Kaggle` (cs-training.csv) [V] | Perfect Storm, **0.86955** private; "My best individual fit was a weighted GBM... 0.86877" (Conort, Kaggle blog 2011) [V] | KC2 complete: depth **0.56%**. Re-run after trainer upgrades as regression test. |
| 2 | **House Prices: Adv. Regression** (2016) — *done* | general (housing) | regression | RMSE of log | 1,460×81 (~0.5MB) [V,KC1] | GitHub mirror `data-doctors/kaggle-house-prices-advanced-regression-techniques` [V,KC1] | No single winner; best documented public **0.11464** (Ikram-Saidane 2026); Serigne 0.11924 [V,KC1] | KC1 complete: depth 9.4% (best run). The Ames routing-misregression case. |
| 3 | **Higgs Boson ML Challenge** (2014) | general (science) | binary | AMS (custom) | 250,000×30 [U]; test 550,000 [V] | **CERN Open Data** `opendata.cern.ch` record 3850, "ATLAS-Higgs-Challenge-2014" [V] | Gábor Melis **AMS 3.80581**; "The winning entry by Melis was a 'bagged' combination of 70 neural networks." (CERN, 2014) [V] | Tests custom-metric plumbing (AMS ≠ AUC); fully public data; 2nd (Salimans, RGF) also documented [V]. |
| 4 | **Home Credit Default Risk** (2018) | banking | binary | AUC | app_train 307,511×122; full lake: bureau_balance 27.3M×3, POS 10M×8, prev_app 1.67M×37 [V, HF size API] | **HuggingFace mirror** `mohameddhameem/home-credit-default-risk` (all 7 tables) [V] | "Home Aloan" (Jahrer et al.): "feature engineering and feature selection are still the most important step" (2018); ≈0.802–0.803 LB [V,corpus F3] | Banking home turf. Run twice: app-table mode (Tier 1) + full-lake PROBE (Tier 3 #44). |
| 5 | **Amazon.com — Employee Access Challenge** (2013-14) | **HR** | binary | AUC | 32,769×10 (test 58,922) [V] | Kaggle *dataset* mirror `lucamassaron/amazon-employee-access-challenge` [V] | Paul Duan & BS Man, **0.92360** (Kaggle LB, 2014) [V]; 2nd: Owen Zhang [V] | The rare true-HR comp: 9 categorical role features; exercises HR harness routing. |
| 6 | **West Nile Virus Prediction** (2015) | **healthcare** (public health) | binary | AUC | ~10.6k×12 [U]; tiny | Kaggle *dataset* mirror via Chicago Open Data (`chicago/chicago-west-nile-virus-mosquito-test-results`) [V] | "The winning score was 0.85991" (participant prnbs.github.io, 2015) [V(S)] | Healthcare harness + tiny-data + weather joins; honest-vs-cheat gap visible. |
| 7 | **Heritage Health Prize** (2011–13) | **healthcare** | regression (days in hospital) | RMSLE | members ~146k; claims ~2.6M rows [U]; HHP_release3.zip = 52.7MB [V] | **GitHub mirror** `truongkhanhduy95/Heritage-Health-Prize` (data.zip in repo) [V] | **No grand-prize winner** ($3M unclaimed) [U(S), widely documented]; milestone winners documented [U] | Multi-table claims aggregation; the great "no one beat the benchmark" honesty story; small download. |
| 8 | **Don't Overfit! II** (2019) | general | binary | AUC | 250×300 (test 19,750) [V] | kaggle-api; file is KB-scale — trivially mirrored [V] | 1st: Zach (writeup, May 2019) [V]; 2nd: Chris Deotte, "The Mathematics of AUC/LB-Probing" [V]; winner score [U] | Tiny-data gauntlet: 250 rows, 300 cols. Directly probes our overfitting screens + LB-probing detection. |
| 9 | **Titanic** (2012, knowledge) | general | binary | accuracy | 891×12 [V] | Mirrors everywhere (canonical starter dataset) [V] | No winner (knowledge comp); extensive notebook corpus [V] | 30-minute smoke comp; calibration baseline; completeness anchor. |
| 10 | **SF Crime Classification** (2014-15) | general (civic) | multiclass (~39 classes [U]) | multiclass log loss | 878,049×9 (test 884,262) [V] | Comp files kaggle-api; underlying SFPD data public on SF OpenData [V(S)] | No public winner solution found. Top LB ≈2.0x [U] | 878k rows = 1.6× our demonstrated envelope — a *free* mini scale-probe with zero-cred data. |
| 11 | **Otto Group Product Classification** (2015) | ecommerce | multiclass (9) | multiclass log loss | ~61.9k×93 (train.csv ~12MB) [U]; "more than 200,000 products" total [V] | kaggle-api; tiny, trivially mirrored; OpenML mirror likely [U] | Titericz & Semenov 1st-place writeup [V] (models: XGB, RF, ET, kNN, NN, t-SNE feats); score [U]; 3,507 teams, $10k [V] | Our first multiclass-logloss comp; tiny; canonical FE/stacking reference. |
| 12 | **Kaggle ML & DS Survey comp** (2017) | general (HR-adjacent) | other (EDA) | judged | ~17k respondents × 228 [U]; small | Survey CSVs public on Kaggle datasets + mirrors [U] | Winning EDA writeups exist [U] | Cheap breadth for the HR harness (workforce analytics flavor). |

## TIER 1-B — Tabular, runnable, kaggle-api one-time pull (Wave 2, once credentials/rules accepted)

| # | Competition (year) | Domain | Task | Metric | Size | Access | Winner solution & score | Why queued |
|---|---|---|---|---|---|---|---|---|
| 13 | **Porto Seguro's Safe Driver Prediction** (2017) | banking (insurance) | binary | normalized Gini | 595,212×59 (test 892,816) [V]; ~250MB | kaggle-api; mirrors unverified [U] | Michael Jahrer, **0.2965**/0.29698 [V]: "It's a blend of 6 models. 1x lightgbm, 5x nn." (2017) | Envelope boundary (595k ≈ our 541k); the classic "-1 = missing" dataset; KC1-style sentinel screens get real work. |
| 14 | **Santander Customer Transaction Prediction** (2019) | banking | binary | AUC | 200,000×202 (test 200,000) [V] | kaggle-api (~118MB); OpenML mirror [U] | fl2o & psilogram [V,corpus F2]: "TLDR: made 400 features, LGBM, 600feats" | Home-dataset of the fake-row/uniqueness screens (F2). Within envelope. |
| 15 | **Santander Customer Satisfaction** (2016) | banking | binary | AUC | 76,020×371 [V] | kaggle-api (~25MB) | 1st-place writeup exists: "In our final ensemble which gave us #1 place on the private LB" (2016) [V(S)]; score [U] | Wide anonymous banking tabular; winner team's overfitting care documented. [KC3 running on this now] |
| 16 | **Allstate Claims Severity** (2016) | **accounting** (claims) | regression | MAE | 188,318×132 [U] | kaggle-api (~130MB) | Top golds ≈1111.0 MAE (LB: Murray 1111.00918, Maguire 1111.09527) [V]; zachmayer (winner-team) "My Winning Approach" blog [V]; exact 1st [U] | The corpus-F16 "trust your CV" anchor comp; log-target + skew discipline. |
| 17 | **Prudential Life Insurance Assessment** (2015) | healthcare/insurance | multiclass ordinal (8) | quadratic weighted kappa | 59,381×128 [U]; 127 vars [V]; test 19,765 [V] | kaggle-api (~26.6MB) | 1st [U]; rich 4th/6th-place writeups with scores (0.67817, 6th) [V] | Ordinal + kappa — new metric for the trainer; insurance underwriting flavor. |
| 18 | **Mercedes-Benz Greener Manufacturing** (2017) | supply-chain (mfg) | regression | R² | 4,209×376 [U] | kaggle-api (tiny) | 1st-place public writeup: none found; 2nd place rhinodaveb documented [V,corpus F9]: "the public LB was effectively useless" | LB-probing + X0-leak corpus case (F9); tiny; tests metric-attackability review. |
| 19 | **Sberbank Russian Housing Market** (2017) | general (housing) | regression | RMSE [U] | 30,471×292 [U] | kaggle-api | 1st [U]; shake-up lore documented (Romero +627 places trusting CV) [V,corpus F16] | Housing regression → regression-tests the KC1 accounting-misroute fix. |
| 20 | **Two Sigma Connect: Rental Listing Inquiries** (2017) | ecommerce (marketplace) | multiclass (3) | multiclass log loss [U] | 49,952×15 [U] | kaggle-api (~55MB) | plantsgo 1st-place writeup + GitHub repo [V]: "My best single model"; 2nd Faron, 3rd Little Boat writeups [V] | Small, JSON→tabular; the most-documented small comp (5+ open writeups). |
| 21 | **Walmart Recruiting: Trip Type Classification** (2015) | ecommerce | multiclass (38) | multiclass log loss [U] | ~647k rows [U] | kaggle-api | CLIST top ≈0.48 [V(S)]; formal writeup [U] | Retail market-basket; multiclass at 647k rows (envelope-plus). |
| 22 | **Santander Value Prediction Challenge** (2018) | banking | regression | RMSLE (labeled "RMSE" by host) [V] | 4,459×4,992 [U] | kaggle-api (~60MB) | Giba & Lukasz Grad 1st-place writeup "#1 Solution: Leak Part" [V]: data-leak exploitation documented; LB top ≈0.52 [V(S)] | Extreme wide (5k cols); the row-order/interpolation leak is a planted-flaw template. |
| 23 | **BNP Paribas Cardif Claims Management** (2015) | accounting (claims) | binary | log loss [U] | 114,326×133 [U] | kaggle-api | 1st [U] | Claims-management binary; anon features; classic-era writeups exist [U]. |
| 24 | **Homesite Quote Conversion** (2015) | banking (insurance) | binary | AUC [U] | ~260k×299 [U] | kaggle-api | 1st [U]; well-known 1st/2nd writeups [U] | Insurance funnel conversion; wide-ish. |
| 25 | **Liberty Mutual Group: Property Inspection Prediction** (2015) | accounting (insurance) | multiclass ordinal [U] | weighted/cost metric [U] | 25,608×34 [U] | kaggle-api | 1st [U] | Ordinal outcome; tiny. |
| 26 | **Shelter Animal Outcomes** (2016) | general | multiclass (5) | multiclass log loss [U] | 26,729×10 [U] | kaggle-api; Austin Open Data is source [V(S)] | No public winner solution found. | Tiny multiclass; good calibration of our class-imbalance screens. |
| 27 | **Restaurant Revenue Prediction** (2015, TFI) | supply-chain | regression | RMSE [U] | 137×43 [U] | kaggle-api (tiny) | No public winner solution found [U] | Extreme small-n regression (137 rows!) — overfitting gauntlet #2. |
| 28 | **Caterpillar Tube Pricing** (2015) | supply-chain | regression | RMSLE [U] | ~30k assemblies + 2.1M component rows [U] | kaggle-api | 1st [U] | Relational pricing (BOM joins) — multi-table aggregation exercise. |
| 29 | **Home Depot Product Search Relevance** (2016) | ecommerce | regression | RMSE [U] | 166,406×5 + text files [U] | kaggle-api | 1st [U] | Search-relevance; tabular subset runnable, text optional. |
| 30 | **PetFinder.my Adoption Prediction** (2019) | general | multiclass ordinal | weighted quad. kappa [V,corpus] | 14,993×24 + images [U] | kaggle-api | **Winner disqualified** (Bestpetting, Jan 2020) — external answer-smuggling [V,corpus F7]: "The code only peeked at the answers ten per cent of the time" (Register 2020) | The canonical leakage/verify case; tabular mode ignores images. |
| 31 | **Don't Overfit!** (2011) | general | binary | AUC [U] | ~20k×202 [U] | kaggle-api | No public winner solution found [U] | Historic overfitting comp; pairs with #8. |
| 32 | **Kobe Bryant Shot Selection** (2016) | general (sports) | binary | log loss [U] | 30,697×25 [U] | kaggle-api; NBA stats public | 1st [U] | Fun small comp; temporal leakage known (test = future games) [U]. |
| 33 | **Telstra Network Disruptions** (2016) | supply-chain (ops) | multiclass | AUC-per-event [U] | ~7.4k events + log tables [U] | kaggle-api | 1st [U] | Tiny multi-table ops comp; event-severity ordering. |
| 34 | **Red Hat Business Value Prediction** (2016) | HR-adjacent (B2B) | binary | AUC [U] | ~15k people × activity tables [U] | kaggle-api | 1st [U] | Multi-table activity joins; "will this prospect convert" — closest Kaggle has to HR-funnel data. |
| 35 | **Flavours of Physics** (2015) | general (science) | binary | custom (KS-checked AUC-like) [U] | ~68k×79 (train) + private-ks eval [U] | kaggle-api; CERN data partially public | 1st [U]; famous for the agreement-metric trap | Physics + hidden-portion eval; tests metric edge cases. |
| 36 | **Spaceship Titanic** (2022) | general | binary | AUC | 8,678×14 [U] | kaggle-api; tiny; mirrors common [U] | Community comp; writeups common [U] | Modern small starter; checks newer-dtype handling. |
| 37–40 | **Playground Series S3 (2023)** ~25 episodes; **S4 (2024)** ~12; **S5 (2025)** ~12; **S6 (2026)** ~12 (S6E2 & S6E11 corpus-verified [V]) | general (all 7 flavors) | mostly binary/multiclass/regression | AUC / log loss / RMSE / MAE / F1 per episode | MB-scale synthetic, ≤1M rows | kaggle-api, tiny; GitHub mirrors of specific episodes exist [U] | Writeups for recent episodes; S6E2 2nd place: "the model that encodes the target within the CV loop... is slightly better" [V,corpus F14] | **~60 ended comps of guaranteed-runnable tabular.** Sample 2-3 per wave; use S6E2/S6E11 first (verified writeups). |

## TIER 3 — SCALE PROBES (full-size, no cutting down — these find the true envelope)

| # | Competition (year) | Domain | Task | Metric | Size (full) | ACCESS | Winner solution & score |
|---|---|---|---|---|---|---|---|
| 41 | **NYC Taxi Trip Duration** (2017) | general (transport) | regression | RMSLE [V] | 1,458,644×11 train [V "over 1.4M"; exact U] (~200MB) | **PROBE-NOW** — CC0 Kaggle dataset mirror `yasserh/nyc-taxi-trip-duration` [V]; TLC source [V] | 1st **0.28976 RMSLE** with OSRM leak (Palma et al.); 1st-no-leak **0.36185** (John Wakefield) [V, queirozf 2017] |
| 42 | **Instacart Market Basket Analysis** (2017) | ecommerce | binary (reorder) | F1 [V] | 3,421,083 orders; 33,819,106 order-product rows; 206,209 users [V]; ~200MB zipped | **PROBE-NOW** — publicly released by Instacart in 2017 ("The Instacart Online Grocery Shopping Dataset 2017") [V]; kaggle-api | 2nd-place winner interview (Onodera, Kaggle blog 2017): "used complex feature engineering, gradient boosted tree models, and special modeling of the F1 metric" [V]; top F1 0.4091449 [V(S)]; 1st place [U] |
| 43 | **Criteo Display Advertising Challenge** (2014) | ecommerce (ad-tech) | binary (CTR) | log loss [V] | ~45M rows × 39 (13 int + 26 cat) [V]; ~11GB raw | **PROBE-NOW-ish** — Criteo AI Lab publishes the dataset (ailab.criteo.com) [V]; current URL rot risk | Winner: **"3 idiots"** [V, Kaggle page]; score [U] |
| 44 | **Home Credit — full 7-table lake** (2018) | banking | binary | AUC | bureau_balance 27,299,925×3; POS_CASH 10,001,358×8; prev_app 1,670,214×37 [V, HF size API] | **PROBE-NOW** — HuggingFace mirror (verified) [V] | Same anchors as #4 [V,corpus F3] |
| 45 | **TalkingData AdTracking Fraud Detection** (2018) | ecommerce (fraud) | binary | AUC [V] | **184,903,890×~7 train (7.54GB)**; test_supplement 57.5M [V] | PROBE-AFTER-CREDS (kaggle-api; mirror [U]) | 1st place flowlight/komaki: "final submission... rank-based weighted average of 7 LightGBMs and 1 NN," public 0.9834 [V(S), zhihu 2018]; corpus F11 writeups [V] |
| 46 | **American Express — Default Prediction** (2022) | banking | binary | M = (norm. Gini + top-4% recall)/2 [V] | 5,531,451×191 (458,913 customers; 13 months); train 16GB, test 32GB [V] | PROBE-AFTER-CREDS | Top **0.80977** [V, two sources]; 2nd-place JuneHomes writeup [V,corpus F19] |
| 47 | **IEEE-CIS Fraud Detection** (2019) | banking | binary | AUC [V] | train_transaction 590,540×394 + train_identity 144,234×41 [U]; ~700MB | PROBE-AFTER-CREDS | Deotte & Yakovlev 1st [V,corpus F5]: "adversarial validation has AUC=1... clients change radically over time"; score [U] |
| 48 | **Grupo Bimbo Inventory Demand** (2016) | supply-chain | regression | RMSE on log demand [U] | **74,180,464×11 train (3.2GB)**; test 6,999,251 [V] | PROBE-AFTER-CREDS | 1st [U] |
| 49 | **Corporación Favorita Grocery Sales Forecasting** (2017-18) | timeseries + supply-chain | TS forecast | NWRMSLE [U name] | train.csv ~125M rows (~5GB zipped) [U]; Oct 19 2017–Jan 15 2018, $30k, 1,671 teams [V] | PROBE-AFTER-CREDS | 1st-place documented (per-day LGBM+NN blend) [V(S)]; name/score [U] |
| 50 | **Zillow Prize: Home Value Prediction** (2017-19) | general (housing) | regression | MAE [V] | R1 train 90,278 [U]; properties tables 2.99M×58 parcels [U]; ~1.6GB | PROBE-AFTER-CREDS | "The winning team beat the Zillow benchmark by about 13 percent." (Zillow blog, 2019) [V]; team name [U] |
| 51 | **Elo Merchant Category Recommendation** (2019) | banking | regression | RMSE [V] | train 201,917 [U]; historical_transactions **29M×14** [V(S)]; new_merchant 2M [V(S)] | PROBE-AFTER-CREDS | 1st-place writeup exists [U]; outlier-target story |
| 52 | **Jane Street Market Prediction** (2021) | timeseries (finance) | binary/other | utility score [V] | **2.4M×138** (130 feats + resp/weights), 500 trading days [V] | PROBE-AFTER-CREDS | 1st-place writeups exist on Kaggle [U] |
| 53 | **Ubiquant Market Prediction** (2022) | timeseries (finance) | regression/other | correlation-based [U] | ~3.5M×304; train.csv 18GB → parquet 5GB [V] | PROBE-AFTER-CREDS | "[1st Place Solution] - Our Betting Strategy" (Kaggle writeup, 2022) [V]; score [U] |
| 54 | **Microsoft Malware Prediction** (2019) | general (security) | binary | AUC [U] | **8,921,483×83 train** (test 7.5M) [V]; 4GB zipped [U] | PROBE-AFTER-CREDS | 2nd-place solution repo (imor-de) [V]; 1st [U] |
| 55 | **Bosch Production Line Performance** (2016) | supply-chain (mfg) | binary | MCC [V] | **1,183,747 items × 3,105 measurements** (train ≈ test), ~5GB multi-file [V rows/measures; GB U]; 1,373 teams [V(S)] | PROBE-AFTER-CREDS | 1st "whzzmt" [U(S), famous single-node solution]; 38th place 0.48726 private [V(S)] |
| 56 | **Expedia Hotel Recommendations** (2016) | ecommerce (travel) | multiclass/ranking | MAP@5 [V] | **37M rows train** (2.5M test) [V] | PROBE-AFTER-CREDS | No public 1st-place writeup found; documented leak: "33% of the test data being able to be predicted" [V, 2016] |
| 57 | **Santander Product Recommendation** (2016) | banking | multilabel ranking | MAP@7 [V] | ~13.6M×48 (17 monthly snapshots) [U]; $30k 1st [V] | PROBE-AFTER-CREDS | "#1 solution" forum writeup exists [V]; LB golds ≈0.030-0.031 [V(S)] |
| 58 | **Acquire Valued Shoppers Challenge** (2014) | ecommerce | binary (repeat purchase) | AUC [U] | transactions.csv **22GB / ~350M rows** [V 22GB; rows U]; trainHistory 160,057 [V] | PROBE-AFTER-CREDS | 1st [U]; 20th-place repo notes "22 GB dataset with one year history" [V] |
| 59 | **Avazu Click-Through Rate Prediction** (2014) | ecommerce (ad-tech) | binary (CTR) | log loss [V(S)] | **~40M rows, 6GB uncompressed** [V] | PROBE-AFTER-CREDS | 1st [U]; covered in Kaggle Winning-Solution Series [V(S)] |

**Probe ladder (deliberate):** 541k (envelope) → 878k (SF, T1) → 1.46M (NYC Taxi) → 3.4M/33.8M (Instacart) → 45M (Criteo) → 74M (Bimbo) → 125M (Favorita) → 185M (TalkingData) → 22GB files (AVS). Each rung documents ingest wall-clock, dtype discipline, trainer failure modes — that IS the envelope deliverable.

## TIER 2 — Time-series competitions (forecast.py path, M5-style)

| # | Competition (year) | Domain | Metric | Size | Access | Winner solution & score |
|---|---|---|---|---|---|---|
| 60 | **Bike Sharing Demand** (2014) | supply-chain-ish (mobility) | RMSLE [V] | 10,886×12 [U; 12 cols V] | kaggle-api; underlying UCI Bike Sharing dataset public [V(S)] | No public winner solution found; "leading predictor models have RMSLE values as low as 0.295" (2014) [V(S)] |
| 61 | **Rossmann Store Sales** (2015) | supply-chain (retail) | RMSPE [V] | 1,017,209×~9 [U]; 1,115 stores [V] | kaggle-api; GitHub mirrors common [U] | 1st Gert Jacobusse [V, Kaggle blog 2015]: "The winning solution consists of over 20 xgboost models"; score [U]; $35k, 3,298 teams [V] |
| 62 | **Recruit Restaurant Visitor Forecasting** (2017-18) | supply-chain (restaurants) | RMSLE [U] | air_visit ~252k rows + joins [U]; tiny | kaggle-api | 1st-place writeup exists [U] |
| 63 | **M5 Forecasting — Accuracy** (2020) | supply-chain (retail) | WRMSSE [V,corpus] | 42,840 series × 1,941 days; long-format ~30M rows [U] | kaggle-api (~200MB) | 1st Yeonjun In [V,corpus F1]: "LGBM(single), objective = tweedie"; "the importance of solid CV"; score [U] |
| 64 | **M5 Forecasting — Uncertainty** (2020) | supply-chain | weighted scaled pinball loss [U name] | same M5 base + hierarchy | kaggle-api | 1st "Everyday Low SPLices" **0.15420** [V, LB page]; Titericz & Semenov per community meta-list [V(S)] |
| 65 | **Wikipedia Web Traffic Forecasting** (2017) | general | SMAPE [V,corpus] | 145k series × 804 columns [V] | kaggle-api (~700MB zipped) | 1st Arturus, open-source solution [V]: "1st place solution" repo; stage-2 public LB all-zeros documented [V,corpus F12] |
| 66 | **ASHRAE Great Energy Predictor III** (2019) | timeseries (energy) | RMSLE [V] | ~20M+ meter rows, 1,448 buildings [U rows]; 3,614 teams, $25k [V] | kaggle-api (~1GB+) | 1st "Isamu & Matt" (Motoki & Yamashita) **1.231 private** [V, writeup Jan 2020 + buds-lab]; documented meter-leak |
| 67 | **Walmart Recruiting: Store Sales Forecasting** (2014) | supply-chain | weighted MAE [U] | ~421k train rows [U] | kaggle-api | 1st-place writeup exists [U] |
| 68 | **Walmart Recruiting II: Sales in Stormy Weather** (2015) | supply-chain | weighted MAE [U] | small [U] | kaggle-api | 1st [U] |
| 69 | **COVID-19 Global Forecasting (Weeks 1-5)** (2020) | healthcare | RMSLE [U] | small; public JHU data | kaggle-api; JHU public mirror | No 1st-place writeup found; discontinued series documented [U] |
| 70 | **Google Cloud & NCAA March Mania bundle** (2018-2019 + 2014-2017 editions) | general (sports) | log loss / pairwise | small Kaggle CSVs | public-source friendly [V(S)] | No single winner narrative; yearly writeups [U] |

## TIER 4 — Data-blocked / modality-blocked (documented for when credentials & rules arrive)

| # | Competition (year) | Domain | Task / metric | Size | Block reason | Winner info |
|---|---|---|---|---|---|---|
| 71 | **GE Flight Quest** (2012-13) | supply-chain (transport) | regression (arrival delay) [U] | proprietary [U] | kaggle-api + long-dead data links [U] | Winner interviews exist on old Kaggle blog [U] |
| 72 | **Allstate Purchase Prediction Challenge** (2014-15) | accounting | multiclass (purchase plans) [U] | ~975k [U] | kaggle-api | 1st-place writeup exists [U] |
| 73 | **Coupon Purchase Prediction** (2013, Recruit) | ecommerce | ranking MAP@10 [U] | ~28M+ rows [U] | kaggle-api | 1st-place writeup exists [U] |
| 74 | **Facebook Recruiting III: Human or Bot** (2014) | general (auction fraud) | binary / multiclass [U] | bids ~6.5M rows [U] | kaggle-api | Winner writeups exist [U] |
| 75 | **Facebook Recruiting IV: Human or Robot** (2014) | general (auction fraud) | binary / multiclass [U] | ~1GB [U] | kaggle-api | Winner writeups exist [U] |
| 76 | **Facebook V: Predicting Check Ins** (2016) | general | multiclass top-3, MAP@3 [U] | **29,118,021×6** [U] | kaggle-api | 1st-place writeup exists [U] |
| 77 | **Outbrain Click Prediction** (2016) | ecommerce (ad-tech) | ranking MAP@12 [U] | **87M+ rows** [U] | kaggle-api | 1st-place writeup exists [U] |
| 78 | **H&M Personalized Fashion Recommendations** (2022) | ecommerce | ranking MAP@12 [U] | 31M+ rows + 105k images [U] | kaggle-api | 1st-place writeup exists [U] |
| 79 | **Avito Demand Prediction** (2018) | ecommerce | regression RMSLE [U] | 1.5M rows + text + images [U] | kaggle-api | 1st-place writeup exists [U] |
| 80 | **Riiid Answered Correctness Prediction** (2020-21) | general (education) | binary, AUC [U] | ~100M+ interaction rows [U] | kaggle-api | 1st-place writeups exist [U] |
| 81 | **LANL Earthquake Prediction** (2018) | general (signal) | regression (time-to-failure) [U] | 4GB acoustic lab signal [U] | kaggle-api; raw-signal modality | Winner writeups exist [U]; segment-FE beyond our trainer |
| 82 | **AXA Driver Telematics** (2015) | general (signal) | other/driver IDs [U] | large [U] | kaggle-api; signal modality | Winner writeups exist [U] |
| 83 | **Two Sigma Financial Modeling Challenge** (2016-17) | timeseries (finance) | other (trojan env) [U] | ~100k rows/market [U] | kaggle-api + code-env gated | Winner documented in comp finals [U] |
| 84 | **Two Sigma: Using News to Predict Market Movements** (2016-17) | timeseries (finance) | other [U] | large news corpus [U] | kaggle-api + code-env gated | Winner documented [U] |
| 85 | **Optiver Realized Volatility Prediction** (2021) | timeseries (finance) | regression RMSQP [U] | ~1.2M book rows (order-book parquet) [U] | kaggle-api; order-book modality | 1st-place writeups exist [U] |
| 86 | **G-Research Crypto Forecasting** (2022) | timeseries (finance) | weighted correlation [U] | tens of millions of rows [U] | kaggle-api | 1st-place writeups exist [U] |
| 87 | **Jane Street Real-Time Market Data Forecasting** (2024-25) | timeseries (finance) | other (utility-like) [U] | 100GB+ parquet lags [U] | kaggle-api; scale + modality | 1st-place writeups exist [U] |
| 88 | **Optiver Trading at the Close** (2023-24) | timeseries (finance) | regression MAE [U] | 5.7M+ rows [U] | kaggle-api | 1st-place writeups exist [U] |
| 89 | **DRW Crypto Market Prediction** (2024-25) | timeseries (finance) | other [U] | large parquet [U] | kaggle-api | 1st-place writeups exist [U] |
| 90 | **Booking.com Multi-Destination Trips** (2022) | ecommerce (travel) | ranking [U] | large session logs [U] | kaggle-api | 1st-place writeup exists [U] |
| 91 | **Adzuna Job Salary Prediction** (2013) | **HR** | regression MAE [U] | ~400k job ads (text-heavy) [U] | kaggle-api; text-heavy (structured subset runnable) | 1st-place writeup exists [U] — the only other true-HR comp |
| 92 | **DSTL / SpaceNet series bundle** (2016-2020) | general (geospatial) | other (segmentation) | multi-GB rasters | kaggle-api; image modality | Winners documented per round [U] |

## Beyond-envelope — documented non-tabular classics (NOT queued; listed for completeness)

| Bundle | Comps included (year) | Why excluded |
|---|---|---|
| **Image bundle** | Diabetic Retinopathy (2015); DSB 2017 (lung CT); RSNA Pneumonia (2018); TGS Salt (2018); Quick Draw (2018); Carvana (2017); Statoil Iceberg (2017); Airbus Ship (2018); Humpback (2019); Severstal (2019); APTOS (2019); Dogs vs. Cats (2013/2017); Digit Recognizer (playground); PANDA (2020); SIIM-ISIC (2020); Cassava (2020); HuBMAP (2021); DSB 2018/2020 | Trainer is tabular-only (logistic/linear/LightGBM); Intel-MobileODt (2016) is the corpus F10 log-loss-oracle comp — cite, don't run |
| **NLP bundle** | Toxic Comments (2018); Quora Insincere (2019); Mercari (2017); CommonLit (2020); Google QUEST (2020); Jigsaw Multilingual (2020/21); Spooky Authors (2016); What's Cooking (2013); BoW-Popcorn (2014); Facebook Recruiting I Keyword (2013); Feedback Prize (2021-22) | Text modality; several have tabular-adjacent cores worth a "notes-only" row later |
| **Games/AI bundle** | DSB 2019; Halite (2017-19); Connect-X (2020); Kore (2021); Lux AI (2021-22); Santa series (2020-24); IceCube (2022); ARC Prize (2024-25); AIMO (2024-25) | Agent-vs-agent sims; not tabular ML |
| **Data Science Bowl 2014/2015** | topics uncertain in our notes | Refuse to document unverified — flagged honestly rather than inventing |

---

## Registry census (honest counting)

- **Individual queued competitions:** 72 named rows (T1-A: 12 · T1-B: 24 · T3: 19 · T2: 11 · T4: 22 — minus 2 done in KC1/KC2) **+ Playground bundles ≈ 61 episodes + NCAA bundle ≈ 6 editions + excluded bundles ≈ 40 comps ≈ 175 ended competitions total.**
- **≥30 Tier-1 comps with accessible data:** T1-A has 12 zero-cred verified; T1-B has 24 one-pull comps; playground adds ~61 MB-scale comps. Caveat honestly stated: T1-B "accessible" = one authenticated pull + internal mirror.
- **Domain coverage:** banking/credit ~15 · accounting/insurance-claims ~7 · ecommerce ~17 · supply-chain ~11 · HR 3 (+ recruiting-themed) · healthcare 4 (thin — see note) · timeseries ~16 · general rest.

**Honest domain-gap note (mirrors KC1's finding):** Kaggle has almost no tabular HR or healthcare comps. The HR harness gets Amazon Employee Access, Adzuna (structured subset), Red Hat, and the Survey comp; healthcare gets HHP, WNV, Prudential-adjacent, COVID. If those four-to-six run clean, further HR/healthcare exercise must come from public datasets (UCI, DE-SynPUF — already covered by real_data/), not from Kaggle. That is a fact about Kaggle, not a gap in the registry.

---

# Strategy note

## Recommended wave structure

| Wave | Duration | Contents | Exit criteria |
|---|---|---|---|
| **Wave 1 — zero-cred classics + first probes** | Weeks 1-2 (12-13 comps) | T1-A: Higgs, Home Credit (app), Amazon Employee, WNV, HHP, Don't Overfit II, Titanic, SF Crime, Otto, Survey + **probes: NYC Taxi (1.46M), Instacart (3.4M/33.8M), Criteo (45M), Home Credit full lake (27M rows)** + Bike Sharing (TS starter) | Envelope documented to ≥45M rows; harness routing matrix across 7 domains; deep-waters measured on ≥8 comps |
| **Wave 2 — classics with creds** | Weeks 3-4 (14-16 comps) | T1-B core: Porto, Santander CTP, Santander CS, Allstate, Prudential, Mercedes, Sberbank, Two Sigma Rental, Walmart Trip, Santander Value, Shelter + **probes: IEEE-CIS (590k), Amex (5.5M), Elo (29M agg)** + 2-3 Playground episodes (S6E2, S6E11 first) | 25+ comps with winner anchors; multiclass + kappa + custom metrics all exercised |
| **Wave 3 — time-series wave** | Weeks 5-7 (10-12 comps) | Rossmann, Recruit, M5, M5-U, Wiki Traffic, ASHRAE, Walmart Sales, Stormy, COVID, Bike Sharing (if not done) + **probe: Favorita (125M)** + NCAA/Playground sampling | forecast.py validated across 10+ TS shapes (daily/weekly/hourly, hierarchy, intermittent) |
| **Wave 4 — deep probes** | Weeks 8-10 (8-10 probes) | TalkingData (185M), Bimbo (74M), Zillow full, Santander PR (13.6M), Jane Street (2.4M), Ubiquant (3.5M), MS Malware (8.9M), Bosch (1.18M×3,105), Expedia (37M), AVS (22GB) | True-envelope report: where ingest/trainer break, quantified |
| **Wave 5 — Tier-4 backlog** | opportunistic | Tier-4 rows as credentials/rules/data modality permit | Each unblocked comp re-enters its proper tier |

## Estimated per-comp effort (calibrated on KC1/KC2 actuals)

- **Tier-1 small comp (≤600k rows):** 0.5-1 day — research/anchors 1-3h, ingest+harness+split+train 1-4h wall-clock (trainer ran 87-90s at 150k rows; expect ≤15min at 600k), scoring + deep-waters + report 1-2h. Throughput: 3-5 comps/week sustained.
- **Tier-2 TS comp:** 1-2 days (CV-plan setup, lags, calendar features; forecast path exists so mostly config).
- **Tier-3 probe:** 2-5 days each — dominated by ingest engineering (chunked CSV→lake, dtype discipline, disk), not modeling; **failures are the deliverable** (document wall-clock, peak memory, trainer refusals — this is the envelope study).
- **Tier-4 documentation-only:** ~0.5h each (already done in this registry).

## Top-10 first-wave picks (KC1/KC2 already banked)

1. **Higgs Boson (2014)** — zero-cred CERN data, verified winner (AMS 3.80581), custom metric tests our scorer plumbing, 250k rows inside envelope.
2. **Home Credit Default Risk (2018)** — HF mirror verified, banking home turf, corpus winner anchors; doubles as full-lake probe.
3. **Porto Seguro (2017)** — envelope boundary (595k vs 541k demonstrated), Jahrer's 0.2965 anchor, the -1-sentinel classic.
4. **Santander Customer Transaction Prediction (2019)** — 200k×202, corpus-verified winner; the fake-row/uniqueness screens (F2) meet their ground truth.
5. **NYC Taxi Trip Duration (2017)** — first scale probe (1.46M), CC0 mirror, and a built-in honesty experiment: leak (0.28976) vs no-leak (0.36185) winner anchors.
6. **Santander Customer Satisfaction (2016)** — 76k×371 wide anonymous banking; winner writeup quoted; cheap and classic. [KC3 running now]
7. **Amazon Employee Access (2013-14)** — the HR harness finally gets a home comp; verified winner 0.92360; 20-minute run.
8. **Otto Group (2015)** — first multiclass-logloss comp; tiny; winner writeup fully public; benchmark for our probability calibration.
9. **Bike Sharing Demand (2014)** — first forecast.py comp, RMSLE, tiny, UCI-linked mirror; fail-fast for the TS path before Rossmann/M5.
10. **Heritage Health Prize (2011-13)** — healthcare multi-table claims, GitHub mirror, RMSLE, and the campaign's founding honesty story: nobody won the $3M.

**Reserves:** Allstate, WNV, Don't Overfit II, Criteo (45M probe — run in week 2 of Wave 1 if ingest tooling holds at 1.46M).

**Protocol reminder for every entry:** the KC1/KC2 four-phase run — (1) winner research with [V]/[U] tags, (2) acquisition verification (row/col counts, byte sizes, hashes), (3) full end-to-end tool run with honest-miss logging, (4) deep-waters: `depth = (our_score − best_documented) / (naive − best_documented)` — with two-tier public/private scoring, holdout-ledger discipline, and one-submission budget per comp (the Baidu rule).
