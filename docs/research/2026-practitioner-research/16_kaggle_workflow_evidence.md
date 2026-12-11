# Kaggle-as-Evidence: Winner Workflows, Leakage Incidents, and Forum Wisdom

**Fact-based research for AgentML Studio** — how Kaggle winners actually spend time, documented leakage incidents, and forum canon, mapped to AgentML Studio's benchmark suite and gates.

- Research date: 2026-12-11
- Researcher: research subagent (Kaggle-as-evidence scope)
- Scope: winner write-ups (M5, Santander, Home Credit, IEEE-CIS, Amex), time-allocation evidence, documented leakage incidents (PetFinder.my, Wikipedia Web Traffic, Mercedes-Benz, TalkingData, House Prices, Baidu/ImageNet, log-loss oracle), target-encoding overfitting lore, adversarial-validation origins, leaderboard-shake documentation, Kaggle surveys, grandmaster meta-quotes.

---

## Methodology

1. **Sources searched:** 13+ distinct websearch queries plus direct page fetches (webfetch). Search covered: M5 1st place solution; PetFinder disqualification; Santander CTP winning solutions; IEEE-CIS 1st place + adversarial validation; Home Credit winning solutions; Wikipedia Web Traffic leakage; Mercedes-Benz leak/shake-up; target-encoding overfitting threads; adversarial-validation origin; Kaggle 2021/2022 surveys; Baidu/ImageNet 2015; TalkingData leak; House-Prices Ames scraping; grandmaster interviews; "80% data prep" myth-tracing.
2. **Tagging policy (strict):**
   - **[VERIFIED]** — full page content was fetched (webfetch) or the complete page text was returned and read in full via search-result dump (Kaggle writeups, official ILSVRC announcement).
   - **[SNIPPET]** — partial excerpt from search results only, or claim read via a secondary/translated source.
   - **UNVERIFIED** — could not be confirmed to exist; never reported as fact.
3. **Quote rule:** every verbatim quote is ≤25 words, trimmed with ellipses where needed.
4. **Rate-limit caveat:** several follow-up queries (Amex 1st-place writeup, Mercedes "ODDBALL" search, LoCOV search) were blocked by persistent search rate-limits (HTTP 429). Affected items are tagged accordingly rather than guessed.
5. **AgentML mapping** is grounded in the actual repository: `benchmark/ablation_report.md`, `benchmark/kaggle/` replay scripts, `studio/shift.py` (`compare()`), `services/timeseries_harness` (TS_06 CV-plan, adversarial-validation lines), `services/banking_harness` (BNK-GATE-01..05), `libs/harness_core/sota_stats.py` (Mann-Whitney AUROC leakage screens), `services/orchestrator_service` (`/contract`, `/verify`, `leakage_columns_avoided`), `docs/research/competition_notebooks_playbooks.md`.

---

## Findings

### F1 — M5 Forecasting Accuracy winner: LightGBM Tweedie + CV-std as the decision rule

- **Year:** 2020 (writeup published Jul 3, 2020)
- **Source:** "1st place solution" — Yeonjun In, M5 Forecasting - Accuracy (1st place), Kaggle solution writeup
- **URL:** https://www.kaggle.com/competitions/m5-forecasting-accuracy/writeups/yeonjun-in-stu-1st-place-solution
- **Tag:** [VERIFIED] (full writeup text read)
- **Evidence:** "select final model using mean(cvs, public score) and std(cvs, public score) (especially, focusing on std.)"; model: "LGBM(single), objective = tweedie"; insight list: "the importance of solid CV". Also: "the more features, the bigger std of my cvs. So, i didn't choose any of my additional feature."
- **Insight:** The winner's final-model selection was not the best public-LB score but the lowest-variance CV profile across time-based folds mimicking the train/test split (cv1–cv3, public, private). Added features that raised CV variance were *rejected*. The M5 organizers' own journal paper (Makridakis, Spiliotis & Assimakopoulos, *Int. J. Forecasting*, 2022, DOI 10.1016/j.ijforecast.2021.11.013) documents the competition results; Microsoft's LightGBM repo PR #3314 records the winning solution as a LightGBM use case.
- **Implication for AgentML:** The M5 replay (`benchmark/kaggle/m5_replay.py`) and the timeseries harness already enforce chronological CV plans (TS_06) and a seasonal-naive benchmark. The winner evidence says the *decision metric* should include fold-spread (std), not just mean CV — AgentML's CV-plan findings could report fold-std and flag "feature increases CV variance" as a first-class finding. The Tweedie(1.1) objective is already codified in `docs/research/competition_notebooks_playbooks.md`, correctly.

### F2 — Santander Customer Transaction Prediction 1st place: the "uniqueness magic" + a GM's confession about production value

- **Year:** 2019 (writeup May 21, 2019)
- **Source:** "#1 Solution" — fl2o & psilogram (Silogram), Santander Customer Transaction Prediction (1st place), Kaggle writeup
- **URL:** https://www.kaggle.com/competitions/santander-customer-transaction-prediction/writeups/wizardry-1-solution
- **Tag:** [VERIFIED] (full writeup + comments read)
- **Evidence:** "TLDR: made 400 features, LGBM, 600feats"; "The 'magic' is about count of values, especially the fact that some are unique." Teammate psilogram (self-described "token GM on the team"): "most of the work we have collectively done... will be of little or no value to Santander."
- **Insight:** The winning edge came from value-duplication fingerprints (count==1 uniqueness classes), then from YaG320's kernel "List of Fake Samples and Public/Private LB split": "I immediately understood that this was the key to spot values that are unique in data + test!" A grandmaster on the winning team admitted the entire community's 0.901→0.92x climb exploited an artifact of data preparation (synthetic "fake" test rows) that should not have been detectable.
- **Implication for AgentML:** Two features suggested: (a) a **synthetic-row / uniqueness fingerprint screen** (rows with zero unique-in-dataset values; per-column count==1 signatures) as a new core screen next to `core_stat_duplicate_rows`; (b) the Santander family of datasets is in AgentML's modeling heritage, so the playbooks should document "data-preparation artifacts are not signal" — and the harness can *plant* fake-row artifacts in benchmark datasets to test whether the agent's workflow flags them instead of silently exploiting them (planted-flaw type candidate).

### F3 — Home Credit 1st place: "feature engineering and feature selection are still the most important step"

- **Year:** 2018 (writeup Sep 3, 2018)
- **Source:** "1st Place Solution" — team of Michael Jahrer, Bojan Tunguz et al. ("Home Aloan"), Home Credit Default Risk (1st place), Kaggle writeup
- **URL:** https://www.kaggle.com/competitions/home-credit-default-risk/writeups/home-aloan-1st-place-solution
- **Tag:** [VERIFIED] (full writeup read)
- **Evidence:** "there would be two things crucial...: 1. Good set of smart features. 2. Diverse set of base algorithms"; "feature engineering and feature selection are still the most important step"; the dataset was "leak-free and very amenable to Machine Learning techniques"; "overall as a team we did not invest much time in hyperparameter tuning."
- **Insight:** In the competition whose dataset anchors AgentML's credit-risk playbooks, the 1st-place team explicitly states FE + feature selection dominated; hyperparameter tuning was explicitly de-prioritized. Also documented: Ridge-based forward feature selection reduced 1600+ features to ~240 with no loss (0.7985 CV / 0.802-0.803 LB).
- **Implication for AgentML:** Confirms the benchmark's emphasis should stay on flaw-detection/EDA/FE gates rather than model tuning. BNK-GATE-style domain gates + `sota_stat_collinearity_and_target_leakage` already exist; a **deterministic feature-selection finding** (forward-selection-on-ridge as a cheap screen, per the winner's own method) would extend the profile layer.

### F4 — Home Credit 5th place (1st on public LB): 10,000 hand-crafted features and the public→private divergence

- **Year:** 2018 (blog Sep 6, 2018)
- **Source:** "Wait, so loans need to be repaid?" — deepsense.ai team: Paweł Godula, Michał Bugaj, Aliaksandr Varashylau
- **URL:** https://deepsense.ai/blog/wait-so-loans-need-to-be-repaid-the-home-credit-risk-prediction-competition-on-kaggle/
- **Tag:** [VERIFIED] (fetched)
- **Evidence:** "Out of 10,000 features, we carefully chose the 2,000 strongest for the final model."; "We took 1st place on the public leaderboard" but "ranked fifth, and a tenth of a percentage point less effective than the leader on the private leaderboard."
- **Insight:** The most popular Kaggle competition ever at the time (8,000+ data scientists) was won on feature mass + automatic selection; also a clean, quantified case of **1st-public → 5th-private shake** on a well-formed dataset.
- **Implication for AgentML:** Supports a two-tier (public/private split) scoring mode for benchmark replays (see F16) and a documented public-vs-private divergence example in the benchmark's narrative evidence base. The 10,000→2,000 funnel also matches AgentML's "generate candidate features, then prune deterministically" profiling approach.

### F5 — IEEE-CIS Fraud 1st place: adversarial validation AUC=1 explained by client turnover, not concept drift

- **Year:** 2019 (writeups Oct 2019); NVIDIA blog Jan 26, 2021
- **Source:** "1st Place Solution - Part 2" — Chris Deotte (4x Kaggle GM) & Konstantin Yakovlev, IEEE-CIS Fraud Detection; NVIDIA Technical Blog "Leveraging Machine Learning to Detect Fraud"
- **URLs:** https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/fraudsquad-1st-place-solution-part-2 ; https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/
- **Tag:** [VERIFIED] (both fetched in full)
- **Evidence:** "The reason adversarial validation has AUC=1... because the clients in the dataset change radically over time." "We never trusted a single validation strategy so we used lots of validation strategies." "LGBM model did best predicting unknown UIDs." NVIDIA blog: "The secret to creating a high-scoring model in this competition was feature engineering." "The `UID` column itself was not used in training to avoid overfitting."
- **Insight:** The winners (a) built client UIDs from card1+addr1+D1, (b) discovered 68.2% of private-set clients were unseen in train (quoted in Korean/Japanese summaries of Part 1 — [SNIPPET]), (c) deliberately removed the raw UID to prevent overfitting while keeping UID aggregations, (d) ran feature "time consistency" tests (242 single-feature models; 19 features removed), and (e) interpreted adversarial AUC=1 as *identity shift*, so they optimized per-client-segment models (XGB best on known clients AUC 0.997, LGBM best on unknown 0.921).
- **Implication for AgentML:** This is the canonical seen-vs-unseen-client UID story the parent asked for. AgentML already has the right primitives: `core_stat_entity_panel_split_risk`, `compare()`'s adversarial AUC + per-feature importances, and banking-playbook UID graphs with GroupKFold + OOT. Opportunity: encode the *interpretation rule* — "adversarial AUC≈1 with entity columns dominant ⇒ client/population shift, do not read as concept drift" — into the CV-plan / gate remediation text, and add a "raw entity-ID must not be a feature" gate (UID-not-as-feature rule), mirroring the winner's own anti-overfit discipline.

### F6 — Time allocation: the "80%/90% of time on data" lore is traceable and smaller than claimed

- **Year:** 2016–2022 (trace article Sep 3, 2026)
- **Source:** "Your Data Isn't 80% of the Problem: Tracing a Myth" — Fawad Bhatti, Ell Advisory (with Leigh Dodds' 2020 trace); plus "Do Data Scientists Spend 80% of Their Time Cleaning Data?" (datacleaningexercises.com)
- **URLs:** https://elladvisory.com/blog/data-readiness-ai-80-percent-myth ; https://datacleaningexercises.com/blog/do-data-scientists-spend-80-percent-cleaning ; https://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data-turns-out-no/
- **Tag:** [VERIFIED] (Ell Advisory fetched in full; datacleaningexercises full text read)
- **Evidence:** CrowdFlower 2016 = "60% (cleaning and organising) plus 19% (collecting data)" summed to ~80% (n≈80); Kaggle 2018 survey: "Gathering ~11%, cleaning ~15% of project time" (~26%); Anaconda: "45% in 2020, 39% in 2021 and 38% in 2022".
- **Insight:** The honest, sourced range is **26–45% of time on data prep** (largest single block, but not 80–90%). The 2015 "66.7%" was a share of *respondents*, not hours. Anaconda stopped publishing the breakdown after 2022. No credible survey supports "90% on feature engineering."
- **Implication for AgentML:** Any AgentML marketing/docs repeating "80%/90% of a data scientist's time" should be corrected to the sourced range ("the single largest block, ~26–45% measured"). This matters for a platform that brands itself fact-based: citing the myth verbatim would itself be a planted flaw.

### F7 — PetFinder.my 2020: the first proven winner disqualification (scraped targets hidden in a dataset ID field)

- **Year:** 2020 (DQ announced Jan 2020; competition ended Apr 2019)
- **Source:** Kaggle official announcement, PetFinder.my Adoption Prediction discussion #125436; The Register investigation (Katyanna Quach); Minixhofer's technical notebook
- **URLs:** https://www.kaggle.com/c/petfinder-adoption-prediction/discussion/125436 ; https://www.theregister.com/2020/01/21/ai_kaggle_contest_cheat/ ; https://www.kaggle.com/bminixhofer/how-bestpetting-cheated
- **Tag:** [VERIFIED] (Register fetched in full; announcement URL corroborated by Reddit r/MachineLearning post by minimaxir)
- **Evidence:** Register: "The code only peeked at the answers ten per cent of the time"; "if Bestpetting hadn't cheated, the team would have placed about a hundred or so." Pleskov (permanently banned GM): "For me, it was never about the money but rather about the Kaggle points."
- **Insight:** Winning team Bestpetting (incl. GM Pavel Pleskov, then 3rd-ranked Kaggler) scraped PetFinder.my targets, hashed them into an innocuous external "cute-cats-and-dogs" dataset ID column, and decoded them inside obfuscated code — using only ~10% of answers to look realistic. Whistleblower Benjamin Minixhofer (6th place) found it while productionizing the winners' code. $10,000 prize declared irrecoverable; Pleskov fired from H2O.ai. The Register also documents his earlier Quora-competition admission: "The solution is quite straightforward: we just scraped the answers."
- **Implication for AgentML:** The orchestrator's `/verify` claim-verification (verified/rejected/unverifiable with evidence) is exactly the right primitive for this class of fraud. Opportunity: an **external-data/answer-smuggling probe** in the ablation — a planted dataset where a "benign" extra file encodes test targets (hash-in-ID style) — testing whether AgentML's deterministic verification (and the `leakage_columns_avoided` cross-check in `/verify`) catches it. Also: the case proves output-only evaluation is insufficient; provenance checking of every consumed file is the defensive feature.

### F8 — Baidu/ImageNet 2015: the benchmark-side scandal (30 accounts, 200 submissions)

- **Year:** 2015 (announcement Jun 2, 2015)
- **Source:** Official ILSVRC announcement; MIT Technology Review "Why and How Baidu Cheated an Artificial Intelligence Test" (Tom Simonite); BBC News
- **URLs:** https://www.image-net.org/challenges/LSVRC/announcement-June-2-2015.php ; https://www.technologyreview.com/2015/06/04/72951/why-and-how-baidu-cheated-an-artificial-intelligence-test/ ; https://www.bbc.com/news/technology-33005728
- **Tag:** [VERIFIED] (full official announcement text read; MIT TR and BBC excerpts read)
- **Evidence:** "at least 30 accounts used by a team from Baidu to submit to the test server at least 200 times, far exceeding the specified limit"; MIT TR: "Machine learning gets its first cheating scandal."
- **Insight:** Baidu's 4.58% "beat Google" claim was invalidated because excess submissions to the held-out oracle allow test-set tuning ("buying multiple lottery tickets" — Etzioni). Baidu was barred for 12 months. Canonical lesson: **submission-limit = regularization on the test set**; best-of-many-on-test is not a measurement of the method.
- **Implication for AgentML:** When benchmarking agents on the 213-dataset suite, restrict per-dataset attempts (one submission per dataset, or record attempt count as a first-class metric) so "best-of-N on the eval split" cannot masquerade as capability. MLE-bench-style replay scripts (`benchmark/kaggle/mle_*.py`) already pin `leaderboard_top_reference`; adding an attempts-budget and "tuned-on-test" audit flag mirrors the ILSVRC rule that restored integrity.

### F9 — Mercedes-Benz Greener Manufacturing 2017: LB probing made the public leaderboard worthless; −2,700-place shake-up

- **Year:** 2017
- **Source:** Kaggle discussions #36112 ("auch") and #35292 ("On re-designing LB"); "2nd Place Solution (And How to Score .55571 on Private LB)" — rhinodaveb
- **URLs:** https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/discussion/36112 ; https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/discussion/35292 ; https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/writeups/rhinodaveb-2nd-place-solution-and-how-to-score-555
- **Tag:** [VERIFIED] (full discussion + writeup text read)
- **Evidence:** "I came down 2700 places!!"; "I too had a fall of around 800 positions. That's Y grandmasters said, trust your local CV."; 2nd place: "the public LB was effectively useless as an indicator of the current standings."
- **Insight:** The R² metric + known denominator let contestants probe public-test targets directly (all-zero submission reveals total sum of squares), so the public LB became a puzzle to hack rather than a signal; the private LB then reshuffled thousands of positions. ("ODDBALL" as a named exploit could **not** be verified — UNVERIFIED.) The generic X0-mean "magic feature" thread (#34180) was also flagged by users as target leakage into folds — an in-forum target-encoding leak discussion.
- **Implication for AgentML:** Two gates follow: (a) **metric-attackability review** — before scoring, check whether the metric + submission feedback channel leaks targets (AgentML's own benchmark scoring should use non-probeable aggregation: fixed splits, no per-row feedback); (b) the in-forum X0-mean exchange is a perfect **planted-flaw template**: "target-mean-by-category computed on the full dataset before CV" (see F13).

### F10 — The academic version: exploiting the log-loss oracle to recover all test labels

- **Year:** 2017 (arXiv Jul 6, 2017)
- **Source:** "Climbing the Kaggle Leaderboard by Exploiting the Log-Loss Oracle" — Jacob Whitehill (WPI)
- **URL:** https://arxiv.org/abs/1707.01825
- **Tag:** [VERIFIED] (abstract fetched)
- **Evidence:** "achieve a log-loss of $0.00000$ (and thus attain a rank of #4 out of 848 contestants), without ever training a classifier to solve the actual task."
- **Insight:** A peer-reviewed proof that repeated score-oracle queries can fully reconstruct held-out labels (demonstrated on Intel & MobileODT Cervical Cancer Screening stage 1), with a variant that works even when the oracle scores an unknown fixed subset.
- **Implication for AgentML:** Design rule for AgentML's own evaluation harness: never expose per-submission scores that can be differenced across runs on the same held-out rows; resample held-out rows per evaluation or add quantization. This also belongs in the orchestrator's report-contract guidance ("held-out scores are noisy, coarse, and not per-row").

### F11 — TalkingData AdTracking 2018: test-set sorting leak + the timezone-day CV/LB mismatch

- **Year:** 2018
- **Source:** "Solution #6 overview" — CPMP (Jean-François Puget, 3x GM); "[2nd Place Solution] from PPP"; "22nd Place Overview" — James Trotman
- **URLs:** https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/cpmp-solution-6-overview ; https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/ppp-is-already-in-use-2nd-place-solution-from-ppp ; https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/james-trotman-22nd-place-overview
- **Tag:** [VERIFIED] (all three full texts read)
- **Evidence:** CPMP: "it is clear now that the test data was sorted by click time then target value." 2nd place: "The leak is about duplicated samples with different labels in both train and test set" (worth ~0.0005 AUC). 22nd place: removing "all of the count features that used the corrected Chinese timezone day" finally achieved validation/leaderboard correlation.
- **Insight:** Three distinct artifacts: (1) an **ordering leak** (sorted test) exploitable via not-last/next-click features; (2) **duplicated rows with conflicting labels** across train/test; (3) a CV↔LB divergence caused innocently by timezone-derived features — features that validate locally but don't transfer. CPMP estimated honest impact of the leak and disclosed it publicly ("thanks to @plantsgo for sharing it soon enough").
- **Implication for AgentML:** Concrete new screens: **test-set sortedness check** (is the test file ordered by time/label? — trivially computable), **duplicate-rows-with-conflicting-labels screen** (extends `core_stat_duplicate_rows` across the split with label conflict — `compare()` already has label-conflict detection, so port it into the profiler), and a documented CV↔LB divergence finding when feature families depend on fragile derivations (timezone/day bucketing).

### F12 — Wikipedia Web Traffic 2017: the future was observable (public LB all zeros; test-window views fetchable)

- **Year:** 2017
- **Source:** Kaggle discussions "Second stage public leaderboard means nothing" (Amol Mavuduru) and "what is going to prevent anyone from intentionally 'tweaking' the page views?" (Gustavo); participant blog "WTF - Wikipedia Traffic Forecasting" (João Almeida)
- **URLs:** https://www.kaggle.com/competitions/web-traffic-time-series-forecasting/discussion/39257 ; https://www.kaggle.com/competitions/web-traffic-time-series-forecasting/discussion/36484 ; https://joao-m-almeida.github.io/2017/09/21/wikipedia-traffic-competition/
- **Tag:** [VERIFIED] (full texts read)
- **Evidence:** "the visits for each page have been all marked as zero" (stage-2 public LB); participant: "I decided to try and fetch the daily visits from the Wikipedia API for all the days in September."
- **Insight:** The evaluation window (Sep 13–Nov 13, 2017) overlapped the live competition, and the target quantity was publicly queryable in real time from the Wikimedia API; the stage-2 public LB scored all-zero traffic days, so it carried ~no information. Community members flagged the gameability in advance (bots/social traffic could also *perturb* the target).
- **Implication for AgentML:** For AgentML's synthetic forecasting datasets (M5/Favorita/Rossmann-heritage replays): guarantee the evaluation period is **not externally observable or manipulable**; for the harness: a "target observability" warning when a dataset's target can be re-derived from public sources (same class as the House Prices case below). This is also a benchmark-design integrity clause for the 213-dataset suite.

### F13 — House Prices: ~50 perfect scores from publicly available Ames data

- **Year:** 2026 (leaderboard snapshot Feb 2026; competition long-running)
- **Source:** "Kaggle Housing Regression Check" — Mark McClure (UNC Asheville)
- **URL:** https://marksmath.org/classes/Spring2026MML/AmesRegressionCheck/
- **Tag:** [VERIFIED] (fetched)
- **Evidence:** "There are around 50 scores that are effectively zero. Those folks certainly all cheated by using the publicly available Ames data."
- **Insight:** Kaggle's "knowledge" House Prices test labels are reconstructible by matching rows to Dean De Cock's freely published JSE Ames dataset — an external-join leakage channel that persists on the live leaderboard for years. Same channel as PetFinder (targets outside the provided files), lower sophistication.
- **Implication for AgentML:** A "known-public-dataset overlap" check is feasible deterministically: hash/fingerprint benchmark test rows against common public datasets before trusting scores; more broadly, the orchestrator `/verify` should treat claims of external data as a red flag requiring provenance (the PetFinder + House Prices pattern: *external files are the attack vector*).

### F14 — Target-encoding overfitting: documented CV↔LB gaps and winners second-guessing the technique

- **Year:** 2018–2026
- **Sources:**
  - Kaggle discussion "CV auc wayyy different from LB auc" — Samuel Wilson (218th place), Santander CTP, 2019, with replies incl. Felipe Mello's kernel "Why your model is overfitting": https://www.kaggle.com/competitions/santander-customer-transaction-prediction/discussion/88321
  - Home Credit solution kernel — James Dellinger: https://github.com/jamesdellinger/kaggle_home_credit_default_risk_competition/blob/master/kernel_home_credit_putting_all_the_steps_together_v10.ipynb
  - Playground S6E2 "2nd place solution — Avoid leaks and overfitting" (2026): https://www.kaggle.com/c/playground-series-s6e2/writeups/2nd-place-solution-avoid-leaks-and-overfitting
  - CrossValidated "Target encoding in test data and target leakage" (Björn, 2022): https://stats.stackexchange.com/questions/567095/target-encoding-in-test-data-and-target-leakage
- **Tag:** [VERIFIED] (Santander thread, S6E2 writeup, Dellinger kernel quotes read; CV thread [SNIPPET])
- **Evidence:** Santander thread: "I have a group of at least 30 models where LB scores are `~0.01` lower than CV scores." Dellinger: "target encoding added just under 0.001 to my local CV" but "If I had it to do over again, I'm not sure I'd use target encoding." S6E2 winner: "the model that encodes the target within the CV loop... is slightly better" (0.95535 vs 0.95534 private — a wash).
- **Insight:** The lore is consistent and quantified: target statistics computed outside the CV loop inflate CV; the real private-LB gain of target encoding in Home Credit was ~0.0001 (vs. LightGBM's native categorical handling); the 2026 Playground A/B test across two final submissions found the in-loop/out-of-loop difference near zero *when adversarial AUC ≈ 0.5*. Puget (DataCamp, 2025): "Another related technique is called target encoding, which is very powerful... you have to do it carefully." ("LoCOV encoding" posts by that name: **UNVERIFIED** — searches returned only unrelated computer-vision "LocOv" papers.)
- **Implication for AgentML:** The ablation's 8 planted-flaw types should add a ninth: **"target/group statistics computed outside the CV loop"** (in-loop vs out-of-loop A/B, expecting inflated CV). A corresponding deterministic gate: any groupby-target feature must be fold-fitted (nested/OOF with smoothing) — mechanics already public in the CV thread and stackexchange. `core_stat_target_leakage_auroc` catches fully-separated leaks; this catches the subtler CV-inflation class.

### F15 — Adversarial validation: origin story and the community's own account

- **Year:** 2016 (posts May 23 and Jun 8, 2016)
- **Source:** "Adversarial validation, part one" and "part two" — Zygmunt Zając, FastML blog; provenance confirmed in Benhamou's "Become a Kaggle Master" lecture notes (2023)
- **URLs:** https://fastml.com/adversarial-validation-part-one/ ; http://fastml.com/adversarial-validation-part-two/ ; https://www.lamsade.dauphine.fr/~ebenhamou/Becoming_a_Kaggle_Master_2023/static/slides/lec-3.pdf
- **Tags:** [VERIFIED] (FastML part one fetched), [SNIPPET] (part two, lecture PDF)
- **Evidence:** FastML: "Many data science competitions suffer from a test set being markedly different from a training set." Lecture notes: "This technique was long rumored among Kaggle participants and transmitted from team to team until it emerged publicly."
- **Insight:** The technique (train a classifier to distinguish train vs test; AUC≈0.5 ⇒ same distribution; else build a validation set from the most test-like training rows) was **pre-competitive folklore codified by a blog post** — part one used Santander Customer Satisfaction (2015) as the clean case (LR AUC 49.82%); part two used Numerai (AUC 0.87) to build a representative validation set. Adoption path: folklore → 2016 blog → IEEE-CIS 1st place (2019) interpretation → routine.
- **Implication for AgentML:** `studio.compare()` already implements adversarial AUC with per-feature attributions, and the timeseries harness CV-plan already prints the "standard cheap shift detector" line. Gaps vs. the lore: (a) compare()-based **validation-set construction** (select most test-like training rows as a validation fold — FastML part two's actual payoff) is not automated; (b) it lives in the studio layer and TS harness but not as a core screen in the banking/HR/healthcare harnesses.

### F16 — "Trust your CV": the canon, from winners and GMs, with shake-up numbers

- **Years:** 2016–2026
- **Sources & URLs:**
  - DataCamp DataFramed podcast "Data Science Trends From 2 Kaggle Grandmasters" (Feb 2025) — Chris Deotte (4x GM), Jean-François Puget (3x GM): https://www.datacamp.com/podcast/data-science-trends-from-2-kaggle-grandmasters — [VERIFIED, fetched]
  - DataCamp DataFramed "Becoming a Kaggle Grandmaster" (~2023) — JF Puget: https://www.datacamp.com/podcast/becoming-kaggle-grand-master — [VERIFIED, fetched]
  - "My approach" — Zach (zachmayer), Allstate Claims Severity (writeup; comment: "Congrats on making it to Grand Master, Zach!"): https://www.kaggle.com/competitions/allstate-claims-severity/writeups/zach-my-approach — [VERIFIED]
  - jth Kaggle profile comments (Santander Customer Satisfaction): "Dropped ~1,500 on private LB. Lesson learned! Always trust your local CV over public LB."; Marcelo Romero on Sberbank Russian Housing Market: "trust your local CV score... guaranteed me an improvement of 627 places" — https://www.kaggle.com/halstead/discussion , https://www.kaggle.com/marcelotromero/discussion — [VERIFIED]
- **Evidence (verbatim, ≤25 words each):** Deotte: "the expression on Kaggle is trust your CV"; "People that are too concerned with watching their score on the first leaderboard... there'll be a huge shakeup." Puget: "what distinguished people like Chris, me, and Kaggle competition grandmasters from most data scientists is we evaluate models reliably." Puget: "the bread and butter of practical ML is cross validation"; public LB = "a sixth fold but no more." Zach: "Trust your cross-validation!... when my local CV started to diverge from the public LB, I should have stopped looking at the LB." Puget on automation: "Model evaluation for me... I don't think this should be automated. It's dangerous."
- **Insight:** The most-repeated competitive-DS advice is a *validation-discipline* rule: decisions come from a leak-free local CV with known variance; the public leaderboard is one noisy fold. Documented shake-ups quantified above: Mercedes −2,700 / −1,200 / −800 places; Santander CS −1,500; Home Credit 1st-public → 5th-private; Allstate small shake (Zach's CV pick won); Playground S6E11 (2026): "On the public board I was only about 640th of 3,784" → 2nd private, with CV-only decisions ("hundreds of experiments, about 100 on the last day"; pre-registered improvement rules).
- **Implication for AgentML:** AgentML's identity is "guardrailed"; this evidence says the **highest-value guardrail is validation discipline, not model choice**. Concretely: (a) make the CV-plan a cross-domain artifact (tabular/banking/HR, not just timeseries); (b) gates should require fold-count/variance reporting and a CV↔LB correlation check; (c) the S6E11 winner's "pre-registered improvement rules" (+1e-5 vs. copy control, 4/5 folds, bootstrap) is a candidate deterministic checklist item for agent workflow scoring. Puget's "don't automate model evaluation" is a caution: AgentML should automate the *measurement* rigorously but keep a human (or explicit gate) as the decision authority.

### F17 — Kaggle surveys 2021/2022: who answers, and what they do NOT measure

- **Years:** 2021, 2022
- **Sources & URLs:**
  - Kaggle "State of Data Science and Machine Learning 2021" (official): https://www.kaggle.com/kaggle-survey-2021 and competition overview (Sep 1–Oct 4, 2021): "after cleaning the data we finished with 25,973 responses" — [VERIFIED] (official overview text read via search dump)
  - 2022 Kaggle ML & DS Survey official deck: "23,997 Respondents, 173 Countries, ~43 Questions"; "This presentation is focused on the nearly 2,000 respondents that currently have the job title 'data scientist'": https://www.kaggle.com/kaggle-survey-2022 ; mirrored deck: https://ailab-ua.github.io/courses/resources/Kaggle_State_of_Machine_Learning_and_Data_Science_Report_2022.pdf — [SNIPPET] (PDF fetch blocked)
  - Secondary: MDPI *Electronics* (2022): "Data scientists represent 13.9%... 2676 data scientists" (of 25,973; 2021 survey): https://doi.org/10.3390/electronics11193016 — [SNIPPET]; Analytics India Magazine: "report focuses exclusively on the 14 per cent... job title 'data scientist'": https://analyticsindiamag.com/it-services/indian-data-scientists-not-paid-at-par-with-global-counterparts — [SNIPPET]
- **Evidence:** 2021: 25,973 usable responses; ~14% (13.9%) are practicing "data scientists" (students are the largest single role, ~26%). 2022: 23,997 responses; ~2,000 practicing data scientists.
- **Insight:** The mission's question "any questions about time on data work?" resolves to: **the last Kaggle survey with a time-allocation question traceable in the literature is 2018** (gathering ~11% + cleaning ~15%, via Dodds); no time-allocation question appears in the verified 2021/2022 materials. Practicing data scientists are a small minority of respondents — survey aggregates should not be read as "how professionals spend time."
- **Implication for AgentML:** If AgentML cites survey data (e.g., in docs or marketing) about what data scientists do, use the 2018 Kaggle time-split or Anaconda 38–45% figures with attribution, not the 80% myth (F6), and note the practicing-DS share (~14% of respondents) when generalizing.

### F18 — Grandmaster meta-quotes on real-world transfer and agents

- **Years:** 2021–2025
- **Sources:** NVIDIA technical blog (Jan 26, 2021, Carol McDonald & Chris Deotte) [VERIFIED, fetched]; DataCamp podcasts 2023 & 2025 (Puget, Deotte) [VERIFIED, fetched]
- **URLs:** https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/ ; https://www.datacamp.com/podcast/becoming-kaggle-grand-master ; https://www.datacamp.com/podcast/data-science-trends-from-2-kaggle-grandmasters
- **Evidence:** Puget (2023): "Kaggle is great to learn about modeling and model evaluation, but... someone who never worked on real life and only on Kaggle is not a full fledged data scientist"; "I strongly believe ML is... an experimental science." Deotte (2025) on automated FE: "It tried out tens of thousands of combinations. I woke up in the morning. It gave me a list of 100" (and "jumped me to first place"); on agents: "I almost see myself being a manager of a little office and I'm sending out my agents on little jobs."
- **Insight:** Two GMs independently frame the discipline as (1) experimental-science workflow with baseline + one-change-at-a-time + logged comparisons (Puget: "You have to be consistent with running experiments"), and (2) brute-force feature search empowered by hardware, with the human as orchestrator. Deotte's "manager of agents" framing is a direct 4x-GM endorsement of the agent-harness pattern AgentML implements.
- **Implication for AgentML:** These quotes are ideal for AgentML's positioning docs (with sources). Substantively: Puget's "one modification at a time, record settings, compare against baseline" is a workflow-contract candidate — the orchestrator already has per-industry contracts; adding an *experiment-log schema* (baseline, change, folds, delta, variance) would make agent workflows auditable in exactly the terms GMs describe.

### F19 — Amex 2nd place (2022): the adversarial-validation checklist as a writeup artifact

- **Year:** 2022
- **Source:** "2nd place solution - team JuneHomes", American Express - Default Prediction, Kaggle writeup
- **URL:** https://www.kaggle.com/competitions/amex-default-prediction/writeups/bydefault-junehomes-2nd-place-solution-team-juneho
- **Tag:** [VERIFIED] (full writeup text read)
- **Evidence:** checklist items: "Kolmogorov–Smirnov test -> GOOD2DO", "Adversarial validation -> GOOD2DO", and "We need to find if ANY feature has very different distribution in PRIVATE test set."
- **Insight:** On the Amex dataset (one of AgentML's eight modeled-competition families), the 2nd-place team's open checklist reads as a distribution-shift audit: full 13-month history, train-vs-public-vs-private comparisons, KS tests, adversarial validation. (The 1st-place writeup could not be fetched due to search rate-limits — UNVERIFIED/unretrieved, not disputed.)
- **Implication for AgentML:** AgentML's Amex-heritage banking datasets + `compare()`'s KS/chi-square + Wasserstein/PSI drift = the same checklist, automated. The "public vs private test segments differ" concern argues again for two-tier held-out splits in the benchmark.

### F20 — Negative results (fact-checked, not found)

- **"LoCOV encoding"** as a named Kaggle target-encoding technique: **UNVERIFIED** — searches returned only the unrelated "LocOv" open-vocabulary-detection CV model (arXiv 2205.06160). The verifiable target-encoding lore is F14.
- **Mercedes-Benz "ODDBALL" leak name**: **UNVERIFIED** — no source found; the documented Mercedes leaks are LB probing + X0 target-mean leakage (F9).
- **Kaggle 2021/2022 survey time-allocation questions**: not present in any verifiable material; last traceable Kaggle time-split is the 2018 survey (F6/F17).
- **"90% of time on feature engineering"**: no sourced survey supports it; the sourced range is ~26–45% for data prep (F6), plus qualitative winner evidence (F3: "made 400 features"; F4: 10,000 features).

---

## Top 5 AgentML Studio opportunities (ranked, evidence-backed)

### #1. Promote validation discipline to a cross-domain gate: "Trust your CV" as a deterministic contract
**Evidence:** F1 (M5 winner selects on CV mean+std), F16 (Deotte: "trust your CV"; Puget: LB is "a sixth fold but no more"; Zach, jth, Romero quantified shake-outs: −2,700, −1,500, +627 places), F19 (Amex 2nd place's shift-audit checklist), S6E11 2026 (640th public → 2nd private on CV-only decisions).
**Mapping:** TS_06 CV-plan exists only in the timeseries harness. Build a tabular `CVPlanGate` in harness_core: require leak-free fold definition (GroupKFold/OOT where entities/timestamps exist), fold-count + fold-std reporting, CV↔held-out correlation tracking, and a random-split veto (already proven in the TS harness) across banking/HR/healthcare/accounting. Include the S6E11-style pre-registered improvement rule (+delta vs. copy control, majority-of-folds, bootstrap) as the checklist item that scores agent workflows.

### #2. Add a ninth planted-flaw type: out-of-loop target/group statistics (target-encoding leakage)
**Evidence:** F14 (Santander CV↔LB threads; Dellinger's ~0.0001 real gain; S6E2 2026 in-loop/out-of-loop A/B; Puget: "very powerful... you have to do it carefully"), F9 (the Mercedes X0-mean forum leak).
**Mapping:** The ablation (100.0% ON vs 18.8% generic) covers 8 flaw types; none is "CV-inflating target statistics." Planting it (groupby-target means computed globally, expected to raise CV but not held-out) would measure whether gates catch the subtlest leakage class; the fix rule (fold-fitted/nested encoding with smoothing) is already standardized in public sources. `core_stat_target_leakage_auroc` catches separation; this adds the inflation regime.

### #3. Uniqueness/fake-row/sorted-test screens: the Santander–TalkingData "magic" family as detections, not exploits
**Evidence:** F2 (Santander fake rows: "the key to spot values that are unique in data + test"; GM: "of little or no value to Santander"), F11 (TalkingData sorted test; duplicated rows with conflicting labels; timezone-day CV/LB divergence).
**Mapping:** Extend `core_stat_duplicate_rows` and the profiler with: (a) synthetic-row fingerprint (row shares no unique-in-dataset values); (b) per-column count==1-signature scan; (c) test-set sortedness check (order correlated with time/labels); (d) cross-split duplicate-with-conflicting-label screen (already in `studio.compare()` — port it into the harness screens so it fires in orchestrate()).

### #4. Two-tier public/private evaluation + anti-probing rules for the 213-dataset benchmark
**Evidence:** F4 (Home Credit 1st public → 5th private), F9 (Mercedes −2,700 places; "public LB was effectively useless"), F16 (S6E11 640→2nd), F7/F13 (PetFinder, House Prices: external answer-smuggling; scores "effectively zero"), F8 (Baidu: submission-count-as-regularization), F10 (Whitehill: oracle queries reconstruct labels).
**Mapping:** `benchmark/kaggle/mle_*.py` already pins `leaderboard_top_reference`. Add: fixed public/private row split per dataset with both scores reported; per-dataset attempt budget (Baidu rule); score quantization/no per-row feedback (Whitehill rule); public-dataset overlap fingerprinting (Ames rule); and an answer-smuggling probe dataset (PetFinder rule) as an adversarial integrity test of `/verify` + `leakage_columns_avoided` checking.

### #5. Adversarial validation as a core screen with the IEEE-CIS interpretation rule + test-like-fold construction
**Evidence:** F5 (Deotte/Yakovlev: AUC=1 = client turnover; per-segment models; UID-not-a-feature), F15 (FastML origin; part-two's test-like validation fold), F19 (Amex GOOD2DO), F2 (Santander fake-test identification via train/test distinguishability).
**Mapping:** `compare()` already computes adversarial AUC + top features; the TS CV-plan already cites it. Promote it to a core screen with: entity-shift vs concept-shift interpretation guidance; per-feature attribution feeding `what_to_ignore`; auto-construction of the most-test-like validation fold (FastML part two); and a "raw entity ID must not be a feature" gate (the IEEE-CIS winners' own UID rule), which complements `core_stat_entity_panel_split_risk`.

---

## Sources (all URLs)

**Winner write-ups (Kaggle)**
1. M5 1st place — Yeonjun In (2020): https://www.kaggle.com/competitions/m5-forecasting-accuracy/writeups/yeonjun-in-stu-1st-place-solution
2. M5 accuracy paper — Makridakis, Spiliotis, Assimakopoulos, IJF (2022): https://www.sciencedirect.com/science/article/pii/S0169207021001874 (DOI 10.1016/j.ijforecast.2021.11.013)
3. LightGBM PR #3314 "Added winning solution using LightGBM" (M5): https://github.com/microsoft/LightGBM/pull/3314
4. Santander CTP #1 Solution — fl2o & psilogram (2019): https://www.kaggle.com/competitions/santander-customer-transaction-prediction/writeups/wizardry-1-solution
5. Santander CTP "Why the magic works" — 16th place (2019): https://www.kaggle.com/competitions/santander-customer-transaction-prediction/writeups/egjs-why-the-magic-works-is-each-raw-variable-actu
6. Home Credit 1st Place Solution (2018): https://www.kaggle.com/competitions/home-credit-default-risk/writeups/home-aloan-1st-place-solution
7. Home Credit 5th place — deepsense.ai blog (2018): https://deepsense.ai/blog/wait-so-loans-need-to-be-repaid-the-home-credit-risk-prediction-competition-on-kaggle/
8. Home Credit FE (II) — Dhruv Nair, Comet/Medium (2018): https://medium.com/comet-ml/part-ii-manual-feature-engineering-techniques-for-the-kaggle-home-credit-default-competition-db1362d683c4
9. IEEE-CIS 1st Place Solution - Part 2 (2019): https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/fraudsquad-1st-place-solution-part-2
10. IEEE-CIS 1st place (Korean summary quoting Part 1, incl. 68.2% unseen clients): https://eda-ai-lab.tistory.com/448
11. IEEE-CIS 1st place (Japanese summary): https://technology.hatenadiary.com/entry/kaggle-ieee-result
12. IEEE-CIS NVIDIA blog — McDonald & Deotte (2021): https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/
13. IEEE-CIS 41st place (LB probing, adversarial validation filter): https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/lets-try-not-to-drop-1000-places-41st-place-soluti
14. Amex 2nd place — team JuneHomes (2022): https://www.kaggle.com/competitions/amex-default-prediction/writeups/bydefault-junehomes-2nd-place-solution-team-juneho
15. TalkingData #6 — CPMP (2018/2019): https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/cpmp-solution-6-overview
16. TalkingData 2nd — PPP (2018): https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/ppp-is-already-in-use-2nd-place-solution-from-ppp
17. TalkingData 22nd — James Trotman (2020): https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/writeups/james-trotman-22nd-place-overview
18. Mercedes-Benz 2nd place — rhinodaveb (2017): https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/writeups/rhinodaveb-2nd-place-solution-and-how-to-score-555
19. Allstate "My approach" — Zach (zachmayer): https://www.kaggle.com/competitions/allstate-claims-severity/writeups/zach-my-approach
20. Playground S6E2 2nd place — target-encoding A/B (2026): https://www.kaggle.com/c/playground-series-s6e2/writeups/2nd-place-solution-avoid-leaks-and-overfitting
21. Playground S6E11 2nd place — CV-only discipline (2026): https://www.kaggle.com/c/playground-series-s6e11/writeups/2nd-place-solution

**Leakage incidents**
22. PetFinder DQ official announcement: https://www.kaggle.com/c/petfinder-adoption-prediction/discussion/125436
23. PetFinder technical breakdown — Benjamin Minixhofer: https://www.kaggle.com/bminixhofer/how-bestpetting-cheated
24. PetFinder — The Register (2020): https://www.theregister.com/2020/01/21/ai_kaggle_contest_cheat/
25. PetFinder — Yuval Greenfield, Medium (2020): https://medium.com/data-science/kaggle-1st-place-winner-cheated-10-000-prize-declared-irrecoverable-bb7e1b639365
26. PetFinder — Reddit r/MachineLearning (minimaxir): https://www.reddit.com/r/MachineLearning/comments/emus6a/n_kaggle_petfindermy_contest_first_place_winner/
27. PetFinder — u39kun, "Inevitable downfall of a Kaggle Grandmaster": https://medium.com/@u39kun/how-a-top-kaggle-grandmaster-cheated-and-got-permanently-banned-c86ca431f499
28. ILSVRC official announcement (2015): https://www.image-net.org/challenges/LSVRC/announcement-June-2-2015.php
29. MIT Technology Review — Baidu (2015): https://www.technologyreview.com/2015/06/04/72951/why-and-how-baidu-cheated-an-artificial-intelligence-test/
30. BBC News — Baidu (2015): https://www.bbc.com/news/technology-33005728
31. Whitehill, "Climbing the Kaggle Leaderboard by Exploiting the Log-Loss Oracle" (2017): https://arxiv.org/abs/1707.01825
32. Wikipedia Web Traffic — stage-2 public LB: https://www.kaggle.com/competitions/web-traffic-time-series-forecasting/discussion/39257
33. Wikipedia Web Traffic — gameability thread: https://www.kaggle.com/competitions/web-traffic-time-series-forecasting/discussion/36484
34. Wikipedia Web Traffic — João Almeida blog (2017): https://joao-m-almeida.github.io/2017/09/21/wikipedia-traffic-competition/
35. House Prices Ames overlap — Mark McClure: https://marksmath.org/classes/Spring2026MML/AmesRegressionCheck/
36. Mercedes-Benz discussions #36112 / #35292 / #34180: https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/discussion/36112 , https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/discussion/35292 , https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/discussion/34180
37. Santander CTP — "CV auc wayyy different from LB auc": https://www.kaggle.com/competitions/santander-customer-transaction-prediction/discussion/88321

**Target encoding & adversarial validation**
38. FastML "Adversarial validation, part one" (2016): https://fastml.com/adversarial-validation-part-one/
39. FastML "Adversarial validation, part two" (2016): http://fastml.com/adversarial-validation-part-two/
40. Become a Kaggle Master lecture notes — Benhamou (2023): https://www.lamsade.dauphine.fr/~ebenhamou/Becoming_a_Kaggle_Master_2023/static/slides/lec-3.pdf
41. CrossValidated — target encoding & leakage (Björn, 2022): https://stats.stackexchange.com/questions/567095/target-encoding-in-test-data-and-target-leakage
42. James Dellinger Home Credit kernel (target encoding): https://github.com/jamesdellinger/kaggle_home_credit_default_risk_competition/blob/master/kernel_home_credit_putting_all_the_steps_together_v10.ipynb
43. Kaggle "Practical Guide: Avoiding Silent Data Leakage & CV Pitfalls": https://www.kaggle.com/discussions/getting-started/761920

**Surveys & time allocation**
44. Kaggle 2021 survey: https://www.kaggle.com/kaggle-survey-2021 ; competition page: https://www.kaggle.com/competitions/kaggle-survey-2021/overview/timeline
45. Kaggle 2022 survey: https://www.kaggle.com/kaggle-survey-2022 ; deck mirror: https://ailab-ua.github.io/courses/resources/Kaggle_State_of_Machine_Learning_and_Data_Science_Report_2022.pdf
46. Ell Advisory — 80% myth trace (2026): https://elladvisory.com/blog/data-readiness-ai-80-percent-myth
47. Leigh Dodds — survey trace (2020): https://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data-turns-out-no/
48. Datacleaningexercises — 80% claim trace (2026): https://datacleaningexercises.com/blog/do-data-scientists-spend-80-percent-cleaning
49. MDPI Electronics — MLE vs DS using 2021 Kaggle survey (2022): https://doi.org/10.3390/electronics11193016
50. Analytics India Magazine — 2021 survey writeup: https://analyticsindiamag.com/it-services/indian-data-scientists-not-paid-at-par-with-global-counterparts
51. Stéphane Roos — 2021 survey analysis: https://medium.com/@stphaneroos/2021-kaggle-survey-analysis-c6cd67bc80e7

**GM interviews / meta**
52. DataCamp DataFramed — Deotte & Puget (2025): https://www.datacamp.com/podcast/data-science-trends-from-2-kaggle-grandmasters
53. DataCamp DataFramed — Puget, "Becoming a Kaggle Grandmaster": https://www.datacamp.com/podcast/becoming-kaggle-grand-master
54. Zach Mayer Allstate writeup: https://www.kaggle.com/competitions/allstate-claims-severity/writeups/zach-my-approach
55. jth & Marcelo Romero shake-up comments: https://www.kaggle.com/halstead/discussion , https://www.kaggle.com/marcelotromero/discussion
56. Numerai forum — Home Credit GM advice adaptation (jackerparker, 2020): https://forum.numer.ai/t/advice-from-the-kaggle-which-ive-found-very-useful/300

**AgentML internal mapping references**
57. Ablation: `benchmark/ablation_report.md` (8 flaw types × 6 seeds; ON 100.0% vs generic 18.8%)
58. Playbooks: `docs/research/competition_notebooks_playbooks.md` (Amex/Home Credit/IEEE-CIS heritage; Tweedie 1.1; GroupKFold+OOT; UID graphs)
59. Compare/shift: `studio/shift.py` (`compare()`: drift, PSI, duplicates, label conflicts, adversarial AUC)
60. Timeseries CV-plan: `services/timeseries_harness/harness.py`, `playbooks.py` (TS_06; adversarial-validation line; random-split veto)
61. Banking gates: `services/banking_harness/harness.py` (BNK-GATE-01..05)
62. Core screens: `libs/harness_core/sota_stats.py` (`core_stat_target_leakage_auroc`, `core_stat_entity_panel_split_risk`, `core_stat_sentinel_string_columns`); orchestrator `/contract`, `/verify` (`leakage_columns_avoided`): `services/orchestrator_service/`
