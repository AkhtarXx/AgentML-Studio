# L15 — Statistical methodology failures and Kaggle/competition lessons (2015-2026)
Collected: 2026-11-26 · Agent: L15-stats-methodology-kaggle · Sources opened: 14 pages read via fetch (arXiv abstracts + NVIDIA blog); ~20 more known only through search-result summaries (marked `partial`) · Searches run: ~27 (search budget ran out before the last 3 planned queries: IV/WoE thresholds, grandmaster EDA checklists, Simpson's-paradox frequency; see "Not found")

Verified legend: `yes` = I fetched and read the page (abstract level for arXiv; full text not read). `partial` = facts come from a search-result summary, page itself not opened or blocked (403). `UNVERIFIED` = memory only.

## Top takeaways (ranked by impact on our project)
1. **Our single-feature AUROC>0.95 leakage screen has no peer-reviewed support.** Public analogues are blog/tool conventions (0.90-0.95); one OSS tool (Hexperiment) uses AUC>=0.95 and lists AUC~0.89 proxy leaks as a known blind spot. The real literature (Kapoor & Narayanan; Yang et al. ASE'22) detects leakage by *process* (split/preprocess order, duplicates, group overlap, temporal impossibility), not by a magnitude cutoff. Keep the screen as a heuristic, add a "review" tier (0.85-0.95) and a drop-the-feature ablation as the confirming step.
2. **Biggest missing gate: group/ID/entity overlap and row-duplicate leakage across would-be splits** (IEEE-CIS "UID", Santander fake rows, Ventilator breath_id; Kapoor 2023 taxonomy). We only have a `duplicate_ratio>2%` screen.
3. **Agents are a forking-paths machine.** 2026 papers show LLM analysts diverge on identical data, 86% of reports still pass AI review, and Codex conclusions were unsupported on 6/11 datasets under small perturbations. Supports `/verify`, but the contract should also record the number of analysis paths tried and run a perturbation-stability check.
4. **AUC intervals: no method is safe with few positives or AUC near 1.** Our screen fires exactly at AUC>0.95 with min 5 per class, the worst region for any CI.
5. **Imbalance: do not recommend SMOTE/resampling.** Three independent lines (Elor 2022, van den Goorbergh 2022, Blagus & Lusa 2013): no AUC gain for strong learners, calibration damage. Pick a threshold and check calibration.
6. **"Use PR-AUC on imbalanced data" is itself contested** (McDermott NeurIPS 2024). Report AUROC, AUPRC and the prevalence baseline.
7. **Calibration gate missing**: slope/intercept, Brier, equal-mass-bin ECE (Roelofs 2022; Nixon 2019). Sample sizes for calibration are far larger than rules of thumb (Riley 2021).
8. **Validation design decides shake-ups**: match CV to test structure (GroupKFold/time split); adversarial validation (train-vs-test AUC) is the standard cheap shift detector.
9. **Many of our thresholds are conventions with no error-rate basis** (PSI 0.10/0.25, min-n guards 25/30/40/5, 2% duplicates, 20% missing, 60% zeros). See Gaps.
10. **Contradicting evidence to soften claims**: Roelofs 2019 found little adaptive overfitting on Kaggle holdouts; Bergmeir 2018 shows plain K-fold is valid for autoregressive models with uncorrelated errors; "always time-split" is overstated.

## Findings

### F1 — 29 teams, same data and question: odds ratios 0.89-2.93, 20 of 29 significant
- Year / type: 2018 paper
- Source: Silberzahn, Uhlmann, Nosek et al., "Many Analysts, One Data Set", AMPPS 1(3):337-356 (sagepub 403; facts via search summary). Verified: partial
- Evidence: 29 teams/61 analysts, red-card data (2,053 players, 3,147 referees); estimates 0.89 to 2.93 (median 1.31); 20 teams (69%) significant, 9 not; 21 unique covariate sets.
- Pain point / failure mode: defensible analytic choices alone flip the headline conclusion.
- Implication for our harness: say "one of many defensible analyses"; record covariate set and exclusions in the `/verify` contract; never present a single p-value as the finding.

### F2 — 73 teams, 1,253 models, same hypothesis: effects negative, null and positive (and disputed)
- Year / type: 2022 paper (PNAS 119(44), corrected 2024)
- Source: Breznau et al., "Observing many researchers using the same data and hypothesis reveals a hidden universe of uncertainty". Verified: partial (search summary)
- Evidence: 161 researchers/73 teams; 72 teams submitted 1,261 models (1,253 converged), mean 17.5/team (1-124); researcher traits did not explain variance. Mathur et al. argued point estimates varied little and were near null; Breznau et al. replied (PNAS 2023).
- Pain point: significance varies a lot, effect size is consistently small.
- Implication: soften any "analysts wildly disagree" claim; always emit effect size with interval, not only sign/significance.

### F3 — Forking paths: no fishing required
- Year / type: 2013 working paper
- Source: Gelman & Loken, https://sites.stat.columbia.edu/gelman/research/unpublished/p_hacking.pdf. Verified: partial
- Evidence: data-dependent analysis choices create a multiple-comparisons problem even for a single reported test; a deterministic function of the data suffices.
- Pain point: our harness screens many columns (AUROC per feature, correlation pairs) and reports top hits.
- Implication: every ranked-screen finding must carry the screen size k and a multiplicity-aware (permutation or FDR) threshold. Gelman's own advice: show all comparisons and shrink, not best-of.

### F4 — LLM agents reproduce human ideological spread; reviewers miss it
- Year / type: 2026 paper
- Source: Miao, Pritchard, Zou, "The Agentic Garden of Forking Paths", https://arxiv.org/abs/2607.01507. Verified: yes (abstract)
- Evidence: persona alone makes agents reach opposing conclusions on the same data in four domains; agents reproduced 72% of the human ideological gap (42 human teams, immigration data); 86% of AI analyses passed AI review, 78% passed majority human expert review; 13.5% of reported human analyses fell in the most extreme 5% of the analysis space. Proposes an "m-value" and "Agentic Bootstrap".
- Pain point: selective exploration/reporting, invisible to reviewers.
- Implication: `/verify` should require declared analysis paths; harness can compute a cheap analogue, perturbation stability of each headline stat (row subsample, alternative binning, alternative test), flag `fragile` if sign or significance flips.

### F5 — "Sanity Checks for Agentic Data Science": 6 of 11 datasets unsupported
- Year / type: 2026 paper
- Source: Rewolinski ... Bin Yu, https://arxiv.org/abs/2604.11003. Verified: yes (abstract)
- Evidence: two lightweight PCS-based perturbation checks; Codex on 11 real datasets; for 6 an affirmative conclusion was not well supported though one run looked supportive; self-reported confidence poorly calibrated to stability.
- Implication: strongest external support for deterministic gates; add a stability gate. Mechanics of the two checks are not in the abstract; read the full paper before copying.

### F6 — Many AI Analysts, One Dataset
- Year / type: 2026 paper (PNAS listing seen in search)
- Source: Bertran, Fogliato, Wu, https://arxiv.org/abs/2602.18710. Verified: yes (abstract)
- Evidence: three datasets; substantial dispersion in effect sizes, p-values, conclusions; steerable by persona or LLM even among runs an AI auditor judged valid.
- Implication: LLM-as-judge audits do not remove the multiverse; same as F4.

### F7 — Fresh-model confirmation blocks 72-74% of LLM p-hacks
- Year / type: 2026 paper
- Source: Thomas, Gligoric, Shah, https://arxiv.org/abs/2606.27687. Verified: yes (abstract)
- Evidence: 20 models, 11 configurations; protocol blocked hack transfer in 73.9% and 72.7% of cases (two tasks); in a preregistered follow-up 6 of 7 hacking configs failed on the next model.
- Implication: not directly buildable, but supports a confirmatory-holdout gate: findings discovered on split A are re-checked on untouched split B before being stated as results.

### F8 — Leakage in 17 fields / 329 papers; complex ML ~ logistic regression once fixed
- Year / type: 2022-2023 paper (Patterns)
- Source: Kapoor & Narayanan, https://arxiv.org/abs/2207.07048. Verified: yes (abstract)
- Evidence: 17 fields, 329 papers, 8-type leakage taxonomy; civil-war prediction: complex ML did not substantively beat decades-old logistic regression after leakage was fixed.
- Pain point: leakage is a process failure (preprocess before split, duplicates, non-independence, unavailable-at-prediction features, temporal).
- Implication: add data-only process checks (duplicates across a presumed split key, entity IDs spanning splits, temporal ordering vs target) and a regularised-logistic baseline finding that headline models must beat with a CI.

### F9 — REFORMS checklist: 32 items, 8 modules
- Year / type: 2024 (Science Advances 10(18))
- Source: https://www.science.org/doi/10.1126/sciadv.adk3452. Verified: partial
- Evidence: consensus of 19 researchers; leakage-focused items.
- Implication: use as the source for agent-report contract fields (split method, group handling, metric CI, baseline).

### F10 — Static leakage detection on 100k notebooks: ~30% affected
- Year / type: 2022 paper (ASE'22; arXiv 2209.03345)
- Source: Yang, Brower-Sinning, Lewis, Kaestner. Verified: partial
- Evidence: leakage in nearly 30% of >100,000 GitHub+Kaggle notebooks (overlap, multi-test, preprocessing); Kaggle preprocessing leakage 12.3% per summary; detector precision 97.6%, recall 67.8% (secondary report).
- Implication: studio's guarded preprocessing actions should enforce fit-on-train-only at the code layer.

### F11 — Santander Customer Transaction: "magic" = frequency/uniqueness features plus removing fake test rows
- Year / type: 2019 competition
- Source: Kaggle #1 writeup (kaggle.com/competitions/santander-customer-transaction-prediction/writeups/wizardry-1-solution), discussion 89562, 13th-place LinkedIn writeup. Verified: partial (search summaries; Kaggle pages returned only titles)
- Evidence: count encoding of each of 200 features over train+real test; test contained synthetic rows (no unique value in any feature) that had to be excluded; leaving them in capped scores near 0.900; #1 NN 0.92687 public / 0.92546 private, best LightGBM 0.92522 / 0.92332.
- Pain point: the signal was a dataset-construction artifact.
- Implication: add per-column uniqueness profile and a "synthetic row" suspicion; treat pooled-count features as leak-class, not domain findings.

### F12 — IEEE-CIS Fraud: reconstructed client UID lifted AUC; the 0.997 vs 0.921 gap hides in row-level CV
- Year / type: 2019 competition
- Source: Kaggle 1st-place writeup part 2 (kaggle.com/competitions/ieee-fraud-detection/writeups/fraudsquad-1st-place-solution-part-2); NVIDIA blog; third-party ablation. Verified: partial
- Evidence: UID from card1, addr1, floor(TransactionDT/86400)-D1; ~40 group aggregates; UID used only as aggregation key; no UID shared between train and test; XGB AUC 0.99723 on known UIDs, LGBM 0.92117 on unknown UIDs; third-party ablation +0.0104 AUC (0.9375 to 0.9479).
- Pain point: random CV with latent entities rewards memorising entities.
- Implication: when an entity-like key is detectable, report AUC split by seen vs unseen entity and recommend GroupKFold; fits banking/ecommerce routes.

### F13 — Ventilator Pressure: every breath exactly 80 rows; split by breath_id
- Year / type: 2021 competition
- Source: Medium write-up and GitHub repos via search. Verified: partial
- Evidence: no breath_id in both train and test; row split puts t in train and t+1 in validation; private scores slightly worse than public (0.1346 vs 0.1371 in one write-up), no big reshuffle; a PID post-processing trick (+0.004) separated top teams.
- Implication: cheap detector: constant rows-per-key implies a sequence; any split must respect the key.

### F14 — LEAP/ClimSim: host asked to disqualify leak-based solutions
- Year / type: 2024 incident
- Source: Kaggle discussion "A formal request from the host to disqualify leak-based solutions" (not opened); 1st-place writeup; speakerdeck.com/abeja deck. Verified: partial
- Evidence: host wanted per-record modelling; participants recovered location/time info; host swapped the test data and extended 2 weeks; 1st place says host later confirmed using spacetime from the training set was acceptable if the test set was not hacked; a forum comment says Kaggle rules do not let hosts enforce this on non-prize entries.
- Pain point: "leakage" is partly a rules question about what is available at prediction time; statistics cannot decide it.
- Implication: contract should record user-declared prediction-time availability per column rather than infer it.

### F15 — Kaggle's own stance on leaks
- Year / type: policy
- Source: Kaggle competitions docs and per-competition rules, via search summary (docs fetch returned only a title). Verified: partial
- Evidence: docs define leakage as unexpected information giving unrealistic performance and describe relaunching or a new test set; some competition rules list leakage or unauthorized external data as disqualification grounds; a 2020 Grandmaster team was disqualified for collecting answers from outside data (not the same as exploiting an in-data leak).
- Implication: there is no universal Kaggle rule forbidding exploitation of an in-data leak; do not claim one in docs.

### F16 — Little adaptive overfitting on Kaggle public/private splits
- Year / type: 2019 paper (NeurIPS)
- Source: Roelofs et al., "A Meta-Analysis of Overfitting in Machine Learning", proceedings.neurips.cc/paper_files/paper/2019/file/ee39e503b6bedf0c98c388b7e8589aca-Paper.pdf. Verified: partial
- Evidence: ~112-120 Kaggle competitions (counts differ between reviews and text); little evidence of substantial overfitting from holdout reuse.
- Implication: shake-ups are mostly noise, shift and leakage; build shift/group/time checks, not a "you overfit the holdout" alarm.

### F17 — Adversarial validation and grandmaster pre-modelling checks
- Year / type: practitioner standard
- Source: NVIDIA Kaggle Grandmasters Playbook https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/. Verified: yes (playbook); partial (AUC bands from tutorials)
- Evidence: playbook says compare train vs test feature distributions, plot target over time, and "Match your CV strategy to how the test data is structured" (TimeSeriesSplit, GroupKFold); Amazon KDD Cup '23 winners found train-test shift and a temporal target pattern. Procedure: classify train vs test, drop most important feature, repeat until AUC ~0.5. AUC bands (0.5-0.6 minimal ... >0.8 severe) appear only in secondary tutorials.
- Implication: compute `adversarial_auc` when two partitions exist (files, or early/late time halves); our Mann-Whitney code gives a univariate version. Label the bands as convention.

### F18 — Target encoding leak
- Year / type: practitioner
- Source: Kaggle forum posts (kaggle.com/general/579733) and a Medium critique via search. Verified: partial
- Evidence: naive encoding includes the row's own label (one post: train AUC 0.94 vs test 0.76); encoding on full data then CV contaminates every fold; OOF still fails with wrong group/time split.
- Implication: a target-encode action in studio must be fold-aware; refuse to emit target-derived columns without a split spec.

### F19 — Home Credit Default Risk: no leak story; rank noise
- Year / type: 2018 competition
- Source: LinkedIn "Winning 9th place" and GitHub solution repos via search. Verified: partial
- Evidence: one entry 0.797 public (top 30%) to 0.795 private (644/7198, top 9%); 9th-place team's best blend 0.80391 private would have been 8th. EXT_SOURCE features central. I found no documented leak (my prior belief of one is UNVERIFIED and not claimed).
- Implication: AUC gaps of ~0.002 at n~300k are mostly noise; report intervals and ties, not ranks.

### F20 — Balancing does not help strong classifiers
- Year / type: 2022 paper
- Source: Elor & Averbuch-Elor, https://arxiv.org/abs/2201.08528. Verified: yes (abstract)
- Evidence: balancing helps weak learners, "does not improve prediction performance for the strong ones"; conclusions depend on metric, algorithm consistency and hyperparameter selection.
- Implication: imbalance finding text must not say "resample".

### F21 — Imbalance corrections wreck calibration, no AUC gain
- Year / type: 2022 paper
- Source: van den Goorbergh, van Smeden, Timmerman, Van Calster, https://arxiv.org/abs/2202.09101. Verified: yes (abstract)
- Evidence: random under/over-sampling and SMOTE on logistic regression inflate event probabilities, do not raise AUC; shifting the threshold gives the same sensitivity/specificity gains; "imbalance correction may even worsen model performance".
- Implication: recommended action for minority<5%: choose threshold from costs, check calibration, report prevalence.

### F22 — SMOTE in high dimensions loses to undersampling
- Year / type: 2013 paper
- Source: Blagus & Lusa, BMC Bioinformatics 14:106. Verified: partial
- Evidence: SMOTE does not remove majority bias for most classifiers in high-dim data; undersampling better; SMOTE reduces variability and induces sample correlation; k-NN needs prior variable selection.
- Implication: wide tables (p>>n): no SMOTE advice.

### F23 — PR vs ROC on imbalance: 2015 consensus vs 2024 challenge
- Year / type: papers
- Source: Saito & Rehmsmeier, PLoS ONE 10(3):e0118432 (partial); McDermott et al., NeurIPS 2024, https://arxiv.org/abs/2401.06091 (yes, abstract)
- Evidence: Saito: ROC can be deceptive under imbalance. McDermott: AUPRC "not generally superior" under imbalance, can favour high-prevalence subgroups and widen disparities; reviewed >1.5M papers and found the claim often uncited, misattributed or overgeneralised.
- Implication: report AUROC, AUPRC and prevalence baseline; per-subgroup AUPRC with a caution flag.

### F24 — Calibration metrics are biased; rankings depend on the metric
- Year / type: 2017-2022 papers
- Source: Guo et al. https://arxiv.org/abs/1706.04599; Nixon et al. https://arxiv.org/abs/1904.01685; Roelofs et al. https://arxiv.org/abs/2012.08668. Verified: yes (abstracts)
- Evidence: modern nets poorly calibrated, temperature scaling effective; ECE design choices (bins, norm, top-label vs class-wise) change method rankings, adaptive binning and L2 norm recommended; equal-mass bins reduce bias vs equal-width; debiased estimator or ECE_sweep recommended.
- Implication: if we compute ECE use equal-mass bins, state bin count, print Brier and slope/intercept beside it.

### F25 — Calibration is the "Achilles heel"
- Year / type: 2019 opinion (STRATOS)
- Source: Van Calster et al., BMC Medicine 17:230, https://link.springer.com/article/10.1186/s12916-019-1466-7. Verified: partial
- Evidence: poor calibration can mislead and harm decisions; calibration curves need sufficiently large samples; update models when miscalibrated.
- Implication: calibration slope and calibration-in-the-large on any scored column; no ECE below a literature-backed n.

### F26 — Validation sample size: 100-200 events not enough
- Year / type: 2020-2021 papers
- Source: Riley et al., Stat Med 40(19):4230-4251 (2021) and BMJ 368:m441 (2020), via search. Verified: partial
- Evidence: 100 or 200 events/non-events give imprecise estimates especially for calibration; a worked example needed 9,835 participants driven by calibration slope; 10-events-per-variable is called "misleading"; a 2023 systematic review found 10-EPP can be too lenient or too strict (5 studies met 10 EPP but not Riley's minimum, 7 the reverse).
- Implication: our min-n guards (25/30/40 rows, 5 per class) suit screens, not performance claims; below ~100 events per class label any AUC/calibration number "wide interval"; prefer a formula over a fixed constant.

### F27 — Small-sample CV error bars: about +/-10% at n=100
- Year / type: 2018 paper
- Source: Varoquaux, NeuroImage 180, https://arxiv.org/abs/1706.07581 (via search). Verified: partial
- Evidence: error bars of about +/-10% for 100 samples; SE across folds strongly underestimates them.
- Implication: never quote SE-across-folds as a CI.

### F28 — Tuning on the CV score biases it; nested CV is not always needed
- Year / type: 2010 paper
- Source: Cawley & Talbot, JMLR 11:2079-2107. Verified: partial
- Evidence: selection-overfitting effects often as large as differences between algorithms; bias negligible when one model dominates or with strong regularisation. A 2018 arXiv paper (1809.09446; title seen only) calls nested CV overzealous for most uses.
- Implication: when an agent reports "best of k by CV", record k and require a holdout estimate (ties to F3 ledger).

### F29 — Time series: plain K-fold can be valid
- Year / type: 2018 paper
- Source: Bergmeir, Hyndman, Koo, CSDA 120:70-83. Verified: partial
- Evidence: for purely autoregressive models with uncorrelated errors K-fold is usable and does well vs out-of-sample and non-dependent CV in simulation.
- Contradiction: Kaggle practice (NVIDIA playbook, IEEE-CIS) defaults to time/group splits. Implication: gate on residual autocorrelation (Ljung-Box on out-of-fold residuals), not merely on "has a date column".

### F30 — Data-driven thresholds (Youden) are optimistic and unstable
- Year / type: 2008-2020 papers
- Source: Leeflang et al. 2008 (UvA PDF); cutpointr, https://arxiv.org/abs/2002.09209 (via search; Ewald 2006 secondhand only). Verified: partial
- Evidence: data-driven cut-off overestimates sensitivity and specificity, worst in small samples; in EPDS data (n=13,255) the Youden optimum ranged 5-17 across resamples of 100 and 8-13 across 1,000; bootstrap must repeat the whole threshold search.
- Implication: if we emit a "recommended threshold", emit its bootstrap interval and require a cost ratio; otherwise show net benefit or cost curves.

### F31 — AUC incoherence (Hand) and its rebuttal
- Year / type: 2009 paper; 2011 rebuttal
- Source: Hand, Machine Learning 77:103-123; ICML 2011 paper icml.cc/2011/papers/385_icmlpaper.pdf. Verified: partial
- Evidence: AUC implicitly uses a classifier-dependent cost distribution; H-measure proposed; rebuttal gives AUC a coherent interpretation.
- Implication: low priority; a documented disagreement; do not claim AUC is invalid.

### F32 — AUC CIs: nothing is safe with few positives or AUC near 1
- Year / type: paper + OSS benchmark
- Source: Tasche, https://arxiv.org/abs/0905.3928 (abstract read; numbers via search); github.com/gopain185/auc-interval-bench (not peer reviewed). Verified: partial
- Evidence: coverage poor for n_defaults<=15; for n<=20 bootstrap CIs too narrow and asymptotic normal does better; the benchmark finds with a few dozen positives everything except Hanley-McNeil undercovers, logit-DeLong best of the rest, HM up to ~75% too wide at high AUC. A pROC simulation reports bootstrap beating DeLong at n=40-60, so sources disagree.
- Implication: emit a CI for every AUROC with the method named, prefer logit-DeLong, flag `n_pos<20` unreliable. Degeneracy under perfect separation is formula-implied; I did not confirm it in a source.

### F33 — Conformal prediction: marginal guarantee only; fragile under shift and time series
- Year / type: 2021 tutorial + 2025-2026 papers
- Source: Angelopoulos & Bates, https://arxiv.org/abs/2107.07511 (yes); arXiv 2512.11779 (conditional coverage diagnostics) and 2601.18509 (time-series conformal), titles via search only. Verified: partial
- Evidence: split conformal gives finite-sample marginal coverage under exchangeability; coverage varies across feature space; autocorrelation/shift break it; remedies are weighted conformal, ACI, EnbPI. No industry adoption survey found.
- Implication: optional cheap add: split-conformal interval for a baseline with coverage per decile/segment; refuse guarantee wording on time-ordered data.

### F34 — Good and bad controls
- Year / type: 2024 paper (SMR; 2020 preprint)
- Source: Cinelli, Forney, Pearl, https://carloscinelli.com/files/crash-course.pdf (via search summary). Verified: partial
- Evidence: 15 DAG models; "post-treatment" is neither necessary nor sufficient for a bad control; M-bias from a pre-treatment collider; conditioning on a collider or its child creates spurious association; some post-treatment variables are fine (front-door).
- Implication: "adjust for X" advice needs a user-supplied causal-role tag (confounder, mediator, collider, outcome descendant); not computable from data alone, so surface as a checklist question, not a gate.

### F35 — PSI 0.10/0.25 are conventions
- Year / type: 2018 dissertation (+2020 paper)
- Source: Yurdakul, "Statistical Properties of Population Stability Index", WMU, scholarworks.wmich.edu/dissertations/3208. Verified: partial
- Evidence: PSI approx chi-square; thresholds used without reference to Type I/II errors; with 10 bins >0.25 seems reasonable for n 100-200 and too conservative for larger n; the benchmark changes with bin count.
- Implication: use n- and bin-aware chi-square critical values in the PSI gate; keep 0.10/0.25 as labels only.

### F36 — Single-feature AUC leak screens in the wild: 0.90-0.95 with a stated blind spot
- Year / type: tools/blogs, 2026
- Source: github.com/jegadeesh17/hexperiment; neuralab.substack.com "ML Debugging Checklist" (injected leak AUC 1.000 vs next 0.735); DEV Community post (">90% single-feature accuracy"), via search. Verified: partial
- Evidence: conventions vary (AUC>=0.95; accuracy>90%; |Pearson|>0.85; MI>0.8); all treat a hit as a prompt to check availability at prediction time, confirmed by ablation or shuffle; Hexperiment names ~0.89 proxies as a blind spot.
- Implication: matches takeaway 1.

## Contradictions & caveats
- Many-analysts dispersion (Silberzahn, Breznau) vs "effect sizes small and consistent" (Mathur reply): both hold; report effect plus CI.
- AUPRC vs AUROC: Saito 2015 and McDermott 2024 conflict directly.
- Bootstrap vs DeLong at small n: pROC simulation, Tasche and an OSS benchmark disagree.
- Kaggle shake-up as "overfitting" (folklore) vs Roelofs 2019 (little evidence); Roelofs covers accuracy-style classification competitions, leakage/shift reshuffles are another mechanism.
- Nested CV: Cawley & Talbot support it; a later paper calls it overzealous.
- Most Kaggle claims rest on writeups I could not open (the fetcher got titles only); treat numbers as secondary.

## Gaps vs our project
**Statistics a deterministic harness should compute or gate that we do NOT yet:**
| # | Stat / gate | Source |
|---|---|---|
| G1 | Entity/group key spans splits; AUC split by seen vs unseen entity | F12, F13, F8 |
| G2 | Adversarial train-vs-test (or early-vs-late) AUC with per-feature drilldown | F17 |
| G3 | Fit-before-split / target-encode-without-folds guard at the preprocessing action | F10, F18 |
| G4 | AUROC with logit-DeLong CI and `n_pos<20` flag; AUPRC with prevalence baseline | F32, F23 |
| G5 | Calibration: Brier, slope/intercept, equal-mass-bin ECE | F24, F25 |
| G6 | Regularised-logistic baseline comparison with CI | F8 |
| G7 | Perturbation stability of every headline finding | F4, F5 |
| G8 | Multiplicity ledger: k tests screened; permutation-null or FDR threshold for ranked screens | F3 |
| G9 | Duplicate/near-duplicate rows across a presumed split; synthetic-row suspicion | F11 |
| G10 | Residual autocorrelation (Ljung-Box) to choose K-fold vs time split | F29 |
| G11 | Threshold recommendation with bootstrap interval, only with a stated cost ratio | F30 |
| G12 | Validation sample-size sufficiency (Riley) instead of fixed min-n | F26 |
| G13 | Split-conformal intervals with per-segment coverage (not on time-ordered data) | F33 |
| G14 | User-declared prediction-time availability and causal-role tags per column | F14, F34 |

**Our thresholds with no or only convention-level literature support** (constants in `libs/harness_core/sota_stats.py`, `profiler.py`):
- `_AUROC_MAX_DEVIATION = 0.45` (AUROC>0.95 or <0.05): no peer-reviewed basis; tool/blog conventions 0.90-0.95 (F36). `_AUROC_MIN_DISTINCT_VALUES = 3` allows very lumpy AUCs.
- `_AUROC_MIN_CLASS_ROWS = 5`, `_AUROC_MIN_TOTAL_ROWS = 30`: AUC intervals are unreliable below ~20 positives (F32) and validation needs hundreds of events (F26). Acceptable for a review flag, unsupported for any AUROC claim.
- `_IMBALANCE_MINORITY_SHARE = 0.05`, `_IMBALANCE_MIN_ROWS = 40`: arbitrary; literature says imbalance per se is not the problem, event count is (F21, F26).
- `_DUPLICATE_RATIO = 0.02`, `_MISSINGNESS_RATIO = 0.20`, `_ZERO_INFLATION_SHARE = 0.60`, `_SENTINEL_RATIO = 0.20`, the 25-row minimums: no source found (not searched exhaustively); treat as conventions.
- PSI 0.10/0.25: convention (F35).
- Target-resolver constants (`_TARGET_DEGENERATE_TOP_SHARE=0.95`, cardinality<=12): not researched in this lane.

**What we do that nobody asked for:** nothing established here; however a ranked "top feature by AUROC" without k or CI is the single-path report that F3-F5 warn about.

## Not found / could not verify
- WoE/IV threshold origins (0.02/0.1/0.3/0.5) and small-sample IV bias: search budget exhausted before this query.
- A named grandmaster "first steps" EDA checklist beyond the NVIDIA playbook.
- Empirical frequency of Simpson's paradox, regression to the mean and survivorship bias in analyst or agent work: not searched; no citation made.
- Industry adoption data for conformal prediction: none found.
- Home Credit "magic feature" or leak: no evidence found; not claimed.
- Kaggle page contents (Santander, IEEE-CIS, LEAP host post, leakage docs) could not be fetched; all rely on search summaries.
- Full texts of the arXiv papers were not read (abstracts only), including the mechanics of the two checks in F5.
