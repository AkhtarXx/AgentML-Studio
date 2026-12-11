# FACT-BASED RESEARCH REPORT — Forecasting Practice & Its Documented Pitfalls
**For:** AgentML Studio timeseries harness (walk-forward CV emitters with purge/embargo · pure-Python ADF/KPSS · M5 wide-grid audits · hierarchical coherence checks · pinball/WIS mandates · MAPE-trap gates · Syntetos-Boylan intermittency classification · Croston/SBA recommendations)
**Research date:** 2026-12-11 · **Scope:** M-competitions + forecasting evaluation methodology literature
**Rules applied:** No invented papers/numbers/URLs. Every finding tagged **[VERIFIED]** (fetched and read directly) or **[SNIPPET]** (verbatim text from search-indexed full text of the source). Verbatim quotes ≤25 words.

---

## Methodology

1. **Sources.** 15+ websearch queries targeting primary venues (International Journal of Forecasting, JASA, PNAS, PLoS Computational Biology, AAAI, NeurIPS, arXiv, OTexts), followed by direct webfetch of key primary sources: FPP3 chapters 5 and 11 (full text), the M5 special-issue introduction (PMC full text), N-HiTS (arXiv abstract page), Hyndman's cross-validation blog post (full text).
2. **Verification hierarchy.** Exact figures were taken only from text attributable to the paper itself (abstracts, result tables, quoted passages). Where two papers disagreed (e.g., "6 pure ML" in the M4 2018 paper vs. "five ML methods" in the 2020 paper), both readings are reported. Ambiguities flagged rather than smoothed over.
3. **Corrections to the brief found during research:** the M4 benchmark is "Comb", not "Combi"; Kim & Kim (2016) is the **MAAPE** paper (the exact "MAPE is biased" wording resolves to a zero-division/asymmetry argument — see F8); the WIS paper's actual title is "Evaluating epidemic forecasts in an interval format", not "Rating epidemiological forecasts"; SBA = **Syntetos-Boylan Approximation** (attribution discussed in a 2005 IJF comment, see F13); the M6 competition is real and ran Feb 2022–Feb 2023.
4. **Citation discipline for F9:** Bergmeir & Benítez (2012) is covered by another agent and is **cited only**, with no evidence claims attached.

---

## Findings

### A. The M-competition lineage

---

**F1. M4 (100,000 series): combinations beat pure ML; the winner was a statistical-ML hybrid**
- **YEAR:** 2018 (initial results) / 2019–2020 (full paper)
- **SOURCE:** Makridakis, Spiliotis & Assimakopoulos, *IJF* 34(4):802–808 (2018); and "The M4 competition: 100,000 time series and 61 forecasting methods," *IJF* 36(1):54–74 (2020)
- **URL:** https://doi.org/10.1016/j.ijforecast.2018.06.001 · https://doi.org/10.1016/j.ijforecast.2019.04.014
- **EVIDENCE:** "This method's average sMAPE was close to 10% more accurate than the combination benchmark" (2018, Finding 2). Full paper: Smyl's ES-RNN hybrid scored sMAPE 11.374 / OWA 0.821 vs. Comb 12.555 / 0.898 — a 9.4% sMAPE (8.6% OWA) improvement. Note: the benchmark is named **"Comb"** (arithmetic mean of SES, Holt, Damped), not "Combi".
- **Key numbers:** 100,000 series, 6 frequencies; 61 point-forecast methods; of the 17 most accurate methods, 12 were combinations.
- **IMPLICATION:** AgentML's M5 wide-grid audits should include a **Comb-style ensemble** as a mandatory baseline row, and treat "beats Comb by <~5%" as *not* a meaningful win. **[SNIPPET]**

---

**F2. M4, Finding 7: pure ML was beaten by naive-class benchmarks**
- **YEAR:** 2018/2020 · **SOURCE:** same papers as F1
- **EVIDENCE:** 2018 paper: "The six pure ML methods that were submitted in the M4 all performed poorly." 2020 paper: "All of them were less accurate than the Comb benchmark in terms of PFs, and only one was more accurate than the Naïve 2."
- **Key numbers:** pure-ML submission ranks clustered at the bottom; documented reason: "limited usage of cross-learning… limited sample sizes… over-fitting and the non-stationarity of the data." In-sample fit did not transfer (MLP fit error 2.11% → post-sample sMAPE 8.39% vs. ARIMA fit 2.59% → 7.19%).
- **IMPLICATION:** AgentML's harness should flag any ML candidate that cannot beat Naïve2/Comb on **held-out walk-forward folds** (not in-sample fit), and emit the fit-vs-forecast gap as an overfitting diagnostic. **[SNIPPET]**

---

**F3. "Statistical and ML forecasting methods: Concerns" — ML dominated across all horizons on 1,045 M3 series**
- **YEAR:** 2018 · **SOURCE:** Makridakis, Spiliotis & Assimakopoulos, *PLOS ONE* 13(3):e0194889
- **URL:** https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0194889
- **EVIDENCE:** "we found that the former [ML] are dominated across both accuracy measures used and for all forecasting horizons examined." Also: "Even Naïve 2 (a seasonal Random Walk (RW) benchmark) is more accurate than half of the ML methods."
- **Key numbers:** one-step sMAPE — best ML (BNN) 8.17, MLP 8.39 vs. ARIMA 7.19, Comb 8.95. Computational complexity: GRNN 388.73 vs. Theta 1.70 (relative units). The six most accurate methods were all statistical.
- **IMPLICATION:** AgentML should default to comparing against Theta/Comb/ARIMA **per horizon** and surface compute cost alongside accuracy as a first-class column. **[SNIPPET]**

---

**F4. M5 Accuracy: Walmart scale, LightGBM winners — but only 7.5% of teams beat simple exponential smoothing**
- **YEAR:** 2022 · **SOURCE:** Makridakis, Spiliotis & Assimakopoulos, "M5 accuracy competition," *IJF* 38(4):1346–1364; special-issue intro for team counts
- **URL:** https://doi.org/10.1016/j.ijforecast.2021.11.013 · https://pmc.ncbi.nlm.nih.gov/articles/PMC9232271/
- **EVIDENCE:** "The fact that about 92.5% of the participating teams failed to beat ES_bu should not be overlooked." And: "many teams failed to choose the best method that they developed, probably due to misleading validation scores."
- **Key numbers:** 42,840 hierarchical series, 12 aggregation levels; 5,507 teams; final-evaluation benchmark survival: 48.4% beat Naive, 35.8% sNaive, **7.5% beat ES_bu (415 teams)**; had teams submitted their best-scoring forecasts, 12.2% would have beaten ES_bu. Winner: YJ_STU — equal-weighted combination of ~220 LightGBM models (Tweedie NLL), 22.4% better than ES_bu. First M competition where "all of the top-performing methods were both 'pure' ML approaches."
- **IMPLICATION:** AgentML's M5 wide-grid audits should hard-code Naive/sNaive/ES_bu rows and a **7.5%-prior gate**; walk-forward CV plan emitters should include a "select-your-final-model" audit comparing chosen-vs-best-fold submissions to catch the misleading-validation trap. **[SNIPPET]**

---

**F5. M5 Uncertainty: 9 quantiles, scaled pinball loss, LightGBM winner — and systematic overconfidence**
- **YEAR:** 2022 · **SOURCE:** "The M5 uncertainty competition," *IJF* 38(4):1365–1385
- **URL:** https://doi.org/10.1016/j.ijforecast.2021.10.009
- **EVIDENCE:** "Observe that regardless of the probability and aggregation levels, all interval forecasts exhibit some degree of overconfidence."
- **Key numbers:** 9 quantiles (0.005–0.995); metric = Weighted SPL (WSPL); of 769 teams evaluated, 22.6% beat ARIMA; winner used 126 LightGBM models (per quantile × aggregation level, forecast reconciliation); grand-average miscalibration ≈ **−4.6%** (90% intervals cover ~85.4%); worst case −15%; performance deteriorates monotonically toward granular levels.
- **IMPLICATION:** AgentML's pinball/WIS mandate is the industry-proven scoring path; extend with **per-level, per-quantile calibration reports**, overconfidence warnings, and non-Gaussian (Tweedie/quantile) model support. **[SNIPPET]**

---

**F6. M6 (financial forecasting, 2022–2023): markets barely beatable; wisdom of crowds wins; overconfidence documented**
- **YEAR:** 2023/2024 · **SOURCE:** "The M6 forecasting competition," *IJF* (2024); companion: "Avoiding overconfidence," *IJF* 2024
- **URL:** https://arxiv.org/abs/2310.13357 · https://doi.org/10.1016/j.ijforecast.2024.11.002
- **EVIDENCE:** "less than 25% of the teams managed to estimate the requested probabilities more precisely than the benchmark." Also: "about 60% of the participants realized negative returns."
- **Key numbers:** 100 assets (50 S&P 500 stocks + 50 ETFs); 12 rolling 4-week origins; only 3 teams beat the RPS benchmark in all 12 months; only 28% of the 163 teams completing all 12 rounds beat the equal-weighted benchmark. Key positive: "the averages of the forecasts submitted by the top performing teams… consistently outperform the forecasts made by the best performing participant" (wisdom of crowds).
- **IMPLICATION:** Ship an "efficient-market benchmark" for any probabilistic task, refusing to certify skill without beating it on rolling origins; promote **forecast ensembling** as a default recommendation. **[SNIPPET]**

### B. Accuracy measures: the MAPE/sMAPE trap

---

**F7. Hyndman & Koehler 2006: MASE origin; percentage/sMAPE measures are degenerate**
- **YEAR:** 2006 · **SOURCE:** Hyndman & Koehler, "Another look at measures of forecast accuracy," *IJF* 22(4):679–688
- **URL:** https://doi.org/10.1016/j.ijforecast.2006.03.001 · https://robjhyndman.com/papers/mase.pdf
- **EVIDENCE:** "we propose that the mean absolute scaled error become the standard measure for comparing forecast accuracy across multiple time series." And: "the sMAPE can take negative values although it is meant to be an 'absolute percentage error'."
- **Key numbers:** On M3's 231 method pairs, Wilcoxon tests on MASE found 49.4% significantly different vs. only 30.7% for sMAPE — MASE discriminates methods better.
- **IMPLICATION:** AgentML's **MAPE-trap gates** are on firm ground: gate MAPE on zero-containing data, promote MASE/RMSSE, warn that sMAPE is formally deprecated by its own critics. **[SNIPPET]**

---

**F8. Kim & Kim 2016: the exact MAPE criticism is zero-division; MAAPE proposed as the bounded fix**
- **YEAR:** 2016 · **SOURCE:** Sungil Kim (Samsung SDS) & Heeyoung Kim (KAIST), "A new metric of absolute percentage error for intermittent demand forecasts," *IJF* 32(3):669–679
- **URL:** https://doi.org/10.1016/j.ijforecast.2015.12.003
- **EVIDENCE:** "MAPE has the significant disadvantage that it produces infinite or undefined values for zero or close-to-zero actual values." The paper also proves MAAPE's penalty is asymmetric, noting "MAAPE is less biased than MAPE."
- **IMPLICATION:** AgentML's intermittency pathway should offer **MAAPE** alongside MASE; the MAPE-trap gate can cite this exact sentence. **[SNIPPET]**

---

**F9. FPP3 textbook: sMAPE formally rejected; percentage errors require a meaningful zero**
- **YEAR:** 2021 · **SOURCE:** *Forecasting: Principles and Practice*, Section 5.8 (fetched in full)
- **URL:** https://otexts.com/fpp3/tscv.html
- **EVIDENCE:** "Hyndman & Koehler (2006) recommend that the sMAPE not be used." And: "Another problem with percentage errors that is often overlooked is that they assume the unit of measurement has a meaningful zero."
- **IMPLICATION:** Quote FPP3 verbatim in the gates' documentation; implement skill-score-vs-seasonal-naïve; enforce pinball/Winkler/CRPS for distributional outputs. **[VERIFIED]**

### C. Evaluation design: rolling origins and time-series CV

---

**F10. Tashman 2000: the rolling-origin canon**
- **YEAR:** 2000 · **SOURCE:** Leonard J. Tashman, "Out-of-sample tests of forecasting accuracy: an analysis and review," *IJF* 16(4):437–450
- **URL:** https://doi.org/10.1016/S0169-2070(00)00065-0
- **EVIDENCE:** "the efficiency and reliability of out-of-sample tests can be improved by employing rolling-origin evaluations, recalibrating coefficients, and using multiple test periods."
- **Key numbers:** rolling-origin yields N(N+1)/2 forecasts vs. N for fixed-origin (4.5× for 8 test periods); MAPE at lead time 4 varied 3.1%→5.8% across test periods; "'peeking' at the held-out data while selecting the forecasting method pollutes the evaluation environment."
- **IMPLICATION:** AgentML's walk-forward CV plan emitters are the direct descendant: purge/embargo enforce no-peeking; recalibration at each origin must be the default; multi-origin evaluation should be default-on. **[SNIPPET]**

---

**F11. Time-series CV pitfalls: Hyndman's rolling-forecasting-origin recipe**
- **YEAR:** 2010 (blog) / 2012 (cited-only paper: Bergmeir & Benítez — covered by another agent; cited without evidence claims)
- **SOURCE:** Hyndman, "Why every statistician should know about cross-validation," blog (fetched in full); supporting: Ma & Fildes (M5 special issue) "argue against the use of single-origin evaluations for the final rankings in forecasting competitions," showing top M5-style global bottom-up solutions "do not produce robust forecasts across multiple evaluation windows."
- **URL:** https://robjhyndman.com/hyndsight/crossvalidation/ · https://pmc.ncbi.nlm.nih.gov/articles/PMC9232271/
- **EVIDENCE (blog):** "When the data are not independent cross-validation becomes more difficult as leaving out an observation does not remove all the associated information due to the correlations with other observations."
- **IMPLICATION:** AgentML's CV plan emitters should reject/hard-warn on shuffled K-fold plans for ordered data, and M5-style audits should score across **multiple evaluation windows**. **[VERIFIED] (blog + special issue)**

### D. Probabilistic scoring: pinball, WIS, and hub practice

---

**F12. Gneiting 2011: pinball loss is the only consistent loss for quantile forecasts**
- **YEAR:** 2011 · **SOURCE:** Tilmann Gneiting, "Making and Evaluating Point Forecasts," *JASA* 106(494):746–762
- **URL:** https://doi.org/10.1198/jasa.2011.r10138
- **EVIDENCE:** "this common practice can lead to grossly misguided inferences, unless the scoring function and the forecasting task are carefully matched." A scoring function "is consistent for a quantile if and only if it is generalized piecewise linear."
- **IMPLICATION:** AgentML's pinball/WIS mandate is theoretically mandated; the harness should **assert loss-metric alignment** (train loss ↔ evaluation functional) and block MSE-scored "quantile" submissions. **[SNIPPET]**

---

**F13. Bracher, Ray, Gneiting & Reich 2021: the WIS — proper, interpretable, CRPS-approximating**
- **YEAR:** 2021 · **SOURCE:** "Evaluating epidemic forecasts in an interval format," *PLoS Computational Biology* 17(8):e1008618
- **URL:** https://arxiv.org/abs/2005.12881 · https://doi.org/10.1371/journal.pcbi.1008618
- **EVIDENCE:** "the weighted interval score, which is a proper score that approximates the continuous ranked probability score."
- **Key details:** WIS = weighted average of interval scores + absolute error of the median; with K=11 intervals (23 quantiles — the COVID-19 Forecast Hub standard) WIS ≈ CRPS; decomposes into sharpness + over-/under-prediction penalties.
- **IMPLICATION:** Adopt the Hub's 23-quantile format as an interchange standard and implement WIS's **sharpness/over/under decomposition** in audit outputs. **[SNIPPET]**

---

**F14. Cramer et al. 2022 (PNAS): WIS in production — the ensemble was the only model that beat baseline everywhere**
- **YEAR:** 2022 · **SOURCE:** "Evaluation of individual and ensemble probabilistic forecasts of COVID-19 mortality in the United States," *PNAS* 119(15):e2113561119
- **URL:** https://www.pnas.org/doi/10.1073/pnas.2113561119
- **EVIDENCE:** "The COVIDhub-ensemble achieved a relative WIS of 0.61" — and "The ensemble approach was the only model that 1) outperformed the baseline forecast in every location."
- **IMPLICATION:** Compute **relative WIS vs. a baseline** (the MAPE-trap analog for distributions), encourage ensembling, and evaluate robustness per segment (location/level). **[SNIPPET]**

### E. Intermittent demand

---

**F15. Croston 1972 → Syntetos-Boylan: Croston's method is biased; SBA corrects it**
- **YEAR:** 1972 / 2001, 2005 · **SOURCE:** Croston, *Operational Research Quarterly* 23(3):289–303; Syntetos & Boylan, *IJPE* 71:457–466 (2001); Syntetos & Boylan, *IJF* 21(2):303–314 (2005)
- **URL:** https://doi.org/10.1016/j.ijforecast.2004.10.001 · https://doi.org/10.1016/s0925-5273(00)00143-2
- **EVIDENCE:** "Syntetos and Boylan (2001) showed that Croston's estimator is biased… therefore, Croston's method is biased." S&B 2005 conclusion: "The new method can be claimed to be the most accurate estimator for the 'faster intermittent' demand data investigated."
- **Key details:** SBA multiplies Croston's forecast by (1 − α/2), giving approximately unbiased forecasts; empirical test: 3,000 automotive SKUs; SBA best overall.
- **IMPLICATION:** AgentML's Croston/SBA recommendation logic is the literature-endorsed pair, with SBA as the **default**; scoring for these series must avoid percentage errors (F7/F8). **[SNIPPET]**

---

**F16. The SBC ADI/CV² classification and its later correction — the intermittency classifier has a precise lineage (and a known cutoff refinement)**
- **YEAR:** 2005 / 2006 · **SOURCE:** Syntetos, Boylan & Croston, *JORS* 56(5):495–503; Kostencko & Hyndman working note (2006)
- **URL:** https://link.springer.com/article/10.1057/palgrave.jors.2601841 · https://robjhyndman.com/papers/idcat.pdf
- **EVIDENCE:** Categories: "(i) smooth, with ADI < 1.32 and CV² < 0.49; (ii) erratic… ADI < 1.32 and CV² > 0.49; (iii) intermittent… ADI > 1.32 and CV² < 0.49; (iv) lumpy… ADI > 1.32 and CV² > 0.49." K&H: "use SBA whenever v > 2 − (3/2)p" with the exact limit "giving p = 4/3 (not 1.32 as given by SBC)."
- **IMPLICATION:** AgentML's classification is well-founded, but should implement the **K&H refined rule (SBA unless v ≤ 2 − 1.5p)** as an option, expose quadrant plots (ADI × CV²), and treat "lumpy" as the hard case where MAPE-type metrics must be explicitly waived. **[SNIPPET]**

### F. Hierarchical forecasting & reconciliation

---

**F17. MinT (Wickramasuriya, Athanasopoulos & Hyndman 2019): reconciliation beats bottom-up/top-down, with a closed form**
- **YEAR:** 2019 · **SOURCE:** *JASA* 114(526):804–819
- **URL:** https://doi.org/10.1080/01621459.2018.1448825 · https://robjhyndman.com/papers/MinT.pdf
- **EVIDENCE:** "applying forecast reconciliation should always be preferred, and approaches that use limited information such as bottom-up or top-down should be avoided."
- **Key details:** Ŵ estimation options include OLS, WLS variance/structure scaling, full covariance, and **shrinkage** — the shrinkage variant performed best in simulations and the Australian-tourism empirical study (555 series).
- **IMPLICATION:** AgentML's hierarchical coherence checks should move beyond *checking* to **fixing**: implement MinT with at least OLS/WLS-var/WLS-struct/shrink estimators, default to shrink, and report per-level accuracy deltas. **[SNIPPET]**

---

**F18. FPP3 Chapter 11: coherence is a hard requirement; all top-down methods are biased**
- **YEAR:** 2021 · **SOURCE:** Hyndman & Athanasopoulos, *FPP3*, Ch. 11 (fetched in full)
- **URL:** https://otexts.com/fpp3/hierarchical-forecasting.html
- **EVIDENCE:** "no top-down method satisfies this constraint, so all top-down approaches result in biased coherent forecasts." And: "Reconciling the base forecasts using OLS and MinT results in more accurate forecasts compared to the bottom-up approach."
- **Key numbers (Table 11.2, Australian tourism test set):** all-series MASE — base 1.04, bottom-up 1.08, OLS 1.03, **MinT 0.98**; Total-level RMSE — base 1720.72, bottom-up 3071.11, MinT 2157.55.
- **IMPLICATION:** Verify unbiasedness conditions (SGS = S), support reconciled *probabilistic* forecasts via per-path reconciliation, and keep bottom-up only as an explicit, warned choice. **[VERIFIED]**

### G. ML vs statistical, 2023–2026: the complexity audit

---

**F19. Zeng et al. 2023 (DLinear): one linear layer beats all LTSF Transformers; "Repeat" beats them on Exchange-Rate**
- **YEAR:** 2023 · **SOURCE:** "Are Transformers Effective for Time Series Forecasting?", *AAAI* 37(9):11121–11128
- **URL:** https://arxiv.org/abs/2205.13504
- **EVIDENCE:** "LTSF-Linear surprisingly outperforms existing sophisticated Transformer-based LTSF models in all cases, and often by a large margin" — "by 20%∼50%." Also: "the nature of the permutation-invariant self-attention mechanism inevitably results in temporal information loss."
- **Key numbers:** ETTm2 h=720: DLinear MSE 0.397 vs. Informer 3.379; naive Repeat "outperforms all Transformers on Exchange-Rate (around 45%)".
- **IMPLICATION:** Keep a **DLinear/Linear + naive Repeat** row in every benchmark grid (trivial cost, maximal humiliation value); demand attention/Transformer backends justify themselves per-dataset against these baselines. **[SNIPPET]**

---

**F20. N-BEATS (2020) and N-HiTS (2023): the credible DL wins — ensembles, cross-learning, and 50× cheaper long-horizon accuracy**
- **YEAR:** 2020 / 2023 · **SOURCE:** Oreshkin et al., ICLR 2020 (arXiv 1905.10437); Challu et al., *AAAI*-23 (arXiv 2201.12886)
- **URL:** https://arxiv.org/abs/1905.10437 · https://arxiv.org/abs/2201.12886
- **EVIDENCE (N-BEATS):** "improving forecast accuracy by 11% over a statistical benchmark and by 3% over last year's winner of the M4 competition." **N-HiTS**: "N-HiTS provides an average accuracy improvement of almost 20% over the latest Transformer architectures" while cutting computation ~50×.
- **IMPLICATION:** Route "deep learning" traffic toward global/ensembled N-BEATS/N-HiTS-style pipelines with documented cross-learning, rather than per-series neural fits; cite N-HiTS's 50× compute saving when users request long-horizon Transformers. **[VERIFIED] (N-HiTS abstract)**

---

**F21. Tan et al., NeurIPS 2024: remove the LLM from LLM-based forecasters and accuracy improves**
- **YEAR:** 2024 · **SOURCE:** "Are Language Models Actually Useful for Time Series Forecasting?", NeurIPS 2024 (spotlight); arXiv 2406.16964
- **URL:** https://arxiv.org/abs/2406.16964
- **EVIDENCE:** "removing the LLM component or replacing it with a basic attention layer does not degrade forecasting performance—in most cases, the results even improve!"
- **Key numbers:** across 13 datasets × 2 metrics, ablations beat Time-LLM in 26/26 cases; parameter counts: Time-LLM 6,651.82M vs. ablation 0.55M; Weather training: 3,003 min vs. 2.17 min for ablations.
- **IMPLICATION:** Hard-block LLM-based forecasting backends unless they clear the same benchmark gates as everyone else (F19's linear baselines + F1's Comb) — the burden of proof now demonstrably sits with the complex model. **[SNIPPET]**

---

**F22. Foundation-model forecasting (Chronos/TimesFM/Moirai), 2024–2025: useful but inconsistent, with a data-leakage caveat**
- **YEAR:** 2024–2025 · **SOURCE:** GIFT-Eval (arXiv 2410.10393); TSFM-Bench (KDD 2025); building-energy TSFM study (arXiv 2506.11250); onTime benchmark (MDPI Make 2025)
- **URL:** https://arxiv.org/abs/2410.10393 · https://dl.acm.org/doi/10.1145/3711896.3737442
- **EVIDENCE:** GIFT-Eval: "pre-training datasets of TimesFM, Chronos, and Moirai exhibit partial data leakage issues." TSFM-Bench: "no single model consistently outperforms others across all datasets." Building-energy: "TSFMs exhibit limited generalizability, performing only marginally better than statistical models on unseen datasets."
- **IMPLICATION:** Treat zero-shot foundation models as *another candidate row* in the wide-grid audit, never a privileged default; run them through the same pinball/WIS + benchmark-relative gates; prefer leakage-aware benchmarks when quoting their performance. **[SNIPPET]**

---

## Top 5 AgentML Studio Opportunities (ranked by evidence)

1. **Benchmark-relative certification gates ("the 7.5% rule").** No model ships unless it beats Naive/sNaive/ES_bu/Comb on rolling-origin evaluation with MASE/RMSSE < 1-style evidence. *Evidence:* M5 — 92.5% of teams failed to beat simple ES (F4); M4 — all pure ML below Comb (F2); PLOS 2018 — ML dominated (F3); M6 — <25% beat an equal-probability benchmark (F6); Kolassa's explicit "7.5% prior probability" framing (F4). This turns AgentML's existing MAPE-trap gates into a general *baseline-trap* gate family — the single highest-leverage differentiator the competition literature points to.

2. **Close the validation-selection loop: multi-origin scoring + submission-drift detection.** Emit walk-forward plans with recalibration and multiple evaluation windows; flag when the chosen model's CV-selected submission underperforms the team's own best fold. *Evidence:* M5 teams "failed to choose the best method… due to misleading validation scores" (F4); Tashman's rolling-origin + multiple-test-periods canon (F10); Ma & Fildes' single-origin critique (F11). Directly strengthens AgentML's purge/embargo CV emitters with a selection-integrity audit competitors don't have.

3. **Probabilistic mandate, upgraded: WSPL/WIS + per-level calibration + ensembling.** Keep pinball/WIS as the mandated metric (it was M5-Uncertainty's official WSPL and the COVID Hub's WIS), add coverage/miscalibration reporting per aggregation level and per quantile, sharpness/over-/under-prediction decomposition, relative-WIS baseline normalization, and default ensembling. *Evidence:* M5-U's −4.6% grand overconfidence and −15% worst case (F5); Bracher's WIS≈CRPS decomposition (F13); Cramer's relative WIS 0.61 with ensemble-only robustness (F14); Gneiting's loss-functional consistency requirement (F12); M6's wisdom-of-crowds result (F6).

4. **From coherence *checks* to MinT *reconciliation*.** Add MinT (OLS/WLS-var/WLS-struct/shrink) with per-level accuracy reporting and probabilistic reconciliation via per-sample-path projection, defaulting to shrinkage, warning on any top-down use. *Evidence:* "reconciliation should always be preferred" (F17); "all top-down approaches result in biased coherent forecasts" (F18); M5-U winner reconciled levels (F5); MinT's documented all-series MASE 0.98 vs. base 1.04 (F18).

5. **Intermittency-aware scoring + routing refinement.** Keep the Syntetos-Boylan ADI/CV² classifier and Croston/SBA recommendations, but (a) default to SBA with the Kostencko-Hyndman refined rule (SBA unless v ≤ 2 − 1.5p), (b) score intermittent series with MASE/MAAPE (never MAPE — F7/F8), and (c) for lumpy demand, require Tweedie/quantile objectives as the M5 winners did. *Evidence:* S&B 2005 SBA superiority on 3,000 SKUs (F15); SBC cutoffs and their refinement (F16); Kim & Kim's zero-division proof (F8); M5 winners' Tweedie LightGBM on zero-inflated retail data (F4/F5).

*(Runner-up: complexity governance — auto-insert DLinear/naive-Repeat baselines (F19), tax LLM-based backends with burden-of-proof gates (F21), and benchmark foundation models leakage-aware (F22) — folds naturally into Opportunity 1's gate family.)*

---

## Sources (all URLs)

**M-competitions**
- M4 results 2018: https://doi.org/10.1016/j.ijforecast.2018.06.001
- M4 full paper 2020: https://doi.org/10.1016/j.ijforecast.2019.04.014
- M4 conclusions 2019: https://doi.org/10.1016/j.ijforecast.2019.05.006
- M5 Accuracy 2022: https://doi.org/10.1016/j.ijforecast.2021.11.013 · https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf
- M5 Uncertainty 2022: https://doi.org/10.1016/j.ijforecast.2021.10.009
- M5 special issue intro: https://doi.org/10.1016/j.ijforecast.2022.04.005 · https://pmc.ncbi.nlm.nih.gov/articles/PMC9232271/
- PLOS ONE concerns 2018: https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0194889
- M6 2024 IJF: https://arxiv.org/abs/2310.13357 · https://doi.org/10.1016/j.ijforecast.2024.11.002
- M6 overconfidence 2024: https://doi.org/10.1016/j.ijforecast.2024.10.001
- M6 benchmarking 2024: https://arxiv.org/abs/2406.19105

**Accuracy measures**
- Hyndman & Koehler 2006: https://doi.org/10.1016/j.ijforecast.2006.03.001 · https://robjhyndman.com/papers/mase.pdf
- Kim & Kim 2016: https://doi.org/10.1016/j.ijforecast.2015.12.003
- FPP3 ch.5: https://otexts.com/fpp3/tscv.html

**Evaluation design / CV**
- Tashman 2000: https://doi.org/10.1016/S0169-2070(00)00065-0
- Hyndman CV blog 2010: https://robjhyndman.com/hyndsight/crossvalidation/
- (Cite-only, other agent's scope) Bergmeir & Benítez 2012, *Information Sciences* 191:192–213.

**Probabilistic scoring**
- Gneiting 2011: https://doi.org/10.1198/jasa.2011.r10138 · https://arxiv.org/abs/0912.0902
- Bracher et al. 2021: https://arxiv.org/abs/2005.12881 · https://doi.org/10.1371/journal.pcbi.1008618
- Cramer et al. 2022: https://www.pnas.org/doi/10.1073/pnas.2113561119

**Intermittent demand**
- Syntetos & Boylan 2001: https://doi.org/10.1016/s0925-5273(00)00143-2
- Syntetos & Boylan 2005: https://doi.org/10.1016/j.ijforecast.2004.10.001
- Attribution comment 2005: https://doi.org/10.1016/j.ijforecast.2005.09.001
- SBC categorization 2005: https://link.springer.com/article/10.1057/palgrave.jors.2601841
- Kostencko & Hyndman 2006: https://robjhyndman.com/papers/idcat.pdf
- Solis et al. context: http://www.msc-les.org/proceedings/mas/2014/MAS2014_205.pdf

**Hierarchical forecasting**
- Wickramasuriya et al. 2019 (MinT): https://doi.org/10.1080/01621459.2018.1448825 · https://robjhyndman.com/papers/MinT.pdf
- FPP3 ch.11: https://otexts.com/fpp3/hierarchical-forecasting.html

**Modern ML evidence**
- DLinear / Zeng et al. 2023: https://arxiv.org/abs/2205.13504
- N-BEATS: https://arxiv.org/abs/1905.10437
- N-HiTS: https://arxiv.org/abs/2201.12886
- Tan et al. NeurIPS 2024: https://arxiv.org/abs/2406.16964
- GIFT-Eval: https://arxiv.org/abs/2410.10393
- TSFM-Bench (KDD 2025): https://dl.acm.org/doi/10.1145/3711896.3737442
- Building-energy TSFMs: https://arxiv.org/pdf/2506.11250
- Zero-shot industrial benchmark: https://icosys.ch/wp-content/papercite-data/pdf/pasquier16149.pdf
- onTime MDPI benchmark: https://www.mdpi.com/2813-0324/11/1/32
