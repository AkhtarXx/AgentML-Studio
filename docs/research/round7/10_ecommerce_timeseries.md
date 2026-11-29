# L10 - E-commerce / experimentation and time-series forecasting: failure modes, evidence, and what our harnesses do or miss
Collected: 2026-11-26/27 · Agent: L10-ecommerce-timeseries · Sources opened: ~48 (papers/pages/GitHub issues/HN threads actually read) · Searches run: 8 (4 before the budget limit, 4 after reset; 4 more were refused in between) · Findings: 38

Method note: every "Verified: yes" was read in this session (abstract pages, PDF text extracted locally, GitHub API pages). Where only an abstract was read I say "abstract only". Practitioner-thread evidence is the weak spot of this lane.

## Top takeaways (ranked by impact on our project)
1. **Our SRM gate is standard in spirit but weak in two places.** Fabijan (KDD'19) reports ~6% of Microsoft experiments with SRM and diagnoses it via 25 root causes and 10 rules of thumb; our gate only halts. The "one arm <20% or >80% of sample rows" shortcut is invented (rows are not randomization units), and p<0.001 is one of several thresholds in use (Statsig warns at p<0.01).
2. **Our bot-gate remediation ("filter bots before funnel denominators") can itself cause SRM.** Fabijan documents exactly that (MSN carousel: most-engaged treatment users classified as bots, result flipped). Booking.com fixes bot status at first exposure. Soften the remediation: filter on pre-exposure signals only, compare per-arm bot rates.
3. **Foundation-model leakage is now documented and quantified (2025-2026).** Only 6% of 401 datasets across 22 TSFMs never appeared in some model's pretraining; a 2026 follow-up shows a "later test set" still keeps domain familiarity. The harness must not let an agent claim "zero-shot FM beats baseline" without a temporal-barrier/pretraining-overlap caveat.
4. **M5's actual finding is more nuanced than "LightGBM wins".** Top ML beat the best statistical benchmark by 22.4%, but only 7.5% of 2,666 teams beat it, and at the lowest (intermittent) level the gain was ~3%. Our "MASE<1 and RMSSE<1 vs seasonal naive" is a low bar; ETS/ARIMA is the practical benchmark.
5. **We suggest sMAPE as a MAPE substitute; Hyndman (FPP3) says sMAPE is not recommended either.** Remove sMAPE from the zero-demand remediation; keep MASE/RMSSE/WAPE.
6. **BG/NBD: the reference Python library (lifetimes) is archived (2024-06-28) with a long tail of convergence-failure issues.** Our home-grown coordinate-descent fitter has no external reference check and no holdout-validation gate; common failure modes (short calibration window, line items counted as orders, frequency-monetary correlation for Gamma-Gamma) deserve gates.
7. **Experiment checks the literature treats as standard that we lack:** A/A tests, novelty/primacy and trigger-day effects (LinkedIn: 4 bias types), CUPED covariate must be pre-exposure, peeking inflation (26.1% FPR in a classic example), marketplace interference.
8. **Stockout (censored-demand) handling is thin.** Our playbook treats stockouts as "outlier spikes"; zeros from stockouts are censored demand. No primary source opened (UNVERIFIED), flagged as a code-reading finding.
9. **Benchmark practice has moved to skill scores with bootstrap CIs over many tasks** (fev-bench 100 tasks; GIFT-Eval 23 datasets/144k series). A single MASE per dataset is below the community standard.
10. **Hierarchical advice should be "benchmark OLS/WLS/MinT", not "use MinT".** FPP3's own examples: MinT best in one (MASE 0.90 vs bottom-up 1.84), OLS best RMSE in another.

## Findings

### F1 - SRM is common (~6% at Microsoft) and is a symptom with 25 catalogued root causes
- Year / type: 2019 paper (KDD'19)
- Source: Fabijan, Gupchup, Gupta, Omhover, Qin, Vermeer, Dmitriev, "Diagnosing Sample Ratio Mismatch in Online Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners", https://exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf  Verified: yes (full text read)
- Evidence: Mixed-method study at Microsoft, Booking.com, Outreach.io, Online Dialog; >10,000 historical experiments, 14 interviews. "approximately 6% of experiments at Microsoft exhibit an SRM"; a product running ten thousand experiments a year sees at least one SRM per day. Cites LinkedIn ~10% of triggered analyses with SRM. Taxonomy: 25 causes by experiment stage.
- Pain point / failure mode: Ignoring an SRM without root cause can ship a bad change or kill a good one.
- Implication: Keep ECM-GATE-03 as blocker; add a "diagnosis" block listing stage taxonomy (assignment / execution / log-processing / triggering) so the agent can reason, not just stop.

### F2 - SRM diagnosis has ten rules of thumb we do not encode
- Year / type: 2019 paper
- Source: same as F1, Section 6.  Verified: yes
- Evidence: Check severity (extreme ratio => affects most users in one arm), engagement of affected users, frequency of SRM across experiments (many => systemic), examine an A/A, compare downstream pipeline stages, compare two data pipelines. Some SRMs are themselves a treatment effect (faster page load logs more events).
- Pain point / failure mode: A binary pass/fail tells the agent nothing about what to fix.
- Implication: New finding fields: ratio severity bucket, "SRM may be an outcome of treatment (telemetry/latency)", recommended next-check list. Prose-only, cheap.

### F3 - Bot filtering after exposure causes SRM (MSN carousel); our remediation text may mislead
- Year / type: 2019 paper
- Source: Fabijan et al. Sections 5.3/5.6.  Verified: yes
- Evidence: Most-engaged treatment users crossed a bot-detection engagement threshold and were removed; after correction the result flipped and the feature shipped. Booking.com determines bot status at first exposure and disallows later changes. Recommends monitoring how many users are filtered out as bots.
- Pain point / failure mode: "Filter out bots" is not neutral; behaviour-based bot flags are post-treatment variables.
- Implication: ECM-GATE-05 remediation: "filter only by pre-exposure/user-agent/IP signals; report bot share per arm; never drop by in-experiment engagement". We already have `_bot_asymmetry_diagnosis`; make the remediation consistent with it.

### F4 - eBay automates randomization validation (PSI) plus sequential SRM
- Year / type: 2022 paper
- Source: Nie, Zhang, Xu, Yuan, "Ensure A/B Test Quality at Scale with Automated Randomization Validation and SRM Detection", https://arxiv.org/abs/2208.07766  Verified: abstract only
- Evidence: eBay runs hundreds of tests daily; PSI for randomization validation, sequential analysis for SRM ("sample delta") to reduce false alarms.
- Pain point / failure mode: One end-of-test chi-square on huge N flags trivial deviations; repeated SRM looks inflate false alarms.
- Implication: We already compute PSI elsewhere; reuse for pre-experiment covariate balance between arms. Document that our SRM is a one-shot fixed-horizon test.

### F5 - SRM threshold is not universal; our <20%/>80% row-share heuristic is invented
- Year / type: product docs + code reading
- Source: Statsig docs https://docs.statsig.com/experiments-plus/monitoring/srm (Verified: yes, partial: shades p<0.01 as warning/fail, links elsewhere for exact thresholds); Vermeer SRM checker https://github.com/lukasvermeer/srm (Verified: yes: README gives no threshold); our `services/ecommerce_harness/playbooks.py` ECM-GATE-03.
- Evidence: Statsig warns below 0.01 depending on severity. Our gate uses p<0.001 (I did NOT open Kohavi's book to confirm that value - UNVERIFIED) plus a "<20% or >80% of sample rows" shortcut on sample rows, which are rows, not assigned users.
- Pain point / failure mode: Row-level split in a sample is not the randomization-unit split; heavy users or sampling bias give false or missed SRM.
- Implication: Prefer the `arm_counts` path; label the row-share heuristic "advisory/low confidence"; expose threshold as a documented parameter.

### F6 - LinkedIn: four common biases in online experiments; we cover only SRM-like ones
- Year / type: 2018 paper
- Source: Chen, Liu, Xu, "Automatic Detection and Diagnosis of Biased Online Experiments", https://arxiv.org/abs/1808.00114  Verified: abstract only
- Evidence: By mining history they found four causes: design-imposed bias, self-selection bias, novelty effect, trigger-day effect; built automatic detection.
- Pain point / failure mode: Effect estimates drift with exposure day or self-selected exposure even when SRM passes.
- Implication: If timestamp + arm columns exist, add a cheap "effect by exposure-day / first-exposure cohort" finding; otherwise state the limit.

### F7 - Novelty and primacy effects can be estimated with difference-in-differences
- Year / type: 2021 paper
- Source: Sadeghi, Gupta, Gramatovici, Lu, Ai, Zhang, "Novelty and Primacy: A Long-Term Estimator for Online Experiments", https://arxiv.org/abs/2102.12893  Verified: abstract only
- Evidence: Novelty (initial appeal fades) and primacy (engagement grows with adoption) bias short-run estimates; DiD observational estimator applied at Microsoft with higher power than the experimental method; limitations when other treatment-time interactions exist.
- Implication: Doc claim: "lift in a short window may not persist"; optional finding comparing week-1 vs later lift when data allow.

### F8 - Peeking: always-valid inference and the classic 26.1% false-positive example
- Year / type: paper + blog
- Source: Johari, Pekelis, Walsh, "Always Valid Inference", https://arxiv.org/abs/1512.04922 (abstract only); Evan Miller, "How Not To Run an A/B Test", https://www.evanmiller.org/how-not-to-run-an-ab-test.html (Verified: yes)
- Evidence: Johari et al.: standard p-values "wholly unreliable" under endogenous stopping. Miller: stopping at first 5% significance in a no-effect test gives 26.1% false positives; keeping 5% with 10 peeks needs nominal ~1.0%.
- Pain point / failure mode: Dashboards that show significance continuously.
- Implication: Our ECM-GATE-03 remediation (mSPRT/always-valid) is standard. No new gate from a static table unless `look_count` metadata is supplied; add as optional.

### F9 - CUPED: ~50% variance reduction at Bing, but the covariate must be pre-exposure
- Year / type: 2013 paper
- Source: Deng, Xu, Kohavi, Walker, "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data", https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf  Verified: yes (PDF text)
- Evidence: Variance reduction of about 50% on Bing, equivalent to halving traffic or duration; notes users with missing pre-experiment data.
- Pain point / failure mode: A covariate measured after assignment biases the estimate; new users get no adjustment.
- Implication: Our playbook offers CUPED uplift: add a check that the declared covariate is dated before first exposure, and report the share of units with no pre-period.

### F10 - CUPAC (ML-predicted covariates, DoorDash)
- Source: DoorDash engineering blog - fetch failed (host not resolvable)  Verified: UNVERIFIED
- Implication: Pointer only; no numbers claimed.

### F11 - Marketplace interference biases A/B results; right randomization depends on market balance
- Year / type: 2020 paper
- Source: Johari, Li, Liskovich, Weintraub, "Experimental Design in Two-Sided Platforms: An Analysis of Bias", https://arxiv.org/abs/2002.05670  Verified: abstract only
- Evidence: Customer-side randomization unbiased in demand-constrained markets, biased in supply-constrained ones; listing-side the opposite; two-sided randomization lowers bias. "good experimental design depends on market balance."
- Implication: Not detectable from a table. Add a standing caveat in e-commerce experiment findings (shared inventory, coupons, ranking => user-level randomization may be biased).

### F12 - Bots are ~half of web traffic (vendor claim)
- Year / type: 2025 vendor report
- Source: Imperva 2025 Bad Bot Report landing page, https://www.imperva.com/resources/resource-library/reports/2025-bad-bot-report/  Verified: yes (landing page only)
- Evidence: Automated traffic 51% of web traffic (first time in a decade above human); bad bots 37%. No e-commerce-specific statistics on the page.
- Pain point / failure mode: Bot share in analytics is large; user-agent lists miss sophisticated bots.
- Implication: ECM-GATE-05's UA list and "events/min >300 or >=500 events" cutoffs are our own heuristics (no source); label them so. Do not quote 51% as neutral evidence.

### F13 - MMM/attribution: selection bias from ad targeting; calibrate with experiments
- Year / type: 2018 paper + open-source tool
- Source: Chen et al. (Google), "Bias Correction For Paid Search In Media Mix Modeling", https://arxiv.org/abs/1807.03292 (abstract only); Google Meridian README https://github.com/google/meridian (mentions calibration with experiments/priors, no limitations discussion); Google "Challenges and Opportunities in MMM" page (abstract names no specifics)  Verified: partial
- Evidence: Ads are targeted so naive observational ROAS is biased; back-door-criterion correction approximately matched randomized experiments in case studies.
- Implication: No MMM module; do not add. Doc claim: channel ROI from aggregate spend is not causal without lift-test calibration.

### F14 - BG/NBD fits fail to converge in the reference library; library archived
- Year / type: GitHub issues
- Source: lifetimes issues #259, #262, #335, #336, #396, #419, #435, #414 via GitHub search API and https://github.com/CamDavidsonPilon/lifetimes/issues/414  Verified: yes
- Evidence: Repeated "ConvergenceError: try a larger penalizer" reports 2019-2021; #335 needed manual `tol`; #435 recency>T ValueError for one fitter though the data fitted in another. Thread #414 (Feb 2021): repo archived by owner 2024-06-28; maintainer's last comment Jan 2023; successor effort merged into pymc-marketing (PyMC Labs).
- Pain point / failure mode: BG/NBD on real data is fragile; the canonical library is unmaintained.
- Implication: Our fitter (log coordinate descent + hand-rolled hyp2f1) has no reference check. Add a regression test vs pymc-marketing/lifetimes on UCI Online Retail and emit a convergence/flat-likelihood warning. Any "use lifetimes" advice -> pymc-marketing.

### F15 - Known BG/NBD setup pitfalls (secondary sources, not individually opened)
- Year / type: blogs/docs aggregated in a search summary
- Source: TDS, Databricks, mcpanalytics, lifetimes docs as listed in the search result  Verified: UNVERIFIED per item
- Evidence (as reported): short calibration window leaves dropout unidentified; line items counted as orders inflate frequency; including first purchase; BG/NBD ties dropout and frequency unlike Pareto/NBD; Gamma-Gamma assumes ~zero monetary-frequency correlation; contractual settings need BG/BB; `lifetimes` evaluation breaks if calibration and holdout overlap.
- Implication: Testable from a table: order-vs-line-item grain, Pearson(frequency, monetary) shown beside Gamma-Gamma (we have `_pearson_corr`; confirm it is surfaced), calibration span warning. Confirm against Fader/Hardie primary papers before documenting.

### F16 - 2026 work on non-Poisson BTYD
- Source: Ghosh & Schein, "Scalable Amortized Variational Inference for Non-Poisson Buy-'Til-You-Die Models", https://arxiv.org/pdf/2608.19022 (Aug 2026)  Verified: title/authors/date only (PDF unreadable by tool); a search-summary claim that lifetime recovery degrades when most customers remain alive is UNVERIFIED
- Implication: No action; shows the Poisson-purchase assumption is a live critique.

### F17 - M5: ML won, but few teams beat simple statistical benchmarks and gains vanish at the intermittent bottom level
- Year / type: 2022 paper
- Source: Makridakis, Petropoulos, Spiliotis, "The M5 competition: Conclusions", IJF 38(4), https://purehost.bath.ac.uk/ws/portalfiles/portal/233855891/IJF_2022_M5_Conclusions_post_print_.pdf  Verified: yes (full text)
- Evidence: Accuracy track: top ML 22.4% better than best statistical benchmark (exp. smoothing); uncertainty track 24.6% over ARIMA. Improvement 53% top level, ~31% middle, ~3% lowest. Of 2,666 accuracy teams: 48.4% beat Naive, 35.8% beat sNaive, 7.5% beat the best statistical benchmark. Winner was a senior undergraduate with little forecasting experience using LightGBM. Cites Kolassa: top method beat the benchmark on 58.5% of series by MSE; compare against "simple benchmarks".
- Pain point / failure mode: Most complex pipelines lose to ETS; gains concentrate at aggregate levels.
- Implication: Raise the TS evaluation bar: benchmark vs ETS/ARIMA, not only seasonal naive; report per-hierarchy-level skill; add these numbers to our M5 insight text. (A web-search summary said ">14% top-50, >20% top-5"; I used the paper's 22.4%.)

### F18 - M6: consistently beating the market was very hard; forecasts barely linked to decisions
- Year / type: 2023 paper
- Source: Makridakis, Spiliotis, Hollyman, Petropoulos, Swanson, Gaba, https://arxiv.org/abs/2310.13357  Verified: abstract only
- Evidence: Live evaluation on 100 assets; relative-performance forecasting hard; limited connection between forecasts and investment decisions; crowd wisdom and risk models helped.
- Implication: Supports existing "overlapping return targets / low SNR" caution; no new gate.

### F19 - Hyndman: MAPE breaks at zero; sMAPE not recommended; MASE is the default
- Year / type: textbook + 2006 article
- Source: FPP3 sec. 5.8 https://otexts.com/fpp3/accuracy.html (Verified: yes); Hyndman, "Another Look at Forecast-Accuracy Metrics for Intermittent Demand", Foresight 2006, https://robjhyndman.com/papers/foresight.pdf (Verified: yes, PDF text)
- Evidence: Percentage errors infinite/undefined at zero, extreme near zero, penalise negative errors more; sMAPE "not recommended either"; with intermittent data MAPE is impossible; only MASE always defined (but see F20).
- Implication: TS_GATE_04 remediation lists sMAPE as a fix and playbook 6's title lists sMAPE: remove/qualify.

### F20 - MASE edge case on zero-heavy training windows (my inference)
- Source: FPP3 MASE definition (scale = in-sample naive MAE) Verified: yes; the edge case is inference
- Evidence: If a series' training window is constant (e.g. all zeros), scale is 0 and MASE is undefined.
- Implication: Check our MASE/RMSSE helper handles zero scale (flag/skip) and never feeds inf/NaN into an aggregate.

### F21 - Time-series CV: preserve order; random K-fold wrong for non-stationary series, not universally
- Year / type: textbook + paper
- Source: FPP3 rolling forecasting origin (Verified: yes); Cerqueira, Torgo, Mozetic, https://arxiv.org/abs/1905.11744 (abstract only)
- Evidence: On 62 real + 3 synthetic series, CV variants fine for stationary series; for non-stationary data "the most accurate estimates are produced by out-of-sample methods that preserve the temporal order".
- Pain point / failure mode: Real risk is leakage via overlapping targets/lag features, not only fold shuffling.
- Implication: TS_GATE_03 fires only on declared `cv_strategy` metadata or leak-named columns (`future_`, `leaked_`) - a weak, largely invented trigger. Keep as documentation gate; add an overlap/embargo check (target horizon vs split gap). `_build_cv_plan` exists; surface the embargo.

### F22 - Forecast-evaluation pitfalls guide for ML practitioners
- Source: Hewamalage, Ackermann, Bergmeir, https://arxiv.org/abs/2203.10716  Verified: abstract only (data partitioning, error measures, statistical testing)
- Implication: Cite for "choose error measure by data characteristics"; confirm leakage items in full text before citing specifics.

### F23 - Hierarchical reconciliation: MinT better on average, not always
- Year / type: textbook
- Source: FPP3 ch. 11, https://otexts.com/fpp3/reconciliation.html  Verified: yes
- Evidence: Top-down gives biased coherent forecasts even from unbiased base forecasts; bottom-up weakest in both examples (prison: MinT total MASE 0.90 vs 1.84 bottom-up); tourism: OLS lowest RMSE 43.19 vs MinT 45.61; MinT "more accurate on average, though not guaranteed".
- Implication: TS_GATE_08 remediation: soften to "evaluate bottom-up/OLS/WLS/MinT on a rolling origin".

### F24 - TSFM leakage: only 6% of 401 datasets never seen by any of 22 models
- Year / type: 2025-26 paper
- Source: Meyer et al., "Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges", https://arxiv.org/abs/2510.13654  Verified: yes (HTML, first 100k chars)
- Evidence: Lineage of 22 TSFMs through Jan 2026; one model's pretraining set is another's test set (Australian Electricity Demand; Solar Alabama in GIFT-Eval test and in TinyTimeMixer/Lag-Llama pretraining). Indirect temporal leakage via correlated series in the same period (COVID). Madrid transport MAE 248.24 with overlap vs 439.14 without (~43%); authors' COVID stock experiment: 7 of 484 leaked series cut crash-period MAE 190 vs 217. Proposes a model-aware hard temporal barrier t+1.
- Implication: Doc claim: any FM benchmark claim needs pretraining lineage and a temporal barrier. Gate on declared model+dataset names is high-maintenance; prefer a caveat.

### F25 - TSFMAudit: leakage prevalence ~9% to 96% by model (proxy labels)
- Year / type: May 2026 preprint
- Source: Li et al., https://arxiv.org/html/2605.26161  Verified: yes (first 100k chars)
- Evidence: Table 1, 137 datasets: Chronos 13.9%, TiRex 13.9%, TimesFM2.0 8.8%, Kairos 85.4%, Moirai2 85.4%, Moirai1 96.4%. Labels are documented-source proxies, not ground truth; abstract says 187 datasets, body uses 137.
- Implication: Indicative only; leakage differs hugely per model, so blanket claims either way are wrong.

### F26 - A post-release test set still leaves domain familiarity
- Year / type: Sept 2026 preprint
- Source: Moghadasi & Ghaderi, https://arxiv.org/abs/2609.10357  Verified: abstract only
- Evidence: 13 forecasters (4 classical, 3 per-dataset, 6 pretrained), 7 dataset groups published after the last model release: pretrained won 5 of 7; daily exchange rates indistinguishable from seasonal naive; best gain 28% lower MASE (weekly Wikipedia pageviews).
- Implication: FM advantage is domain-dependent; keep naive/ETS baselines mandatory.

### F27 - Chronos's own claim is modest outside its training corpus
- Source: Ansari et al., https://arxiv.org/abs/2403.07815  Verified: abstract only
- Evidence: 42 datasets; "significantly outperform" on in-corpus datasets; zero-shot "comparable and occasionally superior" to task-specific models.
- Implication: Docs: say FMs are "competitive zero-shot", not "better".

### F28 - Benchmark practice now: many tasks, skill scores, bootstrap CIs
- Year / type: 2024-2025 papers
- Source: GIFT-Eval https://arxiv.org/abs/2410.10393 (23 datasets, >144k series, 177M points, 17 baselines, "non-leaking pretraining dataset"); fev-bench https://arxiv.org/abs/2509.26468 (100 tasks, 46 with covariates, bootstrapped CIs, win rates/skill scores); Chronos-2 https://arxiv.org/abs/2510.15821 (self-reported SOTA)  Verified: abstracts only; none state how leakage is checked
- Evidence: fev-bench authors argue common aggregations lack statistical rigour so gaps may be noise.
- Implication: Add skill score vs baseline and spread across rolling windows to our output.

### F29 - LLM-based forecasters add nothing over simple encoders (NeurIPS'24 spotlight)
- Source: Tan et al., https://arxiv.org/abs/2406.16964  Verified: abstract only
- Evidence: Removing the LLM or replacing with attention does not hurt, often helps; pretrained no better than from scratch.
- Implication: Applies to LLM-wrapper models, not necessarily pretrained TSFMs. No gate.

### F30 - Deep vs GBDT for TS: simple models keep winning on benchmarks
- Year / type: 2021-2022 papers
- Source: Zeng et al. https://arxiv.org/abs/2205.13504 (linear beat Transformers "in all cases" on nine datasets); Elsayed et al. https://arxiv.org/abs/2101.02118 (window-based multi-output GBRT beat eight DNNs on nine datasets); Grinsztajn et al. https://arxiv.org/abs/2207.08815 (tabular, not TS: trees lead at ~10k samples)  Verified: abstracts only
- Implication: Keep LightGBM+lags as default with seasonal naive/ETS/linear as mandatory baselines. Grinsztajn: cite with the tabular caveat.

### F31 - Ensembles: 2-3 models usually capture most of the gain (M5, VN1)
- Source: Zanotti, https://arxiv.org/abs/2506.04677  Verified: abstract only (no magnitudes read)
- Implication: Optional playbook note; low priority.

### F32 - Stockout censoring: our playbook treats it as outlier, not censored demand
- Source: our code (`services/timeseries_harness/playbooks.py` ~line 446 "transient outlier spikes (stockouts, sensor glitches, flash crashes)"; ~line 352 "Censored zero vs missing gap separation"); no external source opened  Verified: UNVERIFIED externally
- Evidence: Winsorizing does not recover demand lost to stockouts; zeros under stockout are censored observations (domain knowledge, not sourced here).
- Implication: If an on-hand/inventory column exists, flag zero-sales + zero-stock days as censored and exclude from training/evaluation; otherwise warn that sales != demand. Needs a source before documenting.

### F33 - M5 data realities we already assume: intermittency, exogenous prices/events
- Source: M5 Conclusions (F17): lowest levels intermittent; data include prices and special events  Verified: yes
- Implication: Standard; no action beyond F17.

### F34 - Dataset-specific e-commerce gotchas (Olist, Instacart, Criteo) not verified
- Source: Kaggle Olist page returned only a title; no Instacart/Criteo pages opened  Verified: UNVERIFIED
- Implication: ECM-GATE-04 (filter to delivered/completed) is plausible, but its Olist-specific wording rests on earlier project work, not on anything confirmed here.

### F35 - Stockout censoring is an active research area with measured gains (resolves F32's missing source)
- Year / type: 2024-2025 papers
- Source: Pedregal, Trapero, Holgado, "Tobit Exponential Smoothing, towards an enhanced demand planning in the presence of censored data", https://arxiv.org/abs/2407.17920 (abstract only; evaluated on airline, supply-chain and simulated data - an M5 claim in a search summary was NOT confirmed); Wang et al., "FreshRetailNet-50K", https://arxiv.org/abs/2505.16319 (abstract only)  Verified: partial
- Evidence: Sales understate demand during stockouts; Tobit ETS "reduces considerably the forecast bias" vs standard handling. FreshRetailNet-50K: 50,000 store-product hourly series, 898 stores, 863 perishable SKUs, with hourly stock status; two-stage latent-demand recovery gave +2.73% accuracy and cut systematic underestimation from 7.37% to near zero.
- Pain point / failure mode: Training/evaluating on sales treats stockout zeros as true demand; bias is downward and self-reinforcing (under-forecast -> less stock).
- Implication: Upgrades F32 from a code-reading hunch to a sourced gap. When a stock/availability column exists, flag stockout periods as censored and recommend Tobit/latent-demand recovery rather than winsorizing. Magnitudes come from fresh-retail data; do not generalize the 2.73% figure.

### F36 - HN practitioners on foundation models: LightGBM/ARIMA still preferred, benchmarks distrusted
- Year / type: hn (2025-2026)
- Source: HN thread "Zero-Shot Forecasting: Our Search for a Time-Series Foundation Model" (82 pts, 28 comments, 2025-06-13, id 44265833); HN thread "Google's 200M-parameter time-series foundation model with 16k context" (327 pts, 109 comments, 2026-03-31, id 47583045), both read via hn.algolia.com/api/v1/items/<id>  Verified: yes (comment summaries; I did not read every comment)
- Evidence: In the first, 3abiton reports LightGBM "outperforming across the board" in multivariate demand forecasting; mvATM99 criticizes the post's test for forward-filling missing values, omitting classical baselines, and using MAPE; Fripplebubby notes ARIMA/Prophet refit cheaply. In the second, magimas reports internal tests roughly on par with ARIMA but bigger and slower; srean notes LightGBM won M5 and NNs win only sporadically across M-competitions; little explicit leakage discussion (bitshiftfaced points to GIFT-Eval leaderboard). Anecdotal, small sample of voices.
- Pain point / failure mode: Practitioners see FM hype outrunning baselines; common benchmark sins named by commenters: no classical baseline, MAPE, forward-filled gaps.
- Implication: Independent confirmation that mandatory naive/ETS/GBDT baselines and non-MAPE metrics are what practitioners ask for; add "imputation method used" (forward-fill) as a reported item in the evaluation contract.

### F37 - HN practitioners on A/B testing: peeking, novelty, SRM-by-self-selection, DIY frameworks failing A/A
- Year / type: hn (2023)
- Source: HN thread on PostHog "Annoying A/B testing mistakes" (292 pts, 149 comments, 2023-06-16, id 36354280), read via hn.algolia.com/api/v1/items/36354280 (first 100k chars)  Verified: yes
- Evidence: kimukasetsu argues fixed sample sizes are the biggest mistake and advocates sequential/anytime-valid methods; travisjungroth: most platforms allow peeking so fixed-horizon rarely exists in practice. BoppreH/jameshart: imbalanced arm composition means broken randomization or post-assignment self-selection. withinboredom/franze/travisjungroth: novelty/"honeymoon" effects, re-check winners months later, non-stationarity makes tests shorter than a year misleading. dbroockman: home-built frameworks often fail A/A tests due to randomization or load-time differences. Dissent: PheonixPharts says optimization gains are often too small for the complexity; throwaway084t95/hnhg: segment slicing invites p-hacking; alberth: most sites lack traffic.
- Pain point / failure mode: Same three failures (peeking, novelty, broken randomization) the papers describe, plus segment p-hacking and low-traffic sites.
- Implication: Supports adding A/A and novelty caveats (F6/F7). New: a multiple-comparison warning when an agent reports many segment-level lifts; and a minimum-traffic/power note.

### F38 - Practitioner-quoted SRM rate differs by source (6% vs ~8%)
- Year / type: blog summary
- Source: Search-result summary of a Medium write-up of a Kohavi talk (page itself returned 403, not opened)  Verified: UNVERIFIED
- Evidence: Summary says "around 8%" of Microsoft experiments had SRM; Fabijan's paper (F1, opened) says ~6%.
- Implication: Cite the paper's 6% only.

## Standard practice vs invented (our harness checks)
| Check | Verdict | Basis |
|---|---|---|
| ECM-03 SRM chi-square on assignment counts, any k arms | Standard | Fabijan; Statsig; eBay |
| ECM-03 "<20%/>80% of sample rows" skew | Invented heuristic | F5 |
| ECM-03 p<0.001 | Common, one of several thresholds (Statsig 0.01) | F5 |
| ECM-03 remediation: CUPED + mSPRT, never peeked p | Standard | F8, F9 |
| ECM-05 bot flag / UA list | Standard idea; list and 300 events/min / 500 events cutoffs invented | F12 |
| ECM-05 bot asymmetry as SRM cause | Standard | F3 |
| ECM-05 "filter bots before denominators" | Risky as worded | F3 |
| ECM-01 refund/return columns as target leakage | Standard logic; name-token based (brittle) | n/a |
| ECM-06 GroupKFold by customer + cutoff T0 | Standard | not sourced here |
| BG/NBD + Gamma-Gamma own implementation | Standard model, nonstandard solver, no reference/holdout check | F14, F15 |
| TS_03 random K-fold prohibition | Standard rule; trigger weak | F21 |
| TS_04 MAPE-zero gate | Standard, but sMAPE suggestion contradicts Hyndman | F19 |
| TS_06 pinball/WIS for quantile forecasts | Standard (M5 uncertainty) | F17 |
| TS_08 total==sum(children) within 0.5% | Standard coherence definition; tolerance invented | F23 |
| MASE<1 and RMSSE<1 vs seasonal naive | Standard but low bar | F17 |

## Contradictions & caveats
- M5 headline numbers differ between a secondary summary (">14% top-50, >20% top-5") and the authors' conclusions paper (22.4% top method; 53/31/3% by level). I used the paper.
- Cerqueira et al.: CV can be fine on stationary series, contradicting blanket "never K-fold" wording; mainstream advice (FPP3, Hewamalage) still favours rolling origin.
- TSFM leakage rests on proxy labels (TSFMAudit) and Meyer et al. say effect sizes in real settings "remain largely unknown"; TSFMAudit's abstract/body dataset counts disagree (187 vs 137).
- Imperva's 51% is a vendor figure; Fabijan's 6% SRM is Microsoft-only (other products vary).
- MinT is not uniformly best (OLS won RMSE in FPP3 tourism).
- Grinsztajn is tabular, not time series.

## Gaps vs our project
Missing but supported by the sources: sequential/always-valid SRM and look-count; A/A check; novelty/primacy and trigger-day checks; CUPED covariate-timing check and missing-pre-period share; per-arm bot-rate comparison; SRM diagnosis rules; interference caveat; BTYD calibration-window, grain (order vs line item) and holdout checks; MASE zero-scale handling; skill score vs ETS with per-level breakdown; stockout censoring; FM benchmark provenance/temporal-barrier note.
We do that nobody here asked for: sMAPE recommendation, arbitrary bot-velocity cutoffs, row-share SRM shortcut, name-token "future_" leakage detection.

## Not found / could not verify
- UPDATE (resumed after limit reset): HN practitioner evidence added (F36, F37). Still NOT found: r/datascience, r/forecasting and Kaggle M5 discussion threads (a Reddit-targeted search returned no Reddit pages; HN Algolia for "sample ratio mismatch" returned 0 hits), so Reddit/Kaggle voices remain missing. Stockout literature partly resolved (F35); Kolassa's own sales-vs-demand writing not found.
- Kohavi/Tang/Xu book (SRM p<0.001, Twyman's law), Booking.com "150 ML models" (ACM 403), Airbnb experiment pitfalls, DoorDash CUPAC (host unreachable), Fader/Hardie primary BTYD papers, Syntetos-Boylan/TSB papers, original MinT paper, stockout-censoring literature, Olist/Instacart/Criteo data-issue sources, returns/cancellation leakage literature, TimeGPT critiques, M4 details.
- A first fetch for the reconciliation review by arXiv ID returned an unrelated paper (fairness auditing) and was discarded.
