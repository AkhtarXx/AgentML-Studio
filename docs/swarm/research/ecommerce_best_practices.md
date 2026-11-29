# E-Commerce / Retail Harness — Industry Best-Practices Gap Analysis

> Swarm research report · Agent: `ecommerce-research-agent` · Date: 2026-11-25
> Scope: fact-based comparison of `services/ecommerce_harness/` against authoritative industry practice.
> Every harness claim cites the exact file + gate/finding ID verified by reading the code. Every industry claim cites a named source with URL (see §6).

---

## 1. Executive Summary (brutal honesty)

- **The hygiene layer is genuinely good and rare.** All 6 gates and 13 findings are real, tested, and several match industry practice exactly: the SRM chi-square gate (p < 0.001) mirrors Kohavi et al.'s standard, the Olist delivery-delay cliff (ECM-FIND-03) matches published Olist analyses, and the gross-to-net GMV bridge (ECM-FIND-02) with negative-quantity sign preservation is textbook Online-Retail-II practice. 15 benchmark datasets in `tests/test_swarm_ecommerce.py` prove detection end-to-end.
- **The flagship statistics are name-dropped, never computed.** CUPED, BG/NBD + Gamma-Gamma, P(alive), guardrail metrics, Benjamini-Hochberg corrections, and clustered standard errors appear only as strings inside `recommended_action`/workflow text (`harness.py:876-877`, `playbooks.py:604-606,659`). Nothing is calculated. A user following the payload gets advice, not numbers.
- **SRM is only correct for the 2-arm equal-split case.** For >2 arms the p-value is a hard-coded placeholder (`0.0001 if chi2 > 13.8 else 0.5`, `harness.py:599,835`), expected allocation is always assumed equal (`expected = total / k`), and the metadata channel accepts only a pre-computed `srm_p_value` scalar — no arm-totals contract. Microsoft ExP, Kohavi's SRM checker, and Amplitude all compute SRM from full-population arm counts.
- **Bot filtering is below the GA4/IAB baseline.** 14 hard-coded UA substrings and an absolute "≥ 500 events" threshold (`harness.py:699`) — versus the IAB/ABC International Spiders and Bots List that GA4 excludes automatically, plus the classic MSN failure mode (bot-classification asymmetry *causing* SRM) that the harness never checks.
- **Attribution and incrementality are absent.** The harness touches multi-touch attribution logs only for duplicate rows (ECM-FIND-07); no guidance warns that last-click/MTA/Shapley credit is not causal incrementality — the single best-documented pitfall in marketing measurement (IAB, Gordon et al.).
- **All 3 `docs/swarm/SOTA_ROADMAP.md` ECOMMERCE items are validated by research** (arm-totals SRM metadata, fuzzy dedup, FX + ratio-based bot thresholds), but the roadmap misses the larger gap: no sequential testing/peeking protection, no guardrail evaluation, no power/MDE, and no actual probabilistic CLV fitting.

---

## 2. Current Harness Capabilities (facts from code)

Source files: `services/ecommerce_harness/harness.py` (1,480 lines, read in full), `services/ecommerce_harness/playbooks.py` (985 lines, read in full), `tests/test_swarm_ecommerce.py` (759 lines, read in full). Behavior verified by 15 flaw-injection benchmark datasets + per-flaw test assertions.

**Routing & detection**
- `detect_affinity` (`harness.py:312-387`): weighted keyword scoring over ~130 domain keywords with cross-domain signature suppression (banking/FICO/healthcare/HR tokens cut score to 25%); test asserts affinity ≥ 0.70 on all 15 datasets.
- `detect_sub_domain` (`harness.py:389-411`): classifies into `customer_retention_clv_and_rfm`, `merchandising_basket_and_conversion_funnel`, `experimentation_ab_testing_and_promotions`.

**Field guidance (playbooks.py)**
- 7 CRITICAL_FIELD_PATTERNS: customer-ID (mandates `GroupKFold(groups=customer_id)` + T₀ cutoff), order/session-ID (AOV/UPT basket grouping), product hierarchy (SKU/reorder features), monetary/quantity (`price>0`, `log1p(revenue)` GStore trick), RFM/CLV (mandates BG/NBD + Gamma-Gamma under T₀, "verify Corr(frequency, monetary) ~ 0"), temporal (strict `t <= T₀` feature window), variant/attribution (SRM pre-flight + CUPED formula in handling text).
- 3 IGNORE_FIELD_PATTERNS: post-checkout leakage tokens (refund/return/cancel/chargeback/actual-delivery), ephemeral tokens (cart_token/UUIDs), bot/QA flags + raw PII (user_agent, email_raw, phone_raw).

**Quality gates (`evaluate_quality_gates`, harness.py:499-776)**
- `ECM-GATE-01` (blocker): post-checkout leakage column detection via 17 token patterns (`_LEAKAGE_TOKENS`, harness.py:60-78).
- `ECM-GATE-02` (blocker): price/quantity/GMV integrity — qty & unit-price must be > 0, order amounts ≥ 0 across `_PRICE_QUANTITY_TOKENS` columns.
- `ECM-GATE-03` (blocker): SRM — fails on metadata `srm_p_value < 0.001`, sample-row arm share < 20% / > 80%, or chi-square p < 0.001 (erfc-based for k=2 only; harness.py:599).
- `ECM-GATE-04` (warning): cancelled/returned/refunded/voided/failed statuses mixed into GMV + per-row funnel inversions (`carts > views`, `purchases > carts`) on 3 hard-coded column aliases.
- `ECM-GATE-05` (warning): bot detection — active `is_bot`/`test_account` flags, 14 UA substrings, extreme velocity `>= 500` events/pageviews (harness.py:699).
- `ECM-GATE-06` (info): entity + temporal keys present → mandate GroupKFold/T₀; fails if neither found.

**Real-data findings (`compute_real_data_findings`, harness.py:778-1462)**
- `ECM-FIND-01`: Pearson chi-square SRM + per-arm outcome means; severity escalated to critical via metadata `srm_p_value`; action text recommends CUPED formula (text only).
- `ECM-FIND-02`: gross-to-net GMV bridge — negative line values kept sign-preserving as erosion (harness.py:938-941), invalid statuses and refund columns erode gross GMV; warning at ≥ 15% erosion.
- `ECM-FIND-03`: Olist delivery-delay cliff (`actual − estimated` or `delivery_delay_days`), on-time vs late mean review scores; warning at cliff ≥ 1.0 stars or late-rate ≥ 25%.
- `ECM-FIND-04`: AOV (gross GMV / distinct orders) + repeat-customer rate; action text prescribes BG/NBD + Gamma-Gamma.
- `ECM-FIND-05`: fallback funnel/ROAS diagnostic (fires only when < 2 findings so far).
- `ECM-FIND-06`: zero-inflated conversion (binary, n ≥ 8, positive rate < 20%) → prescribes two-stage hurdle model + PR-AUC.
- `ECM-FIND-07`: exact duplicate row detection (full-row repr hash) with dup-key column identification.
- `ECM-FIND-08`: mixed-currency detection (≥ 2 ISO codes or ≥ 2 currency symbols in monetary columns).
- `ECM-FIND-09`: right-censored acquisition cohorts (latest cohort with fewer observable periods than mature cohorts).
- `ECM-FIND-10`: NPS (0-10) / CSAT (0-5) scale violations.
- `ECM-FIND-11`: refunds exceeding original order value (impossible double-refunds).
- `ECM-FIND-12`: session rows with no timestamp at all → T₀ split impossible.
- `ECM-FIND-13`: naive linear CLV column detection (`clv_linear|clv_naive|clv_flat|clv_simple|clv_projection|clv_extrapolated` tokens) → prescribes BG/NBD + Gamma-Gamma under T₀ (text only).

**Angles, playbooks, insights (playbooks.py)**
- 6 analysis angles (ECM-ANG-01..06): RFM/CLV, cohort survival, funnel drop-off, basket lift + user-item reorder, gross-to-net returns audit, SRM/CUPED/promo elasticity — re-prioritized per sub-domain.
- 3 playbooks with core KPIs, invariants (randomization-unit = analysis-unit; no post-treatment conditioning; Gamma-Gamma independence), 6-step workflows (incl. CUPED step, Benjamini-Hochberg guardrail sign-off — text only).
- 5 competition insights: H&M time-decay ranking, Instacart user-item reorder + F1 thresholding, Olist promise-miss cliff, GStore log1p hurdle, Microsoft/Booking SRM + CUPED + clustered SEs (incl. anti-pattern: session-level t-tests under user-level randomization).

**Explicitly text-only (not computed anywhere)**: CUPED theta/variance reduction; BG/NBD / Gamma-Gamma / Pareto-NBD fitting; P(alive); discount-rate CLV (DERT); guardrail metric arm-comparison; sequential testing; A/A tests; power/MDE; Qini/uplift; cluster-robust SEs; BH/Holm corrections; FX conversion; NPS promoter/detractor computation.

**Tests**: 15 datasets (8-20 rows, 8-14 cols) each asserting orchestrator routing to ECOMMERCE, affinity ≥ 0.70, exact sub-domain, payload invariants (≥ 6 angles/gates, ≥ 2 findings, ≥ 4 insights), and the specific injected flaw being caught (e.g., SRM dataset carries `metadata={"srm_p_value": 2.4e-17}` asserting blocker + critical finding; over-refund dataset asserts ECM-FIND-11 metric 2).

---

## 3. Industry Best Practices (each with source + URL)

### Experimentation
1. **SRM chi-square gate before reading any result, threshold p < 0.001; ~6% of Microsoft and ~10% of LinkedIn zoomed-in tests have SRMs.** Every analysis at Microsoft ExP must pass SRM first; the MSN image-carousel case shows bot-classification asymmetry flipping a negative result positive. Source: Microsoft ExP, "Diagnosing Sample Ratio Mismatch in A/B Testing" — https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/
2. **SRM is a "trust-related guardrail metric" that belongs in every experiment**; segment- and trigger-level SRM diagnosis is the triage workflow. Source: Kohavi/Tang/Xu, *Trustworthy Online Controlled Experiments*, ch. 21 — https://www.cambridge.org/core/books/abs/trustworthy-online-controlled-experiments/sample-ratio-mismatch-and-other-trustrelated-guardrail-metrics/8DBB0F59AC7729D7BC6B94690DB9CCD5 (DOI 10.1017/9781108653985.027)
3. **CUPED pre-experiment covariate adjustment: θ = Cov(Y,X)/Var(X), variance reduced by factor (1−ρ²); Bing measured ~50% variance reduction** (half the users or half the duration); the same metric from a 1-2 week pre-period is the best covariate; covariate must be pre-treatment or treatment-independent or the estimate is biased. Sources: Deng et al., WSDM 2013 — https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf ; Microsoft Research, "Deep Dive Into Variance Reduction" — https://www.microsoft.com/en-us/research/articles/deep-dive-into-variance-reduction/
4. **Peeking with fixed-horizon p-values inflates false positives ~5-10x (approaching 100% with indefinite peeking); use always-valid p-values / mSPRT** (deployed as Optimizely Stats Engine; closed-form normal mSPRT recursion p_n = min(p_{n-1}, 1/Λ_n)). Sources: Johari et al., "Peeking at A/B Tests", KDD 2017 — http://library.usc.edu.ph/ACM/KKD%202017/pdfs/p1517.pdf ; Johari et al., *Operations Research* 2021 — https://pubsonline.informs.org/doi/pdf/10.1287/opre.2021.2135
5. **Define an OEC (single success metric) + organizational guardrails with pre-set thresholds and actions; check data-quality metrics (incl. SRM) before outcomes.** Guardrails for e-commerce include refund rate, cart abandonment, page speed, churn (Shopify; Amplitude define them as "metrics that shouldn't degrade"). Sources: ExP Summit (13 orgs incl. Airbnb, Booking.com, Netflix), SIGKDD Explorations 2019 — https://exp-platform.com/Documents/2019-FirstPracticalOnlineControlledExperimentsSummit_SIGKDDExplorations.pdf ; Shopify, "Guardrail Metrics for Ecommerce" — https://www.shopify.com/blog/guardrail-metrics ; Amplitude key terms — https://amplitude.com/docs/feature-experiment/key-terms
6. **A/A tests validate the experimentation system**: expect ~5% stat-sig at α=0.05 and uniform p-value distributions. Source: Kohavi, "Online Controlled Experiments: Introduction, Pitfalls, and Scaling" (Yahoo TechPulse 2016) — https://exp-platform.com/Documents/2016-12OnlineControlledExperimentsYahooTechPulseNR.pdf
7. **Power scales quadratically: detecting half the effect requires 4x users; duration/sample-size estimation is a standard platform feature.** Source: Kohavi et al., *Trials* 2020 — https://link.springer.com/article/10.1186/s13063-020-4084-y ; Amplitude duration estimator — https://amplitude.com/docs/feature-experiment/workflow/define-goals
8. **Randomization unit must match analysis unit; interference violates SUTVA.** Marketplaces use switchback (time-region randomization), graph/cluster randomization, or two-sided randomization, analyzed with cluster-robust SEs. Sources: DoorDash switchback — https://careersatdoordash.com/blog/switchback-tests-and-randomized-experimentation-under-network-effects-at-doordash/ ; DoorDash randomization trilemma — https://doordash.engineering/2022/02/16/balancing-network-effects-learning-effects-and-power-in-experiments/ ; Meta graph-cluster randomization — https://research.facebook.com/blog/2021/8/testing-product-changes-with-network-effects/
9. **Commercial tools automate SRM + experiment hygiene**: Amplitude runs a *sequential* chi-squared SRM test at α=0.01 and surfaces SRM warnings, assignment-to-exposure funnels, and variant-jumping diagnostics. Source: Amplitude docs — https://www.amplitude.com/docs/feature-experiment/troubleshooting/sample-ratio-mismatch
10. **SRM is computed on full-population arm counts, not samples** (e.g., 821,588 vs 815,482 users, p=1.8e-6). Source: Kohavi ExP slides w/ SRM-check spreadsheet — https://exp-platform.com/Documents/2019-08%20CausalDiscoveryExPRonnyK.pdf

### CLV / churn
11. **Contractual vs non-contractual settings decide the model family**: in non-contractual e-commerce "death" is unobservable, so churn labels are ill-defined and latent-dropout models (Pareto/NBD, BG/NBD) are required. Sources: Fader & Hardie, "Probability Models for Customer-Base Analysis" — https://journals.sagepub.com/doi/10.1016/j.intmar.2008.11.003 ; Fader/Hardie workshop handout — https://brucehardie.com/talks/cba_workshop_day_2_handout.pdf
12. **BG/NBD: 5 assumptions, Excel-implementable, "hard-to-beat benchmark" for non-contractual settings; must be augmented with a spend model (gamma-gamma) assuming independence of frequency and monetary value.** Source: Fader, Hardie & Lee, *Marketing Science* 2005 — https://pubsonline.informs.org/doi/10.1287/mksc.1040.0098 (PDF: https://www.brucehardie.com/papers/018/fader_et_al_mksc_05.pdf)
13. **CLV = discounted expected future cash flows (DERT with discount rate d), not historic profitability**; naive extrapolation ignores dropout probability. Source: Fader/Hardie, "How to Project Customer Retention" + CBA handout — https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_jim_07.pdf ; DERT formula in Fader/Hardie/Shang BG/BB paper — https://brucehardie.com/papers/020/fader_et_al_mksc_10.pdf
14. **Benchmark evidence that naive extrapolation fails**: an 11-model, 2.3M-customer comparison found the naive "status quo" model overestimates ~130% of actual profit with 43% relative std-dev, while BG/NBD best tracks realized customer-base value (~100.4%); Pareto/NBD-family models systematically underestimate top spenders (~33% error vs ~16% for ML). Sources: Jasek et al. 2019 — https://doi.org/10.3846/jbem.2019.9597 ; BAHRT video-games CLV study — https://arxiv.org/abs/1811.12799
15. **Two-stage hurdle models beat single-stage regression on zero-inflated spend**; BG/NBD+Gamma-Gamma remains a strong probabilistic benchmark (R²=0.395 vs 0.522 for two-stage CatBoost in a 2026 retail benchmark). Source: *Applied Sciences* 2026 — https://doi.org/10.3390/app16136550

### Attribution / MMM / incrementality
16. **Attribution (last-click, linear, Shapley) only redistributes observed conversions — it is not incrementality.** Touch-based methods fail the causality criteria; Shapley is "closer" but still confounded. Sources: IAB & MMA, "Essential Guide to MMM and Multi-Touch Attribution" — https://www.iab.com/wp-content/uploads/2019/11/IAB_MMA_MTA-Guidebook_Nov-2019.pdf ; de Haan et al. attribution chapter — https://pure.rug.nl/ws/portalfiles/portal/766598829/978-3-319-05542-8_39-1.pdf
17. **Incrementality requires a credible counterfactual: user-level RCTs, ghost ads, or matched-market/geo experiments.** Experiment-based methods rank highest causal strength; MMM calibration with lift tests is required practice. Source: IAB & IAB Europe, "Guidelines for Incremental Measurement in Commerce Media" (Nov 2025) — https://www.iab.com/wp-content/uploads/2025/11/IAB_and_IAB_Europe_Guidelines_Incremental_Measurement_Commerce_Media_November_2025.pdf
18. **MMM renaissance is open-source and experiment-calibrated**: Google Meridian (Bayesian causal inference, geo hierarchies, lift-test calibration/GeoX) and Meta Robyn (Ridge + multi-objective Pareto, MAPE-vs-lift calibration). Sources: https://github.com/google/meridian ; https://developers.google.com/meridian/docs/causal-inference/about-mmm-causal-inference-methodology ; https://github.com/facebookexperimental/Robyn/ ; Runge & Pauwels 2026 review — https://link.springer.com/article/10.1007/s40547-026-00161-4
19. **Observational attribution vs ground truth**: across 15 Facebook experiments (500M+ observations), observational methods were off by a factor of ~3 in half the studies. Source: Gordon/Zettelmeyer/Bhargava/Chapsky, summarized with citations at — https://wepushers.com/frameworks/data-driven-attribution-and-mta/

### Uplift / heterogeneity
20. **Uplift modeling estimates CATE = E[Y|T=1,X] − E[Y|T=0,X] and is evaluated with Qini/uplift curves**; requires overlap + SUTVA + unconfoundedness (SUTVA is questionable in marketing due to spillovers). Sources: Devriendt et al. unified survey — https://dl.acm.org/doi/fullHtml/10.1145/3466818 ; Radcliffe Qini measures — https://www.stochasticsolutions.com/pdf/kdd2011late.pdf

### Data hygiene
21. **Bot filtering standard: GA automatically excludes known bots via the IAB/ABC International Spiders and Bots List** (silently, non-disableable); list-based filtering misses headless/behavior-mimicking bots, so behavioral checks are the complement. Sources: Google Analytics Help — https://support.google.com/analytics/answer/9888366?hl=en ; Opticks GA4 bot-traffic guide — https://optickssecurity.com/guides/google-analytics-bot-traffic
22. **GA4 sessionization contract: session ends after 30 minutes of inactivity; `session_start` event generates session ID; engaged session = >10s, a key event, or ≥2 pageviews.** Source: Google Analytics Help — https://support.google.com/analytics/answer/9191807?hl=en and https://support.google.com/analytics/answer/12798876?hl=en
23. **NPS methodology (Reichheld/Bain/Satmetrix): 0-10 scale; promoters 9-10, passives 7-8, detractors 0-6; NPS = %promoters − %detractors.** Sources: Bain, "Measuring Your Net Promoter Score" — https://www.netpromotersystem.com/about/measuring-your-net-promoter-score/ ; Reichheld, HBR 2003 — https://www.researchgate.net/publication/8927283_The_One_Number_you_Need_to_Grow
24. **Review fraud is material and detectable**: 11-15% of reviews on UK e-commerce platforms are fake (DBT); ~4% of all reviews globally, ~$152bn influence; Amazon removes purchased reviews with ~100-day lag; duplicate/burst reviews and reviewer-network overlap are leading detection signals. Sources: UK DBT research — https://www.gov.uk/government/publications/investigating-the-prevalence-and-impact-of-fake-reviews ; DBT impact assessment (cites He et al., *Marketing Science* 2022) — https://assets.publishing.service.gov.uk/media/650c015c52e73c000d9425b6/fake-reviews-consultation-impact-assessment.pdf ; WEF — https://www.weforum.org/stories/2021/08/fake-online-reviews-are-a-152-billion-problem-heres-how-to-silence-them/
25. **The Olist delivery cliff is real and quantified in public analyses**: on-time ≈ 4.3★ vs late ≈ 2.6★, collapsing to ~1.7★ beyond 10 days late; the carrier stage accounts for ~83% of delay. Sources: Olist Kaggle dataset — https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce ; Olist delivery analysis — https://datascience-projects.com/olist/insight/ ; Ehlers negative-review model — https://rafaelmehlers.com.br/projects/olist-negative-reviews

---

## 4. Gap Analysis Table

Legend — **Status**: HAS = implemented & tested; PARTIAL = detection/guidance exists but core computation missing; MISSING = absent. **Priority**: P1 blocks a standard the harness already claims in text or peers automate; P2 material practice gap; P3 polish. **Effort**: S < ~50 LOC; M ~50-300 LOC (pure-Python math, no new deps); L > 300 LOC.

| # | Best practice | Harness status | Priority | Effort | Concrete implementation note for THIS codebase |
|---|---|---|---|---|---|
| 1 | SRM chi-square gate (2-arm, p<0.001) before uplift reads | **HAS** | — | — | ECM-GATE-03 + ECM-FIND-01; metadata `srm_p_value` channel enables full-population SRM; threshold matches Kohavi ch. 21. Keep. |
| 2 | SRM on arm totals + expected allocation ratios (not raw rows, not equal-split only) | **MISSING** | P1 | S | Extend metadata contract to `{arm_counts: {...}, expected_allocation: {...}}` in `evaluate_quality_gates`; chi-square against expected ratios; kills the ≥6-sample-rows limitation (`harness.py:583-608`). Roadmap item, validated. |
| 3 | Exact chi-square p-values for >2 arms | **MISSING** | P2 | S | Replace placeholder `p = 0.0001 if chi2 > 13.8 else 0.5` (`harness.py:599, 835`) with a regularized upper-incomplete-gamma survival function (pure Python, ~20 LOC) valid for any k and df. |
| 4 | CUPED variance reduction computed | **MISSING** (formula in action text only, `harness.py:876`) | P1 | M | In `compute_real_data_findings` after ECM-FIND-01: if variant col + outcome col + pre-experiment covariate col (`pre_exp_gmv_30d` tokens already in affinity keywords, `playbooks.py:100`) co-exist, compute θ=Cov(Y,X)/Var(X), adjusted arm means, and (1−ρ²) variance-reduction estimate; emit `ECM-FIND-14`. Fixture `AB_TEST_CLICKSTREAM_SRM` (`tests/test_swarm_ecommerce.py:184-204`) already ships `pre_exp_gmv_30d` + `converted` — test ready-made. |
| 5 | Guardrail metric arm-comparison (refund rate, latency, unsubscribe) | **MISSING** (names appear in playbook KPI text only, `playbooks.py:647`) | P2 | M | Add finding: per-arm means of guardrail-token columns (`refund_rate_pct`, `checkout_latency_ms`, `queue_wait_seconds` already keyword-indexed) with a degrade check; aligns with Shopify/Amplitude guardrail convention (threshold + action). |
| 6 | Sequential testing / always-valid p-values (mSPRT); peeking warning | **MISSING** | P2 | M | If metadata carries cumulative daily arm outcomes, implement the closed-form normal mSPRT recursion (Johari et al. eq. 11); otherwise add a mandatory playbook invariant: "fixed-horizon p-values invalid under continuous monitoring" (`playbooks.py:experimentation` invariant list). |
| 7 | A/A test guidance | **MISSING** | P3 | S | One workflow step in the experimentation playbook: run A/A periodically; expect ~5% false positives; investigate if higher (Kohavi Yahoo slides). |
| 8 | Power / MDE / sample-size check | **MISSING** | P2 | S | Two-proportion power formula in pure Python; finding when observed arm n cannot detect claimed lift at α=0.05/80% power (Kohavi *Trials* 2020 quadratic scaling). |
| 9 | Randomization-unit ≠ analysis-unit detection | **PARTIAL** | P2 | S | Anti-pattern text exists (`playbooks.py:980-983`); add an automated check: session-level rows + `user_id` + `variant` co-occurring → warn to aggregate to user level / use clustered SEs before ECM-FIND-01 lift is trusted. |
| 10 | Network interference / switchback / cluster randomization guidance | **MISSING** | P3 | S | Playbook text only: marketplace/promo experiments share inventory → prefer geo/cluster randomization or switchback with cluster-robust SEs (DoorDash, Meta). |
| 11 | BG/NBD + Gamma-Gamma fitting; P(alive); discount-rate CLV (DERT) | **PARTIAL** | P1 | M | Prescribed in 5 places (`harness.py:877, 1090-1092, 1455`; `playbooks.py:604, 675-676, 427`) but never computed. Implement closed-form BG/NBD log-likelihood + coarse grid/Newton fit in pure Python; compute P(alive), E[X(T)], and DERT at d=0.1-0.15/month; emit finding comparing naive CLV column vs probabilistic CLV. Fixture `BG_NBD_CUSTOMER_CLV` (`tests:290-307`) already has `recency_days`, `purchase_frequency_12m`, `T_observation_days`, `clv_naive_linear_12m` — all inputs present. |
| 12 | Gamma-Gamma independence check Corr(frequency, AOV) | **MISSING** (invariant text only, `playbooks.py:598`) | P2 | S | When frequency + AOV columns co-exist, compute Pearson r in a finding; block Gamma-Gamma guidance if \|r\| > 0.5 (Fader/Hardie assumption v). |
| 13 | Contractual vs non-contractual taxonomy | **PARTIAL** | P3 | S | Telco-style data (contractual: `cancel_date`, `subscription_plan`) and transactional data route to the same retention playbook; add a classifier finding prescribing survival/shifted-beta-geometric vs BG/NBD per Fader & Hardie. |
| 14 | Uplift/Qini heterogeneity evaluation | **MISSING** | P3 | M | With variant + binary outcome, compute in-sample Qini curve + coefficient (Radcliffe) and warn about SUTVA/spillover; noise-caveat at n < 100. |
| 15 | Attribution ≠ incrementality guidance; geo-lift/holdout anti-patterns | **MISSING** | P2 | S | The harness sees `first_touch_utm`/`last_touch_utm`/`attributed_gmv_7d` (keyword-weighted, `playbooks.py:147-150,122`) but never warns. Add ignore-pattern guidance: never interpret MTA credit as causal; prescribe holdout/geo-lift or MMM-with-calibration (IAB guidelines). |
| 16 | MMM awareness (Meridian/Robyn, lift calibration) | **MISSING** | P3 | S | Playbook extension for `experimentation_ab_testing_and_promotions` sub-domain: reference open-source MMM for budget-level questions; require experiment calibration. |
| 17 | IAB-list bot breadth + behavioral/ratio thresholds | **PARTIAL** | P2 | S | 14 UA substrings + absolute `>= 500` events (`harness.py:699`); ratio-based thresholds are the roadmap item: when `session_duration_sec` exists (it does in the SRM fixture: 12-sec bot sessions at 610-880 events), compute events/minute; expand UA list toward IAB/ABC list coverage. |
| 18 | Bot-SRM interaction diagnostic | **MISSING** | P2 | S | Compare bot-flag share across arms in ECM-FIND-01; asymmetric bot filtering is the documented MSN SRM root cause (Microsoft ExP blog). High-value: the harness's own SRM fixture plants bots in one arm. |
| 19 | GA4 sessionization definition checks (30-min timeout, engaged session) | **MISSING** | P3 | S | Guidance + check: session IDs reused across >30-min gaps inflate session counts; duplicate `session_id` reuse detection on timestamped data. |
| 20 | Funnel monotonicity on aggregate stage counts | **PARTIAL** | P2 | S | ECM-GATE-04 checks per-row inversions only on 3 aliases (`page_views`/`add_to_carts`/`purchases`, `harness.py:637-658`); add summed stage-count comparison across all funnel aliases (`pdp_views`, `add_to_cart_count`, `checkout_started`, `payment_submitted`, `order_completed` — all already keyword-indexed). |
| 21 | FX normalization to a reporting currency | **MISSING** (detection only: ECM-FIND-08; `_parse_dirty_number` strips symbols without converting, `harness.py:209-244`) | P2 | M | Roadmap item, validated: accept `fx_rates` metadata {currency: rate} and emit a normalized-GMV re-computation of ECM-FIND-02/04; without rates, at minimum refuse cross-currency AOV/CLV aggregation (warning severity). |
| 22 | Gross-to-net GMV / returns accounting | **HAS** | — | — | ECM-FIND-02 bridge with sign-preserving negative quantities (`harness.py:938-941`) + ECM-FIND-11 over-refund check. Matches Shopify's return/refund guardrail framing. Keep. |
| 23 | Cohort right-censoring detection | **HAS** | — | — | ECM-FIND-09 (4-censored-cohort fixture asserted). Consider also censoring the *mature* tail comparison per Fader/Hardie survival framing. |
| 24 | NPS computation (promoters − detractors) | **MISSING** (scale validation HAS via ECM-FIND-10; formula only in remediation text `harness.py:1342`) | P3 | S | When a valid 0-10 NPS column exists, compute NPS = %promoters(9-10) − %detractors(0-6) and emit as a metric finding (Bain/Satmetrix method). |
| 25 | Review-fraud signals beyond exact duplicates | **MISSING** | P2 | M | ECM-FIND-07 catches exact dupes only (Amazon fixture). Add: 5-star burst clustering per product within short windows, `verified_purchase` share, reviewer-network overlap (He et al. detection features). 11-15% industry prevalence justifies a warning-severity finding. |
| 26 | Marketplace take-rate / commission analytics | **MISSING** | P3 | S | With `seller_id` + GMV + fee columns (tokens exist: `freight_value`, `net_contribution_usd`), add a seller-side take-rate/Pareto concentration diagnostic. |
| 27 | Duplicate detection — fuzzy near-duplicates | **MISSING** (exact HAS) | P3 | M | Roadmap item, validated: token/edit-distance on (customer, item, amount±ε, time±window) to catch split-order abuse and dirty re-submissions. |
| 28 | Zero-inflation → two-stage hurdle prescription | **HAS** | — | — | ECM-FIND-06 (12.5%-positive Criteo fixture asserted) prescribes hurdle + PR-AUC, matching the 2026 benchmark literature. Keep. |

### 4b. Validation of `docs/swarm/SOTA_ROADMAP.md` ECOMMERCE items

- **"Pre-aggregated arm-totals SRM metadata contract" — VALIDATED (adopt as P1).** Industry SRM checkers run on full-population arm counts (Kohavi's SRM spreadsheet; ExP's count-based test), while this harness requires ≥6 raw sample rows and hard-codes equal expected splits. An `{arm_counts, expected_allocation}` metadata contract is the correct fix and is cheap (row 2).
- **"Fuzzy near-duplicate order matching" — VALIDATED, correctly deferred to P3.** Exact-duplicate detection exists (ECM-FIND-07) and catches the common ETL re-join case (fixtures 7 & 9); fuzzy matching adds value for OCR/dirty re-submissions but is effort-heavy relative to payoff.
- **"FX-adjusted GMV consolidation + ratio-based bot/fraud thresholds" — VALIDATED (P2).** ECM-FIND-08 detects but never converts (fact: `_parse_dirty_number` strips symbols); the absolute `>= 500` events threshold (`harness.py:699`) is brittle — the SRM fixture's bots are 610-880 events in 8-21 *seconds*, which a events-per-minute ratio catches far more robustly than a raw count. GA4/IAB practice is list + behavior based.
- **Roadmap blind spot:** all three deferred items are data-hygiene; none covers the experimentation-statistics gaps that this research surfaced — CUPED computation, sequential testing/peeking, guardrail evaluation, power/MDE, multi-arm SRM, and actual BG/NBD fitting. These are larger gaps than any roadmap item because the harness's own playbook text promises them.

---

## 5. Top 5 Prioritized Recommendations

**R1 — Compute CUPED, don't just quote it (P1, M).**
*What*: Implement CUPED variance reduction as a real diagnostic wherever a variant column, an outcome column, and a pre-experiment covariate co-exist.
*Why (fact-based)*: Bing measured ~50% variance reduction (Deng et al., WSDM 2013); Microsoft surfaces it as an "effective traffic multiplier" (MSR Deep Dive). The harness already prints the formula (`harness.py:876-877`), indexes `pre_exp_gmv_30d` at weight 1.5 (`playbooks.py:100`), and its SRM test fixture already carries `pre_exp_gmv_30d`, `cuped_adjusted_gmv`, and `converted` columns — the inputs are in the codebase today, uncomputed.
*How*: In `compute_real_data_findings` after ECM-FIND-01: θ = Cov(Y, X_pre)/Var(X_pre) estimated pooled across arms (Deng et al. §3.2.2), adjusted arm means, relative uplift delta, and variance-reduction estimate 1−ρ²; emit `ECM-FIND-14` ("CUPED-adjusted uplift"); assert on the existing `ab_test_clickstream_srm` fixture.

**R2 — SRM metadata contract: arm totals + expected allocation + exact multi-arm p-values (P1, S).**
*What*: Accept `{arm_counts, expected_allocation}` in `DatasetProfile.metadata`; compute the chi-square against expected ratios; replace the `k > 2` placeholder p-value (`0.0001 if chi2 > 13.8 else 0.5`, `harness.py:599/835`) with a proper incomplete-gamma survival function.
*Why*: ExP/Kohavi compute SRM on full-population counts (821,588 vs 815,482 → p=1.8e-6); commercial tools treat it as a first-class automated check (Amplitude: sequential chi-squared at α=0.01). The current sample-row path is underpowered for the small 8-20-row fixtures by design, and the placeholder p-value is wrong for 3+ arms. This is SOTA_ROADMAP item 1 — validated.
*How*: Extend the Gate-3/FIND-01 branch to read metadata arm counts; implement `chi2_sf(x, df)` via the regularized upper incomplete gamma (series + continued fraction, ~30 LOC, no scipy); document the contract in the playbook gate remediation text.

**R3 — Fit BG/NBD + Gamma-Gamma; compute P(alive), DERT, and a naive-CLV delta (P1, M).**
*What*: Turn the harness's most-prescribed-but-never-computed technique into numbers: fit BG/NBD on (frequency, recency, T), P(alive), expected transactions, Gamma-Gamma spend with the Corr(frequency, AOV) assumption check, and discount-rate DERT.
*Why*: BG/NBD is the "hard-to-beat benchmark" for non-contractual settings (Fader/Hardie/Lee 2005); benchmarks show naive extrapolation overestimates ~130% with 43% RSD (Jasek et al. 2019) — precisely what ECM-FIND-13 warns about but never quantifies. The `BG_NBD_CUSTOMER_CLV` fixture already provides `recency_days`, `purchase_frequency_12m`, `monetary_spend_12m`, `T_observation_days`, `clv_naive_linear_12m` — a ready-made unit test asserting the fitted CLV sits far below the naive column.
*How*: Pure-Python BG/NBD log-likelihood (closed-form, Fader et al. eq. set) with coarse grid + Nelder-Mead-style refinement; verify Gamma-Gamma independence via Pearson r before computing expected spend; emit `ECM-FIND-15` comparing naive vs probabilistic CLV per customer.

**R4 — Modernize bot/fraud filtering to IAB-style, ratio-based, and SRM-aware (P2, S).**
*What*: (a) Compute events-per-minute using `session_duration_sec` instead of the absolute ≥500-event count; (b) expand the 14-substring UA list toward IAB/ABC International Spiders and Bots List coverage; (c) add a bot-share-by-arm asymmetry check feeding ECM-FIND-01.
*Why*: GA4 excludes IAB-list bots automatically and this is table stakes (Google Analytics Help); the MSN case study shows bot-classification asymmetry *causing* SRM and flipping experiment conclusions (ExP blog). The harness's own SRM fixture plants Googlebot/HeadlessChrome/python-requests sessions in the treatment arm with 12-21-second durations — a ratio check catches what the absolute count only partially does. This is SOTA_ROADMAP item 3's threshold half — validated.
*How*: In Gate-5: velocity = events / max(duration_min, ε); threshold ≈ 100 events/min (configurable via metadata); in FIND-01: χ²-test bot-flag share across arms, warn "SRM likely caused by asymmetric bot filtering" when p < 0.01.

**R5 — Close the trust loop: guardrail evaluation + peeking/sequential guidance + attribution-incrementality anti-patterns (P2, S-M).**
*What*: (a) Per-arm guardrail comparison on indexed columns (`refund_rate_pct`, `checkout_latency_ms`, `queue_wait_seconds`); (b) a mandatory playbook invariant that fixed-horizon p-values are invalid under continuous monitoring, with an mSPRT option when metadata carries cumulative daily counts; (c) ignore-pattern guidance that `attributed_gmv_7d`/`first_touch`/`last_touch` credit is not causal incrementality — prescribe holdouts/geo-lift and experiment-calibrated MMM.
*Why*: Guardrails-with-thresholds are standard in every mature platform (Kohavi ExP Summit; Shopify; Amplitude); peeking inflates false positives 5-10x (Johari et al. KDD 2017); the attribution finding is the best-documented pitfall in marketing measurement (IAB MMA guidebook: "time-dependent weights do not get to true incrementality"; Gordon et al.: half of observational estimates off by ≥3x). The harness already indexes every column needed for (a) and (c) but is silent.
*How*: (a) finding comparing guardrail-token means across arms with degrade threshold; (b) playbook invariant + optional mSPRT on metadata daily series; (c) extend `IGNORE_FIELD_PATTERNS`/experimentation playbook with the IAB incrementality hierarchy (experiment-based > model-based counterfactual > econometric > proxy) and a warning whenever `last_touch_utm`/`attributed_gmv_*` columns appear without a holdout indicator.

---

## 6. Sources

1. Kohavi, Tang, Xu — *Trustworthy Online Controlled Experiments*, Cambridge University Press, 2020 — https://doi.org/10.1017/9781108653985
2. Kohavi/Tang/Xu, ch. 21 "Sample Ratio Mismatch and Other Trust-Related Guardrail Metrics" — https://www.cambridge.org/core/books/abs/trustworthy-online-controlled-experiments/sample-ratio-mismatch-and-other-trustrelated-guardrail-metrics/8DBB0F59AC7729D7BC6B94690DB9CCD5
3. Microsoft ExP — "Diagnosing Sample Ratio Mismatch in A/B Testing" — https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/
4. Kohavi ExP slides w/ SRM-check spreadsheet & 6% SRM rate — https://exp-platform.com/Documents/2019-08%20CausalDiscoveryExPRonnyK.pdf
5. Deng, Longton, et al. — "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data" (CUPED), WSDM 2013 — https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf
6. Microsoft Research — "Deep Dive Into Variance Reduction" — https://www.microsoft.com/en-us/research/articles/deep-dive-into-variance-reduction/
7. Johari, Koomen, Pekelis, Walsh — "Peeking at A/B Tests", KDD 2017 — http://library.usc.edu.ph/ACM/KKD%202017/pdfs/p1517.pdf
8. Johari et al. — "Always Valid Inference: Continuous Monitoring of A/B Tests", *Operations Research* 2021 — https://pubsonline.informs.org/doi/pdf/10.1287/opre.2021.2135
9. ExP Summit (Airbnb, Amazon, Booking.com, Facebook, Google, LinkedIn, Lyft, Microsoft, Netflix, Twitter, Uber, Yandex) — "Top Challenges from the first Practical Online Controlled Experiments Summit", SIGKDD Explorations 2019 — https://exp-platform.com/Documents/2019-FirstPracticalOnlineControlledExperimentsSummit_SIGKDDExplorations.pdf
10. Kohavi et al. — "Online randomized controlled experiments at scale: lessons and extensions to medicine", *Trials* 2020 — https://link.springer.com/article/10.1186/s13063-020-4084-y
11. Kohavi et al. — "Controlled Experiments at Scale", KDD 2013 (OEC tenets, A/A tests) — https://exp-platform.com/Documents/2013%20controlledExperimentsAtScale.pdf
12. Kohavi — "Online Controlled Experiments: Introduction, Pitfalls, and Scaling" (A/A validation, SRM bot example) — https://exp-platform.com/Documents/2016-12OnlineControlledExperimentsYahooTechPulseNR.pdf
13. Amplitude — "Sample Ratio Mismatch" (sequential chi-squared α=0.01; SRM causes) — https://www.amplitude.com/docs/feature-experiment/troubleshooting/sample-ratio-mismatch
14. Amplitude — Experiment key terms & guardrail/duration-estimator definitions — https://amplitude.com/docs/feature-experiment/key-terms ; https://amplitude.com/docs/feature-experiment/workflow/define-goals
15. DoorDash — "Switchback Tests and Randomized Experimentation Under Network Effects" — https://careersatdoordash.com/blog/switchback-tests-and-randomized-experimentation-under-network-effects-at-doordash/
16. DoorDash Engineering — "Balancing Network Effects, Learning Effects, and Power in Experiments" + cluster-robust SEs — https://doordash.engineering/2022/02/16/balancing-network-effects-learning-effects-and-power-in-experiments/ ; https://doordash.engineering/2019/09/11/cluster-robust-standard-error-in-switchback-experiments/
17. Meta Research — "Testing product changes with network effects" (interference/SUTVA, cluster randomization) — https://research.facebook.com/blog/2021/8/testing-product-changes-with-network-effects/
18. Fader, Hardie, Lee — "Counting Your Customers the Easy Way: An Alternative to the Pareto/NBD Model", *Marketing Science* 2005 — https://pubsonline.informs.org/doi/10.1287/mksc.1040.0098 (PDF: https://www.brucehardie.com/papers/018/fader_et_al_mksc_05.pdf)
19. Fader & Hardie — "Probability Models for Customer-Base Analysis" (contractual vs non-contractual) — https://journals.sagepub.com/doi/10.1016/j.intmar.2008.11.003
20. Fader/Hardie — Customer-Base Analysis workshop handout (CLV as discounted cash flows, DERT) — https://brucehardie.com/talks/cba_workshop_day_2_handout.pdf
21. Fader, Hardie, Shang — BG/BB discrete-time non-contractual model, *Marketing Science* 2010 (DERT formula) — https://brucehardie.com/papers/020/fader_et_al_mksc_10.pdf
22. Jasek et al. — "Comparative analysis of selected probabilistic customer lifetime value models in online shopping" (11-model benchmark; naive overestimation ~130%) — https://doi.org/10.3846/jbem.2019.9597
23. BAHRT et al. — "Customer Lifetime Value in Video Games Using Deep Learning and Parametric Models" (Pareto/NBD top-spender underestimation) — https://arxiv.org/abs/1811.12799
24. "A Two-Stage Hurdle Gradient-Boosting Framework for Zero-Inflated CLV Prediction", *Applied Sciences* 2026 (BG/NBD+GG benchmark R²) — https://doi.org/10.3390/app16136550
25. IAB & MMA — "The Essential Guide to Marketing Mix Modeling and Multi-Touch Attribution" — https://www.iab.com/wp-content/uploads/2019/11/IAB_MMA_MTA-Guidebook_Nov-2019.pdf
26. IAB & IAB Europe — "Guidelines for Incremental Measurement in Commerce Media", Nov 2025 — https://www.iab.com/wp-content/uploads/2025/11/IAB_and_IAB_Europe_Guidelines_Incremental_Measurement_Commerce_Media_November_2025.pdf
27. Google — Meridian MMM framework (Bayesian causal inference, geo, calibration) — https://github.com/google/meridian ; methodology: https://developers.google.com/meridian/docs/causal-inference/about-mmm-causal-inference-methodology ; announcement: https://blog.google/products/ads-commerce/meridian-marketing-mix-model-open-to-everyone/
28. Meta Marketing Science — Robyn (semi-automated MMM, experiment calibration) — https://github.com/facebookexperimental/Robyn/
29. Runge & Pauwels — "Open-Source Media and Marketing Mix Modeling: Practice-Oriented Overview, Challenges, Opportunities", *Customer Needs and Solutions* 2026 — https://link.springer.com/article/10.1007/s40547-026-00161-4
30. de Haan et al. — attribution modeling chapter (touch-based/Shapley causality limits) — https://pure.rug.nl/ws/portalfiles/portal/766598829/978-3-319-05542-8_39-1.pdf
31. Gordon, Zettelmeyer, Bhargava, Chapsky — 15 Facebook experiments vs observational estimates (summarized with citations) — https://wepushers.com/frameworks/data-driven-attribution-and-mta/
32. Devriendt, Verbeke et al. — "A Unified Survey of Treatment Effect Heterogeneity Modelling and Uplift Modelling", *ACM Computing Surveys* — https://dl.acm.org/doi/fullHtml/10.1145/3466818
33. Radcliffe & Surry — "Quality Measures for Uplift Models" (Qini coefficient) — https://www.stochasticsolutions.com/pdf/kdd2011late.pdf ; significance-based uplift trees: https://www.stochasticsolutions.com/pdf/sig-based-up-trees.pdf
34. Google Analytics Help — "Known bot-traffic exclusion" (IAB/ABC International Spiders and Bots List) — https://support.google.com/analytics/answer/9888366?hl=en
35. Google Analytics Help — "About Analytics sessions" / GA4 Session metric (30-min timeout, engaged session) — https://support.google.com/analytics/answer/9191807?hl=en ; https://support.google.com/analytics/answer/12798876?hl=en
36. Opticks — "Bot Traffic in Google Analytics: What GA4 Doesn't Tell You" (list-based filtering limits) — https://optickssecurity.com/guides/google-analytics-bot-traffic
37. Bain & Company / Satmetrix — "Measuring Your Net Promoter Score" (0-10 scale, promoters/passives/detractors) — https://www.netpromotersystem.com/about/measuring-your-net-promoter-score/
38. Reichheld — "The One Number You Need to Grow", *Harvard Business Review* 2003 — https://www.researchgate.net/publication/8927283_The_One_Number_you_Need_to_Grow
39. UK Department for Business & Trade — "Investigating the prevalence and impact of fake reviews" (11-15% fake) — https://www.gov.uk/government/publications/investigating-the-prevalence-and-impact-of-fake-reviews
40. UK DBT — "Measures to Address Fake Online Reviews" impact assessment (incl. He, Hollenbeck, Proserpio, *Marketing Science* 2022, https://doi.org/10.1287/mksc.2022.1353) — https://assets.publishing.service.gov.uk/media/650c015c52e73c000d9425b6/fake-reviews-consultation-impact-assessment.pdf
41. World Economic Forum — "Fake online reviews cost $152 billion a year" — https://www.weforum.org/stories/2021/08/fake-online-reviews-are-a-152-billion-problem-heres-how-to-silence-them/
42. Olist — Brazilian E-Commerce Public Dataset (Kaggle) — https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
43. Olist delivery-cliff analysis (on-time 4.3★ vs late 2.6★; carrier ≈83% of delay) — https://datascience-projects.com/olist/insight/
44. Ehlers — "Predicting Negative Reviews in the Olist Ecosystem" — https://rafaelmehlers.com.br/projects/olist-negative-reviews
45. Shopify — "Guardrail Metrics for Ecommerce Businesses" — https://www.shopify.com/blog/guardrail-metrics
46. Datadog — CUPED variance-reduction explainer — https://docs.datadoghq.com/experiments/statistics/cuped.md
