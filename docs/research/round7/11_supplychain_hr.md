# Supply chain / manufacturing + HR / people analytics: real definitions vs our gates
Collected: 2026-11-26 · Agent: L11-supplychain-hr · Sources opened: 2 full fetches (arXiv abs, eCFR) + ~18 WebSearch result sets (search-tool summaries, not full pages; marked "partial") · Searches run: ~20
(Reddit arctic-shift API timed out repeatedly; no r/ thread is cited. HN Algolia worked but gave little. See "Not found".)

## Top takeaways (ranked by impact on our project)
- OTIF: our default `on_time_target=98` is only right for Walmart Collect-Ready. Walmart prepaid on-time is reported as 90%, in-full 95%, fine 3% of COGS on missed cases. Target and Amazon use different windows, thresholds and penalty shapes. OTIF must be a per-retailer profile, not one constant.
- Four-fifths rule: our HR-GATE-02 flags `DIR < 0.80`. UGESP 29 CFR 1607.4(D) itself says small-number differences that are not statistically significant may not be adverse impact. We already have Fisher exact code (harness.py ~l.454); make sure the gate verdict combines ratio + significance and does not hard-fail on ratio alone in small cells.
- k-anonymity: our HR-GATE-05 uses k<5. US OPM Employee Survey Playbook says suppress groups with fewer than 10 respondents; statistical agencies use 3; no EU/US law fixes the number. Make k configurable and name the convention; do not claim "regulatory".
- EU AI Act: Annex III (employment) high-risk now applies 2 Dec 2027 (Digital Omnibus, Reg. (EU) 2026/1744, in force 27 Jul 2026 per search summaries). Any doc saying 2 Aug 2026 is stale.
- EU Pay Transparency Directive: deadline 7 Jun 2026 was missed by most states (4 on time per trackers). Per-country dates differ; hard-coding a single date is wrong.
- C-MAPSS / RUL: the RUL cap (125) is a heuristic; score comparisons differ by capped vs uncapped test truth; real fleets are mostly right-censored. Our supply chain cmapss detection should warn that RUL labels are a modelling choice, not a measurement.
- NYC LL144 reality: 18 of 391 employers posted audits; nearly all reported impact ratios >0.8. A DIR gate must not be marketed as "LL144 compliance"; LL144 reports impact ratios only, with no pass/fail threshold in the law (the 0.8 comes from convention).
- Bullwhip: aggregation and seasonality mask it. Our BWR (CV^2 ratio) is the standard form, but must be computed at SKU/location level on deseasonalised data, otherwise it reads "no bullwhip".
- IBM HR Attrition dataset is fictional; high accuracy claims on it say nothing about real attrition. Benchmarks on it are a self-check only.

## Findings

### F1 — Walmart OTIF thresholds were split (on-time collect 98%, prepaid 90%, in-full 95%); fine is 3% of COGS
- Year / type: blog (supplier-services, not Walmart primary), 2024-2026
- Source: "Walmart OTIF vs SQEP", inymbus.com/blog/walmart-otif-vs-sqep; "The Walmart OTIF Fine, the 3% Rate, and What Drives a Miss", pixelsandclicks.net; getproductiv.com guide. (via WebSearch)   Verified: partial (search summary only; sources are vendor blogs and disagree: some still say flat 98%)
- Evidence: Summaries say on-time Collect Ready 98% of cases, prepaid 90%, in-full 95%, tracked at case level against Must-Arrive-By-Date; chargeback is 3% of COGS on missed cases; billing moved monthly to quarterly Feb 2024. One source claims aggregate fines run ~0.16% of COGS (Uber Freight via Forbes; not verified).
- Pain point / failure mode: one "OTIF" number hides which retailer rule, which level (case vs PO line vs shipment), which window.
- Implication: our constants (`_DEFAULT_OTIF_ON_TIME_TARGET_PCT=98`, in-full 95, fine 3%) match Walmart Collect-Ready only. Add a `retailer_profile` (walmart_collect / walmart_prepaid / target / amazon / custom) and state the level (case/line/shipment). Soften comment that says these are "the" benchmarks. Verify against Walmart Supplier Center before any hard claim.

### F2 — Target and Amazon OTIF-style rules differ in window, threshold and penalty; sources conflict
- Year / type: blog (vendor-compliance), 2025-2026
- Source: getproductiv.com/otif-compliance-guide; jascicloud.com chargebacks guide; retailpath.ai OTIF disputes (via WebSearch)   Verified: partial; claims conflict between sources
- Evidence: Target reported as "Perfect Order"-style program with ~1-hour appointment window and either 5% COGS / 100% compliance or 95% OTIF (sources conflict); Amazon uses scorecards plus 2-6% penalties scaling with fill rate; dispute windows 18 months (Target) and 30 days (Amazon) per one source each.
- Pain point: agents compute one OTIF and compare to Walmart's number for every customer.
- Implication: do not encode Target/Amazon numbers as facts. Expose them as user-supplied parameters; add a gate "OTIF definition declared" (level, window, early-arrival rule, partial-ship rule) that WARNs if missing.

### F3 — Early-arrival and tolerance window handling is a definitional choice we hard-code at 1 day
- Year / type: blog; our code
- Source: search summaries above; our `_DEFAULT_OTIF_EARLY_WINDOW_DAYS = 1.0` in services/supply_chain_harness/harness.py   Verified: partial
- Evidence: summaries describe Walmart measurement against MABD (late by one day fails); Target "+/- one day for non-perishables" appears in one source only; another says 30-minute / 1-hour appointment windows.
- Implication: the 1-day default is ad hoc. Label it "default, override per retailer" in the gate output.

### F4 — Four-fifths rule text itself conditions on statistical significance and sample size
- Year / type: regulator (29 CFR 1607.4(D), UGESP, 1978)
- Source: https://www.law.cornell.edu/cfr/text/29/1607.4   Verified: yes (page fetched)
- Evidence: Rule: selection rate below four-fifths of the highest group's rate is generally evidence of adverse impact. Same paragraph: "Smaller differences in selection rate may nevertheless constitute adverse impact" where significant in statistical and practical terms; greater differences may not where "based on small numbers and are not statistically significant".
- Pain point: treating 0.80 as a bright line is not what the regulation says.
- Implication: our HR-GATE-02 should output ratio + Fisher/z p-value + cell counts, and downgrade to WARN (not FAIL) when n is small and p is not significant; UPGRADE note when ratio >=0.8 but p<0.05 with practical size. Cite the text above, not "EEOC law".

### F5 — Four-fifths vs significance tests: low power, frequent disagreement, Fisher is conservative
- Year / type: papers (Morris & Lobsenz 2000; Collins & Morris 2008; Bazile v. City of Houston expert analyses)
- Source: researchgate listings of "Significance Tests and Confidence Intervals for the Adverse Impact Ratio" and "Testing for Adverse Impact When Sample Size Is Small"; adverse-impact.com primer; dciconsult blog on Bazile (via WebSearch)   Verified: partial
- Evidence: Summaries: both the 4/5 rule and tests have low power at typical n; Fisher's exact is overly conservative at small n; one study reports 4/5 and chi-square disagree 10-40% of the time depending on n; worked example ratio 0.75 gives Fisher p=0.67 (I did not recompute). Courts rely more on significance tests than the 4/5 rule.
- Pain point: both false positives (small n) and false negatives (large n, tiny gaps flagged significant).
- Implication: report the ratio, an exact or mid-p/Z_IR test and a CI for the ratio. Our Fisher implementation is sound in direction; consider mid-p or Z_IR option for small cells. Add a regression test with a 0.75 / small-n example.

### F6 — Algorithmic-fairness critics: "four-fifths rule is not disparate impact"
- Year / type: papers (Georgetown Law Technology Review, Raghavan & Kim 2024; arXiv 2202.09519)
- Source: georgetownlawtechreview.org Raghavan_Kim; arxiv.org/pdf/2202.09519 (via WebSearch)   Verified: partial (not opened)
- Evidence: Both argue the rule is a rule of thumb for enforcement screening, over- and under-inclusive when applied rigidly, and that disparate impact law also involves business necessity and less-discriminatory alternatives.
- Implication: doc wording: "screening heuristic", never "passes/fails EEOC". Keep gate non-blocking by default.

### F7 — NYC Local Law 144 "null compliance": 18 audits and 13 notices among 391 employers
- Year / type: paper (FAccT 2024, Wright et al., Cornell/CAT Lab/Data & Society/Consumer Reports)
- Source: https://arxiv.org/abs/2406.01399   Verified: yes for headline numbers (abstract fetched); details from search summary
- Evidence: 155 student investigators, 391 employers; 18 posted audit reports, 13 notices; of 267 with NYC jobs, 14 (5%) audits, 12 (4%) notices (search summary); nearly all reported impact ratios >0.8; employer discretion over "in scope" makes absence uninterpretable; ~20% of impact ratios had omitted info (search summary).
- Pain point: audit regime produces few, favourable, hard-to-find results.
- Implication: our DIR output should not be positioned as LL144 audit-ready unless it implements LL144 categories (sex, race/ethnicity, intersectional; scoring rate vs selection rate; excluded category <2% rule: UNVERIFIED here, check 6 RCNY 5-300). Add note that LL144 requires impact ratios but not a pass/fail cutoff.

### F8 — Companion study: only 19 publicly posted audits found in interview study
- Year / type: paper (arXiv 2402.08101, "Auditing Work")
- Source: https://arxiv.org/pdf/2402.08101 (via WebSearch)   Verified: partial
- Evidence: Search summary says the study could find only 19 employers who had publicly posted audits.
- Implication: no gate; context for roadmap priority (LL144 tooling is a thin market).

### F9 — Mobley v. Workday: nationwide ADEA collective preliminarily certified (16 May 2025); HiredScore added (7 Jul 2025)
- Year / type: litigation (N.D. Cal. 3:23-cv-00770, Judge Rita Lin)
- Source: clearinghouse.net/case/44074; hklaw.com 2025/05 note; laborandemploymentlawinsights.com 2025/07 (via WebSearch)   Verified: partial (docket not opened)
- Evidence: Collective: applicants 40+ denied recommendations via Workday since 24 Sep 2020; theory is Workday as agent using AI scoring/ranking/screening; Workday said ~1.1 billion applications rejected in the period. Preliminary only; decertification possible. Later items (notice plan Dec 2025; opt-in to Mar 2026; Mar 2026 ruling on applicants under ADEA) come from a newsletter and are UNVERIFIED.
- Pain point: age is a protected attribute that HR datasets often lack, so DIR checks by sex/race miss the litigated axis.
- Implication: add age-40+ as a first-class protected attribute in HR-GATE-02 (we should check it handles `age`/`birth_date` -> 40+/under-40 split); note vendor-liability trend in docs.

### F10 — EU AI Act: employment (Annex III) high-risk obligations delayed to 2 Dec 2027
- Year / type: regulator / law firm summaries (Reg. (EU) 2026/1744 "Digital Omnibus on AI")
- Source: Gibson Dunn, Cooley, usercentrics, ActuIA, obligara.com pages (via WebSearch)   Verified: partial (confirms round7/14 note; official EUR-Lex not opened)
- Evidence: Deal 7 May 2026, Council approval 29 Jun 2026, in force 27 Jul 2026 per summaries; Annex III 2 Aug 2026 -> 2 Dec 2027; Annex I -> 2 Aug 2028; classification of recruitment, evaluation, promotion, termination, monitoring as high-risk unchanged; Art. 50 and GPAI dates unchanged.
- Implication: grep docs/README for "August 2026"/"2 Aug 2026" and fix; state both original and amended date with "verify EUR-Lex".

### F11 — EU Pay Transparency Directive: most member states missed 7 Jun 2026
- Year / type: law-firm trackers (Littler, Pinsent Masons, Lockton, Trusaic), 2026
- Source: littler.com eleventh-hour post; remoteworkeurope.eu transposition tracker (via WebSearch)   Verified: partial
- Evidence: Four of 27 on time (Slovakia, Italy, Lithuania, Malta); Greece later (Law 5316/2026, 6 Jul 2026); Germany no draft as of Sep 2026; Sweden halted 26 Mar 2026; Italy reporting from 1 Jan 2027; Lithuania data submission 1 Jan 2027. 5% gap / joint pay assessment details not confirmed in these results.
- Implication: our pay-equity (Oaxaca-Blinder, compa-ratio) outputs should treat "5% adjusted/unadjusted gap threshold" as directive text to be checked per country; make jurisdiction a parameter; no hard-coded deadline.

### F12 — Small-cell thresholds: 3 (statistical agencies), 5 (survey vendors), 10 (US OPM; NCHS moved 5 -> 10)
- Year / type: guidance (OPM Employee Survey Playbook; vendor docs)
- Source: https://www.opm.gov/chcoc/latest-memos/employee-survey-playbook.pdf; koji.so k-anonymity; arXiv 2204.12001 (via WebSearch)   Verified: partial
- Evidence: OPM: suppress groups with fewer than 10 respondents, higher when attribute combinations could identify; EU/US law gives no explicit cell-size rule per arXiv survey; k-anonymity fails to homogeneity (all k share one answer) and complementary suppression needed (subtraction from totals).
- Pain point: single-table k>=5 check misses cross-tab and subtraction attacks.
- Implication: HR-GATE-05 (k<5) is a convention. Make `k` configurable (default 5, show 10 for survey/government). Add checks: cross-tab combinations, homogeneity (l-diversity-lite: all same outcome), and complementary suppression note. Do not label "GDPR/HIPAA-required".

### F13 — IBM HR Analytics Attrition (1,470 rows, 35 cols) is fictional; accuracy claims on it are meaningless
- Year / type: dataset card + papers (Kaggle; Sci Reports 2026 note; arXiv 1807.04081)
- Source: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset ; nature.com/articles/s41598-026-36424-2 (via WebSearch)   Verified: partial
- Evidence: Kaggle says fictional dataset created by IBM data scientists; no hire/exit dates; many repos report ~89% accuracy and some phrase findings as about IBM.
- Implication: our HR validation (benchmark/real_data/hr_validation_report.md) runs on this kind of data; flag as synthetic in the report and avoid presenting results as real-world validation. Add a "synthetic-benchmark fingerprint" warning if columns match (EmployeeCount=1, StandardHours=80, Over18=Y constants).

### F14 — Attrition leakage and right-censoring: blank exit date != "retained"
- Year / type: practitioner repos/blogs (KushPatel29/hr-attrition-analytics; metricgate; intelliHR; sparkbay)
- Source: github.com/KushPatel29/hr-attrition-analytics; metricgate.com/blogs/employee-churn-survival-analysis (via WebSearch)   Verified: partial
- Evidence: Warnings against tenure or notice/offboarding features (AUC 1.000 "reads as a confession"); active employees are censored; exits / ending headcount denominator misleading; Kaplan-Meier/Cox recommended.
- Implication: matches our HR-GATE-01 (post-termination leakage) and HR-GATE-03 (censored tenure). Add: warn when a `termination_date` null share is high and target is built as `is_null(termination_date)==0` with no observation-end date; recommend cohort with fixed exposure window. Low-grade sources (repos/blogs): treat as support, not proof.

### F15 — C-MAPSS RUL labels: piecewise-linear cap (125) is a heuristic; evaluation conventions differ
- Year / type: papers and repos (Sci Reports 2025 interpretable ensemble; GitHub rul-cmapss repos; PMC13807794) (via WebSearch)
- Source: nature.com/articles/s41598-025-23473-2; github.com/AbhiramPollur/rul-cmapss   Verified: partial
- Evidence: Cap 125 is conventional (160 sometimes for six-condition subsets); some score vs capped test truth, others vs raw RUL file so RMSEs are not comparable; Sci Reports paper lists no maintenance events/sensor failure, limited fault modes and says not to infer real-fleet performance.
- Pain point: "RUL" is a modelling choice, not an observed target.
- Implication: when `unit_number`+`time_in_cycles` detected, emit finding: "RUL label definition (cap/uncapped) must be declared; split by unit not row; test truth is RUL_FD00x.txt at last cycle". Check we split by unit (leakage across engines).

### F16 — Real fleets: right-censored, maintained before failure; run-to-failure data rare
- Year / type: papers/repos (same search); arXiv 2607.26038 federated longitudinal-survival (UNVERIFIED content beyond title)
- Source: github.com (cmapss-rul-uncertainty); arxiv.org/pdf/2607.26038 (via WebSearch)   Verified: partial
- Evidence: One repo treats test engines as right-censored at last observed cycle; pooled median life 202 (198-213) vs 199 (195-206) true (repo's own result, not peer reviewed).
- Implication: add a PdM gate: if no failure events for >50% of units, say "censored fleet: classification of RUL is invalid; use survival / event-time models".

### F17 — PHM Society challenges mostly rig/simulator data; only 2024 uses fielded engines (7 engines)
- Year / type: challenge pages (data.phmsociety.org)
- Source: data.phmsociety.org/phm2024-conference-data-challenge/ ; /phm2023-conference-data-challenge/ ; /2022-phm-conference-data-challenge/ (via WebSearch)   Verified: partial
- Evidence: 2022 PCB: 11 classes, ~95% healthy (IJPHM review). 2023 gearbox: held-out fault levels/conditions on purpose to test generalisation. 2023 Asia-Pacific spacecraft: simulated (177 runs per a winner paper). 2024 helicopter turbine: 7 engines, 4 train, asset IDs removed, observations shuffled, needs confidence outputs.
- Pain point: benchmarks reward in-distribution fit; challenges now test out-of-distribution and calibrated confidence.
- Implication: add "group-aware split" and "extrapolation to unseen operating condition" angles; consider reporting calibration (coverage) in PdM angle.

### F18 — OEE: 85% "world class" is Nakajima's TPM target (0.90x0.95x0.99); planned-downtime treatment differs
- Year / type: blogs (reliamag, lean6sigmahub, oepartners, IAEC) (via WebSearch)
- Source: reliamag.com/topics/guides/how-to-calculate-oee; lean6sigmahub.com "The OEE Lie"   Verified: partial
- Evidence: OEE = A x P x Q; sources disagree on whether planned stops/changeovers count in availability; reclassification can inflate OEE; one worked example 85.7% vs 76.0% corrected; average OEE ~60% claim is unsourced.
- Implication: our OEE check (if we compute A*P*Q) should verify A, P, Q in [0,1], P<=1 (P>1 = wrong ideal cycle time), and print the planned-downtime definition used. Do not call 85% a universal benchmark.

### F19 — Cpk 1.33 threshold: convention, not law; requires stable, normal-ish process
- Year / type: our code comment ("NIST") + general SPC practice
- Source: our harness.py `_SPC_CAPABILITY_THRESHOLD = 1.33`   Verified: UNVERIFIED (not re-opened; 1.33 is the common automotive/AIAG minimum, 1.67 for critical characteristics)
- Implication: check we only compute Cpk after a stability check (control chart / no out-of-control points) and mention Ppk vs Cpk; attribute 1.33 to "common industry convention", not NIST.

### F20 — Bullwhip: aggregation and seasonality hide it; wholesale shows it, retail does not at industry level
- Year / type: papers (Cachon, Randall & Schmidt 2007; Bray & Mendelson 2012; "Masking the Bullwhip Effect in Retail")
- Source: semanticscholar listing of "In Search of the Bullwhip Effect"; researchgate "Masking the Bullwhip Effect in Retail" (via WebSearch)   Verified: partial
- Evidence: Industry-level quarterly data: bullwhip in wholesale, not retail/most manufacturing; firm-level panel of 4,689 US public firms: positive in 30 of 31 industries deseasonalised vs 26 with seasonality (per one secondary summary); aggregation across products/locations/time masks it.
- Implication: BWR gate must (a) require same-granularity order and demand series, (b) deseasonalise or flag seasonality, (c) warn at aggregate level that absence of bullwhip is uninformative. Matches our definition (variance of orders/demand, normalised); acceptable.

### F21 — Croston vs SBA vs TSB: SBA is the benchmark, but MA can win and TSB handles obsolescence
- Year / type: papers/blog (Syntetos & Boylan 2005 lineage; OSCM Vol.16 No.3 2023; arXiv 2204.08283; cogniqai 2026 backtest)
- Source: journal.oscm-forum.org 2023 paper 10; cogniqai.ai/blog/intermittent-demand-forecasting-croston-sba-tsb-2026 (via WebSearch)   Verified: partial (OSCM excerpt garbled; blog is a single backtest)
- Evidence: SBA halves Croston bias in the blog test, but a 13-week moving average had lowest MASE (0.817 vs TSB 0.831 vs Croston 0.913); OSCM 2023 paper says "Croston's original is to prefer" on its data; accuracy depends on alpha (Cardiff study: SBA best at alpha 0.15-0.2).
- Implication: our SBA shortcut `croston*(1-alpha/2)` is the correct published form. Add TSB and a naive/MA benchmark to the lumpy-demand angle and report MASE vs benchmark so the agent does not assume Croston/SBA is better. ADI 1.32 / CV^2 0.49 cutoffs are the Syntetos-Boylan-Croston scheme (matches ours).

### F22 — Supply-chain AI pilot failure: attributed mainly to data/master data, but statistics are secondary and unverifiable
- Year / type: blogs citing Gartner/MIT/BCG (2025-2026)
- Source: Gartner 26 Feb 2025 "Lack of AI-Ready Data Puts AI Projects at Risk" (not opened); blogs: cxtms.com, aimagicx.com, heizen.work (via WebSearch)   Verified: partial / UNVERIFIED for figures
- Evidence: Gartner (as relayed) predicts abandonment of 60% of AI projects lacking AI-ready data through 2026; "<30% of SC pilots reach production" attributed inconsistently (Gartner vs MIT CTL); post-mortem pattern: clean pilot extract, then production integration (POS/ERP/weather IDs and cadences) breaks it; master-data ownership missing.
- Implication: our gates (UoM, ID uniqueness, cross-table keys) fit the failure mode. Do not cite the 85%/23%/68% figures. Roadmap: a cross-table key/ID consistency check (ERP vs WMS vs TMS) is where pilots die and we only profile one table.

### F23 — Four-fifths in EU context: no equivalent legal rule
- Year / type: vendor blog (radiushire.com "Four Fifths Rule: How to Check Adverse Impact in the EU")
- Source: radiushire.com/frontline/four-fifths-rule-adverse-impact-eu (via WebSearch; not opened)   Verified: UNVERIFIED
- Implication: for EU data, label the DIR check "US UGESP heuristic"; EU indirect discrimination uses a different, case-law test.

### F24 — LL144 rule text: impact ratio = selection rate (or scoring rate) / highest category; no pass/fail threshold; <2% categories may be excluded
- Year / type: regulator (NYC DCWP Notice of Adoption, 6 RCNY 5-300, final rule 6 Apr 2023, enforcement 5 Jul 2023)
- Source: rules.cityofnewyork.us DCWP-NOA PDFs; natlawreview.com final-regulations article (via WebSearch)   Verified: partial (rule PDFs not opened)
- Evidence: Scoring rate = share above median score of full sample; categories required: sex, race/ethnicity, intersectional; auditor may exclude a category under 2% of data from impact ratios with justification and counts; law sets no minimum ratio.
- Implication: if we claim LL144 support, implement scoring-rate variant (above-median), intersectional cells, unknown-category count, and the 2% exclusion with counts. Otherwise say "not LL144 audit". The 0.8 cut is borrowed from UGESP, not LL144.

### F25 — ASN/EDI 856: label-vs-ASN mismatch (SSCC), quantity and hierarchy errors drive chargebacks; no hard error-rate data
- Year / type: blogs (crstl.ai, archents 2026, pixelsandclicks, stacksync)
- Source: archents.com/2026/07/10/edi-856-asn-exceptions/ ; crstl.ai/blog/edi-856-advance-ship-notice (via WebSearch)   Verified: partial
- Evidence: Common causes: SSCC mismatches, quantity discrepancies, late/missing ASNs, missing fields, HL hierarchy errors; labels printed from one system and 856 from another; some retailers accept structurally valid but wrong 856 and deduct weeks later. Quoted chargeback ranges (1-5% invoice; $25-$200 per incident) are vendor claims.
- Implication: add an ASN-vs-receipt reconciliation angle (shipped qty vs received qty, SSCC uniqueness, ASN timestamp before arrival). No gate for ASN sent-time unless columns exist.

### F26 — Silent sensor faults (drift, stuck-at, spikes) hurt RUL models more than missing data
- Year / type: paper (MDPI Sensors 26(22):7290, "Silent Sensor Faults in RUL Prediction"), plus vendor notes
- Source: https://www.mdpi.com/1424-8220/26/22/7290 (via WebSearch)   Verified: partial (abstract-level summary)
- Evidence: Drift and impulsive spikes degrade RUL far more than visible data loss; conformal intervals lose coverage while barely widening. Vendor notes: flatline (e.g. vibration sensor stuck at 0.0) looks like false normal; about 15% of readings needed cleaning in one case study (Blueflame, vendor claim).
- Implication: add stuck-at (zero-variance run length) and drift (trend vs neighbours) checks to the PdM/timeseries sensor angle if not present; missing-rate check alone is not enough.

### F27 — Performance ratings are inflated and compressed by design; rank-based comparisons are more robust
- Year / type: paper (Golman & Bhatia 2012, Accounting, Organizations and Society 37(8):534-543); arXiv 1908.01718
- Source: https://ideas.repec.org/a/eee/aosoci/v37y2012i8p534-543.html ; arxiv.org/pdf/1908.01718 (via WebSearch)   Verified: partial
- Evidence: Biased upward ratings arise rationally when managers dislike unfavourable errors more; assigned ratings have lower variance than true competence; top-bounded scales make leniency and compression co-occur; ranks are invariant to year-to-year leniency shifts (loose paraphrase of garbled text).
- Implication: we have per-manager rater z-scores with empirical-Bayes shrinkage (harness.py ~l.338): consistent with this literature. Add warning that rating as an outcome in pay/promotion DIR inherits rater bias, and that cross-year comparisons need rank or within-cycle standardisation.

## Contradictions & caveats
- OTIF numbers conflict across vendor blogs (flat 98% vs 90/95/98 split; Target 5%/100% vs 95%). No Walmart/Target primary document was opened.
- Mobley status beyond mid-2025 comes from one newsletter; verify on docket.
- Four-fifths: UGESP supports both "ratio is evidence" and "small non-significant gaps may not be adverse impact". Critics (Georgetown LTR) go further. Both views are true; our gate needs both numbers.
- Supply-chain failure-rate statistics are repeated in blogs without traceable primaries.
- C-MAPSS evidence is from repos and a few papers; no dedicated critique paper found.

## Gaps vs our project
Need (people clearly ask): per-retailer OTIF profiles; OTIF level/window declaration; age 40+ protected-attribute handling; significance + CI next to DIR; configurable k and cross-tab suppression; jurisdiction parameter for EU Pay Transparency; censored-fleet warning for PdM; cross-system key consistency (ERP/WMS/TMS); benchmark baselines (MA/naive) for intermittent demand; synthetic-dataset fingerprint.
Nobody asked for: claiming "EEOC / LL144 / GDPR compliant"; single universal 85% OEE or 1.33 Cpk "world class" language.

## Gate-by-gate match table (ours vs real definition)
| Our check | Real/regulatory? | Status |
|---|---|---|
| HR-GATE-02 DIR<0.80 | UGESP 1607.4(D) heuristic, with significance caveat | Partial: matches ratio, must add significance/small-n logic |
| HR-GATE-05 k<5 | Convention (3/5/10) | Ad hoc but defensible; make configurable |
| HR-GATE-03 censored tenure | Standard survival practice | Matches practice |
| HR-GATE-01 post-termination leakage | Practitioner consensus | Matches practice |
| HR-GATE-04 compa-ratio 0.3-3.0 | No standard | Ad hoc |
| OTIF 98/95/3% | Walmart (Collect-Ready 98; prepaid 90) reported | Partial, retailer-specific |
| Cpk 1.33 | Industry convention | Matches convention; attribution "NIST" UNVERIFIED |
| Croston/SBA, ADI 1.32 / CV2 0.49 | Syntetos-Boylan literature | Matches |
| BWR | Cachon et al. variance ratio | Matches; granularity caveat |
| ABC z = 2.33/1.96/1.65, CSL 99/97.5/95 | Textbook z values; class->CSL mapping is a policy choice | Math correct, mapping ad hoc |
| OEE A*P*Q | Nakajima / SEMI-style; planned-downtime varies | Matches formula, definitions vary |

## Not found / could not verify
- r/supplychain, r/logistics, r/humanresources, r/peopleanalytics threads: arctic-shift API timed out ("Timeout. Maybe slow down a bit"); no thread cited.
- HN: no relevant high-score threads found beyond Mobley v. Workday items (44322800 "AI Bias Lawsuit Against Workday Reaches Next Stage", 7 pts; not opened).
- Not researched in depth: Amazon hiring tool (2018 Reuters), HireVue, HRIS export problems, UoM-error incidents, WMS/ERP/TMS mismatch studies, Walmart/Target primary documents, Local Law 144 rule PDFs (only via summaries).
