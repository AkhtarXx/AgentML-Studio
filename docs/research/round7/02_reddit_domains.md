# L02 — Domain practitioner communities (Reddit, by industry)
Collected: 2026-11-27 · Agent: L02-reddit-domains · Sources opened: ~14 threads (post and/or comments via arctic-shift API) · Searches run: ~45
STATUS: PARTIAL DRAFT 1 (accounting, healthcare, ecommerce started; banking, supply chain, HR, time-series pending). Reddit is not indexed by WebSearch; all threads were read through the arctic-shift archive API. Scores are archive snapshot values.

## Top takeaways (ranked)
- Accounting/audit: practitioners call Benford "low value", "too noisy", often an offshore automated step; it flags groups, not items. Our Benford gate must report per-group (vendor/account/user/month) fit and never claim fraud.
- Audit "completeness of population" (recompute TB from the extract) is the real first gate people ask about; a reconciliation-to-control-total gate is missing from most tools.
- Ecommerce: platform numbers never agree (Meta 7d-click/1d-view vs Shopify order-created; payouts vs QuickBooks differ by fees/refunds/timing). A cross-source reconciliation check is wanted; a single-table harness cannot do it.
- Healthcare: analysts say the real problem is trust, silos and home-grown extracts, not statistics; EHR report requests are low priority. Gates must be explainable to non-technical leaders.
- Most "AI tool" replies in r/ecommerce are vendor self-promotion; treat as marketing, not evidence.

## Findings
### F1 — Auditors say Benford is routine but low-value, automated and often run offshore
- Year / type: 2020 reddit
- Source: r/Accounting "Anyone use Benford's Law in their work?" (score 5, 10 comments, 2020-02-25) https://reddit.com/r/Accounting/comments/f9cqu3/anyone_use_benfords_law_in_their_work/   Verified: yes
- Evidence: A former PwC staffer says the whole test was automated: entire ledger uploaded to an internal portal, offshore teams ran Benford plus tests for unusual posters, out-of-hours entries and odd account combinations (comment score 6). Another notes Benford cannot identify which transactions distort the curve; a T&E example had one common unusual price (e.g. 14.88) bending the curve on a small sample.
- Pain point / failure mode: repeated natural price points (not fraud) and small N break first-digit tests; no item-level attribution.
- Implication for our harness: keep Benford but (a) require min N and flag price-point clustering (share of top repeated values), (b) report digit-level deviation contributors, (c) soften any "fraud" language.

### F2 — Benford "pointless & low value", "nobody took it seriously"
- Year / type: 2020 reddit
- Source: r/Accounting "Benford's law" (score 3, 19 comments, 2020-11-09) https://reddit.com/r/Accounting/comments/jqv0sf/benfords_law/   Verified: yes
- Evidence: commenters (scores ~3) say not every Big 4 office runs it, it "always came back within bounds", and it tells you numbers look funky, not that fraud occurred.
- Pain point / failure mode: low signal-to-noise, no actionability.
- Implication for our harness: Benford output should be a triage ranking with a stated false-positive caveat, not a pass/fail gate; consider downgrading it from "critical" in the accounting profile.

### F3 — Benford works better by groups (vendor/account/user/month); ML anomaly detection suggested for JEs
- Year / type: 2026 reddit
- Source: r/Accounting "Does anyone have an opinion on whether Benford's Law is appropriate for selecting a sample of manual..." (score 0, 2 comments in listing, 2026-02-06) https://reddit.com/r/Accounting/comments/1qxniif/does_anyone_have_an_opinion_on_whether_benfords/   Verified: yes
- Evidence: an internal auditor says Benford highlights unusual groups, not items, and monitors fit monthly or per category, staff or vendor. Another proposes flag features (amount, weekend, holiday, account proxy) into an isolation forest. A skeptic expects many false positives (all comments score 1-3).
- Pain point / failure mode: one global Benford statistic hides localized anomalies.
- Implication for our harness: add grouped Benford (by a chosen categorical column) and a JE-flag feature set (weekend/holiday/round/after-hours/posting user) to the accounting playbook.

### F4 — Small-shop case: Benford "doesn't prove it one way or another"; reversing variances are timing
- Year / type: 2025 reddit
- Source: r/Accounting "Benford law calculators and how to handle concerning results" (score 1, 13 comments, 2025-09-15) https://reddit.com/r/Accounting/comments/1nhldr1/benford_law_calculators_and_how_to_handle/   Verified: yes
- Evidence: senior commenters say variances that reverse month to month are usually sale-date vs cash-receipt timing; one-directional variance is different. Benford alone does not justify action; the client will ask for support and sampling (scores 2-5).
- Pain point / failure mode: acting on a distribution flag without a timing explanation.
- Implication for our harness: pair any Benford flag with a timing/cutoff check and a "variance direction persistence" check before escalating.

### F5 — Completeness of audit population is a recurring beginner question with thin answers
- Year / type: 2018/2023 reddit
- Source: r/Accounting "How to check completeness for revenue cutoff population?" (score 1, 2023-01-31) https://reddit.com/r/Accounting/comments/10pmkip/how_to_check_completeness_for_revenue_cutoff/ ; "Audit - Population Completeness" (score 1, 2018-09-19) https://reddit.com/r/Accounting/comments/9h5zr8/audit_population_completeness/   Verified: partial (2023 thread replies are thin or deleted; 2018 thread read only as listing)
- Evidence: replies are "how did they do it last year?". The standard method (recompute balances from entries, agree to TB) appeared in a Journal of Accountancy 2021 search summary I did not open in full: UNVERIFIED in detail.
- Pain point / failure mode: juniors do not know how to prove the extract is complete.
- Implication for our harness: add a gate "extract reconciles to a supplied control total / TB" plus document-number sequence-gap and row-count checks.

### F6 — Tick-and-tie: manual notation and paid PDF plugins, not data-quality tooling
- Year / type: 2025 reddit
- Source: r/Accounting "How do you guys tick and tie?" (score 20, 17 comments, 2025-08-22) https://reddit.com/r/Accounting/comments/1mx6hxj/how_do_you_guys_tick_and_tie/   Verified: yes
- Evidence: replies explain tickmark conventions (f = foot, cf = crossfoot); one recommends the Tic Tie Calculate Adobe plugin at about 150 per year as stated by the commenter (score 13).
- Pain point / failure mode: footing and crossfooting are manual.
- Implication for our harness: a foot/crossfoot check (embedded subtotal rows, row totals vs column totals) is a cheap, recognizable gate.

### F7 — Ecommerce: Meta, Shopify and others never reconcile; "attribution is interpretation"
- Year / type: 2026 reddit
- Source: r/ecommerce "Why your Meta and Shopify sales data never match..." (score 5, 13 comments, 2026-05-06) https://reddit.com/r/ecommerce/comments/1t52xma/why_your_meta_and_shopify_sales_data_never_match/   Verified: yes
- Evidence: OP: Meta uses 7-day click/1-day view while Shopify records at order creation; Shopify conversion path is often empty. Top comment: Meta over-claims, Shopify under-claims; inconsistent UTM naming makes reports useless. A tracking-app vendor comment argues empty paths mean no visit existed (vendor; biased).
- Pain point / failure mode: summed platform-attributed revenue exceeds real orders; UTM chaos.
- Implication for our harness: ecommerce profile: add UTM case/variant cardinality check ("Facebook"/"facebook"/"fb") and warn that attributed revenue summed across platforms can exceed order revenue.

### F8 — Multi-system mismatch (Shopify, Stripe, QuickBooks, spreadsheet inventory)
- Year / type: 2026 reddit
- Source: r/ecommerce "How do you handle mismatched data across multiple systems..." (score 6, 9 comments, 2026-02-08) https://reddit.com/r/ecommerce/comments/1qz7idf/how_do_you_handle_mismatched_data_across_multiple/   Verified: yes
- Evidence: advice: QBO plus A2X for revenue/COGS, an IMS such as Finale; a commenter says Amazon/Walmart order lifecycles do not map to Shopify's model; another reconciles Shopify payouts to QuickBooks deposits and blames "fees, refunds, or timing" while promoting their own tool (low trust). Several replies were auto-removed for new accounts.
- Pain point / failure mode: forcing one schema early creates exception handling; payouts differ from orders.
- Implication for our harness: a payout identity gate (gross - refunds - fees = net payout) when those columns exist.

### F9 — Behavioral-health analyst: home-grown extracts, distrust of data, one-person IT
- Year / type: 2024 reddit
- Source: r/healthIT "Data Analytics in Behavioral Health Needs Serious Work" (score 17, 8 comments, 2024-10-29) https://reddit.com/r/healthIT/comments/1gehp73/data_analytics_in_behavioral_health_needs_serious/   Verified: yes
- Evidence: about 3000 patients per year, sole analyst; org filled EHR gaps with home-grown solutions. Top reply (an EHR architect) says this leads to poor data quality then distrust, and needs executive support for a data policy. Another replier works across federated orgs with only canned EHR reports.
- Pain point / failure mode: silos, canned reports, no governance.
- Implication for our harness: healthcare output should list provenance/definition questions (which system, which report, which measure definition), not only statistics.

### F10 — Getting data out of Epic is a request-queue problem; satisfaction data is not in Epic
- Year / type: 2018 reddit
- Source: r/healthIT "How to extract data from Epic?" (score 13, 24 comments, 2018-06-29) https://reddit.com/r/healthIT/comments/8unqk7/how_to_extract_data_from_epic/   Verified: yes
- Evidence: top comment (18): go through your Epic champion or report writers; resident requests are low priority. Others: surveys come from third-party vendors so scores are not in Epic; "anonymously" really means de-identified.
- Pain point / failure mode: users conflate anonymous vs de-identified.
- Implication for our harness: HIPAA Safe Harbor help text should state the anonymous vs de-identified distinction explicitly.

### F11 — Healthcare: "how nasty is EHR data" — free text, code explosion, workarounds, 15 date formats
- Year / type: 2023 reddit
- Source: r/datascience "How nasty healthcare data is? How did you clean it?" (score 15, 37 comments, 2023-04-08) https://reddit.com/r/datascience/comments/12ftbhs/how_nasty_healthcare_data_is_how_did_you_clean_it/   Verified: yes
- Evidence: top comment (36): lots of free text, massive, pandas insufficient. (19): diagnosis and procedure codes are huge and need extra reference data. (13): stakeholders must explain DQ oddities caused by working around EHR limitations; appointment data is inexplicable to outsiders. ED principal analyst (10): you must understand how data is captured. (9): "dates in 15 different numerical formats" and many time zones.
- Pain point / failure mode: meaning of a field depends on workflow; mixed date formats/time zones; free text.
- Implication for our harness: healthcare gate: mixed date-format / timezone detection per column; free-text column detection routed to PHI scan; ask for data dictionary and capture workflow as a required context question.

### F12 — Claims data: dimensionality of ICD-10 x CPT/HCPCS and dollars distorted by price/region
- Year / type: 2024 reddit
- Source: r/datascience "How do you analyze healthcare claims data?" (score 18, 8 comments, 2024-02-02) https://reddit.com/r/datascience/comments/1ah86x7/how_do_you_analyze_healthcare_claims_data/   Verified: yes
- Evidence: an actuary/data scientist (comment 18) warns clustering on ICD/CPT has "insane" dimensionality and needs reduction; a former Travelers/Cigna/Optum analyst (7) says spend varies with inflation and regional prices so utilization may be a better target; another advises ICD-10 bucket binary flags over a lookback window.
- Pain point / failure mode: raw codes as categorical features; unadjusted spend as target.
- Implication for our harness: for claims-shaped tables, warn on high-cardinality code columns (suggest roll-up to chapter/CCS), and warn when a currency target spans multiple years/regions without adjustment.

### F13 — IV above ~0.5 is a folk rule; a 20-year scorecard builder says IV near 1 only once, from a leaked target
- Year / type: 2025 reddit
- Source: r/datascience "Getting High Information Value on a credit scoring model" (score 9, 9 comments, 2025-03-31) https://reddit.com/r/datascience/comments/1jnwt7l/getting_high_information_value_on_a_credit/   Verified: yes
- Evidence: OP gets IV 1.0-1.5 on 3 of 15 features and cites "theory" that >0.5 means leakage. A commenter (3): IV>=1 suggests fundamental error; in 20+ years they saw it once, when the dependent variable was accidentally included. Another (5): "is there a late payment" is legitimately very predictive of future delinquency, so check whether it is leak or natural. Another: test with/without the feature, be suspicious of AUC 0.9.
- Pain point / failure mode: threshold-only IV interpretation gives both false alarms (legitimate strong bureau features) and misses (leak that is subtle).
- Implication for our harness: IV output should say "very high IV (>0.5): investigate timing and definition" rather than "leakage"; add a companion check (single-feature AUC, with/without-feature AUC drop, feature observation timestamp vs target date). Doc claim to soften if README presents IV>0.5 as leakage.

### F14 — Credit scoring: dropping defaults inside the observation window is debated (leakage vs survivorship vs censoring)
- Year / type: 2022 reddit
- Source: r/datascience "Credit Risk Scoring (Default During Observation Window)" (score 5, 10 comments, 2022-04-26) https://reddit.com/r/datascience/comments/ucgbzf/credit_risk_scoring_default_during_observation/   Verified: yes
- Evidence: team drops customers defaulting in the 12-month observation window, OP suspects survivorship bias. Top replies (6, 5): build train/test to mimic production; you would not score people who already defaulted, so dropping is correct. Another (2): not good practice, early mortality and right-censoring; try Kaplan-Meier / AFT models. Replies disagree.
- Pain point / failure mode: undefined observation/performance window leads to hidden leakage or bias.
- Implication for our harness: require the user to declare observation and outcome windows; add a gate that feature dates must precede the snapshot date and that loans with less than full performance window are flagged as censored, not silently labelled good.

### F15 — Supply chain: Excel plus fragmented systems is the glue; analysts mostly clean data
- Year / type: 2026 reddit
- Source: r/supplychain "Excel is basically the glue holding a lot of supply chains together right now." (score 318, 65 comments, 2026-03-14) https://reddit.com/r/supplychain/comments/1rtcnsh/excel_is_basically_the_glue_holdi   Verified: yes (URL truncated in listing output; thread id 1rtcnsh)
- Evidence: OP says analysts spend most time cleaning data from spreadsheets, manual reports and systems that do not talk. Top comment (115): the operation is "held together by one guy named Dave and a massive .xlsb file" that crashes easily; ERPs too slow to update when a port closes. Others (45-66): pull data from systems, clean, run inventory analysis and safety stock in Excel.
- Pain point / failure mode: key-person spreadsheets, ERP lag, system silos.
- Implication for our harness: the realistic input is a messy Excel/CSV pulled from several systems; keep Excel-first ingest (multi-sheet, merged headers, subtotals); no action on ML.

### F16 — Forecast accuracy: aggregate accuracy hides SKU error; practitioners prefer bias plus weighted MAPE
- Year / type: 2024 reddit
- Source: r/supplychain "Forecast Accuracy - Aggregated" (score 17, 19 comments, 2024-04-10) https://reddit.com/r/supplychain/comments/1c01otz/forecast_accuracy_aggregated/   Verified: yes
- Evidence: OP: total-level accuracy (forecast 10,000 vs actual 8,000) hides SKU over/unders, while MAE can read 0% at exec reviews. Answers: show aggregate plus ABC split plus top-10 drivers (11); track bias and explain biggest miss (7); MAPE plus bias (6); "bias and WMAPE, weighted by cost" (4).
- Pain point / failure mode: single metric, intermittent SKUs make MAPE explode.
- Implication for our harness: timeseries/supply_chain profile should output bias, WMAPE and an ABC-segmented error table, and flag zero/intermittent demand where MAPE is undefined.

### F17 — AI on dirty ERP data repeats the SAP failure pattern; one team wasted about 400k of packaging
- Year / type: 2026 reddit
- Source: r/supplychain "Those who had SAP nightmares, AI is gonna be round two" (score 93, 29 comments, 2026-01-16) https://reddit.com/r/supplychain/comments/1qdsfn4/those_who_had_sap_nightmares_ai_is_gonna_be_round/   Verified: yes
- Evidence: OP lists corrupted masters and bad configs; a commenter (23) says an outsourced materials-planning team used AI projections and the company ended with almost 400k of excess packaging materials, team unable to explain beyond "AI said it was good to go". Another (19): sales pushing volume can inflate AI forecast; (16): a 2-5 year data-cleansing project is unsexy but required.
- Pain point / failure mode: unexplained model output, sales-biased history (pull-forward), no master-data cleanup.
- Implication for our harness: the agent-report contract (/verify) matches the demand for explainable, checkable output; add a "demand-history manipulation" hint (quarter-end spikes then dips) to supply_chain forecasting findings. Single anecdote.

### F18 — HR: attrition vs turnover confusion and the average-headcount denominator
- Year / type: 2022 reddit
- Source: r/humanresources "Help calculate attrition rate with 0 open headcount in the start of the year" (score 12, 11 comments, 2022-06-12) https://reddit.com/r/humanresources/comments/vaq5mz/help_calculate_attrition_rate_w ; r/humanresources "How to explain Average Headcount denominator in Employee Attrition?" (score 6, 7 comments, 2022-01-17) https://reddit.com/r/humanresources/comments/s5z8fs/how_to_explain_average_headcount_denominator_in_employee_attrition/   Verified: yes (first URL truncated in listing; id vaq5mz)
- Evidence: commenter (6) is "horrified" by how many mix up attrition (position not replaced) and turnover; options for denominator: average of 365 days, 12 months or 4 quarters; start-of-year headcount of 0 breaks the ratio and annualised rate is bloated until 12 months exist; track absolute leavers meanwhile. Second thread: annual exits divided by a monthly headcount confuses leaders; defence is that average headcount removes noise from joiners/leavers; confusion between "new starter" and "new hire" tenure definitions.
- Pain point / failure mode: metric definitions differ by organisation; denominators.
- Implication for our harness: HR playbook should compute turnover with explicit denominator (average of month-end headcount), flag zero/short-history periods, and ask for definition (turnover vs attrition, voluntary vs involuntary, tenure bucket).

### F19 — Time-series/quant: using today's index constituents inflates backtests dramatically
- Year / type: 2026 reddit
- Source: r/algotrading "Survivorship bias can really wreck a backtest" (score 119, 40 comments, 2026-10-10) https://reddit.com/r/algotrading/comments/1x2frbt/survivorship_bias_can_really_wreck_a_backtest/   Verified: yes
- Evidence: OP ran the same Dow 30 rotation strategy on today's constituents vs point-in-time constituents; the first looked great, the second "dismal". Top reply (60) is sarcastic: the list of things that can mislead backtests is very large.
- Pain point / failure mode: universe built from survivors.
- Implication for our harness: for panel/security tables, add a gate: entities that disappear from the panel (churn of entity ids over time) vs entities present at the end; warn if the panel is balanced only on survivors. Single anecdote, but sentiment consistent across several threads (e.g. r/algotrading 2019 S&P 500 survivorship dataset thread, score 149, https://reddit.com/r/algotrading/comments/bo29ff/creating_a_survivorship_biasfree_sp_500_dataset/, listing only).

### F20 — Backtest sanity: drawdown too small for the trade count, optimistic costs, lookahead and silent delistings
- Year / type: 2026 reddit
- Source: r/algotrading "7,137-trade backtest: 63.6% win rate, PF 1.84. What would you check first?" (score 108, 100 comments, 2026-08-31) https://reddit.com/r/algotrading/comments/1w2ymq1/7137trade_backtest_636_win_rate_pf_1/   Verified: yes
- Evidence: top answers (4,3): with that win rate and trade count, a 0.9% max drawdown is statistically implausible; ~6 bps cost each way is optimistic; test crossing the spread, adding 1-2 s latency, stressing costs 1x-2x; another suspects survivorship if delisted names drop silently.
- Pain point / failure mode: results too good; no stress of cost/latency.
- Implication for our harness: add an "implausibility" check for return series (max drawdown vs implied variance under the claimed hit rate) and a cost-stress rerun hint; low priority.

### F21 — Amazon sellers: fee reports do not allocate ads per ASIN; LLM analysis of the fee report is popular but unreliable on P&L
- Year / type: 2025 reddit
- Source: r/FulfillmentByAmazon "I let Chat gpt through my Amazon fees report..." (score 28, 16 comments, 2025-05-28) https://reddit.com/r/FulfillmentByAmazon/comments/1kxehdo/i_let_chat   Verified: yes (URL truncated in listing; id 1kxehdo)
- Evidence: OP uploaded the Seller Central "Selling Economics and Fees" report to an AI and found top sellers barely profitable after ads and fees. Skeptics: "You needed AI to tell you your P/L on a sku level?" (4); "Amazon fee download doesn't allocate advertising to specific ASINs?" (3); asks for alternatives to Sellerboard.
- Pain point / failure mode: the report lacks ad spend per ASIN, so any ASIN-level profit is partial; people feed raw exports to an LLM without checks.
- Implication for our harness: ecommerce playbook: state which cost components are present (ads, returns, storage, COGS); mark profit as "incomplete" if ad spend or COGS columns are missing.

### F22 — Amazon settlement reports do not align to calendar months; cash vs accrual mismatch
- Year / type: 2017 reddit
- Source: r/FulfillmentByAmazon "How do you apply the settlement report to your accounting software?" (score 7, 2 comments, 2017-02-09) https://reddit.com/r/FulfillmentByAmazon/comments/5sv03u/how_do_you_apply_the_settlement_   Verified: yes (URL truncated in listing; id 5sv03u)
- Evidence: a commenter advises date-range reports for invoices and settlements for payments because settlement periods do not match month start/end, and tracking on cash basis rarely makes monthly sense; 1099-K totals may not match settlement-based books. Two comments only; old.
- Implication for our harness: ecommerce/accounting: flag period boundaries that do not align to calendar months (cutoff) before monthly rollups.

## Contradictions & caveats
- Practitioners belittle Benford, yet a Journal of Accountancy 2022 piece (search summary only) recommends it with N >= 5,000; both agree it is an indicator only.
- Arctic-shift scores are snapshots; many replies from new accounts were bot-removed.

## Gaps vs our project
- Cross-table reconciliation (payout vs orders, TB vs JE extract) is what people ask for; a single-table harness cannot do it yet.

## Not found / could not verify (so far)
- Banking/credit, supply chain, HR, time-series, further healthcare and ecommerce sections not yet collected.
