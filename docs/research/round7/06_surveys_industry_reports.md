# L06 — Quantitative industry surveys and analyst reports (2015-2026): what is traceable, what is vendor-made, what to stop repeating
Collected: 2026-11-26 · Agent: L06-surveys-reports · Sources opened: 17 (WebFetch/PDF text extraction; 3 fetches 403/timeout) · Searches run: 14 (search budget exhausted mid-run; lanes not covered are listed under "Not found")

Verification legend: "yes" = I read the primary document or the vendor's own page; "partial" = primary not readable (403/paywall), figure taken from a secondary that quotes the primary; "UNVERIFIED" = not opened.

## Top takeaways (ranked by impact on our project)
1. **"80% of data-science time is cleaning" is untraceable as a measured average. Do not repeat it.** The chain ends at a 2016 CrowdFlower vendor survey (n about 80) where 60% "cleaning/organizing" plus 19% "collecting" were added together. Every independent measurement is lower: Kaggle 2018 about 26% (11% gather + 15% clean), Anaconda 45% (2020) to 39% (2021) to 37.75% (2022). Use "roughly 25-45%, largest single block, self-reported" (F1-F4).
2. **The $3.1T "IBM" bad-data figure is the least traceable stat in the field**: it traces to a 2011 magazine column's admitted extrapolation, amplified by IBM in 2013 and by Redman/HBR in 2016. Do not cite it. $12.9M/year (Gartner) is traceable but is a self-estimate by 154 reference customers of 16 data-quality vendors (F5, F6).
3. **"MIT: 95% of GenAI pilots fail" is not a pilot failure rate.** Sample: 52 organization interviews + 153 conference-survey responses + 300+ public initiatives, labeled "Preliminary Findings", not peer reviewed, authors' project (NANDA) sells the agentic alternative. The 5% is variously "organizations" and "custom tools reaching production". Quote it only with those caveats or drop it (F7).
4. **Quality complaints are growing in the practitioner surveys that have a time series**: dbt "poor data quality" top-3 obstacle 41% (2022) to 57% (2024) to 56% (2025); "ambiguous data ownership" about 50% (F9, F10). This supports our "data dictionary + ownership + gates" thesis, but note it is a top-3 pick list, not "57% say it is the biggest problem".
5. **Developer trust in AI output is falling while use rises** (Stack Overflow 2025, n=33,244 on the accuracy question: 33% trust, 46% distrust; 66% say "almost right, but not quite"). That "almost right" failure mode is exactly what machine-checkable gates and `/verify` target (F13).
6. **The analyst "agentic AI cancellations" and "AI-ready data" numbers are forecasts, not observations.** Gartner: >40% of agentic projects cancelled by end 2027 (poll n=3,412 webinar attendees, Jan 2025); 60% of AI projects abandoned through 2026 *if unsupported by AI-ready data*; 63% lack/unsure of data practices (sample size is printed inconsistently on Gartner's own page: 248 vs 1,203) (F14, F15).
7. **Almost every "cost of bad data / AI fails because of data" number with a dollar sign comes from a vendor that sells the fix** (Monte Carlo/Wakefield n=200; Fivetran/Vanson Bourne n=550; Informatica/Wakefield n=600; Anaconda; dbt). Their directional agreement is useful, their point estimates are not. Fivetran's own headline does not reconcile (6% of $5.6B is about $336M, not $406M) (F11, F12).
8. **Independent/semi-independent sources agree on the qualitative claim "data issues and leadership/problem-framing both cause failure"**: RAND (65 interviews, 2024) found leadership-driven failure most common (84% cited at least one leadership cause as primary), data-driven failure second; the oft-quoted RAND "80% of AI projects fail" is NOT a RAND finding (F8).
9. **Time-in-prep surveys sample the vendor's own audience** (Anaconda: email list + social + sweepstakes; only 16.46% of 2022 respondents were data scientists; the time question had n=1,966). Treat as directional (F3).
10. **Doc claim to soften in README**: any use of "80%", "$3.1T", "95% of pilots fail", "most AI projects fail because of data". Replace with the hedged, sourced forms in the table at the end of this file.

## Findings

### F1 — The 80% figure: chain of citation ends at one 2016 vendor survey, and it adds two categories
- Year / type: 2014-2019 surveys; analysis blogs
- Source: Leigh Dodds, "Do data scientists spend 80% of their time cleaning data? Turns out, no?" https://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data-turns-out-no/ ; ELL Advisory, "Your Data Isn't 80% of the Problem: Tracing a Myth" https://elladvisory.com/blog/data-readiness-ai-80-percent-myth   Verified: partial (both are secondary traces; I did not open the CrowdFlower/Figure Eight originals)
- Evidence: Dodds traces an IBM product page to a 2018 HBR post to a 2017 IBM blog to the 2016 CrowdFlower survey, and could not find the 80% in any original with that framing. Per both traces: CrowdFlower 2015 = 66.7% *named* cleaning as one of the most time-consuming tasks (a count of people, not hours); CrowdFlower 2016 (n about 80 per ELL) = 60% cleaning/organizing + 19% collecting = about 79%; CrowdFlower 2017 = 51% for collecting+labeling+cleaning+organizing; Figure Eight 2019 = 73.5% spend at least 25% of time on such work (a threshold, not an average). NYT Aug 2014 "50% to 80%" was interviews/expert estimates, no survey linked.
- Pain point / failure mode: A marketing statistic from a data-labeling vendor became canonical truth; categories were summed arbitrarily.
- Implication for our harness: **doc claim to soften.** If README says "80%", remove it. Replace with measured range (F2-F4) and name the vendor interest.

### F2 — Kaggle 2018: gathering about 11%, cleaning about 15% of project time (about 26% combined)
- Year / type: 2018 survey (n=23,859 usable, 147 countries, per search-tool summary of secondary write-ups)
- Source: Kaggle ML & DS Survey 2018 via secondary summaries (Dodds above; businessoverbroadway.com, jujuwong21.github.io); Kaggle original not opened.   Verified: partial
- Evidence: Dodds/ELL report about 11% gathering and 15% cleaning. One other write-up reported cleaning 23% and gather+clean about 40%; I could not reconcile this, so the exact number is UNVERIFIED. Role split reported in one write-up: analysts about 27% cleaning vs research scientists about 20%. Kaggle 2017 did not ask the time-split question (per Dodds table). Kaggle's 2017 "dirty data" as top barrier result is in the prior synthesis, not re-verified here.
- Pain point / failure mode: Self-selected Kaggle audience (competition-oriented, skews learners).
- Implication for our harness: Cite as "Kaggle 2018 self-reported about 26% gather+clean" with PARTIAL flag; recompute from the public CSV before use if it goes in a doc.

### F3 — Anaconda 2022: 37.75% on prep + cleansing; read the methodology
- Year / type: survey (vendor: Anaconda, sells a data science platform)
- Source: Anaconda 2022 State of Data Science PDF (text extracted locally) https://know.anaconda.com/rs/387-XNW-688/images/ANA_2022SODSReport.pdf   Verified: yes
- Evidence: 3,493 respondents, 133 countries, fielded 25 Apr to 14 May 2022; recruited from "the Anaconda email database, Anaconda.org, social media, and other sources", with a sweepstakes incentive. Three tracks (students, academics, commercial). Time question: "about 37.75%" on data preparation and cleansing (22% prep + 16% cleansing) **n = 1,966**, "the average of the reported percentages" entered per task. Model selection+training+deployment about 26.44% (-8.56% YoY). Only 16.46% of respondents identified as data scientists. 23.64% said their org has no standards/tools for fairness/bias in datasets (n=1,578).
- Pain point / failure mode: Self-reported, self-selected, vendor audience; mixed roles including students.
- Implication for our harness: Directionally supports "prep is the biggest block, not 80%". Don't cite as precise.

### F4 — Anaconda time series 45% to 39% to 38% (2020-2022), then series stops
- Year / type: survey
- Source: Anaconda 2020 whitepaper page https://www.anaconda.com/resources/whitepaper/state-of-data-science-2020 ; BigDATAwire coverage https://www.hpcwire.com/bigdatawire/2020/07/06/data-prep-still-dominates-data-scientists-time-survey-finds/ ; ELL Advisory trace.   Verified: partial (2020 numbers via search summary of press coverage; 2021 via secondary; 2022 verified in F3)
- Evidence: 2020: n=2,360, 100+ countries, fielded 12 Feb to 20 Apr 2020; 45% "getting data ready" = 19% loading + 26% cleansing; 21% visualization. 2021: about 39% (n>4,200). 2022: 37.75%. Per ELL, no later time-allocation breakdown published. Anaconda's 2024 report (n>3,000, 136 countries per search summary) reports "data cleaning, visualization and analysis" as the top AI use case (67%) rather than a time split.
- Pain point / failure mode: The decline could be tooling, different mix of respondents (students), or wording changes; survey cannot distinguish.
- Implication for our harness: Pitch the product as reducing the "26-45%" prep block, never "80%". Note 2024 finding: practitioners already use AI mainly for cleaning/viz/analysis, which is our competitive context.

### F5 — Gartner $12.9M/year: real, but a self-estimate from vendor-referenced customers
- Year / type: analyst report (2020), paywalled
- Source: traced by Docsumo, "Cost of bad data statistics: 82 figures... traced to the source" https://www.docsumo.com/blog/cost-of-bad-data-statistics ; Gartner Magic Quadrant for Data Quality Solutions, 27 Jul 2020 (authors Chien, Jain per search summary; primary NOT opened)   Verified: partial
- Evidence: Basis = Gartner customer reference survey, 154 organizations tied to 16 vendors; respondents' own estimate of annual cost. Earlier Gartner figures: $15M (2017 survey, published 2018), $9.7M, $14.2M, $8M+; separate estimates, not a trend. One aggregator misdates it to 2023.
- Pain point / failure mode: Selection bias (reference customers of DQ vendors); self-estimated loss.
- Implication for our harness: If cited, write "Gartner 2020: average self-estimated $12.9M/yr among 154 DQ-vendor reference customers".

### F6 — IBM "$3.1 trillion" bad data cost: origin is a 2011 extrapolation
- Year / type: statistic provenance
- Source: Docsumo trace (same URL as F5); original attributed by it to Hollis Tibbetts, SOA World Magazine, "$3 Trillion Problem" (2011), repeated by IBM 2013, by Redman HBR 2016.   Verified: partial (Docsumo only; I did not open the 2011 column)
- Evidence: Per Docsumo: author labeled it his own rough extrapolation from one healthcare estimate; no published national method. Same trace table: TDWI $611B (2002) covers only mailing waste; Redman "15-25% of revenue" (MIT SMR 2017) is a columnist estimate built on an Experian survey and consultants' numbers; Nagle/Redman/Sammon (Business Horizons 2020) "3% of data meets standards" is about departmental records in 75 assessments, with 47% critical-error rate being the accurate version; Experian 12%/23% revenue waste = respondent beliefs.
- Pain point / failure mode: Folklore statistics anchoring value propositions.
- Implication for our harness: **drop** $3.1T; do not use Redman's 15-25% or "3% of data is good" as facts.

### F7 — MIT NANDA "GenAI Divide" (July 2025): headline vs what the report discloses
- Year / type: report (preliminary, not peer reviewed)
- Source: report PDF (mirror: https://pureinsights.com/wp-content/uploads/2025/09/MIT-Report-v0.1_State_of_AI_in_Business_2025_Report.pdf; I extracted only pages 1-2 as text, rest is image/encoded); The Register 2025-08-18 https://www.theregister.com/2025/08/18/generative_ai_zero_return_95_percent ; aigl.blog summary https://www.aigl.blog/state-of-ai-in-business-2025/ ; critic: https://arnon.dk/mits-95-ai-failure-rate-is-wrong/ ; Futuriom, Marketing AI Institute, DEV Community critiques (listed by search, only the first two opened)   Verified: partial
- Evidence: Page 2 of the report (verified): "Preliminary Findings", research period Jan-Jun 2025, "a systematic review of over 30[0] publicly disclosed AI initiatives" (text-extraction dropped a digit; secondary sources say 300), interviews with 52 organizations, survey of 153 senior leaders "collected across four major industry conferences"; "anonymized". Authors: Chalapaly, Pease, Raskar, Chari (Project NANDA, MIT). Headline wording as quoted by summary: "Despite $30-40B invested in GenAI, 95% of businesses see no ROI"; "Only 5% of organizations are translating AI pilots into real operational or financial impact". The Register notes the 5% is described both as organizations at scale and as custom tools reaching production, and that "fail"/"zero return" is not defined. Critic (Arnon Shimoni): treats any pilot not reaching full production as failure; notes page 19 says external partnerships succeed 67% vs internal builds 33%. Search summary of critiques (not verified by me): report's funnel is about 60% evaluated, 20% piloted, 5% production, so about 1 in 4 of firms that actually piloted a custom tool reached production; NANDA reportedly sells corporate memberships (commercial interest).
- Pain point / failure mode: Viral stat lacks denominator/definition; qualitative theme (generic tools adopted, bespoke tools without memory/learning fail, shadow AI) is plausible and echoed elsewhere.
- Implication for our harness: **doc claim to soften**. If used at all: "MIT NANDA 2025 (52 interviews, 153 surveys, preliminary) reports ~5% of custom enterprise AI tools reaching production". Never "95% of AI projects fail".

### F8 — RAND (2024): the "80% of AI projects fail" is a cited estimate, not RAND's finding; data causes rank second
- Year / type: peer-reviewed-style think-tank report (interviews)
- Source: Ryseff, De Bruhl, Newberry, "The Root Causes of Failure for AI Projects and How They Can Succeed" RR-A2680-1 https://www.rand.org/pubs/research_reports/RRA2680-1.html   Verified: yes (summary page)
- Evidence: Semi-structured interviews Aug-Dec 2023: 50 industry (from 379 contacted) + 15 academic (from 37); each with at least 5 years of AI/ML experience. Failure = "organization perceived it as one". Five root causes: leadership-driven (most common; 84% cited one or more leadership causes as primary), data-driven (lack of high-quality/suitable/balanced data, too few data engineers, no domain expertise), bottom-up tech chasing, infrastructure underinvestment, immature technology. Leadership and data each cited spontaneously by more than half. Compute rarely a constraint. Authors warn results may skew toward leadership failures because most industry interviewees were non-managerial engineers. "By some estimates, more than 80 percent of AI projects fail" is cited to a 2022 Fortune article (J. Kahn), not measured by RAND. (A search summary also reports RAND quotes "80 percent of AI is the dirty work of data engineering"; I did not verify that sentence in the PDF.)
- Pain point / failure mode: Wrong problem framing and metrics; data quality/engineering capacity as second cause.
- Implication for our harness: Strong, defensible cite for "data causes are real but not the only cause". Supports gates around "what is the target / what is leakage" (problem framing) not just cleaning.

### F9 — dbt Labs State of Analytics Engineering 2024: data quality is the #1 obstacle, up from 41% to 57% (top-3 pick)
- Year / type: vendor survey (dbt Labs sells dbt)
- Source: https://www.getdbt.com/resources/state-of-analytics-engineering-2024   Verified: yes
- Evidence: n=456, fielded 22 Dec 2023 to 2 Mar 2024, margin of error +/-5.6% at 95% CI. Respondents chose up to three challenges, so percentages sum above 100. 57% flagged poor data quality as "one of their chief obstacles in preparing data for analysis" (41% in 2022). "Ambiguous data ownership" almost 50% (43% prior year). Mix: analytics engineers 29%, data engineers 23%, analysts 10%, managers/directors/VPs 24%, other 14%. Search-summary adds: about 60% planned flat data-quality investment, 25% increase.
- Pain point / failure mode: Quality worsens while investment stays flat; ownership ambiguity.
- Implication for our harness: Cite as "57% (top-3 pick)", not "biggest problem". Supports an owner/steward field in the output contract (cheap to add).

### F10 — dbt 2025: n=459; data quality still top (about 56%); AI use 80%, up from 30%
- Year / type: vendor survey
- Source: https://www.getdbt.com/resources/state-of-analytics-engineering-2025   Verified: yes
- Evidence: n=459, fielded 8 Oct to 27 Dec 2024; 70% individual contributors (48% analytics engineers, 36% data engineers, 16% analysts of ICs), 30% managers. Poor data quality "over 56%", the most reported challenge. 80% use AI in day-to-day workflow (30% a year earlier); 70% for analytics development, 50% documentation; about 30% use AI to answer data questions in natural language, of whom two-thirds use plain SQL generation and one-third a semantic layer. 45% plan to increase AI tooling investment; 38% data quality/observability. Page does not give a trust percentage.
- Pain point / failure mode: Most NL-to-data use is "vanilla SQL generation" without a semantic layer, which is the known failure-prone configuration.
- Implication for our harness: Market validation for guarded NL analytics; the "no semantic layer" two-thirds is a gap our domain playbook (metric definitions per industry) can fill. Note: respondents are dbt users, so skews to modern-stack teams. I did not locate a 2026 edition.

### F11 — Monte Carlo/Wakefield 2023 and 2024: vendor-commissioned, n=200 each
- Year / type: vendor-commissioned survey (Monte Carlo sells data observability)
- Source: 2023 stats page https://montecarlo.ai/blog-data-quality-survey (titled "2026" but body is the 2023 survey, last updated Jul 2025); 2024 State of Reliable AI https://montecarlo.ai/blog-2024-state-of-reliable-ai-survey/   Verified: yes
- Evidence: 2023: Wakefield, 200 data professionals, March 2023; incidents per month 67 (59 in 2022); resolution about 15 hours (+166%); 68% need at least 4 hours to detect (62% in 2022); average share of revenue affected by data quality issues 31% (26% in 2022), over half say at least 25%; 74% say business stakeholders find issues first "all or most of the time" (47% in 2022). 2024: Wakefield, 200 data leaders, April 2024; 68% not fully confident in data behind AI; 100% feel pressure to deliver a GenAI strategy/product; 91% of VP+ leaders have built or are building a GenAI product; 90% say leaders have unrealistic expectations; two-thirds had a data incident costing at least $100,000 in past six months; 70% say detection takes over 4 hours; 54% rely on manual testing "if they use any at all". No exact field dates or question wording on the pages.
- Pain point / failure mode: Stakeholders, not engineers, detect bad data first; manual testing dominates.
- Implication for our harness: Directional support for automated gates. "31% of revenue affected" is a self-estimate by 200 people and should not be quoted as fact. "Stakeholders find it first" (74%) is a useful pain-point story for the `/verify` contract.

### F12 — Fivetran/Vanson Bourne 2024: "$406M / 6% of revenue lost", and it does not reconcile
- Year / type: vendor survey (Fivetran sells data integration)
- Source: https://www.fivetran.com/blog/new-ai-survey-poor-data-quality-leads-to-406-million-in-losses ; press release 2024-03-20 (BusinessWire)   Verified: yes (blog), partial (press)
- Evidence: n=550, orgs with revenue from $25M to over $50B in US/UK/Ireland/France/Germany; average revenue of the respondents' orgs $5.6B; "impacted an organization's global annual revenue by 6%, or $406 million on average" (6% of $5.6B is about $336M; the page does not explain the gap). Fielding dates and method not stated. Also: data scientists "spend most of their time (67% on average) preparing data"; 81% trust AI/ML outputs despite data inefficiencies (per search summary); 42% experienced "data hallucinations" with GenAI (per search summary).
- Pain point / failure mode: respondent estimates of AI model underperformance losses.
- Implication for our harness: Do not cite $406M. Note the 67% prep claim contradicts every independent time-share measurement (F2-F4); treat as an outlier from a vendor that sells ELT.

### F13 — Stack Overflow Developer Survey 2025: use up, trust down; "almost right, but not quite" is the top frustration
- Year / type: large community survey (Stack Overflow owner has commercial interest in how AI is portrayed)
- Source: https://survey.stackoverflow.co/2025/ai ; press release https://stackoverflow.co/company/press/archive/stack-overflow-2025-developer-survey/   Verified: yes
- Evidence: Overall 49,000+ responses from 177 countries (press release). Accuracy question: "How much do you trust the accuracy of the output from AI tools as part of your development workflow?" n=33,244: 3.1% highly trust, 29.6% somewhat trust, 26.1% somewhat distrust, 19.6% highly distrust (about 33% trust / 46% distrust; was 31% distrust in 2024 per press release). Experienced 10+ year devs most skeptical (2.5% highly trust, 20.7% highly distrust). Frustrations n=31,476: 66% "almost right, but not quite"; 45.2% debugging AI code takes longer. Agents (n=31,877): 14.1% use daily, 9% weekly, 37.9% do not plan to. Country trust: India 56%, US 28%, Germany 22%. Press release also says 84% use/plan to use AI (76% in 2024) and 69% of agent users report productivity increase. 2024 and 2023 survey numbers not opened.
- Pain point / failure mode: Silent near-miss errors consume review time.
- Implication for our harness: Quote the "almost right" stat as the motivating failure mode for verifiable report contracts. Population is developers, not analysts, so do not generalize to data-analysis agents without saying so.

### F14 — Gartner on agentic AI (June 2025): ">40% will be cancelled by end of 2027" is a prediction; poll is a webinar poll
- Year / type: analyst press release / prediction
- Source: https://www.gartner.com/en/newsroom/press-releases/2025-06-25-gartner-predicts-over-40-percent-of-agentic-ai-projects-will-be-canceled-by-end-of-2027 (403 on fetch, NOT opened); secondary: BigDATAwire/HPCwire, MarTech (sponsored content) opened but MarTech did not reproduce the wording   Verified: partial
- Evidence: Via search summary of the release: 25 Jun 2025; "over 40%" of agentic AI projects cancelled by end 2027 due to cost, unclear business value or inadequate risk controls; basis poll of 3,412 webinar attendees in Jan 2025 (about 19% significant investment, 42% conservative, 8% none, rest waiting/unsure); "agent washing": only about 130 of thousands of vendors are real (MarTech says the 130 figure is cited to a third-party site, not Gartner directly). Same release: 15% of daily work decisions autonomous by 2028, 33% of enterprise software with agentic AI by 2028. A search summary also mentions a later Gartner prediction (May 2026) about decommissioning autonomous agents; UNVERIFIED.
- Pain point / failure mode: hype-driven proofs of concept; unclear value; weak risk controls.
- Implication for our harness: Use as "Gartner forecasts", never as observed outcome. Risk controls as a cancellation reason supports gates/contract positioning.

### F15 — Gartner Feb 2025: "60% of AI projects abandoned through 2026 without AI-ready data" and "63% lack or are unsure of practices"
- Year / type: analyst Q&A press release (Roxane Edjlali)
- Source: https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk (403, NOT opened; via search tool and Alation's glossary note)   Verified: partial
- Evidence: Prediction: "through 2026, organizations will abandon 60% of AI projects unsupported by AI-ready data"; 63% of organizations do not have or are unsure they have right data management practices for AI. Survey n printed inconsistently on Gartner's own page: Q3 2024 survey of 248 data management leaders in the summary vs a July 2024 survey of 1,203 in the body (per search summary; Alation notes it and declines to give n).
- Pain point / failure mode: the conditional ("projects unsupported by AI-ready data") is routinely dropped in secondary citations.
- Implication for our harness: Cite as conditional forecast or not at all. Gartner's "AI-ready data" notion (fit-for-use per use case, metadata, lineage) is conceptually aligned to our per-industry gates; a README can say that without the number.

### F16 — Informatica CDO Insights 2025: n=600; data readiness top obstacle for GenAI production (43%)
- Year / type: vendor-commissioned survey (Informatica sells data management; fielded by Wakefield Research per search summary)
- Source: https://www.informatica.com/blogs/cdo-insights-2025-global-data-leaders-racing-ahead-despite-headwinds-to-being-ai-ready-latest-survey-finds.html ; PDF https://www.informatica.com/campaigns/cdo-insights-2025/assets/resources/cdo_insights_2025_PDF.pdf (not opened)   Verified: partial (via search summary)
- Evidence: 600 CDOs/data leaders (US, Europe, Asia). Obstacles to moving GenAI pilots to production: data quality/completeness/readiness 43% and technology maturity 43%, people 35%, process 35%, regulations 34%. 67% unable to move even half of their pilots to production; 56% cite data reliability; 92% worried AI adoption outpaces data/organizational readiness; 86% will raise data management investment; 51% need more than 10 data-management tools. Informatica's 2024 edition headline: data quality "remains the key obstacle" (BusinessWire; not opened).
- Pain point / failure mode: Pilot-to-production gap; data quality tied with technology as top barrier, not dominant.
- Implication for our harness: Note data is "tied for first at 43%"; the 56% "reliability" is a different question. No action beyond hedged citation.

### F17 — S&P Global 451 Research: share of companies abandoning most AI initiatives 17% to 42% (2024 to 2025 waves)
- Year / type: analyst survey (n about 1,000 per wave)
- Source: https://www.spglobal.com/market-intelligence/en/news-insights/research/2025/10/generative-ai-shows-rapid-growth-but-yields-mixed-results (403, NOT opened); CIO Dive https://www.ciodive.com/news/AI-project-fail-data-SPGlobal/742590/ (via search summary)   Verified: partial
- Evidence: Voice of the Enterprise: AI & Machine Learning, Use Cases 2025: n=1,006 (2024 wave 1,001), North America and Europe; 42% abandoned "the majority" of AI initiatives before production (17% prior wave); the average organization scrapped 46% of proofs of concept. It is a share of companies, not projects; later blogs recast it as "in 2025".
- Pain point / failure mode: PoC to production attrition.
- Implication for our harness: More defensible than "95%", but still wording matters: "42% of surveyed companies said they abandoned most of their AI initiatives (wave 2025)".

### F18 — BCG "Widening AI Value Gap" (Sept 2025): 5% at scale, 60% no material value; metric is a maturity score
- Year / type: consultancy survey (BCG sells AI transformation)
- Source: https://media-publications.bcg.com/The-Widening-AI-Value-Gap-Sept-2025.pdf (text extracted locally)   Verified: yes (headline and methodology paragraph)
- Evidence: "Only 5% of companies in our 2025 study of more than 1,250 firms worldwide are achieving AI value at scale"; 60% "not achieving material value at all, reporting minimal revenue and cost gains despite substantial investment"; 35% scaling and seeing some returns (+13 pts vs 2024). Chart source: "BCG Build for the Future 2025 Global Study (n = 1,250)". Methodology: the groups come from an "AI maturity score" built on 41 foundational capabilities across four stages (stagnating, emerging, scaling, future-built). The 5% "future-built" label is therefore defined by BCG's own capability scoring, which the firm then recommends companies adopt.
- Pain point / failure mode: circularity (classify by capabilities BCG advises, then show those firms perform better).
- Implication for our harness: Comparable in message to MIT's 95/5 but with a bigger sample and a clearer unit (companies). Better to cite than MIT, with the bias caveat.

### F19 — McKinsey State of AI 2025 (Nov 2025): adoption 88%, EBIT impact limited
- Year / type: consultancy survey
- Source: McKinsey PDF https://www.mckinsey.com/~/media/mckinsey/business%20functions/quantumblack/our%20insights/the%20state%20of%20ai/the-state-of-ai-in-2025-vf.pdf (fetch timed out; NOT opened); figures via search summaries   Verified: UNVERIFIED (primary)
- Evidence: Per search summary: online survey 25 Jun to 29 Jul 2025, 1,993 participants, 105 countries; 88% use AI in at least one function (78% prior year); 39% report any EBIT impact, most under 5% of EBIT; about 6% "high performers" attribute over 5% of EBIT to AI; 23% scaling agentic AI somewhere, 39% experimenting. I could not confirm the claim that "inaccuracy" is the most commonly experienced AI risk.
- Pain point / failure mode: adoption high, value capture low.
- Implication for our harness: Use only after opening the PDF. Triangulates with BCG.

### F20 — Cost-of-bad-data landscape: most recent numbers are vendor- or respondent-sourced
- Year / type: provenance audit
- Source: Docsumo trace (F5 URL)   Verified: partial
- Evidence: Forrester Data Snapshot 2024 "$5M+ annual loss" = data/analytics employees who see DQ as an obstacle (sample size not given on the page); Experian 2013/2015 12%/23% revenue waste = respondent beliefs; Gartner "60% abandoned" = forecast; Monte Carlo 31% and Fivetran 6% = self-reported, vendor sponsored; "50% of knowledge workers' time wasted" (Redman HBR 2016) cites no study.
- Implication for our harness: Maintain an internal "claims ledger" with tier (measured / self-reported / forecast / folklore). Our README should not carry any dollar figure.

## Contradictions & caveats
- **Prep-time figures disagree by almost 3x** and by vendor: Fivetran 67% (n=550), CrowdFlower about 79% (n about 80), Anaconda 45/39/38%, Kaggle about 26% (and one write-up 40%). Different task definitions (loading? labeling? collecting?), different populations (students included), different instrument (average of entered percentages vs "which tasks took most time"). No study measures time in a time-tracked way.
- **MIT 95% vs BCG 60%/5% vs S&P 42% vs RAND >80% (cited) vs McKinsey 39%**: units differ (projects, pilots, companies, organizations), definitions differ ("zero return", "material value", "abandoned the majority"). They are not replications of one another.
- **Gartner's own page prints two sample sizes** for the 63%/60% release (248 vs 1,203, per search summary).
- **Monte Carlo URL slug/title says 2026 but the page body is 2023 data.** Do not cite as a 2026 survey.
- **dbt 2024 baseline labels are inconsistent** (data quality vs "2022", ownership vs "last year").
- **Search-summary dependency:** Several rows (Gartner, S&P, McKinsey, Informatica, CrowdFlower) rely on the search tool's summaries of pages I could not open directly; flagged "partial/UNVERIFIED". Do not copy their numbers into the README without opening the primary.
- **Counter-evidence on "AI projects mostly fail due to data"**: RAND ranks leadership/problem framing above data; MIT's own pattern is that purchased/partnered tools outperform internal builds (67% vs 33% per the critic's page-19 citation, UNVERIFIED by me).

## Gaps vs our project (what we do NOT do yet that people clearly need; what we do that nobody asked for)
- **Needed (survey-backed):** data ownership/steward (dbt: about 50% cite ambiguous ownership); detection before stakeholders find issues (Monte Carlo: 74% stakeholders first, 54% manual testing); semantic/metric definitions for NL analytics (dbt 2025: two-thirds of NL-data use is plain SQL generation with no semantic layer); catching "almost right" outputs (Stack Overflow 66%). These map to gates, a `owner` field, per-industry metric definitions, and `/verify`.
- **Not asked for in any survey I could open:** specific statistics (WoE/IV, PSI, Benford, BG/NBD) do not show up in survey-reported pain at all. Surveys speak of quality, ownership, trust, governance. That is a positioning problem, not an invalidation (the stats are the mechanism); the README should lead with the pain surveys do measure.
- **Missing evidence base:** no survey I opened is specific to the 7 industries. Any industry-specific "pain" claims need domain sources (other lanes).

## Not found / could not verify
- Kaggle 2018 and 2022 survey CSVs/reports (time-split numbers not recomputed; 2017 "dirty data = #1 barrier" not re-verified); Stack Overflow 2023/2024 AI trust figures (43%/76% quoted in the prior synthesis not re-opened); Gartner press releases (403); S&P primary page (403); McKinsey PDF (timeout); Gartner 2020 Magic Quadrant and the 2011 Tibbetts column (paywall/not opened); MIT report pages 3+ (image-encoded, no text; critic claims about page 19 and the 60/20/5 funnel unverified).
- Not covered because the search budget ran out: Hex and Mode analyst surveys; Snowflake/Databricks reports; Great Expectations/Soda surveys; State of Data Engineering reports (Joe Reis/Airbyte etc.); Matillion/Talend reports; Deloitte State of GenAI; IBM CDO study. Treat as open for a follow-up run (needs raised CLAUDE_CODE_MAX_WEB_SEARCHES_PER_SESSION or a new session).

## Safe-wording table for README (replace uncritical claims)
| Do not write | Write instead |
|---|---|
| "Analysts spend 80% of their time cleaning data" | "Self-reported surveys put data prep/cleaning at roughly a quarter to 45% of practitioners' time (Kaggle 2018 about 26%; Anaconda 2020-2022: 45% to 38%); the 80% figure traces to a 2016 vendor survey that summed two categories." |
| "Bad data costs the US $3.1T / IBM" | omit |
| "Poor data costs $12.9M per org (Gartner)" | "Gartner 2020: self-estimated average of $12.9M/yr among 154 customers of data-quality vendors" or omit |
| "95% of GenAI pilots fail (MIT)" | "A preliminary MIT NANDA report (52 interviews, 153 surveys, 2025) reports about 5% of custom enterprise AI tools reaching production; methodology contested" or omit |
| "80% of AI projects fail (RAND)" | "RAND's 2024 interviews (n=65) found leadership-driven failures most common, data-driven second" |
| "Developers trust AI" or "distrust AI" | "Stack Overflow 2025: 33% trust / 46% distrust AI accuracy (n=33,244); 66% say outputs are 'almost right, but not quite'" |
| "40% of agentic projects will be cancelled" | "Gartner forecasts (June 2025) over 40% cancelled by end 2027" |
