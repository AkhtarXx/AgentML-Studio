# How Data Scientists Actually Spend Their Time: A Fact-Based Audit of the "70–80% on Data" Claim

**Research report for AgentML Studio** (open-source guardrailed data-science platform)
**Date of research:** 2026-12-11 · **Verification standards:** [VERIFIED] = primary source fetched/read or raw data computed directly; [SNIPPET] = reliable secondary source read; UNVERIFIED = could not be confirmed.

---

## Methodology

- Searched the web extensively across the full historiography: origin claims (2014 NYT, CrowdFlower 2015–2017), the popularizer (Forbes 2016), large-scale surveys (Anaconda 2020–2025, Kaggle 2018–2023, Figure Eight 2019), critical analyses (Dodds 2020, datacleaningexercises.com 2026, ELL Advisory 2026), peer-reviewed work (KDD 2011 survey, VLDB Journal 2023, CHI 2023), and modern surveys (Monte Carlo 2022, Fivetran 2021, Alteryx 2025, Computing ~2018).
- **Primary-source verification beyond reading:** downloaded and extracted full text of 8 primary PDFs (CrowdFlower 2016 report; Anaconda SODS 2020, 2021, 2022, 2023, 2024, 2025); fetched the Forbes 2016 article via the Wayback Machine (Forbes blocks direct fetch); retrieved the NYT 2014 text via a full-text mirror.
- **Independent computation:** downloaded the raw Kaggle 2018 survey CSV (23,859 responses) and computed the time-allocation question (Q34) directly with pandas — both for all respondents and the data-scientist-role subset — rather than trusting any secondary chart.
- Every percentage below is traced to its question wording where available. All survey-based figures are **self-reported**; no published study ever timed actual data-science work. That distinction is enforced throughout.

---

## Findings

### F1. The original "50–80%" claim — NYT, 2014 [VERIFIED]
- **Year:** 2014 · **Source:** Steve Lohr, "For Big-Data Scientists, 'Janitor Work' Is Key Hurdle to Insights," The New York Times, Aug 17, 2014
- **URL:** https://www.nytimes.com/2014/08/18/technology/for-big-data-scientists-hurdle-to-insights-is-janitor-work.html (full text verified via mirror: https://thelivinglib.org/for-big-data-scientists-janitor-work-is-key-hurdle-to-insights/)
- **Evidence (verbatim):** "Data scientists, according to interviews and expert estimates, spend from 50 percent to 80 percent of their time mired in this more mundane labor of collecting and preparing unruly digital data."
- **Notes:** Based on **interviews and expert estimates — not a survey**. "80%" was the *top of a range*, not a typical value. This article is the true origin of the 80% factoid.
- **Implication:** Any AgentML claim citing "80%" inherits a decade-old journalist estimate, not data.

### F2. CrowdFlower 2015 Data Scientist Report — 66.7% (share of people, not time) [VERIFIED]
- **Year:** 2015 · **Source:** CrowdFlower 2015 Data Scientist Report (press release Feb 10, 2015)
- **URLs:** https://finance.yahoo.com/news/crowdflower-report-reveals-data-scientists-150000815.html · https://www.techzone360.com/topics/techzone/articles/2015/02/10/397880-crowdflower-2015-data-scientist-report-highlights-helps-hindrances.htm
- **Evidence (verbatim, press release):** "Two-thirds of respondents say cleaning and organizing data was the least interesting and most time-consuming task." Report text (via Dodds): "66.7% said cleaning and organizing data is one of their most time-consuming tasks."
- **Notes:** n = **153**. Critically, **no estimate of time spent was reported** — 66.7% is the share of *respondents* naming cleaning among their most time-consuming tasks.
- **Implication:** The earliest CrowdFlower number was never a time-share; it is routinely misquoted as one.

### F3. CrowdFlower 2016 Data Science Report — the 60%/19% numbers [VERIFIED — full primary PDF read]
- **Year:** 2016 · **Source:** CrowdFlower, "2016 Data Science Report" (March 2016)
- **URL:** Primary PDF mirror (University of Houston): https://www2.cs.uh.edu/~ceick/UDM/CFDS16.pdf (downloaded and read in full, 10 pages)
- **Evidence (verbatim):** "3 out of every 5 data scientists we surveyed actually spend the most time cleaning and organizing data." Chart "What data scientists spend the most time doing": **Cleaning and organizing data 60%, Collecting data sets 19%, Mining data for patterns 9%, Other 5%, Refining algorithms 4%, Building training sets 3%.**
- **Notes:** This is a **share of respondents naming their single most-time-consuming task — not a share of hours**. The report states **no sample size** (Forbes reported "about 80 data scientists"; respondents skewed junior: ~two-thirds ≤5 years' experience). The report itself points to the NYT for the bigger number: "a few years back, the New York Times estimated that up to 80% of a data scientist's time is spent doing this sort of work." Also verified: cleaning/organizing = least enjoyable for 57% (collecting 21%); 83% saw a talent shortage; top skill in ~4,000 LinkedIn job postings: SQL 56%.
- **Implication:** The two most-quoted numbers in data-science marketing (60% and 80%) are, respectively, a share of ~80 people's top-task choice and a journalist's round-up of that plus 19%.

### F4. Forbes 2016 — the article that manufactured "80% of their time" [VERIFIED — Wayback Machine]
- **Year:** 2016 · **Source:** Gil Press, "Cleaning Big Data: Most Time-Consuming, Least Enjoyable Data Science Task, Survey Says," Forbes, March 23, 2016
- **URL:** https://www.forbes.com/sites/gilpress/2016/03/23/data-preparation-most-time-consuming-least-enjoyable-data-science-task-survey-says/ (read via https://web.archive.org/web/20200102183219/…)
- **Evidence (verbatim):** "Data scientists spend 60% of their time on cleaning and organizing data. Collecting data sets comes second at 19% of their time, meaning data scientists spend around 80% of their time on preparing and managing data for analysis."
- **Notes:** The survey was "of about 80 data scientists," "conducted for the second year in a row by CrowdFlower." The subheadline asserts flatly: "Data preparation accounts for about 80% of the work of data scientists." This is the **arithmetic act (60+19=79→"around 80%") that converted a top-task share into the time-share factoid**, repeated to this day.
- **Implication:** The single most-cited sentence in this space is a reporter's sum of two shares-of-respondents from an n≈80 vendor survey.

### F5. CrowdFlower 2017 — the number quietly shrank to 51% [SNIPPET — multiple independent secondary sources]
- **Year:** 2017 · **Source:** CrowdFlower 2017 Data Scientist Report
- **URLs:** via Leigh Dodds https://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data-turns-out-no/ · corroboration: https://pmc.ncbi.nlm.nih.gov/articles/PMC8472945 · https://www.adtmag.com/articles/2017/04/20/data-scientist-survey.aspx (n=179)
- **Evidence (verbatim, per Dodds):** "What activity takes up most of your time? 51% Collecting, labeling, cleaning and organizing data."
- **Notes:** n ≈ **179**. Even with collecting *and* labeling folded in, the top-task share dropped to 51%.
- **Implication:** The claim's own vendor's follow-ups trended *down*, away from 80% — rarely mentioned by those citing 2016.

### F6. Figure Eight 2019 (CrowdFlower renamed) — 73.5% spend ≥25% of time [VERIFIED — press release]
- **Year:** 2019 · **Source:** Figure Eight, "2019 State of AI and Machine Learning" report (Sept 2019)
- **URL:** https://www.prnewswire.com/news-releases/new-figure-eight-report-finds-29-of-line-of-business-owners-spend-250-000-or-more-on-ai-300853862.html
- **Evidence (verbatim):** "While 56.7% of technical practitioners believe they have enough data to support their AI initiative, many (73.5%) spend 25% or more of their time managing, cleaning, and labeling data."
- **Notes:** Again a **share of people** (spending ≥25% of time), not a share of time.
- **Implication:** The successor company's own data contradicts the 80%-of-time reading its 2016 report popularized.

### F7. Kaggle 2018 Survey Q34 — the largest time-allocation dataset; independent computation [VERIFIED — raw data]
- **Year:** 2018 · **Source:** Kaggle ML & Data Science Survey 2018 (live one week in Oct 2018; 23,859 usable responses, 147 countries)
- **URL:** Data: https://www.kaggle.com/datasets/kaggle/kaggle-survey-2018 (raw CSV computed directly)
- **Evidence (verbatim question, Q34):** "During a typical data science project at work or school, approximately what proportion of your time is devoted to the following? (Answers must add up to 100%)" — rows: Gathering data / Cleaning data / Visualizing data / Model building-model selection / Putting the model into production / Finding insights and communicating with stakeholders / Other.
- **Notes — computed from the raw CSV:**
  - All 15,937 Q34 respondents (means): **gathering 16.8%, cleaning 22.9%**, visualizing 13.6%, model building/selection 20.9%, production 9.0%, insights/communication 11.4%.
  - Data-scientist role subset (n=3,310): **gathering 15.9% (median 10%), cleaning 25.2% (median 20%)**, model work 20.3%, production 10.3%, insights/communicating 12.6%. **Gathering + cleaning per respondent: mean 41.1%, median 40%.**
- **Implication:** The only survey that forced a 100%-constrained numeric allocation — from tens of thousands of practitioners — puts collection+cleaning at **~40%, not 80%**. Cleaning *alone* is ~23–25%.

### F8. Independent corroboration of the Kaggle 2018 numbers [VERIFIED]
- **Year:** 2019 · **Source:** Bob Hayes (Business Over Broadway), "How do Data Professionals Spend their Time on Data Science Projects?" Feb 19, 2019
- **URL:** https://businessoverbroadway.com/2019/02/19/how-do-data-professionals-spend-their-time-on-data-science-projects/
- **Evidence (verbatim):** "data professionals spend most of their time cleaning data (23%) and the least amount of time putting models into production (9%)… about 40% [of time] gathering and cleaning data."
- **Implication:** Two independent computations converge on ~40% gathering+cleaning.

### F9. Anaconda 2020 — 45% on loading+cleansing [VERIFIED — full primary PDF read]
- **Year:** 2020 · **Source:** Anaconda, "2020 State of Data Science" (survey Feb–May 2020; report July 2020)
- **URLs:** Report PDF: https://anaconda.com/wp-content/uploads/2025/12/Anaconda-SODS-Report-2020-Final.pdf
- **Evidence (verbatim):** Question: "THINKING ABOUT YOUR CURRENT JOB, HOW MUCH OF YOUR TIME IS SPENT IN EACH OF THE FOLLOWING TASKS? (PLEASE ASSIGN A PERCENTAGE; TOTAL MUST ADD UP TO 100%)" — **Data cleansing 26%, Data loading 19%** (=45%), Data visualization 21%, Model training & scoring 12%, Model selection 11%, Deploying models 11% (n=1,099 for this question; 2,360 total respondents, 100+ countries).
- **Notes:** Report: "data wrangling still takes the lion's share of time in a typical data professional's day… almost half of their time is spent on the combined tasks of data loading and cleansing." Prep (45%) **exceeded all model work combined (34%)**. Also: 48% felt able to demonstrate business impact.
- **Implication:** The best-constructed published measure of its era: **45% prep**, the largest single block — half the folkloric 80%.

### F10. Anaconda 2021 — 39% on prep+cleansing [VERIFIED — full primary PDF read]
- **Year:** 2021 · **Source:** Anaconda, "2021 State of Data Science" (online survey April 14–May 5, 2021)
- **URL:** https://know.anaconda.com/rs/387-XNW-688/images/Anaconda-2021-SODS-Report-Final.pdf
- **Evidence (verbatim):** "respondents stated they spent about 39% of their time on data prep and data cleansing, which is more than the time spent on model training, model selection, and deploying models combined."
- **Notes:** Total n = 4,299 from 140+ countries (chart footers in the same PDF say 4,229 — an internal inconsistency). Time-question n = 2,030. Breakdown: **data preparation 22% + data cleansing 17%** (=39%), reporting/presentation 17%, visualization 15%, model training 12%, model selection 12%, deployment 11%. Notably, the report itself warns: "While data preparation and data cleansing are time consuming and potentially tedious, **automation is not the solution**."
- **Implication:** Second-largest survey of the era: 39%; and even the vendor most incentivized to sell automation says full automation isn't the goal.

### F11. Anaconda 2022 — 37.75% on prep+cleansing [VERIFIED — full primary PDF read]
- **Year:** 2022 · **Source:** Anaconda, "2022 State of Data Science" (online survey April 25–May 14, 2022; 3,493 respondents, 133 countries)
- **URLs:** https://www.anaconda.com/resources/whitepaper/state-of-data-science-report-2022 · PDF: https://anaconda.com/wp-content/uploads/2025/12/ANA_2022SODSReport.pdf
- **Evidence (verbatim):** "Respondents indicated they spend about 37.75% of their time on data preparation and cleansing… Working with models through selection, training, and deployment takes about 26.44% of respondents' time (-8.56% YoY)."
- **Notes:** Time-question n = 1,966. Breakdown: **data preparation 22% + data cleansing 16%**, reporting/presentation 16%, visualization 13%, model training 9%, model selection 9%, deployment 9%, other 7%. Third consecutive decline; the last year Anaconda published a time-allocation breakdown.
- **Implication:** The defensible modern series is 45% → 39% → ~38% (2020→2022) from samples of 2,000–4,300.

### F12. Anaconda 2023 — methodology changed to ranking; prep still #1 [VERIFIED — full primary PDF read]
- **Year:** 2023 · **Source:** Anaconda, "2023 State of Data Science" (online survey June 16–July 10, 2023; 2,414 respondents, 126 countries)
- **URL:** https://know.anaconda.com/rs/387-XNW-688/images/Anaconda%202023%20State%20of%20Data%20Science%20Report.pdf
- **Evidence (verbatim):** Question: "Thinking about your current role, what tasks are most time consuming? (Responses ranked from most to least time consuming)" — **Data Prep ranked #1, Data Cleaning #2**, ahead of visualization, model training, model selection, reporting, deployment.
- **Implication:** Even as the measurement method softened, data prep and cleaning remain the top-two most time-consuming tasks.

### F13. Anaconda 2024 — 88% rank data prep as most time-consuming [VERIFIED — full primary PDF read]
- **Year:** 2024 · **Source:** Anaconda, "7th Annual State of Data Science Report: AI and Open Source at Work" (survey June–Sept 2024; 3,096 respondents, 136 countries)
- **URL:** https://anaconda.com/wp-content/uploads/2025/03/Anaconda_SODS.pdf
- **Evidence (verbatim):** "88% and 83% of data practitioners ranked data preparation and data cleaning, respectively, as their two most time-consuming tasks."
- **Implication:** In the GenAI era, prep/cleaning remain #1/#2 time sinks across eight consecutive Anaconda surveys (2018–2024).

### F14. Anaconda 2025 — the time-allocation series is over [VERIFIED — full primary PDF read]
- **Year:** 2025 · **Source:** Anaconda, "8th Annual State of Data Science & AI Report"
- **URL:** https://anaconda.com/wp-content/uploads/2025/10/Anaconda_2025-SODS_Final-1.pdf
- **Evidence:** The 2025 report contains **no task time-allocation breakdown**; themes shifted to AI value/roadblocks/time-to-production.
- **Implication:** The best-known time series (2020–2022) is discontinued; anyone citing "current" numbers should say so.

### F15. KDD 2011 practitioner survey — median 20% collection + 30% preparation [VERIFIED]
- **Year:** 2011 · **Source:** Art Munson, "A study on the importance of and time spent on different modeling steps" (KDD 2011 workshop; DOI 10.1145/2207243.2207253)
- **URLs:** https://cs.cornell.edu/~mmunson/model-step-survey-results.html · https://doi.org/10.1145/2207243.2207253
- **Evidence (verbatim):** "Data collection and preparation were the most time consuming stages, based on median values (20% and 30%, respectively)… only 10% of the effort in a typical project is actually spent learning the model."
- **Notes:** n = **22** usable practitioners — small, self-selected, but a genuine per-project time estimate (collection+prep ≈ 50% median).
- **Implication:** The earliest practitioner survey found already shows the honest pattern: roughly half the effort before modeling.

### F16. Dodds 2020 — the canonical skeptical takedown [VERIFIED]
- **Year:** 2020 · **Source:** Leigh Dodds, "Do data scientists spend 80% of their time cleaning data? Turns out, no?" Jan 31, 2020 (updated Sept 29, 2020)
- **URL:** https://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data-turns-out-no/
- **Evidence (verbatim):** "I think it's a bullshit statistic… Only the Crowdflower survey reports anything close to 80%, but you need to lump in actually collecting data as well."
- **Notes:** Documents the citation laundering chain: **IBM marketing page → HBR 2018 post → IBM blog 2017 → CrowdFlower 2016**. Argues the deeper point: time on data work is not waste — "Understand the material better and you'll get better insights."
- **Implication:** Technical audiences can find this critique in one search; unsourced 80% claims are a credibility liability.

### F17. datacleaningexercises.com 2026 — "a quarter to a half of the job" [VERIFIED]
- **Year:** 2026 (Nov 5, 2026) · **Source:** "Do Data Scientists Really Spend 80% of Their Time Cleaning Data?" (Data Cleaning Exercises blog)
- **URL:** https://datacleaningexercises.com/blog/do-data-scientists-spend-80-percent-cleaning
- **Evidence (verbatim):** "in the surveys that measured shares of time (Kaggle 2018 at about 26%, Anaconda at 38–45%), data preparation is reported as somewhere between a quarter and a half of the job."
- **Implication:** The honest public-facing range practitioners now cite: **25–50%**, with prep still the largest block.

### F18. ELL Advisory 2026 — full trace table + vendor-incentive analysis [VERIFIED]
- **Year:** 2026 (Sept 3, 2026) · **Source:** Fawad Bhatti, "Your Data Isn't 80% of the Problem: Tracing a Myth," Ell Advisory
- **URL:** https://elladvisory.com/blog/data-readiness-ai-80-percent-myth
- **Evidence (verbatim):** "Every larger and later measurement is lower: Anaconda's State of Data Science put it at 45% in 2020, 39% in 2021 and 38% in 2022… It is the single largest block of work in every one of those surveys."
- **Notes:** Adds the incentive analysis: "The vendor with the most commercial interest in a large data-prep number published the largest one, in the smallest survey."
- **Implication:** Buyers increasingly arrive pre-armed with the trace; AgentML's marketing should assume the 80% will be fact-checked.

### F19. Monte Carlo / Wakefield 2022 — 40% of data professionals' time on data quality [VERIFIED]
- **Year:** 2022 · **Source:** Monte Carlo (data observability vendor), "2022 State of Data Quality" survey by Wakefield Research (n=300+ data professionals)
- **URL:** https://www.montecarlodata.com/blog-2022-data-quality-survey/
- **Evidence (verbatim):** "data professionals are spending a whopping 40% of their time evaluating or checking data quality and that poor data quality impacts 26% of their companies' revenue."
- **Notes:** Also: average org suffers ~61 data incidents/month, each taking ~13 hours to identify/resolve (~793 hours/month); 75% take 4+ hours to detect an incident; 58% say incidents increased YoY; ~90% of orgs plan to invest in data quality within six months.
- **Implication:** For data engineering, the "firefighting" share is ~40% — this is the budget line AgentML's deterministic gates attack.

### F20. Fivetran 2021 — 44% of engineer time stitching pipelines [SNIPPET — via academic citation]
- **Year:** 2021 · **Source:** Fivetran, "State of Data Management" survey (summarized in Akimov et al., "The AI Data Scientist," arXiv:2508.18113, ref [3])
- **URLs:** https://www.fivetran.com/blog/data-management-survey · https://arxiv.org/html/2508.18113v1
- **Evidence (verbatim, per arXiv ref):** "71% of respondents say end users make decisions with old or error-prone data; 44% of engineer time spent on ETL [stitching tools together]."
- **Implication:** Tool fragmentation (not dirty data alone) is a major time sink — relevant to AgentML's single versioned-lake + notebook API design.

### F21. Peer-reviewed propagation — VLDB Journal 2023 cites "45% or even 80–90%" [VERIFIED — full text]
- **Year:** 2023 · **Source:** Whang, Roh, Song, Lee, "Data collection and quality challenges in deep learning: a data-centric AI perspective," The VLDB Journal 32:791–813 (573 citations)
- **URLs:** https://link.springer.com/article/10.1007/s00778-022-00775-9 · https://arxiv.org/abs/2112.06409
- **Evidence (verbatim):** "collecting data, cleaning it, and making it suitable for machine learning training takes 45% [43] or even 80–90% [24,153] of the entire time."
- **Notes:** Reference [43] is a **Datanami news article about Anaconda's 2020 survey** — i.e., even top-tier peer-reviewed work sources the time claim partly from trade press. The companion PVLDB 2020 tutorial paper states flatly: "It is well known that 80–90% of the time for machine learning development is spent on data preparation." The "60–80%" variant traces further back to the data-mining book literature (Dasu & Johnson 2003; Ilyas & Chu 2019) [UNVERIFIED at book-source level].
- **Implication:** The myth is laundered into peer-reviewed AI literature with weak provenance — an opportunity for AgentML to publish a rigorous, sourced methodology as a differentiator.

### F22. CHI 2023 — qualitative confirmation from 36 data journalists [VERIFIED — abstract/metadata]
- **Year:** 2023 · **Source:** Kasica, Berret, Munzner, "Dirty Data in the Newsroom: Comparing Data Preparation in Journalism and Data Science" (CHI 2023, DOI 10.1145/3544548.3581271)
- **URL:** https://arxiv.org/abs/2507.07238
- **Evidence (verbatim):** "The work involved in gathering, wrangling, cleaning, and otherwise preparing data for analysis is often the most time consuming and tedious aspect of data work."
- **Implication:** The "prep dominates" finding generalizes across data-work professions — supports AgentML's cross-industry harness thesis.

### F23. Alteryx 2025 — analysts spend ~10.6 hrs/week on prep+collection [VERIFIED — trade press]
- **Year:** 2025 · **Source:** Alteryx, "2025 State of the Data Analyst" survey (reported by ITPro, Feb 19, 2025)
- **URLs:** https://www.itpro.com/business/data-and-insights/data-analyst-manual-tasks-ai-automation
- **Evidence (verbatim, ITPro):** "the global average time spent on preparation was 10.57 hours, this was the second most time-consuming activity in the analysts' day just behind the actual analysis of the data, which came in at 11.23 hours."
- **Notes:** 76% still use spreadsheets to clean/prepare data; 42% spend 1–5 hrs/week on prep/cleaning, 40% up to 10 hrs; AI tools save 8.6 hrs/week on average; 97% have integrated AI tools. On a ~40-hour week, prep+collection ≈ **26%**.
- **Implication:** In 2025, even with 97% AI-tool adoption, prep remains the #2 activity (~26% of time) — automation savings are real but the work persists; a guardrailed, deterministic platform is complementary to (not replaced by) LLM assistance.

### F24. Computing Research survey (~2018) — manager estimates of team prep time [VERIFIED]
- **Year:** ~2018 · **Source:** Computing Research survey of 150+ IT/data leaders (sponsored content with Workday)
- **URL:** https://www.computing.co.uk/sponsored/3084985/the-benefits-of-self-service-analytics
- **Evidence (verbatim):** "over one-third (34 percent) said between 21 and 40 percent, and the same number answered between 41 and 60 percent. A further eight percent answered between 61 and 80 percent."
- **Implication:** Third-party (manager) estimates also center well below 80%, in the 20–60% band.

### F25. Kaggle 2019–2023 & other modern surveys — the question largely disappeared [VERIFIED/SNIPPET]
- **Year:** 2019–2025 · **Sources:** Kaggle annual surveys 2019–2023; Stack Overflow Developer Surveys; Burtch Works; Evolet
- **Evidence:** The 2018 Q34 numeric time-allocation question **does not appear in later Kaggle surveys** (verified). Stack Overflow's survey asks no data-prep time question; **no time-allocation data found from Evolet or Burtch Works**.
- **Implication:** Post-2018, no large independent survey measures % time on data tasks — the stale 2016 factoid fills the vacuum. UNVERIFIED whether any 2024–2026 survey measures it (none found).

---

## The Historiography of the "80%" Claim

1. **Pre-2014 (data-mining era):** Book literature (Dasu & Johnson 2003; Ilyas & Chu 2019) is cited in later papers as claiming ~60–80% of *data engineers'/miners'* effort goes to cleaning [UNVERIFIED at source].
2. **Aug 2014:** NYT's Lohr writes "50 percent to 80 percent" — **from interviews and expert estimates, not a survey**. "80" enters the record as the top of a range.
3. **Feb 2015:** CrowdFlower's first survey (n=153) reports 66.7% *of respondents* name cleaning as a most time-consuming task — no time estimate.
4. **Mar 2016:** CrowdFlower's second survey (n≈80, unpublished n) — 60% name cleaning as their top task; 19% name collecting. The report itself cites the NYT's "up to 80%."
5. **Mar 23, 2016:** Gil Press at **Forbes adds 60+19, calls it "around 80% of their time"** — the single sentence that created the factoid, converting shares-of-people into a share-of-time.
6. **2016–2019:** The claim spreads via citation chains (IBM blog 2017 → HBR 2018 → IBM marketing — documented by Dodds) while the origin vendor's own next surveys report **51% (2017)** and **73.5% spend ≥25% (2019)** — neither supports 80%-of-time.
7. **2018–2022:** The only measurements that asked for actual time shares — Kaggle 2018 (~40% gathering+cleaning, n≈16k; computed independently + Hayes) and Anaconda 2020/2021/2022 (**45% → 39% → 38%**, n=2.4k–4.3k) — all land far below 80%, while confirming prep as the **single largest block**.
8. **2020:** Dodds publishes the canonical debunk ("bullshit statistic").
9. **2023–2024:** Anaconda stops publishing percentages (2023–2024 rank prep as the #1 most time-consuming task); peer-reviewed VLDB Journal (Whang et al.) nonetheless cites "45% or even 80–90%," with the 45% sourced to a news article.
10. **2025–2026:** Alteryx (2025) finds analysts still spend ~10.6 hrs/week (~26%) on prep+collection despite 97% AI-tool adoption; two careful myth-trace analyses (datacleaningexercises.com, ELL Advisory) codify the honest range: **~25–50% of time, centered around 40%**.

**Bottom line:** "Data scientists spend 80% of their time on data" is **not supported by any survey that actually measured time allocation**. It originates as (a) the top of a journalist's 2014 estimate range, plus (b) a 2016 Forbes column summing two shares-of-respondents (60%+19%) from an ~80-person vendor survey. Every larger, later, direct measurement — Kaggle 2018, Anaconda 2020–2022, Alteryx 2025 — lands between ~25% and ~50%. What *is* robustly supported across all 10+ instruments from 2011–2025: **data collection + preparation/cleaning is the single largest block of data-professional time, typically ~40% ± 10**, and cleaning *alone* is ~20–26%. All of these numbers are self-reported; none is based on observed/timed work.

---

## The Defensible Time-Allocation Summary Table

| # | Year | Source (org / venue) | n | Method & question | Key result (collection + prep/cleaning) | Cleaning alone | Self-reported? | Status |
|---|------|--------------------|-----|-------------------|------------------------------------------|----------------|----------------|--------|
| 1 | 2011 | Munson, KDD workshop | 22 | Per-project % time estimate | Collection 20% + prep 30% (medians) ≈ **50%** | ~30% | Yes | [VERIFIED] |
| 2 | 2014 | NYT (Lohr) — interviews | n/a | Journalism, no survey | "**50% to 80%**" (range top ≠ typical) | — | Anecdotal | [VERIFIED] |
| 3 | 2015 | CrowdFlower Report | 153 | Top-task share of respondents | 66.7% named cleaning; **no time estimate** | — | Yes | [VERIFIED] |
| 4 | 2016 | CrowdFlower Report | ~80 (n unstated) | Top-task share | 60% cleaning; 19% collecting; **sum 79% → "80%"** | — | Yes | [VERIFIED] |
| 5 | 2016 | Forbes (Gil Press) | (n≈80) | Arithmetic on #4 | "around **80%** of their time" | — | Derived | [VERIFIED] |
| 6 | 2017 | CrowdFlower Report | ~179 | Top-task share | **51%** collecting+labeling+cleaning | — | Yes | [SNIPPET] |
| 7 | 2018 | Kaggle Survey Q34 | 15,937 answered; 3,310 DS-role | Numeric allocation, must sum to 100% | **Gathering 16.8% + cleaning 22.9%**; DS-role combined **41.1% mean** | 22.9–25.2% | Yes | [VERIFIED — computed] |
| 8 | 2019 | Figure Eight (CrowdFlower renamed) | practitioner subset | Share spending ≥25% of time | **73.5% spend ≥25%** of their time | — | Yes | [VERIFIED] |
| 9 | ~2018 | Computing Research (IT leaders) | 150+ | Managers estimate team time | 34% of orgs: 21–40%; 34%: 41–60%; 8%: 61–80% | — | Manager-reported | [VERIFIED] |
| 10 | 2020 | Anaconda SODS (time-Q n=1,099) | 2,360 | % time per task (sum 100%) | Loading 19% + cleansing 26% = **45%** | 26% | Yes | [VERIFIED] |
| 11 | 2021 | Anaconda SODS (time-Q n=2,030) | 4,299 | Same | Prep 22% + cleansing 17% = **39%** | 17% | Yes | [VERIFIED] |
| 12 | 2022 | Anaconda SODS (time-Q n=1,966) | 3,493 | Same | Prep 22% + cleansing 16% = **37.75%** | 16% | Yes | [VERIFIED] |
| 13 | 2023 | Anaconda SODS | 2,414 | Rank most time-consuming | **Data Prep ranked #1**, Cleaning #2 | #2 | Yes (rank) | [VERIFIED] |
| 14 | 2024 | Anaconda SODS | 3,096 | Rank most time-consuming | **88% rank prep #1; 83% cleaning #2** | #2 | Yes (rank) | [VERIFIED] |
| 15 | 2022 | Monte Carlo / Wakefield | 300+ | Time on data-quality work | **40%** of time on DQ; 61 incidents/mo × ~13 hrs | — | Yes | [VERIFIED] |
| 16 | 2021 | Fivetran State of Data Mgmt | (vendor survey) | Engineer time on ETL stitching | **44%** of engineer time | — | Yes | [SNIPPET] |
| 17 | 2025 | Alteryx State of the Data Analyst | (global analysts) | Weekly hours on prep | **10.57 hrs/week (~26%)**; AI saves 8.6 hrs/wk | — | Yes | [VERIFIED] |
| 18 | 2023 | Kasica et al., CHI (36 data journalists) | 36 | Interviews | Prep "the most time consuming and tedious aspect" (qualitative) | — | Interview | [VERIFIED] |

**Honest range (data collection + preparation/cleaning, share of working time): ~25–50%, centered on ~40%. Cleaning alone: ~16–30%.** Every figure is self-reported; no published study timed real work. The "80%" has no supporting measurement anywhere in the record.

---

## Top 5 AgentML Studio Opportunities (ranked, evidence-based)

**1. Target the preparation phase — and claim "~40%", never "80%".**
Data collection + preparation is the **single largest block of practitioner time in every survey that measured it**: ~40% in Kaggle 2018 (n≈16k, independent computation, corroborated by Hayes), 45%→39%→38% in Anaconda 2020–2022, ~50% median in KDD 2011, ~26% even among AI-tool-adopting analysts in 2025 (Alteryx). AgentML's versioned lake + 30 preprocessing actions attack precisely this block. But any "we save the 80%" claim is traceably false (F4, F16, F17, F18) and instantly checkable; the platform's own seeded-ablation rigor (48/48 planted-flaw recall) deserves marketing built on numbers that survive the same audit.

**2. Sell deterministic quality gates against the "firefighting" budget, in hours — not against a mythic percentage.**
Monte Carlo/Wakefield 2022: data professionals spend **40% of their time evaluating/checking data quality**; organizations average **61 data incidents/month, ~13 hours each** (~793 hours/month); 75% take 4+ hours to detect an incident; ~90% of orgs plan data-quality investment within six months (F19). AgentML's ~90 deterministic gates/findings per industry harness convert that firefighting into automated, continuous checks — ROI is most convincing stated as detectable hours saved per month per team, benchmarked against the 13-hour incident cost.

**3. Position hash-verified splits + replayable training as "shift-left incident detection" for ML data.**
The dominant failure mode in the quality data is late detection: 75% of orgs take 4+ hours to notice a data-quality incident (F19), and Anaconda 2020 found fewer than half of data professionals (48%) can demonstrate business impact while 45% of time goes to getting data ready (F9). Hash-verified splits, replayable training, and deterministic gates catch data regressions *before* training rather than after stakeholders complain — a direct, measurable answer to the documented detection lag.

**4. Adopt the "make prep rigorous, not absent" frame — the critique literature and even Anaconda endorse it.**
The most credible critiques (Dodds 2020, datacleaningexercises.com, ELL Advisory) don't say prep time is small — they say it's where practitioners *learn what the data contains*, and that "janitor work" framing undervalues it (F16, F17). Anaconda 2021 itself states "automation is not the solution… a human in the mix ensures data quality" (F10). AgentML's guardrail model (deterministic gates + human in the loop + notebook API) matches this evidence-backed positioning far better than "AutoML eliminates your drudgery" pitches.

**5. Publish an audit-proof evidence base — the credibility moat.**
The 80% factoid persists (Forbes 2016 → IBM → HBR → marketing decks) and even reaches peer-reviewed venues sourced from news articles (Whang et al., VLDB Journal 2023; F21). No large independent survey has measured time allocation since 2022 (F14, F25) — the field is starved of good instrumentation. A platform whose value proposition is "guardrailed, deterministic, evidence-based" should lead by example: a public methodology page citing exact question wordings, sample sizes, dates, and self-reported-vs-observed labels (as this report does), plus the seeded-ablation protocol. That is a defensible moat no vendor currently has.

---

## Sources (all URLs)

**Primary reports & articles (fetched/read):**
1. CrowdFlower 2016 Data Science Report (PDF, UH mirror): https://www2.cs.uh.edu/~ceick/UDM/CFDS16.pdf
2. Forbes 2016 (Gil Press) via Wayback: https://web.archive.org/web/20200102183219/https://www.forbes.com/sites/gilpress/2016/03/23/data-preparation-most-time-consuming-least-enjoyable-data-science-task-survey-says/
3. NYT 2014 (Lohr) text mirror: https://thelivinglib.org/for-big-data-scientists-janitor-work-is-key-hurdle-to-insights/
4. KDnuggets CrowdFlower 2016 summary: https://www.kdnuggets.com/2016/04/crowdflower-2016-data-science-repost.html
5. Anaconda SODS 2020 PDF: https://anaconda.com/wp-content/uploads/2025/12/Anaconda-SODS-Report-2020-Final.pdf
6. Anaconda SODS 2021 PDF: https://know.anaconda.com/rs/387-XNW-688/images/Anaconda-2021-SODS-Report-Final.pdf
7. Anaconda SODS 2022 PDF: https://anaconda.com/wp-content/uploads/2025/12/ANA_2022SODSReport.pdf
8. Anaconda SODS 2023 PDF: https://know.anaconda.com/rs/387-XNW-688/images/Anaconda%202023%20State%20of%20Data%20Science%20Report.pdf
9. Anaconda SODS 2024 PDF: https://anaconda.com/wp-content/uploads/2025/03/Anaconda_SODS.pdf
10. Anaconda SODS & AI 2025 PDF: https://anaconda.com/wp-content/uploads/2025/10/Anaconda_2025-SODS_Final-1.pdf
11. Kaggle 2018 survey dataset (raw CSV computed): https://www.kaggle.com/datasets/kaggle/kaggle-survey-2018
12. Monte Carlo 2022 data quality survey: https://www.montecarlodata.com/blog-2022-data-quality-survey/
13. Munson KDD-2011 survey results: https://cs.cornell.edu/~mmunson/model-step-survey-results.html
14. Figure Eight 2019 press release: https://www.prnewswire.com/news-releases/new-figure-eight-report-finds-29-of-line-of-business-owners-spend-250-000-or-more-on-ai-300853862.html
15. CrowdFlower 2015 press release: https://finance.yahoo.com/news/crowdflower-report-reveals-data-scientists-150000815.html
16. Whang et al., VLDB Journal 2023: https://link.springer.com/article/10.1007/S00778-022-00775-9 · arXiv: https://arxiv.org/abs/2112.06409
17. Kasica/Berret/Munzner, CHI 2023: https://arxiv.org/abs/2507.07238
18. Alteryx 2025 State of the Data Analyst (via ITPro): https://www.itpro.com/business/data-and-insights/data-analyst-manual-tasks-ai-automation
19. Computing Research survey (Workday-sponsored): https://www.computing.co.uk/sponsored/3084985/the-benefits-of-self-service-analytics
20. InfoWorld 2020 (Anaconda 2020 coverage): https://www.infoworld.com/article/2258879/for-data-scientists-drudgery-is-still-job-1.html
21. I Programmer 2022 (Anaconda 2022 coverage): https://www.i-programmer.info/news/197-data-mining/15840-data-on-data-scientists.html

**Critical analyses:**
22. Dodds 2020: https://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data-turns-out-no/
23. Data Cleaning Exercises 2026: https://datacleaningexercises.com/blog/do-data-scientists-spend-80-percent-cleaning
24. ELL Advisory 2026: https://elladvisory.com/blog/data-readiness-ai-80-percent-myth

**Corroborating secondary sources:**
25. Hayes, Business Over Broadway 2019: https://businessoverbroadway.com/2019/02/19/how-do-data-professionals-spend-their-time-on-data-science-projects/
26. ADTmag 2017 (CrowdFlower 2017, n=179): https://www.adtmag.com/articles/2017/04/20/data-scientist-survey.aspx
27. The AI Data Scientist (arXiv 2508.18113 — Fivetran/Monte Carlo citations): https://arxiv.org/html/2508.18113v1
28. CleanML (arXiv 1904.09483): https://arxiv.org/pdf/1904.09483
29. When Helping Hurts (arXiv 2606.02866): https://arxiv.org/html/2606.02866

**Explicitly not found / unverifiable:** time-allocation data from Stack Overflow surveys, Evolet, or Burtch Works (none exists in public sources); the 2015 bizreport "50–90% of BI workers' time" article (dead link, known only via Dodds' description); direct page-level text of Dasu & Johnson (2003) for the "60–80%" attribution.
