# MLOps / Production-ML Pain Evidence — Fact-Based Research Report for AgentML Studio

**Research agent:** MLOps / production-ML failure-mode literature scope
**Date:** 2026-12-11
**Mission:** Verified evidence of production-ML pain that AgentML Studio can cite and target.

---

## Methodology

- **Searches (14 distinct queries):** Sculley 2015 debt types; Data Cascades CHI 2021 costs; "87% never make it to production" origin; MIT NANDA 95%; Gartner 85%/48%; Algorithmia 2020–2021; Anaconda SODS time splits; ML Test Score; AIID statistics; MLOps monitoring adoption surveys 2022–2025; RAND AI failure report; S&P Global/451 Research MLOps surveys; Nature reproducibility survey; Monte Carlo/Cleanlab data-quality surveys; DVC/data-versioning adoption.
- **Primary-source fetches:** NeurIPS proceedings text (Sculley 2015), Google-hosted ML Test Score PDF, VentureBeat 2019 (full), Gartner 2022 & 2024 press releases (full), RAND report page (full), Algorithmia 2020/2021 report PDFs, Anaconda SODS 2020/2021/2022/2023/2025 PDFs, Tecton 2023 report PDF, 451 Research pages, S&P Global reports, Monte Carlo 2022 survey, Baker Nature 2016 (full), Cleanlab 2025 report, AIID/Stanford HAI AI Index 2026, Kästner et al. arXiv surveys, Paleyes et al.
- **Tags:** **[VERIFIED]** = primary source text retrieved and read. **[SNIPPET]** = excerpt-only or secondary reporting. **UNVERIFIED** = could not be traced to any real source.
- **Bias note:** Algorithmia (MLOps vendor), Tecton (feature-store vendor), Monte Carlo (data-observability vendor), Cleanlab (data-quality vendor), Run.ai (GPU vendor), S&P/Weaviate-commissioned surveys all sell into the pain they measure — numbers are used but flagged.

---

## Part A — The foundational debt literature

### F1. Sculley et al. 2015 — the canonical ML technical-debt taxonomy [VERIFIED]
- **Year:** 2015 | **Source:** D. Sculley, G. Holt, D. Golovin, E. Davydov, T. Phillips, D. Ebner, V. Chaudhary, M. Young, J-F. Crespo, D. Dennison (Google), NIPS/NeurIPS 28, pp. 2503–2511
- **URL:** https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
- **Evidence (verbatim abstract):** "Machine learning offers a fantastically powerful toolkit for building useful complex prediction systems quickly." Debt types named: "boundary erosion, entanglement, hidden feedback loops, undeclared consumers, data dependencies, configuration issues, changes in the external world" plus anti-patterns (glue code, pipeline jungles, dead experimental codepaths, configuration debt, glue-code-induced CACE).
- **Citations:** ~4,304 (Google Scholar, retrieved 2026-12); 3,296 (Semantic Scholar).
- **Implication:** AgentML Studio's gate catalog should be explicitly mapped to Sculley's named debt types — the ~90 gates become legible as "Sculley debt paydown, automated."

### F2. Glue code & pipeline jungles — the 5%/95% figure [VERIFIED]
- **Year:** 2015 | **Source:** same paper | **URL:** https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf
- **Evidence (verbatim):** "a mature system might end up being (at most) 5% machine learning code and (at least) 95% glue code." Pipeline jungle: "a jungle of scrapes, joins, and sampling steps, often with intermediate files output." CACE: "We refer to this here as the CACE principle: Changing Anything Changes Everything."
- **Implication:** AgentML Studio's versioned data lake + 30 codified preprocessing actions directly replace "jungles of scrapes, joins, and sampling steps" — a near-verbatim product-fit quote.

### F3. Undeclared consumers, feedback loops, configuration debt, monitoring imperative [VERIFIED]
- **Year:** 2015 | **Source:** same paper
- **Evidence (verbatim):** Data dependencies: "it can be inappropriately easy to build large data dependency chains that can be difficult to untangle." Feedback loops: live ML systems "often end up influencing their own behavior if they update over time." Config: "the number of lines of configuration can far exceed the number of lines of the traditional code." Monitoring: "Comprehensive live monitoring of system behavior in real time combined with automated response is critical for long-term system reliability." Also: "Knight Capital's system losing $465 million in 45 minutes."
- **Implication:** Four of Sculley's five biggest debts (data dependencies, config, feedback loops/drift, unmonitored systems) map one-to-one to AgentML Studio's hash-verified splits (dependency locking), replayable training (config-as-code), and built-in drift monitoring.

### F4. Breck et al. — "The ML Test Score" rubric (venue correction: 2017, not NeurIPS 2020) [VERIFIED]
- **Year:** 2017 (workshop version NIPS 2016) | **Source:** Eric Breck, Shanqing Cai, Eric Nielsen, Michael Salib, D. Sculley (Google), *2017 IEEE Int. Conf. on Big Data*, pp. 1123–1132
- **URL:** https://static.googleusercontent.com/media/research.google.com/en/pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf
- **Evidence (verbatim):** 28 tests across 4 categories (Data, Model Development, ML Infrastructure, Monitoring). "in a survey of several dozen teams at Google, none of these tests was implemented by more than 80% of teams." Score interpretation: 0 = "More of a research project than a productionized system"; >5 = "Exceptional levels of automated testing and monitoring." "This is sometimes called 'training/serving skew' and requires careful monitoring to detect and avoid" (Monitor test 3); Infra test 1 is "Training is reproducible."
- **Implication:** AgentML Studio can auto-compute an ML-Test-Score-equivalent from its ~90 deterministic gates and present a per-project score with a paydown roadmap — a category-defining feature with a verifiable lineage.

### F5. Google "Rules of ML" — training-serving skew observed in production [SNIPPET]
- **Year:** 2018 (living document) | **Source:** Martin Zinkevich et al. (Google), Rules of Machine Learning
- **URL:** https://developers.google.com/machine-learning/guides/rules-of-ml
- **Evidence (verbatim):** "We have observed production machine learning systems at Google with training-serving skew that negatively impacts performance." Rule #37: "Measure Training/Serving Skew."
- **Implication:** "Training-serving skew" is named in the two most-cited MLOps texts; AgentML Studio's hash-verified splits + identical preprocessing codepaths for train/serve are a direct, demonstrable countermeasure.

---

## Part B — Data Cascades (CHI 2021): production/cost evidence

### F6. Data-cascade prevalence, multiplicities, and the four named cascade types [VERIFIED]
- **Year:** 2021 | **Source:** N. Sambasivan, S. Kapania, H. Highfill, D. Akrong, P. Paritosh, L. Aroyo (Google Research), CHI '21
- **URL:** https://dl.acm.org/doi/10.1145/3411764.3445518
- **Evidence (verbatim):** "92% of AI practitioners reported experiencing one or more, and 45.3% reported two or more cascades in a given project." Cascade rates: physical-world brittleness 54.7%; inadequate domain expertise 43.4%; conflicting reward systems 32.1%; poor cross-org documentation 20.8%.
- **Methodology:** Semi-structured interviews, n=53 AI practitioners (India 23, US 16, East/West Africa 14), May–July 2020, high-stakes domains.
- **Implication:** The trigger table is effectively a requirements list for AgentML Studio's deterministic gates — domain harnesses attack #2, versioned lake + metadata attack #4.

### F7. Data-cascade costs: delays, lost data, uncompensated data labor, abandonment [VERIFIED]
- **Year:** 2021 | **Source:** same paper; also https://research.google/blog/data-cascades-in-machine-learning/
- **Evidence (verbatim):** "Data cascades here took the longest to manifest, taking up to 2-3 years to emerge" (Google blog: "up to 2-3 years — to manifest, almost always in production"). One cascade caused "a loss of four months of precious medical robotics data collection" (P8). 74% collected data from scratch; impacts included "costly iterations, discarding projects" and "some reported giving up on AI projects as a result."
- **Implication:** Data problems surface 2–3 years late, "almost always in production" — that latency is what early, deterministic, pre-training data gates eliminate.

---

## Part C — The famous failure-rate claims, traced

### F8. "87% of data science projects never make it to production" — NO underlying study [VERIFIED as claim-trace; the stat itself UNVERIFIED]
- **Year:** 2019 | **Source:** VentureBeat, "Why do 87% of data science projects never make it into production?" (July 19, 2019) — sponsored write-up of a Transform 2019 panel with Deborah Leff (IBM) and Chris Chapo (Gap)
- **URL:** https://venturebeat.com/business/why-do-87-of-data-science-projects-never-make-it-into-production/
- **Evidence (verbatim, from the article):** "why do only 13% of data science projects, or just one out of every 10, actually make it into production?" — no survey, sample, or method is cited anywhere. Panel anecdote (Gap size-profile model): "We realized that that it's been broken for three and a half years."
- **Methodology:** None. Provenance investigations trace the number to an uncited 2017 CIO Dive guest post repeated verbally by IBM's Leff. **It is not from Gartner, NewVantage, or IDC.**
- **Implication:** Do NOT use 87% in AgentML Studio marketing — it is folklore. Use Gartner's measured 48% (F12). The Gap anecdote (a model broken 3.5 years, nobody noticed) is a verifiable, vivid substitute.

### F9. "85% of AI projects fail (Gartner)" — a misquoted forecast about bias [SNIPPET, cross-corroborated]
- **Year:** 2018 | **Source:** Gartner press release, Feb 13, 2018
- **URL:** https://www.ai-first.company/evidence/claim-checks/gartner-85-percent-ai-projects-fail/
- **Evidence (verbatim from release):** "Gartner predicts that through 2022, 85 percent of AI projects will deliver erroneous outcomes due to bias in data, algorithms or the teams responsible for managing them."
- **Methodology:** Forward-looking forecast; window closed 2022 and Gartner never scored it. Gartner's own later measured surveys: 54% (2022, n=699) and 48% (2024, n=644) of AI projects reach production.
- **Implication:** "85% fail" is a category-marketing number, not a measurement. The 48–54% Gartner trend is still damning enough — build the "evidence-based MLOps" positioning on it.

### F10. MIT NANDA 2025 — "95%" exists but means something narrower [VERIFIED]
- **Year:** 2025 | **Source:** A. Challapally, K. Pease, R. Raskar, P. Chari (Project NANDA, MIT Media Lab), "The GenAI Divide: State of AI in Business 2025," July 2025, self-labeled "Preliminary Findings"
- **URL:** https://fortune.com/2025/08/18/mit-report-95-percent-generative-ai-pilots-at-companies-failing-cfo/
- **Evidence (verbatim from report):** "95% of organizations are getting zero return." Funnel for task-specific GenAI: 60% evaluated → 20% piloted → 5% in production (shares of organizations, **not** of pilots). Authors' caveat: "These figures are directionally accurate based on individual interviews rather than official company reporting." Buy beats build: partnerships reached deployment "~67% of the time, compared to ~33% for internally built tools."
- **Methodology:** Jan–Jun 2025; structured interviews with 52 organizations, 153 survey answers; self-selected sample.
- **Implication:** Quote precisely ("only 5% of organizations had task-specific GenAI tools in production") or not at all. The buy-vs-build 67%/33% split supports AgentML Studio's "adopt a harnessed, opinionated platform" pitch.

### F11. RAND 2024 — "more than 80 percent of AI projects fail" is cited, not measured; root causes are [VERIFIED]
- **Year:** 2024 | **Source:** J. Ryseff, B.F. De Bruhl, S.J. Newberry, RAND Corporation, RR-A2680-1
- **URL:** https://www.rand.org/pubs/research_reports/RRA2680-1.html
- **Evidence (verbatim):** "By some estimates, more than 80 percent of AI projects fail." — introduced with "by some estimates," footnoted to a 2022 *Fortune* profile of an AI vendor. Real findings: 84% of interviewees cited leadership-driven failures; "30 of 50" industry interviewees named persistent data-quality issues; quote: "80 percent of AI is the dirty work of data engineering."
- **Methodology:** 65 semi-structured interviews (50 industry practitioners with ≥5 yrs AI/ML experience), Aug–Dec 2023.
- **Implication:** RAND's *measured* contribution is the root-cause ranking: wrong problem, insufficient/low-quality data, infrastructure underinvestment — the latter two are exactly what a versioned data lake + domain harnesses address; use root causes, not the borrowed 80%.

### F12. The actual production-rate trend (the numbers worth citing) [VERIFIED]
- **Years/Sources/URLs:**
  - **Gartner 2022 PR** (survey Oct–Dec 2021, n=699, US/UK/DE): "On average, 54% of AI projects make it from pilot to production." Also: "Forty percent of organizations surveyed indicated that they have thousands of AI models deployed." https://www.gartner.com/en/newsroom/press-releases/2022-08-22-gartner-survey-reveals-80-percent-of-executives-think-automation-can-be-applied-to-any-business-decision
  - **Gartner 2024 PR** (survey Q4 2023, n=644, US/UK/DE): "on average, only 48% of AI projects make it into production, and it takes 8 months to go from AI prototype to production"; top barrier = demonstrating value (49%); only 9% of organizations are "AI-mature." https://www.gartner.com/en/newsroom/press-releases/2024-05-07-gartner-survey-finds-generative-ai-is-now-the-most-frequently-deployed-ai-solution-in-organizations
- **Implication:** A verifiable, citable trend line: 53% → 54% → 48% of projects reaching production, 8-month prototype-to-production lag. Note the *decline* between 2022 and 2024 — the anchor statistic for AgentML Studio's problem statement.

---

## Part D — Deployment friction and time allocation (industry surveys)

### F13. Algorithmia 2020 — majority had never deployed a model [VERIFIED]
- **Year:** 2019-12 (2020 edition) | **Source:** Algorithmia, "2020 State of Enterprise Machine Learning"
- **URL:** https://cdn2.hubspot.net/hubfs/2631050/0284%20CDAO%20FS/Algorithmia_2020_State_of_Enterprise_ML.pdf
- **Evidence (verbatim):** "This means that 55 percent of companies surveyed have not deployed a machine learning model." Deployment time: 50% spend 8–90 days per model; 18% >90 days; only 14% deploy in ≤7 days. "a quarter of data science capability is lost to infrastructure tasks."
- **Methodology:** Two-prong survey, n=745 business decision-makers, fall 2019. Vendor-sponsored.

### F14. Algorithmia 2021 — deployment getting *slower* despite budgets [VERIFIED]
- **Year:** 2020-12 (2021 edition) | **Source:** Algorithmia, "2021 Enterprise Trends in Machine Learning"
- **URL:** https://www.readkong.com/page/2021-enterprise-trends-in-machine-learning-5790375
- **Evidence (verbatim):** "Only 11% of organizations can put a model into production within a week, and 64% take a month or longer." Trend 9: "38% of organizations are spending more than 50% of their data scientists' time on deployment."
- **Implication:** The single most striking deployment statistic: *more* money and headcount produced *slower* deployments. Directly frames AgentML Studio's replayable-training value prop.

### F15. S&P Global / 451 Research — abandonment at PoC [VERIFIED]
- **Year:** 2021–2025 | **Source:** 451 Research (S&P Global Market Intelligence)
- **URLs:** https://www.451alliance.com/resources/special-reports/trends-in-enterprise-ai-adoption ; https://www.verizon.com/business/resources/T1a0/reports/ai-at-scale-best-practices.pdf
- **Evidence (verbatim):** 2021 (n=700): "On average, nearly two in five (39%) ML projects in POC are abandoned"; average 3 months conception-to-production. 2022: "nearly 3 in 4 enterprises have either invested in MLOps tools or plan to do so in the next 12 months"; average models in production grew 73% YoY to ~3,500. 2025 (via Verizon/451 VoTE): discontinuing most AI initiatives between PoC and production rose "from 17% in the fourth quarter of 2023 to 42% in the fourth quarter of 2024"; "surveyed organizations ended an estimated 46% of their AI projects during the transition from a successful proof-of-concept to production."
- **Implication:** The 2025 discontinuation figure (17%→42% in one year; 46% of projects killed at the PoC→production handoff) is the freshest, most quantified statement of exactly the gap AgentML Studio's harnesses + gates are meant to close.

### F16. Anaconda State of Data Science — the time-split series [VERIFIED]
- **Years:** 2020–2025 | **Source:** Anaconda SODS surveys
- **URLs:** https://know.anaconda.com/rs/387-XNW-688/images/Anaconda-SODS-Report-2020-Final.pdf ; https://www.anaconda.com/wp-content/uploads/2025/12/ANA_2022SODSReport.pdf ; https://www.anaconda.com/wp-content/uploads/2025/10/Anaconda_2025-SODS_Final-1.pdf
- **Evidence (verbatim):**
  - **2020** (n=2,360): 19% loading + 26% cleansing = 45%; deploying models 11%.
  - **2021** (n=4,299): "39% of their time on data prep and data cleansing, which is more than the time spent on model training, model selection, and deploying models combined"; "28% said they do not deploy models in production."
  - **2022** (n=3,493): "about 37.75% of their time on data preparation and cleansing"; model work 26.44%; notably only **9%** cited "model decay or data drift" as a roadblock.
  - **2025** (n=211): "Over 57% report that it takes over one month to move from development to production of AI projects."
- **Implication:** Five consecutive years show 37–45% of practitioner time on data prep/cleaning vs 9–11% deploying. The 9%-drift-roadblock figure shows monitoring is *blind* — pain only becomes a priority post-incident.

### F17. Monte Carlo / Wakefield 2022 — data-quality firefighting quantified [VERIFIED]
- **Year:** 2022 | **Source:** Monte Carlo + Wakefield Research, "State of Data Quality" survey
- **URL:** https://montecarlo.ai/blog-2022-data-quality-survey
- **Evidence (verbatim):** "data professionals are spending a whopping 40% of their time evaluating or checking data quality"; "The average organization experiences about 61 data-related incidents per month, each of which takes an average of 13 hours to identify and resolve" (≈793 hours/month); 75% take 4+ hours to detect; bad data estimated to impact 26% of revenue; 58% say incidents increased YoY.
- **Methodology:** n=300+ US data professionals, April–May 2022. Vendor-sponsored.
- **Implication:** Deterministic, pre-training data gates are the exact countermeasure to the 13-hour detection cycle: AgentML Studio findings fire at ingestion, not 4+ hours after an incident reaches dashboards.

### F18. Cleanlab 2025 — production AI agents are rare, and observability is the weak layer [VERIFIED]
- **Year:** 2025 | **Source:** Cleanlab, "AI Agents in Production 2025"
- **URL:** https://cleanlab.ai/ai-agents-in-production-2025/
- **Evidence (verbatim):** "Out of 1,837 respondents, only 95 reported having AI agents live in production." "70% of regulated enterprises rebuild their AI agent stack every three months or faster." "fewer than one in three teams are satisfied [with observability and guardrails]"; "63% of enterprises plan to improve observability and evaluation in the next year."
- **Implication:** Observability/evaluation is the #1 planned investment (63%) with the lowest satisfaction (<1/3) — AgentML Studio's drift monitoring + gate findings arrive at the exact moment the market is reallocating budget to this layer.

---

## Part E — What teams actually do in production (empirical SE research)

### F19. Kästner et al. — most deployed models are NOT monitored [VERIFIED]
- **Years:** 2022–2025 | **Source:** "ML-Enabled Systems Model Deployment and Monitoring: Status Quo and Problems" (arXiv:2402.05333) and "Naming the Pain in Machine Learning-Enabled Systems Engineering" (arXiv:2406.04359; *IST 2025*), C. Kästner et al. (CMU et al.)
- **URLs:** https://arxiv.org/pdf/2402.05333 ; https://arxiv.org/pdf/2406.04359
- **Evidence (verbatim):** 70.9% of organizations follow no MLOps practices; "less than 40% of the models in production are being monitored"; "most frequent range is the one with less than 20% of the models being monitored" (32.7% of participants); aspects monitored: inputs/outputs 62.8%, decisions 62.4%, interpretability 28.3%, fairness 13.0%. Top failure causes overall: problem understanding, data quality, managing expectations.
- **Methodology:** International practitioner survey, 188 complete responses from 25 countries (Jan–Apr 2022); bootstrapped proportions with CIs.
- **Implication:** Peer-reviewed confirmation of the monitoring gap (<40% monitored; most common bucket <20%) — the strongest citable evidence for making drift monitoring a default, zero-config behavior rather than an enterprise upsell.

### F20. Tecton 2023 — almost nobody has a complete MLOps stack [VERIFIED]
- **Year:** 2023 | **Source:** Tecton, "The State of Applied ML 2023"
- **URL:** https://resources.tecton.ai/hubfs/Tecton%20-%20The%20state%20of%20applied%20ML%202023.pdf
- **Evidence (verbatim):** "Only 9.5% of respondents say their organization has a full MLOps stack today (5 out of 5 components)." Today vs 12-months-planned: model monitoring 46.3%→83.8%; data monitoring/observability 39.3%→81.9%; feature store 31.3%→74.2%. 59.1% plan all five components within 12 months.
- **Implication:** Monitoring and data observability show the largest adoption jumps (~43 pp) of any stack component — budget is moving exactly toward what AgentML Studio ships standard.

### F21. Monitoring-practitioners survey 2025 [VERIFIED]
- **Year:** 2025 | **Source:** "Understanding Practitioners' Perspectives on Monitoring Machine Learning Systems," arXiv:2509.25195
- **URL:** https://arxiv.org/html/2509.25195
- **Evidence (verbatim):** "77% of participants reported that they do monitor production ML systems, while 23% said they do not." Techniques: automated 47%, manual 19%, user feedback 9%.
- **Implication:** Even among monitoring-aware volunteers, ~1 in 4 does no monitoring and 19% still monitor *manually* — supports AgentML Studio's "deterministic gates + automated drift alerts" default posture.

### F22. AI Incident Database — documented failures are accelerating [VERIFIED]
- **Years:** 2019–2026 | **Sources:** Responsible AI Collaborative, AI Incident Database; Stanford HAI AI Index Report 2026 (Ch. 3)
- **URLs:** https://incidentdatabase.ai/ ; https://hai.stanford.edu/assets/files/ai_index_report_2026_chapter_3_responsible_ai.pdf
- **Evidence (verbatim):** AI Index 2026: "the AI Incident Database (AIID) recording 362 in 2025, up from 233 in 2024"; annual incidents stayed under 100 until 2022. AIID itself: "over 5,000 incident reports" collected over 8 years (Jan 2026).
- **Implication:** The incident record is the "why now" for guardrails: 362 documented incidents in 2025 alone. AgentML Studio's deterministic gates can position as pre-incident control.

### F23. Paleyes, Urma & Lawrence — deployment pain at every workflow stage [VERIFIED]
- **Year:** 2022 | **Source:** A. Paleyes, R-G. Urma, N.D. Lawrence, "Challenges in Deploying Machine Learning: a Survey of Case Studies," *ACM Computing Surveys* 55(6), Article 114
- **URL:** https://arxiv.org/abs/2011.09926
- **Evidence (verbatim):** "By mapping found challenges to the steps of the machine learning deployment workflow, we show that practitioners face issues at each stage of the deployment process."
- **Implication:** Canonical academic citation that deployment failure is systemic across the workflow — supports AgentML Studio's end-to-end scope rather than point tools.

### F24. Meta-summary of 50 studies / 4,758+ practitioners [VERIFIED]
- **Year:** 2023 | **Source:** "A Meta-Summary of Challenges in Building Products with ML Components," arXiv:2304.00078
- **URL:** https://arxiv.org/pdf/2304.00078
- **Evidence (verbatim):** Aggregates 50 papers covering 4,758+ practitioners, 500+ challenge mentions. "Testing and debugging ML models is difficult due to lack of specifications" (19/50 papers); "Although training-serving skew is common, many teams lack support for its required detection and monitoring" (7/50); monitoring "mostly considered only late after launching" (15/50); models' "silent failing" and "invisible errors… handled on an ad-hoc basis."
- **Implication:** Cross-study proof that training-serving skew and silent model failure are recurring, tool-starved pains — the aggregate evidence for hash-verified splits and always-on drift gates.

### F25. The "mismatch" study — reproducibility is a handoff failure [VERIFIED]
- **Year:** 2021 | **Source:** "Characterizing and Detecting Mismatch in Machine-Learning-Enabled Systems" (arXiv:2103.14101; later ACM TOSEM)
- **URL:** https://arxiv.org/abs/2103.14101
- **Evidence (verbatim):** 140 mismatches identified across roles; largest category = the Trained Model handoff (36% of mismatches). Practitioner quote: "unless we have the same input data in our development environment, we can't reproduce that event." Operational-environment mismatches: 54% were lack of runtime metrics/logs.
- **Implication:** The reproduction gap is a *data* gap — production events can't be debugged because the input data wasn't captured/versioned. AgentML Studio's versioned lake + replayable training is precisely the missing artifact chain.

### F26. Run.ai 2023 — only ~37% of trained models reach production [VERIFIED]
- **Year:** 2023 | **Source:** Run.ai, "The State of AI Infrastructure 2023"
- **URL:** https://pages.run.ai/hubfs/PDFs/2023%20State%20of%20AI%20Infrastructure%20Survey.pdf
- **Evidence (verbatim):** "88% of companies are deploying less than 50% of their models into production"; weighted average 37% deployed; impediments: scalability 47%, performance 46%, technical 45%, resources 42%.
- **Implication:** Infrastructure-cited deployment friction explains why "trained" ≠ "deployed" — supports AgentML Studio's push-button replay/redeploy story.

---

## Part F — Reproducibility and data versioning

### F27. Baker / Nature 2016 — the reproducibility base rate [VERIFIED]
- **Year:** 2016 | **Source:** Monya Baker, "1,500 scientists lift the lid on reproducibility," *Nature* 533, 452–454
- **URL:** https://www.nature.com/articles/533452a
- **Evidence (verbatim):** "More than 70% of researchers have tried and failed to reproduce another scientist's experiments, and more than half have failed to reproduce their own experiments." 52% agree there is a "significant crisis."
- **Implication:** Reproducibility failure is the norm even *before* ML-specific complications; AgentML Studio's hash-verified splits + replayable training convert reproducibility from aspiration to mechanism. (Field is general science — use as context, not as an ML statistic.)

### F28. DVC adoption / "78% use ad-hoc dataset versioning" — UNVERIFIED
- **Year:** 2021 claim circulating | **Sources checked:** the "78% of data scientists rely on ad-hoc methods" figure appears only in low-quality secondary venues attributing it to Polyzotis et al. — the actual paper contains no such survey number.
- **Evidence:** None verifiable. No authoritative public survey of data-versioning/DVC adoption was found. The only citable proxy is Tecton's 31.3% (feature store) / 41.2% (model registry & versioning) "today" figures, or the Anaconda dependency-management roadblock numbers (F16). Do **not** repeat the 78% claim.

### F29. Reproducibility as a named ML requirement [VERIFIED]
- **Year:** 2017/2020 | **Sources:** Breck et al. Infra test 1: "Training is reproducible"; Paleyes et al.
- **Evidence (verbatim, Breck):** "Ideally, training twice on the same data should produce two identical models. Deterministic training dramatically simplifies reasoning about the whole system and can aid auditability and debuggability."
- **Implication:** "Reproducible training" has been an explicit production-readiness test since 2017 and teams still fail it — AgentML Studio should surface "replay determinism" as a first-class, measurable product property (bit-identical replay from hash-verified inputs).

---

## Part G — Claim-trace summary table

| Famous claim | Verdict | Actual origin | What to cite instead |
|---|---|---|---|
| "87% of data science projects never reach production" | **UNVERIFIED (no study exists)** | VentureBeat sponsored panel write-up (Jul 2019) echoing an uncited 2017 CIO Dive guest post | Gartner 48–54% (F12); 451 Research 46% PoC→prod discontinued (F15) |
| "85% of AI projects fail (Gartner)" | **Misquote** | Gartner 2018 *forecast*: 85% will "deliver erroneous outcomes due to bias… through 2022" | Same as above |
| "95% of AI pilots fail (MIT)" | **Exists, narrower** | MIT NANDA 2025 preliminary report: 5% of *organizations* had task-specific GenAI in production; "directionally accurate" per authors | Quote with the funnel (60→20→5) and caveats (F10) |
| "80%+ of AI projects fail (RAND)" | **Cited, not measured** | RAND 2024 borrows it ("by some estimates") from a Fortune vendor profile | RAND's measured root causes (F11) |
| Measured production rates | **Verified** | Gartner 53% (2019) → 54% (2022) → 48% (2024); 451: 39% of PoCs abandoned (2021), 46% killed PoC→prod (2024-25); Algorithmia 55% never deployed (2019); Cleanlab ~5% agents in production (2025) | Use these |

---

## Top 5 AgentML Studio opportunities (ranked by evidence strength × product fit)

1. **Ship an automatic "ML Test Score" computed from the ~90 deterministic gates.**
   Evidence: Breck et al.'s rubric is the industry-standard readiness test (F4) yet even Google teams implemented no single test at >80%; Tecton: only 9.5% have a full MLOps stack (F20); Cleanlab: <1 in 3 satisfied with observability/evaluation, 63% investing next year (F18). AgentML Studio uniquely owns a gate catalog that can emit a per-project score + paydown roadmap — no competitor productizes the rubric.

2. **Position the data layer as cascade-prevention, not "cleaning."**
   Evidence: Data Cascades — 92% prevalence, 45.3% multiple cascades, 2–3-year delayed manifestation "almost always in production" (F6–F7); Monte Carlo: 40% of time firefighting, 61 incidents/month, 13-hour detection cycles (F17); RAND: 30/50 interviewees cite data quality (F11); Anaconda: 37–45% of time on prep/cleaning, five years running (F16). Gates that fire *before* training collapse the detection cycle from hours/days to seconds.

3. **Attack the prototype→production gap with replayable training + harnesses as deployable evidence.**
   Evidence: Gartner: 48% reach production, 8-month prototype→production (F12); 451 Research: 46% of AI projects killed between PoC and production, discontinuation 17%→42% in a year (F15); Algorithmia 2021: 64% need a month+ to deploy one model, deployment getting slower despite budget (F14); Anaconda 2025: 57% report >1 month dev→production (F16). A pilot that ships with a passing gate report + one-command replay is a direct answer to the *documented* reason projects die at the handoff.

4. **Make drift monitoring and skew checks default-on, zero-config.**
   Evidence: Kästner et al. (peer-reviewed): <40% of production models monitored, most common bucket <20% (F19); Anaconda 2022: only 9% even list "model decay or data drift" as a roadblock — the blind spot (F16); Sculley: monitoring "critical for long-term system reliability" (F3); training-serving skew named in both foundational texts with teams "lacking support for detection" (F5, F24); AIID incidents at record highs (362 in 2025) (F22). Hash-verified splits make the train/serve comparison a first-class deterministic check.

5. **Sell auditability & reproducibility as the trust layer (and market with real numbers).**
   Evidence: Nature 2016: >70% failed to reproduce others' results, >50% their own (F27); Breck Infra-1 "Training is reproducible" (F29); the mismatch study: production events undebuggable without captured input data (F25); MIT NANDA: externally built tools deployed ~2× internal builds (F10); Gartner: only 9% AI-mature (F12). Meanwhile the famous 87%/85%/95% stats are folklore, misquotes, or preliminary (F8–F10) — an "evidence-based MLOps" brand that cites Gartner/RAND/451/CHI accurately is itself a differentiator with technical buyers.

---

## Sources (all URLs)

**Foundational papers**
1. Sculley et al. 2015 — https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html ; PDF: https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf
2. Breck et al., ML Test Score — https://static.googleusercontent.com/media/research.google.com/en/pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf ; https://ieeexplore.ieee.org/document/8258038
3. Zinkevich et al., Rules of ML — https://developers.google.com/machine-learning/guides/rules-of-ml
4. Sambasivan et al., Data Cascades (CHI 2021) — https://dl.acm.org/doi/10.1145/3411764.3445518 ; blog: https://research.google/blog/data-cascades-in-machine-learning/
5. Paleyes, Urma & Lawrence (ACM CSUR 2022) — https://arxiv.org/abs/2011.09926
6. Meta-summary of ML challenges — https://arxiv.org/pdf/2304.00078
7. ML mismatch study — https://arxiv.org/abs/2103.14101
8. Kästner et al. surveys — https://arxiv.org/pdf/2402.05333 ; https://arxiv.org/pdf/2406.04359
9. Monitoring practitioners survey 2025 — https://arxiv.org/html/2509.25195

**Failure-rate claims and their traces**
10. VentureBeat 2019 (87%) — https://venturebeat.com/business/why-do-87-of-data-science-projects-never-make-it-into-production/
11. Gartner 2018 85% claim-check — https://www.ai-first.company/evidence/claim-checks/gartner-85-percent-ai-projects-fail/
12. Gartner 2022 PR (54%) — https://www.gartner.com/en/newsroom/press-releases/2022-08-22-gartner-survey-reveals-80-percent-of-executives-think-automation-can-be-applied-to-any-business-decision
13. Gartner 2024 PR (48%, 8 months) — https://www.gartner.com/en/newsroom/press-releases/2024-05-07-gartner-survey-finds-generative-ai-is-now-the-most-frequently-deployed-ai-solution-in-organizations
14. MIT NANDA 2025 — https://fortune.com/2025/08/18/mit-report-95-percent-generative-ai-pilots-at-companies-failing-cfo/
15. RAND 2024 — https://www.rand.org/pubs/research_reports/RRA2680-1.html

**Industry surveys**
16. Algorithmia 2020 — https://cdn2.hubspot.net/hubfs/2631050/0284%20CDAO%20FS/Algorithmia_2020_State_of_Enterprise_ML.pdf
17. Algorithmia 2021 — https://www.readkong.com/page/2021-enterprise-trends-in-machine-learning-5790375
18. Anaconda SODS 2020-2025 — https://know.anaconda.com/rs/387-XNW-688/images/Anaconda-SODS-Report-2020-Final.pdf ; https://www.anaconda.com/wp-content/uploads/2025/12/ANA_2022SODSReport.pdf ; https://www.anaconda.com/wp-content/uploads/2025/10/Anaconda_2025-SODS_Final-1.pdf
19. Tecton State of Applied ML 2023 — https://resources.tecton.ai/hubfs/Tecton%20-%20The%20state%20of%20applied%20ML%202023.pdf
20. Run.ai State of AI Infrastructure 2023 — https://pages.run.ai/hubfs/PDFs/2023%20State%20of%20AI%20Infrastructure%20Survey.pdf
21. Monte Carlo/Wakefield 2022 — https://montecarlo.ai/blog-2022-data-quality-survey
22. Cleanlab AI Agents in Production 2025 — https://cleanlab.ai/ai-agents-in-production-2025/

**S&P Global / 451 Research**
23. Trends in Enterprise AI Adoption (2021) — https://www.451alliance.com/resources/special-reports/trends-in-enterprise-ai-adoption
24. 6 AI trends 2022 — https://www.spglobal.com/market-intelligence/en/news-insights/research/6-artificial-intelligence-trends-to-watch-in-2022
25. Verizon "AI at scale" (451 VoTE 2025 data) — https://www.verizon.com/business/resources/T1a0/reports/ai-at-scale-best-practices.pdf

**Incidents & reproducibility**
26. AI Incident Database — https://incidentdatabase.ai/ ; Stanford HAI AI Index 2026: https://hai.stanford.edu/assets/files/ai_index_report_2026_chapter_3_responsible_ai.pdf
27. Baker, Nature 2016 — https://www.nature.com/articles/533452a

**Notes and caveats:** Gartner's underlying research notes are paywalled (press-release figures only); the MIT NANDA PDF was examined via third-party copies and page-level analyses; vendor-sponsored survey numbers are flagged as such throughout; all citation counts retrieved 2026-12-11 and will drift.
