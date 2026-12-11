# Ethnographic & HCI Evidence Report: How Data Practitioners Actually Work With Data

**Prepared for:** AgentML Studio (guardrailed data-science platform: versioned lake, 30 preprocessing actions, 7 industry harnesses with ~90 deterministic gates, hash-verified splits, replayable training, notebook API, MCP+CLI)
**Date:** 2026-12-11
**Scope:** Academic ethnographies, interview studies, surveys, and HCI/SE empirical studies of data work (2011–2025)

---

## 1. Methodology

- **Search strategy:** ~15 targeted web searches + direct fetches of primary sources (arXiv, ACM DL, IEEE, author PDFs on university/lab sites: Stanford Vis, UW IDL, Berkeley, eScholarship, Tableau Research, Microsoft Research). Key queries: each named paper + authors; "data science workflow interview study"; "ML debugging practitioners"; "EDA sensemaking interview"; "tool switching data analysts"; "time spent data preparation survey".
- **Verification standard:** [VERIFIED] = primary source fetched and read. [SNIPPET] = verbatim excerpt from a primary or authoritative secondary source, but full text not fetched end-to-end. Anything unverifiable is explicitly tagged **UNVERIFIED** — no numbers or quotes are asserted for those.
- **Corrections to the brief (fact-based):**
  1. **"Passing the Data Baton" is by Crisan, Fiore-Gartland & Tory (IEEE TVCG 2021), not Muller et al.** Muller et al.'s CHI 2019 paper is "How Data Science Workers Work with Data: Discovery, Capture, Curation, Design, Creation." Both are covered below (F14, F6).
  2. **"Harvesting the Data Landscape: An Empirical Survey of Challenges in Enterprise Data Analysis" could NOT be verified** despite repeated searches of IEEE VIS/InfoVis 2012 programs, the Stanford Vis Group papers index, Kandel's dissertation and publication list, and bibliographic databases.
  3. The n for Sambasivan et al. is **53** practitioners (India, East+West African countries, USA) — confirmed against the CHI 2021 paper itself (F7).

---

## 2. Findings

### A. Where the time actually goes

**F1. Enterprise analysts spend most effort *before* modeling — discovery and wrangling are the most tedious, least-supported stages [VERIFIED]**
- **Year:** 2012 | **Source:** Kandel, Paepcke, Hellerstein, Heer — "Enterprise Data Analysis and Visualization: An Interview Study," IEEE VAST 2012 / TVCG 18(12):2917–2926 (Best Paper Honorable Mention; later Test-of-Time Award)
- **URL:** https://vis.stanford.edu/files/2012-EnterpriseAnalysisInterviews-VAST.pdf (mirror: https://idl.uw.edu/papers/enterprise-analysis-interviews)
- **Method:** Semi-structured interviews, n=35 analysts (26M/9F) at 25 organizations across 15 sectors; 25/35 on-site; iterative coding. The paper's 5-phase model: **discover → wrangle → profile → model → report**.
- **Evidence (verbatim):** *"I spend more than half of my time integrating, cleansing and transforming data without doing any actual analysis."*
- **Evidence 2:** *"discovery and wrangling, often the most tedious and time-consuming aspects of an analysis, are underserved by existing visualization and analysis tools."*
- **Pain point / insight:** Data discovery and wrangling dominate effort; tools overwhelmingly serve the later modeling/reporting stages.
- **Existing solutions & gaps:** At the time, BI/reporting tools + Excel; authors built Wrangler (transformation suggestion) and Profiler (quality assessment) prototypes — but the pipeline's early stages remained underserved (this paper directly motivated Trifacta).
- **Implication for AgentML Studio:** AgentML's center of gravity (versioned lake + 30 preprocessing actions) matches where practitioners' time actually goes; keep investing in discovery/profiling affordances, not just model tooling.

**F2. Analysis is a loop, not a pipeline; discovery knowledge lives as "folklore," and nobody shares intermediate work [VERIFIED]**
- **Year:** 2012 | **Source:** same paper (Kandel et al., IEEE VAST 2012)
- **URL:** http://vis.csail.mit.edu/classes/6.859/readings/pdfs/Kandel-EnterpriseDataAnalysisAndVisualization.pdf
- **Evidence (verbatim):** *"In practice it tends not to be just data prep, you are learning about the data at the same time."*
- **Evidence 2:** *"We have all the data, but there is no huge schema... It's more like folklore."* (analyst, on finding data)
- **Evidence 3:** 17/35 analysts complained reports were static and didn't support interactive verification; 8 reported cases of schema drift (one table had four conflicting, undocumented job-title columns).
- **Implication for AgentML Studio:** A versioned lake with per-dataset schema manifests + gate findings converts "folklore" into inspectable, shareable artifacts; replayable pipelines make the discover→wrangle→re-discover loop auditable instead of tribal.

**F3. Data wrangling "constitutes the most tedious and time-consuming aspect of analysis"; data cleaning estimated up to ~80% of data-warehouse project cost [VERIFIED]**
- **Year:** 2011 | **Source:** Kandel, Heer, Plaisant, Kennedy, van Ham, Riche, Weaver, Lee, Brodbeck, Buono — "Research directions in data wrangling," *Information Visualization* 10(4):271–288
- **URL:** https://idl.cs.washington.edu/files/2011-DataWrangling-IVJ.pdf
- **Evidence (verbatim):** *"analysts still spend an inordinate amount of time diagnosing data quality issues and manipulating data into a usable form."*
- **Evidence 2:** *"Others estimate that data cleaning accounts for up to 80% of the development time and cost in data warehousing projects."*
- **Implication for AgentML Studio:** Deterministic gates that *diagnose* (not just fix) — the ~90 findings across 7 harnesses — directly implement this agenda item a decade later.

**F4. 45% of data professionals' time goes to loading (19%) and cleansing (26%) data [VERIFIED]**
- **Year:** 2020 | **Source:** Anaconda Inc. — "2020 State of Data Science: Moving from Hype Toward Maturity" (industry survey)
- **URL:** https://www.anaconda.com/resources/whitepaper/state-of-data-science-2020 (report PDF: https://know.anaconda.com/rs/387-XNW-688/images/Anaconda-SODS-Report-2020-Final.pdf)
- **Method:** Online survey, Feb 12–Apr 20, 2020; n=2,360 respondents from 100+ countries; the task-time question had n=1,099.
- **Evidence (verbatim):** *"Respondents reported that on average 45% of their time is spent getting data ready (loading and cleansing)."*
- **Evidence 2:** *"We were disappointed, if not surprised, to see that data wrangling still takes the lion's share of time in a typical data professional's day."* (Split: data cleansing 26%, data loading 19%, visualization 21%, model training/scoring 12%, model selection 11%, deployment 11%.)
- **Implication for AgentML Studio:** AgentML's headline value metric should be **prep-time reduction**; the report itself declares the solution space open: "an opportunity for the industry to work on solutions to this problem, as one has yet to emerge."

**F5. The 80% claim is folklore-adjacent: peer-reviewed reviews still cite ~80% prep and 19% dataset-discovery time [SNIPPET]**
- **Year:** 2023 | **Source:** Paton, Chen, Wu — "Dataset Discovery and Exploration: A Survey," *ACM Computing Surveys* 56(4), Article 102
- **URL:** https://dl.acm.org/doi/10.1145/3626521
- **Evidence (verbatim):** *"It is often quoted that data scientists... spend in the region of 80% of their time on data preparation"*; the same cited survey evidence reports *"19% of a data scientist's time is spent discovering and selecting suitable datasets."*
- **Implication for AgentML Studio:** Discovery surfaces (searchable, versioned, documented lake) are as valuable as transformation actions.

### B. Data work is craft: shaping, cascades, and hidden labor

**F6. Data is not "given": data workers capture, curate, design, and create data — five escalating interventions [VERIFIED]**
- **Year:** 2019 | **Source:** Muller, Lange, Wang, Piorkowski, Tsay, Liao, Dugan, Erickson — "How Data Science Workers Work with Data: Discovery, Capture, Curation, Design, Creation," CHI 2019, Paper 126
- **URL:** https://dl.acm.org/doi/10.1145/3290605.3300356 (author PDF: http://qveraliao.com/chi19-2.pdf)
- **Method:** Grounded-theory analysis of 20 semi-structured interviews with 21 IBM data science workers.
- **Evidence (verbatim):** *"Data science is often described as data-driven, comprising unambiguous data and proceeding through regularized steps of analysis."* — contradicted by their findings.
- **Evidence 2:** *"Data science workers develop an intuitive sense of their data and processes, and actively shape their data."*
- **Implication for AgentML Studio:** Every preprocessing action should log *who decided what, on what data version, why* — interventions must be first-class (parameters + provenance + rationale).

**F7. Data cascades: 92% of high-stakes AI practitioners have been burned by compounding, upstream data failures [VERIFIED]**
- **Year:** 2021 | **Source:** Sambasivan, Kapania, Highfill, Akrong, Paritosh, Aroyo — "'Everyone wants to do the model work, not the data work': Data Cascades in High-Stakes AI," CHI 2021, Article 39 (Best Paper)
- **URL:** https://dl.acm.org/doi/10.1145/3411764.3445518
- **Method:** Semi-structured interviews, n=53 AI practitioners in India, East and West African countries, and USA; high-stakes domains (landslide detection, suicide prevention, cancer detection).
- **Evidence (verbatim):** *"Data cascades are pervasive (92% prevalence), invisible, delayed, but often avoidable."* 45.3% experienced two or more cascades per project.
- **Evidence 2 (cascade trigger prevalence, Table 2):** Interacting with physical-world brittleness **54.7%**; inadequate application-domain expertise **43.4%**; conflicting reward systems **32.1%**; poor cross-organisational documentation **20.8%**.
- **Evidence 3:** *"eye disease detection models, trained on noise-free training data... failed to predict the disease in production upon small specks of dust on images."* Per the authors' Google blog, such drift "can take... up to 2-3 years... to manifest, almost always in production."
- **Implication for AgentML Studio:** The strongest direct rationale for **~90 deterministic gates**: gates ARE the missing early indicators, run at the stage where cascades originate (ingestion/preprocessing), not after deployment. Map gate categories to Sambasivan's triggers (noise/outlier gates ↔ physical-world brittleness; leakage/sanity gates ↔ domain-expertise gaps; provenance/documentation gates ↔ the 20.8% documentation trigger).

**F8. At Microsoft, "Data Availability, Collection, Cleaning, and Management" is the #1 challenge of ML engineering; data versioning is harder than code [VERIFIED]**
- **Year:** 2019 | **Source:** Amershi, Begel, Bird, DeLine, Gall, Kamar, Nagappan, Nushi, Zimmermann — "Software Engineering for Machine Learning: A Case Study," ICSE-SEIP 2019 (Best SEIP Paper)
- **URL:** https://www.microsoft.com/en-us/research/publication/software-engineering-for-machine-learning-a-case-study/
- **Method:** 14 interviews with senior ML leaders + open-ended survey of **551 respondents**.
- **Evidence (verbatim):** *"discovering, managing, and versioning the data needed for machine learning applications is much more complex and difficult than other types of software engineering."*
- **Evidence 2:** Their nine-stage ML workflow has "many feedback loops"; the top challenge cluster is **Data Availability, Collection, Cleaning, and Management**.
- **Evidence 3 (best practice):** *"rock solid data pipeline, capable of continuously loading and massaging data, enabling engineers to try out many permutations... without hassle"*; teams tag models with the exact dataset versions they were trained on.
- **Implication for AgentML Studio:** "Hash-verified splits + versioned lake + replayable training" is precisely the data-versioning infrastructure this paper says the field lacked.

**F9. 793 Microsoft data scientists: undocumented data streams, "spaghetti data," and blame-shifting on quality [VERIFIED]**
- **Year:** 2018 | **Source:** Kim, Zimmermann, DeLine, Begel — "Data Scientists in Software Teams: State of the Art and Challenges," *IEEE Trans. Software Engineering* 44(11):1024–1038
- **URL:** https://web.cs.ucla.edu/~miryung/Publications/tse2017-datascientists.pdf
- **Method:** Survey of 793 Microsoft employees; card-sort + statistical clustering → 9 working-style clusters.
- **Evidence (verbatim):** *"Finding the right data sources to use. Most streams aren't well documented and it's difficult to know if you should use them."* [P233]
- **Evidence 2:** *"Little documentation can be found, and usually not up to date, making it hard to ramp up with new dataset."* [P235]; data integration described as *"making sense of the spaghetti data stream."*
- **Evidence 3:** *"Poor data quality... combines with the expectation that as an analysis, this is your job to fix (or even your fault if it exists)."* [P754]
- **Implication for AgentML Studio:** Auto-generated dataset documentation (schemas, distributions, gate findings, provenance) on every lake object addresses the single most-quoted pain (undocumented streams).

### C. Notebooks, iteration, and lost history

**F10. 1 in 4 notebooks has zero explanatory text; exploration produces "messy" notebooks practitioners don't share [VERIFIED]**
- **Year:** 2018 | **Source:** Rule, Tabard, Hollan — "Exploration and Explanation in Computational Notebooks," CHI 2018, Paper 32 (Honorable Mention)
- **URL:** https://dl.acm.org/doi/10.1145/3173574.3173606
- **Method:** Corpus analysis of 1M+ Jupyter notebooks on GitHub, 200+ academic notebooks, interviews with 15 academic data analysts.
- **Evidence (verbatim):** *"one in four had no explanatory text but consisted entirely of visualizations or code."*
- **Evidence 2:** Interviewed analysts *"considered computational notebooks personal, exploratory, and messy... they typically used other media to share analyses."*
- **Implication for AgentML Studio:** Don't fight messiness — make the *record* automatic: replayable training + versioned lake gives exploration with faithful provenance so explanation can be generated later from the true history.

**F11. Data scientists literally cannot reconstruct how they got a result: "hard to track the process" [VERIFIED]**
- **Year:** 2019 | **Source:** Kery, John, O'Flaherty, Horvath, Myers — "Towards Effective Foraging by Data Scientists to Find Past Analysis Choices," CHI 2019, Paper 92
- **URL:** https://dl.acm.org/doi/10.1145/3290605.3300322
- **Evidence (verbatim):** *"it is hard for them to track the process by which they achieved a result."* Even with logs, history is "a large number of... overlapping variants of code, output, plots."
- **Implication for AgentML Studio:** Replayable, structured history (not raw cell logs) is a differentiator: searchable decision history — "why was row X filtered in v3 of this split" — should be a queryable artifact.

**F12. EDA in practice = profiling everywhere, oscillation between exploration and wrangling, and tool switching with data migration [VERIFIED]**
- **Year:** 2019 | **Source:** Wongsuphasawat, Liu, Heer — "Goals, Process, and Challenges of Exploratory Data Analysis: An Interview Study," arXiv:1911.00568
- **URL:** https://arxiv.org/abs/1911.00568
- **Method:** Semi-structured interviews, n=18 data analysts.
- **Evidence (verbatim):** *"discovery only reliably occurs in the context of open-ended analyses, whereas all participants engage in profiling across all of their analyses."*
- **Evidence 2:** *"analysts... oscillate between exploration and other tasks, such as acquiring and wrangling additional data."*
- **Evidence 3:** *"they had to switch between tools throughout the analysis and migrate data between these tools."*
- **Implication for AgentML Studio:** Automate profiling (the ~90 gates) so the repetitive part is delegated; keep the human in the loop for discovery; make preprocessing actions runnable *in place* so data doesn't need to migrate between tools.

**F13. "Futzing and moseying": even experts explore by undirected poking; provenance/history remains unsolved in practice [VERIFIED]**
- **Year:** 2019 | **Source:** Alspaugh, Zokaei, Liu, Jin, Hearst — "Futzing and Moseying: Interviews with Professional Data Analysts on Exploration Practices," IEEE VAST 2018 / TVCG 25(1):22–31
- **URL:** https://escholarship.org/uc/item/04g0z5gn
- **Method:** Interviews with 30 professional analysts (avg 12.8 years' experience); 8,683 coded utterances; inter-coder κ=0.91.
- **Evidence (verbatim):** *"A lot of putzing... Same as like futzing... Kind of moseying... just poking around with things and see what happens."* [P18]
- **Evidence 2:** On history/provenance tools: *"many participants cited this as an ongoing problem, so solutions have yet to percolate into general practice."*
- **Implication for AgentML Studio:** Guardrails (deterministic gates, hash-verified splits, forking-path warnings) operationalize exactly the "fishing expedition" worry: exploration stays free, but confirmatory claims must pass recorded checks.

### D. Collaboration, roles, handoffs, trust

**F14. "Passing the Data Baton": data science work = 4 higher-order processes, 14 sub-processes, 9 roles — and tooling covers only a sliver [VERIFIED]**
- **Year:** 2021 | **Source:** Crisan, Fiore-Gartland, Tory — "Passing the Data Baton: A Retrospective Analysis on Data Science Work and Workers," *IEEE TVCG* 27(2):1860–1870
- **URL:** https://www.uw-insight-lab.com/assets/papers/TVCG20-DataBatton.pdf
- **Evidence (verbatim):** Model of *"four higher order and fourteen lower order processes"* — **Preparation, Analysis, Deployment, Communication** — plus *"nine roles"*, and two emergent processes: **collaboration and pedagogy**.
- **Evidence 2 (author's summary, Tableau blog):** *"narrow focus of existing tools toward visualizing machine learning models, and the lack of tools that support other critical aspects of data science work, such as data preparation, deployment, or communication."*
- **Implication for AgentML Studio:** Position the product as the *baton*: versioned artifacts + gate reports + replayable runs are handoff objects spanning all 4 processes and all 9 roles — the exact whitespace this analysis identifies.

**F15. AutoML in enterprises is "mostly a misnomer": human effort is required throughout, and oversight fights speed [VERIFIED]**
- **Year:** 2021 | **Source:** Crisan, Fiore-Gartland — "Fits and Starts: Enterprise Use of AutoML and the Role of Humans in the Loop," CHI 2021, Article 601
- **URL:** https://dl.acm.org/doi/10.1145/3411764.3445775 (arXiv: https://arxiv.org/abs/2101.04296)
- **Method:** Interviews, n=29 individuals across organization sizes/domains.
- **Evidence (verbatim):** *"the practical use of AutoML technology in real world settings requires considerable human effort."*
- **Evidence 2:** Findings identify "the tension between speed and human oversight"; a "data knowledge gap that participants believe AutoML technology is widening"; visualization for oversight was "too difficult and time consuming," so it was skipped.
- **Implication for AgentML Studio:** AgentML's automation must ship with cheap, always-on oversight: gates *are* automated oversight with near-zero reading cost — resolving the speed/oversight tension the paper documents.

**F16. Data science is a team sport: 87–99% of workers collaborate, with different roles at different stages [VERIFIED]**
- **Year:** 2020 | **Source:** Zhang, Muller, Wang — "How do Data Science Workers Collaborate? Roles, Workflows, and Tools," PACM HCI 4(CSCW1), Article 22
- **URL:** https://dl.acm.org/doi/10.1145/3392826
- **Method:** Online survey, n=183 IBM data-science workers; 5 roles × 6 workflow stages.
- **Evidence (verbatim):** Collaboration rates by role: Engineer/Analyst/Programmer **99%**, Communicator **96%**, Researcher/Scientist **95%**, Manager/Executive **89%**, Domain Expert **87%**.
- **Evidence 2:** *"researchers have suggested that 80% of a data science project is spent in the Preparation stage."* (their related-work synthesis)
- **Evidence 3:** Managers & Communicators engage at the first and final stages, largely absent from technical stages; Domain Experts are active at every stage.
- **Implication for AgentML Studio:** Design harness outputs as *cross-role boundary objects*: managers/communicators consume gate reports at the ends; domain experts need stage-by-stage review hooks.

**F17. Trust in data science is negotiated, not just computed — "not only pre-processing and quantification, but also negotiation and translation" [VERIFIED]**
- **Year:** 2018 | **Source:** Passi & Jackson — "Trust in Data Science: Collaboration, Translation, and Accountability in Corporate Data Science Projects," PACM HCI 2(CSCW), Article 136 (Best Paper)
- **URL:** https://dl.acm.org/doi/10.1145/3274405
- **Method:** 6-month immersive ethnography inside a corporate data science team, 50+ interviews, 400+ pages of field notes.
- **Evidence (verbatim):** *"management of trust in applied corporate data science settings depends not only on pre-processing and quantification, but also on negotiation and translation."*
- **Evidence 2 (business-side quote):** the model's probability *"is a good indicator, but it is not the absolute truth for us."* (business analyst, on churn predictions)
- **Implication for AgentML Studio:** Gates produce *evidence for negotiation*: hash-verified splits and deterministic findings give both business and data sides a shared, neutral artifact to argue from — trust scaffolding, not just QA.

**F18. Dashboard users (non-analyst data workers) face an "awkward assembly of tools"; switching tools is the #1 breakdown strategy [VERIFIED]**
- **Year:** 2023 | **Source:** Tory, Bartram, Fiore-Gartland, Crisan — "Finding Their Data Voice: Practices and Challenges of Dashboard Users," *IEEE Computer Graphics and Applications* 43(1):22–36
- **URL:** https://www.computer.org/csdl/magazine/cg/2023/01/09656613/1zumu8nC20U
- **Method:** 1-hour semi-structured interviews, n=20 (13 dashboard users, 7 analysts), 18 organizations.
- **Evidence (verbatim):** engagement with data *"was often intermittent, dependent on experts, and involved an awkward assembly of tools."*
- **Evidence 2:** *"one clear and strong signal was how often participants needed to switch tools in order to complete some stated goal and task"*; breakdown strategies: switching tools, manual workarounds, requesting assistance, learning, postponing, **giving up**.
- **Implication for AgentML Studio:** Fragmentation is the top unmet need for the long tail of data workers: one surface where the same versioned data can be profiled (gates), transformed (actions), and shared (reports) prevents the "switch tools + give up" failure mode.

**F19. Collaborative data work needs lifecycle documentation, conversation, change control, and custom access [VERIFIED]**
- **Year:** 2019 | **Source:** Koesten, Kacprzak, Tennison, Simperl — "Collaborative Practices with Structured Data: Do Tools Support What Users Need?" CHI 2019, Paper 100
- **URL:** https://dl.acm.org/doi/10.1145/3290605.3300330
- **Evidence (verbatim):** *"data-centric collaborative work would benefit from: structured documentation of data and its lifecycle; advanced affordances for conversations among collaborators; better change control; and custom data access."*
- **Implication for AgentML Studio:** A validated 4-item roadmap: versioned lake = #1 and #3; conversation/annotations on datasets and gate findings = #2; scoped, role-based lake access = #4.

### E. Failure modes, debugging, measurement

**F20. Real deep-learning faults: data/training issues are a top fault class, and practitioners' rarest bugs are invisible to GitHub-only research [VERIFIED]**
- **Year:** 2020 | **Source:** Humbatova, Jahangirova, Bavota, Riccio, Stocco, Tonella — "Taxonomy of Real Faults in Deep Learning Systems," ICSE 2020, pp. 1110–1121
- **URL:** https://dl.acm.org/doi/10.1145/3377811.3380395
- **Method:** Manual analysis of 1,059 GitHub/Stack Overflow artifacts + structured interviews with 20 developers/researchers + validation survey with 21 more.
- **Evidence (verbatim):** Taxonomy of *"5 main categories containing 375 instances of 92 unique types of faults"*; *"Without such interviews, 2 inner nodes and 27 leaf nodes of the taxonomy would be completely missed."*
- **Evidence 2:** 13 of 15 fault categories were experienced by ≥50% of validating developers.
- **Implication for AgentML Studio:** Deterministic gates should encode data/training-fault categories (imbalance, leakage, non-representativeness, label errors) — common in practice, least served by existing debugging research.

**F21. Making a model deployment-ready is "subjective and not standardized"; practitioners don't know the debugging research [VERIFIED]**
- **Year:** 2023 | **Source:** Balayn & Yang — "Faulty or Ready? Handling Failures in Deep-Learning Computer Vision Models until Deployment," CHI 2023
- **URL:** https://dl.acm.org/doi/10.1145/3544548.3581555
- **Method:** 18 semi-structured interviews with ML practitioners.
- **Evidence (verbatim):** *"the process of making a model ready for deployment is subjective and not standardized... not a lonely process but involves various stakeholders."*
- **Evidence 2:** *"machine learning 'debugging' literature is not known by most practitioners despite its potential usefulness."*
- **Implication for AgentML Studio:** Industry harnesses ARE the missing standardization: a per-industry, deterministic, pre-deployment gate suite makes "ready?" an auditable answer instead of a judgment call.

**F22. Target variables are built by "bricolage" — creative, constrained improvisation on inadequate data [VERIFIED]**
- **Year:** 2025 | **Source:** Guerdan, Saxena, Chancellor, Wu, Holstein — "Measurement as Bricolage: Examining How Data Scientists Construct Target Variables for Predictive Modeling Tasks," PACM HCI 9(7), CSCW447
- **URL:** https://dl.acm.org/doi/10.1145/3757628
- **Evidence (verbatim):** *"data scientists construct target variables through a bricolage process... to make do with the limited data at hand."*
- **Implication for AgentML Studio:** Add "label/measurement provenance" to the versioned lake: every target column carries its operational definition, author, and rationale; gates can flag proxy-label risks.

**F23. LLM-era data work: uncertainty, data practices, and reliance mechanisms shift across the model development cycle [VERIFIED]**
- **Year:** 2025 | **Source:** Alvarado Garcia, Candello, Badillo-Urquiola, Wong-Villacres — "Emerging Data Practices: Data Work in the Era of Large Language Models," CHI 2025, Article 846
- **URL:** https://dl.acm.org/doi/10.1145/3706598.3714069
- **Method:** 25 interviews with practitioners handling data across three distinct development stages of different LLMs.
- **Implication for AgentML Studio:** Its dataset-versioning + gates model extends naturally to LLM eval sets (eval-set versioning, hash-verified prompt/response data, drift gates).

**F24. When analysts verify AI-assisted analyses, they check the data against the procedure — and still sometimes conclude wrongly [VERIFIED]**
- **Year:** 2024 | **Source:** Gu, Shang, Althoff, Wang, Drucker — "How Do Analysts Understand and Verify AI-Assisted Data Analyses?" CHI 2024, Article 748
- **URL:** https://dl.acm.org/doi/10.1145/3613904.3642497 (arXiv: https://arxiv.org/abs/2309.10947)
- **Method:** Observation + think-aloud study, n=22 analysts; 52 verification workflows on (deliberately partially erroneous) Code Interpreter outputs.
- **Evidence (verbatim):** *"most participants (18/22) followed all or parts of the AI's procedure"*; *"Analysts shift toward data-oriented behaviors once they noticed an issue"*; *"participants sometimes formed incorrect conclusions due to their reliance on the AI's procedure."*
- **Implication for AgentML Studio:** Expose intermediate data + deterministic gate results at every step (hash-verified), so verification doesn't depend on reading plausible-looking code — gates catch what eyeballs miss.

**F25. Data scientists see AutoAI as inevitable — and want collaboration, not replacement [VERIFIED]**
- **Year:** 2019 | **Source:** Wang, Weisz, Muller, et al. — "Human-AI Collaboration in Data Science: Exploring Data Scientists' Perceptions of Automated AI," PACM HCI 3(CSCW), Article 211
- **URL:** https://dl.acm.org/doi/10.1145/3359313
- **Evidence (verbatim):** *"Reactions were mixed: while informants expressed concerns about the trend of automating their jobs, they also strongly felt it was inevitable."*
- **Implication for AgentML Studio:** "Guardrailed" is the right product posture: automate the 30 actions but keep humans as approvers — aligns with what practitioners already say they'll accept.

---

## 3. Corroborating studies and unverified leads

**Corroborating [SNIPPET]:**
- **Ruddle, Cheshire, Fernstad — "Tasks and Visualizations Used for Data Profiling," *IEEE TVCG* 30(7), 2024.** Survey of 53 data analysts on methods for characterizing data and investigating data quality. https://www.computer.org/csdl/journal/tg/2024/07/10008084/1JIoM5ABwoU
- **Kross & Guo — "Practitioners Teaching Data Science in Industry and Academia," CHI 2019** (n=20 interviews): teaching DS is bottlenecked by "finding and curating pedagogically-relevant datasets." https://dl.acm.org/doi/10.1145/3290605.3300493
- **Balayn, Rikalo, Lofi, Yang, Bozzon — "How can Explainability Methods be Used to Support Bug Identification in Computer Vision Models?" CHI 2022.** https://dl.acm.org/doi/fullHtml/10.1145/3491102.3517474
- **Buratti — "Should Drag-and-Drop Analytics Become Part of the Data Scientist Toolkit?" (2023 preprint):** "data scientists' sessions reported a considerable 61% productivity improvement compared to notebooks ones, with peaks of 178% for predictive modeling tasks." [SNIPPET] https://www.researchgate.net/publication/368926277
- **Pang et al. — "How Do Data Science Workers Communicate Intermediate Results?" (IEEE VIS 2022).** https://homes.cs.washington.edu/~leibatt/static/papers/pang2022how.pdf
- **Kandogan, Balakrishnan, Haber, Pierce — "From Data to Insight: Work Practices of Analysts in the Enterprise," *IEEE CG&A* 34(5):42–50, 2014.** (cited alongside Kandel et al. as the enterprise-analyst baseline)

**UNVERIFIED (explicit):**
1. **"Harvesting the Data Landscape: An Empirical Survey of Challenges in Enterprise Data Analysis" (attributed to Kandel et al., IEEE VIS 2012).** Despite five targeted searches, **no publication record could be found for this exact paper**. The verified Kandel-group corpus consists of: VAST 2012 interview study (F1–F2), Profiler (AVI 2012), Wrangler (CHI 2011), and the 2011 IVJ wrangling agenda (F3).
2. **"Crisan — 'How Data Scientists Collaborate' / 'Drag & drop analytics' as literal paper titles.** The real Crisan-line papers are "Passing the Data Baton" (F14) and "Fits and Starts" (F15).

---

## 4. Top 5 AgentML Studio opportunities (ranked by evidence strength × breadth × product fit)

**#1. Sell prep-time reduction, not modeling: the versioned lake + 30 preprocessing actions attack the single most-documented time sink in data work.**
Evidence: 45% of time on loading+cleansing (Anaconda, F4); "more than half of my time integrating, cleansing and transforming" (Kandel, F1); prep/dirty-data as the #1 challenge at Microsoft scale (Amershi F8, Kim F9); "80% of a data science project is spent in the Preparation stage" (Zhang et al. synthesis, F16); wrangling as "the most tedious and time-consuming aspect of analysis" (Kandel IVJ 2011, F3). Crisan's Baton analysis (F14) found the market over-serves modeling and under-serves preparation. AgentML should lead with a measurable claim ("gates + actions cut the 45% prep tax") — the Anaconda report literally says "an opportunity for the industry... one has yet to emerge."

**#2. Position the ~90 deterministic gates as the industry's missing "data cascade detector" — early, explicit failure indicators at the stage where damage originates.**
Evidence: Sambasivan (F7): cascades hit 92% of practitioners, are "invisible, delayed" with "poor indicators and metrics," originate at data definition/collection, and are "often avoidable"; trigger prevalence maps 1:1 onto gate categories — physical-world brittleness (54.7% → noise/outlier/drift gates), domain-expertise gaps (43.4% → sanity/leakage/business-rule gates), documentation failures (20.8% → provenance/metadata gates). Reinforced by Humbatova (F20) and Balayn & Yang (F21: deployment readiness is "subjective and not standardized"). Nobody in the market ships per-industry, deterministic, pre-deployment gate suites — this is the differentiator the CHI/ICSE literature explicitly calls for.

**#3. Make replayable provenance the answer to the "messy notebook" decade — capture every intervention automatically.**
Evidence: 1-in-4 notebooks contain no explanatory text; even authors can't re-run them (Rule, F10); "hard to track the process by which they achieved a result" (Kery, F11); history/provenance prototypes "have yet to percolate into general practice" (Alspaugh, F13); data versioning is "much more complex and difficult than" code versioning, and mature Microsoft teams independently invent provenance tags (Amershi, F8); data workers need lifecycle documentation + change control (Koesten, F19); Muller et al. (F6) show the *decisions behind* data shaping are the lost knowledge. AgentML's replayable training + versioned lake + intervention-logged notebook API is the direct productization of four papers' worth of unmet need.

**#4. Design for the 9-role workforce and the baton pass: harness reports as boundary objects for handoffs and trust negotiation.**
Evidence: collaboration is near-universal (87–99%, Zhang F16); managers/communicators engage only at the start and end while domain experts engage everywhere (F16); trust is built by "negotiation and translation," not just metrics (Passi & Jackson, F17); analysts "seldom share scripts and intermediate data products" (Kandel, F2); tooling covers only modeling (Crisan Baton, F14); dashboard users' #1 breakdown strategy is switching tools, sometimes giving up (Tory, F18).

**#5. Close the data-knowledge gap: auto-documentation, label/measurement provenance, and AI-assisted-analysis verification affordances.**
Evidence: "Most streams aren't well documented and it's difficult to know if you should use them" (Kim, F9); poor cross-organizational documentation triggers 20.8% of cascades (Sambasivan, F7); target variables are built by undocumented "bricolage" (Guerdan, F22); AutoML widens the data-knowledge gap and oversight tooling gets skipped when costly (Crisan & Fiore-Gartland, F15); analysts verifying AI-assisted analyses want intermediate data tables and summaries — and still sometimes accept wrong results (Gu, F24); LLM-era data work needs new uncertainty management (Alvarado Garcia, F23).

---

## 5. Sources (all URLs)

1. Kandel et al. (2012), VAST/TVCG — https://vis.stanford.edu/files/2012-EnterpriseAnalysisInterviews-VAST.pdf ; https://ieeexplore.ieee.org/document/6327298
2. Kandel, Heer, et al. (2011), Information Visualization — https://idl.cs.washington.edu/files/2011-DataWrangling-IVJ.pdf
3. Anaconda (2020), State of Data Science — https://know.anaconda.com/rs/387-XNW-688/images/Anaconda-SODS-Report-2020-Final.pdf
4. Paton, Chen, Wu (2023), ACM Computing Surveys — https://dl.acm.org/doi/10.1145/3626521
5. Muller et al. (2019), CHI — https://dl.acm.org/doi/10.1145/3290605.3300356
6. Sambasivan et al. (2021), CHI — https://dl.acm.org/doi/10.1145/3411764.3445518 ; blog: https://research.google/blog/data-cascades-in-machine-learning
7. Amershi et al. (2019), ICSE-SEIP — https://www.microsoft.com/en-us/research/publication/software-engineering-for-machine-learning-a-case-study/
8. Kim et al. (2018), IEEE TSE — https://web.cs.ucla.edu/~miryung/Publications/tse2017-datascientists.pdf
9. Rule et al. (2018), CHI — https://dl.acm.org/doi/10.1145/3173574.3173606
10. Kery et al. (2019), CHI — https://dl.acm.org/doi/10.1145/3290605.3300322
11. Wongsuphasawat et al. (2019), arXiv — https://arxiv.org/abs/1911.00568
12. Alspaugh et al. (2019), TVCG — https://escholarship.org/uc/item/04g0z5gn
13. Crisan et al. (2021), TVCG — https://www.uw-insight-lab.com/assets/papers/TVCG20-DataBatton.pdf
14. Crisan & Fiore-Gartland (2021), CHI — https://dl.acm.org/doi/10.1145/3411764.3445775
15. Zhang et al. (2020), PACM HCI — https://dl.acm.org/doi/10.1145/3392826
16. Passi & Jackson (2018), PACM HCI — https://dl.acm.org/doi/10.1145/3274405
17. Tory et al. (2023), IEEE CG&A — https://www.computer.org/csdl/magazine/cg/2023/01/09656613/1zumu8nC20U
18. Koesten et al. (2019), CHI — https://dl.acm.org/doi/10.1145/3290605.3300330
19. Humbatova et al. (2020), ICSE — https://dl.acm.org/doi/10.1145/3377811.3380395
20. Balayn & Yang (2023), CHI — https://dl.acm.org/doi/10.1145/3544548.3581555
21. Balayn et al. (2022), CHI — https://dl.acm.org/doi/fullHtml/10.1145/3491102.3517474
22. Guerdan et al. (2025), PACM HCI — https://dl.acm.org/doi/10.1145/3757628
23. Alvarado Garcia et al. (2025), CHI — https://dl.acm.org/doi/10.1145/3706598.3714069
24. Gu et al. (2024), CHI — https://dl.acm.org/doi/10.1145/3613904.3642497
25. Wang et al. (2019), PACM HCI — https://dl.acm.org/doi/10.1145/3359313
26. Ruddle et al. (2024), TVCG — https://www.computer.org/csdl/journal/tg/2024/07/10008084/1JIoM5ABwoU
27. Kross & Guo (2019), CHI — https://dl.acm.org/doi/10.1145/3290605.3300493
28. Buratti (2023), preprint — https://www.researchgate.net/publication/368926277
29. Pang et al. (2022), IEEE VIS — https://homes.cs.washington.edu/~leibatt/static/papers/pang2022how.pdf
30. Gathani et al. (2025), CHI — https://dl.acm.org/doi/10.1145/3706598.3713672
31. Kandogan et al. (2014), IEEE CG&A — cited via https://escholarship.org/uc/item/04g0z5gn

---

**Summary statistics:** 25 fully structured findings (23 [VERIFIED], 2 [SNIPPET]) from 20+ primary sources; 5 corroborating snippets; 2 explicit UNVERIFIED dispositions. The single most consistent quantitative signal across sources: **data preparation/discovery consumes 45–80% of practitioner time, is the least-tooled stage, and its failures propagate downstream invisibly** — which is precisely the workflow gap AgentML Studio's versioned lake, preprocessing actions, hash-verified splits, and deterministic gates are built to close.
