# Reddit r/datascience — Recurring Day-to-Day Data Pain Points
**Research report for AgentML Studio | Field research on how data scientists actually spend their day | Compiled 2026-12-11**

---

## 1. Methodology

### 1.1 Search queries run (19 websearch queries)
1. `site:reddit.com/r/datascience "80% of my time" data cleaning`
2. `site:reddit.com/r/datascience how much time cleaning data`
3. `site:reddit.com/r/datascience "worst part" data scientist job`
4. `site:reddit.com/r/datascience stakeholders data requests`
5. `site:reddit.com/r/datascience "data cleaning" boring reality job`
6. `site:reddit.com/r/datascience excel spreadsheets from stakeholders`
7. `site:reddit.com/r/datascience "actually do" day to day data scientist`
8. `site:reddit.com/r/datascience pandas pain points frustrating`
9. `site:reddit.com/r/datascience data quality issues complaints dirty data work`
10. `site:reddit.com/r/datascience model never deployed production frustration`
11. `site:reddit.com/r/datascience "dashboards" nobody uses maintenance treadmill`
12. `site:reddit.com/r/datascience defining metrics stakeholders "success metric" ambiguity`
13. `site:reddit.com/r/datascience waiting for data access IT permissions weeks`
14. `site:reddit.com/r/datascience upstream pipeline broke schema change dashboard wrong numbers`
15. `site:reddit.com/r/datascience reproducibility notebooks version control pain experiments`
16. `site:reddit.com/r/datascience data leakage target leakage train test split caught mistake`
17. `site:reddit.com/r/datascience model drift monitoring production after deployment who checks`
18. `site:reddit.com/r/datascience spend more time powerpoint slides than modeling stakeholder`
19. `site:reddit.com/r/datascience stakeholders send excel files email monthly data intake manually`

### 1.2 Fetch attempts and fallbacks
- **Direct fetch of reddit.com threads: BLOCKED** (403 / "You've been blocked by network security"). Tried: `www.reddit.com/...` (403), `old.reddit.com/...` (returns empty shell), `www.reddit.com/....json` (403), Redlib mirror `redlib.perennialte.ch` (403), proxy `r.jina.ai` (blocked upstream).
- **Working fallback #1 — PullPush Reddit archive API** (`api.pullpush.io`, Pushshift successor): returned full comment bodies, authors, timestamps, and submission metadata (scores, comment counts, selftext) for ~20 thread IDs. This is archived *actual thread content*, so findings sourced this way are tagged **[VERIFIED]**.
- **Working fallback #2 — HN Algolia API** (`hn.algolia.com`): full comment text + dates for Hacker News secondary sources, tagged **[VERIFIED]**.
- **Search-engine renders**: the websearch tool returned substantial page renders (titles, selftext, comments) for many threads. Content seen only this way (thread itself not fetched via archive) is tagged **[SNIPPET]**.

### 1.3 Verification tags
- **[VERIFIED]** = thread/comment content read via PullPush archive API or HN Algolia API by this agent. Scores/comment counts are archive snapshots and may differ slightly from live Reddit.
- **[SNIPPET]** = verbatim content visible only in search-result renders; the thread itself could not be fetched directly. Quotes are reproduced exactly as rendered by the search engine.
- All quotes are ≤25 words, verbatim, with ellipses only for trimming. Nothing is invented; where upvotes/scores were not captured, this is stated.

---

## 2. Findings (35 findings, grouped in 11 recurring themes)

---

### THEME A — Cleaning & prep drudgery: the "80%" problem (highest-frequency theme, 2016→2026)

**F1. [VERIFIED] Management doesn't believe cleaning is the job**
- **YEAR:** 2021 | **SOURCE:** r/datascience — *"How to explain to Management that Data Cleaning is a really important part of my job"* | 341 upvotes, 73 comments (archive snapshot)
- **URL:** https://www.reddit.com/r/datascience/comments/ngls7t/how_to_explain_to_management_that_data_cleaning/
- **EVIDENCE (OP u/MAXnRUSSEL):** "the dataset that I am using has all been entered manually by multiple different people... many people have formatted their inputs drastically differently"
- **EVIDENCE (u/BullCityPicker, 10 pts):** "80% is an average... I'm including time to hunt the data down... or beg SME's to explain how to interpret it."
- **PAIN POINT:** 100+ manual data-entry people created 250k-record dirty datasets per language; junior DS spends weeks cleaning while managers are "surprised" cleaning takes time — the visibility/legitimacy problem of prep work.
- **EXISTING SOLUTIONS & GAPS:** Advice given: show early results, CRISP-DM cadence, "garbage in garbage out" decks, prioritizing the last 10% with management (u/Me_ADC_Me_SMASH, 19 pts: "maybe OP is overinvesting in something that isn't worth it"). No tooling; it's all expectation management and fuzzy-logic scripts OP wrote himself.
- **IMPLICATION:** AgentML's deterministic gate findings (sentinel codes, entity overlap, duplicates) give cleaning work a *legible, quantified artifact* to show management — evidence of what's wrong and why it takes time, replacing "trust me" with a findings report.

**F2. [VERIFIED] "Automate the data cleaning" — practitioners explicitly ask for exactly this**
- **YEAR:** 2023 | **SOURCE:** r/datascience — *"I am too slow at data cleaning... It's dragging my confidence down"* | 78 upvotes, 69 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/104nmtj/i_am_too_slow_at_data_cleaning_it_takes_me_more
- **EVIDENCE (OP u/swb_rise):** "It takes me... lots of time to fill null values, change data types, format dates, arrange columns, replace bits, and on and on."
- **EVIDENCE (u/WeOnlyCryAlone):** "It's the most tedious part of the job... That's the most fun part of data science! Automate the data cleaning."
- **EVIDENCE [SNIPPET] (u/edugomez28):** "This is the job, 90% of your time is cleaning the data."
- **PAIN POINT:** Endless mechanical prep (nulls, dtypes, dates) kills motivation before modeling starts; some projects die incomplete. Thread also drifts into ADHD/medication discussion — prep drudgery is experienced as an attention/mental-health tax.
- **EXISTING SOLUTIONS & GAPS:** pandas/data.table mastery, Sweetviz/pandas-profiling, PyJanitor, sklearn imputers/Transformers, AutoML (H2O, pycaret). Each is a fragment; nothing runs a governed prep pipeline with quality gates.
- **IMPLICATION:** The 30 preprocessing actions + explore step in AgentML directly automate the enumerated chores (nulls, dtypes, dates) — the thread is effectively a feature list.

**F3. [VERIFIED] "99% is preparing the data, 1% is passing it through the model"**
- **YEAR:** 2023 | **SOURCE:** r/datascience — *"I'm in my first project and the data cleaning process is taking sooo long, it is ok?"* | 52 upvotes, 46 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/12lnxaw/im_in_my_first_project_and_the_data_cleaning
- **EVIDENCE (u/polandtown, 22 pts):** "Think of DS work this way, 99% of it is preparing the data and 1% is passing it though the model."
- **EVIDENCE [SNIPPET] (u/hermitcrab):** "Data science is 80% data cleaning and 20% complaining about data cleaning."
- **EVIDENCE (u/OutWithCamera):** "Real data almost never conforms to the idealized schema... a significant amount of my time is educating stake holders on this topic."
- **PAIN POINT:** Two months cleaning real government air-quality data while peers on "suspicious websites" data already model; sensor data contains physically impossible values (CO averages of 0.4 with readings of 4000).
- **EXISTING SOLUTIONS & GAPS:** PowerQuery for fast cleaning, "clean as you go," one-script pipelines, run a baseline model early. Advice is ad hoc; no notion of verifiable cleaning provenance.
- **IMPLICATION:** Out-of-range/sentinel detection is a classic deterministic gate (AgentML sentinel-code findings would catch the 4000-vs-0.4 instantly and provably, before months of manual toil).

**F4. [VERIFIED] "Data cleaning is hard because it's a reality problem" (2026 analysis thread)**
- **YEAR:** 2026 (Feb) | **SOURCE:** r/datascience — *"Why is data cleaning hard?"* | 24 comments (archive; score not captured)
- **URL:** https://www.reddit.com/r/datascience/comments/1qsxuaa/why_is_data_cleaning_hard
- **EVIDENCE (OP):** "data cleaning is hard because it often requires knowledge from other teams: business knowledge from operational team and system knowledge from IT team"
- **EVIDENCE (u/Slow_Tap_2885):** "data cleaning is hard because it's usually not a data problem, it's a reality problem... that context almost always lives with ops, finance, or IT"
- **EVIDENCE (u/trentsiggy, 2 pts):** "failure at this step is often due to pressure to deliver a finished product, so people simply have to stop, call it good enough"
- **PAIN POINT:** Cleaning requires cross-team knowledge that the DS doesn't have; work is invisible ("when cleaning is done right, nobody notices"); schedule pressure forces premature "good enough."
- **EXISTING SOLUTIONS & GAPS:** Commenters suggest data contracts between producing/consuming teams, provenance preservation ("NEVER just replace the old data... Keep it. Preserve it." — u/Wallabanjo), automated profiling to flag inconsistencies, LLM/CodeAct agent cleanup (with caution). No tool encodes domain expectations as checkable rules.
- **IMPLICATION:** This is the strongest articulation of AgentML's thesis: encode the *other teams' knowledge* as deterministic domain-harness gates (7 industry harnesses ≈ encoded ops/finance/IT context) and preserve raw data in a versioned lake with non-destructive, replayable transforms.

**F5. [SNIPPET] The canonical 2019 "80% cleaning" thread — veterans resent the stat becoming "a point of pride"**
- **YEAR:** 2019 | **SOURCE:** r/datascience — *"Data Scientists spend up to 80% of time on 'data cleaning'... Post Credit: Igor Korolev"* (archived)
- **URL:** https://www.reddit.com/r/datascience/comments/bupmyf/data_scientists_spend_up_to_80_of_time_on_data
- **EVIDENCE (u/freedaemons):** "why are we so happy to be spending so much time on what is pretty much universally the more menial part of the process?"
- **EVIDENCE (u/mn_49ers):** "In my ML classes, we were given clean data to run these algorithms on, imagine my surprise in the real world"
- **PAIN POINT:** Education trains modeling on toy-clean data; industry reality is prep-dominant; some seniors push cleaning to interns/offshore ("I am not allowed to do data cleaning because I am too expensive").
- **EXISTING SOLUTIONS & GAPS:** Fixing data collection upstream, validation at source. Universally agreed, rarely practiced.
- **IMPLICATION:** Market education is already primed: the community *wants* the 80% attacked rather than celebrated. Good positioning hook ("stop celebrating the 80%, automate the audit of it").

**F6. [VERIFIED — HN Algolia, secondary source] The same pain on Hacker News, 2015–2022**
- **YEAR:** 2021–2022 | **SOURCE:** HN comments (via hn.algolia.com API), threads incl. *"We don't need data scientists, we need data engineers"* and fchollet's "not collecting the right features" thread
- **URL:** https://hn.algolia.com/api/v1/search?query=data%20cleaning%2080%25%20of%20time (API; stories: news.ycombinator.com/item?id=25775872, 31820654)
- **EVIDENCE (u/superb-owl, 2022):** "easily 80% of my time is spent on finding, cleaning, formatting, and studying data. Building the model is almost trivial"
- **EVIDENCE (u/nerdponx, 2021):** "it's more like 45% data cleaning, 45% data engineering/ops/programming just trying to make your results available... and 10% research"
- **PAIN POINT:** Cross-community convergence; the 2022 update shows the burden is *growing* (cleaning + engineering + ops), not shrinking, and erodes the actual science to ~10%.
- **EXISTING SOLUTIONS & GAPS:** "Hire one competent data engineer" is the proposed fix — org change, not tooling.
- **IMPLICATION:** AgentML's pitch should be quantified time-elimination, not just correctness — the community already measures its misery in percentages.

---

### THEME B — Broken / messy / untrustworthy source data (no provenance, fake data, wrong data)

**F7. [VERIFIED] "How bad is your Company Data?" — horror stories**
- **YEAR:** 2023 | **SOURCE:** r/datascience — *"How bad is your Company Data?"* | 77 upvotes, 36 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/10vm46c/how_bad_is_your_company_data
- **EVIDENCE (OP u/mangeytrashpanda):** "it feels like our data is so criminally bad that it's hard to actually predict or infer anything"
- **EVIDENCE (OP):** "there is a decent chance my training data is just plain misleading"
- **EVIDENCE (u/MilkyTree007):** "the data they gave me was hundreds of pages of handwritten invoices, I had to manually input all the data... I resigned within a few months"
- **PAIN POINT:** DS fear that training data is actively misleading; extreme intake cases (handwritten invoices, 100-page PDF of survey responses to "analyze": u/tchaikswhore); data so "clean" it was fabricated (u/TheGreenBackPack, 8 pts: self-reported time logs were identical every day — "the data was so good that it was bad").
- **EXISTING SOLUTIONS & GAPS:** "Hire a data engineer first," "work for a place which takes ownership of pipelines." No systematic data-trust verification at analysis time.
- **IMPLICATION:** AgentML's deterministic findings (sentinel values, impossible ranges, constant/repeated-row detection) directly address "is my training data misleading" — the planted-flaw recall story (48/48) is exactly the demo for this thread.

**F8. [VERIFIED] 2026 poll: biggest challenge = data quality, stated bluntly**
- **YEAR:** 2026 (June) | **SOURCE:** r/datascience — *"What is the biggest challenge you face in data science projects?"* | 18 upvotes (snapshot), ~39 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/1u4ew5n/what_is_the_biggest_challenge_you_face_in_data
- **EVIDENCE (u/CautiousAstronaut221):** "DATA QUALITY ALWAYS"
- **EVIDENCE (u/Flaky-Apartment-7787):** "Data science would be a lot easier if reality came in CSV format"
- **EVIDENCE (u/DA_Musik, on wine-region data):** "The dataset is full of ratings where users submitted unofficial region names... some countries have over 700 entries with unofficial regions"
- **PAIN POINT:** A 2026 snapshot confirms data quality remains the top-of-mind challenge, 7+ years after the 2019 threads; free-text entity mess (700+ unofficial regions per country) is solved by hand or "give it to an AI and take its best guess" — unaudited.
- **EXISTING SOLUTIONS & GAPS:** Manual geocoding, LLM guessing, feature-engineering automation repos. Entity normalization still manual; AI cleanup explicitly distrusted ("this may not always be perfect, so exercise a bit of caution" — u/PangolinPossible7674).
- **IMPLICATION:** Entity-overlap/normalization is one of AgentML's named deterministic gates; the "AI best guess" alternative shows the market gap: people want automation *with verification*, i.e., deterministic gates + audit trail, not vibes.

**F9. [VERIFIED] "What's the biggest pain in the ass doing data science?" (2018 classic)**
- **YEAR:** 2018 | **SOURCE:** r/datascience — *"What's the biggest pain in the ass doing data science?"* | 32 upvotes, 65 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/8k92or/whats_the_biggest_pain_in_the_ass_doing_data
- **EVIDENCE [SNIPPET] (top answer):** "most of the job will be data janitoring. Modeling is like dessert; it's the fun thing you get"
- **EVIDENCE (u/dreyco):** "half of my data manipulation is creating fuzzy match models to join data sets together"
- **EVIDENCE (u/gsmafra):** "people who send you Excel colorful and interactive spreadsheets by email... when you ask them for the real source system/database"
- **PAIN POINT:** Fuzzy-matching to join datasets; Excel-by-email as the de facto data supply chain; PM time "estimates" that become deadlines (u/ruggerbear: "Project management time 'estimates' that become deadline").
- **EXISTING SOLUTIONS & GAPS:** Hand-built fuzzy match models; asking for source systems (socially awkward). No governed intake.
- **IMPLICATION:** Versioned data lake + hash-verified snapshots = the "real source system" record; entity-resolution gate productizes the fuzzy-matching half of the job.

**F10. [VERIFIED] Data cleaning tooling in practice: scripts, glass, and the abyss**
- **YEAR:** 2022 | **SOURCE:** r/datascience — *"[D] What data cleaning tools do you use at your company?"* | 60+ comments (archive; score not captured)
- **URL:** https://www.reddit.com/r/datascience/comments/utyn7p/d_what_data_cleaning_tools_do_you_use_at_your
- **EVIDENCE (u/Top-Ad1722):** "Our data is in table storage... I still access and clean everything using Python and R scripts... convoluted pipelines of smashing endpoints"
- **EVIDENCE [SNIPPET] (top-voted answer):** "the most important tool to clean data is probably Zoom or Teams. To clean data you need to know really well the data"
- **EVIDENCE (u/Zakim01):** "Patience meanwhile I'm chewing glass and stare into the abyss"
- **PAIN POINT:** Despite a decade of "data tooling" startups, actual cleaning at real companies is ad-hoc scripts + meetings; vendor tools (Mage etc.) show up in-thread as promos, and government/legacy shops use flat files, ASCII fixed-width, even Notepad++.
- **EXISTING SOLUTIONS & GAPS:** R/Python scripts, PowerQuery, Excel+Teams. Gap: tooling that captures *what was learned about the data* as reusable checks.
- **IMPLICATION:** The "Zoom/Teams is the cleaning tool" quote validates AgentML's approach of encoding that human/business knowledge as ~90 deterministic domain findings that persist and run on every dataset version.

---

### THEME C — Ad-hoc request treadmill (the "quick data pull" trap)

**F11. [VERIFIED] Volume of ad-hoc requests: daily interruption tax**
- **YEAR:** 2024 | **SOURCE:** r/datascience — *"How many ad-hoc data requests do you all get a week?"* | 32 comments (archive; score not captured)
- **URL:** https://www.reddit.com/r/datascience/comments/1bv0t1l/how_many_adhoc_data_requests_do_you_all_get_a_week
- **EVIDENCE (u/lexicon_riot):** "At least one every other day minimum, often one or two every day... I'm a team of one person"
- **EVIDENCE (u/dfphd):** "I worked at Fortune 100 company where 90% of my team's time was chasing down data and pulling together ad hoc reports"
- **EVIDENCE (u/TheDrewPeacock):** "we don't had a ticketing system that is uniform for all teams... a lot of similar duplicate requests between teams"
- **PAIN POINT:** Requests arrive faster than capacity; a solo data person serves the entire company; intake forms don't stop them (u/ufailnoavail: "Even after we've implemented an intake form... I still get one or two a week"); duplicate/untracked work; "I could spend 40 hours just working on other people's requests if I don't say no" (u/sailhard22).
- **EXISTING SOLUTIONS & GAPS:** Jira/ticket trackers, office hours, intake forms, "dumb down your data knowledge so people stop asking you." All process bandaids; none make the *request* cheap to fulfill correctly.
- **IMPLICATION:** explore/check/split as a 2-minute triage API (notebook + MCP server + CLI) turns each ad-hoc pull into a replayable, gate-checked artifact — directly attacking the "40 hours" problem.

**F12. [SNIPPET] Self-service doesn't stop the escalation**
- **YEAR:** 2022 | **SOURCE:** r/datascience — *"How should constant ad-hoc requests be handled by a data science team?"* (post deleted; comments archived)
- **URL:** https://www.reddit.com/r/datascience/comments/rz27tq/how_should_constant_adhoc_requests_be_handled_by/
- **EVIDENCE (top comment):** "no matter how many processes and self service tools you put in place, stakeholders will escalate and get you to pull the data"
- **EVIDENCE (u/marstheruler):** "Having any process at all deterred most people from asking for stupid stuff"
- **PAIN POINT:** BI tools are easy to learn but "defining the data you need is far too complicated with segments, year over year comps etc." Dedicated request-puller roles burn out ("stressful and frustrating job, there is little to no advancement").
- **EXISTING SOLUTIONS & GAPS:** Request backlog with evaluation form, bi-weekly triage, embedded analysts per business function, dedicated junior ad-hoc team. Still zero tooling that makes the *correct segment definition* reusable and verifiable.
- **IMPLICATION:** The complex metric/segment definitions people can't remember are precisely what a versioned data lake + gates should freeze and replay (hash-verified), so every future pull inherits the same definition.

**F13. [VERIFIED] "Constant Deep Diving" — scope-sprawl on every request (2025)**
- **YEAR:** 2025 (Nov) | **SOURCE:** r/datascience — *"Constant Deep Diving - Stakeholder Management Tips?"* | 19 upvotes, 12 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/1p0w4sd/constant_deep_diving_stakeholder_management_tips/
- **EVIDENCE (OP u/Illustrious-Mind9435):** "inundated with requests... that boil down to A to Z deep dives... causal inference methods for what should be a quick pivot table"
- **EVIDENCE (u/OilShill2013, 16 pts):** "Focus them on the actual business decision that's trying to be solved using the data... analysis sprawl tends to happen when the requestor isn't clear"
- **EVIDENCE (u/Ghost-Rider_117, 6 pts):** "you need a 'scope defense' strategy... a standard template for requests that makes THEM think through what they actually need"
- **PAIN POINT:** Stakeholders demand "multi-level cross-tabs, regression analysis, causal inference" for pivot-table questions, driven by fear of leadership questions ("What if they ask about the extremely niche strata's trend?").
- **EXISTING SOLUTIONS & GAPS:** Request templates, office hours, prioritization politics, self-service tools (Index.app, Tableau). Gap: no fast, trustworthy "here's the defensible answer" path that de-escalates the fear.
- **IMPLICATION:** A gated, reproducible analysis the stakeholder can *see is verified* (findings report + replayable run) is the strongest "scope defense": you can answer the niche-strata follow-up in minutes because the pipeline is replayable.

**F14. [VERIFIED] The "quick call / quick data pull" tax (2025)**
- **YEAR:** 2025 (Mar) | **SOURCE:** r/datascience — *"Hey, you have a second for a quick call? It will just take..."* | 48 comments (archive; score not captured)
- **URL:** https://www.reddit.com/r/datascience/comments/1jiql82/hey_you_have_a_second_for_a_quick_call_it_will
- **EVIDENCE [SNIPPET] (OP):** "The 'quick data pull' which somehow turns into almost a week of troubleshooting and trying to get everything processed"
- **EVIDENCE (u/HelloWorldMisericord):** "only I or a team lead can officially 'sign off' on a 'quick data pull'"
- **PAIN POINT:** "Quick" pulls become multi-day troubleshooting marathons (getting data processed, jobs not cancelled); leads must politically gate juniors' helpfulness; every quick pull risks becoming an unmanaged project ("a 2 hour meeting planned for the next day... now let's turn this into a whole new project" — u/GoldGiraffe1001).
- **EXISTING SOLUTIONS & GAPS:** Sign-off rules, office hours. Nothing makes the quick pull itself fast and safe.
- **IMPLICATION:** explore() + check() in a notebook is the honest "quick data pull": minutes, and the gates catch the trouble that otherwise surfaces a week later. The whole thread is an AgentML use-case narrative.

---

### THEME D — Stakeholder expectations: 0% error, undefined success, wrong questions, impossible timelines

**F15. [VERIFIED] Stakeholders expect 0% error from statistical models (2026)**
- **YEAR:** 2026 (Jul) | **SOURCE:** r/datascience — *"Why is it that stakeholders expect ML models to have 0% error rate?"* | 281 upvotes, 86 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/1vaxlos/why_is_it_that_stakeholders_expect_ml_models_to
- **EVIDENCE (OP u/CadeOCarimbo):** "every time the model takes a wrong decision, we get questioned about it. Why did the model say this?"
- **EVIDENCE (u/Apprehensive_Win8040):** "They want deterministic software guarantees with statistical ML magic. The only model with a 0% error rate is the one that's never deployed"
- **EVIDENCE (u/betoalien):** "I always push to present a confusion matrix or error distribution up front, even if nobody asked for it"
- **PAIN POINT:** Post-deployment, every individual error triggers interrogation; stakeholders treat "software" as deterministic; DS overselling during buy-in worsens it ("Many data scientists oversell their models to get stakeholder alignment" — u/Dependent_List_2396, 4 pts).
- **EXISTING SOLUTIONS & GAPS:** Confusion matrices upfront, weather-forecast analogies, honest error ranges pre-buy-in. Still a communication patch on a process gap: no standardized, trustworthy error/calibration evidence attached to the model.
- **IMPLICATION:** AgentML's calibration gates + deterministic evaluation report give a *standardized artifact* for exactly this conversation ("here is the verified error distribution we agreed to before deployment") — de-risking the buy-in and the post-hoc blame.

**F16. [VERIFIED] Success-metric ambiguity and the "wrong question, precisely specified" problem (2026)**
- **YEAR:** 2026 (Jun) | **SOURCE:** r/datascience — *"What is the biggest challenge you face in data science projects?"* (same thread as F8; stakeholder-side evidence) | ~39 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/1u4ew5n/what_is_the_biggest_challenge_you_face_in_data
- **EVIDENCE (u/data_visualization90):** "I've seen projects with great models fail because nobody agreed on what 'success' looked like"
- **EVIDENCE (u/built_the_pipeline):** "the question you get handed is usually the wrong question, just very precisely specified"
- **EVIDENCE (u/built_the_pipeline):** "a huge chunk of what hits a data team is ad hoc questions and dashboard asks that feel urgent but aren't tied to a decision"
- **PAIN POINT:** Stakeholder-expectation management named alongside data quality as THE challenge; "curiosity dressed up as work" floods teams; finance flavor comment (u/Essa_Ibr): "Data is messy, scattered, and often hard to even get access to... mistakes are expensive, so 'good enough' isn't really good enough."
- **EXISTING SOLUTIONS & GAPS:** Interrogating the ticket, naming the decision, saying no. No tooling contribution.
- **IMPLICATION:** AgentML's check-first workflow (explore → check → split → fit) forces the "is this even answerable with this data" question *before* weeks of work — the tool-level version of the advice every senior gives.

**F17. [SNIPPET] "Have their cake and eat it too" stakeholders — 20 metrics, then dumb it down**
- **YEAR:** 2024 | **SOURCE:** r/datascience — *"How to Handle 'Have Their Cake and Eat It Too' Stakeholders"* (archived)
- **URL:** https://www.reddit.com/r/datascience/comments/1bhcolw/how_to_handle_have_their_cake_and_eat_it_too/
- **EVIDENCE (OP u/Illustrious-Mind9435):** "A team of mostly clinicians wanted to look at around 20 metrics... I get asked to 'reinterpret' the deck for a layman audience"
- **PAIN POINT:** Requesters want rigorous multi-metric analyses AND layman decks; domain experts offload their interpretation duty onto the DS; limited team time already forces "no" on many proposals.
- **IMPLICATION:** Auto-generated plain-language findings summaries (from the ~90 deterministic gates) are a natural "layman layer" deliverable for domain harnesses like the clinical one.

**F18. [SNIPPET] Metric-definition veto by stakeholders; "too dense" presentations**
- **YEAR:** 2022 + 2026 (est.) | **SOURCES:** r/datascience — *"During an A/B test... what do we do if the stakeholder doesn't like interpreting geometric mean of the logged metric?"*; *"Stakeholders want high level, then ask detailed questions..."*
- **URLs:** https://www.reddit.com/r/datascience/comments/x34z2m/during_an_ab_test_when_dealing_with_a_highly ; https://www.reddit.com/r/datascience/comments/1vfshsd/stakeholders_want_high_level_then_ask_detailed
- **EVIDENCE (OP, x34z2m):** "Our stakeholder does not like interpreting geometric means. So therefore, we are unable to log the metric"
- **PAIN POINT:** Methodology gets vetoed by preference; stakeholders ask for high-level then interrogate details — whipsawing the analyst.
- **IMPLICATION:** Deterministic gates that document *why* a metric/transform is right (calibration, drift, distribution findings) give the DS an authoritative third-party arbiter instead of a taste debate.

---

### THEME E — Dashboard treadmill & Excel gravity (build it, nobody uses it)

**F19. [VERIFIED] Models and dashboards that stakeholders begged for — then ignored**
- **YEAR:** 2023 | **SOURCE:** r/datascience — *"Have you had success changing stakeholder usage of tools and data insights?"* | 15 comments (archive; score not captured)
- **URL:** https://www.reddit.com/r/datascience/comments/17w0xea/have_you_had_success_changing_stakeholder_usage/
- **EVIDENCE (OP u/WhosaWhatsa):** "Then they don't use it, and months later claim the work wasn't valuable."
- **EVIDENCE (u/trustme1maDR):** "Literally never. So much wasted effort."
- **EVIDENCE (u/vasikal):** "most people would prefer their own daily Excel file than your awesome PowerBI unfortunately.."
- **PAIN POINT:** Stakeholders request dashboards, don't use them, then retroactively devalue the work; consultants run recurring meetings *because clients never use the dashboards themselves* (u/sns_bns); senior commenters have given up ("Been trying for 10 years" — u/NewEcho2940).
- **IMPLICATION:** Painful truth for dashboard-centric roadmaps; the value AgentML should promise is *decision evidence* (verified findings), not yet another dashboard to maintain.

**F20. [VERIFIED] Self-serve dashboards: "Everyone wants self serve reporting until they have to use it"**
- **YEAR:** 2024 | **SOURCES:** r/datascience — *"Self serve dashboard adoption"*; *"Trend to move away from interactive dashboards"*
- **URLs:** https://www.reddit.com/r/datascience/comments/1c4uibm/self_serve_dashboard_adoption ; https://www.reddit.com/r/datascience/comments/1dvuy7n/trend_to_move_away_from_interactive_dashboards
- **EVIDENCE (u/m_e_sek):** "In my experience these dashboards disappoint... data naive XFNs abuse and misunderstand and inevitably misuse the dashboard. End result: it's the builder's fault"
- **EVIDENCE (u/Mr-Bovine_Joni):** "Everyone wants self serve reporting until they have to use it"
- **PAIN POINT:** Filters get misused → wrong takeaways → builder blamed; orgs are shifting back to static reports; screenshot-of-dashboard culture ("you're better off just have a jpg from the start" — u/Oddball777).
- **IMPLICATION:** Ship AgentML value as *versioned, emailable evidence packs* (findings + replay artifacts), not interactive surfaces; keep the notebook API for the DS, static artifacts for stakeholders.

**F21. [VERIFIED] "I am faster in Excel than R or Python... HELP?!"**
- **YEAR:** 2024 (Sep) | **SOURCE:** r/datascience — *"I am faster in Excel than R or Python ... HELP?!"* | 266 upvotes, 214 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/1fpbdn5/i_am_faster_in_excel_than_r_or_python_help
- **EVIDENCE (OP u/cognitivebehavior):** "In a business where time is money and everything is urgent I do not see the benefit of using R or Python"
- **EVIDENCE (u/PTP19):** "I also use Excel for 10 years, and it suck, very easy to have error, hard to keep track on what you doing"
- **PAIN POINT:** 266-upvote confession that Excel pivot-click speed beats code for urgent asks — while being error-prone, unauditable, and unrepeatable; exactly the speed-vs-rigor trade-off urgent business creates.
- **IMPLICATION:** This is the AgentML elevator pitch: keep the notebook API fast *and* make every run gated/replayable so the urgent path is also the safe path.

---

### THEME F — Data access, IT friction, and the warehouse "big if"

**F22. [VERIFIED] "Data Science is 80% fighting with IT" — the highest-scoring thread found (1,176 pts)**
- **YEAR:** 2021 | **SOURCE:** r/datascience — *"Data Science is 80% fighting with IT, 19% cleaning data and 1% of all the cool and sexy crap you hear about the field. Agree?"* | **1,176 upvotes**, 178 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/qgx1vm/data_science_is_80_fighting_with_it_19_cleaning
- **EVIDENCE:** (thread title itself — the community's own upvoted formulation)
- **EVIDENCE (u/ilrosewood, IT director, 4 pts):** "If you're fighting with IT - odds are you're really fighting with management"
- **PAIN POINT:** Access requests, infra tickets, and security reviews gate every analysis; 1.1k upvotes signal deep resonance.
- **IMPLICATION:** A versioned data lake with immutable, hash-verified snapshots lets DS work on an already-approved, frozen copy — minimizing the per-project access fights that motivated the 1,176 upvotes.

**F23. [SNIPPET] Time-bound credentials and ticket-per-query absurdities**
- **YEAR:** 2022 + 2024 | **SOURCES:** r/datascience — *"Accessing data at your company"*; *"How common is overly strict access to data in your org. ?"*
- **URLs:** https://www.reddit.com/r/datascience/comments/w51zc2/accessing_data_at_your_company ; https://www.reddit.com/r/datascience/comments/19aedoc/how_common_is_overly_strict_access_to_data_in
- **EVIDENCE (OP, w51zc2):** "time-bound access that requires ticket submission prior to being able to access it and then that expires every 8 hours"
- **PAIN POINT:** Re-applying for access daily to run queries; formal approval chains for every new table; annual re-approvals by data owners.
- **IMPLICATION:** Snapshot-once, analyze-forever: hash-verified data lake versions reduce the number of access events; PHI gates also serve the GDPR constraint cited in-thread.

**F24. [VERIFIED] "If the data is in a data warehouse? big if."**
- **YEAR:** 2021 | **SOURCE:** r/datascience — *"How to explain to Management..."* (same 341-pt thread as F1; access-side evidence)
- **URL:** https://www.reddit.com/r/datascience/comments/ngls7t/how_to_explain_to_management_that_data_cleaning
- **EVIDENCE (u/naijaboiler, 11 pts):** "If the data is in a data warehouse? big if."
- **EVIDENCE (u/nonono_notagain):** "I'm in the process of *manually collecting* the data myself for one project before I can even start on the cleaning part."
- **PAIN POINT:** The premise "just use the warehouse" fails at most companies; DS manually collect data before cleaning even starts.
- **IMPLICATION:** AgentML's "versioned data lake" should message the *cold-start ingestion* case (PDFs, Excel, flat files — per F7/F9 evidence), not assume a warehouse exists.

---

### THEME G — Not doing "real" data science: boredom, disillusionment, English-to-SQL transpiling

**F25. [VERIFIED] 5 years in: "95% of all data science work falls into..." (305 pts)**
- **YEAR:** 2020 | **SOURCE:** r/datascience — *"Does anyone else that has been doing data science for a while find it incredibly boring?"* | 305 upvotes, 93 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/gu2raf/does_anyone_else_that_has_been_doing_data_science
- **EVIDENCE (OP u/xbomber88):** "95% of all data science work falls into moving data around, cleaning data, build a model by calling some outside machine learning library"
- **EVIDENCE (u/jdmarino):** "75% of the job is data schlepping: collecting, cleaning, integrity testing, normalizing"
- **EVIDENCE (u/alexgmcm):** "some days it feels like I'm just a coffee-powered English-to-SQL transpiler"
- **PAIN POINT:** Veterans consider leaving DS for software engineering out of boredom; ML engineers report "I don't really do modeling. It's just building out the pipelines" (u/___24601 quoting colleagues).
- **IMPLICATION:** AgentML's value story is emotional as much as economic: reclaim the modeling/decision layer by shrinking the schlepping layer — with gates, not elbow grease.

**F26. [VERIFIED] Two years in and "not even doing 'real' data science" (2025)**
- **YEAR:** 2025 (Sep) | **SOURCE:** r/datascience — *"Almost 2 years into my first job... and already disillusioned and bored with this career"* | 210 upvotes, 89 comments (archive)
- **URL:** https://www.reddit.com/r/datascience/comments/1n88v2y/almost_2_years_into_my_first_job_and_already
- **EVIDENCE (OP u/ShittyLogician, TL;DR):** "I find this industry to be very unengaging, with most use cases and positions being very brainless, sluggish and just uninspiring"
- **EVIDENCE (u/br0monium):** "the private sector will push you to find the easiest answer, or rush you to throw out an incomplete solution, or cut the budget... Usually all 3 at once"
- **PAIN POINT:** Math PhDs doing "API wiring"; first-plateau disillusionment is common enough to have boilerplate advice.
- **IMPLICATION:** The "rushed, incomplete solution" failure mode is a quality argument for AgentML: gates make "the easy answer" at least *checked*, and the deterministic findings give juniors a chance to push back with evidence.

**F27. [SNIPPET] "I just wanted to use some sales/customer data and do some analysis man. This is too much."**
- **YEAR:** 2023 | **SOURCE:** r/datascience — *"Job is a nightmare - Advice"*
- **URL:** https://www.reddit.com/r/datascience/comments/13peb5z/job_is_a_nightmare_advice
- **EVIDENCE (OP):** "I thought I would've been able to take some data and clean it up and do some cool analysis... But it's so much"
- **PAIN POINT:** Junior burnout: multi-platform data sprawl, daily meetings, weekly presentations per company, zero task lists from management.
- **IMPLICATION:** Reinforces that AgentML's core promise (fewer platforms, one governed path from raw to fit) maps to lived daily misery, especially for teams of one.

---

### THEME H — PowerPoint & communication overhead

**F28. [VERIFIED] "How much time do you guys spend in PowerPoint?" — decks before data access**
- **YEAR:** 2023 (Oct) | **SOURCE:** r/datascience — *"How much time do you guys spend in PowerPoint?"* | 60+ comments (archive; score not captured)
- **URL:** https://www.reddit.com/r/datascience/comments/17hicpp/how_much_time_do_you_guys_spend_in_powerpoint/
- **EVIDENCE (OP u/NipponPanda):** "lately I've found myself spending an ungodly amount of time creating slides instead of doing other tasks"
- **EVIDENCE (u/anonymousporcup1ne):** "Like 60% unfortunately"
- **PAIN POINT:** Slide decks required *before data access is granted* — analysis theater precedes analysis; budget/timeline/audience documents demanded before OP can even see if the data is usable.
- **IMPLICATION:** Auto-generated check/findings reports can *be* the pre-project deck — a data-quality evidence pack produced in minutes instead of PowerPoint guesswork before access.

**F29. [SNIPPET] Pretty presentations matter, sadly, a lot**
- **YEAR:** 2024 | **SOURCE:** r/datascience — *"Tips for communicating with non-technical stakeholders"* (archived)
- **URL:** https://www.reddit.com/r/datascience/comments/1bfge3g/tips_for_communicating_with_nontechnical
- **EVIDENCE (comment):** "pretty presentations matter. Sadly, a lot... if it's not beautiful they will just ignore what you're saying"
- **IMPLICATION:** If AgentML emits stakeholder-facing findings reports, they must look designed — the gate output format matters as much as the gate math.

---

### THEME I — Reproducibility & notebook chaos

**F30. [SNIPPET] "Hundreds of notebooks no one will ever go back to read / find"**
- **YEAR:** 2020–2023 | **SOURCES:** r/datascience — *"How do you manage notebooks, data & results in a team?"*; *"DS Professionalism: Notebook best practices"*; *"Do you git commit jupyter notebooks?"*
- **URLs:** https://www.reddit.com/r/datascience/comments/ittwn8/how_do_you_manage_notebooks_data_results_in_a_team ; https://www.reddit.com/r/datascience/comments/17y72e7/ds_professionalism_notebook_best_practices ; https://www.reddit.com/r/datascience/comments/14gra17/do_you_git_commit_jupyter_notebooks
- **EVIDENCE (OP, ittwn8):** "The whole setup is very messy with 100s of notebooks no one will ever go back to read / find"
- **EVIDENCE (u/samrus, 109 pts):** "theres only one real practice with notebooks: turn it into a .py file once you're done prototyping"
- **EVIDENCE (OP, 14gra17):** "I had to resolve some conflicts in an notebook once and it was an awful experience"
- **PAIN POINT:** Team knowledge evaporates into unfindable, unrunnable notebooks; hidden-state bugs; git conflicts in .ipynb; "notebooks that can't be run top to bottom" as the norm.
- **IMPLICATION:** AgentML's replayable training + hash-verified splits are the systems answer to the notebook-chaos problem: the run IS the record, replayable by anyone, no "run top to bottom and pray."

---

### THEME J — Silent modeling errors: leakage & split discipline (the theme most aligned with AgentML's gates)

**F31. [SNIPPET] "Your test metrics are just self-deception" — split ordering caught in public code review (2026)**
- **YEAR:** 2026 (est., thread ID era) | **SOURCE:** r/datascience — *"Advice on modeling pipeline and modeling methodology"* (credit-risk pipeline)
- **URL:** https://www.reddit.com/r/datascience/comments/1rq1lhk/advice_on_modeling_pipeline_and_modeling
- **EVIDENCE (u/aegismuzuz):** "step 10 (Split dataset) is catastrophically late. Any feature engineering... before the split is a guaranteed data leakage"
- **EVIDENCE (u/aegismuzuz):** "all your test metrics are just self-deception"
- **PAIN POINT:** A carefully built credit-scoring pipeline (WoE, VIF, OOT split, Optuna) still had leakage by construction — and only caught because posters asked Reddit. Multi-layer protection (leakage checks, protected-variable drops, PSI) had to be crowd-sourced.
- **IMPLICATION:** Direct, current validation of AgentML's split-discipline gates: even motivated, sophisticated practitioners leak and don't know it. "48/48 planted-flaw recall" is the literal counter-demo to "all your test metrics are just self-deception."

**F32. [SNIPPET] Leakage as the default failure of forecasting & feature engineering**
- **YEAR:** 2016–2024 | **SOURCES:** r/datascience — *"Is this data leakage?"* (2016); *"Forecasting models in production"* (2022); *"Can data leak from the training set to the test set?"* (2024); *"Preventing Data Leakage in Time Series Forecasting"* (2023)
- **URLs:** https://www.reddit.com/r/datascience/comments/4zg638/is_this_data_leakage ; https://www.reddit.com/r/datascience/comments/wuz4gp/forecasting_models_in_production ; https://www.reddit.com/r/datascience/comments/1gf275t/can_data_leak_from_the_training_set_to_the_test ; https://www.reddit.com/r/datascience/comments/16ow5qm/preventing_data_leakage_in_time_series
- **EVIDENCE (comment, wuz4gp):** "people tackling a forecasting problem end up modelling it completely wrong... a garbage model that they think performs well but is actually useless"
- **EVIDENCE (OP, 1gf275t):** "for the test dataset, I have computed the driver history features over the entire dataset... My collage argues that this is wrong"
- **EVIDENCE (OP, 16ow5qm):** "The model performed well until I discovered potential data leakage in the testing set... using actual hours from the testing set to calculate rolling features"
- **PAIN POINT:** Leakage questions recur for a *decade* (2016→2024) with the same shape: aggregate/lag features computed over full data; teams disagree on what even counts as leakage; models "perform well" while useless.
- **IMPLICATION:** This is AgentML's sharpest wedge: a deterministic leakage/entity-overlap/split-discipline gate turns a decade of recurring Reddit threads into one green/red check. Market-proof of the "planted-flaw recall" story is literally sitting in these threads.

**F33. [SNIPPET] "IID assumption is the biggest lie in ML"**
- **YEAR:** 2023 | **SOURCE:** r/datascience — *"Dataset splitting by time & why you should do it"*
- **URL:** https://www.reddit.com/r/datascience/comments/17cce10/dataset_splitting_by_time_why_you_should_do_it
- **EVIDENCE (u/kyllo):** "IID assumption is the biggest lie in ML and we do crazy things to avoid confronting it head on"
- **PAIN POINT:** Random IID CV silently overstates performance for any temporal problem; commenters argue the burden of proof should be reversed (default to time-split).
- **IMPLICATION:** Split-discipline gates + drift gates map 1:1 onto the thread's proposed defaults; AgentML can be the tool that makes time-split the *enforced default* the thread wishes existed.

---

### THEME K — Tooling pain: pandas ergonomics, memory ceilings, SQL-vs-pandas

**F34. [SNIPPET] Pandas rage is perennial: syntax, memory, and "why the hype"**
- **YEAR:** 2024–2025 | **SOURCES:** r/datascience — *"Fuck pandas!!! [Rant]"* (2025-01); *"The pandas MemoryError"* (2024-12); *"Pandas, why the hype?"* (2025-04)
- **URLs:** https://www.reddit.com/r/datascience/comments/1i0x2pm/fuck_pandas_rant ; https://www.reddit.com/r/datascience/comments/1hb0kqh/the_pandas_memoryerror ; https://www.reddit.com/r/datascience/comments/1k3nxj7/pandas_why_the_hype
- **EVIDENCE (OP, 1i0x2pm):** "I have never seen a stinking hot pile of mess than pandas... The syntax makes me scream!"
- **EVIDENCE (OP, 1hb0kqh):** "anything over ~100,000 rows if a sparse df tends to throw the dreaded Memory Error"
- **PAIN POINT:** The de-facto standard prep tool has inconsistent API, memory ceilings at modest scale, SettingWithCopy confusion; R users find pandas baffling; dummies/merge operations blow up laptops.
- **IMPLICATION:** AgentML's notebook API should absorb the boring 80% of pandas wrangling behind stable, named preprocessing actions — the ergonomics complaint is an adoption lever.

**F35. [SNIPPET] "There's no way I could just extract all that data into local memory and then do Pandas"**
- **YEAR:** 2021 | **SOURCE:** r/datascience — *"SQL vs Pandas"*
- **URL:** https://www.reddit.com/r/datascience/comments/ndkwgm/sql_vs_pandas
- **EVIDENCE (u/86stevecase, 145 pts):** "I write queries... joining 4 or 5 different tables, each with billions of rows... no way I could just extract all that data into local memory"
- **PAIN POINT:** Pandas can't handle warehouse-scale joins; SQL is the only viable DSL for big tables; the DS toolchain is permanently split-brained.
- **IMPLICATION:** Versioned-lake design must let heavy joins/filtering happen near storage (hash-verified snapshots of the *result*), or AgentML inherits the same memory-ceiling complaints.

---

## 3. Top 5 AgentML Studio opportunities from this research

**#1. Make the split/leakage audit the hero — "all your test metrics are just self-deception" (Theme J)**
A decade of leakage threads (2016→2026, F31–F33) shows even careful practitioners leak by construction and verify correctness by asking Reddit. The 2026 credit-pipeline thread (F31) had WoE, VIF, OOT splits, SHAP, Optuna — and still leaked, caught only by crowd review. AgentML's split-discipline + leakage + entity-overlap gates + hash-verified splits are the *only* mechanism in evidence that turns this into a deterministic check rather than a forum debate. The seeded ablation (48/48 planted-flaw recall) should be marketed directly against these threads. This is the clearest product–pain match found, and it recurs in every year sampled.

**#2. Attack the ad-hoc request treadmill with 2-minute gated triage (Theme C, F11–F14)**
Quantified in practitioners' own words: "90% of my team's time was chasing down data and pulling together ad hoc reports" (F11); "the 'quick data pull'... turns into almost a week of troubleshooting" (F14); "I could spend 40 hours just working on other people's requests" (F11). Self-service dashboards demonstrably failed to stop it (F12, F20). The explore → check → split path exposed via notebook API + CLI + MCP server converts each ad-hoc ask into a fast, *verified, replayable* artifact — so the niche-strata follow-up question (F13) is a re-run, not a re-do. MCP-server delivery matters: the requests arrive via chat ("quick call"), so the interface should live where the requests live.

**#3. Ship a management-facing evidence pack: make cleaning and quality work visible and legible (Themes A + B, F1, F4, F7, F8, F28)**
The single most upvoted pain is *invisibility*: management is "surprised" cleaning takes weeks (341 pts, F1); cleaning knowledge "lives with ops, finance, or IT, not in the dataset" (F4); juniors fear "my training data is just plain misleading" (F7); and slide decks are now demanded *before data access is even granted* (F28). AgentML's ~90 deterministic findings are a machine-generated, plain-language answer to all four: a report management can read, produced before a single day is burned, replacing both the "trust me" conversation and the pre-access PowerPoint.

**#4. Win the Excel-urgency segment: "time is money and everything is urgent" (Theme E, F9, F19–F21, F35)**
A 266-upvote thread admits Excel beats Python for speed on urgent asks (F21), while everyone concedes Excel is unauditable ("very easy to have error, hard to keep track," F21), data arrives as emailed Excel workbooks and handwritten PDFs (F7, F9), and stakeholders *prefer* Excel files over PowerBI (F19, F20). Product consequences: (a) first-class Excel/flat-file ingestion into the versioned lake; (b) the notebook path must be as fast as the Excel path for the first 15 minutes (explore/check in 2 minutes); (c) deliverables should export as the static evidence packs the market is reverting to (F20: "ready PDF or JPG"), not another dashboard. The versioned, hash-verified lake is the answer to "which of these five emailed spreadsheets is the real source system?" (F9).

**#5. Sell time reclaimed from the 80/19/1 economy — and say it in the community's own numbers (Themes A + F + G, F2, F5, F6, F22, F25, F26)**
The community's own formulation of the job — "80% fighting with IT, 19% cleaning data and 1% of the cool stuff" — earned **1,176 upvotes** (F22); "95% of all data science work falls into moving data around..." earned 305 (F25); HN's 2021 update puts cleaning+engineering at 90% (F6); and a practitioner literally pleads "Automate the data cleaning" (F2). Meanwhile veterans are leaving out of boredom (F25, F26: "not even doing 'real' data science"), and access fights are organizational, not technical, in cause (F22–F24) — meaning a frozen, already-governed snapshot in a versioned lake removes entire classes of tickets. Positioning, pricing, and the seeded-ablation demo should all be quantified in hours-per-week reclaimed, because that is the unit data scientists already use to describe their suffering.

---

## 4. Sources (all URLs)

**Threads verified via PullPush archive API (submission + comment bodies read):**
1. https://www.reddit.com/r/datascience/comments/ngls7t/how_to_explain_to_management_that_data_cleaning (2021, 341 pts)
2. https://www.reddit.com/r/datascience/comments/104nmtj/i_am_too_slow_at_data_cleaning_it_takes_me_more (2023, 78 pts)
3. https://www.reddit.com/r/datascience/comments/12lnxaw/im_in_my_first_project_and_the_data_cleaning (2023, 52 pts)
4. https://www.reddit.com/r/datascience/comments/1qsxuaa/why_is_data_cleaning_hard (2026)
5. https://www.reddit.com/r/datascience/comments/10vm46c/how_bad_is_your_company_data (2023, 77 pts)
6. https://www.reddit.com/r/datascience/comments/1u4ew5n/what_is_the_biggest_challenge_you_face_in_data (2026)
7. https://www.reddit.com/r/datascience/comments/8k92or/whats_the_biggest_pain_in_the_ass_doing_data (2018, 32 pts)
8. https://www.reddit.com/r/datascience/comments/utyn7p/d_what_data_cleaning_tools_do_you_use_at_your (2022)
9. https://www.reddit.com/r/datascience/comments/1bv0t1l/how_many_adhoc_data_requests_do_you_all_get_a_week (2024)
10. https://www.reddit.com/r/datascience/comments/1p0w4sd/constant_deep_diving_stakeholder_management_tips/ (2025, 19 pts)
11. https://www.reddit.com/r/datascience/comments/1jiql82/hey_you_have_a_second_for_a_quick_call_it_will (2025)
12. https://www.reddit.com/r/datascience/comments/1vaxlos/why_is_it_that_stakeholders_expect_ml_models_to (2026, 281 pts)
13. https://www.reddit.com/r/datascience/comments/17w0xea/have_you_had_success_changing_stakeholder_usage/ (2023)
14. https://www.reddit.com/r/datascience/comments/1c4uibm/self_serve_dashboard_adoption (2024)
15. https://www.reddit.com/r/datascience/comments/1dvuy7n/trend_to_move_away_from_interactive_dashboards (2024)
16. https://www.reddit.com/r/datascience/comments/1fpbdn5/i_am_faster_in_excel_than_r_or_python_help (2024, 266 pts)
17. https://www.reddit.com/r/datascience/comments/qgx1vm/data_science_is_80_fighting_with_it_19_cleaning (2021, 1,176 pts)
18. https://www.reddit.com/r/datascience/comments/gu2raf/does_anyone_else_that_has_been_doing_data_science (2020, 305 pts)
19. https://www.reddit.com/r/datascience/comments/1n88v2y/almost_2_years_into_my_first_job_and_already (2025, 210 pts)
20. https://www.reddit.com/r/datascience/comments/17hicpp/how_much_time_do_you_guys_spend_in_powerpoint/ (2023)

**Threads evidenced via search-result renders only ([SNIPPET]):**
21. https://www.reddit.com/r/datascience/comments/bupmyf/data_scientists_spend_up_to_80_of_time_on_data (2019)
22. https://www.reddit.com/r/datascience/comments/rz27tq/how_should_constant_adhoc_requests_be_handled_by/ (2022)
23. https://www.reddit.com/r/datascience/comments/13peb5z/job_is_a_nightmare_advice (2023)
24. https://www.reddit.com/r/datascience/comments/1bhcolw/how_to_handle_have_their_cake_and_eat_it_too/ (2024)
25. https://www.reddit.com/r/datascience/comments/x34z2m/during_an_ab_test_when_dealing_with_a_highly (2022)
26. https://www.reddit.com/r/datascience/comments/1vfshsd/stakeholders_want_high_level_then_ask_detailed (2026, est.)
27. https://www.reddit.com/r/datascience/comments/1bfge3g/tips_for_communicating_with_nontechnical (2024)
28. https://www.reddit.com/r/datascience/comments/w51zc2/accessing_data_at_your_company (2022)
29. https://www.reddit.com/r/datascience/comments/19aedoc/how_common_is_overly_strict_access_to_data_in (2024)
30. https://www.reddit.com/r/datascience/comments/1rq1lhk/advice_on_modeling_pipeline_and_modeling (2026, est.)
31. https://www.reddit.com/r/datascience/comments/wuz4gp/forecasting_models_in_production (2022)
32. https://www.reddit.com/r/datascience/comments/1gf275t/can_data_leak_from_the_training_set_to_the_test (2024)
33. https://www.reddit.com/r/datascience/comments/16ow5qm/preventing_data_leakage_in_time_series (2023)
34. https://www.reddit.com/r/datascience/comments/4zg638/is_this_data_leakage (2016)
35. https://www.reddit.com/r/datascience/comments/17cce10/dataset_splitting_by_time_why_you_should_do_it (2023)
36. https://www.reddit.com/r/datascience/comments/1i0x2pm/fuck_pandas_rant (2025)
37. https://www.reddit.com/r/datascience/comments/1hb0kqh/the_pandas_memoryerror (2024)
38. https://www.reddit.com/r/datascience/comments/1k3nxj7/pandas_why_the_hype (2025)
39. https://www.reddit.com/r/datascience/comments/ndkwgm/sql_vs_pandas (2021)
40. https://www.reddit.com/r/datascience/comments/ittwn8/how_do_you_manage_notebooks_data_results_in_a_team (2020)
41. https://www.reddit.com/r/datascience/comments/17y72e7/ds_professionalism_notebook_best_practices (2023)
42. https://www.reddit.com/r/datascience/comments/14gra17/do_you_git_commit_jupyter_notebooks (2023)

**Secondary sources (HN Algolia API, verified):**
43. https://hn.algolia.com/api/v1/search?query=data%20cleaning%2080%25%20of%20time (underlying stories: news.ycombinator.com/item?id=25775872, 2021; news.ycombinator.com/item?id=31820654, 2022)

**Fetch-infrastructure notes:** reddit.com, old.reddit.com, reddit.com/*.json, redlib.perennialte.ch, and r.jina.ai all returned 403/blocked during this research; all [VERIFIED] content was therefore read through the PullPush Reddit archive (api.pullpush.io), whose scores are ingestion-time snapshots and may differ from live Reddit. Where upvotes were not captured by the archive, this is stated explicitly rather than estimated.
