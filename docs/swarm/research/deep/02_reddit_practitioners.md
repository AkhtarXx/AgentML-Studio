# 02 — Real Practitioner Voices: Reddit, Hacker News, Forums & Blog Comment Sections (2014→2026)

**Lane:** research-lane2-reddit · **Agent:** `research-lane2-reddit` · **Collected:** 2026-11-26
**Machine-readable companion:** `02_reddit_practitioners.json` (115 findings, all with verbatim quotes + URLs)

---

## Method & access notes (read first)

- **Hacker News** was mined via the Algolia HN API (`hn.algolia.com`) — story searches, comment searches by pain phrase, and full comment-tree/comment-by-story fetches. All HN quotes are verbatim from `comment_text`; `[… ]` marks where my capture truncated mid-sentence.
- **Reddit** was mined via the arctic-shift Reddit archive API (`arctic-shift.photon-reddit.com`), covering r/datascience, r/analytics, r/dataengineering, r/MachineLearning, r/sql. Comment permalinks use Reddit's canonical format `https://www.reddit.com/r/<sub>/comments/<post_id>/-/<comment_id>`; scores are archive-time scores.
- **Honest constraints in this environment:** the websearch tool returned *no results for any query* (10 attempts incl. generic ones) and direct Reddit fetches are 403, so `site:reddit.com` style harvesting was impossible; coverage relied on the archive API, which surfaced mostly 2019–2026 Reddit content. LinkedIn was login-walled and not captured. The 2015–2018 arc of practitioner sentiment is therefore carried mainly by Hacker News, which was fully accessible.
- Vendor voices are labeled **[vendor]** where relevant (Mito founders, PandasAI author, Flowfile founder). They are not treated as independent evidence of pain, but several vendor comments contain firsthand user observations worth keeping.

---

## Timeline — the practitioner-voice arc

| Year | Event (practitioner voice, not press) |
|---|---|
| 2014 | NYT "data janitor work" article circulates the 50–80% factoid; HN commenters: cleaning is "not tracked nor reproducible… people just overwrite the bad data in place." *(context, pre-window)* |
| 2015 | **Etleap (YC W13) launches as "a cloud service for easy data cleaning"** — the first cleaning-as-product bet; 5 comments, foreshadowing how hard this market is. CrowdFlower 2015: 66.7% cite cleaning as most time-consuming (via Dodds). |
| 2016 | CrowdFlower 2016: **60% cleaning + 19% collecting** — the origin of the conflated "80%" meme (via Dodds). |
| 2017 | Kaggle CEO Anthony Goldbloom's **"80% cleaning / 20% complaining about cleaning"** quip lands on HN. Wes McKinney publishes "Things I Hate About Pandas" (Apache Arrow); HN consensus: "the problem with pandas is the confusing and hard-to-remember python API." |
| 2018 | **Joel Grus, "I Don't Like Notebooks" (JupyterCon)** — 312-pt HN thread: hidden state, out-of-order execution, "Wall of Madness" war stories. The pro-notebook side answers via the Nature-adjacent "Why Jupyter is the notebook of choice" (606 pts). |
| 2019 | Alteryx-era peak complaints: "Alteryx is super expensive and can be replaced with Jupyter Lab and Python." Kaggle 2018 survey shows lower real numbers (~11% gathering + 15% cleaning). |
| 2020 | **Leigh Dodds debunks the 80% factoid with primary surveys.** CHI paper "What's wrong with computational notebooks?" (377-pt thread): users literally spec checkpoint-per-cell + rollback. "Excel warriors" thread (258 pts): IT lockdown + Excel-as-cleaner-for-garbage-DBs. |
| 2021 | **Mito (YC S20) launches** spreadsheet→pandas codegen: telemetry distrust on HN, point-and-click-ceiling debate, "they'd always use Excel for small datasets" (vendor observation). Data scientist exits the field: "I wasn't actually doing any data science." |
| 2022 | Consolidation & disillusion: **Alteryx buys Trifacta (~$400M); DataRobot employee rebellion.** HN dissects a no-code ML study ("magic behind the curtain"). r/datascience asks "Can you specialize in data cleaning?" (74 pts). |
| 2023 | **LLM era arrives:** "ChatGPT and Code Interpreter = Magic" (313 pts); the "code we can inspect, not black-box conclusions" pattern is articulated; PandasAI launches (author admits hallucination risk); Hex Magic launches; Mito demos "Verify LLM Generated Code with a Spreadsheet"; "Natural language is the lazy user interface" (311 pts) counters NL hype. |
| 2024 | "Notebooks Are McDonalds of Code" (146 comments). Pyoneer "Excel to Python Compiler" (ex-Mito founders); "locked down IT" named as the Excel-preserving force. Study: **94% of business spreadsheets contain critical errors** (phys.org). FireDucks "Pandas but Faster" (398 pts). |
| 2025 | "Ask HN: Data engineers, what sucks?" names **silos/permissions the top pain**. "Ask HN: Are you comfortable uploading sensitive data to ChatGPT?" documents privacy-refusal workarounds. TaxCalcBench: frontier models "wildly wrong" on computation. AI eats the junior grind (cleaning). |
| 2026 | Post-hype realism: "I don't think AI will make your processes go faster" (680 pts; "90% of tokens cleaning up junk"); r/datascience's **"Why is data cleaning hard?"** reframes cleaning as reality-alignment needing dictionaries + provenance + contracts; "Pandas Should Go Extinct" (LLM agents default to pandas); Databricks Genie Code adoption + "bad practices into production" critique; startups pivot to **"cleaning up after agents."** |

---

## Findings by theme

*All quotes verbatim; `[…]` = truncation. Full text, pain-point tags, and per-finding implications in the JSON. IDs match `02_reddit_practitioners.json`.*

### A. Time spent cleaning — the factoid and the lived experience

- **F1 (2017, HN)** The canonical quip, from Kaggle's own CEO: *"As the saying goes, 80% of data science is cleaning the data and 20% is complaining about cleaning the data."* — antgoldbloom (Kaggle CEO) · https://news.ycombinator.com/item?id=15589009
- **F2 (2018, HN)** *"90% of data science time is spent sourcing and then cleaning the data. 10% is spent preparing and delivering reports to stakeholders. The ML time is a rounding error. The job in which you are magically given a pristine dataset and can just tweak ML models all day doesn't exist."* — gaius · https://news.ycombinator.com/item?id=17102602
- **F3 (2019, HN)** Startup consultant: *"Literally 80% of my time is cleaning data and coding up basic ML for their excel spreadsheets :)"* — henripal · https://news.ycombinator.com/item?id=19647202
- **F4 (2022, HN)** *"…easily 80% of my time is spent on finding, cleaning, formatting, and studying data. Building the model is almost trivial if you take the time to get your data in the right shape."* — causi · https://news.ycombinator.com/item?id=31830645
- **F5 (2022, HN)** *"Data scientists like to quip that 80% of the job is data cleaning… the data scientists themselves would often much rather have data engineers and dev ops people involved."* — nerdponx · https://news.ycombinator.com/item?id=25777536
- **F6 (2020, blog)** The counterpoint, with receipts: Leigh Dodds traces the factoid to CrowdFlower (2016: 60% cleaning + 19% collecting; 2017: 51%; Figure Eight 2019: 73.5% spend 25%+ time; Kaggle 2018: ~11% gathering + 15% cleaning) and calls it "a bullshit statistic" — while noting friction with data can be *useful* (it forces understanding). — http://blog.ldodds.com/2020/01/31/do-data-scientists-spend-80-of-their-time-cleaning-data
- **F7 (2014, HN)** *"…the data cleaning is often not tracked nor reproducible. […] So many people just overwrite the bad data in place."* — dj-wonk (on the NYT janitor-work piece) · https://news.ycombinator.com/item?id=8191445
- **F72 (2026, Reddit)** Juniors put it in one line: *"in real job you spend 80% time just fixing messy data and begging someone for access."* — Front_Swordfish5661, r/datascience · https://www.reddit.com/r/datascience/comments/1v7pjli/-/ozzw45t
- **F73 (2023, Reddit)** Student panic (78 pts): *"I am too slow at data cleaning. It takes me more than a week to start actual EDA and months to finish the whole model fitting proc[ess]"* — swb_rise · https://www.reddit.com/r/datascience/comments/104nmtj/
- **F74 (2023, Reddit)** *"I'm in my first project and the data cleaning process is taking sooo long, it is ok?"* (57 pts) — LaiqianDS · https://www.reddit.com/r/datascience/comments/12lnxaw/
- **F75 (2022, Reddit)** *"I keep reading here that cleaning is 90% of the job on this sub and I was chill cause I am good at pandas. As it turns out I am only good at pandas…"* — dsorez · https://www.reddit.com/r/datascience/comments/z7no28/
- **F76 (2026, Reddit)** *"We all know the (true) adage that DS is 80% data cleaning (or more), but it should still involve a significant amount of ML."* — bmwilly · https://www.reddit.com/r/datascience/comments/1vx150x/-/p5nby14
- **F77 (2026, Reddit)** Student received wisdom: "sometimes cited as 60-80% of project time" — No-Law7453 · https://www.reddit.com/r/datascience/comments/1wfsve7/-/pa8izov
- **F78 (2026, Reddit)** *"I hate cleaning data. […] The dataset is full of ratings where users submitted unofficial region names, or sometimes just a village name written on the bottle. I still haven't fi[xed it]"* — DA_Musik (wine-region fuzzy-matching saga) · https://www.reddit.com/r/datascience/comments/1u4ew5n/-/ornwa26
- **F93 (2022, Reddit)** The community asks whether cleaning is its own speciality: "Can you specialize in data cleaning?" (74 pts) — https://www.reddit.com/r/datascience/comments/yjkjlx/

### B. Data access / gatekeeping — the hidden bottleneck

- **F9 (2025, HN)** The taxonomy that ranks access first: *"Things that prevent you from starting the job. Org silos, security, and permissions — Things that prevent you from doing the job. This is primarily data cleaning. — Things that make the job more difficult. This involves poor tooling…"* — clejack · https://news.ycombinator.com/item?id=44308996
- **F10 (2025, HN)** *"Org silos, security, and permissions' - this is usually the largest single time sink on any project that needs production data. […] teams (understandably) are usually not willing to hand out direct read access to their databases…"* — daemonologist · https://news.ycombinator.com/item?id=44310390
- **F11 (2025, HN)** *"Everything around auditing and pedaling permissions in my mid sized company snowflake account is a gigantic pain in the neck."* — faxmeyourcode · https://news.ycombinator.com/item?id=44352175
- **F12 (2025, HN)** *"having db access would make my life so much easier."* — ahahs · https://news.ycombinator.com/item?id=44313147
- **F15 (2025, HN)** *"I need a PO for data. We usually don't have dedicated PO for data products so we have to do all the requirement findings by ourselves."* — ferguess_k · https://news.ycombinator.com/item?id=44311038
- **F16 (2019, HN)** *"Unless you hire expensive data engineers, you can't do this type of work reliably. You can stick things together with expensive GUI oriented prep too[ls]"* — kfk · https://news.ycombinator.com/item?id=20148660
- **F86 (2026, Reddit)** *"cross-team dependency being the real bottleneck. Waiting for business context or system knowledge slows everything down."* — ShadowfaxAI · https://www.reddit.com/r/datascience/comments/1qsxuaa/-/o3yawux
- **F96 (2026, Reddit)** The yearning underneath: *"Information is currency, and being able to get it yourself instead of waiting for someone else makes a huge difference. Sometimes you have a hunch and want to check it against some data."* — sparkica, r/analytics · https://www.reddit.com/r/analytics/comments/1ww2irh/-/phwrq5e

### C. Notebooks — hidden state, reproducibility, version control

- **F17 (2018, HN)** *"The 'super helpful notebook' ended up being nicknamed 'The Wall of Madness'. Tons of weird out of order errors, #DONT RUN BELOW THIS LINE WITHOUT TALKING TO JIM, etc."* — Fomite (Grus JupyterCon thread) · https://news.ycombinator.com/item?id=17857149
- **F18 (2018, HN)** Two years later, nothing regenerable: *"DS: No I did this 2 years ago I don't know what version of Python or any of the lib[raries]"* — jackgolding · https://news.ycombinator.com/item?id=17857231
- **F19 (2018, HN)** *"version controlling notebooks is horrible - try diffing a big json mess that mixes input and output."* — pablobaz · https://news.ycombinator.com/item?id=17857340
- **F20 (2018, HN)** *"The thing that I don't know any good way to deal with is cached state during development. If I have to get data that takes 15 minutes to query…"* — imh · https://news.ycombinator.com/item?id=17857500
- **F21 (2020, HN)** Users handing us the spec: *"I want a notebook where causality can only flow forward through the cells. I hate notebook time-loops where a variable from a deleted cell can still be in scope. 1. Checkpoint the interpreter state after every cell execution. 2. If I edit a cell, roll back to the previous checkpoint…"* — moultano · https://news.ycombinator.com/item?id=22165074
- **F22 (2020, HN)** *"the natural mental model for them is a spreadsheet mental model, not a REPL mental model."* — fryguy · https://news.ycombinator.com/item?id=22165350
- **F23 (2018, HN)** Even defenders: *"In Jupyter, I do a 'restart kernel and run all cells.' While it's not to the level of test driven development, it catches the worst of the issues."* — analog31 · https://news.ycombinator.com/item?id=18350196
- **F24 (2024, HN)** *"Notebooks are primarily a _teaching_ tool, not code or an experimentation interface… it's really bizarre to me that people use them for exploratory data analysis."* — jofer ("Notebooks Are McDonalds of Code") · https://news.ycombinator.com/item?id=40675791
- **F25 (2026, Reddit)** *"A jupyter notebook is a knotted up mess of JSON."* — therealtiddlydump · https://www.reddit.com/r/datascience/comments/1swe3u8/-/oifvb9a
- **F26 (2026, Reddit)** *"jupyter notebooks are basically where reproducibility goes to die"* — Sweatyfingerzz · https://www.reddit.com/r/datascience/comments/1rluz2r/-/oa0jkxr
- **F27 (2022, HN)** *"I hate jupyter notebooks with a passion. I'm generating beautiful html/pdf reports with a simple bashscript…"* — tpoacher · https://news.ycombinator.com/item?id=31917898
- **F90 (2026, Reddit)** Databricks variant: *"The only advantage of Databricks is that it allows for putting bad practises into production. Such as: scheduled notebooks as workflows, ungoverned data in object storage with any sort of lineage nor metadata, uncommited code that barely gets version control"* — RandomForest42 · https://www.reddit.com/r/datascience/comments/1tyqupv/-/oq5aaqw
- **F91 (2026, Reddit)** But consolidation wins hearts: *"I've completely moved out of my local IDE now that Genie Code is built right in… the Databricks notebooks are pretty much all I need"* (+ a 115-pt parent comment: "You can do all your notebooks in databricks no problem") — https://www.reddit.com/r/datascience/comments/1tyqupv/-/oq5rbdn

### D. pandas — loved as infrastructure, hated as UX

- **F28 (2017, HN)** *"the problem with pandas is the confusing and hard-to-remember python API."* — Myrmornis (McKinney/Arrow thread) · https://news.ycombinator.com/item?id=15347201
- **F29 (2017, HN)** *"pandas is a great example of data science code at its best and its worst… every object and every function allows for way too many variations in input options and therefore about 20 conditional statements."* — pmart123 · https://news.ycombinator.com/item?id=15342068
- **F30 (2017, HN)** Memory wall: 5–6GB CSV → *"usage of the python process alone increased to 35GB"* on a 32GB machine — pleasecalllater · https://news.ycombinator.com/item?id=15342874
- **F31 (2021, HN)** *"I can't count how many times I've had to open the merging section of the pandas docs. Great library but I find a lot of it unintuitive and hard to commit to memory."* — kmckiern (on Mito's launch) · https://news.ycombinator.com/item?id=26381090
- **F32 (2025, HN)** *"I pretty much consider anyone who likes it to have Stockholm syndrome."* — kelipso · https://news.ycombinator.com/item?id=46133305
- **F33 (2026, HN)** *"The pandas API is awful, but it's kind of interesting why. It was started as a financial time series manipulation library ('panels') in a hedge fund…"* — sweezyjeezy ("Pandas Should Go Extinct") · https://news.ycombinator.com/item?id=47627226
- **F34 (2026, HN)** The graduation curve: *"People typically start with Excel and graduate to Pandas somewhere in the GB range… then they start hitting memory issues, slow computation, or become frustrated with Pandas' baroque API."* — sjtrny · https://news.ycombinator.com/item?id=49668390
- **F35 (2026, HN)** LLMs entrench it: *"Claude loved pandas… I had to keep reminding it to use polars instead."* — sbinnee · https://news.ycombinator.com/item?id=49669552
- **F36 (2026, HN)** The defense: *"Pandas served us, for a lot of time and was the de-facto library for Data Scientists… Polars was a rewrite following best practices learnt while working with Pandas."* — fithisux · https://news.ycombinator.com/item?id=49670911

### E. No-code / AutoML — overpromise, opacity, price

- **F37 (2021, HN)** The ceiling, precisely stated: *"with point-and-click, simple things are simple, medium things are quite hard and complex things are nigh-impossible. With code-based tools… complex things are only a little harder still."* — rich_sasha · https://news.ycombinator.com/item?id=26391234
- **F38 (2022, HN)** *"there's a lot of magic going on behind the curtain with Canvas that is not being exposed. The data handling is all automated, so it's hard to tell what was done to improve its use of the data set with missing data…"* — weego · https://news.ycombinator.com/item?id=32494801
- **F39 (2022, HN)** *"This is a very dangerous article as it tries to make an argument that a person with minimum to no training can start to run these black box systems."* — CarbonCycles · https://news.ycombinator.com/item?id=32496481
- **F40 (2019, HN)** *"Alteryx is super expensive and can be replaced with Jupyter Lab and Python"* — kfk (an analytics manager using Alteryx daily) · https://news.ycombinator.com/item?id=19938345
- **F41 (2022, HN)** *"this pretty thankless work: - cleaning up dodgy data - cleaning up behind low code data pipelines and other painful integration work with systems that suck…"* — wokwokwok · https://news.ycombinator.com/item?id=32480623
- **F42 (2026, HN)** What visual tools never gave him: *"being able to click any step in a pipeline and immediately see what my data looked like. That frustration turned into Flowfile"* — edwardeechoud **[vendor, ex-Alteryx DE]** · https://news.ycombinator.com/item?id=46887338

### F. Excel — why it never dies (three mechanisms + silent corruption)

- **F43 (2020, HN)** Excel as the cleaner of last resort for garbage databases: *"My Excel skills were necessary because of garbage in databases. I could sit at my desk; extract a data-dump of 50k rows of data; locate the fuzzy matches…"* — OzCrimson · https://news.ycombinator.com/item?id=24812255
- **F44 (2020, HN)** *"Try deploying python apps in corporate environments with fairly locked down machines to non-programmers… and then compare this with just emailing someone an excel spreadsheet."* — robscallsign · https://news.ycombinator.com/item?id=24811919
- **F45 (2020, HN)** *"the joke is that Excel is the best BI tool. My job starts after the new platform has delivered 33% of the functionality required. The rest of the functionality is in the Cobol system."* — mmsimanga · https://news.ycombinator.com/item?id=24812133
- **F46 (2020, HN)** Silent corruption: *"Excel will automatically convert a string like '2-4' to '02-Feb' upon opening a CSV file. No import options appear… If you then save the file it then uses that new string."* — n4r9 · https://news.ycombinator.com/item?id=24814477
- **F47 (2020, HN)** Folk lineage: *"I save off copies of emails (.msg) and create a Sources folder for these, spreadsheets, and I'll even do a screen capture if I have to login to some system and pull the data myself."* — conductr · https://news.ycombinator.com/item?id=24813806
- **F48 (2024, HN)** *"the corporate environments that are building big hairy excel files probably have locked down IT where running python is a difficult thing to do."* — kingkongjaffa · https://news.ycombinator.com/item?id=40458713
- **F108 (2024, HN)** On the 94%-errors study: *"The problem with Excel is that whilst it's an easy development environment, and a vastly flexible one, it's absolute death to debug."* — dredmorbius · https://news.ycombinator.com/item?id=41239351 (study: https://phys.org/news/2024-08-business-spreadsheets-critical-errors.html)
- **F64 (2026, Reddit)** The top-scored quote of this lane (122 pts): *"I build these dashboards and provide insights but everyone still wants an excel export 'so they can play around with the data'."* — aldwinligaya · https://www.reddit.com/r/datascience/comments/1vx150x/-/p5l78lb
- **F65 (2026, Reddit)** *"Partly because I have to because that's how stakeholders want their output, but also because it's an incredibly useful tool for getting to understand a dataset. It's tough to beat pivot tables…"* — importantbrian · https://www.reddit.com/r/datascience/comments/1x1i05p/-/petu90s
- **F66 (2026, Reddit)** *"Everyone wants a dashboard until they have a dashboard."* — Casual_AF_ · https://www.reddit.com/r/datascience/comments/1x1i05p/-/petqqpe
- **F67 (2026, Reddit)** Dark humor as spec (40 pts): *"build an incredibly complex solution to solve a question, but then be told it needs to into excel"* — TopKaleidoscope225 · https://www.reddit.com/r/datascience/comments/1x1i05p/-/petnts8
- **F68 (2026, Reddit)** Metric chaos: *"everyone having their own excel sheet with the same metrics but different definitions and figures."* — aw4kee · https://www.reddit.com/r/datascience/comments/1x4dyf4/-/pghc9p2
- **F69 (2026, Reddit)** *"I do most of my work in Python, but then feed it into Excel at the end of the analysis to send to the people who use the data."* — gman1647 · https://www.reddit.com/r/datascience/comments/1x1i05p/-/petuqfi
- **F70 (2026, Reddit)** *"some of these excel sheets I get are abominations. I mean I don't even have enough RAM to load them."* — No_Ant_5064 · https://www.reddit.com/r/datascience/comments/1vx150x/-/p5lyoey
- **F71 (2026, Reddit)** Persona split: *"faang folks have clean data infra handed to them they never had to interrogate a csv that someone 'cleaned' in excel and destroyed all the nulls."* — ExternalComment1738 · https://www.reddit.com/r/datascience/comments/1t76c0v/-/olsq0g1
- **F105 (2018, HN)** The 2018 last mile: *"RStudio > write.table(x, 'clipboard', …) > paste to excel > email data to BA who makes slide[s]"* — uptownfunk · https://news.ycombinator.com/item?id=18380285

### G. LLM era (2023–2026) — what people genuinely praise

- **F52 (2023→2026, HN)** Simon Willison's "oh shit" moment: *"I uploaded a CSV file (of police incidents in San Francisco) and watched it load that into Pandas, show me some charts, then export the data to a SQLite database file for me to download."* · https://news.ycombinator.com/item?id=48417647
- **F53 (2023, HN)** *"the most awesome thing here is the 100MB file upload function… we don't need to endure an arduous back-and-forth… tiny pieces of data"* (padolsey) and *"Instead of having an AI model output some kind of 'black-box conclusion'… it can output code that we can inspect, improve, and learn from."* (YousefED) · https://news.ycombinator.com/item?id=36048491
- **F54 (2023, HN)** *"I needed to do some quick and dirty data analytics on large datasets. Rather than read documentation, I just put the queries i needed in english into chatGPT, and it spit out perfectly working code."* — ldjkfkdsjnv · https://news.ycombinator.com/item?id=35089443
- **F111 (2026, HN)** Boundary-setting praise (oil & gas): *"Some of my job involves messy judgement calls that I would never involve LLMs in, but some of my job boils down to integrating different items of data that exist across documents, drawings and a few databases…"* — iamthemonster · https://news.ycombinator.com/item?id=47150174
- **F109 (2024, HN)** Measured take from a DB researcher: *"Julius.ai is making data analytics easier - just upload some data and ask for some charts and it does an ok job. The problem of going from natural language to SQL is still a far from solved problem."* — jamesblonde · https://news.ycombinator.com/item?id=41302544

### H. LLM era — the trust deficit and privacy wall

- **F55 (2023, HN)** *"LLMs are confidently wrong rather than inquisitive/have an interest in being right. They theoretically have infinite patience, but they really have no patience and accept input at face value."* — 8note · https://news.ycombinator.com/item?id=35320317
- **F56 (2023, HN)** *"I have had the experience of it coming up with what seems like a great solution… only to have the code simply not work. Then it responds: 'You're correct, my previous response had an issue'"* — epistemer · https://news.ycombinator.com/item?id=34558476
- **F57 (2025, HN)** *"For the two I know ChatGPT gave wildly wrong numbers (not even right ballpark)"* — Lionga (TaxCalcBench thread) · https://news.ycombinator.com/item?id=45602557
- **F58 (2026, HN)** The non-coder verification tax: *"I am not a coder so i cant rate the code to know if it's right. I end up running a second model to check the first one's output or testing. That takes time as well :)"* — geopsist · https://news.ycombinator.com/item?id=48177495
- **F59 (2026, HN)** *"about 90% of the work I've had it do (measured in time and tokens) is cleaning up the junk"* — josephg · https://news.ycombinator.com/item?id=48175580
- **F112 (2026, HN)** *"I just spent a few days cleaning up someone's web app they created with Claude Code. There was more than 30k lines of DEAD code… LLMs are not helpful, they make everything worse"* — dakolli · https://news.ycombinator.com/item?id=48170054
- **F60 (2026, HN)** *"PR review and the general state of AI improvement for code is just fu*ing awful"* — usernametaken29 (on the "Daemons" pivot to cleaning up after agents) · https://news.ycombinator.com/item?id=47873744
- **F61 (2023, HN)** PandasAI's own author **[vendor]**: *"It's not the LLM that edits data, but a python script… There are still some potential issues, including hallucinations, that we are taking care of"* — gventuri · https://news.ycombinator.com/item?id=35982527
- **F62 (2025, HN)** *"I wasn't comfortable uploading the CSV with all my transaction data. Instead, I used Qwen3 running locally… to anonymize the data first, and then uploaded th[e sanitized version]"* — tygra · https://news.ycombinator.com/item?id=44937992
- **F63 (2025, HN)** *"Using chatGPT though the company azure accounts is fine, the entreprise Microsoft copilot is fine too, but standard ChatGPT isn't fine."* — speedgoose · https://news.ycombinator.com/item?id=44942181
- **F51 (2021, HN)** Telemetry distrust predates LLMs: *"I don't think I can ever recommend this package to anyone due to the degree of tracking that's present in the code."* (Mito launch; also: "importing it causes a request to be sent to segment.io") — aodj · https://news.ycombinator.com/item?id=26384221
- **F94 (2026, Reddit)** *"Using ChatGPT, this other person is able to bang out docs etc at incredible rate, which looks great to others on the outside. However, if all they are doing is producing AI Slop…"* (49 pts) — Kitchen_Tower2800 · https://www.reddit.com/r/datascience/comments/1rwppwz/-/ob1jqr0
- **F95 (2026, Reddit)** *"chatgpt hallucinating numbers in a real estate deck can get you fired. the citation verification is the only thing that makes ai useful in finance."* — krixyt, r/analytics · https://www.reddit.com/r/analytics/comments/1tpubyh/-/oosyoxf
- **F97 (2026, Reddit)** *"I would like to have a clear base/method to tackle projects, without relying on Claude."* — Ok-Spinach-978 · https://www.reddit.com/r/datascience/comments/1uomm0g/-/ow1q9eq
- **F98 (2026, Reddit)** 15-year veteran: *"the only advantage I see myself having today is good judgement and getting to the right question _faster_… this is the week I got freaked out."* — loady · https://www.reddit.com/r/datascience/comments/1ry73eb/-/obcxrwv
- **F99 (2026, Reddit)** *"it exposes bad workflows pretty quickly if your thinking or pipeline is messy, the outputs just g[et worse]"* — Dry-Hamster-5358 · https://www.reddit.com/r/datascience/comments/1se5c6i/-/of3nc87
- **F101 (2026, Reddit)** Compliance persona: *"where passing confidential financial data is a strict no-no"* — MortalApps · https://www.reddit.com/r/datascience/comments/1t32duy/-/ol5d2f1
- **F102 (2026, Reddit)** *"the best fix is making them present a basic plot of the raw data and explain the calendar anomalies before they're allowed to touch a complex model."* — Defiant_Community_72 · https://www.reddit.com/r/datascience/comments/1upl6er/-/owoyg6s
- **F103 (2026, Reddit)** Deskilling angst: *"another went 'oh it's not that hard you can do that stuff with ChatGPT!'"* — alilacqueen94 · https://www.reddit.com/r/analytics/comments/1t624f3/-/okiv1co
- **F110 (2025, HN)** *"AI is eating the boring tasks juniors used to grind: data cleani[ng]"* — alexgotoi · https://news.ycombinator.com/item?id=46292707

### I. Cleaning as a reality-alignment problem — the 2026 synthesis thread

*(r/datascience, "Why is data cleaning hard?", 2026 — the single richest community thread found this cycle)*

- **F79** *"it's usually not a data problem, it's a reality problem… that context almost always lives with ops, finance, or IT, not in the dataset."* — Slow_Tap_2885 · https://www.reddit.com/r/datascience/comments/1qsxuaa/-/o42elbq
- **F80** *"the biggest weakness is an unwillingness to spend time understanding your data set. You have to spend time either building or looking through a data dictiona[ry]"* — Parking_Two2741 · https://www.reddit.com/r/datascience/comments/1qsxuaa/-/o2ytagn
- **F81** *"humans aren't machines and if your data source requires human input, dirty data is a guarantee… Data capturing is more of an afterthought"* — orz-_-orz · https://www.reddit.com/r/datascience/comments/1qsxuaa/-/o2ywr0q
- **F82** *"data provenance. Don't just look at the data and think it is dirty, and replace it… NEVER just replace the old data with what you e[xpect]"* — Wallabanjo · https://www.reddit.com/r/datascience/comments/1qsxuaa/-/o401mj8
- **F83** *"cleaning is always reactive… the thing that actually makes a dent is pushing validation closer to the source: column-level contracts, schema tests on ingest, making the producing team o[wn it]"* — MandrillTech · https://www.reddit.com/r/datascience/comments/1qsxuaa/-/o3oub99
- **F84** *"the hardest part is not the technical work - it is that reality itself is ambiguous and nobody fully owns the definition of what correct means for a given field."* — DaxyTech · https://www.reddit.com/r/datascience/comments/1qsxuaa/-/o5qh3vi
- **F85** *"pressure to deliver a finished product, so people simply have to stop, call it good enough, and move on."* — trentsiggy · https://www.reddit.com/r/datascience/comments/1qsxuaa/-/o3x7bv0
- **F13 (2025, HN)** *"My biggest pain in a nutshell - the human factor. Believe it or not, people have managed to misspell 'Austria'"* — axegon_ · https://news.ycombinator.com/item?id=44318309
- **F14 (2025, HN)** *"the single most frustrating part of any data-related task isn't the data itself. It's the 'work about the work'"* — PaulShin · https://news.ycombinator.com/item?id=44316608
- **F113 (2025, HN)** Raw-first pattern from a "sql wizard": *"get the data into a sql DB as quickly as possible, no cleaning, no re-shaping. Just a raw dump."* — foobarbaz33 · https://news.ycombinator.com/item?id=42973079

### J. Data-engineering voices (the other side of the wall)

- **F87 (2026, Reddit)** *"Managers don't actually reason about the quality of the data… They just want a number they can take as truth or simply ignore the data."* — HumbleStupidHuman · https://www.reddit.com/r/dataengineering/comments/1xg4cnd/-/19rp3q01ip22o
- **F88 (2026, Reddit)** *"102 dbt models in one PR… review stops being review because nobody can realistically follow every join change, metric shift, and side effect in one pass."* — Fancy_Writer · https://www.reddit.com/r/dataengineering/comments/1veof8v/-/p1nlps9
- **F89 (2026, Reddit)** *"Agents can generate pipeline code, sure. But production systems still need someone who understands data quality, architecture, scaling, failures, cost, lineage, security, all the boring stuff"* — ImaginaryPressure668 · https://www.reddit.com/r/dataengineering/comments/1w7jymc/-/p886sf7
- **F6 (2021, HN)** *"People leave the company all the time and you as a data engineer always end up with their mess which now becomes your responsibility to maintain."* — snidane · https://news.ycombinator.com/item?id=25737604

### K. Platform sprawl, tool churn, careers

- **F92 (2026, Reddit)** *"If you work across Spark, DuckDB, and Postgres you've probably rewritten the same datetime or phone number cleaning logic three different ways."* — nonamenomonet · https://www.reddit.com/r/datascience/comments/1s6bbms/
- **F114 (2026, Reddit)** *"Some great advantages are around reproduceability, scheduling, governance, collaboration… Databricks starts to shine when multiple analyst[s]"* — Latter-Neat-3653 · https://www.reddit.com/r/datascience/comments/1tyqupv/-/oq81xke
- **F104 (2026, Reddit)** *"To them 'rewriting pandas to polars' just sounds like a waste of time since the old excel report still gets generated fine every morning anyway"* — mldraelll · https://www.reddit.com/r/datascience/comments/1w2d07l/-/p6wzslp
- **F106 (2017, HN)** Iteration-speed pain: *"it takes 45 minutes to run… it means you only really get to try 10 things a day."* — syllogism · https://news.ycombinator.com/item?id=13778711
- **F107 (2021, HN)** *"I'm a data scientist by profession, but I wasn't actually doing any data science; I was more of a technical resource."* (why he quit) — mrtranscendence · https://news.ycombinator.com/item?id=28622292
- **F49 (2024, HN, vendor)** Mito/Pyoneer post-mortem signal: *"customers are primarily large finance shops (including some bulge bracket banks…) MMR-wise, we scaled to profitability. PMF-wise, we have not reached this."* — narush · https://news.ycombinator.com/item?id=40459050
- **F50 (2021, HN, vendor)** *"when they had small datasets, they'd always use Excel instead because its so much easier using their interface."* — aarondia · https://news.ycombinator.com/item?id=26378726
- **F115 (2015, HN)** Decade-long context: Etleap (YC W13) launched as "a cloud service for easy data cleaning" in 2015 — 60 points, 5 comments. Cleaning-as-product has been tried and stalled for 10+ years. · https://news.ycombinator.com/item?id=10705041

---

## Ranked pain points (top 10)

1. **Cleaning dominates lived time and is the least-loved discipline** — the "80%" meme outruns survey reality (25–60%+), but every persona repeats it and hates it. (F1–F5, F72–F78)
2. **Data access is the hidden bottleneck** — silos, permissions, and gatekeeping are named the largest single time sink before analysis even starts; "begging someone for access." (F9–F12, F16, F72, F96)
3. **Notebook hidden state & irreproducibility** — out-of-order cells, deleted-cell variables, JSON diff hell; "reproducibility goes to die"; Databricks ships the same anti-patterns at scale. (F17–F27, F90)
4. **pandas ergonomics debt** — confusing API, merge/groupby memorization failure, RAM walls; now fossilized because LLM agents default to pandas. (F28–F36)
5. **Excel refuses to die, via three mechanisms** — stakeholder export demand; locked-down IT; genuine small-data UX superiority — plus silent corruption and undebuggability. (F43–F51, F64–F71, F105, F108)
6. **No-code/AutoML opacity, ceilings, and price** — "magic behind the curtain," nigh-impossible complex things, "super expensive" Alteryx, cleanup debt behind low-code pipelines. (F37–F42)
7. **LLM trust deficit (2023–2026)** — hallucinated numbers ("can get you fired"), confidently-wrong answers, verification tax on non-coders, AI-slop colleagues; the "code we can inspect" pattern is what earns praise. (F52–F61, F94–F95)
8. **Privacy/compliance blocks cloud LLM use** — refusal to upload sensitive data, local-anonymization workarounds, enterprise-vendor-policy as the adoption boundary. (F62–F63, F101)
9. **Missing foundations** — no data dictionary, no provenance, no metric definitions, nobody owns "correct"; cleaning reactive and untracked; deadline pressure shortchanges it. (F7, F47, F68, F79–F85)
10. **Persona-specific strains** — students panic (a week+ before EDA); consultants live in client Excel; enterprise fights IT lockdown; FAANG has clean infra "handed to them"; DEs inherit messes and drown in wide-change reviews. (F73–F74, F3, F48, F71, F88)

---

## Negative findings & honesty notes

- **PandasAI, Julius, Hex Magic have near-zero organic practitioner discussion on Reddit.** Archive comment searches in r/datascience and r/analytics returned 0 matches for each (queried 2026-11-26); the only r/datascience PandasAI post found is a crash report (r/datascience/comments/1emqjc3). These heavily-marketed AI-analyst tools do not register in the practitioner communities' organic discourse — absence-of-evidence, reported as such. HN mentions exist but are sparse (Julius: one measured "ok job" note; Hex: near-zero engagement — its launch posts got 13 and 2 points).
- **No strong verbatim "AI charts lied" quote** was captured; the closest evidence is number-hallucination quotes (F57, F95) and "confidently wrong" critiques (F55).
- **websearch was non-functional in this environment** (0 results across 10 queries including generic ones); `site:reddit.com` harvesting was impossible. Reddit coverage relies on the arctic-shift archive (mostly 2019–2026). LinkedIn could not be accessed.
- **r/MachineLearning and r/sql** body searches returned no cleaning-pain comments (n=100 results scanned; content there is research/meta, not practitioner cleaning) — the cleaning conversation lives in r/datascience, r/analytics, r/dataengineering.
- **Stack Overflow survey commentary threads** yielded no cleaning-specific practitioner complaints in this lane's searches; surveys are assumed covered by the surveys lane.
- Vendor voices (Mito founders ×2, PandasAI author, Flowfile founder) are marked and used only where they contain firsthand user observations or post-mortem signal (F42, F49–F51, F61).

---

## Implications for our platform (max 8)

1. **Sell "reclaim the 80%," with defensible numbers.** The community's own framing (Kaggle CEO quip → 2026 adage threads) is our value prop; cite survey ranges (25–60%+) rather than the debunked 80% to stay credible with senior practitioners who know Dodds' post.
2. **Attack the access bottleneck, not just cleaning.** Silos/permissions are named the *largest* time sink (F9–F12). Governed self-serve ingestion (read-only snapshots, request/approve flows, audit) should be a headline feature — "stop begging someone for access."
3. **The auto data dictionary is the #1 named missing discipline** (F80, F84, F68): auto-generated, human-editable, with per-column owners and pinned definitions — that's the semantic layer teams are asking for.
4. **Notebook anti-patterns are a decade old and users already wrote our spec** (F21, F22, F25–F26): forward-only execution, checkpoint-per-cell, rollback-on-edit, code stored as reviewable text. Don't ship "just another notebook."
5. **The Excel layer is the product's front and back door**: monster-file import without silent type coercion (F46, F70), pivot-speed visual profiling for small data (F50, F65), and verified Excel/CSV export with lineage stamped on delivery (F64, F67, F69). IT-lockdown-proof delivery = browser-only, no install (F44, F48).
6. **LLM architecture: generate code, execute deterministically, verify visibly.** Practitioners explicitly praise inspectable code over black-box conclusions (F53, F61) and explicitly fear hallucinated numbers (F57, F95). /verify must make "this number came from executed, traceable computation" visible — and pin agents to modern, sane codegen targets (F35).
7. **Trust is the wedge with non-coders, who are the largest new user population** (F58): automated verification gates, intervals/quality signals instead of naked point estimates (F87), verification badges as an organizational currency against AI slop (F94).
8. **Privacy posture is a buying criterion, not a settings page** (F62–F63, F101): local/on-prem execution options, built-in anonymization/PII masking, and clear data-handling guarantees — enterprise adoption follows the compliance boundary.
