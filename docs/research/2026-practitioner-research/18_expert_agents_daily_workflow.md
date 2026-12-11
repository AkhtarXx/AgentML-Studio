# Expert Data Agents in Production: The Daily-Task Reality
## Fact-based market research for AgentML Studio positioning (2023–2026)

**Research date:** 2026-12-11
**Scope:** Expert data agents actually deployed for recurring data work; their daily tasks; documented accuracy/adoption numbers; gaps.
**Explicitly out of scope (covered by a parallel agent):** ChatGPT ADA/ChatGPT Data Agent product detail, pandas-ai, LIDA, Hex, Julius, Databricks Genie, Excel Copilot, Tableau Pulse, Snowflake Cortex Analyst, Spider 2.0.

---

## Methodology

- **~10 web searches + ~30 direct page fetches** were performed (search API was heavily rate-limited; primary-source fetching was the main method).
- Tags: **[VERIFIED]** = page fetched and read directly. **[SNIPPET]** = claim drawn from search-result excerpts of named outlets (source named; primary page not fetched).
- Priority given to official docs, GitHub repos, benchmark leaderboards, earnings-related blogs, and major-press primary interviews (BBC, TechCrunch, Bloomberg-attributed quotes).
- Where a claim could not be traced to a primary source, it is marked **UNVERIFIED**.
- Deliberate corrections made during research: the IBM hiring-pause story is from **May 2023** (not 2024); the Klarna "700 agents" claim is from the **Feb 27, 2024 press release**; the reversal came in **May 2025** (Bloomberg interview).
- Coverage gaps due to blocked/failed access: ServiceNow (servicenow.com returns 403 to fetcher; Now Assist adoption numbers NOT verified), Klarna.com (403; press release verified via multiple secondary quotes), "Pulley"/"Fermi" supply-chain agents (search rate-limited; **UNVERIFIED — no documented production agent found in this session**), BloombergGPT/Bloomberg AI tooling (not verified in this session).

---

## Findings

### A. Text-to-SQL agents and their ecosystem health

#### F1. Vanna — the most-starred open-source text-to-SQL project was archived in March 2026
- **Year:** 2026 (archived Mar 29, 2026); project active 2023–2026.
- **Source:** GitHub repository vanna-ai/vanna — **[VERIFIED]**
- **URL:** https://github.com/vanna-ai/vanna
- **Evidence:** "This repository was archived by the owner on Mar 29, 2026. It is now read-only."
- **Adoption:** 23.8k stars, 2.6k forks, 972 commits, MIT license. Vanna 2.0 (2026) was a full rewrite: agentic retrieval, user-aware permissions, row-level security, audit logs, streaming tables/charts, `<vanna-chat>` web component, FastAPI server. Tagline: "Accurate Text-to-SQL Generation via LLMs using Agentic Retrieval."
- **What it did daily:** let teams embed a chat-with-your-database UI; RAG over trained question/SQL pairs; enterprise security features in 2.0.
- **Gaps:** No published accuracy benchmark ever appeared — a community discussion from Aug 2024, "Where can I see public LLM benchmarks using Vanna?", remained unanswered **[VERIFIED]** (fetched discussions page). 226 open issues; community Q&A continued unanswered into Feb–Mar 2026 before archiving; the commercial site vanna.ai was unreachable at fetch time. Reason for archiving (acquisition/sunset) is **UNVERIFIED**.
- **Implication for AgentML:** the default open-source text-to-SQL layer that many teams built on is gone; displaced teams need a maintained substrate with *measured* accuracy — not another chat wrapper.

#### F2. Dataherald — early open-source NL-to-SQL engine, unmaintained since July 2024
- **Year:** 2024 (last commit Jul 11, 2024).
- **Source:** GitHub repo Dataherald/dataherald commits page — **[VERIFIED]**
- **URL:** https://github.com/Dataherald/dataherald/commits/main
- **Evidence:** Last commit "Add documentation for environment variables of engine. (#519)" — July 11, 2024.
- **Adoption:** 3.7k stars, 263 forks, 936 commits, Apache-2.0. Engine + enterprise API layer + admin console + Slackbot.
- **What it did daily:** API answering plain-English questions over relational data; "Allow business users to get insights... without going through a data analyst."
- **Gaps:** No commits in 2.5 years; company site dataherald.com unreachable (fetch failed). Corporate fate **UNVERIFIED** (no acquisition announcement traced).
- **Implication for AgentML:** the 2023–24 generation of standalone "NL-to-SQL engine" startups largely did not survive as independent products; consolidation favors platforms with verification and governance.

#### F3. WrenAI — the active successor: governed "GenBI for AI agents" (18.5k stars)
- **Year:** 2024–2026 (2,800 commits, actively shipped Nov 2026).
- **Source:** GitHub repo Canner/WrenAI + getwren.ai blog — **[VERIFIED]**
- **URL:** https://github.com/Canner/WrenAI ; https://www.getwren.ai/blog
- **Evidence:** "Your agents generate governed SQL, deploy dashboards, and keep business definitions in Git, across 22+ data sources."
- **What it does daily:** governed text-to-SQL via an MDL semantic layer + "AI context layer" (glossary, metric definitions, vetted question→SQL pairs) consumed by Claude Code, Cursor, Codex, MCP clients; `wren ask` / `wren query` CLI; agent-built dashboards deployed to Vercel; Git-synced business definitions; ChatGPT App Directory and Claude dashboards integrations (Oct 2026); embedded analytics demos for capital markets, retail, healthcare, insurance (Oct 2026).
- **Documented positioning:** "Correct instead of confidently wrong" — schema-aware retrieval, dry-plan validation, row limits, value profiling, structured errors. Open-core: OSS Apache-2.0; commercial = row/column security, dashboards, audit (Wren AI Cloud / Enterprise Plus).
- **Gaps:** accuracy claims are architectural ("correctness primitives"), not a published number; their "spodbtify_ab" evals folder is internal/undocumented. Sept 17, 2026 post admits the whole industry's hard part is context + verification, not models.
- **Implication for AgentML:** the leading open-source competitor has converged on exactly AgentML's thesis — governance + context + reproducibility decide whether the number is right. AgentML's differentiator must be *deterministic gates and measured pass rates*, not just another context layer.

#### F4. DB-GPT — "Open-Source Product for Controlled Data Agents" (20.4k stars)
- **Year:** 2023–2026 (3,466 commits; active Dec 2026).
- **Source:** GitHub repo eosphoros-ai/DB-GPT — **[VERIFIED]**
- **URL:** https://github.com/eosphoros-ai/DB-GPT
- **Evidence:** "From a data question to verifiable queries, analytical reports, and reusable dashboards."
- **What it does daily:** expert plugins for data query, data analysis, SQL optimization, metadata/architecture, financial analysis; Semantic Center with versioned metric definitions; visual workflow editor; scheduled tasks to "replay work or refresh artifacts"; dashboards from plan to board; MCP connectors; 27 datasource types.
- **Documented limitations (their own README):** "Controlled execution is not a guarantee of absolute safety"; "A database catalog entry or connection template is not proof of a working connection"; "Model results do not replace professional review"; "a UI entry or historical demo is not a production-readiness guarantee."
- **Implication for AgentML:** even the largest open-source data-agent platform tells users to independently verify outputs — the verification substrate AgentML provides is the missing piece they each disclaim.

---

### B. dbt Labs AI (2024–2026): Copilot retired, Wizard shipped, and a new eval harness

#### F5. dbt Copilot is no longer sold (Nov 19, 2026) — replaced by dbt Wizard
- **Year:** 2026 (docs last updated Nov 18, 2026).
- **Source:** dbt official docs — **[VERIFIED]**
- **URL:** https://docs.getdbt.com/docs/dbt-ai/copilot-overview ; https://docs.getdbt.com/docs/platform/wizard-overview
- **Evidence:** "Starting November 19, 2026, Copilot is no longer being sold or enabled for new dbt platform accounts."
- **What Copilot automated daily:** "generate SQL, documentation, tests, and semantic models"; metered in actions — Starter 100/month, Enterprise 5,000, Enterprise+ 10,000 per license. Documented limitation: "dbt Copilot doesn't yet support generating semantic models with the latest YAML spec."
- **dbt Wizard (2026, successor):** "AI agent purpose-built for governed data development"; grounded in a dbt Information Schema (lineage, tests, contracts, run results, metric definitions); "Impact awareness — checks upstream and downstream dependencies before you change code"; "Safe validation — compiles and builds changes before review"; Explore mode answers production-data questions "grounded in governed metric definitions." Token-metered from Sept 1, 2026; Wizard in platform = Beta; Desktop/CLI = public preview; MCP support; runs with OpenAI/Anthropic/open-weight models.
- **Gaps:** platform integration is Beta; "Explore mode" for business users inherits the same correctness problem dbt itself admits (see F6). No published accuracy numbers.
- **Implication for AgentML:** the analytics-engineering workflow tool now ships an agent that writes tests/docs/models and validates before review — the "compile-and-verify-before-merge" loop AgentML generalizes beyond dbt.

#### F6. dbt ships "dbt evals" — an experimental harness to test data agents (Dec 2026)
- **Year:** 2026 (docs updated Dec 9, 2026; experimental, v2.1+).
- **Source:** dbt official docs — **[VERIFIED]**
- **URL:** https://docs.getdbt.com/docs/dbt-ai/dbt-evals/overview
- **Evidence:** "dbt evals check that a data agent answers your business users' questions reliably and consistently."
- **How it works daily:** YAML-defined questions + assertions (`data_test`, `classifier`, `llm_judge`) next to dbt models; `dbt eval` spins up a headless dbt Wizard in a read-only sandbox, gets `{"answer", "sql"}`, executes the SQL into a scratch table, and grades rows with deterministic data tests; trials and pass-counts recorded in `dbt_rt.eval_trials`; run locally/CI whenever the project changes.
- **Motivating failure (their own docs):** "Last week, a change to a dbt model made the agent start answering 4. Nobody on the data team noticed until finance did."
- **Gaps:** explicitly experimental, off by default, YAML/API can vanish; harness is always dbt Wizard — "a mock can still differ from the real harness"; dbt Wizard must decline all write actions during trials.
- **Implication for AgentML:** the #1 transformation vendor now treats *evaluating data agents* as core product. This is direct validation of AgentML's thesis — and direct competition if dbt keeps evals inside the dbt garden. AgentML's opening: a production-grade, warehouse-agnostic, deterministic eval substrate with hash-verified fixtures.

---

### C. Text-to-SQL benchmarks beyond Spider: the measured reality

#### F7. BIRD (2023–2026): even the "solved-looking" leaderboard hides a human gap and metadata fiction
- **Year:** 2023 (NeurIPS Spotlight) → 2026 (leaderboard still active Dec 2, 2026).
- **Source:** BIRD-SQL official site + leaderboard — **[VERIFIED]**
- **URL:** https://bird-bench.github.io/
- **Evidence:** 12,751 question-SQL pairs, 95 databases (33.4 GB), 37+ domains; human performance **92.96** EX.
- **Leaderboard reality (fetched Dec 2026):** #1 test EX = **83.40** (AskData, AT&T CDO-DSAIR, Oct 22, 2026) vs human 92.96; GPT-4 baseline 54.89; 2026 frontier baselines on the cleaned New Dev split: GPT-5.5-xhigh 72.55, Claude Opus 4.6 70.15, DeepSeek-R1 60.93, Kimi-K2-Thinking 59.87, GLM-4.7 62.94. Top of leaderboard is dominated by corporate industrial teams (Huawei 2012 Labs, Tencent, Xiaomi, Sber, JD, Kuaishou, Ant Group) — text-to-SQL is now an enterprise-engineering problem, not a prompt problem.
- **Dataset-quality problem (documented by the BIRD team itself):** Nov 13, 2025 release of a "cleaner development split" (bird-sql-dev-1106) after community QC — i.e., years of leaderboard results sat on noisy gold. Sept 2023 note: cleaning alone moved GPT-3.5 from 37.22→42.24 and GPT-4 from 46.35→49.15.
- **Implication for AgentML:** even the flagship static benchmark shows a persistent ~10-point human gap, gold-label noise, and enterprise-heavy winners — daily data work needs per-task verification, not leaderboard extrapolation.

#### F8. The 2025–2026 benchmark wave: LiveSQLBench, BIRD-Interact, BIRD-CRITIC, DII
- **Year:** 2025–2026.
- **Sources:** livesqlbench.ai, bird-bench.github.io news, bird-critic.github.io, bird-interact.github.io — all **[VERIFIED]** (fetched)
- **URLs:** https://livesqlbench.ai/ ; https://bird-bench.github.io/ ; https://bird-critic.github.io/
- **Key numbers:**
  - **LiveSQLBench** (May 2025, BIRD team + Google Cloud; contamination-free, full SQL spectrum incl. CRUD, hierarchical knowledge bases, test cases): Base-Lite initial result — "the SOTA model o3-mini only achieves 44.81% Success Rate." Base-Full v1 (600 tasks, Sep 2025): Gemini 2.5 Pro 28.67 (colloquial) / 35.67 (normal). Large-v1 (Mar 2026): 18 industrial DBs, ~1K columns each, ~84K avg prompt tokens, "Business Rule Drift." **Leaderboard (updated 2026-03-02, Base):** best agent = AntQL 1.1 (Claude Opus 5.5) at **57.00%**; AskRUI 50.33; C3 AI "DIA (Data Intelligence Agents)" 48.00; Claude Opus 4.6 35.50; GPT-5.5 (xhigh) 33.33; GPT-5 25.50; DeepSeek R1 24.50; GPT-4o 15.50. Agent cost: Claude 3.7 Sonnet $0.0619/task (direct) vs **$0.8936/task** (full-context agent) — their documented cost-of-agency data point.
  - **BIRD-Interact** (Jun 2025; ICLR 2026 Oral): interactive text-to-SQL with simulated users/DBA; "Currently, GPT-5 (Med) only achieves 8.67% SR on c-Interact and 17.00% SR on a-Interact of full tasks"; best LLMs 16.33% success on BIRD-Interact-Full (600).
  - **BIRD-CRITIC / SWE-SQL** (Feb 2025; NeurIPS 2025): 600 realistic user SQL-issue tasks across 4 dialects — the daily reality of *fixing* data applications, not writing fresh SELECTs. See F9.
  - **DII v1.0 "Muscle"** (Nov 9, 2026): "500 hard data tasks from 9 benchmarks, each a sandboxed Harbor environment" covering DB QA, analysis/operations, app debugging, user interaction, data science, query optimization, computer use; 200 public + 300 hidden. The BIRD team is now explicitly benchmarking *agent data intelligence in sandboxes* — the same shape as AgentML's harness concept.
- **Implication for AgentML:** on contamination-free, realistic tasks, the best 2026 agents fail ~40–70% of the time (and >90% on hard interactive settings). Anyone claiming text-to-SQL agents "replace analysts daily" is contradicted by the benchmark record. AgentML can publish *its own* deterministic gate pass-rates on LiveSQLBench/DII-class tasks.

#### F9. BIRD-CRITIC: the documented human-vs-agent gap in SQL debugging
- **Year:** 2025 (human scores released Jul 9, 2025).
- **Source:** bird-critic.github.io — **[VERIFIED]**
- **URL:** https://bird-critic.github.io/
- **Evidence:** Human database experts: **78.87** (single-dialect) / **80.00** (Flash); best LLM (o1-preview): **35.5** (Open 570) / 38.5 (Flash).
- **The collaboration number:** the same experts *with* AI tools reached 83.33 (Open), 87.90 (PG), 90.00 (Flash) — "demonstrating the significant potential of human-AI collaboration in SQL problem-solving."
- **What it measures daily:** fixing real user issues in production SQL applications (beyond SELECT: CRUD, schema, performance), i.e., the actual daily work of data engineers.
- **Implication for AgentML:** humans+AI beat AI-alone by 2–2.5x on real SQL debugging. The winning product pattern is verified human-in-the-loop tooling — precisely AgentML's deterministic-gate + replay design. (Follow-ups: BIRD-Critic-SQLite 500 tasks + 3 RL-trained BIRD-Talon/Zeno models, Mar 2026; Effi-SQL 300 slow-fast pairs, Jun 2026.)

#### F10. AT&T's "AskData": a documented enterprise production text-to-SQL system that topped BIRD
- **Year:** 2024–2025 (arXiv:2505.19988, submitted May 26, 2025).
- **Source:** arXiv paper by AT&T CDO/DSAIR + AT&T Labs (Shkapenyuk, Srivastava, Johnson, Ghane) — **[VERIFIED]** (abstract fetched); leaderboard entries verified on bird-bench.github.io.
- **URL:** https://arxiv.org/abs/2505.19988
- **Evidence:** "Text-to-SQL benchmarks such as SPIDER and Bird contain extensive metadata that is generally not available in practice."
- **Production story:** with plain GPT-4o and no specially tuned model, using profiling + query-log analysis + SQL-to-text metadata extraction, they held **#1 on BIRD twice (Sept 2024) and again Mar 11, 2025 through May 2025**; still top-3 at 83.40 test EX as of Oct 2026. Key quote: "the most difficult part of query development lies in understanding the database contents."
- **Gaps:** BIRD has no query logs, so they submitted a profiling-only variant; results depend on auto-extracted metadata quality.
- **Implication for AgentML:** the best-documented production text-to-SQL win came from *data understanding infrastructure*, not model choice. AgentML's versioned data lake + profiling-style preprocessing actions is that layer for the full analytics pipeline.

---

### D. The 2026 industry pivot: OpenAI's Data Agent and the context/verification question

#### F11. OpenAI launched a "Data Agent" in ChatGPT Work (Sept 2026) — and the room asked about verification
- **Year:** 2026 (Sept; Wren AI analysis published Sept 17, 2026).
- **Source:** Wren AI blog reporting OpenAI's launch and Q&A — **[VERIFIED]** (as Wren's account; ChatGPT ADA product details are covered by the parallel agent)
- **URL:** https://www.getwren.ai/post/the-agent-didnt-get-smarter-the-context-did
- **Evidence:** "OpenAI says the internal version already serves more than 3,500 of its own employees across roughly 70,000 datasets."
- **Details per Wren's report:** connects to Snowflake, BigQuery, Redshift, Databricks; internal team "maintains roughly 200 vetted question-SQL-answer pairs, re-running them to catch drift"; OpenAI "still has not published a public accuracy benchmark for the product."
- **The tell (Wren):** every launch-Q&A question was about "context, governance, reproducibility," not the model. Their worked example: "revenue last quarter" = $128,400 without context vs $92,780 with metric definitions — "Both queries are syntactically perfect... Only one of them is what the CFO means."
- **Implication for AgentML:** the frontier lab's own internal recipe is a small *evaluation set re-run against drift* — the exact primitive (hash-verified fixtures, deterministic gates, replay) AgentML productizes. Expect every vendor to need a substrate like this; today they hand-roll it (OpenAI's 200 pairs, dbt evals, Wren's vetted pairs).

---

### E. Finance & accounting agents doing daily close/reconciliation work

#### F12. Numeric — AI close platform turned "Financial Data Platform" with agents + MCP
- **Year:** 2026 (site fetched Dec 2026; "ERP Replacement" launch).
- **Source:** numeric.io — **[VERIFIED]**
- **URL:** https://www.numeric.io/
- **Evidence:** "Numeric provides infrastructure for agents, context-rich reporting, and full visibility into every action."
- **What it does daily:** transaction monitors "flag anomalies pre-close"; automated balance-sheet reconciliation where "your team reviews only the exceptions"; agentic flux analysis pulling detail from payroll/CRM; Numeric MCP server ("Access Numeric directly when working in Claude, ChatGPT"); Agent Builder ("Delegate background tasks to agents, like chasing overdue invoices"); agentic subledgers; App Studio.
- **Vendor-reported customer outcomes:** Brex "33% Reduction in close timeline" / "How Brex reduced time to close from 6 to 4 days"; Public.com "3x Increase in team output" + "shaved 2 days off month-end"; Betterment 22% close reduction; Built "2 FTEs worth of work reduced from billing and revenue work"; **DailyPay "80% Flux first drafts written by AI."**
- **Gaps:** all numbers are vendor-published case studies, not audited; finance remains human-accountable (auditors still required).
- **Implication for AgentML:** month-end close is the *proven* market where "deterministic, gated, exception-only" AI wins. AgentML's harness/gates model fits this segment; the unautomated part is exactly verification of the AI drafts.

#### F13. Ramp — "Agents for every workflow, working 24/7" across 85,000 companies
- **Year:** 2026 (site fetched Dec 2026).
- **Source:** ramp.com — **[VERIFIED]**
- **URL:** https://ramp.com/ ; growth report: https://ramp.com/blog/ramp-customers-grow-revenue-3x-faster
- **Evidence:** "One platform for all of finance. Agents for every workflow, working 24/7." / "85,000 of the world's most ambitious companies growing 3.2x faster than the average American business."
- **What it does daily:** receipt/chase automation ("Stop waiting for people to categorize, review, or approve spend"), policy agents, accounting automation ("eliminates month-end madness"), AI cash matching with "suggestions from AI agents" raising match rates monthly, Ramp for Agents (agentic API), Stack by Ramp ("AI operating system built for today's top finance teams").
- **Verbatim practitioner quotes:** Lauren Feeney, Controller, Perplexity: "Gone are the days of scrambling to chase receipts, manually coding really large data sets. All of that has been automatically addressed throughout the month in real time." Irish Rose, Controller, Eight Sleep: "Closing the books with Ramp is effortless."
- **Gaps:** headline metrics are marketing claims; per-task accuracy unpublished.
- **Implication for AgentML:** the spend-management incumbents have already made "agent does the categorization" table stakes for SMB/mid-market finance; remaining wedge = provable correctness of books, not more automation.

#### F14. Brex — Brex Assistant, Audit Agent, Review Agent
- **Year:** 2025 (Fall Release) — **[VERIFIED]**
- **Source:** brex.com — **URL:** https://www.brex.com/platform/intelligent-finance
- **Evidence:** "Brex's AI agents focus on managing expenses, ensuring compliance, auditing spend, resolving exceptions, and escalating risk for human review."
- **What it does daily:** Assistant writes memos, fetches receipts, files reimbursements; Audit Agent "monitors company expenses according to your internal processes and categorizes potential violations by risk level"; Review Agent "auto-approves low-risk expenses and requests, escalates exceptions"; agents handle "invoice processing, expense matching, journal entry preparation, and month-end reconciliations."
- **Vendor-reported numbers:** "99.7% GL coded", "99% automated" (customer stats displayed without named customer), FAQ claim "98% compliance rates without manual enforcement."
- **Gaps:** those stats are unlabeled on-page; "train agents on your SOPs and they'll get smarter" has no published accuracy/eval methodology.
- **Implication for AgentML:** vendors now assert near-100% automation rates without evidence — an obvious credibility gap a verification-first platform can exploit in procurement comparisons.

---

### F. Healthcare: the evidence-generation agent with human approval gates

#### F15. Atropos Health — ChatRWD / Atropos Evidence Agent (production clinical-data agent)
- **Year:** 2023–2026 (site fetched Dec 2026).
- **Source:** atroposhealth.com — **[VERIFIED]**
- **URL:** https://www.atroposhealth.com/ ; https://www.atroposhealth.com/chatrwd/
- **Evidence:** "You stay in control. Nothing runs until you approve the study design, patient definitions, and data source."
- **What it does daily:** turns plain-language clinical questions into structured PICO studies; translates clinical concepts into standardized-code patient definitions; scores each dataset with "data fitness scores"; runs cohort + causal-inference analysis in "minutes to days"; emits a Prognostogram (question, design, cohorts, outcomes, methods). Also: Alexandria library ("one billion precision evidence findings... 100X more than all published literature"), Evidence Agent surfacing evidence inside clinician workflows, Data Quality Scoring product, GENEVA OS.
- **Documented adoption/quality:** "Every study we have submitted has been published in a peer-reviewed journal"; customer quote from Stanford Health Care CMO Neera Ahuja, MD: "It's scholarly in its nature, accurate in its results, and rigorous in its methodology." Partners: Merck, Novartis (PNH diagnosis model), TD2 Oncology.
- **Gaps:** no per-question accuracy numbers; publication-rate claim covers submitted studies only; success depends on data-fitness of federated sources.
- **Implication for AgentML:** the leading clinical-data agent is built around *approval gates + data-quality scoring + transparent methods* — healthcare is the industry where AgentML's deterministic-gate architecture is not a feature but the product.

*(Aidoc was checked against scope: its production focus is imaging-diagnosis triage, not daily data work — excluded per mission.)*

---

### G. Supply-chain / retail / logistics agents

#### F16. Vooma — production AI agents for freight brokers/carriers, with hard metrics
- **Year:** 2025 (site fetched Dec 2026).
- **Source:** vooma.ai — **[VERIFIED]**
- **URL:** https://www.vooma.ai/
- **Evidence:** "AI workers that email, call, text and log into systems to get your tedious work done, every time, 24/7."
- **What it does daily:** reads inbound quote emails and responds via pricing engines; extracts shipment details from emails/PDFs/spreadsheets and builds loads in the TMS; emails/calls facilities to book appointments; posts to DAT/Truckstop, vets carriers, negotiates rates; monitors shipments and calls drivers; chases PODs for payment.
- **Vendor-reported metrics:** "20 min faster response time; 15% improvement in email quote win rate; 2+ hrs saved per day per rep; 65%+ inbound calls deflected; **90%+ reduction in data errors**."
- **Adoption:** customers include project44, ArcBest, Echo, NFI, Evans, Worldwide Logistics, Sunset Transportation; project44 CEO Jett McCandless: "We piloted nearly a dozen AI partners, and Vooma's product and team stood out."
- **Gaps:** metrics vendor-reported; no independent accuracy audit.
- **Implication for AgentML:** logistics shows agents already do unstructured→structured extraction into systems of record daily; the metric buyers care about is *data-error reduction* — a direct argument for AgentML-style validated pipelines over freeform agents.

#### F17. Kinaxis Maestro — supply-chain planning agents on Azure (Microsoft-documented)
- **Year:** 2026 (Microsoft FY27 Q1 customer blog, Oct 27, 2026).
- **Source:** Judson Althoff (Microsoft commercial CEO) blog — **[VERIFIED]**
- **URL:** https://blogs.microsoft.com/blog/2026/10/27/the-platform-approach-to-becoming-frontier/
- **Evidence:** "generative AI agents act as assistants to ask questions, explore scenarios and automate parts of the planning process."
- **What it does daily:** Maestro "brings together traditionally disparate business data like sales orders, inventory and production capacity with external signals like weather, market shifts and breaking news to give planners a near real-time view"; planners use predictive AI and optimization models to "anticipate demand shifts, evaluate constraints and recommend action."
- **Gaps:** no quantified accuracy; "disruption ripple" decisions remain human.
- **Implication for AgentML:** demand/inventory planning is agent-assisted, not agent-automated — the scenario simulation and drift-detection layer is where deterministic harnesses add value.
- **Coverage note:** named startups "Pulley" and "Fermi" (supply-chain) could not be verified this session (**UNVERIFIED**; searches rate-limited).

---

### H. Marketing / web-analytics measurement

#### F18. Rockerbox — daily marketing measurement is still platform+process, with AI assistance
- **Year:** 2025–2026 (site fetched Dec 2026).
- **Source:** rockerbox.com — **[VERIFIED]**
- **URL:** https://www.rockerbox.com/
- **Evidence:** "$9.89B+ in tracked marketing channel spend"; "$300M+ of dollars saved in wasted ad spend in 2025"; "1.6M+ hours saved across customer marketing teams in 2025."
- **What it does daily:** unified MTA + MMM + incrementality testing on a centralized, SOC2 "Marketing Data Foundation"; cross-method comparison ("See where methodologies align and where they diverge"); pushes analytics-ready datasets to BigQuery/Redshift/Snowflake.
- **Documented case:** Away Travel — "Rockerbox revealed Meta's revenue impact was 6x higher than last-click showed," leading Away to double Meta spend during BFCM; implementation 6–8 weeks "based on data readiness."
- **Gaps:** no autonomous "marketing data agent" verified in this segment; the work is methodology + data foundation; accuracy is methodology-relative (they sell comparing disagreeing methods).
- **Implication for AgentML:** marketing attribution is the domain where "which number is right?" is inherently contested — AgentML's deterministic gates on data prep + test-cell integrity (hash-verified splits!) are the only part anyone can prove.

#### F19. MadKudu has vanished into HG Insights' "agentic GTM" platform
- **Year:** 2026 (observed Dec 2026).
- **Source:** madkudu.com now serves HG Insights content — **[VERIFIED]** (redirect observed directly)
- **URL:** https://www.madkudu.com/ → https://hginsights.com/
- **Evidence:** landing page: "Powering Agentic GTM Revenue with Contextual Intelligence."
- **What HG does daily:** "HG Copilots" (Market Analyzer, Data Studio, Sales Copilot), "HG Agents", "HG MCP Server", GTM data fabric, buyer intent, account scoring; a dedicated "AI / Data Analyst" role page; AWS Marketplace and Clay partnerships.
- **Gaps:** whether this is acquisition or rebrand is **UNVERIFIED** (no press release traced this session).
- **Implication for AgentML:** even lead-scoring tools reposition as "agents running on contextual intelligence" — the term is saturated; substance (verified data tasks) is the differentiator.

---

### I. "Deep research for data teams": AlphaSense, Daloopa, Moody's

#### F20. AlphaSense — the incumbent "AI insights you can trust" for market/competitor research
- **Year:** 2026 (site fetched Dec 2026).
- **Source:** alpha-sense.com — **[VERIFIED]**
- **URL:** https://www.alpha-sense.com/
- **Evidence:** "Trusted by 8,000+ of the world's largest enterprises"; "generate outputs you can trust, with sentence-level citations and no hallucinations."
- **What it does daily:** search across "500+ million premium financial and business documents" (Tegus expert transcripts, broker research, filings, private/public data); Deep Research product; SuperAnalyst MCP ("Decision-grade intelligence, wherever you work"); PowerPoint/Excel add-ins — "Build and iterate on financial models in Excel... every assumption traceable"; competitive-intelligence monitoring for customers like Salesforce and Dow.
- **Third-party validation:** named "the only Leader" in Forrester Wave: Market & Competitive Intelligence Platforms, Q3 2026, "highest possible score across 14 criteria, including Vision, Innovation, Roadmap, and AI Agents."
- **Gaps:** "no hallucinations" is a marketing claim with no published eval; pricing gated.
- **Implication for AgentML:** the "trusted research agent" category leader differentiates on citations + traceability — the same trust primitives, now expected in data work.

#### F21. Daloopa — AI data infrastructure for financial analysts' daily model updates
- **Year:** 2019–2026; TechCrunch profile May 7, 2024; $47M Series C (recent).
- **Source:** TechCrunch profile + funding reports — **[SNIPPET]** (multiple corroborating excerpts; primary pages not fetched)
- **URLs:** https://techcrunch.com/2024/05/07/daloopa-trains-ai-to-automate-financial-analysts-workflows
- **Evidence (founder Thomas Li, ex-Point72, to TechCrunch):** "As a buy-side analyst, I felt the pain of manually sourcing and entering data to build and update financial models."
- **What it does daily:** auto-extracts every reported line item/KPI from filings, transcripts and presentations into Excel models within hours of earnings; every number hyperlinked to its source filing; "Scout" AI Excel agent builds/maintains models; MCP + Fundamentals API feed in-house agents; claims 6,500+ public companies, 13 years of history; third-party review claims "cuts up to 70% of the time building new models" and "saves an average of two hours per ticker" in earnings season; "used by more than 185 of the largest hedge funds, mutual funds, and bulge bracket banks"; raised >$100M total; MCP connector with OpenAI (Yahoo Finance).
- **Documented agent-accuracy comparison (vendor-published "FinRetrieval" benchmark):** "agents achieve approximately 90% accuracy versus roughly 19-20% on public web sources" on Daloopa's structured data.
- **Gaps:** accuracy/coverage numbers are vendor- or affiliate-reviewer-reported; the 90%-vs-19% benchmark doesn't disclose which agent frameworks or task mix.
- **Implication for AgentML:** Daloopa monetizes the substrate insight directly — agents on curated, source-linked data are ~4–5x more accurate than agents on raw web. AgentML's versioned, hash-verified data lake is the same play for the other 7 industries.

#### F22. Moody's decision-grade data via MCP into Copilot Researcher (Microsoft-documented)
- **Year:** 2026 (Althoff FY27 Q1 blog) — **[VERIFIED]**
- **Source/URL:** https://blogs.microsoft.com/blog/2026/10/27/the-platform-approach-to-becoming-frontier/
- **Evidence:** "A single question can synthesize information across credit ratings, company financials, ownership information and physical risk models."
- **What it does daily:** federated MCP connector gives Copilot Researcher/Word/Excel/Teams live Moody's intelligence "without copying or exporting the underlying data."
- **Implication for AgentML:** premium data vendors now ship *agent-access surfaces* as products; the substrate question (which agent outputs can be trusted) moves with them.

---

### J. The general enterprise-agent pattern (Copilot Studio / Agentforce / Agent 365)

#### F23. Salesforce Agentforce — 25,000+ companies; documented resolution rates and documented failure modes
- **Year:** 2024 (launch) → 2026 (metrics page fetched Dec 2026).
- **Source:** salesforce.com product + metrics pages — **[VERIFIED]**
- **URLs:** https://www.salesforce.com/agentforce/ ; https://www.salesforce.com/agentforce/metrics/
- **Evidence:** "25,000+ companies have built, deployed, and accomplished real results with Agentforce"; "3.2B Agentic Work Units completed in Q2" (+97% QoQ).
- **Documented customer numbers:** CVS Health 58% chat containment, 8–12% less time per call (reasoning over "150+ fulfillment substatuses" for 87M members); Live Nation 95% case deflection (300,000+ fan inquiries/yr projected); Canada Goose 89% of routine messaging resolved; Xero 62% of 800,000+ annual cases resolved autonomously; Agibank 70,000 inquiries/month; FAQ: service teams "resolved 50% of inquiries autonomously." UChicago Medicine: 2.5M patient inquiries/yr.
- **Documented accuracy complaints (Salesforce's own customer-tips section):** Safari365 "faced hallucinations, missing guardrails, and technical gaps at first"; Nexo architect: "you won't get good results unless you have clean data" (agent misread crypto help articles); Engine: "When too many similar subagents existed... Agentforce struggled to identify the right customer intent"; Endress+Hauser found "knowledge articles... were outdated," agents gave "weak or wrong answer" until content cleanup; Safari365 "keeps a tight feedback loop. If someone catches a hallucination."
- **2026 product direction (implicit admission):** "Agent Script gives builders precise control to create business-ready agents that deliver reliable results"; Long-Horizon Runtime with human oversight; "A Practical Guide to Reliable AI Agents That Work" (balancing LLM creativity with deterministic logic).
- **Gaps:** AWUs measure activity, not correctness; no published accuracy benchmarks.
- **Implication for AgentML:** at 25K companies, agents are mainstream — and the vendor-documented failure modes (hallucination, intent confusion, stale content, silent bad answers) are exactly what deterministic gates catch. Sell the gate layer to this installed base.

#### F24. Microsoft: enterprise agents at scale (Oct 2026) — Fujitsu, Kohler, Truist, Telstra, BNY
- **Year:** 2026 (FY27 Q1, published Oct 27, 2026).
- **Source:** Judson Althoff, CEO Microsoft Commercial — **[VERIFIED]**
- **URL:** https://blogs.microsoft.com/blog/2026/10/27/the-platform-approach-to-becoming-frontier/
- **Evidence (Fujitsu):** "AI agents are already automating roughly 75% of initial responses and triage for a service desk that receives nearly 300,000 inquiries annually" (Copilot usage >90% of ~100,000 employees).
- **More production numbers:** Volkswagen Copilot to 330,000+ employees; KOHLER Copilot 98% adoption, 3,000+ employee-built agents with "hundreds active daily"; BNY — 300+ AI solutions, "client transaction inquiries resolved 80% faster," plus an AI research capability that "investigates complex data issues... identifies likely root causes" (a data-QA agent in a bank); Telstra Migration Payment Agent — billing reconciliation across legacy platforms, "already supporting more than 272,000 service migrations and delivering recommendations at 95%+ accuracy in production" with human-in-the-loop validation; Truist — "manage, govern and observe more than 13,000 AI declarative agents," every agent has an accountable owner, auto-disabled after 45 days idle, 8,000+ active monthly; Insight Enterprises "has discovered 9,734 agents" via Agent 365; KPMG — Copilot to 276,000 professionals; Manulife — gen-AI supports 110M+ customer calls annually, 30,000+ Copilot seats; Williams — a technician built an anomaly-detector agent, adoption from single digits to >90%.
- **What agents do daily here:** service triage, document review, billing reconciliation, maintenance triage (Rockwell: downtime −33%, learning 9→3 months), technician briefing (TK Elevator, 25,000 technicians/1.4M units), and data-issue investigation (BNY).
- **Gaps:** metrics are customer-reported success stories in a vendor blog; accuracy disclosed in only one case (Telstra 95%+).
- **Implication for AgentML:** enterprises don't have an agent-creation problem anymore (13K+ agents at one bank); they have an agent-governance/verification problem — 9,734 *discovered* agents at one partner implies unmanaged sprawl. AgentML's harness + gates is the control plane for data-work agents.

#### F25. Microsoft 2026 Work Trend Index — the survey base for the human side
- **Year:** 2026 (published May 5, 2026).
- **Source:** Microsoft WorkLab — **[VERIFIED]**
- **URL:** https://www.microsoft.com/en-us/worklab/work-trend-index/agents-human-agency-and-the-opportunity-for-every-organization
- **Evidence:** "86% say they treat AI output as a starting point, not a final answer"; active agents in Microsoft 365 grew "15x year over year (18x in large enterprises)."
- **More numbers:** 20,000 AI-using workers surveyed across 10 countries; 49% of Copilot conversations support cognitive work (analysis/problem-solving) from 100,000+ chats; top human skills = "quality control of AI output (50%)" and critical thinking (46%); only 19% of AI users are in the well-aligned "Frontier" zone; organizational factors drive 2x the AI impact of individual factors (67% vs 32%).
- **The thesis quote:** "the more agents execute, the higher the stakes around human evaluation... the key is to build an evaluation infrastructure that can keep up with agents."
- **Implication for AgentML:** Microsoft's own research names AgentML's category — evaluation infrastructure — as the bottleneck of the agentic enterprise.

---

### K. "We replaced N analysts" — the claim-vs-reality record

#### F26. Klarna: the full arc — 700-agent claim (2024) → cut to 2,000 plan → rehiring humans (2025) → "went too fast" (2025)
- **Years:** 2024–2025.
- **Sources & tags:**
  - **Feb 27, 2024 press release** (Klarna, co-authored with OpenAI) — **[SNIPPET]**, consistently quoted across 5+ independent outlets fetched in search: 2.3M conversations in month one, "two-thirds of its customer service chats," "doing the equivalent work of 700 full-time agents," resolution 11 min → under 2 min, −25% repeat inquiries, 35+ languages, 23 markets, estimated $40M profit improvement in 2024.
  - **BBC (Aug 28, 2024)** — **[VERIFIED]**: https://www.bbc.co.uk/news/articles/c80e1gp9m9zo — "The firm has already cut its workforce from 5,000 to 3,800 in the past year, and wants to reduce that to 2,000 employees by using AI in marketing and customer service"; cuts via "natural attrition" (hiring freeze); interim report: "Our proven scale efficiencies have been enhanced by our investment in AI."
  - **Klarna 2024 annual report via computing.co.uk** — **[SNIPPET]**: "Our AI assistant now performs the work of 700 employees, reducing the average resolution time from 11 minutes to just two, while maintaining the same customer satisfaction scores as human agents."
  - **May 2025 Bloomberg interview (CEO Sebastian Siemiatkowski)** — **[SNIPPET]**, verbatim quote carried by multiple outlets: "As cost unfortunately seems to have been a too predominant evaluation factor when organizing this, what you end up having is lower quality." Also: "Really investing in the quality of the human support is the way of the future for us." Klarna began hiring remote human agents again (students, rural areas, "Uber-type setup").
  - **Sept 10, 2025 (NY listing day, Reuters)** — **[SNIPPET]**: CEO admitted the company went too fast on AI after big job/vendor cuts; a Fortune-attributed figure that the assistant "did the work of over 850 agents in 2025" is **UNVERIFIED** here.
- **What the agent did daily:** customer-service chats (refunds, disputes, payment issues) — **not** analyst/data work.
- **Gaps:** the most-cited "AI replaced a department" case is a customer-service case with unpublished per-conversation accuracy and a documented quality reversal.
- **Implication for AgentML:** the flagship replacement claim in the public imagination isn't about data work at all, and it publicly failed on unmeasured quality. AgentML's "measured, verified" story is the direct answer when buyers ask "how is this different from Klarna's AI?"

#### F27. IBM: the 2023 hiring-pause quote and its 2026 reversal
- **Years:** 2023 (pause) / 2026 (reversal).
- **Sources:** Bloomberg interview (Brody Ford, May 1, 2023) — **[SNIPPET]**, verbatim quote corroborated by computing.co.uk, Al Jazeera, Yahoo Finance, LinkedIn News: "I could easily see 30 percent of that getting replaced by AI and automation over a five-year period" (of ~26,000 non-customer-facing roles ≈ 7,800 jobs); roles vacated by attrition would not be refilled; IBM then had ~260,000 employees and had already cut ~5,000.
- **2026 reversal** — **[SNIPPET/UNVERIFIED detail]**: reports that IBM's Chief HR officer announced tripling entry-level hiring in 2026 for software development, HR and cybersecurity — "all these jobs we're being told AI can do." (Seen only in a commentary video summary; primary summit remarks not traced.)
- **Implication for AgentML:** even the company that announced the most-quoted back-office hiring pause is reportedly re-hiring for the same roles three years later — evidence that unverified replacement claims don't survive contact with operations.

#### F28. TCS: 12,000+ jobs cut "as it deploys AI at scale" (2025)
- **Year:** 2025 (BBC, Jul 28, 2025) — **[VERIFIED]**
- **Source/URL:** https://www.bbc.co.uk/news/articles/cx2p4nqd352o
- **Evidence:** "India's biggest private sector employer TCS... has announced it will cut more than 12,000 jobs at middle and senior management levels" (2% of a 500,000+ workforce), "to make the company 'future ready' as it invests in new areas and deploys artificial intelligence at scale."
- **Context numbers:** TCS statement — "releasing associates from the organisation whose deployment may not be feasible"; staffing-firm CEO: "people managers are being let go while the doers are being kept"; Nasscom: India needs a million AI professionals by 2026, <20% of IT professionals are AI-skilled; ~50,000 industry job losses the prior year (one estimate); graduate intake at IT majors fell from ~600,000 to ~150,000/yr (TeamLease).
- **Implication for AgentML:** at offshoring scale, "AI at scale" is a workforce-structure argument; the unaddressed question is quality measurement of what AI produces — the substrate opportunity is in making AI-scaled delivery *auditable*.

#### F29. Duolingo: "AI-first" memo → 148 AI-built courses in a year → user quality backlash
- **Years:** 2024 (10% contractor cut, Jan 9, 2024) / 2025 (memo Apr 28, 2025; 148 courses Apr 30, 2025).
- **Sources:** TechCrunch — **[VERIFIED]** (Apr 30, 2025 article fetched; Jan 9, 2024 headline verified via TechCrunch search index)
- **URLs:** https://techcrunch.com/2025/04/30/duolingo-launches-148-courses-created-with-ai-after-sharing-plans-to-replace-contractors-with-ai/ ; https://techcrunch.com/2024/01/09/duolingo-cut-10-of-its-contractor-workforce-as-the-company-embraces-ai/
- **Evidence (memo quotes):** "gradually stop using contractors to do work that AI can handle"; "headcount will only be given if a team cannot automate more of their work."
- **The output claim:** "Developing our first 100 courses took about 12 years, and now, in about a year, we're able to create and launch nearly 150 new courses" (von Ahn) — largest content expansion in company history; doubles course count.
- **The complaint (documented):** users argued AI content is "making the app worse with inaccurate and lower-quality content"; some deleted the app. (Later coverage: "Duolingo CEO says controversial AI memo was misunderstood," Aug 17, 2025; backlash "didn't even matter" commercially, Aug 7, 2025 — TechCrunch index **[VERIFIED]**.)
- **Implication for AgentML:** a documented case where AI scaled content volume ~12x while *perceived quality* became the battleground. Volume claims without quality gates trigger backlash; AgentML should lead every pitch with gate pass-rates.

---

## Top 5 AgentML Studio opportunities (ranked, with evidence)

### 1. Be the evaluation substrate for data agents — the category every vendor just admitted it needs
**Evidence:** dbt ships `dbt eval` (deterministic data-test assertions on agent SQL, sandboxed trials; docs Dec 9, 2026 — F6); Microsoft's 2026 Work Trend Index: "the key is to build an evaluation infrastructure that can keep up with agents" (F25); OpenAI's internal Data Agent runs on ~200 re-run vetted question-SQL pairs to catch drift and publishes no accuracy benchmark (F11); WrenAI pivoted its whole product to "context, governance, reproducibility" (F3, F11); dbt's own motivation story is an agent silently answering "4" instead of "3" until finance noticed (F6). All four are hand-rolled, narrow, or experimental. **AgentML's deterministic gates + hash-verified splits + replayable runs are the production-grade, warehouse-agnostic version of what dbt ships as an experimental flag and OpenAI hand-maintains.**
**Why now:** three of these four shipped within the last 6 months of 2026.

### 2. Sell the benchmark-reality gap: agents fail 40–90% of realistic data tasks — so sell *measured* agents
**Evidence:** LiveSQLBench (contamination-free): best agent 57.00% (Claude Opus 5.5-based AntQL, Mar 2026 leaderboard); BIRD-Interact: GPT-5 (Med) 8.67% success; BIRD-CRITIC: best LLM 35.5% vs human experts 78.87% — but humans *with* AI hit 90.00 (F8, F9); even flagship BIRD shows a human gap (92.96 vs 83.40) and needed a post-hoc data cleanup (F7). **No major commercial data agent publishes accuracy (F11, F14, F23).**
**Play:** publish AgentML harness gate pass-rates on LiveSQLBench/DII-style tasks; position the 7 industry harnesses as "the eval suite we run our own agents against." The DII v1.0 "Muscle" release (500 sandboxed data tasks on Harbor, Nov 2026) shows the research world converging on AgentML's exact shape — contribute or co-opt it.

### 3. Own "verified exception-only automation" in finance close & accounting — the one segment with proven AI replacement economics
**Evidence:** Numeric: Brex close 6→4 days, DailyPay "80% flux first drafts written by AI," Built "2 FTEs of work reduced" (F12); Ramp: 85,000 companies, month-end "addressed... in real time" (F13); Brex claims "99.7% GL coded" with no evidence (F14); Vooma's headline metric is "90%+ reduction in data errors" (F16). Buyers in this segment already pay for gated, exception-only agents — and the vendors' unsubstantiated near-100% claims leave a credibility vacuum. **AgentML's ~90 deterministic gates are a drop-in scoring layer for exactly these workflows (reconciliation, flux, anomaly triage).**
**Play:** position AgentML as the audit layer under close agents: every AI-drafted flux/reconciliation artifact stamped by gates, replayable at audit time.

### 4. Win healthcare/clinical with approval-gated data agents — where the leading player already copied your architecture
**Evidence:** Atropos ChatRWD: "Nothing runs until you approve the study design, patient definitions, and data source," data-fitness scoring per dataset, methods-transparent Prognostograms, peer-review as quality proxy (F15). That is human-in-the-loop + data-quality gates — the exact architecture AgentML generalizes. No competitor there publishes per-question accuracy either.
**Play:** for regulated industries (health, banking — cf. BNY's data-issue investigation agent, F24), sell "deterministic gates as the regulatory artifact": every agent output traceable to hashed inputs and replayed rules.

### 5. Market against the "replaced-N-analysts" hype cycle with the receipts
**Evidence:** Klarna: 700-agent claim (Feb 2024) → plan to halve headcount to 2,000 (Aug 2024) → "what you end up having is lower quality," rehiring humans (May 2025) → "went too fast" (Sept 2025) (F26). IBM's 2023 7,800-role pause reportedly reversed into tripling entry-level hiring by 2026 (F27). Duolingo scaled content 12x and ignited a quality backlash (F29). Microsoft's own survey: 86% of AI users treat AI output as "a starting point, not a final answer," and the top human skill is now "quality control of AI output (50%)" (F25).
**Play:** AgentML's brand = the anti-hype position: "no unverified claims; every gate pass-rate is measured, every run is replayable." This is the only defensible counter-narrative in a market where the loudest replacement claim publicly reversed.

---

## Sources (all URLs used or cited)

**Open-source text-to-SQL (fetched):**
1. Vanna repo (archived): https://github.com/vanna-ai/vanna
2. Vanna discussions (no benchmarks, unanswered): https://github.com/vanna-ai/vanna/discussions
3. Dataherald repo + commits: https://github.com/Dataherald/dataherald ; https://github.com/Dataherald/dataherald/commits/main
4. WrenAI repo: https://github.com/Canner/WrenAI
5. Wren AI blog (OpenAI Data Agent analysis): https://www.getwren.ai/post/the-agent-didnt-get-smarter-the-context-did
6. Wren AI blog index: https://www.getwren.ai/blog
7. DB-GPT repo: https://github.com/eosphoros-ai/DB-GPT

**dbt (fetched):**
8. dbt Wizard overview: https://docs.getdbt.com/docs/platform/wizard-overview
9. dbt Copilot (no longer sold): https://docs.getdbt.com/docs/dbt-ai/copilot-overview
10. dbt evals: https://docs.getdbt.com/docs/dbt-ai/dbt-evals/overview
11. dbt docs hub: https://docs.getdbt.com/

**Benchmarks (fetched):**
12. BIRD-SQL site + leaderboard: https://bird-bench.github.io/
13. LiveSQLBench + leaderboard: https://livesqlbench.ai/
14. BIRD-CRITIC: https://bird-critic.github.io/
15. BIRD-Interact: https://bird-interact.github.io/
16. AT&T AskData paper: https://arxiv.org/abs/2505.19988

**Finance/accounting (fetched):**
17. Numeric: https://www.numeric.io/ (incl. Brex/Public.com/Betterment/Built/DailyPay case stats)
18. Ramp: https://ramp.com/ ; growth report: https://ramp.com/blog/ramp-customers-grow-revenue-3x-faster
19. Brex intelligent finance: https://www.brex.com/platform/intelligent-finance

**Healthcare (fetched):**
20. Atropos Health: https://www.atroposhealth.com/ ; ChatRWD: https://www.atroposhealth.com/chatrwd/

**Supply chain / logistics / marketing (fetched):**
21. Vooma: https://www.vooma.ai/
22. Kinaxis (via Microsoft blog): https://news.microsoft.com/source/canada/features/ai/kinaxis-supply-chain/
23. Rockerbox: https://www.rockerbox.com/
24. MadKudu → HG Insights redirect: https://www.madkudu.com/ (→ https://hginsights.com/)

**Research/finance-data (fetched or snippeted):**
25. AlphaSense: https://www.alpha-sense.com/
26. Daloopa (TechCrunch, May 7, 2024): https://techcrunch.com/2024/05/07/daloopa-trains-ai-to-automate-financial-analysts-workflows ; Daloopa MCP/OpenAI connector (Yahoo Finance): https://finance.yahoo.com/news/daloopa-expands-financial-data-model-155500384.html ; FinRetrieval claims (vendor-page summary): https://idp-software.com/vendors/daloopa

**Enterprise platforms (fetched):**
27. Salesforce Agentforce: https://www.salesforce.com/agentforce/ ; metrics: https://www.salesforce.com/agentforce/metrics/
28. Microsoft Copilot Studio blog: https://www.microsoft.com/en-us/microsoft-copilot/blog/copilot-studio/
29. Microsoft agents page: https://www.microsoft.com/en-us/copilot/resources/agents
30. Althoff FY27 Q1 blog: https://blogs.microsoft.com/blog/2026/10/27/the-platform-approach-to-becoming-frontier/
31. Microsoft 2026 Work Trend Index: https://www.microsoft.com/en-us/worklab/work-trend-index/agents-human-agency-and-the-opportunity-for-every-organization

**Workforce-claim case studies:**
32. Klarna press release (Feb 27, 2024) — via corroborating quotes in: https://agora-intelligence.com/en/blog/saga-klarna-ai-customer-service-2024 ; https://www.centerconsulting.com/ai-library/facts/klarna-ai-700-agents ; https://www.techspot.com/news/107881-klarna-hiring-humans-again-ai-replacements-fail-deliver.html ; https://www.computing.co.uk/news/2025/ai/meat-back-on-the-menu-as-klarna-rows-back-on-ai **[SNIPPET]**
33. BBC — Klarna cuts plan (Aug 28, 2024) **[VERIFIED]**: https://www.bbc.co.uk/news/articles/c80e1gp9m9zo
34. Klarna May 2025 Bloomberg interview quotes **[SNIPPET]**: https://www.mayrian.com/insights/klarna-said-ai-could-do-the-work-of-700-agents ; https://indusai.academy/blog/klarna-ai-customer-service-case-study
35. IBM May 2023 Bloomberg interview **[SNIPPET]**: https://www.computing.co.uk/news/4113200/ibm-ceo-office-roles-disappear ; https://www.aljazeera.com/economy/2023/5/3/ibm-to-freeze-hiring-as-ceo-expects-ai-to-replace-7800-jobs
36. BBC — TCS cuts (Jul 28, 2025) **[VERIFIED]**: https://www.bbc.co.uk/news/articles/cx2p4nqd352o
37. TechCrunch — Duolingo AI courses + memo (Apr 30, 2025) **[VERIFIED]**: https://techcrunch.com/2025/04/30/duolingo-launches-148-courses-created-with-ai-after-sharing-plans-to-replace-contractors-with-ai/
38. TechCrunch — Duolingo contractor cut (Jan 9, 2024): https://techcrunch.com/2024/01/09/duolingo-cut-10-of-its-contractor-workforce-as-the-company-embraces-ai/

---

### Known gaps in this research (honesty ledger)
- **ServiceNow AI (Now Assist/agents):** servicenow.com blocks fetching (403); adoption numbers not verified this session.
- **BloombergGPT / Bloomberg AI tooling:** not verified this session (no primary page fetched).
- **"Pulley" / "Fermi"** (supply-chain agent startups from the task brief): no documented production agent found before search quota ran out — **UNVERIFIED**.
- **Klarna "850 agents in 2025"** (Fortune-attributed) and **IBM's 2026 hiring-reversal specifics**: seen only in secondary summaries — treat as **UNVERIFIED**.
- **Daloopa accuracy/adoption specifics** (99% accuracy, 185 customers, FinRetrieval 90%-vs-19%): vendor- or affiliate-published, not independently verified.
- Vendor-published case-study numbers (Numeric, Ramp, Brex, Vooma, Rockerbox, Salesforce, Microsoft customer stories, Atropos publication rate) are marketing-grade evidence; they are labeled as such throughout.
