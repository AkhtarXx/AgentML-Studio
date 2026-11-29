# L12 - AI data-analysis products 2022-2026: what they claim, what users say is broken, white space for a domain harness + verification layer
Collected: 2026-11-26/27 · Agent: L12-competitors-llm-bi · Sources opened: ~26 (WebFetch pages, GitHub API, HN Algolia, arXiv API, Reddit archive) · Searches run: 8 WebSearch (budget then exhausted) + ~40 API queries

Scope note: the WebSearch budget ran out after 8 queries, and a spend limit interrupted the run once. NOT covered with first-hand sources: ThoughtSpot Spotter, Sigma, Mode, Tableau Pulse/Agent (beyond earlier lanes), Gemini in Sheets, Claude analysis tool, Kaggle agents, G2/Product Hunt pages. See "Not found". Findings marked `partial` were seen only as a search snippet or a vendor page.

## Top takeaways (ranked by impact on our project)
1. **The market has converged on "semantic/context layer + golden-question evals" as the fix for wrong numbers** (OpenAI internal agent, Snowflake verified queries, Power BI verified answers, Genie example SQL/benchmarks, Hex Knowledge Engine, WrenAI, Athenic). Gartner (May 2026) sells the same thesis. This validates "domain knowledge is the missing layer", but we are NOT unique in "context". Our differentiator has to be pre-built *industry* gates (leakage, PHI, WoE/PSI, SRM) plus a machine-checkable report contract, not "we have a semantic layer".
2. **Nobody ships per-number verification of the agent's final report.** Vendors verify by (a) retrieving a human-approved query for similar questions (Snowflake verified queries, Power BI verified answers) or (b) offline eval suites (OpenAI, Hex, Databricks benchmarks). Neither checks a new answer against domain invariants at run time. That is the open slot for `/verify`. Only academic RADAR ("Fail Loudly", Sep 2026) attacks it head-on.
3. **Biggest competitive threats: RADAR (arXiv 2609.32528) and WrenAI.** RADAR = typed operators + runtime validation that rejects operations conflicting with observations, +59% on DABStep. WrenAI pivoted to "governed SQL for coding agents": Apache-2.0, 18.4K stars, active today, installs via `npx skills add`, definitions in Git. Same distribution channel as us (Claude Code / MCP).
4. **Open-source text-to-SQL/pandas wrappers are dying or unsafe**: Vanna archived (read-only, last push 2026-02-02, 23.8K stars, 4 CVEs incl. prompt-injection RCE), TaskWeaver archived, LIDA stale since 2024-08, PandasAI last push 2025-10 with 4 CVEs, Dataherald stale since 2024-07. Exec of LLM-generated code on the host is the recurring security failure. Our guarded-actions design is a selling point, provided it is actually true of studio/ (not checked here).
5. **Silent memory poisoning** (Vanna #1103): wrong-but-executing SQL auto-saved and reused. Any learning/memory feature we add must require gate-pass plus human approval before persisting.
6. **Users still verify manually; vendors admit nondeterminism in their own docs** (Microsoft: "AI behavior is nondeterministic"; Databricks: same prompt can return different outputs). Determinism of the *checks* (not the LLM) is a claim we can make and prove.
7. **Pricing is moving to metered consumption** (Genie Code paid from 2026-07-08; per-DBU pricing from 2027-02-01 per Upsolve; Snowflake per-message; Julius credits). A local deterministic gate layer costs ~0 per check; position as cheap and local.
8. **Privacy and least-privilege are buying criteria** (OpenAI's agent is pass-through to the user's own permissions; Genie Slack answers public by default; PandasAI "send my entire dataframe to OpenAI"). A PHI/Safe-Harbor gate is a real wedge in healthcare, which an HN commenter explicitly recommended as a vertical.
9. **Semantic-model upkeep is the real cost** (Snowflake reviewers, Hex's illustrative 12.5 h/week of answer review, Reddit "robust VQRs are surprisingly complex"). Prebuilt domain playbooks reduce cold start, but must be versioned and tested so they do not rot.
10. Caution: nearly all quantified accuracy claims here are vendor or vendor-adjacent. No independent reproducible accuracy figure for Genie, Cortex Analyst, Spotter or Julius was found in this lane. Never quote a competitor number in the README without its source label.

## Findings

### F1 - Gartner (May 2026): lack of semantics causes inaccurate AI agents
- Year / type: 2026, analyst press release
- Source: "Gartner Says Lack of Semantics Causes Inaccurate AI Agents and Wasted Spending", https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending   Verified: partial (page returned 403; content from a search summary)
- Evidence: prediction that by 2027 orgs prioritising semantics in AI-ready data raise agentic AI accuracy by up to 80% and cut cost by up to 60%; advises building a context layer.
- Pain point / failure mode: agents without context hallucinate and produce unreliable results.
- Implication for our harness: cite as market validation of domain context, softly ("up to 80%" is a forecast, not a measurement). No code action.

### F2 - Gartner Market Guide for Agentic Analytics (Feb 2026): MCP-only projects fail without a semantic layer
- Year / type: 2026, analyst (secondary)
- Source: https://www.unsupervised.com/resources/gartner-2026-market-guide-agentic-analytics (vendor page quoting Gartner)   Verified: UNVERIFIED (primary not opened)
- Evidence: reported prediction that by 2028, 60% of agentic-analytics projects relying solely on MCP will fail for lack of a consistent semantic layer. Same search summary: 44% of D&A leaders have a semantic layer, 48% plan one by 2027; a chief analytics officer said they could not get repeatable accuracy from conversational analytics.
- Pain point / failure mode: MCP tool exposure alone does not supply meaning.
- Implication for our harness: do not pitch the MCP server as "just tools"; pitch the playbook/gates behind it. Re-verify against the Gartner primary before quoting.

### F3 - OpenAI's internal data agent: six context layers, golden-SQL evals, shows assumptions
- Year / type: 2026, vendor engineering blog (first-party practice)
- Source: "Inside our in-house data agent", https://openai.com/index/inside-our-in-house-data-agent/   Verified: yes (fetched)
- Evidence: about 70k datasets, 600+ PB. Silent SQL errors named: many-to-many joins, filter pushdown errors, unhandled nulls. Six layers: table usage/lineage, human annotations, Codex-derived code meaning, institutional knowledge (Slack/Docs/Notion), memory of corrections, runtime context. Evals API with curated Q&A pairs, each with a hand-written golden SQL; compares SQL and result data; runs like unit tests and as production regression canaries. Agent is pass-through (user's own permissions) and shows assumptions and execution steps. Quote: "its true meaning lives in the code that produces it." Also: overlapping tools confused the agent; over-prescriptive prompts hurt.
- Pain point / failure mode: wrong-but-plausible results from join/null mistakes; table meaning ambiguity.
- Implication for our harness: (a) our join fan-out and null-handling gates are the same failure list OpenAI names; cite it. (b) Add a golden-question regression pack per industry playbook. (c) Make "assumptions + steps" explicit in the report contract.

### F4 - Hex: the harness, not the prompt, cut wrong edits 21% to 3%
- Year / type: 2026, vendor engineering blog
- Source: "Hill climbing to glory: using evals to cut AI errors 7x", https://hex.tech/blog/we-used-evals-to-improve-ai-feature/   Verified: yes
- Evidence: wrong-edit rate 21% to 3% (about 7x). Quote: "most of the gains came from the harness around the model, not the prompt." 1,800+ eval cases, 10 attempts per case (3 was too noisy), about 40% holdout against overfitting, suite under $10 per run. Validator changes gave over 50% of improvements; a validator cut hard errors 99% for Haiku.
- Pain point / failure mode: the LLM edits something the user did not request.
- Implication for our harness: strongest outside evidence for "validator/harness beats prompting". Use in docs. Adopt their eval hygiene: at least 10 repeats, holdout split.

### F5 - Hex: governance and audit are product requirements; review labour is the hidden bill
- Year / type: 2026, vendor blog
- Source: "Before you build that data agent, I have notes.", https://hex.tech/blog/before-you-build-that-data-agent-i-have-notes/   Verified: yes (author's numbers are illustrative, not measured)
- Evidence: estimates 12.5 h/week investigating answers at 500 questions/week with 10% flagged (50 h at 2,000); context maintenance 4-6 engineer-weeks for a basic setup. Says answers must be auditable: tables queried, SQL, assumptions. Stale context is a constant problem.
- Pain point / failure mode: failures appear after launch; verification labour scales with usage.
- Implication for our harness: pitch /verify as triage of the flagged 10%. Do not quote the hours as fact.

### F6 - Hex 2026 roadmap signals (Hex 4.0, Knowledge Engine)
- Year / type: 2026, vendor blog index
- Source: https://hex.tech/blog/   Verified: partial (titles/summaries only; the Knowledge Engine page fetch failed on the spend limit)
- Evidence: posts "Introducing Hex 4.0" (agents + humans), "Introducing the Knowledge Engine" ("self-learning, graph-based context system"), and a 75% cut in cost per agent conversation.
- Pain point / failure mode: threat rather than pain: the funded notebook leader is moving into self-learning context.
- Implication for our harness: self-learning raises the memory-poisoning risk (F9); deterministic, reviewed playbooks are the counter-position.

### F7 - Vanna: archived and frozen, yet 23.8K stars
- Year / type: 2026, GitHub
- Source: https://github.com/vanna-ai/vanna (api.github.com/repos/vanna-ai/vanna)   Verified: yes
- Evidence: archived true, last push 2026-02-02, 23,785 stars, 288 open issues. Search summary only: 2.0.0 shipped 2025-11-20 as a user-aware agent framework with per-user audit logs and row-level-security hooks; hosted paid features on top.
- Pain point / failure mode: dependence on a frozen OSS core; audit/RLS only as good as configuration.
- Implication for our harness: Vanna's archive leaves a gap for guarded OSS data agents, but we are not NL-to-SQL; do not position as a replacement.

### F8 - Vanna and PandasAI CVE history: "LLM output gets executed"
- Year / type: 2023-2026, GitHub security advisories
- Source: GitHub advisories API. Vanna: CVE-2024-5565 (critical, prompt-injection code exec), CVE-2024-5826 (critical, RCE), CVE-2024-5753 (SQLi), CVE-2026-4229 (SQLi in remove_training_data). PandasAI: CVE-2023-39661 (critical), CVE-2023-39660 (prompt injection), CVE-2024-23752 (critical), CVE-2024-12366 (critical, 2025-02-11). Also open issue https://github.com/vanna-ai/vanna/issues/1062 (2025-12-25): `visualize=True` runs LLM-written Plotly code via exec().   Verified: yes
- Pain point / failure mode: prompt injection to RCE inside the analysis loop.
- Implication for our harness: a documentation claim to make: "no model-generated code runs on the host; actions are a guarded whitelist". Verify that this is true of studio/ before claiming it (not checked in this lane).

### F9 - Vanna #1103: wrong SQL auto-saved to memory ("poisoned memory")
- Year / type: 2026-02-23, GitHub issue (open)
- Source: https://github.com/vanna-ai/vanna/issues/1103   Verified: yes
- Evidence: SQL that executes without error but is semantically wrong (example: summing order_count instead of revenue) is saved to tool memory and retrieved for later similar questions; the reporter proposes human approval before saving.
- Pain point / failure mode: self-learning amplifies silent errors.
- Implication for our harness: design rule for any playbook learning loop: persist only after gate pass plus human approval.

### F10 - PandasAI: viral launch, trust objections from day one, now quiet
- Year / type: hn 2023 + GitHub 2024-2025
- Source: https://news.ycombinator.com/item?id=35973265 (77 pts, 55 comments); repo Sinaptik-AI/pandas-ai (23,968 stars, last push 2025-10-28); https://github.com/sinaptik-ai/pandas-ai/issues/1444   Verified: yes
- Evidence: HN commenter calls it "a non-deterministic pipeline that seems to mutate your data in place with no indication of what it did" (fauxpause_). Others: sending the whole dataframe to OpenAI is a blank cheque. Issue #1444: the string-match "safety check" fires on harmless plt.title text containing "io"/"os".
- Pain point / failure mode: silent mutation, privacy, naive blacklist safety.
- Implication for our harness: "every action emits a log and a diff" is the antidote; keep it. Avoid substring blacklists in any sandbox gate.

### F11 - TaskWeaver (Microsoft) archived; LIDA stale
- Year / type: 2026, GitHub
- Source: api.github.com/repos/microsoft/TaskWeaver (archived true, 6,154 stars, last push 2026-03-23); microsoft/lida (3,299 stars, last push 2024-08-08, 87 open issues, not archived)   Verified: yes
- Pain point / failure mode: big-vendor code-first data-agent frameworks were not productised.
- Implication for our harness: low threat; a generic code-first agent framework is not a durable product, domain content is.

### F12 - WrenAI pivoted to "GenBI for AI agents": governed semantic layer in Git, delivered as an agent skill
- Year / type: 2026, GitHub README
- Source: https://github.com/Canner/WrenAI (README), 18,407 stars, pushed 2026-11-26   Verified: yes
- Evidence: README says agents "generate governed SQL, deploy dashboards, and keep business definitions in Git, across 22+ data sources"; Apache-2.0; install `pip install wrenai` then `npx skills add Canner/WrenAI` for Claude Code/Cursor/Codex and "50+ other agents"; context = metric definitions, enums, units, joins, examples as reviewable YAML/Markdown. Earlier (2024) it was a chat-with-your-DB assistant (HN item 39991013).
- Pain point / failure mode addressed: "Schemas tell an agent where data lives. Wren tells it what the data means."
- Implication for our harness: closest product-level competitor in our own channel. They own SQL semantics; we do not compete on SQL generation. Our edge is industry statistical gates (leakage, PHI, SRM, PSI) that a metric YAML cannot express. Consider reading Wren/dbt metric YAML as input rather than rivalry.

### F13 - Snowflake Cortex Analyst: documented limits and the verified-query mechanism
- Year / type: 2026, vendor docs + secondary reviews
- Source: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-analyst   Verified: yes (docs); the 90% claim: partial
- Evidence: docs: it cannot use results of earlier SQL queries; answers only SQL-resolvable questions (no open-ended insight or trend analysis); long or topic-switching conversations degrade; full history resent each request so cost grows; billed per successful message plus separate warehouse cost; semantic views predefine join paths; evaluations score generated SQL against verified queries; Snowflake now steers users to Cortex Agents. Secondary (search summary of atlan and other blogs): ">90% accuracy" comes from Snowflake's own 2024 internal 150-question suite with single-shot GPT-4o at 51%; BIRD: 78% with a semantic model vs 57% without; one consultancy estimates 60-70% on a raw schema (an estimate, not a study); view size about 1 MB, fewer than 10 tables recommended.
- Pain point / failure mode: accuracy depends on a hand-authored semantic model.
- Implication for our harness: "verified queries" is retrieval of pre-approved SQL, not validation of a novel answer; our per-answer gates are complementary. Never cite "90%" without "vendor internal benchmark".

### F14 - r/snowflake (Sep-Oct 2026): semantic view as a tested product; verified queries costly; modelling pain
- Year / type: reddit
- Source: https://reddit.com/r/snowflake/comments/1wt8fde/ (11 comments) and /1wyrt6w/ (6 comments), via arctic-shift   Verified: yes
- Evidence: one commenter advises: treat the semantic view as a tested product with "a small acceptance set of business questions with expected totals, grain, and access-policy outcomes", routing misses back to governed BI. Another: building robust verified queries "is surprisingly complex". Another: the biggest pain is that data must be modelled first, whereas in Power BI modelling happens in the tool with no DE ticket. Thread titles (bodies unread) from Oct-Nov 2026 mention Cortex budgets lagging "up to 8 hours" and a bill doubling in a week. Caveat: some comments read as low-effort or possibly automated.
- Pain point / failure mode: governance bottleneck, cost surprise, DIY acceptance testing.
- Implication for our harness: ship an "acceptance set" template (expected totals, grain, access outcomes) in every playbook; practitioners are describing it unprompted.

### F15 - Power BI Copilot: verified answers, "Approved for Copilot", friction treatment; Microsoft admits nondeterminism
- Year / type: vendor docs (updated 2026-11-20)
- Source: https://learn.microsoft.com/en-us/power-bi/create-reports/copilot-prepare-data-ai   Verified: yes
- Evidence: three prep features (AI data schema, verified answers, AI instructions). Marking a model "Approved for Copilot" removes the "friction treatment" standalone Copilot applies to answers from unapproved models; "How Copilot arrived at this" explains an answer; no way to mark a report or dashboard approved; edits can take up to 24 h to apply. Quote: Copilot "doesn't always produce the exact same response, even with the same input."
- Pain point / failure mode: trust labelling is per-model, manual, and not an accuracy guarantee.
- Implication for our harness: Microsoft ships an approval badge, not a check. A computed machine-readable "gates passed/failed" badge per report is a stronger primitive; also copy the idea of visible friction on unverified answers.

### F16 - Excel Copilot: HN reaction (494 pts) and the =COPILOT function
- Year / type: hn
- Source: https://news.ycombinator.com/item?id=45820872 (494 pts, 334 comments, 2025-11-05); https://news.ycombinator.com/item?id=45177412 (13 pts, 2025-09-09)   Verified: yes
- Evidence: top thread theme (AkshatM): automation is accepted when the task is understandable, execution reliable, process observable. On =COPILOT: "Yet another way to make horrific data errors in your mission critical spreadsheets" (creatonez); Microsoft's own caveat says output should be reviewed and validated, which a commenter mocks. One commenter predicts a listed company blaming an AI-induced failure (cjs_ac).
- Pain point / failure mode: unobservable AI output inside the system of record.
- Implication for our harness: "observable process" is the condition users name; lead messaging with observability and audit trail.

### F17 - Excel Agent Mode: replacement features reported worse than the removed App Skills
- Year / type: forum
- Source: https://windowsforum.com/threads/excel-copilot-consolidation-copilot-chat-and-agent-mode-replace-app-skills.403686/   Verified: partial (search snippet only)
- Evidence: users report less precise suggestions and more cleanup after the consolidation. A "57.2% accuracy" comment on an AlternativeTo article was unsourced: UNVERIFIED, do not use.
- Pain point / failure mode: regressions during consolidation.
- Implication for our harness: weak evidence; no action.

### F18 - Anecdote: enterprise builders moving from Copilot/Power BI to Claude + Databricks
- Year / type: hn comment, 2026-11-12
- Source: https://news.ycombinator.com/item?id=50465829 (user internet101010)   Verified: yes (single comment, n=1)
- Evidence: says Power BI and Copilot are "a total wasteland" and that builders and users prefer Claude + Databricks; Excel is the only Microsoft product with staying power.
- Pain point / failure mode: dissatisfaction with BI-embedded chatbots.
- Implication for our harness: the real comparison point is increasingly a general coding agent on the warehouse; our harness should assume that agent and sit beside it via MCP (consistent with current design).

### F19 - Databricks Genie: nondeterminism, public Slack answers, ongoing curation, metered pricing
- Year / type: vendor docs, competitor analysis, HN titles
- Source: https://upsolve.ai/blog/databricks-genie (competitor, cites Databricks docs); https://docs.databricks.com/aws/en/genie/best-practices   Verified: partial (both opened; Upsolve is a competitor)
- Evidence: Databricks docs: example SQL preferred over text instructions; benchmark questions to score an agent; up to 50 tables/views/metric views per agent. Upsolve (quoting Databricks): "the same prompt can return different outputs"; Slack responses public by default; benchmarks capped at 500 questions, each in a new conversation ("A good score says nothing about follow-up turns"); Genie Code billing from 2026-07-08; from 2027-02-01 each named user gets 150 DBUs/month then $0.07/DBU; budgets are not hard caps. HN titles (July 2026) confirm "Genie Code is no longer free".
- Pain point / failure mode: nondeterminism, never-ending curation, data exposure via chat, cost.
- Implication for our harness: benchmarks in fresh conversations ignore multi-turn drift; add a repeat-consistency check (same question twice should give the same verified figure).

### F20 - Julius AI: trust and billing complaints
- Year / type: product-review
- Source: search summary of https://uk.trustpilot.com/review/julius.ai and review blogs   Verified: partial/UNVERIFIED (Trustpilot not opened; pricing page returned 403)
- Evidence: scores vary by source (1.7 from 22 reviews on one site; 2.6; 3.0). Themes: credits drain (one reviewer about 4,500 credits in 4 days with 9 queries), refund disputes, "analysed the wrong data or made up values", fresh code per query so repeats differ; a G2 reviewer says outputs need manual spot-checking; some G2 listings belong to an unrelated "Julius". Earlier lane 03 holds adoption figures (2M+ users, $10M seed), not rechecked here.
- Pain point / failure mode: wrong data analysed, invented statistics, credit burn.
- Implication for our harness: directional only; verify before quoting numbers.

### F21 - ChatGPT Advanced Data Analysis: the vendor tells users to review code, outputs and assumptions
- Year / type: vendor help page
- Source: https://help.openai.com/en/articles/8437071-data-analysis-with-chatgpt   Verified: yes
- Evidence: runs code in a stateful Jupyter-style environment; advises you to "review the generated code, outputs, and assumptions"; exact values may not extract reliably from scanned or image tables; ChatGPT may choose a method or chart that does not match intent; no external network access; file limits vary by plan.
- Pain point / failure mode: verification burden is pushed to the user by design.
- Implication for our harness: our agent-report contract turns that advice into a checkable artifact. Good one-line positioning.

### F22 - Google Colab Data Science Agent
- Year / type: vendor blog (2025)
- Source: https://developers.googleblog.com/en/data-science-agent-in-colab-with-gemini/   Verified: yes
- Evidence: "landed in 4th place" on the DABStep leaderboard at launch; generates editable runnable notebooks from natural-language goals; the post only says it "may make mistakes"; no plan-approval step mentioned.
- Pain point / failure mode: no verification claim.
- Implication for our harness: code-visible notebooks are table stakes; verification is open.

### F23 - Athenic (Show HN, Jun 2026): "Why you can't do data analysis with Claude"
- Year / type: hn (5 pts)
- Source: https://news.ycombinator.com/item?id=48480928   Verified: yes (vendor self-description)
- Evidence: argues "just link Claude to your db" fails because asking "what's our revenue?" twice, or to different models, gives conflicting definitions. Athenic encodes KPIs deterministically (example `revenue = sum(order_total - refunds) where status = 'completed'`) and limits the LLM to interpreting the question. Founder says AskEdith (2022) got the same objections: "you'll still have to check the SQL", "trust is everything".
- Pain point / failure mode: inconsistent metric definitions across runs and users.
- Implication for our harness: playbooks are deterministic per-industry definitions; add a metric-definition pin in the report contract so a KPI always resolves identically.

### F24 - BitBoard Launch HN (Jun 2026): agent-native dashboards; vertical-focus advice and Claude artifacts as substitute
- Year / type: hn (58 pts, 25 comments)
- Source: https://news.ycombinator.com/item?id=48506545   Verified: yes
- Evidence: a commenter recommends going vertical ("healthcare might be the right spot"); mritchie712 (semantic-layer vendor) says agents "made bad inferences because they had no context on the business"; another asks how to compete with ChatGPT Canvas and Claude artifacts.
- Pain point / failure mode: lack of business context; commoditisation by general chat artifacts.
- Implication for our harness: vertical focus is advice the market gives; chat artifacts are the substitute everyone fears.

### F25 - HN on Vanna (Jan 2024, 547 pts): demos vs reality, safety, audience
- Year / type: hn
- Source: https://news.ycombinator.com/item?id=38992601   Verified: yes
- Evidence: sagaro says such products look pretty in demos and fall short in reality because columns gain new meaning over time; kleiba asks about the "Bobby Tables" risk; arrosenberg doubts the audience, since an analyst's value is knowing the model and its anomalies, not writing SQL.
- Pain point / failure mode: schema-meaning drift, safety, unclear user.
- Implication for our harness: target the analyst/agent-builder who needs guardrails, not the executive asking questions.

### F26 - HN Ask (Feb 2025): "Nothing has felt prod worthy"
- Year / type: hn
- Source: https://news.ycombinator.com/item?id=43015167   Verified: yes
- Evidence: morkalork says such tools will not be reliable until backed with knowledge of the code that populates the data; plausible column names and values do not mean what they seem; would not trust an LLM with financial reporting on production warehouses. Another commenter suggests citations so users can see their own ambiguity.
- Pain point / failure mode: meaning lives in code and developers' heads.
- Implication for our harness: matches OpenAI's "meaning lives in code" (F3). Citations/provenance in reports is a requested feature.

### F27 - Dataherald: whole product open-sourced (HN 464 pts, 2024), repo stalled
- Year / type: hn + GitHub
- Source: https://news.ycombinator.com/item?id=40456236; github.com/Dataherald/dataherald (3,654 stars, last push 2024-07-24, not archived)   Verified: yes (status/shutdown of the company UNVERIFIED)
- Evidence: commenters asked how to stop hallucinated or malicious queries hitting the database, and who the audience is (arrosenberg).
- Pain point / failure mode: another chat-with-DB startup went open-source then quiet.
- Implication for our harness: weak commercial signal for the "chat with your DB" category.

### F28 - WisdomAI (vendor): production text-to-SQL failure modes, flawed benchmark ground truth
- Year / type: vendor blog (HN 3 pts)
- Source: https://www.wisdom.ai/blog/how-wisdom-gets-text-to-sql-right   Verified: yes (vendor claims)
- Evidence: failure modes: conflicting definitions ("revenue" for Finance vs Sales), "latest" filtered on the wrong key, averaging raw costs instead of total cost divided by expected failures, and benchmark reference SQL that was itself wrong (physically impossible negative wattage). Vendor figures: LiveSQLBench datasets about 20% to 50% with knowledge files, 85% with context learning, above 95% with human review. The page also quotes "offline accuracy drift from ~95% at launch to ~65% over a month" attributed to Anthropic; attribution unclear, UNVERIFIED.
- Pain point / failure mode: definition drift and wrong golden answers.
- Implication for our harness: benchmark ground truth can be wrong, which argues for invariant/range checks alongside golden answers; our physical-bounds gates fit.

### F29 - RADAR "Fail Loudly" (arXiv, Sep 2026): auditable runtime for data-analysis agents
- Year / type: paper
- Source: arXiv 2609.32528, http://arxiv.org/abs/2609.32528v1 (via export.arxiv.org)   Verified: yes (abstract only)
- Evidence: defines silent errors as computations that "execute successfully but produce plausible yet incorrect outputs"; typed operators record declared inputs, arguments and observations; runtime validation rejects operations that conflict with observations; KramaBench 0.723 (full retrieval) and 0.747 (gold sources), relative gains 35.9% and 28.8% over the strongest baselines; +14.0% on DA-Code and +59.3% on DABStep.
- Pain point / failure mode: silent errors.
- Implication for our harness: the biggest conceptual threat and best citation. They validate against observations, we validate against industry invariants. Read the full paper (not done), consider expressing our gates as typed operators, and cite it as prior art in the README.

### F30 - Other 2026 academic signals: ontology layers over MCP, verified synthetic workspaces
- Year / type: papers
- Source: EvoOntology arXiv 2609.15779 (ontology layer as an MCP server; typed edits accepted only after paired evaluation); DataPraxis arXiv 2610.26924 (5,000 verified trajectories; DataPraxis-27B scores 55.11 on DABStep)   Verified: yes (abstracts)
- Pain point / failure mode: agent-data gap; unverifiable training tasks.
- Implication for our harness: ontology-over-MCP is a published pattern; "accept playbook edits only after paired evaluation" is a guard we can copy.

### F31 - Akkio: pivot to ad agencies
- Year / type: search summary
- Source: businesswire 2024-10-07 (Horizon Media partnership); dealroom/tracxn profiles   Verified: partial/UNVERIFIED (not opened)
- Evidence: from general AutoML (2019) to "generative BI for agencies"; about $18M raised; about 60 employees; Havas partnership Jan 2026. Not shut down.
- Pain point / failure mode: horizontal no-code AI analytics did not hold.
- Implication for our harness: supports vertical-first strategy.

### F32 - Consolidation and open-sourcing: Mode to ThoughtSpot (Jun 2023), Deepnote open source (Nov 2025)
- Year / type: hn headlines
- Source: https://news.ycombinator.com/item?id=36482055 (ThoughtSpot acquires Mode, headline says $200M); https://news.ycombinator.com/item?id=45813994 (Deepnote open source, 188 pts)   Verified: partial (headlines and comments; deal terms not opened)
- Evidence: Deepnote thread reactions criticise the "successor to Jupyter" framing and point to marimo; one commenter dislikes notebooks altogether.
- Pain point / failure mode: notebook vendors commoditising.
- Implication for our harness: do not build a notebook.

### F33 - AutoGluon Assistant (MLZero)
- Year / type: GitHub
- Source: https://github.com/autogluon/autogluon-assistant   Verified: yes
- Evidence: 314 stars, active (news dated 2026-09-01), multi-agent end-to-end ML "with zero human intervention", NeurIPS 2025 paper, MCTS search added Nov 2025.
- Pain point / failure mode: optimises leaderboard score; the README excerpt read mentions no leakage or PHI checks.
- Implication for our harness: leakage gate sits where these agents are blind (only the README head was read).

## Contradictions & caveats
- Vendor numbers conflict by method: Snowflake over 90% (internal 150 questions) vs BIRD 78%/57%; WisdomAI 85-95% vs a LiveSQLBench top score of 48%. No neutral head-to-head found.
- Gartner "up to 80%" is a forecast; the Market Guide claim (F2) came via a vendor page.
- Opposing view: users like Cortex/Genie when curated ("reduces ad hoc requests", earlier lane 03); the failure is conditional on setup, not universal. On Reddit, Cortex is described as supplementary to dashboards, not a replacement.
- Julius ratings are inconsistent across aggregators and mixed with an unrelated product named Julius.
- Vanna: the API confirms archived and last push 2026-02-02; an "archived Mar 29, 2026" date came from a search summary only.

## Gaps vs our project
What users clearly want and competitors only partly ship:
1. Per-answer verification at run time, not just pre-approved query retrieval: unshipped except academic RADAR.
2. Acceptance sets / golden questions with expected totals, grain and access outcomes (Reddit, OpenAI, Hex): ship templates per industry.
3. Provenance: tables, SQL, assumptions, steps, citations (Hex, OpenAI, HN): in our contract; make it prominent.
4. Deterministic metric definitions across runs and users (Athenic, WisdomAI, Microsoft's own admission).
5. Human approval before anything is learned or remembered (Vanna #1103).
6. Least privilege and no-exec safety (Vanna/PandasAI CVEs; public Genie Slack answers).
7. Cost predictability: local deterministic checks cost nothing per call.
8. Vertical depth (BitBoard commenter; Akkio's pivot): healthcare and finance named.
What we do that few asked for: statistical machinery (WoE/IV, Benford, etc.) as headline features. Nothing in this lane's sources asked for them by name; demand is for "numbers I can trust" and "what the columns mean". Frame the statistics as means to those ends.

Threats to positioning (honest):
- (a) RADAR-style generic runtime validation could be bundled by Hex, Databricks or OpenAI; Hex already says validators and harness gave most of its gains.
- (b) Governed context in Git for coding agents (WrenAI and semantic-layer vendors) occupies our channel and has 18K stars.
- (c) Frontier labs run internal agents with six-layer context and evals (OpenAI) and may productise them.
- (d) The substitute is a plain coding agent plus a warehouse (F18).
- (e) Seven static industry playbooks may be out-adapted by vendors with live context learning unless ours are versioned and tested.

## Not found / could not verify
- ThoughtSpot Spotter, Sigma, Mode, Tableau Pulse/Agent/Next, Gemini in Sheets, Claude analysis tool/artifacts pitfalls, Kaggle agents, DataGPT, Deepnote AI product reviews: no first-hand source this run (WebSearch budget exhausted; fetches failed or were not run).
- G2 and Product Hunt review pages not opened. Trustpilot Julius page not opened. Julius pricing page returned 403.
- Hex Knowledge Engine page: fetch failed on the spend limit.
- Genie issues or r/databricks threads: arctic-shift returned "Too many requests".
- Gartner press release primary (403) and Market Guide primary.
- Snowflake engineering blog "Behind the Scenes" fetch timed out; the 90%/150-question figures are secondary.
- Full text of RADAR not read (abstract only).
