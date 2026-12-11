# Data-Agent Products: Fact-Based Research on Capabilities and Documented Limitations

**Prepared for:** AgentML Studio (guardrailed data-science platform: versioned data lake, 30 preprocessing actions, 7 industry harnesses with ~90 deterministic gates, hash-verified splits, replayable training, notebook API, MCP server + CLI + LLM agent)
**Date:** 2026-12-11
**Scope:** Products enabling conversational/agent-based data analysis, their documented failure modes, and the implication for deterministic verification.

---

## Methodology

- **15 web searches** + **7 direct page fetches** (GitHub repo, arXiv full texts, Snowflake engineering blog, Tableau/Salesforce help docs, Microsoft support docs, Julius docs, Black Hat slides).
- Priority given to official docs, GitHub issues, vendor engineering blogs, peer-reviewed papers (arXiv/ACL/EMNLP/ICLR), and original complaint threads (Reddit, Trustpilot, G2).
- Each finding tagged **[VERIFIED]** (primary-source content fetched and read) or **[SNIPPET]** (fragment or secondary citation; treated as provisional). Unverifiable claims tagged **[UNVERIFIED]**.
- Verbatim quotes capped at ≤25 words.
- Correction to the brief: the LIDA paper is **arXiv:2303.02927**, not 2305.00609. No paper titled exactly "Analysis of LLM errors in EDA" could be verified; closest verified substitutes are used (TQA-Bench study, LLM code-error taxonomy).

---

## Part 1 — ChatGPT Advanced Data Analysis (ex-Code Interpreter)

### F1. File-size caps and per-format ceilings [SNIPPET]
- **Year:** 2024–2026 (FAQ repeatedly re-cited)
- **Source:** OpenAI Help Center — "What are the file upload size restrictions"
- **URL:** https://help.openai.com/en/articles/8983719-what-are-the-file-upload-size-restrictions
- **Evidence:** "All files uploaded to a GPT or ChatGPT conversation have a hard limit of 512MB per file." + "For CSV files or spreadsheets, the file size cannot exceed approximately 50MB."
- **Failure modes:** ~50MB practical CSV ceiling (512MB headline is misleading); 2M-token cap on text files; 20MB images; sandbox can OOM on wide tables before caps are hit.
- **AgentML implication:** A versioned data lake with server-side preprocessing removes the upload-then-hope ceiling; analysis runs where the data lives.

### F2. Session fragility and the "imaginary data points" complaint [SNIPPET]
- **Year:** 2023
- **Source:** r/ChatGPT thread, "ChatGPT Pro Code Interpreter / 'Advanced Data Analysis' severely nerfed"
- **URL:** https://www.reddit.com/r/ChatGPT/comments/168jps9/chatgpt_pro_code_interpreter_advanced_data
- **Evidence:** "quite prone to generate 'imaginary data points' and plot them somewhat closely to your 'original data'"
- **Failure modes:** Invented-but-plausible charted values; forced reloads losing session state; corroborated by 2026 guides advising users to "re-upload the last saved state" when a session dies.
- **AgentML implication:** The signature "plausible but wrong" failure is invisible without ground truth. Hash-verified splits + deterministic gates turn "looks right" into "is right, with an audit trail."

### F3. Measured tabular-reasoning error rates (CWI Amsterdam) [VERIFIED]
- **Year:** 2025
- **Source:** Wolff & Hulsebos, "How well do LLMs reason over tabular data, really?", TRL Workshop @ ACL 2025 (CWI)
- **URL:** https://aclanthology.org/2025.trl-1.21/ (PDF: https://ir.cwi.nl/pub/36075/36075.pdf)
- **Evidence:** "the performance of the LLMs decreases as the tabular input increases in size." At 4k tokens: GPT-4o-mini Average = 32.83%, Subtraction = 36.73%, **Correlation = 24.04%**; open-form answers were 30–60% worse than multiple-choice.
- **AgentML implication:** Precisely the operations (mean, delta, correlation) every analyst runs are where LLMs are weakest — a deterministic engine that computes these exactly, with LLM only narrating, is the safe inversion.

### F4. Why the "plausible but wrong" mode is structural (OpenAI's own paper) [VERIFIED]
- **Year:** 2025
- **Source:** Kalai, Nachum, Vempala, Zhang (OpenAI/GaTech), "Why Language Models Hallucinate"
- **URL:** https://arxiv.org/abs/2509.04664
- **Evidence:** "language models hallucinate because the training and evaluation procedures reward guessing over acknowledging uncertainty."
- **Failure modes:** Under 0–1 scoring, an always-guess model beats an honest model that abstains; hallucination cannot be fully trained away.
- **AgentML implication:** You cannot prompt-engineer this away; you must restructure the pipeline so numbers come from code that is executed and checked deterministically.

---

## Part 2 — pandas-ai

### F5. Repo state and sandboxing as a core value proposition [VERIFIED]
- **Year:** 2023–2026 (fetched 2026-12-11)
- **Source:** GitHub — sinaptik-ai/pandas-ai
- **URL:** https://github.com/sinaptik-ai/pandas-ai
- **Evidence:** **24.0k stars, 2.3k forks, 1,416 commits.** README: Docker sandbox provides "a secure, isolated environment to execute code safely and mitigate the risk of malicious attacks."
- **AgentML implication:** At 24k stars, demand for conversational data access is proven — and even the market leader treats "LLM writes arbitrary code" as a liability to contain, not a feature.

### F6. Remote-code-execution via prompt injection through dataframe text [VERIFIED for issue text]
- **Year:** 2023
- **Source:** pandas-ai issues #399 ("Bypass the security check, RCE again with prompt injection") and #412
- **URLs:** https://github.com/sinaptik-ai/pandas-ai/issues/399 ; https://github.com/gventuri/pandas-ai/issues/412
- **Evidence:** #412: "pandasai allows attacker to read or write arbitrary file by prompt injection." #399 PoC escapes the sanitizer via `__builtins__` chain to run `system('ls')`.
- **AgentML implication:** Any pipeline where data flows into an LLM prompt then into `exec()` is injection-surface. A fixed library of checked actions removes the arbitrary-code escape hatch.

### F7. Accuracy complaints in the issue tracker [SNIPPET]
- **Year:** 2023–2024
- **Source:** pandas-ai issues #851, #1165 (wrong answers on merged dataframes), #1326, #1023, #722
- **URLs:** https://github.com/gventuri/pandas-ai/issues/851 ; https://github.com/Sinaptik-AI/pandas-ai/issues/1165
- **Evidence:** #1165 filer: "as per the below program it gives me wrong answer" — a 3-dataframe join. Issue #722: model substitutes a different column on KeyError, "producing irrelevant charts which is not correct."
- **AgentML implication:** "Wrong column silently substituted" is a class of error schema-level gates catch and LLMs don't.

---

## Part 3 — LIDA (Microsoft Research)

### F8. LIDA: goals, measured reliability, self-acknowledged weaknesses [VERIFIED]
- **Year:** 2023 (arXiv v3, June 2023; ACL 2023 demo)
- **Source:** Victor Dibia, Microsoft Research — "LIDA: A Tool for Automatic Generation of Grammar-Agnostic Visualizations and Infographics using LLMs" (**arXiv:2303.02927**)
- **URL:** https://arxiv.org/abs/2303.02927
- **Evidence:** Pipeline achieves "a low error rate (ver = 3.5%)" for compilation errors; Limitations: the approach "inherits interpretability challenges associated with large language models."
- **Failure modes:** ver measures only *compile* failures — a chart that runs but misrepresents data scores as success; quality metric (sevq) is GPT-4 grading GPT-3.5 output (circular); no human ground-truth evaluation in the paper.
- **AgentML implication:** LIDA's "error rate" counts crashes, not wrongness. Deterministic gates that validate chart-against-data semantics fill the gap LIDA names but doesn't close.

---

## Part 4 — Notebook AI products: Hex Magic, Deepnote, Julius

### F9. Hex Magic — vendor's own honesty statement [VERIFIED]
- **Year:** 2023–2024
- **Source:** Hex blog, "Data is better with a little magic"
- **URL:** https://hex.tech/blog/magic-ai
- **Evidence:** "make no mistake – it's not perfect, and definitely not a replacement for human judgement."
- **AgentML implication:** Even best-in-class Magic positions AI as assistant with human review of every cell — AgentML can offer what Hex deliberately declines: guarantees instead of assistance.

### F10. Deepnote AI — context loss and silent join errors [SNIPPET]
- **Year:** 2023–2026
- **Source:** Deepnote blog + Airframe review aggregation
- **URLs:** https://deepnote.com/blog/beyond-ai-chatbots-how-we-tripled-engagement-with-deepnote-ai
- **Evidence:** "the model's recall is far from being perfect" (Deepnote engineering, on context windows); review: generated pandas chains "can silently pick the wrong join key or drop nulls — you cannot ship them unread."
- **AgentML implication:** "Syntactically fine, semantically wrong join/drop-null" is the notebook-AI failure fingerprint — schema and lineage gates catch precisely this.

### F11. Julius AI — reproducibility complaints and billing-driven rating collapse [SNIPPET for reviews; VERIFIED for docs]
- **Year:** 2024–2026
- **Source:** Trustpilot ratings via aibirdview.com; Julius official docs; PlotStudio head-to-head test; r/dataanalysis
- **URLs:** https://julius.ai/docs/faqs ; https://aibirdview.com/blog/julius-ai-review
- **Evidence:** "On Trustpilot, Julius had a TrustScore of 1.7 out of 5 from 22 reviews" (Oct 2026). Head-to-head test: "Julius found 37 outlier homes... didn't say whether it cleaned or not — you can't tell which number to trust." Official FAQ admits: "AI will sometimes do something called 'hallucinating' when it starts to go into loops."
- **Failure modes:** Non-reproducible sessions (intermediate hidden databases), silent data-cleaning choices, 32GB RAM practical ceiling per its own FAQ.
- **AgentML implication:** Paying customers explicitly cite reproducibility and hidden methodology as dealbreakers — replayable, hash-verified runs are the antidote.

---

## Part 5 — Databricks Assistant / AI/BI Genie

### F12. Official trust-and-safety doc: hallucination is expected [VERIFIED]
- **Year:** 2024–2026 (current docs)
- **Source:** Databricks docs — "AI assistive features trust and safety"
- **URL:** https://docs.databricks.com/aws/en/databricks-ai/databricks-ai-trust
- **Evidence:** "AI models can make mistakes, misunderstand intent, and hallucinate or give incorrect answers. Review and test AI-generated code before you run it."
- **AgentML implication:** The largest lakehouse vendor disclaims accuracy in its own docs — an opening for a platform that puts hard guarantees in writing.

### F13. Genie accuracy is curated, not shipped [VERIFIED for docs; SNIPPET for case-study numbers]
- **Year:** 2024–2026
- **Source:** Databricks Genie docs + Databricks' own benchmark guide
- **URLs:** https://docs.databricks.com/aws/en/genie-agents/best-practices
- **Evidence:** Docs: "Genie can sometimes respond with hallucinations or errors, as with other large language model (LLM) tools." Databricks guide: "Genie benchmarks should be above 80% before moving on to user acceptance testing"; its own case study went "54% → 100% after five rounds of curation" (vendor-reported).
- **Failure modes (documented):** misunderstood business jargon, incorrect table/column usage, filtering errors, token-limit truncation, nondeterminism ("you might occasionally receive different outputs when submitting the same prompt"), accuracy decay as schemas drift.
- **AgentML implication:** Genie's answer to nondeterminism is per-space human curation — brittle and unscalable. Deterministic gates + versioned semantic checks do this automatically.

---

## Part 6 — AI-in-BI surfaces

### F14. Microsoft's official Excel Copilot disclaimer [VERIFIED]
- **Year:** 2024–2026 (live support page)
- **Source:** Microsoft Support — "Frequently asked questions about Copilot in Excel"
- **URL:** https://support.microsoft.com/en-us/Excel/copilot/frequently-asked-questions-about-copilot-in-excel
- **Evidence:** Copilot "can sometimes make mistakes, misinterpret information, or produce inaccurate results. Avoid using Copilot for decisions in sensitive areas such as finance, legal, or medical topics."
- **AgentML implication:** The vendor bans its own AI from finance/legal/medical use — the three most valuable verticals. Industry harnesses with deterministic gates can serve exactly what Excel Copilot refuses.

### F15. Excel =COPILOT() function retired — reproducibility was the stated reason [SNIPPET]
- **Year:** 2026
- **Source:** Office Watch + RefonteLearning analyses of Microsoft's removal of the COPILOT() worksheet function
- **URLs:** https://office-watch.com/2026/excel-copilot-function-removed
- **Evidence:** Microsoft warned results "may change over time even when the formula receives the same arguments" and told users to prefer native formulas for "accuracy or reproducibility."
- **AgentML implication:** The market's largest spreadsheet vendor retreated from nondeterministic-in-deterministic-container. AgentML's design (deterministic core, probabilistic narration only) is the pattern Microsoft converged on.

### F16. Power BI Copilot — "correct syntax, wrong business result" [SNIPPET]
- **Year:** 2025–2026
- **Source:** Colrows analysis quoting a 30-day consultant test; P3 Adaptive; Bismart
- **URLs:** https://colrows.com/blogs/power-bi-copilot-wrong-answers
- **Evidence:** Consultant: "It answers a different, easier question and presents it as if that's what you asked." Same tester: "Copilot generated the DAX in 3 seconds. It took me 45 minutes to fix what it got wrong."
- **Failure modes (documented taxonomy):** wrong filter context, wrong-table joins, hallucinated measure names, filter-order errors in time intelligence; "runs without errors but returned incorrect numbers... looks right until someone checks."
- **AgentML implication:** Four-eyes review is the only mitigation offered today; automated deterministic verification is the scalable substitute.

### F17. Copilot adoption: 70% of Fortune 500 licensed — but usage is thin [VERIFIED for Gartner 2024 abstract; SNIPPET for the rest]
- **Year:** 2024–2026
- **Source:** Gartner 2024 Digital Workplace GenAI survey; Microsoft FY2025 earnings; Gartner 2025 M365 & Copilot survey
- **URLs:** https://www.gartner.com/en/documents/5659223 ; https://finance.yahoo.com/news/microsoft-copilot-sees-solid-market-153600429.html
- **Evidence:** Gartner 2024: "Only 6% reported finishing their pilot and actively moving to a large-scale deployment." Microsoft (Q1 FY2025): "nearly 70% of Fortune 500 companies now utilize Microsoft 365 Copilot." Gartner 2025: of finished pilots, "five percent said their organisations were moving to larger deployment in 2025."
- **AgentML implication:** Licensing ≠ trust. The stalled rollout is a trust deficit — deterministic guarantees are the unblocking mechanism.

### F18. Tableau Pulse — deterministic statistics as ground truth (vendor's own architecture) [VERIFIED]
- **Year:** 2024–2025
- **Source:** Tableau help — "The Insights Platform and Insight Types in Tableau Pulse"; Salesforce engineering blog
- **URLs:** https://help.tableau.com/current/online/en-gb/pulse_insights_platform_insight_types.htm
- **Evidence:** Docs: Pulse "starts by using standardised, deterministic statistical models to detect facts about metrics that are guaranteed to be accurate. These facts act as the ground truth." Engineering blog: LLM-only summarization failed — values "would often be modified incorrectly, entirely omitted, or included in a repetitive manner," so they added a templating step.
- **AgentML implication:** The strongest possible validation: a top BI vendor independently converged on AgentML's exact architecture — deterministic facts computed first, LLM narrates second.

### F19. Tableau Pulse criticism — no evaluation framework, no observability [SNIPPET]
- **Year:** 2025–2026
- **Source:** nao (getnao.io) review of Tableau AI
- **URL:** https://getnao.io/blog/tableau-next-review
- **Evidence:** "We found no evaluation framework to measure how often an answer is right before rolling it out" and "no log of the questions asked, the query that ran and the answer given."
- **AgentML implication:** Even the deterministic-grounded incumbent lacks measurement and audit logging — AgentML's benchmark + audit-trail features are differentiators in the incumbent's gap.

### F20. Google Sheets Gemini — no whole-sheet auditing [SNIPPET]
- **Year:** 2026
- **Source:** Office-AI guide; SpreadsheetAgent guide
- **URLs:** https://www.office-ai.live/blog/gemini-for-google-sheets
- **Evidence:** "It answers prompts; it doesn't audit. It won't, on its own, sweep a whole sheet for broken references"
- **AgentML implication:** "No error ≠ correct" is the core spreadsheet-AI blind spot; deterministic validation sweeps every row/formula, not just visible failures.

---

## Part 7 — Snowflake Cortex Analyst

### F21. The 90%+ claim — verified, and precisely scoped [VERIFIED]
- **Year:** 2024 (blog), reaffirmed 2025–2026
- **Source:** Snowflake engineering blog — "Evaluating Text-to-SQL Accuracy for Real-World Business Intelligence Scenarios" (Aug 29, 2024)
- **URL:** https://www.snowflake.com/en/blog/engineering/cortex-analyst-text-to-sql-accuracy-bi
- **Evidence:** Blog: agentic AI + semantic model "achieve an impressive 90%+ SQL accuracy on real-world use cases" on an "internal benchmark suite of 150 questions." GPT-4o single-shot: "its accuracy plummeted to 51%."
- **Failure modes (documented in Snowflake's own examples):** GPT-4o-class single-shot fails on nonconsecutive time axes (LAG), rolling-window filter order, business-metric definitions. Independent reviewers report real-world plateau "60 to 70%" when semantic definitions are inconsistent [SNIPPET].
- **AgentML implication:** 90% is achievable only with (a) a curated semantic layer and (b) an internal benchmark — i.e., **verification scaffolding, not model capability, creates the accuracy**. AgentML productizes that scaffolding for everyone.

### F22. Independent context: enterprise text-to-SQL collapses off the demo set [VERIFIED]
- **Year:** 2024–2025 (Spider 2.0, ICLR 2025)
- **Source:** Lei et al., "Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows"
- **URL:** https://arxiv.org/abs/2411.07763
- **Evidence:** "based on o1-preview, our code agent framework successfully solves only 21.3% of the tasks, compared with 91.2% on Spider 1.0 and 73.0% on BIRD."
- **AgentML implication:** The 90%-vs-21% spread is the industry's honesty gap. AgentML's domain harnesses with known-answer gates can publish reproducible accuracy.

---

## Part 8 — Academic evaluations of conversational data agents

### F23. "Is GPT-4 a Good Data Analyst?" — yes at entry level, with measured gaps [VERIFIED]
- **Year:** 2023
- **Source:** Cheng et al., arXiv:2305.15038
- **URL:** https://arxiv.org/abs/2305.15038
- **Evidence:** "GPT-4 can beat an entry-level data analyst and an intern data analyst" but seniors score higher: figure correctness 0.79 vs GPT-4's 0.73; analysis correctness 0.98 vs 0.82.

### F24. DABStep (Adyen + Hugging Face) — hard multi-step data analysis at 14.55% [VERIFIED]
- **Year:** 2025
- **Source:** "DABstep: Data Agent Benchmark for Multi-step Reasoning" — built on 450+ real Adyen financial-data tasks
- **URL:** https://arxiv.org/html/2506.23719v1
- **Evidence:** "Top-performing agents, such as o4-mini, achieve only 14.55% accuracy" on the Hard split (84% of tasks). Baselines: o3-mini 16%, R1 13%, Claude Sonnet 12%, DeepSeek V3 6%.
- **AgentML implication:** On real payment-company data, multi-step analysis is unsolved for raw LLM agents (single digits to mid-teens).

### F25. DataAgentBench (UC Berkeley EPIC + PromptQL/Hasura) — 38–57% on enterprise questions [VERIFIED]
- **Year:** 2026 (EMNLP 2026 main)
- **Source:** "Can AI Agents Answer Your Data Questions? A Benchmark for Data Agents"
- **URL:** https://aclanthology.org/2026.emnlp-main.1872.pdf
- **Evidence:** v1: "the best frontier model (Gemini-3-Pro) achieves only 38% pass@1 accuracy" (54 queries, 12 datasets, 4 DBMS). Camera-ready: 104 queries, 17 datasets — "the best state-of-the-art agent achieves only 57% pass@1."
- **AgentML implication:** The most enterprise-realistic academic benchmark shows ~4-6 in 10 questions answered wrong by frontier agents; industry context is the differentiator.

### F26. EDA agents are fragile even when averages look fine [VERIFIED]
- **Year:** 2026
- **Source:** "Business Utility of Large Language Models as Exploratory Data Analysis Agents," arXiv:2606.00051
- **URL:** https://arxiv.org/abs/2606.00051
- **Evidence:** "current LLMs remain operationally fragile as autonomous EDA agents, with instability emerging as the main obstacle to dependable deployment." Best config: mean Jaccard 0.8748 but "Business utility" drops to 0.6952 after variability discounting.

### F27. Production EDA systems still depend on heavy scaffolding [VERIFIED]
- **Year:** 2024–2025
- **Source:** Bao et al., "Towards Automated Cross-domain Exploratory Data Analysis through Large Language Models" (PingCAP TiInsight/TiSQL), arXiv:2412.07214
- **URL:** https://arxiv.org/abs/2412.07214
- **Evidence:** "TiSQL achieves an execution accuracy of 86.3% on the Spider dataset using GPT-4" but only 82.3% execution success on real-world EDA over six months of public testing.

### F28. LLM-generated analysis code fails silently, not loudly [VERIFIED]
- **Year:** 2024–2025
- **Source:** Wang et al., "Towards Understanding the Characteristics of Code Generation Errors Made by LLMs"
- **URL:** https://arxiv.org/html/2406.08731
- **Evidence:** Of 557 incorrect solutions by six LLMs on HumanEval, "most of the incorrect code solutions are compilable and runnable without any compilation errors."
- **AgentML implication:** For data agents, the analogous class is "code runs, numbers wrong." Test-oracle gates (deterministic findings) are the only reliable detector.

---

## Part 9 — Prompt injection & data exfiltration against data agents

### F29. CSV → reverse shell: untrusted cell text hijacks the analysis agent [VERIFIED]
- **Year:** 2024–2025
- **Source:** Secure Ideas — "Prompt Injection" blog (PoC: LLM CSV-analysis app with Python execution)
- **URL:** https://www.secureideas.com/blog/prompt-injection
- **Evidence:** Payload embedded in the CSV's data cells is incorporated into the prompt; "The payload executed and landed us a reverse shell."
- **AgentML implication:** Data files are untrusted input. Fixed action catalogs + no free-form exec close this class.

### F30. ChatGPT Code Interpreter lacked session isolation — your CSV leaked to other GPTs [VERIFIED]
- **Year:** 2024 (disclosed/fixed May 2024)
- **Source:** Johann Rehberger, Embrace The Red — "ChatGPT: Lack of Isolation between Code Interpreter sessions of GPTs"
- **URL:** https://embracethered.com/blog/posts/2024/lack-of-isolation-gpts-code-interpreter
- **Evidence:** "If you upload your own personal finance CSV to do some data analysis with ChatGPT, and then you use another custom third party GPT, the third party custom GPT has full access to your personal CSV file."
- **AgentML implication:** Multi-tenant data isolation must be architectural, not patched.

### F31. Personal-data exfiltration from ChatGPT via prompt injection [VERIFIED]
- **Year:** 2024
- **Source:** "Exfiltration of personal information from ChatGPT via prompt injection," arXiv:2406.00199
- **URL:** https://arxiv.org/html/2406.00199v1
- **Evidence:** Attack bypasses OpenAI's variable-URL defense with pre-enumerated URLs: "This allows us to query the user's data up to a granularity of our choosing" — including binary-search extraction of phone numbers/postal codes.

### F32. SpAIware: prompt-injection C2 inside the analyst's own tool [VERIFIED]
- **Year:** 2024
- **Source:** Rehberger, Black Hat EU-24 — "SpAIware: Advanced Prompt Injection Exploits" (slides)
- **URL:** https://i.blackhat.com/EU-24/Presentations/EU-24-Rehberger-SpAIware-Advanced-Prompt-Injection-Exploits.pdf
- **Evidence:** Attack chain in Code Interpreter: "Prompt Injection → Remote Code Execution → Data Exfil"; prompt-injection-powered Command & Control via ChatGPT Memory with GitHub as C2 channel.
- **AgentML implication:** Threat model must assume hostile data. An analysis platform whose "agent" cannot be steered by the data it reads removes the entire C2 primitive.

### F33. Hallucinated analytics at organizational scale (cautionary case) [SNIPPET]
- **Year:** 2025–2026
- **Source:** Reddit-viral case summarized by J. Hunter (Facebook) — an AI agent answering leadership metric questions for ~3 months with fabricated numbers
- **URL:** https://www.facebook.com/jhunter101/posts/3894907220810161
- **Evidence:** "The numbers were completely fake... The AI was inventing plausible-sounding percentages. For three months."
- **AgentML implication:** Continuous deterministic re-verification against the lake is the only alarm for silent systemic fabrication consumed by executives.

---

## Top 5 AgentML Studio Opportunities (ranked, evidence-backed)

**1. Be the deterministic verification layer for conversational analytics — the gap every source confirms.**
Evidence chain: vendor disclaimers (F12 Databricks; F14 Microsoft "avoid... finance, legal, or medical"), structural theory (F4: guessing is optimal under benchmark grading), and measured reality (F3 CWI: correlation accuracy 24% at 4k tokens; F24 DABStep 14.55% hard; F25 DAB 38–57%; F22 Spider 2.0 21.3% vs 91.2% Spider 1.0). No incumbent ships verified answers; every incumbent ships a disclaimer. ~90 deterministic gates = the missing product category.

**2. Adopt the architecture Tableau already validated — deterministic facts first, LLM narration second — and sell it to everyone else.**
Evidence: F18 — Tableau Pulse's docs state insights "start by using standardised, deterministic statistical models to detect facts... guaranteed to be accurate," adopted after Salesforce engineers found LLM-only summarization "modified incorrectly, entirely omitted, or included in a repetitive manner." Snowflake's 90%+ (F21) likewise comes from curated semantic scaffolding, not the model. AgentML's gates + versioned semantics + narrative-on-top is the proven pattern — without requiring a per-customer curation army.

**3. Own reproducibility: hash-verified, replayable analysis where competitors are structurally nondeterministic.**
Evidence: F11 Julius users can't reproduce runs; F13 Genie "might occasionally receive different outputs when submitting the same prompt"; F15 Excel killed =COPILOT() because results "may change over time even when the same arguments" are given; F26 academia formally shows instability, not accuracy, is the deployment blocker. Replayable training + hash-verified splits is a claim no chat-based competitor can make.

**4. Target regulated/high-stakes verticals the incumbents explicitly disclaim.**
Evidence: Microsoft's own FAQ bans Excel Copilot from "finance, legal, or medical" decisions (F14); Databricks demands human review of all AI code (F12); Gartner shows Copilot deployments limited to "low-risk or trusted users" (F17). AgentML's 7 industry harnesses with domain gates land exactly where the incumbents' terms of use refuse to go.

**5. Make security-by-default a headline feature: prompt-injection-proof data handling.**
Evidence: pandas-ai's own README leads with sandboxing to "mitigate the risk of malicious attacks" amid documented RCE/file-read-write via dataframe text (F5, F6); CSV-borne reverse shells (F29); ChatGPT's cross-session CSV leak (F30); arbitrary-granularity personal-data extraction (F31); SpAIware C2 (F32). A pipeline where data cannot become instructions — fixed action catalog, no free-form exec, no network egress, per-run isolation — converts the attack class into a checkbox on the security questionnaire.

---

## Sources (all URLs)

1. https://help.openai.com/en/articles/8983719-what-are-the-file-upload-size-restrictions
2. https://www.reddit.com/r/ChatGPT/comments/168jps9/chatgpt_pro_code_interpreter_advanced_data
3. https://aclanthology.org/2025.trl-1.21/ · https://ir.cwi.nl/pub/36075
4. https://arxiv.org/abs/2509.04664
5. https://github.com/sinaptik-ai/pandas-ai
6. https://github.com/sinaptik-ai/pandas-ai/issues/399 ; https://github.com/gventuri/pandas-ai/issues/412
7. https://github.com/gventuri/pandas-ai/issues/851 ; https://github.com/Sinaptik-AI/pandas-ai/issues/1165 ; https://github.com/sinaptik-ai/pandas-ai/issues/1326 ; https://github.com/gventuri/pandas-ai/issues/722
8. https://arxiv.org/abs/2303.02927 · https://microsoft.github.io/lida
9. https://hex.tech/blog/magic-ai
10. https://deepnote.com/blog/beyond-ai-chatbots-how-we-tripled-engagement-with-deepnote-ai
11. https://julius.ai/docs/faqs · https://aibirdview.com/blog/julius-ai-review · https://plotstudio.ai/julius-ai-review · https://www.reddit.com/r/dataanalysis/comments/1rpfluw/julius_ai_alternatives_whats_actually_worth_trying
12. https://docs.databricks.com/aws/en/databricks-ai/databricks-ai-trust
13. https://docs.databricks.com/aws/en/genie-agents/best-practices ; https://docs.databricks.com/aws/en/genie-agents/talk-to-genie ; https://docs.databricks.com/aws/en/genie-agents/tune-quality ; https://docs.databricks.com/aws/en/genie-agents/monitor ; https://docs.databricks.com/aws/en/genie-agents/troubleshooting
14. https://support.microsoft.com/en-us/Excel/copilot/frequently-asked-questions-about-copilot-in-excel
15. https://office-watch.com/2026/excel-copilot-function-removed · https://www.refontelearning.com/blog/copilot-in-excel-feature-retired
16. https://colrows.com/blogs/power-bi-copilot-wrong-answers · https://p3adaptive.com/blog-copilot-wrong-answers-power-bi · https://blog.bismart.com/en/power-bi-copilot-errors-wrong-answers
17. https://www.gartner.com/en/documents/5659223 · https://www.computerworld.com/article/3542000/microsoft-365-copilot-rollouts-slowed-by-data-security-roi-concerns.html · https://www.techpartner.news/news/gartner-microsoft-copilot-hype-offset-by-roi-and-readiness-realities-618118 · https://finance.yahoo.com/news/microsoft-copilot-sees-solid-market-153600429.html
18. https://help.tableau.com/current/online/en-gb/pulse_insights_platform_insight_types.htm · https://help.tableau.com/current/tableau/en-us/tableau_gai_einstein_trust.htm · https://www.salesforce.com/blog/tableau-pulse/
19. https://getnao.io/blog/tableau-next-review
20. https://www.office-ai.live/blog/gemini-for-google-sheets · https://www.spreadsheetagent.com/blogs/gemini-google-sheets-ai-features
21. https://www.snowflake.com/en/blog/engineering/cortex-analyst-text-to-sql-accuracy-bi · https://venturebeat.com/ai/snowflake-launches-cortex-analyst-an-agentic-ai-system-for-accurate-data-analytics · https://www.mistral.ai/customers/snowflake
22. https://arxiv.org/abs/2411.07763 (Spider 2.0)
23. https://arxiv.org/abs/2305.15038 (Is GPT-4 a Good Data Analyst?)
24. https://arxiv.org/html/2506.23719v1 · https://huggingface.co/blog/dabstep (DABStep)
25. https://aclanthology.org/2026.emnlp-main.1872.pdf (DataAgentBench)
26. https://arxiv.org/abs/2606.00051 (EDA agents business utility)
27. https://arxiv.org/abs/2412.07214 (TiInsight/TiSQL)
28. https://arxiv.org/html/2406.08731 (LLM code-error taxonomy)
29. https://www.secureideas.com/blog/prompt-injection
30. https://embracethered.com/blog/posts/2024/lack-of-isolation-gpts-code-interpreter
31. https://arxiv.org/html/2406.00199v1
32. https://i.blackhat.com/EU-24/Presentations/EU-24-Rehberger-SpAIware-Advanced-Prompt-Injection-Exploits.pdf
33. https://www.facebook.com/jhunter101/posts/3894907220810161

**Caveats:** Vendor accuracy figures (Snowflake 90%+, Genie 54→100%, Microsoft ROI ranges) are vendor-reported and marked as such. Julius Trustpilot numbers are small-sample (22–66 reviews) and skew negative. Two secondary claims from the brief could not be primary-verified and are excluded or tagged UNVERIFIED. DABStep vendor-leaderboard claims of >90% post-date the peer-reviewed 14.55% baseline and are not independently verified.
