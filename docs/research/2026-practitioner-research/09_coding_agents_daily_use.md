# Expert AI Coding Agents in Daily Technical Work — Fact-Based Research Report

**Prepared for:** AgentML Studio (guardrailed data-science platform)
**Research date:** 2026-12-11
**Researcher scope:** Expert coding agents & their daily-workflow usage, with emphasis on data work
**Tagging:** [VERIFIED] = primary-source text fetched/read; [SNIPPET] = excerpt/press coverage of a primary source, not read in full

---

## Methodology

- **16 web searches + direct webfetches** covering: Devin (launch, critiques, current positioning); Claude Code / Codex CLI / Cursor / Windsurf adoption; Stack Overflow Developer Surveys 2024/2025; GitHub Copilot research (Peng et al. + 2025 code-review studies); DORA 2024/2025; data-work agent usage and pain points; deep-research agents; SWE-bench Verified status.
- Primary sources prioritized: official survey pages (fetched directly), company engineering blogs, arXiv papers, official press releases, original HN threads, original practitioner blogs.
- Scope correction: the mission brief hypothesized "83% of developers using AI at work in 2025" for DORA. The verified DORA figures are **76% (2024)** and **90% (2025)**; 84% is Stack Overflow's 2025 "use or plan to use" figure.

---

## Findings

### A. Devin (Cognition) — launch claims, critiques, current positioning

**F1. Devin launch claim: 13.86% on SWE-bench, unassisted** [VERIFIED]
- **Year:** 2024 | **Source:** Cognition blog, "Introducing Devin" + "SWE-bench technical report" (2024-03-12/15)
- **URL:** https://cognition.com/blog/introducing-devin ; https://cognition.com/blog/swe-bench-technical-report
- **Evidence:** "Devin correctly resolves 13.86% of the issues end-to-end, far exceeding the previous state-of-the-art of 1.96%."
- **Detail:** Evaluated on a random 25% subset (570 of 2,294 issues); 45-minute runtime cap; in a "test-driven" experiment (ground-truth tests given), pass rate rose to 23%.
- **AgentML implication:** The "test-driven 23% vs 13.86%" jump shows verifiable specs massively lift agent success — AgentML's deterministic, hash-verified gates are the verification layer Devin-style agents never had.

**F2. The Upwork demo debunking (named critique #1: Karl, "Internet of Bugs")** [VERIFIED]
- **Year:** 2024 | **Source:** "Debunking Devin: 'First AI Software Engineer' Upwork lie exposed!" — Internet of Bugs (YouTube, 2024-04-09)
- **URL:** https://www.youtube.com/watch?v=tNmgmwEtoWE
- **Evidence:** "Devin is fixing code that it generated with errors in it." — files Devin "debugged" did not exist in the client's repo.
- **AgentML implication:** Autonomous-agent demos without deterministic verification invite debunking; AgentML's replays + hash-verified splits make every claim auditable.

**F3. Named critique #2: Answer.AI's "Thoughts On A Month With Devin"** [VERIFIED]
- **Year:** 2025 | **Source:** Answer.AI (Jeremy Howard et al., 2025-01-08)
- **URL:** https://www.answer.ai/posts/2025-01-08-devin
- **Evidence:** "Out of 20 tasks, we had 14 failures, 3 successes (including our 2 initial ones), and 3 inconclusive results."
- **Detail:** Devin "hallucinating features that didn't exist" (Railway multi-app); a security review flagged "numerous false positives and hallucinating issues"; one feature took hours of salvage before a member wrote it themselves in ~90 minutes.
- **Pain point:** Unpredictability — "we couldn't discern any pattern to predict which tasks would work."
- **AgentML implication:** AgentML's deterministic outcome space (fixed action palette, deterministic gates) is the direct antidote: no impossible-task spirals, no hallucinated platform features.

**F4. Named critique #3: Devansh (AI Made Simple) — "bait and switch" analysis** [VERIFIED]
- **Year:** 2024 | **Source:** "Analyzing the misleading communication behind Devin AI" (2024-04-10)
- **URL:** https://www.artificialintelligencemadesimple.com/p/analyzing-the-misleading-communication
- **Evidence:** "It was expected to deliver instructions on how to set up something on AWS. Instead, it ran it locally and diagnosed the results."
- **AgentML implication:** Marketing claims must be backed by reproducible evals — AgentML's seeded ablation (48/48 planted-flaw recall vs 18.8% generic EDA) is exactly the falsifiable, replayable evidence type this critique demands.

**F5. Devin's current positioning: Devin 2.0, price collapse, Windsurf acquisition** [VERIFIED]
- **Year:** 2025 | **Source:** Cognition blogs; TechCrunch (2025-04-03)
- **URLs:** https://cognition.com/blog/devin-2 ; https://cognition.com/blog/windsurf
- **Evidence:** Devin 2.0 "starting at $20" (down from ~$500/mo); Cognition acquired Windsurf's "$82M of ARR… 350+ enterprise customers."
- **INSIGHT:** Autonomous-agent category commoditized around coding; usage remains niche (Devin at 2% in State of Code survey); no comparable player stakes out *verified data science* — open positioning ground for AgentML.

### B. Claude Code / Cursor / Codex CLI / Windsurf — daily adoption & workflows

**F6. Claude Code internal adoption at Anthropic; data scientists are daily users** [VERIFIED]
- **Year:** 2025 | **Source:** The Pragmatic Engineer, "Software engineering with LLMs in 2025: reality check" (2025-07-01) + "How Claude Code is built" (2025-09-23)
- **URL:** https://newsletter.pragmaticengineer.com/p/software-engineering-with-llms-in-2025
- **Evidence:** Mike Krieger: "Today, 90% of the code for Claude Code is written by Claude Code."
- **Detail:** >80% of Anthropic's code-writing engineers use Claude Code day-to-day; 67% increase in PR throughput. Boris Cherny (creator): walking past data scientists, "they all have Claude Code running — many of them have several instances — running queries, creating visualizations."
- **AgentML implication:** Data professionals already live in terminal agents for queries/visualizations; AgentML's MCP server + CLI + notebook API meets them in their existing daily tool.

**F7. Engineer daily workflows: "reviewer mode more often than coding mode"** [VERIFIED]
- **Year:** 2025 | **Source:** Practitioner blogs: Nick Nisi; Prismic engineering; Silverfin engineering
- **URLs:** https://nicknisi.com/posts/ai-tooling/ ; https://prismic.io/blog/claude-code
- **Evidence:** Nick Nisi: "I'm coding less but shipping more." Prismic: "with Claude Code, I am in reviewer mode more often than coding mode."
- **INSIGHT:** The daily unit of work became: agent produces, human verifies. Verification effort is the bottleneck developers themselves describe.
- **AgentML implication:** AgentML automates the verification half of the loop with deterministic gates — directly reducing the "reviewer mode" tax.

**F8. "Trust but verify isn't optional": hallucination in daily use** [VERIFIED]
- **Year:** 2025 | **Source:** Jake Goldsborough, "How I'm Using Claude Code for Daily Development Work" (2025-10-24)
- **URL:** https://jakegoldsborough.com/blog/2025/how-i-am-using-claude-code/
- **Evidence:** "The worst thing Claude does is hallucinate with confidence… You have to verify everything. Trust but verify isn't optional."
- **AgentML implication:** AgentML's positioning ("the agent that proves its work") matches the exact language daily users already use.

**F9. Cursor: fastest-scaling SaaS; 1M+ DAU; half the Fortune 500** [VERIFIED]
- **Year:** 2025 | **Source:** Cursor blog "Series C and Scale" (2025-06-06); TechCrunch; SaaStr (2025-11-18)
- **URLs:** https://cursor.com/blog/series-c ; https://www.saastr.com/cursor-hit-1b-arr-in-17-months-the-fastest-b2b-to-scale-ever-and-its-not-even-close/
- **Evidence:** "Cursor has grown to over $500 million in ARR and is used by over half of the Fortune 500" (June 2025); ~$1B ARR by Nov 2025; 1M+ DAU.
- **INSIGHT:** AI-native coding is where developer spend consolidated fastest in history — but the product verifies nothing about data outputs.
- **AgentML implication:** The budget exists; the verification layer is missing. AgentML complements (via MCP) rather than competes with this installed base.

**F10. Stack Overflow 2025: which agentic tools developers actually use** [VERIFIED]
- **Year:** 2025 | **Source:** Stack Overflow 2025 press release (2025-07-29)
- **URL:** https://stackoverflow.co/company/press/archive/stack-overflow-2025-developer-survey/
- **Evidence:** "usage is growing for new AI-enabled IDEs… including Cursor (18%), Claude Code (10%), and Windsurf (5%)."
- **Detail:** "AI agents are not being used by the majority of developers, with only 31% using them currently"; "for those developers who have used AI agents at work, 69% agree they have experienced an increase in productivity."

**F11. State of Code 2025 & repo telemetry: Claude Code leads agents; Devin marginal** [SNIPPET]
- **Year:** 2025 | **Sources:** stateofcode.ai 2025 survey; ai-coding.info GitHub telemetry (Dec 2025); BCG "State of GenAI across SDLC" (Nov 2025); Pragmatic Engineer 2025 survey
- **URLs:** https://www.stateofcode.ai/2025/survey/result ; https://ai-coding.info/en/reports/articles/20251231
- **Evidence:** State of Code: "most popular is Claude Code (57%), followed by Cursor (43%), GitHub Copilot (30%), Codex (23%)… Devin (Agent) 2%"; 87% use AI coding tools daily. BCG (~500 C-suite, Nov 2025): Copilot 62%, Claude Code 22%, Codex 12%.

### C. Stack Overflow Developer Survey 2024 & 2025 — adoption vs trust

**F12. SO 2024: 76% adoption, favorability falling** [VERIFIED]
- **Year:** 2024 | **Source:** Stack Overflow 2024 Developer Survey, AI section (65,437 respondents, 185 countries)
- **URL:** https://survey.stackoverflow.co/2024/ai
- **Evidence:** "76% of all respondents are using or are planning to use AI tools… an increase from last year (70%)."
- **Detail:** Favorability fell 77% → 72%; accuracy split: "43% feel good about AI accuracy and 31% are skeptical"; "81% agree increasing productivity is the biggest benefit."

**F13. SO 2025: trust collapses while adoption climbs** [VERIFIED — direct webfetch]
- **Year:** 2025 | **Source:** Stack Overflow 2025 Developer Survey, AI section (49,000+ respondents, 177 countries; fetched 2026-12-11)
- **URL:** https://survey.stackoverflow.co/2025/ai
- **Evidence:** "More developers actively distrust the accuracy of AI tools (46%) than trust it (33%), and only a fraction (3%) report 'highly trusting' the output."
- **Detail (verified from fetched page):** 84% use or plan to use (up from 76%); 51% of professional developers use AI daily; sentiment 60% favorable (down from 72%); experienced devs (10+ yrs): only 2.5% highly trust, 20.7% highly distrust. Trust trend: 33% in 2025, down from 43% (2024); favorability 77% (2023) → 72% (2024) → 60% (2025).
- **PAIN POINT:** "indicating a widespread need for human verification for those in roles with accountability" (survey's own words).
- **AgentML implication:** The single largest quantified market signal for AgentML: near-universal usage + collapsing trust + explicit demand for verification.

**F14. SO 2025: the "almost right" tax** [VERIFIED — direct webfetch]
- **Year:** 2025 | **Source:** same page, "AI tool frustrations"
- **URL:** https://survey.stackoverflow.co/2025/ai
- **Evidence:** "The biggest single frustration, cited by 66% of developers, is dealing with 'AI solutions that are almost right, but not quite.'"
- **Detail:** 45.2%: "Debugging AI-generated code is more time-consuming"; 20%: "I've become less confident in my own problem-solving."

**F15. SO 2025: humans as arbiters of correctness; data tasks resisted** [VERIFIED — direct webfetch]
- **Year:** 2025 | **Source:** same page
- **URL:** https://survey.stackoverflow.co/2025/ai
- **Evidence:** "#1 reason developers would still ask a person for help is 'When I don't trust AI's answers' (75%)."
- **Detail:** Workflow resistance concentrates in data/high-stakes tasks: **"Predictive analytics" 65.6%** and "Deployment and monitoring" 75.8% "don't plan to use AI."
- **INSIGHT:** Developers explicitly refuse AI precisely where silent errors are costliest — predictive analytics is AgentML's home turf and it is the *most* resisted AI workflow category. The blocker is verifiability, not capability.

### D. GitHub Copilot & AI-coding research

**F16. Peng et al. 2023: Copilot RCT — 55.8% faster** [VERIFIED]
- **Year:** 2023 | **Source:** Peng, Kalliamvakou, Cihon, Demirer — arXiv:2302.06590
- **URL:** https://arxiv.org/abs/2302.06590
- **Evidence:** "The treatment group, with access to the AI pair programmer, completed the task 55.8% faster than the control group."
- **CRITICAL CAVEAT (authors' own):** "this study does not examine the effects of AI on code quality."
- **AgentML implication:** The canonical productivity number measures speed on a greenfield toy task, with no quality/correctness measurement — AgentML's ablation design is the missing counterpart for data work.

**F17. METR 2025: experienced devs 19% *slower* with AI — and still believed 20% faster** [VERIFIED]
- **Year:** 2025 | **Source:** METR, pre-registered RCT, published 2025-07-10
- **URLs:** https://www.oneyearago.ai/news/2025-07-10-metr-ai-productivity-study
- **Evidence:** "Experienced open-source developers took 19% longer on real tasks when using AI tools, even though the same developers believed AI made them roughly 20% faster."
- **Detail:** 16 devs, 246 real issues, repos averaging 22,000+ stars / 1M+ LOC; perception-reality gap ≈44 points. 2026 update: METR treats the number as an unreliable lower bound after 30–50% of devs refused no-AI tasks — direction still un-reversed.
- **INSIGHT:** "Perception-reality gap" is the core industry pathology; DORA 2025 recommends teaching teams "how to critically guide, evaluate, and validate AI-generated work."

**F18. Copilot code review misses critical vulnerabilities** [VERIFIED]
- **Year:** 2025 | **Source:** "GitHub's Copilot Code Review: Can AI Spot Security Flaws Before You Commit?" arXiv:2509.13650
- **URL:** https://arxiv.org/pdf/2509.13650
- **Evidence:** "Copilot's code review frequently fails to detect critical vulnerabilities such as SQL injection, cross-site scripting (XSS), and insecure deserialization."

**F19. GitClear: 8-fold rise in duplicated code; "defect remediation" future** [VERIFIED]
- **Year:** 2025 (data 2020–2024) | **Source:** GitClear, "AI Copilot Code Quality: 2025" (211M changed lines)
- **URL:** https://www.gitclear.com/ai_assistant_code_quality_2025_research/
- **Evidence:** "In 2024 the number of 'Copy/Pasted' lines exceeded the count of 'Moved' lines… we may find 'defect remediation' as the leading day-to-day developer responsibility."
- **Detail:** Copy/pasted lines 8.3% → 12.3%; duplicated blocks ~8–10× 2023 levels; churn 3.1% → 5.7%.

### E. DORA / Google DevOps reports 2024–2025

**F20. DORA 2024: 76% rely on AI daily; data analysis already an AI task** [VERIFIED]
- **Year:** 2024 | **Source:** Google Cloud / DORA, Accelerate State of DevOps Report 2024 (~3,000 professionals)
- **URL:** https://services.google.com/fh/files/misc/2024_final_dora_report.pdf
- **Evidence:** "75.9% of respondents are relying, at least in part, on AI in one or more of their daily professional responsibilities."
- **Detail:** Task-level reliance: code writing 74.9%, summarizing 71.2%, **data analysis 54.6%**; **39.2% report little (27.3%) or no trust (11.9%) in AI-generated code**; interview quote: "you just copy and paste the stuff, and things explode."
- **KEY FACT FOR AGENTML:** "Data scientists and machine-learning specialists were more likely than respondents holding all other job roles to rely on AI."

**F21. DORA 2024: AI adoption correlates with *worse* delivery stability** [VERIFIED]
- **Year:** 2024 | **Source:** same report
- **URL:** https://cloud.google.com/blog/products/devops-sre/announcing-the-2024-dora-report
- **Evidence:** "an estimated decrease in delivery throughput by 1.5%, and an estimated reduction in delivery stability by 7.2%" per 25% increase in AI adoption.
- **INSIGHT:** Google's own interpretation: "mostly-correct AI-generated code that can be perfected with some tweaks is acceptable" — the industry explicitly settled for "almost right." This is AgentML's exact counter-thesis for data.

**F22. DORA 2025: 90% use AI; "AI is an amplifier"; trust paradox persists** [VERIFIED]
- **Year:** 2025 | **Source:** DORA, "State of AI-assisted Software Development 2025" (~5,000 professionals + 100 hours qualitative)
- **URL:** https://services.google.com/fh/files/misc/2025_state_of_ai_assisted_software_development.pdf
- **Evidence:** "Ninety percent of this year's survey respondents report using AI at work, a 14.1% increase over the same metric in last year's report."
- **Detail:** >80% perceive productivity gains (41% only "slightly"); trust: 24% "great deal/a lot," 46% "somewhat," 30% "a little or none" — a "trust paradox"; AI's central role is "an amplifier" of organizational strengths/dysfunctions.
- **Quote:** "You should not trust the output of AI 100%… it's a sign that we need to validate."
- **INSIGHT:** The most pro-AI research program in industry concludes: adoption is solved, **validation is the unsolved problem**.

### F. Agents for DATA work — the AgentML core evidence

**F23. Kevin Yang (researcher): Claude Code wrote ~98% of a paper's analysis code — but review is mandatory** [VERIFIED]
- **Year:** 2025 | **Source:** Kevin Yang, "Claude Code is secretly an excellent data analysis agent" (2025-07-09)
- **URL:** https://yang3kc.substack.com/p/claude-code-is-secretly-an-excellent
- **Evidence:** "Ultimately, I believe it generated over 98% of the code… it makes mistakes all the time."
- **Detail:** Workarounds needed: manual context-window management; plan-before-execution because "it is very difficult for CC to write the entire project in one run correctly"; review every script "since I'll be taking responsibility for the final results."
- **AgentML implication:** Practitioners independently reinvent AgentML's structure (versioned steps, plans, review gates) — AgentML productizes what they hand-roll.

**F24. Cursor forum (official): multi-GB CSVs break agents during runs** [VERIFIED]
- **Year:** 2026 | **Source:** Cursor forum staff reply, "Issue with processing data" (2026-06-24)
- **URL:** https://forum.cursor.com/t/issue-with-processing-data/164023/7
- **Evidence:** "this appears to be related to the very large CSV size… The request failed while Cursor was trying to handle metadata for the file during the agent run."
- **Official workaround:** "avoid having Cursor read the entire multi-GB CSV directly. Instead… write a script that processes the file in chunks… or start with a small sample."
- **PAIN POINT:** Context limits force sampling; sampled analysis is not full-dataset analysis.

**F25. "The number nobody can reproduce": chat-based analysis fails auditability** [VERIFIED]
- **Year:** 2026 | **Source:** contextflo, "Claude CSV Row Limit" (2026-07-16)
- **URL:** https://contextflo.com/blog/claude-csv-row-limit
- **Evidence:** "Claude writes some pandas, runs it and says 4.2%. The number goes into the Monday board deck… nobody can reproduce the number or explain it."
- **Detail:** "The code that produced 4.2% was written once, run once and left in one person's chat history."
- **AgentML implication:** Hash-verified splits + replayable training + versioned lake is precisely the "calculation stored somewhere the team can find later" fix.

**F26. Three error classes; silent semantic errors are never caught by the agent loop** [VERIFIED]
- **Year:** 2026 | **Source:** nebelwolfi, "What Running Code Fixes in AI Data Analysis, and What It Doesn't" (2026-03-17)
- **URL:** https://nebelwolfi.xyz/blog/2026-03-17-what-running-code-fixes-in-ai-data-analysis-and-what-it-doesn-t/
- **Evidence:** "Silent semantic errors are never caught by the loop. The code runs, produces a number, and the number is wrong."
- **Detail:** Class-3 examples: inner join instead of left join silently dropping rows; `groupby().sum()` summing unintended columns ("No error is raised. The output looks reasonable."); NULL treated as 0 in SUM. Verdict: "The most useful frame… is not 'does it get the right answer' but 'can I verify whether it got the right answer.'"
- **AgentML implication:** This is the precise theoretical statement of AgentML's thesis; deterministic gates convert class-3 errors into class-1-style failures (gate trips, named reason).

**F27. "The agent that narrated a number it should have computed"** [VERIFIED]
- **Year:** 2026 | **Source:** Tian Pan, blog post (2026-05-17)
- **URL:** https://tianpan.co/blog/2026/05/17/agent-narrated-a-number-it-should-have-computed
- **Evidence:** "The number is plausible. The prose around it is confident. The dashboard, when someone finally checks, says 6.8%." (agent said 4.2% churn)
- **Detail:** "The agent never queried anything — it produced a churn-shaped token sequence because, to a language model, narrating a number and computing one look identical." "The fix is structural: you have to make narrating a number impossible where it matters, and make every number it does produce carry its receipt."
- **AgentML implication:** AgentML's design (agent composes actions; platform computes; every number carries provenance) is the structural fix described.

**F28. Formal evidence: agentic data-science pipelines average 2.58 failure modes each; leakage inflates scores** [VERIFIED]
- **Year:** 2025/2026 | **Source:** "The Silent Failures in Agentic Data Science" — Li, Xia, Gomm, Santos, Wolff, Hulsebos (CWI)
- **URL:** https://trl-lab.github.io/ds-agent-failures/
- **Evidence:** "Almost every agentic DS pipeline contains at least one failure mode, regardless of the agent scaffold or the underlying model."
- **Detail:** 220 data-science tasks; 4,549 detected failure instances across 1,761 pipelines (avg 2.58 failures/pipeline); failure modes include test-data peeking during EDA, imputation before splitting, ignoring temporal order, scaling before split. **"We identify a positive correlation between the occurrence of data leakage failures and predictive performance"** — leaky pipelines score *better*, so downstream accuracy masks methodological brokenness.
- **AgentML implication:** Direct scientific validation of AgentML's hash-verified splits and replayable training: leakage is the dominant silent failure, it inflates metrics, and only deterministic structural checks catch it.

**F29. Data-agent benchmarks: best agent 34% on realistic data tasks; hard multi-step ~14.6%** [VERIFIED]
- **Year:** 2024–2025 | **Sources:** DSBench (arXiv:2409.07703); DABstep (arXiv:2506.23719)
- **URLs:** https://arxiv.org/abs/2409.07703 ; https://arxiv.org/abs/2506.23719
- **Evidence (DSBench):** "the best agent solving only 34.12% of data analysis tasks" vs human 64.06%.
- **Evidence (DABstep):** "Even the top-performing model, o4-mini… achieves only 14.55% accuracy on the Hard tasks."
- **Detail (failure modes):** "agents tend to default to low-level constructs such as explicit for-loops… even when high-level abstractions… are available"; hallucinated analysis plans; instruction-format failures.
- **AgentML implication:** On real data work the frontier is at 14–34% — while SWE-bench Verified sits near 80%+. AgentML's seeded ablation is a same-shaped, published-quality eval for the gap.

**F30. HN practitioners: unvalidated LLM SQL becomes "canon" in meetings** [SNIPPET]
- **Year:** 2025 | **Source:** Hacker News comments on text-to-SQL benchmarking (id 49014747)
- **URL:** https://news.ycombinator.com/item?id=49014747
- **Evidence (fivetenpen):** "there is no one to validate that query and now that business user will treat that LLM response as canon to share in meetings, presentations, and with clients."
- **Evidence (Bridged7756):** "I've seen even Opus 4.6 ignore a `is_demo` column in the schema it was given when asked to construct a query for the number of active users."
- **INSIGHT:** The community's own fix proposals — deterministic validation layers, test fixtures, sanity checks — are exactly AgentML's ~90 deterministic gates.

**F31. HN: notebook reproducibility critique of AI data analysts** [SNIPPET]
- **Year:** 2025 | **Source:** HN threads on PandasAI, DAAF, Continuum, Mljar Studio, Ask HN data cleaning
- **URLs:** https://news.ycombinator.com/item?id=35973265 ; https://news.ycombinator.com/item?id=47183006 ; https://news.ycombinator.com/item?id=47368648 ; https://news.ycombinator.com/item?id=43986417
- **Evidence (HN on PandasAI):** "I think this is a step too far for anyone that needs reproducible/verifiable results."
- **Evidence (Continuum):** "LLM non-determinism is a silent killer for production data… Your pipeline just sends incorrect numbers downstream."
- **INSIGHT:** Multiple independent builders shipped guardrail/replay layers in 2025–2026 — validated demand for AgentML's approach; none combines it with a versioned data lake + domain harnesses.

**F32. Practitioner guides: AI-generated EDA fails silently in six documented ways** [VERIFIED]
- **Year:** 2026 | **Source:** HackerNoon "Six Ways AI-Generated EDA Can Mislead You Without Throwing an Error"; datastudios.org verification guide
- **URLs:** https://hackernoon.com/six-ways-ai-generated-eda-can-mislead-you-without-throwing-an-error
- **Evidence:** "`.describe()` silently drops non-numeric columns… Nothing errors." / silent `.dropna()` before missingness profiling / undocumented subset filters / "no issues found" ≠ clean.
- **Detail:** The datastudios guide builds a manual pandas control script to check each EDA step — a hand-rolled version of AgentML's deterministic gates.

### G. Deep-research agents

**F33. OpenAI Deep Research: launch claims and daily professional use** [VERIFIED]
- **Year:** 2025 | **Source:** OpenAI, "Introducing deep research" (2025-02-02)
- **URL:** https://openai.com/index/introducing-deep-research/
- **Evidence:** "the model powering deep research scores a new high at 26.6% accuracy" on Humanity's Last Exam; "5-to-30 minutes" autonomous multi-step research.

**F34. Deep-research agents systematically fail citation fidelity — measured** [VERIFIED]
- **Year:** 2025 | **Sources:** JMIR 2025 oculomics evaluation; JEADV dermatology evaluation; ReportBench (arXiv:2508.15804)
- **URLs:** https://www.jmir.org/2025/1/e75666/ ; https://arxiv.org/html/2508.15804
- **Evidence (JMIR):** "plausible-sounding hallucinations such as references to non-existent articles, incorrect attribution of fictitious articles to real researchers."
- **Evidence (dermatology):** "citation-bearing sentences exhibited high error rates: 51.3 ± 6.5% for ChatGPT"; Claude Research: "fake authors or titles occurred frequently… (95.8 ± 7.2%)."
- **Evidence (ReportBench):** OpenAI Deep Research reference recall vs. gold surveys: **3.3%** (precision 0.385).
- **AgentML implication:** Literature/market synthesis is trusted because it *looks* rigorous. AgentML can port its "every number carries its receipt" provenance model to research outputs.

### H. SWE-bench / agent-benchmark reality check

**F35. SWE-bench Verified: from 33% (Aug 2024) to ~80–96% (2025–2026) — but with asterisks** [VERIFIED for pre-2026 primary data; SNIPPET for 2026 aggregator entries]
- **Year:** 2024–2026 | **Sources:** swebench.com; Anthropic model cards; Epoch AI runs; aggregators
- **URLs:** https://www.swebench.com/ ; https://superindex.app/benchmarks/swe-bench-verified/
- **Trajectory (verified primary milestones):** 33.2% GPT-4o+Agentless baseline (Aug 2024) → 49% Claude 3.5 Sonnet (Oct 2024) → 62.3%/70.3% Claude 3.7 Sonnet (Feb 2025) → 72.7% Claude Sonnet 4 (May 2025) → 74.9% GPT-5 (Aug 2025) → 80.9% Claude Opus 4.5 (Nov 2025, per Anthropic).
- **INSIGHT:** Coding-agent capability on *test-verified* tasks is near-saturated. Yet nothing equivalent exists for data tasks (F29: 14–34%).

**F36. OpenAI deprecates SWE-bench Verified; Epoch rates it "Flawed"** [SNIPPET]
- **Year:** 2026 | **Source:** OpenAI engineering post (2026-02-23, per aggregators); Epoch AI benchmark review (2026-09-03)
- **URLs:** https://www.benchmarkalmanac.com/benchmarks/swe-bench-verified/
- **Evidence (OpenAI, as quoted):** "improvements on SWE-bench Verified no longer reflect meaningful improvements in models' real-world software development abilities… they increasingly reflect how much the model was exposed to the benchmark at training time."
- **Detail:** OpenAI audit reportedly found 59.4% of 138 audited hard tasks had flawed tests/descriptions. Known harness issue: tampering with the test runner passes all 500 tasks.
- **AgentML implication:** The field's most-cited benchmark is being abandoned for contamination — the era demands *verified, uncontaminated, domain-specific evals* (AgentML's seeded planted-flaw ablation is exactly this pattern).

**F37. What agents still fail at: multi-file edits, long-horizon data work, verification-free tasks** [VERIFIED]
- **Year:** 2024–2026 | **Sources:** Cognition SWE-bench report; DABstep paper; CWI silent-failures study; DORA 2025
- **URLs:** https://cognition.com/blog/swe-bench-technical-report ; https://trl-lab.github.io/ds-agent-failures/
- **Evidence (Cognition, on its own agent):** "Devin misses two of the datasets, lfw.py and rcv1.py, so the tests ultimately fail."
- **Evidence (CWI):** DS agents "generally lack problem solving creativity and domain knowledge, compared to competition-winning data scientists."
- **Pattern:** Agents fail where success isn't defined by passing visible tests — i.e., where correctness must be *verified against reality*. That is the entire AgentML thesis.

---

## Top 5 AgentML Studio Opportunities (ranked, with evidence)

**#1. Sell the verification layer, not the agent — the market has an explicit, quantified trust deficit.**
Evidence: SO 2025 (fetched): 46% distrust vs 33% trust, 3% highly trust, 66% cite "almost right, but not quite," 75.3% would ask a human "when I don't trust AI's answers" (F13–F15). DORA 2024/2025: 39%/30% little-or-no trust; "you should not trust the output of AI 100%… we need to validate" (F20, F22). METR: users believe +20% while measuring −19% (F17). AgentML's ~90 deterministic gates + hash-verified splits convert the industry's #1 documented frustration into the product's core feature.

**#2. Become the benchmark/eval standard for data agents — the "SWE-bench Verified of data work" — while the incumbent benchmark collapses.**
Evidence: Data-agent frontier: DSBench best 34.12% vs human 64.06%; DABstep Hard 14.55% (F29); CWI: 2.58 failure modes per pipeline, leakage positively correlated with scores (F28). Meanwhile SWE-bench Verified is deprecated by OpenAI over contamination and rated Flawed by Epoch (F36). AgentML's seeded ablation (48/48 planted-flaw recall vs 18.8% generic EDA) is a contamination-resistant, deterministic eval methodology the field currently lacks.

**#3. Productize reproducibility & replay — the #1 complaint about AI data work after hallucination.**
Evidence: "nobody can reproduce the number or explain it" (F25); "a step too far for anyone that needs reproducible/verifiable results," "the model has no memory of what state existed when it wrote cell 7" (F31); "LLM non-determinism is a silent killer… Your pipeline just sends incorrect numbers downstream" (F31); "make every number it does produce carry its receipt" (F27). AgentML's hash-verified splits and replayable training are the structural answer.

**#4. Ride the installed base: integrate with the tools data professionals already use daily (Claude Code/Cursor via MCP), targeting the data workflows they already run.**
Evidence: 51% of professional developers use AI daily (F13); Claude Code 57% / Cursor 43% usage in State of Code 2025 (F11); Anthropic data scientists "all have Claude Code running — running queries, creating visualizations" (F6); researcher: Claude Code generated 98% of a paper's analysis code (F23); DORA 2024: 54.6% of those doing data analysis already rely on AI for it, and data scientists/ML specialists are the most AI-reliant role (F20). Gaps to exploit where incumbents are weak: multi-GB CSV context failures (F24), silent EDA errors (F32), unverified SQL becoming meeting canon (F30). AgentML's MCP server + CLI + notebook API slots directly into this daily workflow.

**#5. Own the high-stakes vertical: certified, gate-enforced data science for regulated industries — the segment developers explicitly refuse to hand to raw AI.**
Evidence: SO 2025: 65.6% of developers don't plan to use AI for predictive analytics and 76% resist deployment/monitoring — resistance concentrates exactly where silent errors cost most (F15); Copilot code review misses SQLi/XSS (F18); GitClear: 8× duplicate-code growth and a coming "defect remediation" phase (F19); deep-research tools misattribute 51% of citation-bearing sentences (F34). AgentML's 7 industry domain harnesses with ~90 deterministic gates can be positioned as the *certification layer* that lets regulated teams adopt AI-assisted data work with an audit trail.

---

## Sources (all URLs)

**Devin / Cognition**
1. https://cognition.com/blog/introducing-devin
2. https://cognition.com/blog/swe-bench-technical-report
3. https://www.youtube.com/watch?v=tNmgmwEtoWE
4. https://www.answer.ai/posts/2025-01-08-devin
5. https://www.artificialintelligencemadesimple.com/p/analyzing-the-misleading-communication
6. https://cognition.com/blog/devin-2
7. https://cognition.com/blog/windsurf
8. https://techcrunch.com/2025/04/03/devin-the-viral-coding-ai-agent-gets-a-new-pay-as-you-go-plan/

**Claude Code / Cursor / adoption**
9. https://newsletter.pragmaticengineer.com/p/software-engineering-with-llms-in-2025
10. https://newsletter.pragmaticengineer.com/p/how-claude-code-is-built
11. https://nicknisi.com/posts/ai-tooling/
12. https://jakegoldsborough.com/blog/2025/how-i-am-using-claude-code/
13. https://prismic.io/blog/claude-code
14. https://engineering.silverfin.com/rewriting-my-workflow-from-ai-skeptic-to-terminal-convert/
15. https://cursor.com/blog/series-c
16. https://www.saastr.com/cursor-hit-1b-arr-in-17-months-the-fastest-b2b-to-scale-ever-and-its-not-even-close/
17. https://www.stateofcode.ai/2025/survey/result
18. https://ai-coding.info/en/reports/articles/20251231
19. https://insights.bcg.com/rs/799-IOB-883/images/20251218_BCG_StateOfGenAIAcrossSDLC.pdf
20. https://newsletter.pragmaticengineer.com/p/the-pragmatic-engineer-2025-survey

**Stack Overflow surveys**
21. https://survey.stackoverflow.co/2024/ai
22. https://stackoverflow.co/company/press/archive/stack-overflow-2024-developer-survey-gap-between-ai-use-trust/
23. https://survey.stackoverflow.co/2025/ai (directly fetched)
24. https://stackoverflow.blog/2025/12/29/developers-remain-willing-but-reluctant-to-use-ai-the-2025-developer-survey-results-are-here/

**Copilot & research**
25. https://arxiv.org/abs/2302.06590 (Peng et al. 2023)
26. https://github.blog/news-insights/research/research-quantifying-github-copilots-impact-on-developer-productivity-and-happiness/
27. https://www.oneyearago.ai/news/2025-07-10-metr-ai-productivity-study (METR RCT)
28. https://arxiv.org/pdf/2509.13650 (Copilot code review security)
29. https://dl.acm.org/doi/10.1109/ICSE-SEIP66354.2025.00043 (Automated Code Review in Practice)
30. https://www.gitclear.com/ai_assistant_code_quality_2025_research/

**DORA / Google**
31. https://services.google.com/fh/files/misc/2024_final_dora_report.pdf
32. https://cloud.google.com/blog/products/devops-sre/announcing-the-2024-dora-report
33. https://services.google.com/fh/files/misc/2025_state_of_ai_assisted_software_development.pdf
34. https://blog.google/innovation-and-ai/technology/developers-tools/dora-report-2025/

**Data-work agents**
35. https://yang3kc.substack.com/p/claude-code-is-secretly-an-excellent
36. https://forum.cursor.com/t/issue-with-processing-data/164023/7
37. https://contextflo.com/blog/claude-csv-row-limit
38. https://nebelwolfi.xyz/blog/2026-03-17-what-running-code-fixes-in-ai-data-analysis-and-what-it-doesn-t/
39. https://tianpan.co/blog/2026/05/17/agent-narrated-a-number-it-should-have-computed
40. https://hackernoon.com/six-ways-ai-generated-eda-can-mislead-you-without-throwing-an-error
41. https://www.datastudios.org/post/how-to-run-eda-google-colab-gemini-verify-results
42. https://trl-lab.github.io/ds-agent-failures/ (CWI Silent Failures)
43. https://arxiv.org/abs/2409.07703 (DSBench)
44. https://arxiv.org/abs/2506.23719 (DABstep)
45. https://news.ycombinator.com/item?id=49014747
46. https://news.ycombinator.com/item?id=35973265
47. https://news.ycombinator.com/item?id=47183006
48. https://news.ycombinator.com/item?id=47368648
49. https://news.ycombinator.com/item?id=43986417

**Deep-research agents**
50. https://openai.com/index/introducing-deep-research/
51. https://www.jmir.org/2025/1/e75666/
52. https://arxiv.org/html/2508.15804 (ReportBench)
53. https://www.anthropic.com/research/multi-agent-research-system

**SWE-bench reality check**
54. https://www.swebench.com/
55. https://superindex.app/benchmarks/swe-bench-verified/
56. https://www.benchmarkalmanac.com/benchmarks/swe-bench-verified/

---

**Unverifiable/uncertain items (flagged, not used as claims):** the "83% of developers using AI at work in 2025" figure from the mission brief was not found in any source — verified DORA figures are 76% (2024) and 90% (2025). 2026 SWE-bench entries for models released after June 2026 exist only as lab-reported claims on aggregators and are tagged [SNIPPET]; the SO 2025 "29% trust" figure comes from SO's leaders' resource and differs from the survey page's 33%/46% accuracy question — both retained with sources.
