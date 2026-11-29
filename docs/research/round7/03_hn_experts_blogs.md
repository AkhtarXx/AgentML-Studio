# HN threads + named expert voices on data agents, evals, semantic layers, verification (2015-2026)
Collected: 2026-11-26 · Agent: L03-hn-experts · Sources opened: ~38 (WebFetch pages and HN Algolia thread JSON) · Searches run: ~30 (14 WebSearch before the budget ran out, plus ~16 HN Algolia queries)

Method note: WebSearch budget ran out mid-lane. Items known only from a search-result summary (not opened) are marked `partial` or `UNVERIFIED`. Dates below are as shown on the fetched page. Today is 2026-11-26.

## Top takeaways (ranked by impact on our project)
1. **Failures are in planning and semantics, not syntax.** The Berkeley/PromptQL Data Agent Benchmark (DAB, arXiv 2603.20576, v3 Oct 2026) says the best agent gets 57% pass@1 on 104 queries, and about 90% of failures are wrong plans or wrong implementations, not wrong data selection (F1). HN practitioners say the same (F6, F8). Gates should check the plan and its assumptions, not only the final number.
2. **A semantic layer is the near-universal prescription, with caveats.** dbt, data.world, the Contoso paired benchmark (+17 to +23 points, p<0.01) and Handy all say so (F3, F4, F5). But the semantic layer must be human-validated (an auto-generated one "degrades"), and it only covers the questions it models (F5, F14). Our domain playbooks are effectively a pre-built semantic layer for 7 industries. That is a strength we should say plainly.
3. **Verification is the unsolved core.** Benn Stancil's "Can analysis ever be automated?" (Aug 2025) argues you cannot know analysis is right without re-deriving it. Randy Au (Aug 2026) says verifying an LLM pipeline is still cheaper than doing the job, if you inspect the actual rows and clusters, not the summary numbers (F9, F10). A `/verify` that re-computes and shows evidence rows fits this directly.
4. **Silent plausible-wrong output is the named enemy.** The "Fail Loudly" RADAR paper (arXiv 2609.32528) calls these "silent errors", and the "Workflow Harnesses" survey (arXiv 2609.35255) lists the missing "verification-repair repository" as an open problem (F20, F21). That is our `/verify` pitch. Others are building toward it, so differentiate.
5. **Experts split on "will analysts be replaced".** Handy (Apr 2025) says accuracy is a "non-issue" under a semantic layer and EDA moves to AI. Stancil moved from skeptic to "it arrives by accident, build and experiment". Randy Au (Feb 2026) calls LLM production SQL "hot garbage". HN is split between "SQL generation is now good, data is the problem" and "works just enough to be dangerous" (F7, F8, F11, F12). Do not claim replacement or a fixed accuracy.
6. **Evals: look at traces, use binary labels, validate the judge.** Hamel, Eugene Yan and Chip Huyen agree that generic metrics and unvalidated LLM judges give false confidence (F16-F19). Our gates are deterministic, which sidesteps the judge problem. We still need an error-analysis loop (which gates fire, which findings humans reject).
7. **Security is a design constraint, not a filter.** Willison's lethal trifecta (private data + untrusted content + exfiltration) applies to our MCP server and Studio (F22, F23). HN consensus: structural isolation, read-only, scoped credentials. Filters are "mitigation, not prevention". Checklist item: Studio's MCP must never hold all three legs.
8. **Cost and bytes guardrails are asked for.** DAB discussion: agents `select *` then join in pandas, and AI SQL costs more than expected. A reader suggests capping bytes billed per query (F2). Consider a cost and row-volume gate in Studio.
9. **Benchmarks are contested.** Vendor numbers (Snowflake 90%, dbt 83%/98%) are self-run on internal sets. Public numbers are far lower (Spider 2.0 about 21-27% for o1-preview-era agents). Leaderboards can be overfit with per-query prompts (F2, F13). Soften any accuracy claim in docs.
10. **Governance and local-only matter to a real buyer segment.** Dataherald's CEO said governance, not accuracy, blocked enterprise deals. Exasol says "text-to-SQL is dead" for confidentiality-bound firms, and HN notes metadata itself leaks (F6, F15). Our local, zero-egress design is a defensible differentiator.

## Findings

### F1 — Best data agent passes only 57% pass@1 on a multi-database benchmark; ~90% of failures are bad plans or implementations
- Year / type: 2026 paper
- Source: "Can AI Agents Answer Your Data Questions? A Benchmark for Data Agents" (Ma, Shankar, et al., UC Berkeley EPIC + PromptQL), https://arxiv.org/abs/2603.20576   Verified: yes (abstract opened). The 90% figure comes from a search summary: partial.
- Evidence: v1 (21 Mar 2026) had 54 queries and a best frontier model at 38% pass@1. v3 (7 Oct 2026) has 104 queries, 17 datasets and 4 DBMSs. The abstract says the "best state-of-the-art agent achieves only 57% pass@1".
- Pain point / failure mode: Wrong plan or implementation, not data selection. Hamel's note on Shankar's talk adds that agents "wrote a plan first and stuck to it even after the data contradicted it" (https://hamel.dev/notes/llm/ai-product-engineering/evals-data-agents.html, note dated 2026-07-15, verified).
- Implication for our harness: Add plan-level gates (declared grain, join keys, filters, denominator) in the report contract. Add a "result contradicts the stated plan" check to `/verify`.

### F2 — Shankar and Handy discussion: leaderboard overfitting, semantic layer helps, agents are inefficient and costly
- Year / type: 2026 blog/podcast (dbt Analytics Engineering Roundup, Dan Poppy, 23 Oct 2026)
- Source: https://roundup.getdbt.com/p/can-data-agents-do-real-analysis   Verified: yes
- Evidence: Best agent 61% pass@1 on the set discussed (this differs from the paper's 57%, so versions and sets differ). Leaderboard scores in the 80s likely overfit with per-query prompts. One prompt-engineered run reached about 85% at about $10,000. Semantic layer "significantly" increased accuracy, but an agent-generated semantic layer with no human review degrades. Agents `select *` and join in pandas. A reader suggests capping bytes billed per query (BigQuery LIMIT does not cut bytes scanned). Shankar says you must read outputs row by row before you can write a judge rubric, because criteria drift.
- Pain point / failure mode: Cost blow-ups, benchmark gaming, unreviewed auto-generated semantics.
- Implication for our harness: New gate or Studio action guard: max rows/bytes scanned. Never auto-accept machine-generated playbook content without a review flag. Treat leaderboard numbers as unreliable.

### F3 — Handy (dbt): with a semantic layer, accuracy is a "non-issue", and EDA will migrate to AI
- Year / type: 2025 blog (Tristan Handy, 6 Apr 2025)
- Source: "How AI will Disrupt BI As We Know It", https://roundup.getdbt.com/p/how-ai-will-disrupt-bi-as-we-know   Verified: yes
- Evidence: Handy says AI will be "meaningfully better at exploratory data analysis than any BI tool". Accuracy is a non-issue when a semantic layer governs the question. Text-to-SQL is the fallback. The analyst's main value should not be writing code. He predicted EDA would move to MCP-enabled AI interfaces within about 2 years.
- Pain point / failure mode: This is the optimistic position. It rests on a prerequisite most teams lack (clean gold tables plus a semantic layer).
- Implication for our harness: Positioning: we supply the governed layer for industries where no dbt semantic layer exists (uploaded raw tables). Do not claim "no accuracy problem".

### F4 — dbt's own semantic-layer LLM test: 83% on addressable questions, and 3 of 11 questions could not be modeled
- Year / type: 2023 vendor blog (Jason Ganz, 30 Nov 2023)
- Source: https://www.getdbt.com/blog/semantic-layer-as-the-data-interface-for-llms   Verified: yes
- Evidence: It cites the data.world result (16.7% on raw SQL, 54.2% with a knowledge graph). dbt's own test scored 83% on the 8 addressable questions. 3 questions were excluded because they needed more multi-hop joins than MetricFlow supports. There was no raw-SQL baseline on the same questions, so it is not a like-for-like comparison.
- Pain point / failure mode: Questions outside the semantic model fall off a cliff.
- Implication for our harness: When a question is outside the playbook, say so explicitly (a "coverage" finding) instead of guessing. Do not quote the 83% without the caveat.

### F5 — Independent paired benchmark: a 4 KB hand-written semantic document adds 17-23 points across three frontier models
- Year / type: 2026 paper (Rumiantsau and Fokeev, 28 Apr 2026)
- Source: https://arxiv.org/abs/2604.25149   Verified: yes (abstract)
- Evidence: 100 questions on the Contoso retail dataset in ClickHouse, with Claude Opus 4.7, Sonnet 4.6 and GPT-5.4. Without the document, accuracy was 45.5-50.5%. With it, 67.7-68.7%. p<0.01. Model choice within a tier did not matter. Even with the document, about a third of answers were wrong.
- Pain point / failure mode: Context beats model choice, but the ceiling is still about 2 out of 3 correct.
- Implication for our harness: Supports "domain context is the unlock" (existing Cluster 8). Also supports adding a deterministic verifier on top, since context alone leaves roughly 30% wrong.

### F6 — Dataherald HN launch (464 pts, 144 comments): syntax is easy, table/column choice is hard; governance blocks deals
- Year / type: 2024 HN, 23 May 2024
- Source: https://news.ycombinator.com/item?id=40456236   Verified: yes (comments via Algolia API)
- Evidence: lmeyerov says syntax is the easy part. Picking tables, columns and handling typos and large schemas is hard, and a lint loop is "not the a correctness issue". The Dataherald CEO (saigal) says governance, not accuracy, was the enterprise blocker. ecjhdnc2025 says edge cases cannot be tested away. panarky says a tool that gets joins wrong 1 in 1,000 times may beat many human analysts. The product uses row-level security in the database, not the LLM, for isolation, and a confidence score that a commenter disputed.
- Pain point / failure mode: Schema linking and disambiguation. The "humans are also wrong" counterargument.
- Implication for our harness: Report a human baseline or error-rate context, not just "100% correct". Keep isolation in the data layer, not the prompt.

### F7 — HN (Jul 2026): "SQL generation is good now; the problem is data quality and unclear questions", but others cite 20-30% on messy schemas
- Year / type: 2026 HN, 22 Jul 2026 (62 pts, 21 comments)
- Source: https://news.ycombinator.com/item?id=49013995, story at https://cacm.acm.org/blogcacm/if-you-think-you-can-do-real-world-text-to-sql/   Verified: partial. The thread was read via the API. The CACM blog itself returned 403, so its own numbers are UNVERIFIED.
- Evidence: Commenter data-ottawa says generation is quite good and the problem is data quality (clean marts, versioned schemas). efromvt says clean schemas reach the high 90s while messy ones drop to 20-30% (an anecdote). tqi says the hard part is clarifying what the business user needs, and that LLMs are too eager and sycophantic. kimjune01 says vague questions have many valid SQL answers, so narrow graders mark correct answers wrong. brotchie says "text to SQL" is the wrong frame and an agentic loop that explores data works better. fivetenpen says a metric can mean different things across a business, so a semantic validation layer is needed.
- Pain point / failure mode: Ambiguity in the question, and metric-definition drift.
- Implication for our harness: Add a "clarify before compute" step or ambiguity finding (for example, multiple candidate metric definitions in the data dictionary). Our grader should accept multiple valid answers for vague questions.

### F8 — HN (Oct 2025) "Text-to-SQL is dead": "works just enough to be dangerous"; subtle errors are the core danger
- Year / type: 2025 HN, 28 Oct 2025 (62 pts, 49 comments)
- Source: https://news.ycombinator.com/item?id=45733525, story at https://www.exasol.com/blog/text-to-sql-governance/ (Dirk Beerbohm, 23 Oct 2025)   Verified: yes
- Evidence: bob1029 says "works just enough to be dangerous". maxdemarzi cites Spider 2.0 (top about 64% at that time, per the commenter) and challenges 99% claims. da_chicken says AI does not understand cardinality or find data violating the app's model. nonethewiser says errors are dropping but harder to notice. XCSme says models rarely recover from errors even when given the error message. munk-a says metadata leaks matter, not just data. The Exasol post itself describes "Governed SQL": read-only, up to 3 retries, and the author says hit rate is "extremely high, close enough, but not 100%". It is vendor-authored, based on three informal test questions.
- Pain point / failure mode: Errors that are rarer but harder to spot.
- Implication for our harness: Cardinality and fan-out checks (row-count before and after joins) as gates. Never send schema or metadata out (our local-first claim stands).

### F9 — Stancil (Aug 2025): you cannot verify analysis without redoing it, and charts are judged by proxy
- Year / type: 2025 blog (Benn Stancil, 1 Aug 2025)
- Source: "Can analysis ever be automated?", https://benn.substack.com/p/can-analysis-ever-be-automated   Verified: yes
- Evidence: Software can be verified by using it, but analysis cannot. He showed four charts (St. Louis Fed, ChatGPT, Paul Krugman, a Reddit user) and says he cannot tell which are right. Verification means reading every formula or recreating the work. People already trust finance teams by reputation, so AI analysts may be judged the same way.
- Pain point / failure mode: Trust by proxy, an uncheckable "looks right" output.
- Implication for our harness: Our verify contract should make the derivation inspectable (inputs, filters, formula, evidence rows) so a human can check in minutes instead of redoing the analysis. Position `/verify` as "makes the proxy unnecessary".

### F10 — Randy Au (Aug 2026): verification is cheaper than doing the work, but only if you inspect the underlying rows; sounding right is a warning sign
- Year / type: 2026 blog (Counting Stuff, 4 Aug 2026)
- Source: "New data analysis can be faster, but MUST be grounded in slowness", https://www.counting-stuff.com/new-data-analysis-can-be-faster-but-must-be-grounded-in-slowness/   Verified: yes
- Evidence: He built an LLM pipeline (embeddings, LLM classification, HDBSCAN) over about 2,200 text rows and found execution bugs, flawed classification prompts, data quirks and simple bugs from the coding agent. His verification advice: look at what was clustered together, not summary numbers. Check for contradictions across subsets. Stop when no obvious holes remain. LLMs tend to match what the user expects, and when a result feels right and he wants to accept it, that is when he has likely made a mistake. Verifying "is easier than doing the actual job itself".
- Pain point / failure mode: Sycophantic agreement, summary numbers hiding row-level errors, pressure to ship the first answer.
- Implication for our harness: Report contract should include sample evidence rows per claim. Add a cross-subset consistency gate (a segment total must reconcile with the overall total). Counterpoint to the pessimists: verification is tractable.

### F11 — Randy Au (Feb 2026): trusting newly generated data is "the defining challenge"; LLM SQL on production queries is "hot garbage"
- Year / type: 2026 blog (10 Feb 2026)
- Source: "Data work in the fast fashion code era", https://www.counting-stuff.com/data-work-in-the-fast-fashion-code-era/   Verified: yes
- Evidence: Probabilistic extraction tools (classifiers, machine vision) need uncertainty built into evaluation. He says LLM SQL works for short queries but struggles with long, domain-heavy analyst queries, and notes he had not retested in about 6 months. He rejects LLM synthetic data for research.
- Pain point / failure mode: Probabilistic data pipelines without uncertainty accounting.
- Implication for our harness: Gates for LLM-derived columns (classification, extraction): require a labeled sample and report agreement and error rate. Note his SQL view is dated and self-flagged stale.

### F12 — Stancil's arc: from "LLMs shouldn't write SQL" (Feb 2024) to "it arrives by accident" (Nov 2025)
- Year / type: 2023-2025 blog series
- Source: https://benn.substack.com/p/the-rapture-and-the-reckoning (27 Jan 2023), https://benn.substack.com/p/we-dont-need-another-sql-chatbot (14 Jul 2023), https://benn.substack.com/p/llms-shouldnt-write-sql (23 Feb 2024), https://benn.substack.com/p/all-you-can-do-is-play-the-game (14 Nov 2025)   Verified: yes (all four opened)
- Evidence: 2023: the ChatGPT SQL demo used 3 tables and 32 columns with simple names, ChatGPT was "only right about half the time", and Handy's customers have 5,000+ tables. 2023-07: the SQL chatbot is aimed at the wrong problem. 2024: "there's no direct path from a business question to a useful query". LLMs should drive a BI tool or semantic layer, which keeps them "bound by the same guardrails" as human users. 2025-11: lists scenarios (copilots, self-serve bots, autonomous agents, context layers, or "never do real analysis") and says winners are "chosen by lottery".
- Pain point / failure mode: Open-ended questions with no direct path to a query. Demo-to-reality gap.
- Implication for our harness: The "LLM operates a governed interface, not raw SQL" idea matches our guarded actions plus MCP design. Cite his critique of toy benchmarks when we describe our own test sets (28 datasets) honestly.

### F13 — Spider 2.0: 21.3% (o1-preview agent) vs 91.2% on Spider 1.0 and 73.0% on BIRD
- Year / type: 2024-2025 paper (ICLR 2025 oral)
- Source: https://arxiv.org/abs/2411.07763   Verified: partial (via search summary, abstract not opened)
- Evidence: 632 real enterprise workflow problems. Nested-column tasks reach 10.34% vs 27.38% without. A 2026 paper reports Claude-4-Sonnet at 27.79% on Spider 2.0-Lite. Other methods score higher on the Snow subset (51.01% cited).
- Pain point / failure mode: Benchmarks saturate on clean schemas and collapse on enterprise ones.
- Implication for our harness: Cite as context for "demo vs production". Do not use as a head-to-head number.

### F14 — Practitioner lessons (Findly founder): business logic belongs in a maintained semantic model; auto-generated semantics need manual edits
- Year / type: 2025 blog plus HN (Pedro Nascimento, 26 Aug 2025; 72 pts)
- Source: https://www.pedronasc.com/articles/lessons-building-ai-data-analyst, HN https://news.ycombinator.com/item?id=45094256   Verified: yes
- Evidence: "Context is the product." Compile-time checks on fields and metrics catch invalid references before execution. Quiet wrong answers are countered with validators, reconciliation tests and required citations. In HN replies he says the auto-generated semantic layer is a starting point that customers must edit. pil0u says a clean, lineage-accurate semantic layer is rare and dbt did not fix that, and also found the examples trivial. djoldman says most teams lack metadata. No commenter discussed eval methodology.
- Pain point / failure mode: Metadata scarcity, vague write-ups with no error rates.
- Implication for our harness: Validate that every metric and column in the contract exists (compile-time style) before execution. Add required-citation fields (which column and rows) to the report contract.

### F15 — ktx launch (May 2026): the failure list: valid SQL that is wrong
- Year / type: 2026 HN, 28 May 2026 (93 pts)
- Source: https://news.ycombinator.com/item?id=48309986 (GitHub: Kaelio/ktx)   Verified: yes (thread read). Vendor claim.
- Evidence: The poster lists concrete errors: a deprecated column, an ignored business rule (excluding paused subscriptions), join fan-out double-counting revenue, and a mismatched attribution method. Hand-authored semantic layers (Cube, MetricFlow) are costly, so ktx ingests existing dbt, Looker and Metabase definitions. Agents request measures and dimensions and a join-graph planner writes the SQL. Setup took about 19 minutes for about 20 Postgres tables in one user's report, and `pg_description` text did not reach the wiki at first.
- Pain point / failure mode: Fan-out, stale columns, implicit business rules.
- Implication for our harness: These four are testable gates: fan-out (join multiplies rows), deprecated or constant columns, status-filter presence (excluded states stated), attribution or metric definition declared. Check which of these we already have and add the rest.

### F16 — Hamel Husain (Mar 2024): "Your AI Product Needs Evals" and build your own data viewer
- Year / type: 2024 blog (29 Mar 2024)
- Source: https://hamel.dev/blog/posts/evals/   Verified: yes
- Evidence: Three levels: unit-test assertions, human and model review of logged traces, and A/B tests. Remove friction from looking at data with a domain-specific viewer. LLM judges must be aligned with human labels, and raw agreement is misleading on imbalanced data (use precision and recall). "You can never stop looking at data" is his stance.
- Pain point / failure mode: Teams without a data viewer do not look at traces.
- Implication for our harness: Our charts and report UI should be treated as the "data viewer" for failure review. Log traces of agent runs and gate hits in Studio.

### F17 — Hamel (Mar 2025) and the Evals FAQ: generic metrics create false confidence; error analysis first; binary labels; 100+ traces
- Year / type: 2025 blog
- Source: https://hamel.dev/blog/posts/field-guide/ (24 Mar 2025) and https://hamel.dev/blog/posts/evals-faq/   Verified: yes (FAQ partial: 100K of 154K characters read)
- Evidence: Field guide: "tools first" is the most common mistake, and generic score dashboards "foreshadow failure". FAQ: generic evals "waste time and create false confidence". Review at least 100 traces until saturation. A domain expert annotates at least 30 traces before an agent suggests failures. Prefer binary pass/fail. Label 100-200 examples per failure mode and report true positive and true negative rates for judges.
- Pain point / failure mode: Metric dashboards that measure the wrong thing.
- Implication for our harness: Avoid shipping one aggregate "quality score". Report per-gate pass/fail. Build a failure taxonomy from our 28-dataset runs (open and axial coding). This is cheap and would tell us which gates earn their keep.

### F18 — Eugene Yan: off-the-shelf evals barely correlate with app performance; LLM-as-judge is unreliable; process beats tools
- Year / type: 2024-2025 blog
- Source: https://eugeneyan.com/writing/evals/ (31 Mar 2024), https://eugeneyan.com/writing/eval-process/ (20 Apr 2025)   Verified: yes
- Evidence: 2024: off-the-shelf evals "barely correlate with application-specific performance". Accuracy is too coarse, and classification evals should use recall, precision, ROC-AUC and PR-AUC. G-Eval-style judges show low recall, and HaluEval found ChatGPT and Claude 2 near chance on hallucinated summaries. 2025: an LLM judge cannot replace actively reviewing outputs. The loop is observe, annotate, hypothesize, experiment, measure. Eval-driven development like TDD.
- Pain point / failure mode: Judge-based quality theatre.
- Implication for our harness: Our deterministic gates are a feature. Do not add an LLM-judge gate without a labeled calibration set. Note that the 2024 judge findings are on older models (Claude 2 era), so treat the numbers as dated.

### F19 — Chip Huyen: guardrails must block write SQL without approval; "easy to build a demo, hard to build a product"
- Year / type: 2024-2025 blog
- Source: https://huyenchip.com/2024/07/25/genai-platform.html (Jul 2024) and https://huyenchip.com/2025/01/16/ai-engineering-pitfalls.html (16 Jan 2025)   Verified: yes for the pitfalls post. The platform post is partial (search summary only).
- Evidence: Platform post (via summary): input guardrails such as no insert/delete/update SQL without human approval, and a table-prediction step when schemas exceed context. Pitfalls post (opened): do not use generative AI when a heuristic or linear programming works, avoid over-complex stacks early, validate AI judges, and "staring at data for just 15 minutes" yields insight. Reaching 80% can be fast and the remainder slow.
- Pain point / failure mode: Over-engineering and the demo-to-production gap. The 80%-fast, last-20%-slow dynamic.
- Implication for our harness: Our guarded preprocessing actions (reversible, no destructive ops) match her guardrail guidance. Her "don't use GenAI when a heuristic works" supports deterministic gates over LLM ones.

### F20 — "Fail Loudly" (RADAR): auditable runtime for agentic data analysis, silent errors as the target
- Year / type: 2026 paper (arXiv 2609.32528, 26 Sep 2026)
- Source: https://arxiv.org/abs/2609.32528   Verified: yes (abstract)
- Evidence: Silent errors are "computations execute successfully but produce plausible yet incorrect outputs". RADAR keeps evidence with source locations, uses typed operators with declared inputs and results, and validates at runtime, rejecting conflicting operations. Results: KramaBench 0.723 (+35.9% relative over strongest baseline), DA-Code +14.0%, DABStep +59.3%.
- Pain point / failure mode: Wrong source, scope or statistic definition chosen by the LLM.
- Implication for our harness: Closest published analogue to our `/verify` plus guarded actions. Read the full paper before the next round and compare our contract's typed operators and evidence-preservation. Gains are self-reported and benchmark-specific.

### F21 — Harness-centric survey: five stages (perception, planning, execution, verification, repair) and four open reliability problems
- Year / type: 2026 survey paper (arXiv 2609.35255, 28 Sep 2026)
- Source: https://arxiv.org/abs/2609.35255   Verified: yes (abstract)
- Evidence: 15 technical routes across the five stages. Open problems: inactive semantic calibration, missing clarification, missing experience transfer, and a missing verification-repair repository. Core argument: silent failures persist even when individual components work, so reliability needs a workflow harness.
- Pain point / failure mode: Component-level correctness does not give end-to-end correctness.
- Implication for our harness: This is the closest published answer to "what should a harness contain". Map our modules to its five stages and fill the gaps: clarification (ask the user what the metric means) and a repair library (a catalog of known failures plus fixes).

### F22 — Willison: the "lethal trifecta" (Jun 2025), and the Supabase MCP exfiltration example (Jul 2025)
- Year / type: 2025 blog plus HN
- Source: https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/ , https://simonwillison.net/2025/Jul/6/supabase-mcp-lethal-trifecta/ , HN https://news.ycombinator.com/item?id=44846922 (430 pts, Aug 2025)   Verified: yes
- Evidence: Private data + untrusted content + external communication means the agent can be tricked into stealing data. Safe approach: avoid having all three. Guardrail products are not reliable. In the Supabase case a support ticket contained hidden instructions, and a Cursor agent with `service_role` (bypassing row-level security) read an `integration_tokens` table and wrote it into a visible `support_messages` record. Read-only mode removes the write channel, but read access to sensitive data is still a risk. Prompt injection was named in Willison's 12 Sep 2022 post, which doubts that AI detection of attacks can work.
- Pain point / failure mode: Free-text columns in uploaded tables are untrusted input. An MCP server with write tools plus network access is exfiltration-capable.
- Implication for our harness: Add a "free-text cell contains instruction-like text" finding for uploaded tables (this is a real data hazard in comment and notes columns). Document that the Studio MCP is read-only or local-only. Provide a trifecta audit of the Studio.

### F23 — HN consensus on the trifecta: structural isolation beats filtering; users loosen permissions anyway
- Year / type: 2025 HN thread (Aug 2025)
- Source: https://news.ycombinator.com/item?id=44846922   Verified: yes
- Evidence: switknee says to hold at most two legs per VM. NitpickLawyer says CaMeL (Google's design) is "mitigation", never "prevention". yorwba and sitkack warn users add broad allowlists like `Bash(bash:*)`. whartung and fallpeak say permission prompts train click-through. vidarh calls the risk manageable if the input space is tightly constrained. Proposed: quarantine sub-agent plus non-AI permission filter, and scripted flows where the LLM fills a standard request.
- Pain point / failure mode: Permission fatigue.
- Implication for our harness: Our guarded actions should be allow-by-construction (a fixed action set with typed args) rather than prompt-to-approve. Keep that design.

### F24 — Andrew Ng's data-centric AI talk (Mar 2021): the 80/20 prep split is a description, not a prediction
- Year / type: 2021 talk
- Source: "A Chat with Andrew on MLOps: From Model-centric to Data-centric AI", DeepLearning.AI, 25 Mar 2021, https://www.youtube.com/watch?v=06-AZXmwHjo   Verified: partial (via search summary of slides and secondary write-ups; video not watched)
- Evidence: The slide splits a project into 80% "prep" and 20% "action". Another slide asks if about 1% of AI research is on data and 99% on models. His examples show data-centric gains (+16.9%, +3.06%, +0.4%) vs model-centric (+0%, +0.04%, +0.00%). One secondary blog overstates the 80% as a prediction.
- Pain point / failure mode: The "80% cleaning" meme is cited as a prediction and a fact when it is neither (already known in the existing synthesis).
- Implication for our harness: No new action. When we cite "80% of time is data prep", cite the Anaconda measured 38-45% instead, and use Ng for "consistency of labels and data matters more than model tweaks". His gains were on specific small-data cases.

### F25 — Jeremy Howard: agentic coding is "like a gambling machine"; keep the human in small interactive steps
- Year / type: 2024-2025 blog
- Source: https://www.fast.ai/posts/2025-10-30-build-to-last.html and https://www.answer.ai/posts/2025-10-01-solveit-full.html   Verified: partial (via search summary, pages not opened)
- Evidence: Works in small steps and shares context so the AI sees what the human sees. Dislikes lines of code as a metric and views verbose, poorly factored generated code as a liability. Quote from the summary: agentic coding is "like a gambling machine".
- Pain point / failure mode: Opaque agent loops destroy the human's understanding.
- Implication for our harness: Argues for an inspectable, step-by-step contract and notebook-like replay, not a one-shot autonomous report. This is the opposing school to autonomous agents (Handy, Shankar's benchmark builders).

### F26 — Simon Willison: code execution makes hallucination a smaller problem for code, but ChatGPT still hallucinated over database retrieval
- Year / type: 2023-2024 blog and talks
- Source: https://simonwillison.net/2023/Dec/31/ai-in-2023/ , https://simonwillison.net/2024/Apr/17/ai-for-data-journalism/ , https://simonwillison.net/2024/Jul/14/pycon/   Verified: partial (search summary only)
- Evidence: Calls Code Interpreter his "coding intern". If a model hallucinates a method name you find out when you run it. In the data-journalism demo he noted ChatGPT could still hallucinate answers even with database retrieval.
- Pain point / failure mode: Execution catches crashes, not wrong-but-running analyses.
- Implication for our harness: Supports the claim that "it ran without error" is not a quality gate. We need semantic gates, as in Cluster 5 of the existing synthesis.

### F27 — AutoML hype critique (fast.ai, 2018) and the HN reaction: split between "democratizes ML" and "only works if data fits"
- Year / type: 2018 blog plus HN (155 pts, 52 comments)
- Source: Rachel Thomas, https://www.fast.ai/posts/2018-07-23-auto-ml-3.html (23 Jul 2018); HN https://news.ycombinator.com/item?id=17667757   Verified: yes
- Evidence: Article: neural architecture search needs about 3,150 GPU days for AmoebaNet vs about 4 GPU days for DARTS, no evidence every dataset needs a custom architecture, and architecture choice is rarely the hardest part. Thread: minimaxir and h4b4n3r0 say AutoML democratizes custom ML. mark_l_watson predicts much data science will be commoditized in 5-10 years. YeGoblynQueenne says it "just works" only if the dataset fits the pretrained model. voidray and halflings say sequence models still need manual tuning (a small architecture tweak added 10% prAUC in one anecdote). ebikelaw says Google's product is cheap compute.
- Pain point / failure mode: This critiques neural architecture search, not tabular AutoML or automated EDA. It is only indirect evidence for our lane.
- Implication for our harness: No action. I found no solid, citable critique of automated EDA tools (ydata-profiling, Sweetviz) inside the search budget. See "Not found".

### F28 — Cassie Kozyrkov (secondary sources only): "AI should never replace human judgment"; use AI as decision support
- Year / type: 2024-2025 interviews (secondary)
- Source: search-result summaries of podcast and interview write-ups, for example https://news.kpiinstitute.org/exclusive-interview-googles-first-chief-decision-scientist-says-leaders-misunderstand-ai/ (not opened)   Verified: UNVERIFIED
- Evidence: She is quoted as saying AI is "human decisions all the way through", and the biggest mistake is using AI as decision-maker rather than decision-support. Her 2018 HBR piece "What Great Data Analysts Do" exists, but the page fetch (404 at the URL I guessed) failed, so I have no text.
- Pain point / failure mode: Automating the decision instead of the evidence.
- Implication for our harness: No action beyond keeping `/verify` as decision support (a human reads the contract). Do not cite her until a primary source is opened.

### F29 — Vicki Boykis: do one use case end-to-end; "vibe check" evaluation; hard to evaluate LLM-written code
- Year / type: 2024-2025 blog
- Source: https://vickiboykis.com/2024/05/20/dont-worry-about-llms/ and https://vickiboykis.com/2025/12/22/2025-in-review/   Verified: partial (search summaries only)
- Evidence: PyCon Italia 2024 talk: building the whole ML system at once degrades every stage, so focus on one use case. A "vibe check" means manually labeling topics for a small set and comparing against LLM output. In Dec 2025 she says it is hard to write code with LLMs and evaluate it.
- Pain point / failure mode: Scope sprawl and untested LLM output.
- Implication for our harness: Supports staying focused on 7 industries and a hand-labeled check set, rather than adding domains.

### F30 — Vendor accuracy claims (Snowflake Cortex Analyst 90%+ on an internal 150-question set; GPT-4o 51%) are unverified
- Year / type: 2024 vendor blog (29 Aug 2024)
- Source: https://www.snowflake.com/en/engineering-blog/cortex-analyst-cortex-search-integration/ (as returned by search; the original launch post not opened)   Verified: partial (search summary only)
- Evidence: Snowflake says Cortex Analyst reaches "90%+ SQL accuracy" on an internal benchmark of 150 questions, "nearly 2x" GPT-4o, which scored 51%. The semantic model includes `sample_values`. Third-party commentators (colrows.com, Agentic Fabriq, particula.tech) report much lower scores on public benchmarks, but those are vendor and consultancy blogs I did not open.
- Pain point / failure mode: Self-reported accuracy on a vendor's own questions.
- Implication for our harness: Our own 28-dataset results should be framed the same cautious way (what question set, who wrote it, what baseline). Colrows "91% in benchmarks, 21% on real data" is UNVERIFIED and vendor-authored. Do not cite.

### F31 — dbt 2026 benchmark (98.2% Claude Sonnet 4.6, 100% GPT-5.3-Codex via the semantic layer) and MotherDuck "maybe we do need semantic layers" (Jun 2026)
- Year / type: 2026 vendor blogs
- Source: titles only from a search result summary; I could not open or search further.   Verified: UNVERIFIED
- Evidence: The summary reports the dbt Developer Blog post "Semantic Layer vs. Text-to-SQL: 2026 Benchmark Update" (7 Apr 2026) with those numbers, and says questions outside the modeled scope reportedly scored 0%. MotherDuck posts reportedly shift from skeptic to supporter.
- Pain point / failure mode: Accuracy jump is conditional on coverage.
- Implication for our harness: Next round should open both. If the 98-100% figures hold, the headline gap is "questions in vs out of semantic scope", which our coverage finding should expose.

### F32 — HN on text-to-SQL for 20-year-old databases: dbt models plus semantic metadata yields "not zero" accuracy; feedback on about 30 metrics pending
- Year / type: 2026 HN comment (programmertote, Jul 2026)
- Source: https://news.ycombinator.com/item?id=49013995   Verified: yes
- Evidence: A real team rebuilt a 20-year-old database with governed structure and dbt semantic metadata, fed it to an LLM, and had about 30 metrics awaiting user feedback. efromvt says the realistic bar for self-serve is beating a business user with SQL access plus an overworked analyst. bob1029 describes parallel hypotheses compared by a supervisor with a human at the end.
- Pain point / failure mode: Legacy schemas.
- Implication for our harness: Frame success against the realistic alternative (a stressed human), not perfection. Per-metric acceptance feedback is a data source we could mimic with a "human accepted or rejected this finding" log.

## Contradictions & caveats
- **Accuracy is a non-issue vs. a major problem.** Handy (Apr 2025) says accuracy is a non-issue under a semantic layer. The DAB authors and Shankar (Oct 2026) say agents still fail 43% of queries on messy multi-database data even with strong models, with semantic layers only helping. Reconcile: Handy's claim is conditional on gold-layer tables plus a modeled question (F3 vs F1, F2, F4).
- **Auto-generated vs. hand-built semantics.** ktx and Findly generate semantic context automatically. Shankar and Nascimento say it needs human review or it degrades (F2, F14, F15).
- **LLM SQL is "hot garbage" (Randy Au, Feb 2026, self-flagged as ~6 months stale) vs. "generation is good now" (HN, Jul 2026).** Capability is moving fast. Any claim older than about 6 months on this should be treated as dated.
- **Autonomy school vs. interactive school.** Handy and the DAB builders want agents on EDA. Howard and Randy Au insist on slow, inspectable, human-in-loop work (F10, F25).
- **Humans are fallible too.** panarky (Dataherald thread) argues the bar is unfairly high. Stancil says humans are already trusted by reputation. This cuts against marketing "100% accurate".
- **Vendor-authored benchmark numbers.** dbt, Snowflake, Exasol and ktx all sell what they measure. The independent figures are Spider 2.0, DAB (university lab, but PromptQL is a co-author and a vendor) and the Contoso paired benchmark.
- **LLM-as-judge.** Eugene Yan's judge-failure numbers (2024) are on Claude 2/ChatGPT-era models. Newer judges may do better. Hamel and Huyen advise validating rather than banning judges.
- **Benchmark versions differ.** 61% (dbt roundup) vs 57% (arXiv v3) vs 38% (arXiv v1) pass@1 for DAB. Cite the exact version and date.
- **Scope of my AutoML evidence.** F27 is about neural architecture search (2018), not tabular AutoML or automated EDA.

## Gaps vs our project (what we do NOT do yet that people clearly need; what we do that nobody asked for)
**People ask for, we may lack:**
- Plan and assumption declaration with a check that results match it (F1, F20, F21).
- Fan-out and join-cardinality gate, deprecated-column and excluded-status checks (F15, F8).
- Cross-subset reconciliation (parts sum to whole), plus evidence rows per claim (F10, F9).
- Clarification step when a metric is ambiguous (F7, F21).
- Coverage finding: "this question is outside the playbook" instead of a guess (F4, F31).
- Cost and bytes-scanned guard in Studio (F2).
- Prompt-injection hazard finding for free-text columns, and a trifecta audit of the MCP server (F22, F23).
- Per-gate failure log and error-analysis loop, not an aggregate score (F17, F18).
- Uncertainty reporting for LLM-derived columns (F11).

**We do, and nobody in this lane asked for:**
- Statistical test suite breadth (WoE/IV, Benford, BG/NBD etc.): no expert in this lane mentioned it. The demand here is for verification and semantics, not more statistics. Keep it only where it feeds a gate.
- Seven-industry routing: experts talk about semantic layers per company, not per industry. Value is real only if routing accuracy and playbook content hold on new data (needs validation).

## Not found / could not verify
- No citable expert critique of automated EDA tools (ydata-profiling, Sweetviz, AutoViz) or tabular AutoML; the search budget ran out before I could dig.
- Cassie Kozyrkov primary essays on LLMs and analysts: not opened (F28 is UNVERIFIED).
- Locally Optimistic: the search returned no article on AI analysts; nothing cited.
- Vicki Boykis, Jeremy Howard, Chip Huyen genai-platform post, Willison data analysis posts, Spider 2.0 abstract and Snowflake post: seen only in search summaries (marked partial).
- dbt 2026 benchmark update and MotherDuck 2026 semantic layer posts: titles and numbers only from a search summary (F31 UNVERIFIED).
- The CACM blog (403) numbers: the 0%-pure-LLM and about 10%-enhanced figures reported by an HN commenter are unconfirmed.
- Andrew Ng: no 2025-2026 statement on data agents found. Talk slides and the Data Cascades-style claims come via secondary sources.
- NeurIPS Data-Centric AI workshop, PyData and Strange Loop talks: not searched.
- Tristan Handy's "predictions revisit in six months" (from Apr 2025): I did not find a follow-up.
- Scores on HN stories came from Algolia metadata. Comment-level scores are not available there, so none are quoted.
