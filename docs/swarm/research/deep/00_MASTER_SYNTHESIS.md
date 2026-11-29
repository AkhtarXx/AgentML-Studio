# MASTER SYNTHESIS — The Deep Research Verdict (506 Verified Findings)

_Eight research lanes, 2015→2026, all practitioner-grade evidence with URLs (docs/swarm/research/deep/0{1-8}_*.md + .json). Every claim below is traceable to at least one lane. Synthesized 2026-11-26._

## Part 1 — Method

| Lane | Topic | Findings |
|---|---|---:|
| 1 | Surveys timeline (CrowdFlower→Anaconda→dbt) | 69 |
| 2 | Reddit/HN practitioner voices (verbatim) | 115 |
| 3 | Tool history & product post-mortems | 46 |
| 4 | Academic papers (1999→2026) | 39 |
| 5 | LLM-agent era (2022→2026) | 79 |
| 6 | Domain practitioner pain (7 industries) | 46 |
| 7 | DataOps/quality tooling gaps | 72 |
| 8 | Market white space & user reviews | 40 |
| | **TOTAL** | **506** |

## Part 2 — The Convergent Evidence: 8 Cross-Lane Pain Clusters

These appear in **multiple independent lanes** — the strongest possible signal:

**CLUSTER 1 — Silent wrong numbers (the #1 validated pain, Lanes 2,3,5,8 + L4 benchmarks)**
LLM data tools hallucinate plausible numbers with no wrongness signal: Databricks Genie returned 4.11% as 56.89%; Tableau Agent: 6–15 hallucinations/run; Julius "creates data out of nowhere" (Trustpilot 1.7/5); ChatGPT "presented code they never executed"; DSBench best agent = 34% vs human 64%; NL→SQL floor ~20% silent error at SOTA. Users say: "hallucinated numbers **can get you fired**" and every vendor ships **no per-number verification**. → *This is precisely what `/verify` + deterministic gates exist to kill.*

**CLUSTER 2 — Prep dominates time and is structurally hated (L1,2,4,7)**
38–45% of time (more than all model work combined); "almost right" AI verification tax (66% frustrated, Lane 1); cleaning least-enjoyed discipline (57–60%) while data access/gatekeeping is the hidden #1 sink ("begging someone for access"). Root causes named: documentation 47%, tooling 41%, ownership ~50%.

**CLUSTER 3 — Verification burden shifted to the human (L3,5,7)**
"Users double-checking calculations" (Julius reviews); consultants "3s to generate DAX, 45 min to fix"; automation complacency is attentional and training-proof (Parasuraman & Manzey 2010); 75% want a human arbiter. → *The tool should carry the audit, not the user.*

**CLUSTER 4 — Generated code + lineage is the decade's winning pattern (L3,4,7)**
Databricks bought it twice (Redash, bamboolib); Hex reached $1.2B on "everything is code"; OpenRefine survives 14 years on NPS +64 via exportable op-history; notebooks reproduce at 4%, 72.7% clones → reproducibility-by-construction is a measurable differentiator.

**CLUSTER 5 — Structural validation ≠ semantic validation (L6,7,8)**
"Green but wrong": Uber's commission bug ran green 2.5 years (~$45M); UoM corruption passes row validation; GE/deequ/Soda validate shape, not meaning; data-quality rules demand the exact domain knowledge practitioners lack ("we can't imagine all the problems beforehand"). → *Domain-aware guardrails are the unclaimed layer.*

**CLUSTER 6 — Preprocessing itself is dangerous (L4,6)**
ActiveClean: cleaning is not model-neutral; dropna removed 2× more women (FAccT 2021); leakage is "the universal horror story with domain costumes" (0.99-AUC genre); leakage-blind 97%-accuracy notebooks. → *Guardrails must sit AT the preprocessing step, not after modeling.*

**CLUSTER 7 — Walled gardens die, pricing rage persists (L3,8)**
Standalone visual prep died as a category (Trifacta EOL 2025; Paxata dead; Alteryx $4.4B PE fire-sale); OpenRefine's local processing = loyalty moat; Alteryx $5k/seat, Looker $150k/yr, Monte Carlo "too expensive"; sensitive-data orgs demand local/zero-egress (gov Copilot trials failed expectations).

**CLUSTER 8 — Domain context is the accuracy unlock (L5,6 + our own R4/R5)**
Databricks Genie: 50% coin-toss → 95%+ **via curated semantic context** — "accuracy is a semantic-context problem, not a model problem." Our Round-4 real-data testing independently proved generic tooling misses domain traps while our harness catches them (28 datasets, routing 0.94, recall 0.70 after fixes).

## Part 3 — Timeline: 2015→2026 in One Paragraph Each

**2015–2017 (myth era):** "80% cleaning" meme born from mis-cited CrowdFlower picks; dirty data = #1 barrier; Hadoop-era prep tools (Trifacta, Datameer, Paxata) raise hundreds of millions.
**2018–2020 (survey era):** Anaconda measures 45% prep time; Kaggle ranks dirty data #1; Gartner citizen-DS hype peaks; Data Cascades study (2021): 92% of AI practitioners hit compounding data failures.
**2021–2022 ( disillusionment era):** Anaconda 37.75%; standalone prep collapses (acquisitions/EOL); GE complexity backlash; OpenRefine keeps grinding (NPS +64).
**2023–2024 (genAI wave 1):** ChatGPT Code Interpreter creates "upload → analysis" category; flaws documented (truncation, silent errors) and inherited by all successors; cleaning becomes genAI's #1 use case (66%) while 68% distrust their data for LLMs.
**2025–2026 (trust reckoning):** Independent testing exposes copilot hallucination rates; gov trials fail; developer trust in AI 43%→33%; quality DETERIORATED through two automation waves (dbt 41%→57%); MCP becomes table stakes (dbt 900+ teams); the 2026 practitioner synthesis names the missing pieces: data dictionaries, provenance, ingest contracts, "nobody owns correct."

## Part 4 — Myths Busted & Negative Findings (don't build on these)

1. "80% cleaning" — never measured; honest range 26–45% (Dodds' trace). Use 38–45%.
2. NYT 2018 "digital dung" — doesn't exist (2014 interview is the source).
3. Standalone no-code prep = dead category; do NOT build a Trifacta-alike.
4. "All preprocessing methods in the world" = commodity trap: pandas is fossilized infrastructure, GE died of complexity, LLMs write boilerplate instantly. The moat is NOT the function library.
5. PandasAI/Julius/Hex marketing ≠ organic usage (near-zero Reddit discussion).
6. Quality tools that demand hand-written rules invert the burden — practitioners can't enumerate problems in advance.
7. Walled gardens lose (bamboolib's HN-predicted Databricks lock-in came true verbatim).

## Part 5 — Product Blueprint (evidence → feature map)

Every feature below is demanded by 2+ lanes:

1. **ONE place, no lock-in** (L2,3,8): ingest → prep → charts → export (parquet/notebook/code). Off-ramp is a FEATURE, not a leak. Lane 8's white space: locally-runnable, small-team-priced, one-place tool.
2. **Guided prep: UI/NL actions that EMIT reviewable code + lineage log** (L3,4): the Databricks/Mito/OpenRefine pattern. No silent transforms; every action auditable.
3. **Domain-aware guardrails AT the prep step** (L4,6,7): leakage quarantine, PHI/compliance gates, UoM/metric checks fire when the user transforms data — not after modeling. Nobody has this (L7 white space: "domain-aware validation, zero-boilerplate checks with generated failure playbooks").
4. **Per-number verification & provenance** (L2,5,8): every displayed number traceable to code+rows; `/verify`-style claim checking; known-answer regression on metrics (Genie's 95% recipe, productized).
5. **Auto-maintained data dictionary** (L1,2,7): from the profiler at ingest; kills the #1 root cause (documentation 47%) and the "$200k empty catalog" failure mode; lean by default.
6. **Human-in-the-loop by design** (L1,4): severity-tiered (blocker=must review, warning=flag, info=silent) — matching the expert automation decision matrix; never full-auto on consequential transforms.
7. **Local/private execution option** (L2,8): sensitive-data personas (health, banking, gov) refuse cloud LLMs; local-first is a wedge, not an afterthought.
8. **MCP interface** (L5): ride the adoption wave (dbt: 900+ teams; NBIM: tickets −10×); expose harness gates as MCP tools so any agent gets the guardrails.
9. **Semantic context injection for agents** (L5): curated domain playbooks = the Genie 50%→95% fix, generalized to 7 industries.
10. **Colab/GPU offload for scale** (built already): 541k rows in 10s keeps small-tool feel at real scale.

## Part 6 — What Our Existing Asset Base Already Covers

- Domain brain (router + 7 harnesses + gates): built, 199 synthetic datasets, routing 0.94/recall 0.70 on 28 real datasets.
- Per-number verification (`/verify`, agent_checklist, JSON contracts): built.
- Dirty parsing layer (EU decimals, sentinels, dates, units, BOM): built & real-data-proven.
- Colab offload pipeline: built.
- **Missing pieces (the build list):** INGEST/storage (mini-lake + dictionary persistence), PREPROCESS-EXECUTOR (actions → transforms → emitted code + lineage), CHARTS layer, MCP server packaging, local-LLM option.

## Part 7 — The Positioning (evidence-locked)

> *"The only one-place data workspace where every number is **provable**, every transform is **auditable**, and every step is **domain-aware**. No-code speed for humans; generated code for experts; verification for everyone."*

Competitors have function libraries (commodity), walled gardens (dead pattern), or AI hype without verification (top complaint). We hold the layer nobody else built: **domain intelligence + verification + provenance.**

## Part 8 — Honest Open Questions

- Prep-time surveys stopped in 2022 — the 2026 numbers are ours to measure (our own benchmark could publish this).
- Local-LLM quality vs cloud (privacy personas accept slower models — needs testing).
- Chat is the wrong container (L5) — UI shape (canvas/dag/notebook hybrid) needs user testing.
- Pricing: evidence says "small-team-priced, local-first" wins; exact model TBD.
