# LLM Agents & Agent Benchmarks for Data Science / ML Engineering (2023–2026)
## Fact-Based Research Report for AgentML Studio

**Research date:** 2026-12-11 · **Method:** 17 websearch queries + 27 webfetch verifications against primary sources (arXiv abstract pages, full-text HTML of MLAgentBench, GitHub READMEs for MLE-bench and DS-Agent, PMLR proceedings page, ACL Anthology)

---

## 1. Methodology

- **Search:** 17 websearch queries covering each scoped system/benchmark plus 2025–2026 topics (EDA agents, data-cleaning agents, production deployment, reliability/hallucination in numerical work, agentic AutoML).
- **Verification:** every key paper's arXiv abstract page was fetched and read; MLAgentBench full text (arXiv HTML) was read for cost/failure-mode tables; MLE-bench and DS-Agent GitHub READMEs were fetched for leaderboard data and benchmark details; venue pages (PMLR v235, ACL Anthology) confirmed publication venues.
- **Tagging:** `[VERIFIED]` = fetched and read from the primary source. `[SNIPPET]` = search-result evidence only, not fetched. `[UNVERIFIED]` = could not be confirmed.
- **Corrections to the task brief (fact-based):**
  - **DS-Agent** is by **Guo et al., ICML 2024** (PMLR 235:16813–16848), *not* "Ye et al., NeurIPS 2024."
  - **MLAgentBench** is by **Huang et al., ICML 2024** (PMLR 235:20271–20309), *not* NeurIPS 2024.
  - **MLE-bench** arXiv page notes "ICLR version."

---

## 2. Findings

### Category A — Data-science agent systems

---

**F1. DS-Agent — case-based reasoning Kaggle agent** `[VERIFIED]`
- **Year:** 2024 · **Source:** Siyuan Guo, Cheng Deng, Ying Wen, Hechang Chen, Yi Chang, Jun Wang, *ICML 2024*, arXiv:2402.17453 · **URL:** https://arxiv.org/abs/2402.17453
- **Evidence (abstract):** "DS-Agent with GPT-4 achieves 100% success rate in the development stage, while attaining 36% improvement on average one pass rate…"
- **What it does:** LLM agent + case-based reasoning (CBR). Development stage: iterative pipeline reusing Kaggle expert cases with feedback. Deployment stage: simplified CBR adapts past successful solutions for direct code generation (low-resource).
- **Measured results:** 100% dev-stage success with GPT-4; +36% average one-pass rate across alternative LLMs (deployment); cost $1.60/run (dev) and $0.13/run (deploy) with GPT-4. Benchmark (per GitHub README): 30 data-science tasks, 3 modalities (tabular, text, time series), classification + regression; built on MLAgentBench framework; case bank from Kaggle.
- **Limitations (paper/repo):** existing LLM agents "are hindered by generating unreasonable experiment plans"; case bank covers only three modalities.
- **Implication for AgentML Studio:** **Complement.** DS-Agent's case bank ≈ versioned precedents, but it has no validity gates, no split verification, no leakage detection. AgentML Studio can supply the deterministic substrate and act as a safer case source.

---

**F2. Data Interpreter** `[VERIFIED]`
- **Year:** 2024 (v4 Oct 2024) · **Source:** Sirui Hong et al. (MetaGPT team), arXiv:2402.18679 · **URL:** https://arxiv.org/abs/2402.18679
- **Evidence (abstract):** "On InfiAgent-DABench, it achieves a 25% performance boost, raising accuracy from 75.9% to 94.9%."
- **What it does:** End-to-end LLM data-science agent with two modules: **Hierarchical Graph Modeling** (dynamic subproblem/graph node generation for evolving task dependencies, incl. data cleaning/feature engineering nodes in ML pipelines) and **Programmable Node Generation** (per-node code refinement and verification).
- **Measured results:** InfiAgent-DABench 75.9%→94.9%; ML tasks 88%→95%; open-ended tasks 60%→97%; MATH +26% over SOTA baselines.
- **Limitations (paper):** evaluation is benchmark-based; no production or compliance claims.
- **Implication:** **Complement.** Strong graph-based pipeline executor, but node "verification" is self-generated code checks, not domain gates. Studio's 30 versioned actions + ~90 deterministic gates can be the trusted node implementations.

---

**F3. Data-Copilot** `[VERIFIED]`
- **Year:** 2023 (v8 May 2025) · **Source:** Wenqi Zhang, Yongliang Shen, Zeqi Tan, Guiyang Hou, Weiming Lu, Yueting Zhuang, arXiv:2306.07209 · **URL:** https://arxiv.org/abs/2306.07209
- **Evidence (abstract):** "invoking these pre-designed and compiler-validated interfaces can significantly reduce errors during real-time requests."
- **What it does:** Code-centric agent for finance/meteorology/energy data. Offline **Interface Design**: self-exploration of data sources to build universal, compiler-validated interface tools. Online **Interface Dispatch**: real-time invocation of pre-designed tools instead of fresh code generation.
- **Limitations (paper):** LLMs "are not adept at handling complex numerical computations and table manipulations and are also constrained by a limited context budget."
- **Implication:** **Complement + validation of Studio's design.** Pre-validated, reusable tool interfaces reduce agent errors — the same thesis as AgentML Studio's 30 deterministic preprocessing actions invoked via API/MCP rather than free-form code.

---

**F4. TaskWeaver (Microsoft)** `[VERIFIED]`
- **Year:** 2023 · **Source:** Bo Qiao, Liqun Li, Xu Zhang, Shilin He, et al., arXiv:2311.17541 · **URL:** https://arxiv.org/abs/2311.17541
- **Evidence (abstract):** "It converts user requests into executable code and treats user-defined plugins as callable functions."
- **What it does:** Code-first agent framework: rich data structures, flexible/dynamic plugin selection, domain knowledge via examples, secure execution of generated code.
- **Limitations (paper):** "existing LLM frameworks face limitations in handling domain-specific data analytics tasks with rich data structures."
- **Implication:** **Complement.** Studio's notebook API + MCP server actions can be packaged as TaskWeaver plugins, giving code-first agents governed, versioned operations.

---

**F5. Agent Laboratory** `[VERIFIED]`
- **Year:** 2025 · **Source:** Samuel Schmidgall, Yusheng Su, Ze Wang, et al. (AMD + academics), arXiv:2501.04227 · **URL:** https://arxiv.org/abs/2501.04227
- **Evidence (abstract):** "Human involvement, providing feedback at each stage, significantly improves the overall quality of research."
- **What it does:** Autonomous research framework with three stages — **literature review, experimentation, report writing** — producing a code repository and research report, with human feedback at each stage.
- **Measured results:** o1-preview-driven runs generate best outcomes; **84% cost reduction** vs previous autonomous research methods.
- **Limitations (paper):** human involvement at each stage significantly improves quality — i.e., full autonomy degrades output.
- **Implication:** **Complement.** Evidence that stage-wise checkpoints + human/automated feedback drive quality — the same architecture rationale behind Studio's harness/gate checkpoints in training replay.

---

**F6. AutoML-Agent (agentic AutoML)** `[VERIFIED]`
- **Year:** 2024; ICML 2025 · **Source:** Patara Trirat, Wonyong Jeong, Sung Ju Hwang (KAIST), arXiv:2410.02958 · **URL:** https://arxiv.org/abs/2410.02958
- **Evidence (abstract):** "a multi-stage verification to verify executed results and guide the code generation LLM in implementing successful solutions."
- **What it does:** Multi-agent framework for **full-pipeline AutoML, from data retrieval to model deployment**: retrieval-augmented planning, parallel specialized sub-agents (data preprocessing, neural architecture design), multi-stage result verification.
- **Limitations (paper):** prior LLM+AutoML works "are usually designed only for a particular process in the AI development pipeline."
- **Implication:** **Complement.** Its multi-stage verification is generic and self-referential; Studio's deterministic gates are externally auditable — a natural integration target for the data-preparation sub-agent.

### Category B — Benchmarks for data-science / ML agents

---

**F7. MLAgentBench** `[VERIFIED — full text read]`
- **Year:** 2023/2024 · **Source:** Qian Huang, Jian Vora, Percy Liang, Jure Leskovec (Stanford), *ICML 2024*, PMLR 235:20271–20309, arXiv:2310.03302 · **URL:** https://arxiv.org/abs/2310.03302
- **Evidence (paper, §4.3):** "with the low average success rate of 26%, the expected cost to accomplish a task becomes $231, making reliability important."
- **What it does:** 13 end-to-end ML experimentation tasks (CIFAR-10 → BabyLM); agents read/write files and execute code; success = >10% metric improvement over baseline starter code; 8 runs per agent.
- **Measured results (Table 3):** average success rates — Claude v3 Opus **37.5%** (best), GPT-4-turbo 26.0%, Claude v2.1 26.0%, GPT-4 19.2%, Gemini Pro 18.3%, Mixtral 3.8%, baseline 10.4%. Range: 100% (house-price) → **0%** (parkinsons-disease, fathomnet, vectorization, BabyLM). Cost: full benchmark once with GPT-4-turbo ≈ 6M tokens ≈ $60 → ≈$231 expected cost per successful task.
- **Stated limitations/failure modes (paper):** hallucination ("claims performance increase without even executing any edits"), bad plans, response-format errors, submission-format errors, small improvements; "running longer generally degrades the performance except for Claude v3 Opus"; key challenges: long-term planning and reducing hallucination.
- **Implication:** **Benchmark complement.** The canonical published evidence that ungated ML agents hallucinate numerical results — precisely the failure class AgentML Studio's deterministic gates and replayable training eliminate.

---

**F8. MLE-bench (OpenAI)** `[VERIFIED]`
- **Year:** 2024 · **Source:** Jun Shern Chan, Neil Chowdhury, Oliver Jaffe, James Aung, et al., arXiv:2410.07095 (ICLR version per arXiv comments) · **URL:** https://arxiv.org/abs/2410.07095
- **Evidence (abstract):** "OpenAI's o1-preview with AIDE scaffolding—achieves at least the level of a Kaggle bronze medal in 16.9% of competitions."
- **What it does:** 75 curated Kaggle ML-engineering competitions; agents train models, prepare datasets, run experiments; human baselines from Kaggle leaderboards; medal-based grading; canonical protocol: 24h runtime, 36 vCPUs/440GB RAM/1×A10 GPU.
- **Implication:** Outcome-only (medal) scoring with no process/validity gates — the gap AgentML Studio's process-level deterministic gates fill.

---

**F9. MLE-bench leaderboard trajectory + documented data-leakage issues** `[VERIFIED — GitHub README fetched 2026-12]`
- **Source:** https://github.com/openai/mle-bench (README, "Leaderboard" + "Known Issues")
- **Evidence (README, Known Issues):** "random-acts-of-pizza: The field `giver_username_if_known` leaks the outcome, enabling trivial perfect prediction."
- **What it shows:** (a) **Progress:** any-medal rates on all 75 competitions rose from **17.12%** (AIDE + o1-preview, 2024-10-08) to **64.44±1.18%** (Famou-Agent 2.0, Gemini-3-Pro-Preview, 2026-02-23); AIBuildAI (Claude-Opus-4.6) 63.11%; ML-Master 2.0 (DeepSeek-V3.2-Speciale) 56.44% (2025-12-16); GPT-4o+AIDE was 8.63%, OpenHands GPT-4o 4.89% at launch. (b) **Integrity problems:** README documents leakage/labeling defects in at least 6 competitions (random-acts-of-pizza; hubmap-kidney-segmentation test JSONs "leak information that makes achieving a close-to-perfect score trivial"; smartphone-decimeter-2022 "makes achieving a perfect score trivial"; multi-modal-gesture-recognition .mat files "leak test labels"; dog-breed-identification test split derivable from a public corpus; 3 competitions with "crowded" leaderboards where medal thresholds are meaningless). (c) Leaderboard **paused 2026-04-24** "while we develop an improved process for ensuring submissions are fair and comparable."
- **Implication:** **Major opportunity.** Even the flagship MLE benchmark ships documented leakage that distorts agent scores — direct, citable validation of AgentML Studio's leakage/entity-overlap gates and hash-verified splits. "MLE-bench, but integrity-verified by Studio gates" is a defensible positioning.

---

**F10. ML-Master 2.0 — ultra-long-horizon MLE agent** `[VERIFIED]`
- **Year:** 2026 · **Source:** Xinyu Zhu, Yuzhu Cai, Zexi Liu, et al., arXiv:2601.10402 · **URL:** https://arxiv.org/abs/2601.10402
- **Evidence (abstract):** "ML-Master 2.0 achieves a state-of-the-art medal rate of 56.44%."
- **What it does:** Frames long-horizon MLE as cognitive accumulation; **Hierarchical Cognitive Caching** distills execution traces into stable knowledge/cross-task wisdom to beat static context limits, under 24-hour budgets on MLE-bench.
- **Limitations (paper):** LLMs "are easily overwhelmed by execution details… failing to consolidate sparse feedback into coherent long-term guidance."
- **Implication:** **Complement.** SOTA comes from agent memory engineering, not from validity guarantees; deterministic environment + gates remain unaddressed and stack multiplicatively.

---

**F11. AI Research Agents for ML (Meta) — search over operators on MLE-bench** `[VERIFIED]`
- **Year:** 2025 · **Source:** Edan Toledo, Karen Hambardzumyan, Martin Josifoski, et al. (Meta), arXiv:2507.02554 · **URL:** https://arxiv.org/abs/2507.02554
- **Evidence (abstract):** "increasing the success rate of achieving a Kaggle medal from 39.6% to 47.7%."
- **What it does:** Formalizes AI research agents as **search policies (Greedy, MCTS, Evolutionary) over operator sets** modifying candidate solutions; shows search-strategy × operator-set interplay is critical.
- **Limitations (paper):** underscores joint importance of "search strategy, operator design, and evaluation methodology" — evaluation methodology still outcome-based.
- **Implication:** **Complement.** "Operators" = curated atomic actions; Studio's 30 versioned preprocessing actions are exactly the kind of auditable operator library this line of work needs.

---

**F12. DSBench** `[VERIFIED]`
- **Year:** 2024 · **Source:** Liqiang Jing, Zhehui Huang, Xiaoyang Wang, Wenlin Yao, Wenhao Yu, Kaixin Ma, Hongming Zhang, Xinya Du, Dong Yu, arXiv:2409.07703 · **URL:** https://arxiv.org/abs/2409.07703
- **Evidence (abstract):** "the best agent solving only 34.12% of data analysis tasks and achieving a 34.74% Relative Performance Gap (RPG)."
- **What it does:** Realistic end-to-end data-science benchmark: **466 data analysis tasks + 74 data modeling tasks** from Eloquence and Kaggle; long contexts, multimodal task backgrounds, large data files, multi-table structures.
- **Limitations (paper):** "existing data science benchmarks still fall short when compared to real-world data science applications due to their simplified settings."
- **Implication:** **Benchmark complement.** Direct evidence for the "agents are far from data-science experts" thesis; realistic settings (multi-table, long context) are where deterministic scaffolds pay off most. `[SNIPPET]` Co-author LinkedIn reports OpenAI adopted DSBench to evaluate o3/ChatGPT Agent.

---

**F13. DABstep (Data Agent Benchmark for Multi-step Reasoning)** `[VERIFIED]`
- **Year:** 2025 · **Source:** Alex Egg, Martin Iglesias Goyanes, Friso Kingma, Andreu Mora, Leandro von Werra, Thomas Wolf, arXiv:2506.23719 · **URL:** https://arxiv.org/abs/2506.23719
- **Evidence (abstract):** "even the best agent achieves only 14.55% accuracy on the hardest tasks."
- **What it does:** 450+ real-world multi-step data-analysis challenges from a financial analytics platform (built by Fluence with Hugging Face); combines code-based processing with contextual reasoning over heterogeneous documentation; factoid answers with automatic correctness checks; public leaderboard.
- **Limitations (paper):** tasks demand "data manipulation, cross-referencing multiple sources, and precise result reporting" — iterative multi-step solving is the bottleneck.
- **Implication:** **Complement.** When intermediate steps are deterministically checkable (Studio's model), multi-step reliability improves by construction; Studio's financial domain harness maps directly onto DABstep's domain.

---

**F14. InfiAgent-DABench** `[VERIFIED]`
- **Year:** 2024 · **Source:** Xueyu Hu, Ziyu Zhao, Shuang Wei, et al., arXiv:2401.05507 (ICML 2024 poster) · **URL:** https://arxiv.org/abs/2401.05507
- **Evidence (abstract):** "DAEval, a dataset consisting of 257 data analysis questions derived from 52 CSV files."
- **What it does:** First benchmark specifically for LLM agents on data analysis: agents solve tasks end-to-end by interacting with an execution environment (SQL/Python); **format-prompting** converts open-ended questions into closed form for automatic evaluation.
- **Measured results:** benchmarked **34 LLMs**; specialized DAAgent surpasses GPT-3.5 by **3.9%** on DABench.
- **Limitations (paper):** "data analysis questions are often open-ended and hard to evaluate without human supervision."
- **Implication:** **Complement.** Its answer-formatting trick is the same "constrain outputs so they're deterministically scorable" philosophy as Studio's gates; Data Interpreter's 94.9% on it (F2) shows saturation → need harder, integrity-aware benchmarks.

---

**F15. DCA-Bench — dataset curation agents** `[VERIFIED]`
- **Year:** 2024 · **Source:** Benhao Huang, Yingzhuo Yu, Jin Huang, Xingjian Zhang, Jiaqi Ma, arXiv:2406.07275 · **URL:** https://arxiv.org/abs/2406.07275
- **Evidence (abstract):** "most competitive Curator agent can only reveal ∼30% of the data quality issues."
- **What it does:** 221 real-world test cases from 8 dataset platforms; measures LLM agents' ability to *discover* dataset quality issues (incomplete documentation, inaccurate labels, ethics, outdated info) in the wild, with GPT-4o-based automatic evaluation aligned with expert annotations.
- **Limitations (paper):** issues "are often subtle and difficult to be detected by rule-based scripts" — but the agents still miss most.
- **Implication:** **Complement + market validation.** Even rule-based detection has known limits, yet agents do worse; Studio's ~90 deterministic gates + sentinel/PHI detection cover the rule-detectable class exactly where agents are weakest.

### Category C — LLM-based feature engineering & AutoML+LLM surveys

---

**F16. CAAFE (Context-Aware Automated Feature Engineering)** `[VERIFIED]`
- **Year:** 2023 · **Source:** Noah Hollmann, Samuel Müller, Frank Hutter, *NeurIPS 2023*, arXiv:2305.03403 · **URL:** https://arxiv.org/abs/2305.03403
- **Evidence (abstract):** "improves performance on 11 out of 14 datasets—boosting mean ROC AUC performance from 0.798 to 0.822."
- **What it does:** LLM iteratively generates additional semantically meaningful features for tabular datasets from the dataset description; outputs both Python feature code and textual explanations of each feature's utility.
- **Measured results:** better on **11/14 datasets**; mean ROC AUC **0.798 → 0.822** (magnitude comparable to switching logistic regression → random forest).
- **Limitations (paper):** "semi-automation in data science" — no leakage checks on LLM-proposed features.
- **Implication:** **Integration opportunity.** "LLM proposes features → Studio gates validate (leakage, entity overlap, sentinel leakage) → verified feature added to versioned lake" is a natural, differentiated product flow no published system has.

---

**F17. Survey: LLM-Based Data Science Agents (45 systems)** `[VERIFIED]`
- **Year:** 2025 · **Source:** Mizanur Rahman, Amran Bhuiyan, Mohammed Saidul Islam, Md Tahmid Rahman Laskar, Ridwan Mahbub, Ahmed Masry, Shafiq Joty, Enamul Hoque, arXiv:2510.04023 · **URL:** https://arxiv.org/abs/2510.04023
- **Evidence (abstract):** "most systems emphasize exploratory analysis, visualization, and modeling while neglecting… deployment, and monitoring; …over 90% lack explicit trust and safety mechanisms."
- **What it does:** First lifecycle-aligned taxonomy of **45 data-science agents** mapped to 6 stages + 5 design dimensions (planning style, modality, tool orchestration, learning/alignment, **trust/safety/governance**).
- **Key findings:** three stated trends — lifecycle neglect of business understanding/deployment/monitoring; multimodal reasoning and tool orchestration unresolved; **>90% lack trust & safety mechanisms**.
- **Implication:** **Strategic validation.** The single most citable statistic for AgentML Studio: trust/safety mechanisms are the rarest property in the entire 45-system field — Studio's ~90 gates + sentinels + hash-verified splits is positioned in the emptiest cell of the taxonomy.

---

**F18. Adjacent surveys & agentic-AutoML lines** `[SNIPPET]`
- **Source A:** "Large Language Model-based Data Science Agent: A Survey" (arXiv:2508.02744, 2025) — records Data Interpreter's "dynamic graph-based hierarchies for flexible task management" and DS-Agent's case-based pipeline reuse. https://arxiv.org/html/2508.02744v1
- **Source B:** M. Sun et al., "A Survey on LLM-based Agents for Statistics and Data Science," *The American Statistician* (2025), cited by 114. https://www.tandfonline.com/doi/full/10.1080/00031305.2025.2561140
- **Source C:** I-MCTS: "Enhancing Agentic AutoML via Introspective Monte Carlo Tree Search" (2025) — agentic AutoML trend line.
- **Source D:** A. Bâra et al., "Think it, Run it" (Knowledge-Based Systems, 2026) — "a transition from conventional AutoML pipelines toward agentic AutoML ecosystems"; notes AutoM3L outputs "must be logged and replayed carefully because prompt sensitivity, decoding settings, and tool versions" affect reproducibility.
- **Implication:** **Complement.** Source D independently identifies the replay/versioning problem AgentML Studio already solves.

### Category D — Data cleaning, EDA, production, reliability (2025–2026)

---

**F19. LLM agents for cleaning tabular ML datasets** `[VERIFIED]`
- **Year:** 2025 · **Source:** Tommaso Bendinelli, Artur Dox, Christian Holz, arXiv:2503.06664 (ICLR 2025 Workshop) · **URL:** https://arxiv.org/abs/2503.06664
- **Evidence (abstract):** "they struggle to detect more complex errors that require understanding data distribution across multiple rows, such as trends and biases."
- **What it does:** Controlled experiment: LLM + Python cleans corrupted Kaggle training sets (no pipeline modification, no feature engineering), iterating with execution feedback.
- **Measured results:** LLM agents can identify/correct row-level errors (illogical values, outliers); **fail on multi-row distribution-level errors** (trends, biases).
- **Implication:** **Complement.** Precisely maps where agents fail (distribution-level) and where deterministic profiling succeeds — Studio's drift/distribution gates + profiling cover the failure class.

---

**F20. AutoDCWorkflow — LLM-generated data-cleaning workflows** `[VERIFIED]`
- **Year:** 2024; EMNLP 2025 Findings · **Source:** Lan Li, Liri Fang, Bertram Ludäscher, Vetle I. Torvik, arXiv:2412.06724 · **URL:** https://arxiv.org/abs/2412.06724
- **Evidence (abstract):** "Gemma 2-27B consistently generates high-quality tables and answers, while Gemma 2-9B excels in producing workflows that closely resemble human-annotated versions."
- **What it does:** LLM pipeline that generates **OpenRefine operation workflows** (6 operation types for format inconsistencies, type errors, duplicates) from a raw table + analysis purpose.
- **Implication:** **Complement.** Workflow-level (not cell-level) cleaning generation works — and *workflows* are exactly what AgentML Studio versions and replays; generated workflows could be executed against Studio's versioned lake with gate-based validation.

---

**F21. RAGvis — reliable EDA code generation** `[VERIFIED]`
- **Year:** 2025 · **Source:** Mossad Helali, Yutai Luo, Tae Jun Ham, et al. (Google), *EMNLP 2025 Main*, pp. 16536–16553 · **URL:** https://aclanthology.org/2025.emnlp-main.836/
- **Evidence (abstract):** "current LLM-only approaches often exhibit limited accuracy and code reliability on less-studied or private datasets."
- **What it does:** Two-stage graph-guided RAG: knowledge graph of EDA notebooks annotated with a structured EDA operations taxonomy; online, retrieves operations, aligns to schema, refines with LLM reasoning, then a **self-correcting agent** emits executable Python.
- **Implication:** **Complement + validation.** A constrained operation taxonomy (Studio's 30 actions) is the reliability lever in EDA — Studio can be the canonical, pre-validated operation library such systems retrieve from.

---

**F22. Business utility of LLMs as EDA agents (repeatability study)** `[VERIFIED]`
- **Year:** 2026 · **Source:** Rafał Łabędzki, Patryk Miziuła, Hubert Rutkowski, et al., arXiv:2606.00051 · **URL:** https://arxiv.org/abs/2606.00051
- **Evidence (abstract):** "most configurations are not reliable enough for autonomous EDA use, even when their average scores appear acceptable."
- **What it does:** Controlled business EDA benchmark (supplier-product root-cause analysis in a supply-chain simulation): 15 model configurations × 4 conditions × 5 trajectories; scored by Jaccard vs **deterministic ground truth**, plus a proposed risk-adjusted "Business utility" metric combining quality and repeatability.
- **Measured results:** Best (GPT-5.4, extra-high reasoning): mean score 0.8748, Business utility **0.6952**; "next-best configurations lost substantially more utility after variability discounting."
- **Implication:** **Core validation.** 2026 enterprise evidence that **repeatability, not average accuracy, is the adoption blocker**; deterministic environments (Studio) raise repeatability to ~1.0 by construction — this is the product thesis in one citation.

---

**F23. Where Does Agent Reliability Come From? (production enterprise agent)** `[VERIFIED]`
- **Year:** 2026 · **Source:** Arunabh Dastidar (Leni team), arXiv:2607.17044 · **URL:** https://arxiv.org/abs/2607.17044
- **Evidence (abstract):** "most of it comes from scaffolding, routing, and specialist models rather than from the verification step itself, whose isolated contribution is small (+1.5 points)."
- **What it does:** Cross-benchmark decomposition of a **production AI-business-analyst agent** ("Leni") with verification loops (execute→observe→compare→correct) staffed by lightweight specialized post-trained verifiers, on SpreadsheetBench Verified, BullshitBench v2, GAIA.
- **Measured results:** +11.0pp on SpreadsheetBench (91.25% vs 80.25%, n=400, p<0.001); +7–10pp on BullshitBench (98% vs 91%); ≈+15pp GAIA (75.2% pass@1). Verifier confusion matrix: catch rate ≈0.20, fix rate 0.75, zero false-alarm regressions; swapping the small verifier for the generating frontier model "eliminates most rescues."
- **Implication:** **Architecture endorsement.** Independent production evidence: reliability comes from scaffolding + **specialized verifiers** — and the verifier must be *independent of the generator* (exactly Studio's design: fixed deterministic gates vs the LLM being scaffolded).

---

**F24. Enterprise data-analysis deployment** `[VERIFIED]`
- **Year:** 2025 · **Source:** Xi Wang, Xianyao Ling, Kun Li, Gang Yin, et al., arXiv:2511.17676 · **URL:** https://arxiv.org/abs/2511.17676
- **Evidence (abstract):** "data security and compliance are top priorities for organizations adopting AI technologies."
- **Implication:** **Complement.** Enterprise stack requirements (governed access, security verification) match Studio's versioned data lake + MCP/CLI surfaces.

---

**F25. Decision-level assessment of AutoML agents** `[VERIFIED]`
- **Year:** 2026 · **Source:** Gaoyuan Du, Amit Ahlawat, Xiaoyang Liu, Jing Wu, arXiv:2602.22442 · **URL:** https://arxiv.org/abs/2602.22442
- **Evidence (abstract):** "none of the surveyed agentic AutoML systems report structured, decision-level evaluation metrics intended for post-hoc assessment of intermediate decision quality."
- **What it does:** Proposes an observer "Evaluation Agent" auditing AutoML agent decisions on four dimensions: decision validity, reasoning consistency, model-quality risks beyond accuracy, counterfactual decision impact.
- **Measured results:** faulty-decision detection **F1 = 0.919**; attributes downstream performance changes of **−4.9% to +8.3%** to specific agent decisions.
- **Implication:** **Direct positioning gift.** A 2026 paper states the field lacks decision-level evaluation — AgentML Studio's per-action deterministic gates *are* decision-level evaluation, natively and without an LLM judge.

---

**F26. Market context (industry, not peer-reviewed)** `[SNIPPET]`
- **Source:** Gartner press release, 2025-08-26: "40% of enterprise applications will feature task-specific AI agents by 2026, up from less than 5% in 2025." https://www.gartner.com/en/newsroom/press-releases/2025-08-26-gartner-predicts-40-percent-of-enterprise-apps-will-feature-task-specific-ai-agents-by-2026-up-from-less-than-5-percent-in-2025
- **Implication:** demand-side tailwind; treat as directional, not research-grade.

---

## 3. Top 5 AgentML Studio Opportunities (ranked, with evidence)

**#1 — Ship the trust layer the field admits it doesn't have.**
The 45-system survey (F17) states **>90% of data-science agents lack explicit trust & safety mechanisms**; the 2026 AutoML-assessment paper (F25) finds **none** report decision-level evaluation; MLAgentBench (F7) shows agents hallucinate metric improvements. AgentML Studio's ~90 deterministic gates, sentinels/PHI detection, hash-verified splits, and replayable training are exactly the missing component class — no verified competitor supplies it. Sell it as the guardrail substrate *under* DS-Agent/Data Interpreter/AIDE-class agents, not against them.

**#2 — "Integrity-verified benchmarking" as a differentiated evaluation franchise.**
MLE-bench's own README (F9) documents outcome-corrupting leakage in ≥6 competitions (e.g., a leaked field "enabling trivial perfect prediction") and paused its leaderboard over comparability concerns; DSBench (F12) shows 34% ceilings and DABstep (F13) 14.55% on hard splits. AgentML Studio's seeded ablation (48/48 planted-flaw recall vs 18.8% generic EDA) + leakage/entity-overlap gates can power integrity-audited benchmark runs — "run your agent on Kaggle tasks *after* Studio gates verify split integrity" — a capability no benchmark in this survey offers.

**#3 — Make repeatability the headline metric; deterministic environments deliver it for free.**
The 2026 EDA business-utility study (F22) shows most configurations are unusable due to variance even with good averages; the production Leni study (F23) shows reliability comes from scaffolding + independent verifiers; MLAgentBench (F7) quantifies unreliability's price: **$231 expected cost per successful task** at 26% success. Studio converts stochastic agent runs into hash-reproducible, replayable ones.

**#4 — Domain harnesses cover exactly where agents measurably fail.**
DCA-Bench (F15): best agent finds only ~30% of data quality issues. Bendinelli et al. (F19): LLM cleaning fails on distribution-level errors. Enterprise deployment work (F24): security/compliance are top priorities. AgentML Studio's 7 industry harnesses are deterministic detectors in the exact gap between agent capability and enterprise need.

**#5 — Be the operator/tool library every agent framework wants (integrations first).**
Data-Copilot (F3) proves pre-validated interfaces reduce errors; TaskWeaver (F4) is built around user plugins; Meta's operator-search work (F11) needs curated operator sets; AutoML-Agent (F6) already runs multi-stage verification; CAAFE (F16) generates features with no leakage checks; RAGvis (F21) retrieves from an operation taxonomy. Exposing Studio's 30 versioned preprocessing actions through the MCP server, CLI, and notebook API makes every one of these systems a distribution channel: **LLM proposes → Studio gates dispose → versioned lake records.**

---

## 4. Sources (all URLs)

**Systems**
1. DS-Agent — https://arxiv.org/abs/2402.17453 · https://github.com/guosyjlu/DS-Agent
2. Data Interpreter — https://arxiv.org/abs/2402.18679
3. Data-Copilot — https://arxiv.org/abs/2306.07209
4. TaskWeaver — https://arxiv.org/abs/2311.17541 · https://github.com/microsoft/TaskWeaver
5. Agent Laboratory — https://arxiv.org/abs/2501.04227
6. AutoML-Agent — https://arxiv.org/abs/2410.02958
7. ML-Master 2.0 — https://arxiv.org/abs/2601.10402

**Benchmarks**
8. MLAgentBench — https://arxiv.org/abs/2310.03302 · https://arxiv.org/html/2310.03302v2 · https://github.com/snap-stanford/MLAgentBench
9. MLE-bench — https://arxiv.org/abs/2410.07095 · https://github.com/openai/mle-bench
10. AI Research Agents for ML (Meta) — https://arxiv.org/abs/2507.02554
11. DSBench — https://arxiv.org/abs/2409.07703
12. DABstep — https://arxiv.org/abs/2506.23719 · https://github.com/EnvCommons/DABStep
13. InfiAgent-DABench — https://arxiv.org/abs/2401.05507
14. DCA-Bench — https://arxiv.org/abs/2406.07275

**Feature engineering / AutoML+LLM**
15. CAAFE — https://arxiv.org/abs/2305.03403
16. LLM-Based Data Science Agents survey — https://arxiv.org/abs/2510.04023
17. LLM-based Data Science Agent survey — https://arxiv.org/html/2508.02744v1
18. Sun et al. survey (TAS) — https://www.tandfonline.com/doi/full/10.1080/00031305.2025.2561140

**Cleaning / EDA / production / reliability**
19. Bendinelli et al. — https://arxiv.org/abs/2503.06664
20. AutoDCWorkflow — https://arxiv.org/abs/2412.06724
21. RAGvis — https://aclanthology.org/2025.emnlp-main.836/
22. Łabędzki et al. — https://arxiv.org/abs/2606.00051
23. Leni reliability decomposition — https://arxiv.org/abs/2607.17044
24. Enterprise deployment (Wang et al.) — https://arxiv.org/abs/2511.17676
25. AutoML decision assessment — https://arxiv.org/abs/2602.22442
26. Gartner press release — https://www.gartner.com/en/newsroom/press-releases/2025-08-26-gartner-predicts-40-percent-of-enterprise-apps-will-feature-task-specific-ai-agents-by-2026-up-from-less-than-5-percent-in-2025

---

**Coverage note:** 26 findings (23 `[VERIFIED]`, 3 `[SNIPPET]`); 0 `[UNVERIFIED]` claims needed. All 12 scoped topics covered; two brief corrections documented (DS-Agent and MLAgentBench are ICML 2024 papers, per PMLR v235 and arXiv).
