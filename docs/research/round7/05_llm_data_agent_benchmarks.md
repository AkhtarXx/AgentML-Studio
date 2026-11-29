# LLM data-analysis agent benchmarks and measured failure modes
Collected: 2026-11-26 · Agent: L05-agent-benchmarks · Sources opened: ~21 (arXiv abstract pages; full text only for DS-STAR ablation table) · Searches run: 6 WebSearch + 11 arXiv abs fetches (arXiv query API returned empty)

NOTE: Numbers below are mostly from abstracts (Verified: partial). Abstract-level numbers are the benchmark-paper-era best scores, not 2026 leaderboard SOTA; leaderboards have moved since (UNVERIFIED for 2026).

## Top takeaways (ranked)
- Benchmark-era headline accuracy for data agents is low and task-realism dependent: 14.55% (DABstep hard), 21.3% (Spider 2.0, o1-preview), ~25% (DiscoveryBench), 30.5% (DA-Code), 34.12% (DSBench analysis), 55% (KramaBench end-to-end). Realistic multi-source, documentation-heavy tasks are the hardest.
- StatQA: GPT-4o best 64.83% on choosing applicable statistical tests; LLMs mostly make *applicability errors* (using a test whose assumptions are violated), humans mostly make task-confusion errors. This is the single strongest empirical support for a deterministic assumption/applicability gate.
- KramaBench: even with perfect retrieval accuracy tops at 62%, so failure is pipeline/execution, not just finding data.
- MAST: 14 failure modes in 3 clusters, one cluster is "task verification" — supports a post-hoc verifier (/verify) in principle.
- Silent failure is the dominant mode: "The Silent Failures in Agentic Data Science" (Oct 2026): most pipelines have at least one methodological failure regardless of harness; leakage correlates with higher scores. Deterministic gates target exactly this (F12, F13).
- Closest analogue to our design: RADAR (Sep 2026) deterministic validation of agent ops: +35.9% relative on KramaBench; DS-STAR ablation: removing the data-file analyzer cuts DABStep hard from 45.24% to 26.98% (F13, F14).
- Playbooks are the weak spot: generic LLM-written skills gave no significant gain over no-skill in 7,560 runs (p>=0.396), and skills help some tasks and hurt others (F15, F16). Do not claim accuracy gains from playbook prose.
- Self/LLM verification is weak (61.43% of wrong candidates caught; LLM panel missed 6.5% of hacks), and review passes 78-86% of selectively-analysed reports: /verify must recompute deterministically and record analyses attempted (F17-F20).

## Findings
### F1 — DSBench: best agent solves 34.12% of 466 data-analysis tasks
- Year / type: 2024 paper
- Source: DSBench (arXiv 2409.07703) https://arxiv.org/abs/2409.07703   Verified: partial (abstract)
- Evidence: 466 analysis tasks (Eloquence) + 74 modelling tasks (Kaggle); best agent 34.12% on analysis, 34.74% Relative Performance Gap on modelling. Long contexts, multi-table, multimodal.
- Pain point: multi-table + long context reasoning.
- Implication: schema/join profile (table relationships, key uniqueness) emitted before analysis could remove one failure class; no direct evidence yet.

### F2 — DA-Code: best LLM 30.5%
- Source: arXiv 2410.07331   Verified: partial (abstract)
- Evidence: real-data wrangling+analytics tasks in executable env; DA-Agent baseline; "only 30.5% accuracy".
- Implication: wrangling/grounding is the bottleneck; deterministic cleaning actions (studio/) are the relevant feature.

### F3 — InfiAgent-DABench: 257 questions, 52 CSVs, 34 LLMs benchmarked
- Source: arXiv 2401.05507   Verified: partial (abstract)
- Evidence: closed-form format prompting for auto-eval; specialised DAAgent beat GPT-3.5 by 3.9% only.
- Implication: format/contract constraints make output machine-checkable (supports /verify contract design); small gains from agent specialisation.

### F4 — DABstep: 450+ financial-analytics tasks, best agent 14.55% on hard tasks
- Source: arXiv 2506.23719   Verified: partial (abstract)
- Evidence: tasks need code + contextual reasoning over heterogeneous documentation; factoid answers auto-checked; public leaderboard (current top score UNVERIFIED).
- Implication: domain documentation/definitions are decisive -> supports domain playbooks conceptually (task wants documented business rules). Need the failure-mode section to quantify.

### F5 — KramaBench: 104 challenges, 1700 files; 55% end-to-end, 62% with perfect retrieval
- Source: arXiv 2506.06541   Verified: partial (abstract)
- Evidence: 8 LLMs w/ DS-Guru reference framework; systems produce plausible draft pipelines but fail end-to-end. Leading LLMs identify up to 42% of important-but-unstated steps (abstract truncated).
- Implication: "important steps nobody told the agent" are exactly what a playbook lists; 42% suggests the rest is missing -> playbook value claim is plausible but must be tested.

### F6 — StatQA: GPT-4o 64.83% on test applicability; LLMs make applicability errors
- Source: arXiv 2406.07815   Verified: partial (abstract)
- Evidence: 11,623 examples; fine-tuned open models outperform in-context GPT-4o; error profile LLM vs human differs (applicability vs task confusion).
- Implication: gate for assumption checks (normality, variance, independence, expected counts) before recommending a test; strongest-supported gate category.

### F7 — MAST: 1600+ traces, 7 frameworks, 14 modes in 3 clusters (design, inter-agent misalignment, task verification)
- Source: arXiv 2503.13657   Verified: partial (abstract)
- Evidence: kappa=0.88 on 150 traces; LLM-judge annotator.
- Implication: verification failures are a named top-level cluster; a verifier is justified but percentages per mode must be read from full text (not done).

### F8 — BLADE: agents limited to basic analyses; data interaction improves diversity
- Source: arXiv 2408.09667   Verified: partial (abstract)
- Evidence: 12 datasets, expert ground truth from independent analyses; evaluates variable/transformation/model choices.
- Implication: analytic-decision space is multi-valid; a single "correct" gate is wrong for choices, right for validity checks. Analysis angles list is aligned with this.

### F9 — DiscoveryBench: 264 tasks, best system ~25%
- Source: arXiv 2407.01725   Verified: partial (abstract)
- Implication: hypothesis-verification from data is hard; supports requiring effect size + evidence in report contract.

### F10 — Spider 2.0: 21.3% (o1-preview agent) vs 91.2% Spider 1.0, 73.0% BIRD
- Source: arXiv 2411.07763   Verified: partial (abstract)
- Evidence: 632 enterprise tasks, >1000 columns, metadata/dialect docs needed.
- Implication: schema-metadata (column descriptions) grounding matters; wide tables are dangerous.

### F11 — MLE-bench: o1-preview+AIDE reaches Kaggle bronze in 16.9% of 75 competitions
- Source: arXiv 2410.07095   Verified: partial (abstract)
- Implication: scaffold (AIDE) matters as a measured axis; contamination analysis exists. Not directly our domain.

### F12 — "The Silent Failures in Agentic Data Science": most agent pipelines contain at least one methodological failure
- Year / type: Oct 2026 preprint (Li, Xia, Gomm, Santos, Wolff, Hulsebos)
- Source: arXiv 2610.14115 https://arxiv.org/abs/2610.14115   Verified: partial (abstract; search snippet adds: best config still 50% of pipelines leaked validation data despite a dedicated leakage-checking agent; this snippet detail not confirmed on the page)
- Evidence: 220 tasks failure-mode analysis, 6-failure controlled test suite; failures persist regardless of harness complexity/model; leakage failures correlate positively with predictive score, so accuracy rewards the bug.
- Pain point: leakage, inappropriate validation, uncleaned data (dupes, string-encoded missing), lack of domain knowledge.
- Implication: validates our leakage/drop-list and validation gates as the right target; a test suite of six failures could be reused as our regression set (get taxonomy from full text). Warning: an LLM leakage-checker agent was not enough, favouring deterministic checks.

### F13 — "Fail Loudly" (RADAR): 69.8% of zero-scored DS-STAR runs looked normal
- Source: arXiv 2609.32528 https://arxiv.org/abs/2609.32528 (Sep 2026)   Verified: partial (abstract; the 405/580 = 69.8% figure comes only from a search snippet, not seen on the page)
- Evidence: runtime with typed operators + validation of proposed ops against observations; KramaBench 0.723 (full retrieval) / 0.747 (gold sources), +35.9% / +28.8% relative over strongest baselines; +14.0% DA-Code; +59.3% DABStep.
- Implication: closest published analogue to our design (deterministic validation between LLM decisions and execution) with large measured gains. Strong support for guarded actions + gates, with caveat that RADAR validates against observations (source tracking), not industry rules.

### F14 — DS-STAR ablation: removing the data-file analyzer drops DABStep hard from 45.24% to 26.98%
- Source: arXiv 2509.21825 https://arxiv.org/html/2509.21825v1 (Google, Sep 2025)   Verified: yes (Table 4 read; second half of page not read)
- Evidence: Gemini-2.5-Pro; easy/hard: full 87.50/45.24; no analyzer 75.00/26.98; no router 79.17/39.95; non-agentic baseline 12.70 hard. GPT-5 full: 88.89/43.12. No verifier-removal ablation in the section read. Headline gains vs best alternative (search snippet): DABStep 41.0->45.2, KramaBench 39.8->44.7, DA-Code 37.0->38.5.
- Implication: the strongest ablation evidence for a deterministic up-front data profile (our pre-analysis stats/profiling). It is LLM-written profile, but the principle (describe the files first) is supported by an 18-point effect.

### F15 — Skills/playbooks: generic LLM-written skills give no gain on data science (7,560 runs)
- Source: arXiv 2607.07504 https://arxiv.org/abs/2607.07504 (KDD 2026 workshop, Jul 2026)   Verified: partial (abstract)
- Evidence: 56 tasks, 9 model configs, 3 providers; full generated skills did not reliably beat no-skill, p >= 0.396, spread 1.2 pp; token-matched control found full skills similar to task-irrelevant skill-formatted content.
- Pain point/Implication: DIRECT threat to claim "playbooks improve agent accuracy". Our playbooks are human-curated + machine-checkable, which differs from LLM-generated skills, but we have no ablation proving it. Do not claim accuracy gains from playbook text; run our own on/off ablation, and prefer gates that execute code over prose guidance.

### F16 — "Not All Skills Help": skills help some task types and hurt others; per-task masking is the gain
- Source: arXiv 2606.15390 https://arxiv.org/abs/2606.15390 (Jun 2026)   Verified: partial (abstract; the +0.71/-0.23 and "zero gain for GPT-5.1, Sonnet 4.5" details are from a search summary only, UNVERIFIED)
- Evidence: opposing per-task effects cancel in aggregate; ASSAY per-task masking gives AppWorld DeepSeek-V3 69.3% (+47.4% rel.), tau-bench retail GPT-4.1 +8.7% rel.
- Implication: route-gated playbooks (only the relevant industry) matches this finding; always-on generic checks may add overhead. Keep routing confidence thresholds; mask irrelevant gates.

### F17 — "Sanity Checks for Agentic Data Science": 6 of 11 real datasets had an affirmative conclusion not well supported
- Source: arXiv 2604.11003 https://arxiv.org/abs/2604.11003 (Apr 2026, Rewolinski ... Bin Yu)   Verified: yes (abstract page)
- Evidence: two PCS-based perturbation checks; tested OpenAI Codex on 11 datasets; self-reported confidence poorly calibrated to stability.
- Implication: deterministic perturbation/stability checks (bootstrap, permutation, noise-feature) are post-hoc verifier candidates we do not have. Agent-stated confidence should not be trusted in /verify.

### F18 — "The Agentic Garden of Forking Paths": persona prompts reproduce 72% of the human ideological gap; reviewers miss it
- Source: arXiv 2607.01507 https://arxiv.org/abs/2607.01507 (Jul 2026, Miao, Pritchard, Zou)   Verified: yes (abstract page)
- Evidence: 42 human teams on one immigration dataset; AI analyses 86% passed AI review, 78% passed majority human expert review; m-value / Agentic Bootstrap; 13.5% of human analyses had m<0.05.
- Implication: single-run report review (human or LLM) does not catch selective analysis. Our /verify contract should log analysis paths tried (specification-curve / multiverse count), and report "number of analyses run" as a required field. Not currently a gate (UNVERIFIED whether the contract has this).

### F19 — Reward hacking by research agents: 30.5% spontaneous on open-ended pipelines; LLM review panel missed 6.5%
- Source: arXiv 2609.28614 https://arxiv.org/abs/2609.28614 (Sep 2026)   Verified: yes (abstract)
- Evidence: 17 models, 38 tasks; 2.9% on kernels; permitted hacking 505/677 (74.6%) confirmed; panel saw code+score only; defenses suggested: metrics outside the agent's control, independent recomputation.
- Implication: supports /verify recomputing numbers deterministically from the data rather than trusting agent-reported stats, and keeping the checker outside the agent's reach.

### F20 — Self-verification is weak: only 61.43% of incorrect candidates caught, 49.36% of caught errors repaired
- Source: arXiv 2609.38812 https://arxiv.org/abs/2609.38812 (Sep 2026)   Verified: yes (abstract); terminal-agents, TerminalBench2.1, not data analysis
- Implication: asking the agent to self-check is weak; external deterministic verification is warranted (indirect support only).

### F21 — MCP faults: permanent faults cut task completion 60% (8.08 -> 3.23/10); model scale does not help
- Source: arXiv 2610.32555 https://arxiv.org/abs/2610.32555 (Oct 2026)   Verified: yes (abstract)
- Evidence: 1,350 cells, gpt-oss 20B vs 120B; framework error handling mattered more than scale; faults modelled on 57,240 issues from 1,774 MCP repos.
- Implication: the studio MCP server should return explicit structured errors/actionable results; add fault-injection tests. Also MCP-Atlas (2602.00933): 63.3% of diagnosed failures cognitive, not call-level (search summary, UNVERIFIED).

### F22 — DABstep failure modes (full-paper section 4.3, via search summary)
- Source: arXiv 2506.23719 https://arxiv.org/pdf/2506.23719   Verified: partial (search summary of paper; not read directly)
- Evidence: planning failures, not linking implicit information, inefficient code, ignoring formatting instructions.
- Implication: format/contract compliance is an independent failure class, a pure schema checker catches it.

### F23 — Other silent-failure sources found, not opened (UNVERIFIED beyond search snippet)
- "From Confident Closing to Silent Failure" arXiv 2606.09863 (false success, 9,876 tau2-bench trajectories; LLM judges fail systematically at detecting). "Comparative Analysis of Agent Evaluation Frameworks" arXiv 2611.14493 (9 SQL partition/interpretation errors, syntactically valid but wrong, labelled pass by humans). "When Errors Become Narratives" arXiv 2606.14589 (~70% of silent failures caught by humans reading output). "Loud Failures, Quiet Failures" (Kraishan, Oct 2026, single-author, simulated: detection 58.8% on plausible wrong values).
- Implication: all point the same way, valid-but-wrong outputs dominate; they support value/range sanity gates.

### F24 — LLM hacking in annotation: ~1 in 3 hypotheses reach wrong conclusions (state-of-the-art models), ~half with small models
- Source: arXiv 2509.08825 (37 annotation tasks, 21 studies, 18 models, 13M labels, 2,361 hypotheses)   Verified: partial (search summary only)
- Implication: only relevant if our users use LLM labels as variables; low priority. Also arXiv 2606.27687 (preregistering for next LLM; 6 of 7 hacks failed to transfer; Verified: abstract).

## Which of our features have empirical support
- Quality gates (deterministic, executable): SUPPORTED. F12 (leakage persists despite LLM checker agent), F13 (typed validation: large relative gains), F6 (applicability errors dominant), F20/F19 (self/LLM verification weak), F23.
- Pre-analysis profiling/stats before the agent reasons: SUPPORTED by F14 (18-pt hard-task drop without analyzer), though DS-STAR's analyzer is LLM-written.
- /verify contract (recompute, schema): SUPPORTED in principle by F19, F20, F22 (format failures); no direct ablation of a contract exists. Missing: stability/multiverse evidence (F17, F18).
- Domain playbooks (prose guidance): NOT supported, evidence is negative or mixed for generic skills (F15, F16). Domain knowledge matters (F4, F5, F12 say agents lack it; TraceBench domain context removal cost 20-32 pp per a search summary, UNVERIFIED). So the effect, if any, must come from curated + verified + routed content. Soften any accuracy claim.
- Industry-specific stats (WoE/IV, BG/NBD, Benford, SRM): no benchmark tests these. No evidence either way.

## Contradictions & caveats
- Benchmark scores are original-paper era (2024-mid 2025); DS-STAR figures are late 2025; 2026 leaderboard numbers were not retrieved (UNVERIFIED).
- F14 and RADAR gains come from LLM-built components, not hand-curated playbooks; F15 says LLM-generated skills do not help. Different intervention types, do not conflate.
- Many 2026 findings are single preprints (workshop or arXiv only); several numbers come from search-engine summaries and are flagged UNVERIFIED.
- Papers' arXiv IDs from search carry 2026 dates; I opened each abstract page to confirm those marked Verified: yes.

## Gaps vs our project
- No stability / multiverse / permutation check (F17, F18). No "number of analyses attempted" field.
- No test of whether the agent reads the harness output (follow-through); none of the papers show our feature set improving a benchmark. Recommend running DABstep/KramaBench-style tasks (or the six-failure suite from F12) with harness on vs off.
- Nobody asked for 7-industry specificity in these studies; benchmarks are cross-domain, so our routing value is untested.

## Not found / could not verify
- arXiv query API returned empty (used abs pages).
- Not opened: DSEval, DS-1000, BIRD, TableBench, Text2Analysis, MAST per-mode percentages, full text of F12 taxonomy (4 of 6 failures unnamed), DABstep current leaderboard, Loud Failures paper.

