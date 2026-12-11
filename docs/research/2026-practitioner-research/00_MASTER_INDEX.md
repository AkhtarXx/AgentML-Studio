# Practitioner Pain-Point Research — Mission Index (2026-12-11)

**Goal:** Fact-based research to answer: *how can AgentML Studio best help data scientists & ML engineers with the data work that dominates their day?*

Three research pillars:
1. **Where does practitioner time actually go?** (surveys, ethnographies, the "70–80% on data" claim)
2. **What are the real, recurring pain points?** (Reddit, HN, Stack Overflow, practitioner threads)
3. **What papers / fact-based solutions exist for each pain — and where are the gaps?**

## Research rules (every agent must follow)

- FACT-BASED ONLY: never invent a source, quote, number, or URL. Unverifiable → say `UNVERIFIED`.
- Every finding carries: Year, Source (authors/venue or subreddit/thread), URL, Evidence (verbatim ≤25 words), Pain point, Existing solutions & gaps, AgentML implication.
- Tag findings `[VERIFIED]` (page fetched & read) or `[SNIPPET]` (search-results snippet only).
- Prefer primary sources (papers, official surveys, original threads).
- End with "Top 5 AgentML Studio opportunities", ranked with evidence.

## Agent roster & status

| # | File | Scope | Status |
|---|------|-------|--------|
| 01 | `01_reddit_datascience.md` | r/datascience pain-point threads | ✅ DONE (35 findings; 1,176-upvote "80% fighting with IT") |
| 02 | `02_reddit_ml_mle.md` | r/MachineLearning + r/mlops | ✅ DONE (32 findings; leakage war stories, reproducibility, "which dataset did I use?") |
| 03 | `03_reddit_dataeng_analytics.md` | r/dataengineering + r/SQL + r/analytics | ✅ DONE (30 findings; silent failures, metric churn, AI-agent trust gaps) |
| 04 | `04_time_allocation_studies.md` | The 70–80% claim audit | ✅ DONE (25 findings; Kaggle 2018 raw-CSV computed independently; 80% myth traced to Forbes 2016; honest range ~25–50%, centered ~40%) |
| 05 | `05_data_work_ethnographies.md` | HCI/ethnography | ✅ DONE (25 findings; Data Cascades 92%; Kandel "more than half my time"; Anaconda 45%) |
| 06 | `06_leakage_papers.md` | Leakage & evaluation pitfalls | ✅ DONE (28 findings; Kapoor census 294→648 papers; scikit-learn 0.76-vs-0.50 demo) |
| 07 | `07_data_centric_ai.md` | Data-centric AI | ✅ DONE (33 findings; label errors 3.3–10%; dbt: 57% cite DQ pain, only 3% semantic tests) |
| 08 | `08_ds_agent_papers.md` | DS-agent papers 2024-2026 | ✅ DONE (26 findings; >90% of 45 agents lack trust/safety; MLE-bench documented leakage) |
| 09 | `09_coding_agents_daily_use.md` | Coding agents daily usage | ✅ DONE (37 findings; SO 2025: 46% distrust vs 33% trust; CWI: 2.58 failures/pipeline; leakage inflates scores) |
| 10 | `10_data_agent_products.md` | Data agent products | ✅ DONE (33 findings; Excel Copilot banned from finance/legal/medical by Microsoft; Tableau Pulse converged on deterministic-first) |
| 11 | `11_feature_engineering_pit.md` | FE / point-in-time correctness | ✅ DONE (27 findings; hibug 0.97→0.68 AUC case; Bhattarai fraud 0.746→0.363; TE +2.42 AUC worst leakage; AutoFE survey: 43/53 unusable) |
| 12 | `12_mlops_pain_surveys.md` | MLOps pain surveys | ✅ DONE (29 findings; ML Test Score rubric; claim-trace table: 87%/85%/95% = folklore/misquote/preliminary; Gartner 48-54% verified; <40% models monitored) |
| 13 | `13_notebook_studies.md` | Notebook studies | ✅ DONE (29 findings; 4.03% notebooks reproduce; NoRM: live checking cuts failures 47%→6%) |
| 14 | `14_tabular_eval_practice.md` | Tabular eval practice | ✅ DONE (24 findings; SMOTE breaks calibration intercept −4.5; 98.7% papers omit calibration; TabPFN Nature 2025) |
| 15 | `15_forecasting_practice.md` | Forecasting practice | ✅ DONE (22 findings; M5 7.5% rule; 92.5% teams failed to beat ES; DLinear beats Transformers; LLM removal improves forecasting) |
| 16 | `16_kaggle_workflow_evidence.md` | Kaggle winner write-ups + leakage incidents | ✅ DONE (20 findings; M5 winner CV-std rule; IEEE-CIS AUC=1=client turnover; PetFinder cheating; Mercedes −2,700 shake-up; 9th planted-flaw type proposed) |
| 17 | `17_stackoverflow_debugging.md` | Stack Overflow surveys + debugging-time evidence | ✅ DONE (26 findings; SO trust collapse 42%→43%→33% w/ 46% distrust; TSE 2025: 92,542 notebook crashes; "50% debugging" = vendor myth, real = 14%/74min) |
| 18 | `18_expert_agents_daily_workflow.md` | Expert agents that live in data daily | ✅ DONE (29 findings; Klarna 700-agent claim reversed; dbt evals = hand-rolled AgentML thesis; Vanna/Dataherald dead; BIRD-CRITIC: LLM 35.5% vs human 78.87%) |

## Synthesis (to be written after all reports land)

`99_SYNTHESIS.md`: pain-point → evidence → existing solution → AgentML mapping (have / gap / roadmap).

## AgentML Studio grounding (given to every agent)

Versioned SQLite/CSV lake + 30 guardrailed preprocessing actions; 7 industry harnesses with ~90 deterministic gates/findings (leakage, entity overlap, sentinels, PHI, splits, calibration, drift); hash-verified split manifests; replayable/verifiable training runs; notebook API (explore/check/split/fit); MCP server + CLI + LLM agent; seeded ablation 48/48 planted-flaw recall vs 18.8% generic EDA.
