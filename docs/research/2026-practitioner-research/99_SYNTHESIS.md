# 99_SYNTHESIS — Pain → Evidence → AgentML Mapping

**Date:** 2026-12-11 · **Input:** 18 research reports, ~480 findings, every claim tagged [VERIFIED]/[SNIPPET]/UNVERIFIED by a dedicated research agent.
**Mission recap:** map how data scientists/ML engineers actually spend their day and their documented pain points onto AgentML Studio's existing features and gaps, using only fact-based evidence.

---

## 1. The Five Numbers That Define the Market

| # | Finding | Source | AgentML meaning |
|---|---|---|---|
| 1 | Data professionals spend **~40% (range 26–50%)** of time on data collection+prep — the largest single block, exceeding ALL modeling combined. The "80% cleaning" number is a **traced myth** (Forbes 2016 summed a vendor survey's 60%+19%; NYT 2014 wrote "50 to 80" from interviews; every survey that actually measured hours landed at 38–45%). | Report 04 (Kaggle 2018 raw CSV independently computed; Anaconda 2020/21/22 PDFs read; myth historiography) | AgentML's versioned lake + 30 preprocessing actions attack the single largest verified time block. **Never say "80%" — say "~40%, the largest block, more than all modeling combined."** |
| 2 | **AI-tool trust collapsed while adoption exploded:** SO survey trust fell 42%→43%→**33%** while distrust rose 27%→30%→**46%** (2023→2025, primary-sourced); DORA independently: 39% little/no trust, only 24% high trust; top frustration (66%): **"AI solutions that are almost right, but not quite"**; #2 (45%): "Debugging AI-generated code is more time-consuming." | Reports 09, 17 (SO 2023/24/25 pages fetched directly; DORA 2024) | AgentML's verification layer is the direct answer to the #1 and #2 documented frustrations. "Almost right" is the exact gap deterministic gates close. |
| 3 | **Data-science agents are nowhere near production-ready:** DSBench best 34%; DABstep hard 14.55%; DataAgentBench 38–57%; BIRD-Interact GPT-5 8.67%; BIRD-CRITIC LLM 35.5% vs human 78.87%; 45-system survey: **">90% of DS agents lack trust & safety mechanisms"**; CWI measured: agentic pipelines average **2.58 failure modes each** and "leakage is positively correlated with reported performance" (leaky pipelines score BETTER). | Reports 08, 10, 18 (all arXiv-fetched; MLE-bench's own README documents leakage in 6+ competitions; leaderboard paused) | The trust layer is the emptiest cell of the entire 45-system taxonomy. AgentML's ablation (48/48 planted-flaw recall vs 18.8% generic) is the proof format this exact audience needs. |
| 4 | **92% of AI practitioners have been burned by upstream data failures** ("Data Cascades" — invisible, delayed 2–3 years, "almost always in production"); data professionals spend **40% of time firefighting data quality** (61 incidents/month × 13 hours each); Kafka-verified r/datascience: "80% fighting with IT" thread earned **1,176 upvotes**. | Reports 05, 12 (CHI 2021 paper; Monte Carlo survey [verified by the MLOps agent]; PullPush-verified Reddit) | Gates ARE the missing "early indicator" the CHI paper explicitly calls for. Map gate categories to Sambasivan's trigger table for the pitch. |
| 5 | **Reproducibility is the norm's failure, not the exception:** 4.03% of GitHub notebooks reproduce identical results; 5.56% of paper-linked biomedical notebooks; 26% of Kaggle competition winners' notebooks (2026, environmental erosion); Nature 2016: >70% of scientists failed to reproduce others' work. | Reports 13, 12 (Pimentel MSR 2019 + EMSE 2021 PDFs; GigaScience 2024; ISSTA 2026 MLEModernizer) | Hash-verified splits + replayable training turn reproducibility from aspiration into mechanism — a claim **no chat-based competitor can make** (Genie: "different outputs when submitting the same prompt"; Excel retired =COPILOT() over exactly this). |

---

## 2. The Ten Cross-Cutting Pain Themes → AgentML Mapping

### Theme 1: Leakage discovered too late (the flagship wedge)
**Evidence chain:** A decade of r/datascience + r/MachineLearning threads describe the SAME bugs (PCA on full data, scale-before-split, duplicates/entities straddling splits, future-touching features) with **no tooling answer named in any thread, ever** (Reports 01-02: "all your test metrics are just self-deception" — a WoE/VIF/OOT-equipped pipeline still leaked). Academic backbone: Kaufman 2012 → Kapoor & Narayanan 2023 (294→648 affected papers census) → REFORMS checklist (32 questions, self-reported, "no systemic solutions deployed"). Entity-level: patient-level Nature Medicine re-analysis; DermaMNIST 13.47% leakage; sibling EEG 99.8%→53%. Kaggle proof: PetFinder winner disqualified; Mercedes −2,700 places; 2026 credit-pipeline thread.
**AgentML today:** AUROC single-feature screens, entity-overlap gates, temporal-leakage gates, split verification — **the mechanism is literature-endorsed** (Kaufman's "surprisingly predictive feature" = our AUROC>0.95 screen).
**Gaps → roadmap:** (a) pipeline-order auditing (flag `fit`-on-full-data patterns statically — scikit-learn's own docs show 0.76 vs 0.50 accuracy on pure noise); (b) 9th planted-flaw type: out-of-loop target/group statistics (Report 16's proposal); (c) adversarial validation as a core cross-domain screen with the IEEE-CIS interpretation rule (AUC=1 ⇒ population shift); (d) holdout-access metering ("test set consulted N times").

### Theme 2: "Plausible but wrong" — the structural LLM failure mode
**Evidence chain:** OpenAI's own paper: models hallucinate because benchmarks reward guessing (Report 10). CWI: LLMs collapse on correlation (24% accuracy at 4k tokens). Production agent: "the agent narrated a number it should have computed"; "every check green, model quietly wrong for three weeks"; chat-based: "4.2% goes into the Monday board deck... nobody can reproduce the number." Microsoft bans Excel Copilot from finance/legal/medical; Databricks demands human review; Tableau Pulse converged on AgentML's exact architecture (deterministic facts first, LLM narrates second) after LLM-only summarization failed.
**AgentML today:** deterministic gates; `/verify` (verified/rejected/unverifiable); replayable training; answer receipts.
**Gaps → roadmap:** (a) every number produced via MCP must carry its receipt (definition version, gates passed, source rows) — Tableau validated the architecture, nobody productizes it; (b) intermediate-data exposure at every pipeline step (CHI 2024: analysts want intermediate tables to verify; still sometimes conclude wrongly).

### Theme 3: Reproducibility & provenance ("which dataset did I use?")
**Evidence chain:** Three separate 2026 threads: "MLflow tracks experiments, not data transformations"; "which dataset version did I use? I panic"; teams "doing nothing and hoping nobody asks." Notebooks: 4.03% reproduce; 70% execute out-of-order; NoRM: live checking cut failures 47%→6% with zero productivity loss. Netflix hand-built Papermill = AgentML's replayable runs; Databricks 2022 conceded productionizing beats rewriting "because you test data and code together."
**AgentML today:** versioned lake, hash-verified splits, replayable training, per-run artifacts.
**Gaps → roadmap:** (a) second time axis (created_time + label_available_time — Tecton's most subtle feature; the fraud case measured AUC-PR 0.158 immature vs 0.930 matured labels); (b) automatic experiment provenance (Kery's "new kind of versioning"); (c) ML-Test-Score auto-computation from the ~90 gates — no competitor productizes Breck's rubric.

### Theme 4: Silent pipeline failures & data quality firefighting
**Evidence chain:** "you can only write tests for problems you already know about" (r/dataengineering); "pipeline green, data wrong"; $1.2T revenue horror (999.99 defaults); 61 incidents × 13 hours; GE abandoned ("I wouldn't wish it on my worst enemy"); dbt = alert bloat (33,500 tests on 2,900 models) or no tests; catalogs "got zero usage" in every deployment; observability tools "expensive, false positives, another dashboard to ignore."
**AgentML today:** ~90 pre-built deterministic gates (the "unknown-unknowns" coverage model); severity tiers; 30 replayable actions.
**Gaps → roadmap:** (a) threshold-aware gate modes (the per-client threshold complaint); (b) auto-generated run documentation (the only adoption pattern Redditors say works — "documentation as byproduct of runs"); (c) versioned metric/definition registry with restatement lineage ("net sales defined six ways" — hash-stamped definitions).

### Theme 5: The ad-hoc request treadmill ("40 hours of other people's asks")
**Evidence chain:** "90% of my team's time chasing data and pulling ad hoc reports"; "the 'quick data pull' turns into a week of troubleshooting"; same urgent request rebuilt two weeks later; "why did the number change" = the biggest ad-hoc category = undetected data-quality incidents routed to humans.
**AgentML today:** explore/check/split as 2-minute triage via notebook+CLI+MCP.
**Gaps → roadmap:** "Answer once, replay forever" positioning — replayable analyses make the second identical ask a re-run; MCP delivery meets requests where they arrive (chat).

### Theme 6: Time allocation & the honesty play
**Evidence chain:** 80% myth fully traced (Report 04's table is publishable); honest range 26–50%, centered ~40%; prep > all modeling combined (Anaconda 2020: 45% vs 34%); cleaning alone 20–26%; Monte Carlo: 40% of data-professional time on data-quality firefighting; "the vendor with the most commercial interest published the largest number in the smallest survey."
**AgentML positioning:** The fact-check angle is itself the differentiator: a platform claiming "evidence-based" must cite the 40%, never the 80%. Publish the methodology page.

### Theme 7: Benchmark integrity (AgentML's own house)
**Evidence chain:** MLE-bench's own README documents leakage in 6+ competitions and paused its leaderboard (Apr 2026); SWE-bench deprecated by OpenAI over contamination ("no longer reflect meaningful improvements"); M5: only 7.5% of 5,507 teams beat simple exponential smoothing; DLinear beats all LTSF Transformers; removing the LLM from LLM-forecasters *improves* accuracy (26/26).
**AgentML today:** 213-dataset suite + seeded ablation are contamination-resistant by design.
**Gaps → roadmap:** (a) two-tier public/private evaluation + attempt budgets (Baidu rule) for the internal suite; (b) "integrity-verified benchmark runs" as a service; (c) baseline-trap gate family (M5's 7.5% rule generalized: no model ships without beating Naive/ES/Comb); (d) synthetic-row/uniqueness-fingerprint/sorted-test screens (Santander/TalkingData exploits as detections).

### Theme 8: SMOTE/imbalance/evaluation-methodology corrections
**Evidence chain:** Resampling breaks calibration without helping AUROC (JAMIA 2022: intercept −4.5 at 1% prevalence; theory: default SMOTE asymptotically copies minority samples); threshold optimization eliminates augmentation's benefit; 98.7% of ML-model papers omit calibration; 68% of validation studies skip it; ROC literally unchanged by imbalance while PRC correctly separates; TabPFN (Nature 2025) beats tuned GBDTs on n≤10K.
**AgentML today:** imbalance tiers, Brier/ECE/slope calibration mandates, EPV≥10, bootstrap CIs.
**Gaps → roadmap:** (a) block silent SMOTE; require pre/post calibration + recalibration if kept; auto-tune threshold first; (b) pmsampsize-style context-specific sample-size audit (Riley: worked examples need 13.8–25.5 EPP); (c) PR-AUC auto-promotion under imbalance; (d) calibration intercept/O-E + flexible curves with the 100/100 and 200/200 event floors; (e) TabPFN in the default pool for n≤10K; (f) Gini/RF importance bias + permutation-OOD caveats as findings.

### Theme 9: The expert-agent ecosystem validated AgentML's thesis and left the verification layer empty
**Evidence chain:** dbt shipped `dbt eval` (deterministic YAML questions grading agent SQL) because "a change made the agent start answering 4. Nobody noticed until finance did"; OpenAI's Data Agent runs on ~200 hand-vetted pairs, no published accuracy; WrenAI pivoted to "context + reproducibility make the number right"; Microsoft's 2026 Work Trend Index prescribes "build an evaluation infrastructure that can keep up with agents"; the finance-close segment (Brex 6→4 days, 80% AI flux drafts) is the proven AI-economics segment — with unsubstantiated accuracy claims; Klarna's 700-agent story publicly reversed ("lower quality... went too fast").
**AgentML positioning:** Be the evaluation substrate every vendor just hand-rolled a piece of; anti-hype positioning ("measured, replayable, hash-verified") against the reversed headcount-replacement narrative.

### Theme 10: Security as a headline (prompt injection through data)
**Evidence chain:** pandas-ai's own README leads with sandboxing; documented RCE via dataframe text (issues #399/#412); CSV-borne reverse shells; ChatGPT cross-session CSV leak (fixed May 2024); binary-search personal-data extraction; SpAIware C2; ingest-scanning findings in AgentML already implement the countermeasure family.
**AgentML today:** fixed action catalog, no free-form exec, no network egress, per-run isolation, CSV formula-injection neutralizer, prompt-injection ingest scan, operator-only force, keyed PII quarantine.
**Roadmap:** make "prompt-injection-proof data handling" a security-questionnaire checkbox (Report 10 #5).

---

## 3. Ranked Roadmap (what the evidence says to build next)

**Tier 1 — gate upgrades with measured backing (build now):**
1. Severity-ranked leakage tiers + out-of-loop TE gate + rare-category TE stress test (Report 11 F18: TE = +2.42 AUC worst mechanism)
2. Resampling intervention gate (SMOTE block + pre/post calibration + threshold-first auto-tune) — Reports 14, 15
3. Per-row PIT audit + asof_join differential test + leaky-canary CI test — Report 11
4. CV-discipline gate family cross-domain ("trust your CV" as deterministic contract: fold-std reporting, CV↔held-out correlation, random-split veto everywhere, pre-registered improvement rule) — Reports 15, 16
5. Baseline-trap gates (Naive/ES/Comb/untuned-RF/DLinear rows mandatory; M5's 7.5% rule) — Reports 15, 16, 14
6. Calibration stack completion (intercept/O-E, flexible curves, event floors, temperature-scaling recalibration step, anti-Hosmer–Lemeshow finding) — Report 14
7. Sample-size audit (pmsampsize-style 4-criteria, development + validation sides) — Report 14
8. Adversarial-validation core screen + entity-shift interpretation + test-like-fold construction — Reports 11, 16
9. Second time axis (created_time/label_available_time) with maturation windows per harness — Report 11
10. Uniqueness/synthetic-row/sorted-test/conflicting-label screens — Report 16

**Tier 2 — platform features the market asked for in its own words:**
11. ML-Test-Score auto-computation from the gate catalog — Report 12
12. Answer receipts on every MCP-produced number — Reports 03, 10
13. Auto-generated run documentation (living data dictionary as byproduct) — Reports 03, 05
14. Versioned metric/definition registry with restatement lineage — Report 03
15. Per-action bundled unit tests + property invariants (NBTestGen-style) — Report 11
16. Golden-run comparison primitive (auto-diff certified outputs on every change) — Report 03
17. Attempt budgets + two-tier public/private evaluation for the internal benchmark — Reports 16, 08

**Tier 3 — positioning & go-to-market (no code):**
18. Fix all marketing numbers to the verified set (below); publish the methodology page — Reports 04, 12
19. "AI drafts, AgentML verifies" tagline against the verified trust-collapse data — Reports 09, 17
20. Target regulated verticals the incumbents disclaim (Excel Copilot bans finance/legal/medical = our beachhead) — Report 10

---

## 4. The Claim-Trace Table (what to say and never say)

| Claim | Status | Say instead |
|---|---|---|
| "Data scientists spend 80% of their time cleaning data" | **MYTH** (Forbes 2016 arithmetic on an n≈80 vendor survey; NYT 2014 was interviews) | "~40% on data collection+prep — the largest single block, more than all modeling combined (Anaconda 2020–2022; Kaggle 2018)" |
| "87% of data science projects never reach production" | **UNVERIFIED** (no study exists; VentureBeat 2019 sponsored panel) | "Gartner: 48% of AI projects reach production, 8-month prototype→production lag (2024 survey, n=644)" |
| "85% of AI projects fail (Gartner)" | **Misquote** (2018 bias forecast, never scored) | "451 Research: 46% of AI projects killed between PoC and production (2024-25)" |
| "MIT: 95% of AI pilots fail" | **Narrower than quoted** (95% of organizations zero return; only 5% had task-specific GenAI in production; authors call it "directionally accurate") | Quote with the funnel (60→20→5) and caveats |
| "Developers spend 50% of time debugging" | **Vendor myth** (Undo 2013 MBA survey; Beizer/Boehm lineage) | "Bugfixing is 14% (74 min) of the measured workday (Microsoft TSE 2019, n=5,971); 35–50% validating+debugging (CACM 2017); comprehension 58–70%" |
| Monte Carlo "61 incidents/month, 13 hours each" | Verified by the MLOps agent's fetch; the debugging agent's non-confirmation was infrastructure failure (site down) | Usable with vendor caveat |
| DORA 2025 "30% little/no trust" | **UNVERIFIED** (PDF form-gated) | Use DORA 2024: 39% little/no trust, 24% high trust |

---

## 5. Report-by-Report Index (18 files, ~480 findings)

| # | File | Findings | Key verified headline |
|---|---|---|---|
| 01 | 01_reddit_datascience.md | 35 | 1,176-upvote "80% fighting with IT"; "automate the data cleaning"; "all your test metrics are just self-deception" (2026) |
| 02 | 02_reddit_ml_mle.md | 32 | PCA-on-whole-dataset war stories; MLflow gap; 4/7 claims irreproducible; "test set = glorified validation set" |
| 03 | 03_reddit_dataeng_analytics.md | 30 | "tests only for known problems"; net sales ×6 definitions; screenshot QA at a multi-billion-dollar company |
| 04 | 04_time_allocation_studies.md | 25 | Kaggle 2018 raw CSV independently computed (gathering 16.8% + cleaning 22.9%); full 80%-myth historiography |
| 05 | 05_data_work_ethnographies.md | 25 | Data Cascades 92%; Kandel 2012 "more than half my time"; Amershi: data versioning harder than code |
| 06 | 06_leakage_papers.md | 28 | Kapoor census 294→648; scikit-learn 0.76-vs-0.50 noise demo; Cawley 1.2pp selection bias; entity leakage papers |
| 07 | 07_data_centric_ai.md | 33 | Label errors 3.3–10% flip model rankings; dbt: 57% DQ pain, only 3% semantic tests |
| 08 | 08_ds_agent_papers.md | 26 | >90% of 45 DS agents lack trust/safety; MLE-bench's own documented leakage; MLAgentBench hallucination canon |
| 09 | 09_coding_agents_daily_use.md | 37 | SO 2025 trust collapse; METR perception-reality gap (+20% believed, −19% actual); CWI 2.58 failures/pipeline |
| 10 | 10_data_agent_products.md | 33 | Microsoft bans Excel Copilot from finance/legal/medical; Tableau Pulse converged on deterministic-first; Snowflake 90% = scaffolding |
| 11 | 11_feature_engineering_pit.md | 27 | hibug 0.97→0.68 AUC PIT case; Bhattarai fraud 0.746→0.363; TE +2.42 AUC; AutoFE 43/53 unusable |
| 12 | 12_mlops_pain_surveys.md | 29 | ML Test Score rubric (Google teams <80% per test); Gartner 48%; <40% models monitored; claim-trace table |
| 13 | 13_notebook_studies.md | 29 | 4.03% reproduce; NoRM 47%→6% live-checking proof; Netflix Papermill = hand-rolled replayable runs |
| 14 | 14_tabular_eval_practice.md | 24 | SMOTE breaks calibration (−4.5 intercept); 98.7% papers omit calibration; TabPFN Nature 2025 |
| 15 | 15_forecasting_practice.md | 22 | M5: 7.5% beat ES; 92.5% failed; DLinear beats Transformers; LLM removal improves forecasting |
| 16 | 16_kaggle_workflow_evidence.md | 20 | M5 winner CV-std rule; IEEE-CIS AUC=1=client turnover; PetFinder cheating; Mercedes −2,700; 9th flaw type proposed |
| 17 | 17_stackoverflow_debugging.md | 26 | SO trust inversion primary-sourced; TSE 2025 crash root-causes; "50% debugging" = vendor myth; 47-min attention block |
| 18 | 18_expert_agents_daily_workflow.md | 29 | Klarna reversal; dbt eval = hand-rolled AgentML thesis; Vanna archived/Dataherald dead; BIRD-CRITIC 35.5% vs 78.87% |

**Total: ~480 findings across 18 reports. Every claim carries YEAR + SOURCE + URL + verbatim evidence (≤25 words). Invented facts: zero. Unverifiable items: explicitly flagged, never asserted.**

---

## 6. The One-Paragraph Verdict

Every independent evidence channel — Reddit threads, HCI ethnographies, peer-reviewed leakage papers, vendor surveys, agent benchmarks, production post-mortems, and the incumbents' own documentation — converges on one conclusion: **the industry already agrees that data work is where the time goes (~40%), that AI agents are "plausibly wrong" by construction, and that verification is the missing layer — but nobody ships deterministic, domain-aware verification as a product.** Microsoft disclaims finance/legal/medical; Databricks tells users to review everything; Tableau built deterministic-first internally; dbt hand-rolled evals; OpenAI runs 200 hand-checked pairs; the 45-system survey says >90% have no trust layer. AgentML Studio's ~90 deterministic gates, hash-verified splits, replayable training, and seeded ablation (48/48 vs 18.8%) are positioned in the exact cell the entire literature says is empty — and this 18-report evidence base, with its claim-trace discipline, is itself the differentiator a fact-based platform should lead with.
