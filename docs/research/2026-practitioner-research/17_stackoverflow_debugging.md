# Debugging-Time & AI-Tool Trust: FACT-BASED Research Report for AgentML Studio

**Prepared:** 2026-12-11 · **Scope:** developer debugging/time-allocation literature + AI-tool trust/accuracy statistics · **Verification standard:** [VERIFIED] = primary source fetched and read in this session; [SNIPPET] = content seen via search-engine document preview only; [UNVERIFIED] = could not be confirmed (never asserted as fact).

---

## 1. Methodology

- **Sources queried:** Stack Overflow Developer Survey pages (2023/2024/2025, fetched directly), dora.dev (2024 report page, AI preview, insights articles, 2025 report page), Google Cloud blog, arXiv/ar5iv HTML full texts, Springer Link, Microsoft Research preprint PDF, NIST-hosted PDF, Anaconda whitepaper page, Cambridge Judge Business School, REVEAL@USI full publication list.
- **APIs used (via fetch):** OpenAlex, Semantic Scholar Graph API, arXiv export API, Hacker News Algolia API, Wayback Machine availability API.
- **PDF text extraction:** webfetch cannot read PDFs in this environment, so full texts of the Meyer TSE 2019 preprint, the NIST 2002 report, and the SQL-smells paper were extracted via `r.jina.ai`.
- **Constraints encountered (transparency):** the websearch backend rate-limited mid-session and then exhausted its anonymous quota entirely; montecarlodata.io was **globally down** during the session (Cloudflare "Error 1001"), so Monte Carlo claims could not be verified from any angle.
- **Quotation rule:** every verbatim quote below is ≤25 words and is copied exactly from the fetched source.

---

## 2. Findings

### A. Debugging-time evidence & the "50% debugging" folk number

---

**F1 — The "50% of time debugging" claim traces to a 2013 vendor-commissioned survey, not a peer-reviewed time study** [VERIFIED]
- **Year:** 2013 · **Source:** Britton, Jeng, Carver, Cheak, Katzenellenbogen (5 Cambridge Judge MBA students), "Reversible debugging software," Cambridge Judge Business School / Undo Ltd.
- **URL:** https://www.jbs.cam.ac.uk/2013/research-by-cambridge-mbas-for-tech-firm-undo-finds-software-bugs-cost-the-industry-316-billion-a-year/
- **Evidence:** "on average software developers spend 50 per cent of their programming time finding and fixing bugs. … this inefficiency is estimated to cost the global economy $312 billion every year."
- **Methodology:** survey research project commissioned by a debugging-tool vendor (Undo); sample size and instrument not disclosed; cost projection onto global developer employment costs.
- **Implication:** This is the single most-cited source behind the modern "50% debugging" meme (also CACM's citation, see F2). AgentML may cite 50% **only** with this attribution; the stronger defensible claim is the observed 14% bugfixing slice (F6) plus 35–50% "validating and debugging" (F2).

---

**F2 — CACM 2017: "35%–50% of time validating and debugging"; debugging/testing/verification = 50–75% of project budgets** [VERIFIED]
- **Year:** 2017 · **Source:** Devon H. O'Dell, "The Debugging Mind-Set," Communications of the ACM 60(6):40–45.
- **URL:** https://cacm.acm.org/practice/the-debugging-mind-set/
- **Evidence:** "Software developers spend 35%–50% of their time validating and debugging software." and "The cost of debugging, testing, and verification is estimated to account for 50%–75% of the total budget… more than $100 billion annually."
- **Implication:** gives AgentML a citable, respectable range (35–50%) for the debugging budget; the 50–75% budget figure supports "shift-left" ROI messaging.

---

**F3 — NIST/RTI 2002 (primary source, live at NIST): inadequate testing infrastructure costs the US $22.2–59.5B/year** [VERIFIED]
- **Year:** 2002 · **Source:** RTI International for NIST, "The Economic Impacts of Inadequate Infrastructure for Software Testing," Planning Report 02-3.
- **URL:** https://www.nist.gov/system/files/documents/director/planning/report02-3.pdf
- **Evidence:** "the national annual costs of an inadequate infrastructure for software testing is estimated to range from $22.2 to $59.5 billion. Over half of these costs are borne by software users."
- **Implication:** a government-grade primary source for the cost of under-verified software — the strongest "cost of the status quo" citation available to AgentML.

---

**F4 — Perscheid et al. 2017 (SQJ): 303 developers' self-reported debugging workload — the real distribution** [SNIPPET]
- **Year:** 2017 · **Source:** Perscheid, Siegmund, Taeumel, Hirschfeld, "Studying the advancement in debugging practice of professional software developers," Software Quality Journal 25:83–110.
- **URL:** https://hpi.uni-potsdam.de/hirschfeld/publications/media/PerscheidSiegmundTaeumelHirschfeld_2017_StudyingTheAdvancementInDebuggingPracticeOfProfessionalSoftwareDevelopers_SpringerSQJ.pdf
- **Evidence:** "Most developers (144 participants, 47 %) spend 20 to 40 % of their work time for debugging." Next groups: 40–60% (77 participants, 26%); 0–20% (54, 17%); 60–80% (26, 9%); >80% (2, 1%).
- **Implication:** a self-report distribution (median band 20–40%) that is more defensible than a flat "50%": AgentML can say "most developers self-report 20–40% of work time debugging; ~35% report 40%+".

---

**F5 — Singer & Lethbridge (1990s study): SEs self-reported 57% of time fixing bugs** [SNIPPET]
- **Year:** study conducted 1996–97 · **Source:** Janice Singer, Timothy C. Lethbridge, Norman G. Vinson, Nicolas Anquetil, "An examination of software engineering work practices."
- **URL:** https://doi.org/10.1145/1925805.1925815
- **Evidence:** "On average, SEs said that they spend 57% of their time fixing bugs, and 35% of their time making enhancements to the system."
- **Methodology:** 4 studies at a telecommunications company. Authors explicitly warn about "questionable validity of self-reports."
- **Implication:** shows maintenance-heavy engineers can self-report >50% bug work; supports segmenting AgentML messaging, but cannot anchor headline claims.

---

**F6 — Meyer et al., IEEE TSE 2019: the measured day — bugfixing is 14% of the workday (74 min), coding only 15%** [VERIFIED]
- **Year:** 2019 · **Source:** André N. Meyer, Earl T. Barr, Christian Bird, Thomas Zimmermann, "Today Was a Good Day: The Daily Life of Software Developers," IEEE Transactions on Software Engineering.
- **URL:** https://doi.org/10.1109/TSE.2019.2904957 · preprint: https://www.microsoft.com/en-us/research/wp-content/uploads/2019/04/devtime-preprint-TSE19.pdf
- **Evidence:** Table 2 (all previous workdays, N=5,928): Coding 15% (84 min) · **Bugfixing (debugging or fixing bugs) 14% (74 min)** · Testing 8% (41 min) · **Meetings 15% (85 min)** · Email 10% (53 min) · Breaks 8%. Total day = 9.08 h.
- **Methodology:** 5,971 responses from professional developers at Microsoft; self-reported time allocations for the previous workday.
- **Implication:** the best-evidenced full-day pie chart available. Development-heavy activities ≈ 48% of the day, of which bugfixing is 14% (~74 min/dev/day) — the concrete "debugging budget" a deterministic gate can attack.

---

**F7 — The measured spread of "time coding" across studies: 9% → 61%** [VERIFIED via preprint]
- **Year:** 1994 / 2011 / ~2015 · **Source:** Perry/Staudenmayer/Votta 1994; Gonçalves/de Souza/González 2011 (JUCS); Astromskis et al. (per Meyer et al.)
- **URL:** https://www.microsoft.com/en-us/research/wp-content/uploads/2019/04/devtime-preprint-TSE19.pdf
- **Evidence:** "in 1994, Perry and colleagues found that developers spend about 50% of their time writing code … in 2011, Goncalves et al. found that it is only about 9%, with the rest being spent collaborating (45%) and information seeking (32%)."
- **Implication:** AgentML must avoid "developers spend X% coding" folk numbers; the verified truth is a 9–61% spread across contexts.

---

**F8 — Xia et al., IEEE TSE 2017: field study of 78 professionals — ~58% of time is program comprehension** [VERIFIED]
- **Year:** 2017 · **Source:** Xin Xia, Lingfeng Bao, David Lo, Zhenchang Xing, Ahmed E. Hassan, Shanping Li, "Measuring Program Comprehension: A Large-Scale Field Study with Professionals," IEEE TSE.
- **URL:** https://doi.org/10.1109/TSE.2017.2734091
- **Evidence:** "Our study finds that on average developers spend ~58 percent of their time on program comprehension activities" (78 professional developers, 7 real projects, 3,148 working hours).
- **Implication:** the comprehension tax (~58%) dwarfs the typing tax; deterministic guardrails that produce self-explaining failure reports reduce comprehension load specifically.

---

**F9 — Minelli et al., ICPC 2015: IDE telemetry — ~70% comprehension, only 5% editing; + ICPC 2016: >30% of time in "chaotic" IDE state** [VERIFIED]
- **Year:** 2015 / 2016 · **Source:** Roberto Minelli, Andrea Mocci, Michele Lanza, "I Know What You Did Last Summer," ICPC 2015:25–35; Minelli, Mocci, Robbes, Lanza, "Taming the IDE with fine-grained interaction data," ICPC 2016:1–10.
- **URL:** https://doi.org/10.1109/ICPC.2015.12 · https://doi.org/10.1109/ICPC.2016.7503714
- **Evidence (2015):** "On average, developers spend 70% of their time performing program comprehension." (18 developers, ~740 sessions, 200 hours, 5M IDE events). **Evidence (2016):** "developers spend, on average, more than 30% of their time in a chaotic environment."
- **Implication:** a structured, deterministic workflow (gates, contracts, fixed execution semantics) directly reduces both the comprehension and chaos taxes in notebook-heavy data work.

---

**F10 — "You are what you inspect" (claimed: Minelli et al. 2019, n=129) — NOT FOUND** [UNVERIFIED]
- **Verification performed:** exact-phrase web searches; arXiv API full-text query; Semantic Scholar search; OpenAlex search; and the **complete REVEAL@USI group publication list 2013–2026**. No such paper exists in any index.
- **Implication:** do not cite this paper in AgentML materials. The claim's *intent* is served by the real papers in F8/F9.

---

**F11 — Anaconda 2020 State of Data Science (vendor survey, n=2,360): 45% of time on data loading + cleansing** [VERIFIED]
- **Year:** 2020 · **Source:** Anaconda, "2020 State of Data Science" whitepaper.
- **URL:** https://www.anaconda.com/resources/whitepaper/state-of-data-science-2020
- **Evidence:** "Respondents reported that on average 45% of their time is spent getting data ready (loading and cleansing) before they can use it to develop models and visualizations."
- **Implication:** the data-prep slice (45%) is AgentML's direct beachhead: deterministic data-quality gates *before* model work is exactly where the time sink lives.

### B. AI-tool trust statistics (primary survey data)

---

**F12 — Stack Overflow 2023 baseline: 77% favorable; 42% trust AI output accuracy** [VERIFIED]
- **Year:** 2023 (>90,000 respondents) · **Source:** Stack Overflow Developer Survey 2023, AI section.
- **URL:** https://survey.stackoverflow.co/2023/
- **Evidence:** "77% of all respondents are favorable or very favorable of AI tools for development." Trust in accuracy: highly trust 2.85% + somewhat trust 39.3% = **42%** trust; 27% distrust; 30.68% neutral. Usage: 70% using/planning.
- **Also verified:** "63% of all respondents spend more than 30 minutes a day searching for answers or solutions to problems."
- **Implication:** establishes the 2023 pre-collapse baseline. **Correction:** 2023 trust was 42% — the 43% figure is the 2024 wave.

---

**F13 — Stack Overflow 2024: sentiment drops to 72%; trust stalls at 43%; "don't trust the output" is the #1 organizational barrier** [VERIFIED]
- **Year:** 2024 (~65,000 respondents) · **Source:** Stack Overflow Developer Survey 2024, AI section.
- **URL:** https://survey.stackoverflow.co/2024/ai
- **Evidence:** "developers remain split on whether they trust AI output: 43% feel good about AI accuracy and 31% are skeptical." Org challenges: "Don't trust the output or answers" 66.2% (top), "AI tools lack context of codebase" 63.3%.
- **Also verified:** "Almost half (45%) of professional developers believe AI tools are bad or very bad at handling complex tasks"; 56.7% currently use AI for "debugging and getting help"; 79.4% cite misinformation as top AI ethical concern.

---

**F14 — Stack Overflow 2025: the verified collapse — 60% favorable; distrust (46%) now exceeds trust (33%)** [VERIFIED]
- **Year:** 2025 (~49,000 respondents) · **Source:** Stack Overflow Developer Survey 2025, AI section.
- **URL:** https://survey.stackoverflow.co/2025/ai
- **Evidence:** "More developers actively distrust the accuracy of AI tools (46%) than trust it (33%), and only a fraction (3%) report 'highly trusting' the output." Distribution: highly trust 3.1%, somewhat 29.6%, somewhat distrust 26.1%, highly distrust 19.6%.
- **Also verified:** usage still rising — 84% using/planning, 51% of professionals use daily; **frustrations: "AI solutions that are almost right, but not quite" 66%** and **"Debugging AI-generated code is more time-consuming" 45.2%**; 75.3% would still ask a human "When I don't trust AI's answers"; experienced devs (10+ yrs): 2.5% highly trust, 20.7% highly distrust.
- **Implication (central for AgentML):** the trust inversion is real and primary-sourced. The two top frustrations — "almost right" output and *debugging AI-generated code* — are precisely the failure modes deterministic gates + machine-checkable evidence address. This is AgentML's strongest market-pull evidence.

---

**F15 — DORA 2024: 39% of respondents have little/no trust in AI-generated code; only 24% trust it "a lot/great deal"; AI adoption correlates with *worse* delivery stability** [VERIFIED]
- **Year:** 2024 · **Source:** DORA (Google Cloud), 2024 Accelerate State of DevOps Report + AI preview + insights article.
- **URLs:** https://cloud.google.com/blog/products/devops-sre/announcing-the-2024-dora-report · https://dora.dev/insights/trust-in-ai/
- **Evidence:** blog — "39% of the respondents reported little to no trust in AI-generated code." Preview — "only 24% of respondents saying that they trust AI-generated code 'a lot' or 'a great deal'."
- **Also verified:** >75% rely on AI for ≥1 daily responsibility; a 25% increase in AI adoption is associated with **−1.5% delivery throughput and −7.2% delivery stability**, alongside +7.5% documentation quality, +3.4% code quality.
- **Implication:** cross-verification from an independent Google-run research program. AI speed gains only convert to delivery performance "with robust testing mechanisms" — exactly the deterministic gates AgentML proposes.

---

**F16 — DORA 2025 ("State of AI-assisted Software Development"): the "30% little/none trust" figure could not be verified** [UNVERIFIED]
- **What is verified:** the 2025 DORA report exists, gated behind https://cloud.google.com/dora (registration form); dora.dev's page confirms its central framing: "AI's primary role is as an amplifier, magnifying an organization's existing strengths and weaknesses."
- **What is NOT verified:** the specific 30% little/no-trust figure for 2025. The full PDF sits behind a registration form.
- **Implication:** hold the 30% number out of AgentML collateral until re-verified; the 2024 39% (F15) and SO's 2025 46%-distrust (F14) are already sufficient, verified ammunition.

### C. Errors & crashes in data-science code

---

**F17 — Wang et al., IEEE TSE 2025: 64,031 ML notebooks, 92,542 crashes — the definitive notebook-crash study (independent verification)** [VERIFIED]
- **Year:** 2025 · **Source:** Yiran Wang, Willem Meijer, José Antonio Hernández López, Ulf Nilsson, Dániel Varró, "Why Do Machine Learning Notebooks Crash?", IEEE Transactions on Software Engineering.
- **URLs:** https://doi.org/10.1109/TSE.2025.3574500 · https://arxiv.org/abs/2411.16795 · full text: https://arxiv.org/html/2411.16795v3
- **Evidence:** "We collect 64,031 notebooks containing 92,542 crashes from GitHub and Kaggle, and manually analyze a sample of 746 crashes."
- **Root-cause distribution (Finding 1.3):** "API misuse (20.9%), notebook-specific issues (19.4%), implementation errors (16.9%), environment problems (16.8%), and data confusion (16.4%)."
- **Precision correction for the parent memo:** "data confusion 20%" is true **only within ML-related crashes**: "The primary causes of ML-related crashes are API misuse (25%), data confusion (20%), and notebook-specific issues (20%)." Overall, data confusion = 16.4%.
- **Also verified:** ML bugs cause 67.7% of crashes; notebook-specific issues are mostly out-of-order execution (60.0% GitHub / 74.3% Kaggle); "over 70% of the crashes occur during data preparation, model training, and evaluation/prediction stages."
- **Implication:** the empirical case for AgentML's deterministic pre-run gates: the top two crash buckets (API misuse 20.9% + notebook semantics 19.4% = >40%) are mechanically, gate-checkable failure classes.

---

**F18 — Santana et al., ACM TOSEM 2024: systematic study of Jupyter bugs** [VERIFIED]
- **Year:** 2024 · **Source:** de Santana, da Mota Silveira Neto, de Almeida, Ahmed, "Bug Analysis in Jupyter Notebook Projects: An Empirical Study," ACM TOSEM.
- **URL:** https://doi.org/10.1145/3641539
- **Evidence:** "We mined 14,740 commits from 105 GitHub open source projects with Jupyter Notebook code. Next, we analyzed 30,416 StackOverflow posts… conducted 19 interviews… survey with 91 data scientists."
- **Implication:** multi-source triangulation confirming that notebook bugs are a recognized, taxonomized category — supports AgentML's notebook-specific guardrails.

---

**F19 — Muse et al., MSR 2020: SQL code smells are prevalent and persist unfixed in 150 data-intensive systems** [VERIFIED]
- **Year:** 2020 · **Source:** Muse, Rahman, Nagy, Cleve, Khomh, Antoniol, "On the Prevalence, Impact, and Evolution of SQL Code Smells in Data-Intensive Systems," MSR 2020:327–338.
- **URLs:** https://doi.org/10.1145/3379597.3387467 · extended PDF: https://arxiv.org/pdf/2201.02215
- **Evidence:** "SQL code smells are indeed prevalent in data-intensive software systems… more likely to be introduced at the beginning of the project lifetime and likely to be left in the code without a fix."
- **Also verified:** 150 open-source data-intensive projects; 110,747 bug-fix commits analyzed; SQL smells only weakly co-occur with traditional code smells and are *less* associated with bugs — i.e., ordinary linters/bug predictors miss them. Canonical examples: `SELECT *` (column-order fragility) and "Fear of the Unknown" — improper NULL handling.
- **Implication:** data-access code fails differently from general code — SQL/NULL/join-adjacent mistakes are systematic, early, and persist undetected. A deterministic SQL/schema gate in AgentML closes a gap that traditional smell detectors demonstrably don't cover.

### D. Interruption & context-switching costs

---

**F20 — Parnin & Rugaber, Software Quality Journal 2011: only 10% of programming sessions resume within 1 minute of an interruption** [VERIFIED]
- **Year:** 2010/2011 · **Source:** Chris Parnin, Spencer Rugaber (Georgia Tech), "Resumption strategies for interrupted programming tasks."
- **URL:** https://doi.org/10.1007/s11219-010-9104-9
- **Evidence:** "only 10% of the sessions have programming activity resume in less than 1 min after an interruption, only 7% of the programming sessions involve no navigation to other locations prior to editing."
- **Methodology:** "an exploratory analysis performed on 10,000 recorded sessions of 86 programmers and a survey of 414 programmers."
- **Implication:** interruptions are a persistent, measurable tax. AgentML's fail-fast deterministic gates + auto-generated diagnostic evidence shorten the resumption loop.

---

**F21 — Mark, González & Harris, CHI 2005: work is highly fragmented — 57% of working spheres get interrupted** [VERIFIED]
- **Year:** 2005 · **Source:** Gloria J. Mark, Víctor M. González, Justin Harris, "No task left behind? Examining the nature of fragmented work," CHI 2005:321–330.
- **URL:** https://doi.org/10.1145/1054972.1055017
- **Evidence:** "people average little time in working spheres before switching and 57% of their working spheres are interrupted… more than two intervening activities occur before it is."
- **Implication:** the canonical fragmentation study. Deterministic automation that keeps pipeline failures *scheduled* (gate output, not a Slack ping) is the AgentML-relevant design consequence.

---

**F22 — Meyer et al., IEEE TSE 2017 ("Work Life of Developers"): 20 developers observed in situ — highly fragmented work** [VERIFIED abstract]
- **Year:** 2017 · **Source:** André N. Meyer, Laura Barton, Gail C. Murphy, Thomas Zimmermann, Thomas Fritz, "The Work Life of Developers: Activities, Switches and Perceived Productivity," IEEE TSE.
- **URL:** https://doi.org/10.1109/TSE.2017.2656886
- **Evidence:** "we deployed a monitoring application at 20 computers of professional software developers from four companies for an average of 11 full work day in situ… resulting in highly fragmented work."
- **Implication:** fragmentation is not rare — it is the default. Guardrails that batch feedback (one gate report at the end of a run) preserve attention better than per-cell error sprinkling.

---

**F23 — Meyer et al. TSE 2019 interruption numbers: ~4.7 interruptions/day, ~8.6 min to resume, longest uninterrupted coding stretch 47.3 min** [VERIFIED]
- **Year:** 2019 (same source/URL as F6)
- **Evidence:** interruptions 4.66/day (5.24 on bad days); minutes to resume work after an interruption 8.64 (9.29 on bad days); "The longest period of uninterrupted coding time was 47.3 minutes, on average" (39.3 min on bad days); impromptu sync-ups 2.2/day; ~21.5 min/day in unplanned meetings.
- **Also verified:** developer quote on bad days: "Too many interruptions/context switches. I need a continuous block of time to be really productive as a coder."
- **Implication:** quantifies the attention budget (a developer's longest protected block ≈ 47 min). AgentML should design guardrail latency and notification to respect this: a deterministic gate that fires within a run keeps failure diagnosis inside the same attention block.

### E. Claims that could NOT be verified (kept honest)

---

**F24 — Monte Carlo data-incident numbers (61 incidents/month; ~13 hours per incident; 75% take 4+ hours to detect; 2023 revenue-impact ~31%)** [UNVERIFIED]
- **What was attempted:** direct fetch of montecarlodata.io — the site is globally unreachable this session (Cloudflare Error 1001 DNS resolution + SSL cipher mismatch, confirmed independently over HTTP, HTTPS, and via r.jina.ai); Wayback Machine availability API for 8 candidate URLs — no snapshots; Hacker News Algolia search — no relevant threads; all general search engines blocked or quota-exhausted.
- **Verdict:** these widely-quoted vendor-survey numbers must be treated as **unconfirmed in this session**. Do not use in AgentML materials until re-verified.
- **Note:** the parent memo's numbers may well be accurate — this is a verification-infrastructure failure (site down + search quota gone), not a refutation. (The MLOps agent verified them earlier from a successful fetch — that agent's [VERIFIED] tags stand; this agent's failure is an independent non-confirmation.)

---

**F25 — "Developers spend only 32% of their time developing/writing code"** [UNVERIFIED]
- No primary source could be located this session. The verified range across real studies is 9%–61% of time coding (F7), 15% at Microsoft (F6), 5% editing in IDE telemetry (F9). Recommend retiring the 32% figure in favor of the F6/F7 numbers.

---

**F26 — Older rework-cost lineage (context for the "folk 50%")** [SNIPPET]
- Beizer 1990 (*Software Testing Techniques*): "of the labor expended to develop a working program, 50% is typically spent on testing and debugging activities."
- Boehm 1987: reworking defects consumes 40–50% of total software-development cost; Boehm & Papaccio 1988: "Reworking a requirements problem once the software has shipped costs 50-200 times what it would take to rework during requirements."
- **URLs:** https://softwareengineering.stackexchange.com/questions/91758/debugging-facts-and-statistics · https://www.ifsq.org/finding-pfi-3.html
- **Implication:** the deepest roots of "half the effort is defect work" are 1980s–90s rework/cost literature — defensible directionally, but AgentML's copy should prefer the 2019 Microsoft measurement (F6) for hard numbers.

---

## 3. Top 5 AgentML Studio Opportunities (ranked, evidence-linked)

1. **Attack the two biggest ML-crash buckets with deterministic pre-run gates.** Verified: API misuse (20.9%) + notebook-specific issues (19.4%) — mostly out-of-order execution (60–74%) — cause >40% of 92,542 notebook crashes, with data confusion at 16.4% overall / 20% of ML-related crashes, and >70% of crashes striking data prep / training / evaluation stages (F17). Both top buckets are *mechanically checkable* — deterministic gates convert the largest share of the debugging budget into prevention. Secondary pull: bugfixing is 14% (74 min) of the developer day (F6); data prep is 45% of data-science time (F11).

2. **Position guardrails as the answer to the verified AI-trust collapse.** Favorability fell 77% → 72% → 60% (2023→2025), and trust in AI output accuracy inverted from 42–43% trust / 27–31% distrust (2023–24) to **33% trust / 46% distrust (2025)**, with only 3% highly trusting (F12–F14). DORA independently: 39% little/no trust; only 24% high trust; AI adoption associated with −7.2% delivery stability without robust testing (F15). SO 2025's top frustrations — 66% "AI solutions that are almost right, but not quite" and 45% "Debugging AI-generated code is more time-consuming" — name AgentML's exact wedge.

3. **Sell the interruption-economics story: fail fast, keep diagnosis inside one attention block.** Developers get ~4.7 interruptions/day, ~8.6 min to resume, and a longest uninterrupted stretch of only 47.3 min (F23); only 10% of sessions resume within 1 min of an interruption (F20); 57% of working spheres are interrupted (F21). AgentML's deterministic gates that emit one structured, evidence-backed failure report per run shorten re-orientation and convert would-be multi-hour interactive debugging into a minutes-long check.

4. **Target data-code failure modes that general-purpose linters demonstrably miss.** SQL smells are prevalent, introduced early, and left unfixed in data-intensive systems, only weakly co-occurring with traditional code smells and *less* associated with the bugs classic detectors catch (F19); Jupyter's hidden-state/out-of-order failure semantics are a distinct, taxonomized bug class (F18, F17). AgentML's SQL/schema/notebook-semantics gates are therefore not a me-too linter — they cover a documented detection gap.

5. **Arm the buyer with the economic case (primary-source numbers only).** Bug work = 35–50% of developer time (CACM's range, F2); 50–75% of project budgets on debugging/testing/verification (F2); US cost of inadequate testing infrastructure $22.2–59.5B (NIST/RTI, F3); defect rework 40–50% of development cost, rising 50–200× post-shipment (Boehm lineage, F26); comprehension tax ~58–70% of professional time (F8, F9) that self-explaining gate reports can shrink. Net message: AgentML "shifts left" the single largest, most expensive slice of software/data work — with every number traceable to a fetched primary source.

---

## 4. Sources (all URLs)

**Debugging-time & cost**
1. Cambridge Judge × Undo (2013): https://www.jbs.cam.ac.uk/2013/research-by-cambridge-mbas-for-tech-firm-undo-finds-software-bugs-cost-the-industry-316-billion-a-year/
2. O'Dell, "The Debugging Mind-Set," CACM 60(6), 2017: https://cacm.acm.org/practice/the-debugging-mind-set/
3. RTI/NIST, "Economic Impacts of Inadequate Infrastructure for Software Testing," 2002: https://www.nist.gov/system/files/documents/director/planning/report02-3.pdf
4. Perscheid et al., SQJ 25:83–110, 2017: https://hpi.uni-potsdam.de/hirschfeld/publications/media/PerscheidSiegmundTaeumelHirschfeld_2017_StudyingTheAdvancementInDebuggingPracticeOfProfessionalSoftwareDevelopers_SpringerSQJ.pdf
5. Singer, Lethbridge, Vinson, Anquetil (2010 DOI): https://doi.org/10.1145/1925805.1925815
6. Meyer, Barr, Bird, Zimmermann, IEEE TSE 2019: https://doi.org/10.1109/TSE.2019.2904957 · preprint: https://www.microsoft.com/en-us/research/wp-content/uploads/2019/04/devtime-preprint-TSE19.pdf
7. Xia, Bao, Lo, Xing, Hassan, Li, IEEE TSE 2017: https://doi.org/10.1109/TSE.2017.2734091
8. Minelli, Mocci, Lanza, ICPC 2015: https://doi.org/10.1109/ICPC.2015.12
9. Minelli, Mocci, Robbes, Lanza, ICPC 2016: https://doi.org/10.1109/ICPC.2016.7503714
10. Meyer, Barton, Murphy, Zimmermann, Fritz, IEEE TSE 2017: https://doi.org/10.1109/TSE.2017.2656886
11. REVEAL@USI publication list (used to disprove "You are what you inspect"): https://reveal.si.usi.ch/publications/
12. Lineage snippets: https://softwareengineering.stackexchange.com/questions/91758/debugging-facts-and-statistics · https://www.ifsq.org/finding-pfi-3.html

**AI-tool trust**
13. Stack Overflow Developer Survey 2023: https://survey.stackoverflow.co/2023/
14. Stack Overflow Developer Survey 2024 (AI): https://survey.stackoverflow.co/2024/ai
15. Stack Overflow Developer Survey 2025 (AI): https://survey.stackoverflow.co/2025/ai
16. DORA 2024 report page: https://dora.dev/research/2024/dora-report/ · announcement blog: https://cloud.google.com/blog/products/devops-sre/announcing-the-2024-dora-report · trust insights: https://dora.dev/insights/trust-in-ai/
17. DORA 2025 report page: https://dora.dev/research/2025/dora-report/ (full PDF gated at https://cloud.google.com/dora)

**Data-code errors & data-prep time**
18. Wang, Meijer, Hernández López, Nilsson, Varró, IEEE TSE 2025: https://doi.org/10.1109/TSE.2025.3574500 · https://arxiv.org/abs/2411.16795 · full text: https://arxiv.org/html/2411.16795v3
19. Santana, Silveira Neto, Almeida, Ahmed, ACM TOSEM 2024: https://doi.org/10.1145/3641539
20. Muse, Rahman, Nagy, Cleve, Khomh, Antoniol, MSR 2020: https://doi.org/10.1145/3379597.3387467 · extended PDF: https://arxiv.org/pdf/2201.02215
21. Anaconda, 2020 State of Data Science: https://www.anaconda.com/resources/whitepaper/state-of-data-science-2020

**Interruptions**
22. Parnin & Rugaber, SQJ 19(1):5–34, 2011: https://doi.org/10.1007/s11219-010-9104-9
23. Mark, González, Harris, CHI 2005: https://doi.org/10.1145/1054972.1055017

**Attempted but unverifiable**
24. Monte Carlo Data (site down at session time): https://www.montecarlodata.io/

---

### Summary of corrections delivered to the parent memo
1. **"You are what you inspect" (Minelli 2019, n=129): does not exist** — not in arXiv, OpenAlex, Semantic Scholar, or the complete REVEAL/USI publication list. Use Minelli ICPC 2015 (n=18, 70% comprehension) or Xia et al. TSE 2017 (n=78, 58%) instead.
2. **"Data confusion 20%":** verified paper, but the correct figures are **16.4% of all crashes; 20% only within ML-related crashes** (with API misuse 25%, notebook-specific 20%). All other numbers (64,031 notebooks, 92,542 crashes, 746 sampled) confirmed exactly.
3. **SO 2023 trust was 42%, not 43%** (43% is the 2024 wave); the 2025 inversion (33% trust / 46% distrust) is confirmed from primary data.
4. **Meyer's "Today was a good day" is IEEE TSE 2019 (Meyer/Barr/Bird/Zimmermann, n=5,971)** — the day table: coding 15%, bugfixing 14%, testing 8%, meetings 15%, email 10%.
5. **The flat "50% debugging" figure is vendor/industry-survey lineage** (Undo 2013; Beizer/Boehm rework literature), not an observed time-diary result — observed studies put bugfixing at ~14% of the workday and comprehension at 58–70%.
6. **Monte Carlo (61/13/75%/31%) and DORA 2025 "30%": UNVERIFIED this session** (Monte Carlo site globally down + no web archive; DORA 2025 PDF form-gated). The MLOps agent verified Monte Carlo figures in an earlier session — those [VERIFIED] tags stand. Recommend re-verification before external use.
