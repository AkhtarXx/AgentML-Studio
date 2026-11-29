# Lane 4 — Academic research & rigorous studies on data-prep pain and automation (2015→2026)

Agent: `research-lane4-academic` · Deliverable: `04_academic_papers.md` + `04_academic_papers.json`
Method: every paper/benchmark below was verified to exist via web search and (for the load-bearing ones) direct fetch of the paper text; claims carry the venue, year, and URL. Verbatim quotes are marked. Venue corrections to the brief's lead-in are flagged where needed.

---

## 1. Timeline of the science (2001 → 2026)

| Year | Event |
|---|---|
| 2001 | **Potter's Wheel** (Raman & Hellerstein, VLDB 2001): first interactive cleaning system — integrates transformation with live discrepancy detection; argues batch ETL's "long, frustrating delays" are the core UX failure. |
| 2011 | **Wrangler** (Kandel et al., CHI 2011): direct manipulation + suggested transforms + visual previews; user study: >2× faster than Excel. **ProactiveWrangling** (Guo et al., UIST 2011): proactive transform suggestions — and the discovery that users "prefer to maintain the initiative." **"Research Directions in Data Wrangling"** (Kandel et al., Information Visualization 10(4), 2011): the agenda-setting survey — wrangling is "the most tedious and time-consuming aspect of analysis"; output of wrangling should be an "editable and auditable transcript of transformations." |
| 2012 | **Enterprise analyst interview study** (Kandel et al., IEEE VAST 2012): 35 analysts/25 orgs — "I spend more than half of my time integrating, cleansing and transforming data without doing any actual analysis." |
| 2015–16 | Cleaning meets ML: **ActiveClean** (Krishnan et al., PVLDB 2016) — cleaning *while* modeling with convergence guarantees; shows naive partial cleaning introduces Simpson's-paradox-style bias. **Data Cleaning: Overview and Emerging Challenges** (Chu, Ilyas, Krishnan, Wang, SIGMOD 2016 tutorial) formalizes the qualitative/quantitative cleaning taxonomy. |
| 2016–17 | **Data Programming / Snorkel** (Ratner et al., NIPS 2016; VLDB 2017): labeling functions replace hand-labeling; SMEs build models 2.8× faster. **HoloClean** (Rekatsinas, Chu, Ilyas, Ré, PVLDB 2017): probabilistic repair with ~90% precision. **TFX** (Baylor et al., KDD 2017): Google bakes schema-based data validation into production ML pipelines. |
| 2018–19 | **Deequ** (Schelter et al., NeurIPS 2018 MLSys workshop): "unit tests for data" at Amazon. **Breck et al., "Data Validation for Machine Learning"** (MLSys 2019): the TFX data-validation system — petabytes/day, schema inference, training-serving skew detection, model unit tests. **Pimentel et al.** (MSR 2019): 1.4M GitHub notebooks — only 24.11% execute cleanly, 4.03% reproduce results. |
| 2021 | **Data-centric AI** goes mainstream: Andrew Ng's Mar 24, 2021 talk + NeurIPS 2021 Data-Centric AI workshop. **Data Cascades** (Sambasivan et al., CHI 2021): 92% of 53 surveyed AI practitioners had compounding, delayed data-quality cascades. **Pervasive Label Errors** (Northcutt et al., NeurIPS 2021): ~3.4% of test labels wrong across 10 top benchmarks. **Fair Preprocessing** (Chakraborty et al., FAccT 2021): dropna/imputation/encoders measurably introduce unfairness. |
| 2024 | Agent benchmarks arrive: **InfiAgent-DABench** (ICML 2024), **DiscoveryBench** (arXiv 2407.01725 → ICLR 2025), **DA-Code** (EMNLP 2024), **SpreadsheetBench**, **DSBench** (arXiv 2409.07703 → ICLR 2025) — all document large human-vs-agent gaps and silent failure modes. MIT HDSR **"In the Academy, Data Science Is Lonely"** (O'Brien & Mick, 2024). |
| 2025 | **DABstep** (Adyen, arXiv 2506.23719): best agent 14.55% on hard multi-step tasks. **RADAR** (arXiv 2506.08249): frontier models collapse when tables contain missing/outlier/inconsistent-logic artifacts. **TabClean / MADClean / LLM-cleaning human-baseline studies** begin appearing. |
| 2026 | Focus shifts from *accuracy* to *methodology*: **"The Silent Failures in Agentic Data Science"** (arXiv 2610.14115) shows leakage correlates with better scores; **Ambig-DS** (arXiv 2605.09698) shows agents silently misframe ambiguous tasks; **"Walk Before You Run"** (VLDB 2026 DASHSys workshop) shows an explicit, human-reviewable Data Exploration artifact improves downstream results. |

---

## 2. Findings (numbered; each: claim + quote? + source + URL + year)

### A. Pre-2015 foundations: the interaction-design canon

**F1 — Interactive cleaning predates "data science": Potter's Wheel (VLDB 2001).**
Claim: the original argument that batch-oriented cleaning tools fail because transformation and error detection are decoupled, causing "long, frustrating delays" and repeated iterations; Potter's Wheel keeps data unchanged and composes transforms as a view, enabling logical undo and lineage checks.
Quote: "Current solutions for data cleaning involve many iterations of data 'auditing' to find errors, and long-running transformations to fix them. Users need to endure long waits, and often write complex transformation scripts." — Raman & Hellerstein, VLDB 2001.
Source: https://www.vldb.org/conf/2001/P381.pdf · Year: 2001 · Type: paper.

**F2 — Wrangler: 2× faster than Excel, and the preview/suggestion lesson (CHI 2011).**
Claim: in a 12-participant comparative study, median completion time in Wrangler was over twice as fast as Excel on extraction, missing-value fill, and reshape tasks (F1,54=23.65, p<0.001); users rated visual previews (µ=4.8) and auto-suggestions (µ=4.3) significantly more useful than direct editing (µ=2.5). Documented pitfall: users got stuck in "cul-de-sacs" of over-filtered suggestions; the paper's remedy is suggesting near-miss transforms.
Quote: "User study results show that Wrangler significantly reduces specification time and promotes the use of robust, auditable transforms instead of manual editing." — Kandel, Paepcke, Hellerstein, Heer, CHI 2011.
Source: https://dl.acm.org/doi/10.1145/1978942.1979444 (PDF: http://vis.stanford.edu/files/wrangler.pdf) · Year: 2011 · Type: paper.

**F3 — The agenda-setting wrangling survey (published 2011, journal issue 10(4); often cited as 2012).**
Claim: the paper that defined "data wrangling" for the research community: vis/DB research had largely ignored it; the proper output of wrangling is an auditable transcript, not just clean data.
Quotes: "analysts still spend an inordinate amount of time diagnosing data quality issues and manipulating data into a usable form. This process of 'data wrangling' often constitutes the most tedious and time-consuming aspect of analysis." … "Ideally, the outcome of wrangling is not simply data; it is an editable and auditable transcript of transformations coupled with a nuanced understanding of data organization and data quality issues." … "Typical research papers tend to showcase the result of visualizing previously cleaned data, but more often than not neglect to mention how data errors were found and fixed." — Kandel, Heer, Plaisant, Kennedy, van Ham, Riche, Weaver, Lee, Brodbeck, Buono, *Information Visualization* 10(4):271–288.
Source: https://doi.org/10.1177/1473871611415994 (PDF: https://idl.cs.washington.edu/files/2011-DataWrangling-IVJ.pdf) · Year: 2011 (journal issue Oct 2011) · Type: paper.
**Verification note:** the brief's "Kandel et al. 2012" is this paper; the actual publication is 2011 (online Sep 2, 2011; issue dated 2011), DOI as above.

**F4 — ProactiveWrangling: humans want to keep the initiative (UIST 2011).**
Claim: Guo/Kandel/Hellerstein/Heer built a model that proactively suggests transformations toward relational form; it covers >half of needed steps and its top-ranked suggestion is preferred 77% of the time — but the user study found a mixed-initiative caution that 15 years of "auto-magic" tools keep re-learning.
Quote: "User study results indicate that suggestions produced by our model can assist analysts' transformation tasks, but that users do not always value proactive assistance, instead preferring to maintain the initiative." — Guo et al., UIST 2011.
Source: https://dl.acm.org/doi/abs/10.1145/2047196.2047205 · Year: 2011 · Type: paper.

**F5 — The "more than half my time" interview study (IEEE VAST 2012).**
Claim: 35 analysts at 25 organizations; describes three archetypes (hacker / scripter / application user); pain points concentrated in wrangling: 23/35 had semi-structured-data ingestion issues, 16/35 called moving data between tools the most tedious part, 17/35 complained reports had no provenance so results couldn't be verified, and intermediate artifacts moved by email/shared drive.
Quote: "I spend more than half of my time integrating, cleansing and transforming data without doing any actual analysis. Most of the time I'm lucky if I get to do any analysis." — anonymous analyst, in Kandel, Paepcke, Hellerstein, Heer, *Enterprise Data Analysis and Optimization: An Interview Study*, IEEE VAST 2012.
Source: https://idl.cs.washington.edu/files/2012-EnterpriseAnalysisInterviews-VAST.pdf · Year: 2012 · Type: paper.

### B. Cleaning meets ML (2015–2019): the "clean *for the model*, not for the data" turn

**F6 — ActiveClean: cleaning and modeling must be co-designed (PVLDB 2016).**
Claim: cleaning a *sample* and naively retraining on the mix biases models (independence violations; Simpson's-paradox effects); ActiveClean updates convex-loss models incrementally as the analyst cleans, prioritizing records likely to affect the model — up to 2.5× model-accuracy improvement for the same cleaning budget; on the Dollars-for-Docs data the underlying model went from 66%→90% accuracy after cleaning just 5,000 records (vs. 50,000 records for an active-learning baseline).
Quote: "many data cleaning workflows can introduce subtle biases into the training processes due to violation of independence assumptions." — Krishnan, Wang, Wu, Franklin, Goldberg, PVLDB 9(12), 2016.
Source: https://www.vldb.org/pvldb/vol9/p948-krishnan.pdf · Year: 2016 · Type: paper.
**Venue correction:** the brief's lead-in said "ActiveClean (2016, NeurIPS)"; the actual venue is VLDB 2016 (PVLDB vol. 9; arXiv Jan 2016, SIGMOD 2016 demo).

**F7 — HoloClean: probabilistic repair with calibrated confidence (PVLDB 2017).**
Claim: unifies integrity constraints, external data, and statistical signals in one generative model; average repair precision ~90%, recall ~76%, >2× F1 vs. state of the art — and every proposed repair carries a marginal probability, explicitly designed to route low-confidence repairs to a human for feedback.
Quote: "HoloClean finds data repairs with an average precision of ∼90% and an average recall of above ∼76% across a diverse array of datasets… This yields an average F1 improvement of more than 2× against state-of-the-art methods." — Rekatsinas, Chu, Ilyas, Ré, PVLDB 10(11), 2017.
Source: https://www.vldb.org/pvldb/vol10/p1190-rekatsinas.pdf · Year: 2017 · Type: paper.

**F8 — Snorkel / Data Programming: program the labels, don't hand-clean (NIPS 2016 + VLDB 2017).**
Claim: users write noisy "labeling functions" (heuristics, distant supervision, weak classifiers); a generative model denoises them without ground truth. VLDB user study: subject-matter experts built models 2.8× faster and +45.5% predictive performance vs. seven hours of hand labeling; design lesson — their initially complex LF interface had to be radically simplified for usability.
Quote: "In a user study, subject matter experts build models 2.8× faster and increase predictive performance an average 45.5% versus seven hours of hand labeling." — Ratner, Bach, Ehrenberg, Fries, Wu, Ré, PVLDB 11(3), 2017.
Source: http://www.vldb.org/pvldb/vol11/p269-ratner.pdf (data programming: https://proceedings.neurips.cc/paper_files/paper/2016/file/6709e8d64a5f47269ed5cea9f625f7ab-Paper.pdf) · Year: 2016/2017 · Type: paper.

**F9 — TFX: validation baked into the pipeline (KDD 2017).**
Claim: Google's production ML platform treats training/serving data as a production asset with a schema-driven ExampleValidator; deployment "reduced the time to production from the order of months to weeks" and 2% app-install lift at Google Play. Crucially for our design: the auto-generated schema is explicitly *not* trusted alone.
Quote: "The auto-generated schema is best-effort and only tries to infer basic properties of the data. It is expected that users review and modify it as needed." — TFX documentation; KDD 2017 paper: "reduce the time to production from the order of months to weeks." — Baylor et al.
Source: https://dl.acm.org/doi/10.1145/3097983.3098021 · schema doc: https://www.tensorflow.org/tfx/guide/tfdv · Year: 2017 · Type: paper.

**F10 — "Data Validation for Machine Learning": the industrial validation canon (MLSys 2019).**
Claim: the TFX data-validation system monitors petabytes/day for hundreds of teams; three validation layers (single-batch anomalies vs. schema; training-serving skew & drift between batches; fuzz-testing the *training code* against schema-generated synthetic data). Fleet stats: >70% of pipelines had at least one model unit test; ~6% of the 80K monthly test executions failed, exposing schema/code mismatches.
Quote: "errors in the input data can nullify any benefits on speed and accuracy for training and inference." — Breck, Polyzotis, Roy, Whang, Zinkevich, MLSys 2019.
Source: https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf · Year: 2019 · Type: paper.

**F11 — Deequ: "unit tests for data" — and why they're hard (NeurIPS 2018 workshop).**
Claim: Amazon's Deequ lets users declare data-quality constraints executed at Spark scale (basis of SageMaker Model Monitor); the same group's follow-up paper pinpoints the adoption blocker.
Quote: "Existing approaches [for data quality monitoring] have not yet reached broad adoption. One reason for that is that they often require a large amount of domain knowledge, e.g., to define 'data unit tests' and corresponding similarity metrics and thresholds." — Rukat, Lange, Schelter, Biessmann.
Source: https://ssc.io/pdf/autoops.pdf (Deequ paper: Schelter et al., "Deequ – Data Quality Validation for Machine Learning Pipelines," NeurIPS 2018 MLSys workshop, listed at https://ssc.io/publication/) · Year: 2018 (Deequ) / 2020 (autoops) · Type: paper.

**F12 — Meta's retrofit: "Moving Fast With Broken Data" (2023).**
Claim: even in 2023 Meta had to build a bespoke partition-summarization validation system ("gate") to decide when corrupted data partitions should block retraining — trading off stale vs. broken models; gate gave 2.1× precision over the baseline on Instagram data.
Quote: "Due to engineering bugs, partitions in such datasets almost always have some corrupted features; thus, it's critical to detect data issues and block retraining before downstream ML model accuracy decreases." — Shankar, Fawaz, Gyllstrom, Parameswaran (UC Berkeley + Meta).
Source: https://arxiv.org/abs/2303.06094 · Year: 2023 · Type: paper.

### C. Data-centric AI & label quality (2021)

**F13 — Andrew Ng launches the data-centric AI movement (Mar 24, 2021).**
Claim: the campaign reframed ML practice from model-fixing to data-fixing: a steel-defect project where months of model-centric tuning produced zero improvement (76.2% baseline), while two weeks of systematic data work (fixing inconsistent labeling conventions across labelers) hit 93.1%; the movement institutionalized via the NeurIPS 2021 Data-Centric AI workshop.
Quote: "It's a common joke that 80 percent of machine learning is actually data cleaning, as though that were a lesser task. My view is that if 80 percent of our work is data preparation, then ensuring data quality is the important work of a machine learning team." — Andrew Ng, The Batch, Mar 24, 2021.
Source: https://www.deeplearning.ai/the-batch/data-centric-ai-development-part-2-a-critical-shift-in-perspective · talk: https://www.youtube.com/watch?v=06-AZXmwHjo · workshop: https://datacentricai.org/neurips21/ (cited via https://www.mdpi.com/2076-3417/13/5/2753) · Year: 2021 · Type: blog/paper (movement-defining).

**F14 — Pervasive Label Errors: ~3.4% of test-set labels in the 10 most-used benchmarks are wrong (NeurIPS 2021).**
Claim: confident-learning + MTurk human validation found 3.4% average label-error rate across 10 canonical benchmarks (ImageNet val 6% / 2,916 errors; QuickDraw est. 10%; MNIST 0.15%); on corrected labels, model rankings flip: ResNet-18 beats ResNet-50 once mislabeled prevalence rises 6%; NASNet drops 1/34→29/34 on the correctable subset. Direct implication: "test accuracy" itself is unreliable ground truth when data quality is unverified.
Quote: "we estimate an average of 3.4% errors across the 10 datasets… ResNet-18 outperforms ResNet-50 if the prevalence of originally mislabeled test examples increases by just 6%." — Northcutt, Athalye, Mueller, arXiv 2103.14749 (NeurIPS 2021; method: Confident Learning, JAIR 2021).
Source: https://arxiv.org/abs/2103.14749 (site: https://labelerrors.com) · Year: 2021 · Type: paper.

**F15 — Data Cascades: 92% of high-stakes AI practitioners hit compounding data failures (CHI 2021).**
Claim: 53-practitioner interview study (India, East/West Africa, US); data quality problems propagate as opaque, delayed (up to 2–3 years) cascades; 92% prevalence; four trigger families: physical-world brittleness (54.7%), inadequate application-domain expertise (43.4%), conflicting reward systems (32.1%), poor cross-organizational documentation (20.8%). Root cause is incentive structure: data work is invisible, models bring prestige.
Quotes: "Paradoxically, data is the most under-valued and de-glamorised aspect of AI." … "Everyone wants to do the model work, not the data work" (P4, healthcare, India). … "Data cascades are pervasive (92% prevalence), invisible, delayed, but often avoidable." — Sambasivan, Kapania, Highfill, Akrong, Paritosh, Aroyo, CHI 2021.
Source: https://dl.acm.org/doi/10.1145/3411764.3445518 · Year: 2021 · Type: paper.

### D. The human factor: why full automation is structurally dangerous

**F16 — Automation complacency & bias: experts are not immune, training doesn't fix it (Human Factors 2010; canonical reference for the 2015+ era).**
Claim: the synthesis paper of the human-fautomation literature: complacency appears under multi-task load; automation bias produces omission and commission errors when aids are imperfect; both occur in naive *and expert* users, are not prevented by training or instructions; commission errors decompose into (a) reduced sampling, (b) covert attention withdrawal, (c) active discounting of contradicting information.
Quote: "Automation complacency is found in both naive and expert participants and cannot be overcome with simple practice. Automation bias results in making both omission and commission errors when decision aids are imperfect. Automation bias occurs in both naive and expert participants, cannot be prevented by training or instructions." — Parasuraman & Manzey, *Human Factors* 52(3):381–410.
Source: https://journals.sagepub.com/doi/10.1177/0018720810376055 · Year: 2010 · Type: paper.
Tie-in for our platform: this is the academic anchor behind practitioner "don't fully automate prep" intuitions — the failure mode is attentional, so the mitigation must be *design-level* (verification checkpoints, diffs, forced sampling), not exhortation.

**F17 — In the Academy, Data Science Is Lonely (MIT HDSR, Spring 2024).**
Claim: 25 semi-structured interviews at University of Michigan; scientists adopting DS methods fail through isolation, not tooling; work disappears when student helpers leave; workflow mismatch between tools doubles work.
Quotes: "Students frequently turned over notebooks of code using languages, libraries, and techniques that mentors were unable to interpret." … "the PI required the student to translate his analyses into the point-and-click workflow for review, which roughly doubled the work for the student." — O'Brien & Mick, *Harvard Data Science Review* 6(2), DOI 10.1162/99608f92.7ca04767.
Source: https://hdsr.mitpress.mit.edu/pub/7v1ii597/release/2 · Year: 2024 · Type: paper.

### E. Reproducibility & notebook hygiene (the "notebooks don't reproduce" literature)

**F18 — Only ~24% of GitHub notebooks execute; 4% reproduce their stored results (MSR 2019; EMSE 2021).**
Claim: 1.4M-notebook corpus (863,878 unambiguous-order Python notebooks attempted): 24.11% ran without errors; only 4.03% reproduced the exact stored outputs. Top causes: missing dependencies (ImportError/ModuleNotFoundError 29.23% of failures — 45.18% of repos *with* declared dependencies still failed on imports), NameError from hidden state/out-of-order cells (14.53%), data not in repo (FileNotFoundError 12.59%). The EMSE 2021 follow-up with Docker modes: 22.6–26.1% runnable, 4.9–15.0% reproducible; *popular* notebooks: 36.27% runnable, 21.32% reproducible with best settings.
Quote: "out of 863,878 attempted executions of valid notebooks… only 24.11% executed without errors and only 4.03% produced the same results." — Pimentel, Murta, Braganholo, Freire, MSR 2019; EMSE 2021.
Source: https://leomurta.github.io/papers/pimentel2019a.pdf · follow-up: https://doi.org/10.1007/s10664-021-09961-9 · Year: 2019/2021 · Type: paper.

**F19 — Notebooks are paste-farms: 72.7% of code snippets are clones (Programming Journal 2021).**
Claim: 2.7M notebooks / 37M snippets analyzed: 72.73% of snippets are exact (whitespace-normalized) copies of other snippets; ~50% of notebooks contain *no* unique snippet; in Python ≥80% of snippets are near-miss clones; inter-project copying dominates.
Quote: "code cloning is common in Jupyter notebooks — more than 70% of all code snippets are exact copies of other snippets (with possible differences in white spaces), and around 50% of all notebooks do not have any unique snippet." — Källén & Wrigstad, *Programming Journal* 5(15), 2021.
Source: https://doi.org/10.22152/programming-journal.org/2021/5/15 · Year: 2021 · Type: paper.

**F20 — Duplication inside repos + *what* gets duplicated (VL/HCC 2020, on Rule's corpus).**
Claim: built on Adam Rule's 1.23M-notebook GitHub corpus (Rule et al., CHI 2018); 897 repos show mean 7.6% self-duplication of cells (median 5%, max 47.5%); thematic coding of 500 duplicates: visualization 21.35%, ML 15.45%, function definitions 12.85%, data science 9.03% — i.e., the copied glue code *is* the prep/plot boilerplate our platform wants to emit once and reuse.
Source: https://arxiv.org/abs/2005.13709 (Koenzen, Ernst, Storey, VL/HCC 2020) · Rule 2018 CHI corpus: "Exploration and Explanation in Computational Notebooks" · Year: 2020 (corpus 2018) · Type: paper.
Also: Rule et al.'s follow-up guidance — "Ten simple rules for writing and sharing computational analyses in Jupyter Notebooks" (PLoS Comp Biol 2019, https://pmc.ncbi.nlm.nih.gov/articles/PMC6657818/) — codifies the practices (record dependencies, linear execution, document provenance) that the notebook ecosystem still doesn't enforce by construction.

### F. Fairness × preprocessing (compliance-relevant)

**F21 — Fair Preprocessing: dropna, imputation and encoders measurably introduce bias (FAccT 2021).**
Claim: causal fairness analysis of 37 real ML pipelines; stages that change data distribution or touch minority rows increase unfairness: `df.dropna()` introduces bias (rows with missing values are overrepresented in minority groups), imputation choice matters, LabelEncoder introduces bias where OneHotEncoder does not (imposed ordinality creates spurious target relation).
Quotes: "Data filtering and missing value removal change the data distribution and hence introduce bias in ML pipeline." … "the stages which change the underlying data distribution significantly, or modify minority data are responsible for increasing bias in the pipelines." — Chakraborty, Majumder, Mbofung, Youssef, Calyam, FAccT 2021.
Source: https://arxiv.org/abs/2106.06054 / https://doi.org/10.1145/3468264.3468536 · Year: 2021 · Type: paper.

**F22 — fair-DAGs: a single dropna removed twice as many women among high earners (HILDA/SIGMOD 2020).**
Claim: instrumentation of prep pipelines shows concrete distortions: one `dropna` removed 1,647 rows (7.2%) of Adult data but 6% of female high-income rows vs 3.9% male (and 17.1% of low-income Asian-Pac-Islander females vs 8.9% White females — intersectional), which downstream produced higher FPR for the under-represented group. Also flags mode imputation as a protected-group distorter.
Quote: "this cleaning operation removes two times more females (6%) than males (3.9%) among the individuals with a positive label (annual income > 50$) in the training data." — Schelter, Galhotra, et al., HILDA 2020.
Source: https://doi.org/10.1145/3398730.3399194 · Year: 2020 · Type: paper.

**F23 — "Missing the missing values: The ugly duckling of fairness" (Wiley, 2021).**
Claim: first systematic analysis of missing values × fairness; rows containing missing values are *usually fairer* than complete rows — so the reflexive dropna used by most fairness libraries discards fairness-relevant data.
Quote: "we find that rows containing missing values are usually fairer than the rest, which should discourage the consideration of missing values as the uncomfortable ugly data that different techniques and libraries for handling algorithmic bias get rid of at the first occasion." — *Wiley* journal (Int. J. Intelligent Systems), 2021.
Source: https://onlinelibrary.wiley.com/doi/10.1002/int.22415 · Year: 2021 · Type: paper.

### G. Data-agent benchmarks 2024–2026: documented agent failure modes

**F24 — InfiAgent-DABench (ICML 2024): the first end-to-end data-analysis agent benchmark.**
Claim: 34 LLMs benchmarked on 257 validation questions / 52 CSVs; GPT-4 leads at 78.99% accuracy; best open model lags by 19 points; claude-2.1 at 47.47%; models "hardly follow the format requirements," so the authors added a reformat step — format non-compliance itself being a documented agent failure.
Quote: "Considering that most models hardly follow the format requirements, we add a reformat step after the original responses." — Hu et al., ICML 2024.
Source: https://proceedings.mlr.press/v235/hu24s.html (arXiv: https://arxiv.org/abs/2401.05507; leaderboard: https://infiagent.github.io/) · Year: 2024 · Type: paper.

**F25 — DiscoveryBench (ICLR 2025; arXiv Jul 2024): best system scores only 25% on data-driven discovery.**
Claim: 264 real + 903 synthetic discovery tasks; best of 5 frameworks × 3 LLMs = 25%; performance collapses with workflow length, domain-specific stats and data prep (spatial analysis 0%, ecological modeling 0%, vs correlation 55%); domain knowledge hints roughly double scores (DataVoyager/GPT-4p 9.9%→17.5%); qualitative error analysis names agent impatience as a root cause.
Quote: "the impatient discovery agents register simpler analysis, which (in Fig. 7 example) yield either underspecified or wrong answers." — Majumder, Surana, Agarwal, Dalvi Mishra, et al.
Source: https://arxiv.org/abs/2407.01725 · ICLR: https://proceedings.iclr.cc/paper_files/paper/2025/hash/0d70af566e69f1dfb687791ecf955e28-Abstract-Conference.html · Year: 2024/2025 · Type: paper.

**F26 — DA-Code (EMNLP 2024): best LLM 30.5% on agent data-science coding; hallucinated environments.**
Claim: 500 tasks on real data; GPT-4 30.5% total accuracy. Recurring errors: hallucinating file names/columns and executing without exploring, instruction non-compliance, debugging loops, premature termination.
Quote: "Agents often make incorrect assumptions about the environment, such as presuming file names and directly executing Python or SQL commands without initial exploration of available files." — Huang et al., EMNLP 2024.
Source: https://aclanthology.org/2024.emnlp-main.748.pdf · Year: 2024 · Type: paper.

**F27 — DSBench (ICLR 2025): humans still ~2× better on realistic tasks.**
Claim: 466 analysis + 74 modeling tasks from ModelOff/Kaggle with realistic wrinkles (long contexts, multimodal backgrounds, multi-table, large files); best agent (AutoGen+GPT-4o) solves 34.12% analysis tasks vs human 64.06%; on end-to-end modeling, best agent RPG 34.74% vs human 65.02%; high task *completion* did not equal competitive *scores*.
Quote: "Even the most advanced agent system has a large performance gap with humans." — Jing, Huang, Wang, Yao, Yu, Ma, Zhang, Du, Yu.
Source: https://arxiv.org/abs/2409.07703 · ICLR 2025: https://proceedings.iclr.cc/paper_files/paper/2025/hash/50e9ad960ae78b741a6b4fea533f2eaf-Abstract-Conference.html · Year: 2024/2025 · Type: paper.

**F28 — SpreadsheetBench (2024): Copilot-in-Excel ≈20%, GPT-4o ≈17%, humans 71%.**
Claim: 912 real Excel-forum questions; "substantial gap between the state-of-the-art models and human performance" (human 71.33% overall vs Copilot 20%).
Source: https://arxiv.org/abs/2406.14991 · Year: 2024 · Type: paper.

**F29 — DABstep (Adyen, 2025): 14.55% on hard multi-step financial analysis.**
Claim: 450+ real fintech tasks requiring cross-referencing CSV/JSON with markdown manuals; best model (o4-mini) 14.55% hard / 76.39% easy — one-shot works, multi-step collapses. Documented failure modes: planning/instruction-following deficiencies (calculations before reading defining docs; implicit, composite domain rules missed), inefficient code (explicit for-loops instead of group-by as difficulty rises), output-format failures, prompt sensitivity (reasoning models scored ~0% under the standard ReAct prompt).
Quote: "agents tend to default to low-level constructs such as explicit for-loops for tasks like computing group averages, even when high-level abstractions or idioms such as group-by or filter are available." — Hu et al., arXiv 2506.23719.
Source: https://arxiv.org/abs/2506.23719 (HF blog: https://huggingface.co/blog/dabstep) · Year: 2025 · Type: paper.

**F30 — RADAR (2025): frontier models collapse on dirty tables; code execution lets them *bypass* understanding.**
Claim: 2,980 table-query pairs across 9 domains with 5 programmatic artifact types (missing, bad values, outliers, inconsistent formatting, inconsistent logic). Even top models drop hugely on artifacts; e.g., code-agent o4-mini: 100% on clean tables → 50.9% missing data / 83.3% outliers / **41.1% inconsistent logic**; success on a clean table does not transfer to its perturbed twin; bigger tables (16K tokens) → near-zero direct-prompt accuracy.
Quote: "code execution enables models to bypass deep understanding by applying generic routines (e.g., dropping rows with missing data) without necessarily identifying the exact issues." — Gu et al., arXiv 2506.08249.
Source: https://arxiv.org/abs/2506.08249 · Year: 2025 · Type: paper.

**F31 — Walk Before You Run (VLDB 2026 workshop DASHSys): make dataset understanding an explicit, reviewable artifact.**
Claim: defines "Data Exploration" (logical tables, column semantics, keys/relations, profiling) as a schema-fixed JSON artifact; strong agents still miss latent logical structure in messy workbooks; providing/producing the explicit artifact improves downstream accuracy — and the authors explicitly frame it as a human-in-the-loop checkpoint.
Quote: "explicit Data Exploration support often improves downstream correctness — suggesting it should be treated as a first-class, inspectable stage in LLM data-analysis workflows and a natural human-in-the-loop checkpoint where domain experts can review and correct the artifact before downstream analysis proceeds." — Yuan, Ranka, Lasisi, Ma.
Source: https://arxiv.org/abs/2608.16045 · Year: 2026 · Type: paper.

**F32 — The Silent Failures in Agentic Data Science (2026): leakage *improves* scores, so accuracy metrics reward it.**
Claim: 220-task failure-mode analysis of ReAct/AIDE/MLEvolve across model capacities + curated test suite + Kaggle case study; every configuration had ≥1 failure mode in ≥43% of pipelines; leakage modes (peeking at test data during EDA, imputation before splitting, ignoring temporal order, test-set reuse) correlate with *better* test-set rank — "predictive scores during agents' optimization are not trustworthy"; even a framework with a dedicated leakage-checking agent (MLEvolve) had 50% of pipelines leak validation data into training; agents chose leaked features and hit local QWK ≈1.0 on a Kaggle task that would fail in the real setting.
Quote: "a better score on test data does not imply a better pipeline, and evaluating agents solely by their scores can reward leakage modes." — "The Silent Failures in Agentic Data Science," arXiv 2610.14115.
Source: https://arxiv.org/abs/2610.14115 (project: https://trl-lab.github.io/ds-agent-failures/) · Year: 2026 · Type: paper.

**F33 — Ambig-DS (2026): silent misframing is the bottleneck, not pipeline execution.**
Claim: paired fully-specified vs. ambiguous variants (Ambig-DS-Target on DSBench, 51 tasks; Ambig-DS-Objective on MLE-bench, 61 tasks); frontier agents silently submit a plausible-but-wrong target on 39–63% of ambiguous target runs (flagging in the final answer ≤4% of the time); score drops Δ −0.10…−0.29 (target) and −0.04…−0.09 (objective); one clarifying question recovers much of the loss, but agents can't tell *when* to ask (permissive prompts → over-asking on clear tasks; conservative prompts → silent defaulting).
Quote: "Recognizing target and objective underspecification, not pipeline execution, is the bottleneck missing from standard DS-agent evaluations." — Stoisser, Boubnovski Martell, Boldsen, Märtens, Kitchen, arXiv 2605.09698.
Source: https://arxiv.org/abs/2605.09698 · Year: 2026 · Type: paper.

**F34 — DataSciBench (2025): even elite reasoning models fail on instructions, tool use, and hallucinate column names.**
Claim: benchmark of open-ended DS tasks with programmatic rules; o1-mini — "commonly regarded as one of the best reasoning models" — only 29.77% overall success rate; failures: non-compliance with instructions, forgetting to export results, calling nonexistent functions, hallucinated CSV column names.
Quote: "The main kind of coding error is an execution error. An example is a hallucination about the column name of a CSV file." — DataSciBench, arXiv 2502.13897 (Findings of ACL 2025).
Source: https://arxiv.org/html/2502.13897 · Year: 2025 · Type: paper.

### H. LLM-assisted cleaning vs. human baselines (2025–2026)

**F35 — Clinical-domain LLM cleaning beats rule-based pipelines but still requires expert gating (Cureus, May 2026).**
Claim: GPT-4, Claude 3.5 Sonnet, Gemini 1.5 Pro on 5 cleaning tasks × 3 clinical datasets (MIMIC-IV, eICU, NHANES), ground truth from two board-certified informaticians (κ=0.91): Claude 3.5 mean cleaning F1 0.90 vs rule-based 0.77 (p<0.001); downstream XGBoost AUROC 0.851 vs 0.803 (rules) / 0.761 (no cleaning); explicit caveat matches the automation-complacency literature.
Quote: "domain expert oversight remains essential to validate clinical plausibility and prevent silent data corruption." — Babli et al., Cureus 18(5):e108550.
Source: https://www.cureus.com/articles/487226-evaluating-large-language-models-for-automated-data-cleaning-and-feature-engineering-in-clinical-datasets · Year: 2026 · Type: paper (peer-reviewed, single-blinded medical journal).

**F36 — "When Do LLMs Actually Help?" (Aug 2026): LLMs add nothing where rules are strong; small-sample prompt tuning misleads.**
Claim: on entity matching (Abt-Buy, 2,194 pairs), a trivial Jaccard rule (F1 0.950) matched LLM zero-shot (0.948), and a few-shot revision that *looked* good on a small validation sample degraded full-scale performance to 0.914; on brand mislabeling (background knowledge needed), the LLM clearly won (F1 0.833 vs 0.721); self-consistency across runs was 99.7%, so majority voting added ~nothing at 5× cost.
Quote: "small sample prompt evaluation can be misleading." — arXiv 2608.18158.
Source: https://arxiv.org/abs/2608.18158 · Year: 2026 · Type: paper.

**F37 — AI-assisted human cleaners in clinical trials: 6× throughput, 6.4× fewer errors (2025 preprint — treat as promising but vendor-adjacent).**
Claim: controlled study, n=10 experienced clinical reviewers: LLM+heuristics platform ("Octozi") raised cleaning throughput 6.03×, cut errors 54.67%→8.48%, reduced false-positive queries 15.48×; consistent regardless of reviewer experience.
Quote: "AI assistance increased data cleaning throughput by 6.03-fold while simultaneously decreasing cleaning errors from 54.67% to 8.48%." — ResearchGate preprint, Aug 2025.
Source: https://www.researchgate.net/publication/394397514_Leveraging_AI_to_Accelerate_Clinical_Data_Cleaning_A_Comparative_Study_of_AI-Assisted_vs_Traditional_Methods · Year: 2025 · Type: paper (preprint; vendor-adjacent; n=10; needs replication — flagged accordingly).

**F38 — Human–LLM agreement on data-cleanliness labels is only moderate (FinerWeb-10BT, NoDaLiDa 2025).**
Claim: two trained annotators vs. LLM line-level cleanliness labels over web text: mean Cohen's κ = 0.70 full label set (0.604–0.788 per annotator), 0.73 binary — i.e., human-LLM disagreement on "what is clean" is structural, another reason for human-checkable artifacts.
Source: https://aclanthology.org/2025.nodalida-1.27.pdf · Year: 2025 · Type: paper.

**F39 — TabClean (VLDB 2026 TaDA workshop): compile LLM cleaning reasoning into auditable programs.**
Claim: LLM-synthesized, reusable cleaning programs with deterministic first-pass repairs and escalation gated on development-set validation; best F1 on 5 of 6 benchmarks; on the flight dataset, F1 over Baran rose 0.32→0.81; design explicitly suppresses false-positive repairs of clean cells.
Source: https://vldb.org/2026/Workshops/VLDB-Workshops-2026/TaDA/TaDA26_2.pdf · Year: 2026 · Type: paper.

---

## 3. Ranked pain points (what the science actually says hurts)

1. **Data prep dominates practitioner time and is structurally invisible/undervalued** — Kandel 2011 ("most tedious and time-consuming aspect"), analyst quote 2012 ("more than half my time"), Data Cascades 2021 (models bring prestige, data work doesn't). Every downstream pain is downstream of this incentive gap.
2. **Autonomous data agents fail *silently*, not loudly** — Ambig-DS (39–63% silent wrong-target commits), Silent Failures 2026 (leakage in ≥43% of pipelines; leakage *raises* scores), RADAR (generic drop-rows masks non-understanding). The output looks clean; the framing/methodology is wrong.
3. **Dirty data breaks frontier models non-uniformly** — RADAR: 100%→41% on inconsistent logic for the best code-agent; DiscoveryBench: 0% on spatial/ecological workflows; SpreadsheetBench: humans 71% vs best model ~20%.
4. **Cleaning is not model-neutral** — ActiveClean: naive partial cleaning biases training (Simpson's-paradox effects); cleaning the *right* records (5K vs 50K) determines outcomes; HoloClean shows repairs need calibrated confidence routed to humans.
5. **Notebook-era work doesn't reproduce and isn't auditable** — Pimentel 2019/2021 (24% run, 4% reproduce), Källén & Wrigstad (72.7% clone rate), Kandel 2012 (reports "contain no knowledge of how the original input data was filtered, transformed or modeled").
6. **Validation works when schema-driven + human-reviewed, but threshold-setting needs domain knowledge** — TFX/TFDV ("best-effort" schemas need review), Breck 2019 (6% of unit tests fail), Deequ/autoops (adoption blocked by domain-knowledge burden), Meta 2023 (stale-vs-broken tradeoff).
7. **Preprocessing decisions carry fairness/compliance risk** — Fair Preprocessing 2021 (dropna/LabelEncoder introduce bias), fair-DAGs 2020 (2× female removal), Missing-the-missing-values 2021 (dropped rows are often the fairer ones).
8. **Automation complacency is an attentional law, not an attitude problem** — Parasuraman & Manzey 2010: experts, multi-task load, training-proof; design must force verification (diffs, checkpoints, sampling).
9. **Domain knowledge is the rate-limiter for both humans and agents** — DiscoveryBench (hints ≈ double scores), Data Cascades (43.4% inadequate-domain-expertise cascade), MIT HDSR 2024 (lonely, tool-translating scientists doubling their own work).
10. **LLM cleaning is real but context-dependent** — F1 0.90 vs 0.77 rules in clinical data (Cureus), but zero gain where lexical rules suffice, and κ≈0.70 human agreement on cleanliness labels (FinerWeb) → value concentrates in background-knowledge tasks; gate everything.

---

## 4. Implications for our platform (≤8 bullets)

- **Every action → editable, auditable script + lineage** is the literature's oldest, most-replicated recommendation (Kandel 2011 "editable and auditable transcript"; Wrangler's interactive history; Potter's Wheel's view-based undo). Ship this as the non-negotiable core, not a feature.
- **Keep the human on the initiative; make suggestions, not decisions.** ProactiveWrangling (2011) and Parasuraman & Manzey (2010) converge: proactive help is welcome, silent autonomous action breeds complacency/commission errors. UI defaults should be propose-and-preview; apply-on-confirm with visible diffs.
- **Emit a reviewable "Data Exploration artifact" first** (logical tables, semantics, keys, profiling) — Walk Before You Run (2026) shows it measurably improves downstream accuracy and is the natural HITL checkpoint; RADAR (2025) shows what happens without it (generic routines masking missed artifacts).
- **Build leakage/compliance gates into /verify that mirror the published failure taxonomy**: imputation/scaling/feature-selection *before* split, ignored temporal order, test-set reuse, peeking at test during EDA, target/objective framing ambiguity, single-metric reporting. Silent-Failures-2026 and Ambig-DS-2026 give exactly the checklist; leakage demonstrably inflates scores, so scores can't be the gate — the gate must be static analysis + diff review.
- **Ship schema-driven validation with explicit human schema confirmation** (TFDV/Deequ pattern): auto-infer schema, flag anomalies/drift, but require an explicit "schema accepted" action — auto-schema is documented as "best-effort."
- **Fairness-aware prep checks**: warn when dropna/imputation/encoding shifts protected-group proportions (fair-DAGs' measured distortions); frame as compliance gates for regulated industries.
- **Distrust agent self-reports; require proven evidence** — all 2024–26 benchmarks agree outputs are plausible-but-wrong at 15–34% rates on realistic tasks; our platform should surface per-step citations of which cells/rows an operation touched (Wrangler's in-place previews scaled up).
- **Reproducibility by construction** (pinned envs, linear execution, stored intermediates) beats the 24%-runs/4%-reproduces notebook baseline — measurable, marketable, and directly grounded in MSR 2019/EMSE 2021 data.

---

## 5. Coverage & honesty notes

- **Venue corrections vs. the brief's lead-in:** ActiveClean is VLDB 2016 (not NeurIPS 2016); Kandel's "Research Directions in Data Wrangling" is *Information Visualization* 10(4), 2011 (not 2012); "Pervasive Label Errors" reports **3.4%** average test-set errors (3.3% in arXiv v1, 3.4% in the final/NeurIPS version) — confirmed.
- **Items requested but not independently verified as academic studies:** "DataCleaner" (an open-source data-profiling tool, not a study — I found no peer-reviewed evaluation in my searches; left out rather than guessed). Anaconda's "automation complacency" essays are lane-1 (survey) territory; I anchored the complacency claim to the canonical Parasuraman & Manzey (2010) instead, which the practitioner essays echo.
- **Flagged as vendor-adjacent/preprint:** Octozi clinical-trial study (F37) — promising numbers, n=10, single preprint; treat as directional only. RADAR, DABstep, Ambig-DS, Walk Before You Run, Silent Failures are arXiv/workshop-grade (2025–2026), not yet journal-refereed; numbers may shift in final versions.
- Dates and stats in the 2026-era papers (Gemini 3.1 Pro / GPT-5.4 / Claude Opus 4.6 as evaluated backbones) are as published; the *failure modes* are the durable signal, not the model-specific scores.
- Rule et al. "code-clone analyses": the clone analyses I verified are Koenzen et al. (VL/HCC 2020) and Källén & Wrigstad (2021), both built on Rule et al.'s 2018 CHI corpus ("Exploration and Explanation in Computational Notebooks," 1.23M notebooks); Rule et al. 2019 (PLoS Comp Bio) contributes the best-practice rules. I found no Rowe-authored notebook clone paper; if the brief meant Rowe's *neuroimaging* "pipelines" work, it's out of scope here.
