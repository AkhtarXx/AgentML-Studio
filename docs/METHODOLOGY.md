# AgentML Studio — Methodology: How We Make and Verify Claims

**Positioning in three words: measured, replayable, hash-verified.**

AgentML Studio exists to verify AI-produced data work, so its own claims have to survive the same
audit it performs on data. This page is the rulebook: the marketing numbers we ban, the numbers we
do use (each with source and year), and the published limitations of our own headline results.
The evidence base is a committed, in-repo research corpus — 18 practitioner-research reports
(~480 tagged findings), a six-expert implementation panel, and independent implementation reviews —
under [`docs/research/2026-practitioner-research/`](./research/2026-practitioner-research/).

<!-- House rule enforced by this file: a number without a citation does not appear here.
     Every figure below traces to a corpus file + finding, cited in-line and in §5. -->

---

## 1. The claim-trace table — what we never say

Popular AI/data-science marketing numbers are, disproportionately, traced myths: a journalist's
range, a vendor's share-of-respondents misread as a share-of-time, a forecast misquoted as a
measurement. Careful buyers now arrive with the trace already in hand, so citing these numbers
costs more credibility than they buy.
<!-- docs/research/2026-practitioner-research/04_time_allocation_studies.md F16 (Dodds 2020), F18 (ELL Advisory 2026: "buyers increasingly arrive pre-armed") -->

| We never say | One-line myth-trace | What we say instead |
| :--- | :--- | :--- |
| "Data scientists spend **80% of their time** cleaning data" | Forbes 2016 *added together* a vendor survey's 60% + 19% — both shares of ~80 respondents naming a top task, not shares of time; the NYT's 2014 "50 to 80" came from interviews, not measurement | "~40% of time on data collection + prep — the largest single block, more than all modeling combined" (Kaggle 2018, n≈16k; Anaconda 2020–2022) |
| "**87%** of data science projects never reach production" | No underlying study exists; traced to an uncited 2017 guest post repeated by vendors — not Gartner, IDC, or NewVantage | "Gartner (2024, n=644): on average 48% of AI projects reach production, with an 8-month prototype→production lag" |
| "**85% of AI projects fail** (Gartner)" | Misquote of a 2018 Gartner *forecast* about bias (through 2022) that was never scored; Gartner's own measured surveys say 54% (2022) → 48% (2024) reach production | "451 Research/Verizon (2025): organizations ended an estimated 46% of AI projects during the PoC→production transition; quarterly discontinuation rose from 17% (Q4 2023) to 42% (Q4 2024)" |
| "MIT: **95% of AI pilots fail**" | Narrower than quoted: 95% of *organizations* reported zero return; the funnel is 60% evaluated → 20% piloted → 5% with task-specific GenAI in production; authors call it "directionally accurate" from interviews, and it is labeled preliminary | Quote it only with the funnel (60→20→5) and the authors' caveats — or don't quote it |
| "Developers spend **50% of their time debugging**" | Traces to a 2013 vendor-commissioned survey (sample and instrument undisclosed) and 1980s–90s rework-cost literature, not to any observed work diary | "Measured bugfixing: 14% (74 min) of the workday (Microsoft, IEEE TSE 2019, n=5,971); 35–50% of time validating and debugging (CACM 2017)" |
| DORA 2025: "**30%** little/no trust in AI" | The 2025 report's PDF is registration-gated; the figure could not be verified from any primary source | "DORA 2024: 39% report little or no trust in AI-generated code; only 24% report high trust" |

<!-- Citations, row by row:
     80%  — 04_time_allocation_studies.md F3 (CrowdFlower 2016: 60%+19% shares of n≈80), F4 (Forbes 2016 arithmetic), F1 (NYT 2014 interviews); replacement: F7 (Kaggle 2018 Q34, raw CSV computed: gathering 16.8% + cleaning 22.9%; DS-role combined 41.1% mean / 40% median) and F9–F11 (Anaconda 2020: 45%; 2021: 39%; 2022: 37.75%; prep > all modeling combined, 45% vs 34% in 2020).
     87%  — 12_mlops_pain_surveys.md F8 ("NO underlying study"); replacement: F12 (Gartner 2024 PR, n=644: 48% reach production, 8-month lag).
     85%  — 12_mlops_pain_surveys.md F9 (2018 forecast, never scored; measured trend 54%→48%); replacement: F15 (451 Research/Verizon 2025: 46% killed PoC→prod, up from 17% Q4 2023).
     95%  — 12_mlops_pain_surveys.md F10 (MIT NANDA 2025, "The GenAI Divide": 95% zero return; funnel 60→20→5; "directionally accurate based on individual interviews"; self-labeled preliminary).
     50%  — 17_stackoverflow_debugging.md F1 (Undo/Cambridge 2013 vendor survey) and F26 (Beizer/Boehm lineage); replacement: F6 (Meyer et al., IEEE TSE 2019, n=5,971: bugfixing 14% / 74 min) and F2 (CACM 2017: 35–50% validating and debugging).
     DORA — 17_stackoverflow_debugging.md F16 (2025 PDF form-gated, "30%" unverified) and F15 (DORA 2024: 39% little/no trust [27.3% little + 11.9% none], 24% "a lot/great deal"); cross-verified in 09_coding_agents_daily_use.md F20. -->

The same discipline applies to our own numbers: the next section lists every headline figure we
use, and §4 lists what those figures *cannot* support.

---

## 2. The verified-numbers appendix

Every headline statistic AgentML Studio uses, with its source and year. If a number is not in this
table (or in the repo's own benchmark reports), it does not go in our materials.

| Number | What it states | Source (year) | Corpus reference |
| :--- | :--- | :--- | :--- |
| **~40%** (range 26–50%) | Share of data-professional time on data collection + preparation — the largest single block in every survey that measured it; cleaning alone is ~20–26%. All figures self-reported. | Kaggle 2018 (n=15,937; gathering 16.8% + cleaning 22.9%; data-scientist subset 41.1% mean / 40% median, computed from the raw survey CSV); Anaconda 2020/2021/2022 (45% → 39% → 37.75%) | Report 04, F7, F9–F11 |
| **33% trust / 46% distrust** | More developers actively distrust AI-tool output accuracy than trust it (only 3% "highly trust"); trust fell 42% (2023) → 43% (2024) → 33% (2025) while usage rose to 84%. | Stack Overflow Developer Survey 2025 (n≈49,000) | Reports 09 F13, 17 F14 |
| **66%** | Top AI-tool frustration: "AI solutions that are almost right, but not quite." #2, at 45%: "Debugging AI-generated code is more time-consuming." | Stack Overflow Developer Survey 2025 | Reports 09 F14, 17 F14 |
| **39% little/no trust (24% high)** | Independent cross-check of the trust collapse, from Google's own research program. | DORA / Accelerate State of DevOps 2024 (~3,000 professionals) | Reports 09 F20, 17 F15 |
| **7.5%** | Share of the 5,507 M5 competition teams that beat simple exponential smoothing (415 teams; 92.5% failed). Our baseline-trap gates encode this prior. | Makridakis, Spiliotis & Assimakopoulos, "M5 accuracy competition," *IJF* (2022) | Report 15 F4 — [SNIPPET]-grade in our corpus; we say so when we cite it |
| **108/108 vs 8.3%** | Planted-flaw detection recall of the harness ON vs a generic-stats layer OFF, across 18 literature-cited failure types × 6 seeds (108 flawed + 108 clean synthetic tables). **0% false positives in both arms (0/108 clean).** Fairer sensitivity arm (core screens on, domain gates off): 30.6% (33/108). Delta: +91.67 pp. | This repo's seeded ablation (seeds 20261–20266; offline, LLM-free; regenerable via `python tests/test_harness_ablation.py`) | [`benchmark/ablation_report.md`](../benchmark/ablation_report.md) |
| **58 unique gate ids** | Quality gates actually shipped in the merged tree (56 domain + 2 general; 57 before the timeseries batch added TS_GATE_10). Counted, not "around 90" — and an earlier panel's "34" was a regex artifact that missed the 20 hyphen-style ids. | Code recount (this repo, `services/`), independently reproduced twice | IMPL_MLEVAL_report item 7; R7 review B.2 + §5.4 |
| **1,492 tests (0 failing, 12 skipped)** | The merged-suite count at the Wave 2 merge (1,480 passed). The badge number *moves* as tests are added — the count is a dated snapshot, not a property. | R9 independent review, union tree, full suite | R9 review §3, §5 |
| **213 + 28 datasets** | The synthetic industry benchmark (213 hand-built fixtures, most ≤20 rows, 4,523 assertions — coverage of known cases, *not* accuracy on unseen data) plus 28 real public datasets (up to 541,909 rows; real-data routing ≈0.94 in-sample; real-data flaw recall ≈0.70). | This repo's benchmark suite | [`benchmark/README.md`](../benchmark/README.md); [`REAL_DATA_VALIDATION.md`](../benchmark/real_data/REAL_DATA_VALIDATION.md) |

---

## 3. Anti-hype positioning — why our marketing carries its receipts

**Measured** — every number in our materials traces to a named survey, paper, or committed repo
artifact, and carries its grade (we flag [SNIPPET]-grade figures like the M5 team counts instead
of laundering them to "verified").
**Replayable** — the ablation regenerates from a committed script with fixed seeds, no network, no
LLM; training runs replay byte-identically and are verified against recorded metrics.
**Hash-verified** — datasets, splits, and lineage live in tamper-evident hash chains, and the
engine fingerprint now stamps dependency versions, so a replay under a drifted environment is
detectable rather than silent.
<!-- receipts positioning per 99_CONSENSUS_SLATE.md §6 GTM track; "measured, replayable, hash-verified" -->

Three stories from the corpus define how we talk about the market:

- **Klarna is the cautionary tale.** February 2024: an AI assistant "doing the equivalent work of
  700 full-time agents," an estimated $40M profit improvement. May 2025: the CEO — "what you end
  up having is lower quality" — and Klarna began re-hiring human agents; September 2025: the
  company admitted it "went too fast." Volume claims without quality measurement reverse publicly.
  We do not make headcount-replacement claims.
  <!-- 18_expert_agents_daily_workflow.md F26 -->
- **Brex's "99.7% GL coded" is the anti-pattern.** Near-100% automation rates displayed unlabeled,
  with no published evaluation methodology. We treat unverifiable near-100% claims — including
  any of our own — as a procurement red flag, and we publish the caveats next to our numbers
  instead (§2, §4).
  <!-- 18_expert_agents_daily_workflow.md F14 -->
- **Microsoft named the category.** Its 2026 Work Trend Index: "the more agents execute, the
  higher the stakes around human evaluation... the key is to build an evaluation infrastructure
  that can keep up with agents." That evaluation infrastructure is what we build; when dbt ships
  evals because "a change to a dbt model made the agent start answering 4. Nobody on the data
  team noticed until finance did," that is the same thesis arriving from the other direction.
  <!-- 18_expert_agents_daily_workflow.md F25 (WTI 2026, 20,000 workers surveyed) and F6 (dbt evals, Dec 2026) -->

---

## 4. Honest limitations of our own headline numbers

The ablation report publishes its limitations; we repeat them here so the headline is never
quoted without them. The full list lives in
[`benchmark/ablation_report.md`](../benchmark/ablation_report.md) ("Limitations — publication-grade
honesty"); the material ones:

1. **It measures the deterministic detection layer, not an agent.** No LLM-in-the-loop is
   measured; agent-level ablation is future work.
2. **Injected-flaw recall on small synthetic tables** (seeded, 108–192 rows) — it is not
   real-world prevalence.
3. **The no-tool arm is definitional (0), not measured** — a bare agent emits no machine findings
   to grade.
4. **The generic-EDA arm is a construction** (this same tool with its core screens switched off);
   the fairer sensitivity arm — core screens on, domain gates off — reaches 30.6%, and we publish
   both.
5. **Grading is column-anchored**; findings that fire on clean controls are excluded from graders
   but recorded per variant.
6. **Known detection gaps are documented, not hidden** — e.g., a `discharge_date`-only column
   escapes the post-outcome leakage gate (only the generic temporal-split mandate fires).
7. **Fully-separated monotone leaks are correlation-visible**; the planted overlapped shape
   (d′=3.6) is the regime where the rank screen adds value.
8. **At the time of that report the corpus exercised 3 of 7 industry harnesses** (banking,
   healthcare, HR); the other four were not exercised by planted flaws there.
9. **Every detector threshold is a convention** (AUROC > 0.95, IV > 0.5, 2% duplicates, 20%
   sentinels…) — the suite measures detection *given* those conventions, not the validity of the
   conventions themselves.
10. **All survey figures are self-reported.** No published study has ever timed actual data-science
    work; every prep-time, trust, and time-allocation number above is what practitioners said,
    not what a clock observed.
    <!-- Report 04 Methodology: "All survey-based figures are self-reported; no published study ever timed actual data-science work." -->

The gate count, test count, and benchmark suite sizes are dated snapshots of a moving codebase:
we re-count them when we cite them, and we would rather publish a moving number with its date
than a round one without.

---

## 5. Sources

Every figure above traces to one of these committed corpus files (all under
`docs/research/2026-practitioner-research/` unless noted):

| Corpus file | What it backs |
| :--- | :--- |
| `04_time_allocation_studies.md` | The ~40% prep-time figure; the full 80%-myth historiography; "self-reported" caveat |
| `09_coding_agents_daily_use.md` / `17_stackoverflow_debugging.md` | SO 2023–2025 trust series (33%/46%/3%; 66% "almost right"; 45% debugging); DORA 2024 (39%/24%); the debugging-time lineage (14% measured; 35–50% CACM; 50% = vendor myth); DORA-2025 "30%" = unverified |
| `15_forecasting_practice.md` | M5: 7.5% of 5,507 teams beat ES_bu (415 teams); 92.5% failed |
| `12_mlops_pain_surveys.md` | 87% (no study), 85% (misquoted forecast), 95% MIT (narrower), Gartner 48%/n=644/8-month, 451 Research 46% |
| `18_expert_agents_daily_workflow.md` | Klarna reversal arc; Brex unlabeled "99.7%"; Microsoft WTI 2026 "evaluation infrastructure"; dbt evals |
| `99_SYNTHESIS.md` §4 | The claim-trace table this page implements |
| `99_CONSENSUS_SLATE.md` | The honest-numbers discipline; the GTM track that commissioned this page |
| `expert-reviews/implementation/IMPL_MLEVAL_report.md`, `expert-reviews/implementation/R7_IMPLEMENTATION_REVIEW.md`, `expert-reviews/implementation/R8_IMPLEMENTATION_REVIEW.md`, `expert-reviews/implementation/R9_IMPLEMENTATION_REVIEW.md` | 56→57→58 gate recount (TS_GATE_10, Wave 1); the 9→18-type corpus extension to all 7 harnesses (Wave 2); the 1,492-test merged-suite run; the "nothing to fix" gate-claim audit |
| `benchmark/ablation_report.md`, `benchmark/README.md`, `benchmark/real_data/REAL_DATA_VALIDATION.md` | Ablation numbers + published limitations; 213/28 dataset suites |

The security counterpart of this page — attack classes, shipped defenses, and what we do *not*
claim — is [`docs/THREAT_MODEL.md`](./THREAT_MODEL.md).
