# L08 - Accounting, audit, corporate finance (2015-2026)
Collected: 2026-11-26 · Agent: L08-accounting-audit · Sources opened (full page read via WebFetch): 11 · Search-result-only sources (summary, page not opened): ~15 · Searches run: 14 (a further 4 were refused: the session web-search budget ran out)

Not done because of the budget cut-off: Reddit/forum threads (arctic-shift was rate limited, HN returned nothing relevant), materiality-ladder studies, SoD false-positive evidence, QuickBooks/NetSuite/multi-currency/cutoff sources. These are listed under "Not found". PDFs (PCAOB spotlights, Audit Analytics, arXiv full text) could not be parsed by WebFetch, so those items rest on search summaries and are marked partial.

## Top takeaways (ranked by impact on our project)
1. **Benford needs a population-size floor and a "should this conform at all" precheck, not just a MAD cutoff.** Practitioner guidance (Nigrini in J. of Accountancy, 2022): do not run on under 5,000 records; ISACA says 1,000+; Nigrini's fixed MAD bands are criticised as too lenient in small n and too strict in large n. Gate: `n_min`, first-two-digit test as default, spike list instead of a single verdict.
2. **System-generated, recurring, capped or threshold-driven populations legitimately fail Benford.** The 50/10/multiples-of-10 spikes, approval-limit digit "4" clusters, petty-cash caps and assigned numbers (invoice IDs) are known false-positive sources. We need a "conformity-expected?" applicability gate and a field-type guard (do not test IDs, dates, FX rates, account numbers).
3. **The dominant real-world audit failure is unproven data: completeness and accuracy of the journal-entry population / IPC.** PCAOB: about 17% of inspected audits (2021 and 2022 cycles) had IPC/data deficiencies; PCAOB Jan 2025 JE "Audit Focus" lists "did not test completeness of the JE population" among common deficiencies. Our harness should make "TB reconciliation / population completeness" a first-class gate (debits = credits is necessary but is not completeness).
4. **ERP extracts break silently** (SAP BKPF/BSEG/ACDOCA): 2-field join keys multiply rows, unsigned DMBTR sums to turnover, multi-ledger ACDOCA double counts. Gates must check sign convention, ledger filter, and header/line reconciliation, not only "debits equal credits".
5. **Rule-based JE tests are cheap but noisy and context-dependent; combine criteria and rank.** In a synthetic 8-test benchmark, only the "just below approval limit" test produced false positives (7 of 25). Practitioners recommend scoring/combining (round + weekend + preparer), not single flags. Weekend/off-hours is entity-dependent.
6. **A 2026 academic critique says hit-rate metrics hide blind spots**: detectors concentrated at least 95.8 of their top-100 hits in a single anomaly type. If we ship anomaly scoring, report type coverage, not only precision.
7. **Duplicate-payment detection is a progressive-match problem (exact, relaxed, fuzzy); recurring and partial billings drive false positives.** Vendor figures put duplicates at about 0.05%-0.5% of disbursements (blog-grade evidence), a base rate our gate can state so an agent does not over-claim.
8. **SoD is the second most common adverse-ICFR issue (57.8% of adverse management reports, FY2022, Audit Analytics)** but it is an access/role problem needing user-role data, not something a plain transaction table reveals. Only "self-approved" style checks (creator == approver) are feasible from table data.
9. **ISA 240 (Revised, July 2025) requires JE testing but automated tools are only permitted ("may")**; the "must test 100%" claim in commentary is not in the standard text as far as the search summary shows. Our docs should not claim regulation requires full-population analytics.
10. **GenAI in audit: regulators emphasise human supervision, output reliability and data governance; the documented Big Four hallucination incidents are consulting/thought-leadership reports, not audit work.** Do not cite them as audit-tool errors.

## Findings

### F1 - Benford on journal entries: use first-two digits, minimum about 5,000 records, spike analysis
- Year / type: 2022, practitioner article (Nigrini-style methods)
- Source: "Using Benford's Law to reveal journal entry irregularities", Journal of Accountancy, https://www.journalofaccountancy.com/issues/2022/sep/using-benfords-law-reveal-journal-entry-irregularities/   Verified: yes (opened)
- Evidence: First-digit test is blunt; first-two-digit preferred. Do not use on fewer than 5,000 records (false-positive spikes). Spikes ranked by Z-statistic; focus on about the 4 largest. Runs test: about 43 expected runs; 35 or fewer indicates ridges/valleys. HealthSouth simulation (493,621 JEs from 29 entities, fictitious entries of $2,000-$4,999 added at 10% of the population per round) drove runs from 37 to 19, then 11. Case: 189,470 invoices; spikes at exactly $50 (6,022 refunded deposits) and repeated $1,153.35 / $988.35 vendor invoices; none was fraud.
- Pain point / failure mode: Spikes are mostly benign business patterns (refunds, batch invoicing, estimates/accruals at round values). "Whack-a-mole" if you delete spike transactions and rerun.
- Implication for our harness: New gate `benford_min_n` (about 5,000 for 2-digit) and output a ranked spike table with exact repeated amounts. Drop pass/fail wording: it is an indicator. Add "do not rerun after removing spikes" to the report contract.

### F2 - Benford: with 10+ spikes the data probably should not conform
- Year / type: 2022, practitioner article
- Source: same JoA article   Verified: yes
- Evidence: With 10 or more spikes, first check whether the wrong field was analysed (account numbers, FX rates, dates) or recurring transactions (depreciation, per diems) dominate. System-generated entries generally do not conform; manual entries suit the test. Top-side entries should be tested 100%, not Benford-tested.
- Pain point / failure mode: Applying Benford to the whole GL mixes populations.
- Implication for our harness: Stratify by source (manual vs system); warn/refuse on ID/date/rate columns and recurring amounts. Add "top-side/manual JE 100% review" as a separate recommended angle.

### F3 - Known structural false positives: thresholds, caps, assigned numbers, tiny frauds
- Year / type: practitioner blog (CPA firm)
- Source: Thompson Greenspon, "How auditors use Benford's Law to assess transactions", https://www.tgccpa.com/how-auditors-use-benfords-law-to-assess-transactions/   Verified: yes (opened)
- Evidence: A second-signature rule at $5,000 can cause excess leading "4"; a $50 petty-cash cap removes numbers; human-assigned numbers (invoice IDs) do not follow Benford; a clerk falsifying one or two entries is unlikely to be detected.
- Pain point / failure mode: False positives from policy limits; false negatives when the fraud is a handful of entries.
- Implication for our harness: Detect clusters just under round policy limits before attributing a deviation to fraud ("likely threshold artefact near X"). Soften any claim that Benford "detects fraud".

### F4 - MAD fixed thresholds misbehave with sample size; chi-square has excess power
- Year / type: papers (search-summary only)
- Source: Cerqueti & Lupi, "Severe Testing of Benford's Law", https://arxiv.org/pdf/2202.05237 ; Barney & Schulzke 2016, "Moderating 'Cry Wolf' Events with Excess MAD" (ResearchGate listing) ; ISACA 2011 https://www.isaca.org/resources/isaca-journal/past-issues/2011/understanding-and-applying-benfords-law ; Equivalent Contamination Proportion https://arxiv.org/pdf/2506.09915   Verified: partial (PDFs unreadable; from search summaries)
- Evidence (per summaries): Nigrini first-digit MAD bands: under 0.006 close, 0.006-0.012 acceptable, 0.012-0.015 marginal, above 0.015 non-conformity. Cerqueti & Lupi: fixed cutoffs reject too often for small n and are too conservative for large n. Barney & Schulzke propose Excess MAD to limit small-sample false positives. ISACA simulation: for conforming data, n=1,000 was too small for the first-two-digit MAD critical value 0.0022 at 5% false positive; the first n under 5% was 1,700.
- Pain point / failure mode: A fixed MAD band gives false precision.
- Implication for our harness: Report MAD with an n-dependent critical value (simulation or Excess MAD), not a lone band. Check how our Benford stat labels conformity at small n.

### F5 - First-digit and first-two-digit tests can disagree
- Year / type: thesis (search summary)
- Source: University of Pretoria thesis on Benford usefulness, https://repository.up.ac.za/bitstreams/514691d0-f44d-41a5-be6b-b3215aa4171b/download   Verified: UNVERIFIED beyond search summary
- Evidence: Cases where first-digit conforms while first-two-digit does not; accounting fraud cannot be detected by first-digit analysis alone.
- Pain point / failure mode: A passing first-digit result gives false comfort.
- Implication for our harness: Always compute first-digit AND first-two; surface disagreement.

### F6 - Non-conformity of JE data is common (29 of 29 entities)
- Year / type: academic (search summary)
- Source: SMU paper "Data mining journal entries for fraud detection" (replicates Debreceny & Gray 2010), https://ink.library.smu.edu.sg/cgi/viewcontent.cgi?article=2542&context=soa_research   Verified: partial (page text unreadable)
- Evidence: In a related study of 29 entities, the first-digit distribution of journal amounts differed from Benford in all 29.
- Pain point / failure mode: Base rate of "non-conforming" near 100% for raw JE data at large n under chi-square.
- Implication for our harness: Chi-square p-values on large JE populations are uninformative; keep MAD/effect size. Soften the README if it uses p<0.05 as a flag.

### F7 - PCAOB: JE testing deficiencies remain high in smaller-issuer audits
- Year / type: regulator (Jan 2025)
- Source: PCAOB "Audit Focus: Journal Entries", https://pcaobus.org/resources/staff-publications/audit-focus/audit-focus-journal-entries (timed out) ; coverage https://www.cpapracticeadvisor.com/2025/01/21/pcaob-puts-spotlight-on-journal-entries-in-latest-audit-focus/154916/   Verified: yes via the CPA Practice Advisor page (opened)
- Evidence: Staff "continues to identify a large number of deficiencies" in JE examination. Common ones: not testing any entries that met the auditor's own fraud criteria (or only some), and not testing completeness of the JE population; also not understanding JE controls and not identifying/selecting entries. No percentages given.
- Pain point / failure mode: Auditors do not prove population completeness and drop entries that meet their own criteria.
- Implication for our harness: Report contract: any JE-exception summary must state population-completeness evidence and how many criteria-hitting entries were examined. New gate: "JE population reconciles to TB".

### F8 - PCAOB 2024 inspection numbers
- Year / type: regulator (Mar 2025; search and law-firm summaries)
- Source: PCAOB "Staff Update on 2024 Inspection Activities", https://pcaobus.org/documents/staff-update-2024-inspection-activities-spotlight.pdf ; King & Spalding https://www.kslaw.com/blog-posts/pcaob-issues-spotlight-on-2024-inspection-activities   Verified: partial
- Evidence: Part I.A deficiency rate for Big Four 26% (2023) to 20% (2024); annually inspected non-affiliated firms 53% to 52%. JE testing is a named section. Top ICFR issues: testing controls with a review element; identifying and selecting controls to test. Top areas: revenue, inventory, business combinations, investment securities.
- Pain point / failure mode: Revenue and review-based controls are the hot zones.
- Implication for our harness: Weight revenue-related gates (cutoff, revenue-debit/cash-credit JE) in the accounting playbook.

### F9 - PCAOB April 2024 spotlight on data and reports (IPC): about 17% of audits
- Year / type: regulator
- Source: PCAOB "Inspection Observations Related to Auditor Use of Data and Reports"; summaries https://rsmus.com/insights/financial-reporting/pcaob-staff-spotlight-on-auditor-use-of-data-and-reports.html (opened) and Deloitte DART (not readable)   Verified: partial-yes
- Evidence: Deficiencies in about 17% of inspected audits in both the 2021 and 2022 cycles where auditors did not sufficiently test accuracy/completeness of company-produced information. RSM lists: C&A of IPC; data used by control owners; data used for analytical-procedure expectations; service-org information; supplemental information; specialist reports.
- Pain point / failure mode: Reports/extracts used as evidence without proving completeness and accuracy (AS 1105).
- Implication for our harness: Add an "extract provenance" block: row count, control totals vs source, report parameters, extraction date. Missing now (we check only the table).

### F10 - IPE testing frustration: nine recurring auditor questions
- Year / type: practitioner blog
- Source: Optro, "Reducing Frustration From Increased IPE Testing", https://optro.ai/blog/reducing-frustration-from-increased-ipe-testing   Verified: yes (opened)
- Evidence: Auditors ask: data source, system-generated vs manual, completeness proof, accuracy proof, protection against post-generation manipulation, closer data source, report logic/parameters, scope, controls over the system. If IPE completeness/accuracy cannot be shown the control likely fails, causing lookbacks and substantive testing. No numbers.
- Pain point / failure mode: Provenance not documented.
- Implication for our harness: The nine questions are a ready-made provenance checklist for the input contract.

### F11 - SAP extraction pitfalls (BKPF/BSEG/ACDOCA)
- Year / type: practitioner blog (single vendor)
- Source: gravam.com, "BKPF BSEG Join: Keys, S/4HANA Changes and ACDOCA", https://gravam.com/blog/02-bkpf-bseg-join   Verified: yes (opened)
- Evidence: BELNR repeats across company codes/years so a 2-field join "silently multiplies rows"; DMBTR/WRBTR are unsigned, summing gives turnover (need SHKZG); ACDOCA amounts are signed; without an RLDNR filter parallel ledgers double count; DOCLN is not BUZEI; noted items live only in BSEG; BSEG is a cluster table whose implicit ordering is lost after HANA decluster.
- Pain point / failure mode: Silent over/under-counting before any analytics.
- Implication for our harness: New gates: (a) key uniqueness of (company, year, doc, line); (b) sign-convention detector (all-positive amounts plus D/C indicator); (c) multi-ledger duplicate detection; (d) per-document balance. A balance gate summing unsigned amounts will pass or fail wrongly.

### F12 - Completeness test in practice = reconcile to TB
- Year / type: vendor documentation (search summary)
- Source: SAP help, "Reconcile Documents and Balances Before the Data Transfer", https://help.sap.com/docs/SAP_S4HANA_ON-PREMISE/651d8af3ea974ad1a4d74449122c620e/4f0ffc575891bc12e10000000a4450e5.html   Verified: UNVERIFIED (not opened)
- Evidence: Line items summed by account should equal TB movement for the period; Universal Journal entries must net to zero; check duplicate ACDOCA entries.
- Pain point / failure mode: Extract completeness assumed.
- Implication for our harness: Support an optional second input (TB/account balances); gate "sum of lines per account per period = TB movement".

### F13 - Combined JE criteria; synthetic 8-rule benchmark
- Year / type: GitHub demo (synthetic, small)
- Source: https://github.com/mmanzanares7/gl-journal-entry-analytics   Verified: yes (opened)
- Evidence: 8 tests plus Benford on a synthetic GL: exact duplicates 12/12, near-duplicates 6/6, round-dollar manual 25/25, weekend/holiday 15/15, self-approved 8/8, post-close 10/10, revenue-debit/cash-credit 7/7; "just below $10,000 approval limit" flagged 25 with 7 false positives (legit entries in $9,500-$9,999.99). Whole-population Benford conforms (MAD 0.0041) but by-preparer slicing isolates one user. Author notes real recall would be lower.
- Pain point / failure mode: Planted-anomaly benchmarks overstate recall; amount-near-limit is the noisy rule.
- Implication for our harness: Do not rely on planted synthetic data for our own validation; add by-preparer Benford slicing; make preparer identity a strongly recommended column.

### F14 - Weekend/off-hours is entity-dependent
- Year / type: preprint (search summary)
- Source: Research Square, "Human-AI collaboration in professional judgment: LLM-assisted journal entry testing in financial audit", https://www.researchsquare.com/article/rs-11486222/v1   Verified: UNVERIFIED (page text empty on fetch)
- Evidence: Reported via search summary: a weekend posting may be suspicious in one entity and routine in another.
- Pain point / failure mode: Absolute off-hours rules mis-fire in 24/7 or weekend-close entities.
- Implication for our harness: Off-hours gate should be relative to the entity's own baseline and apply to manual entries; add holiday calendar awareness.

### F15 - Practitioner criteria lists for JE selection (standard but unmeasured)
- Year / type: practitioner (2007 JoA; Canadian FRAS "Audit Insights" part 3)
- Source: https://journalofaccountancy.com/content/jofa-home/issues/2007/jul/ariskbasedapproachtojournalentrytesting.html ; https://www.frascanada.ca/-/media/frascanada/cas/documents/testing-journal-entries-part-3.pdf   Verified: partial (search summaries)
- Evidence: Criteria include weekend/holiday posting, round multiples of 10,000/100,000/1,000,000, large round entries, amounts just under thresholds. The search found no empirical study giving predictive power for round-number or weekend flags; Debreceny & Gray 2010 is cited as the study using digital analysis on real JE data.
- Pain point / failure mode: Gates rest on convention, not measured precision.
- Implication for our harness: Document gates as "audit-standard risk indicators (no published precision)". Do not attach precision/recall claims.

### F16 - ML JE anomaly detection: type-aware evaluation exposes blind spots
- Year / type: paper (2026)
- Source: "Machine learning for journal entry testing: a type-aware evaluation of anomaly detectors under a review budget", https://arxiv.org/abs/2610.06133   Verified: yes (abstract opened)
- Evidence: Nine unsupervised detectors on four real client ledgers (with injected typed anomalies) plus one public synthetic ledger. PCA/autoencoder/VAE each placed about 98 anomalies in the top 100, but at least 95.8 belonged to one type; metric choice changed the top detector on 3 of 4 ledgers; frequency encoding left unseen contra accounts largely undetected; feedback raised hits per 100 reviews from 40.0 to 68.3 but type coverage only from 2.7 to 3.0.
- Pain point / failure mode: High precision@k hides narrow coverage; anomalies are injected.
- Implication for our harness: If we add anomaly scoring, show per-type counts and uncovered types; treat single AUC as misleading.

### F17 - LLMs for double-entry fraud detection: claimed better than rule-based JETs, thin evidence
- Year / type: paper (Dec 2025)
- Source: AuditCopilot, https://arxiv.org/abs/2512.02726   Verified: partial (abstract only; no metrics visible)
- Evidence: Zero-shot LLMs outperform rule-based JETs and classical ML on synthetic and anonymised real ledgers; JETs described as producing many false positives; smaller models (Llama-3.1-8B, Gemma-2B) are weaker.
- Pain point / failure mode: No precision numbers visible; synthetic-data dependence.
- Implication for our harness: Keep deterministic gates as the contract; let an LLM only explain.

### F18 - PCAOB GenAI outreach: mainly admin and research use; supervision stressed
- Year / type: regulator (July 2024)
- Source: https://pcaobus.org/documents/generative-ai-spotlight.pdf (unreadable); release https://pcaobus.org/news-events/news-releases/news-release-detail/pcaob-staff-shares-observations-from-outreach-on-use-of-generative-artificial-intelligence-in-audits-and-financial-reporting   Verified: partial (search summary)
- Evidence: Outreach covered firms auditing over 100 issuers; use mainly administrative/research; concerns: data privacy, output reliability and consistency, governance; human review required. No separate 2025 staff GenAI spotlight turned up.
- Pain point / failure mode: Output reliability.
- Implication for our harness: Position `/verify` as the verification layer for agent output.

### F19 - Big Four hallucination incidents are consulting reports, not audit work
- Year / type: news
- Source: https://theprint.in/feature/pwc-big-four-ai-hallucination-kpmg-ey-deloitte/3002405/ ; https://www.accountingtoday.com/opinion/the-290-000-proof-that-ai-cannot-audit-itself   Verified: partial (search summaries)
- Evidence: KPMG agentic-AI report: 5 of 45 citations real; Deloitte partial refund to the Australian government over fabricated references (the Accounting Today headline says $290,000); EY pulled a report where over half of 27 citations did not exist; UK FRC (June 2025) said Big Four audit teams lacked AI performance indicators.
- Pain point / failure mode: Fabricated citations; the tool's account of "what supports the number" is not caught by testing transactions.
- Implication for our harness: The `/verify` contract (every number traceable) hits this pain point; do not present these as audit-pilot errors.

### F20 - ISA 240 (Revised): JE testing required; tools optional
- Year / type: standard (July 2025)
- Source: IAASB final pronouncement https://ifacweb.blob.core.windows.net/publicfiles/2025-07/IAASB-ISA-240-Revised-Fraud.pdf and Basis for Conclusions   Verified: partial (search summary; PDF unreadable)
- Evidence: Para 48 requires JE appropriateness testing; automated tools only "may" be considered (population completeness, selection, anomaly detection); IAASB found some ED technology material too abstract; cross-reference to ISA 500 (Revised). One secondary source gives effective date 15 Dec 2026 (unchecked).
- Pain point / failure mode: Commentary overstates the tool requirement.
- Implication for our harness: Cite "may" accurately; JE population completeness appears as a tool use case.

### F21 - SOX: SoD and accounting personnel are the top two adverse ICFR issues
- Year / type: market data
- Source: Audit Analytics, "SOX 404 Disclosures: A 19-Year Review" (Aug 2023), https://www.auditanalytics.com/doc/SOX_404_Disclosures_A_Nineteen-Year_Review.pdf   Verified: partial (search summary; PDF unreadable)
- Evidence: FY2022 adverse management reports: accounting personnel 67.6%; segregation of duties 57.8% (1,006 cases); same pair top for five prior years, tied to smaller companies. KPMG 2024 (citing Ideagen Audit Analytics): IT issues first became top in adverse auditor opinions; links to dev/production access segregation. KPMG 2025 via a SOX guide is secondhand and UNVERIFIED (weak review controls, JE review, documentation).
- Pain point / failure mode: SoD is an access-matrix problem; transaction tables cannot prove it.
- Implication for our harness: Limit the SoD gate to what data allows (creator == approver, same user entering and posting, vendor-master edit plus payment by one user). State that role-level SoD needs user-role data; never claim SoD compliance.

### F22 - Duplicate-payment base rates and match design (vendor-grade)
- Year / type: vendor blogs plus one city audit
- Source: Stampli https://www.stampli.com/resources/duplicate-anomaly-detection-analytics/ (opened); Peakflo/Finofo/Transparent Global (search summaries); Long Beach city auditor 2010 https://cityauditorlauradoud.com/wp-content/uploads/2016/01/Duplicate-Payments-Analysis-Report.pdf (not opened)   Verified: partial
- Evidence: Duplicates "a few hundredths of a percent up to roughly half a percent of disbursements" (Stampli). Other posts: 0.05%-0.5% with controls, 0.1%-1.5% without; Long Beach benchmark 0.1% vs its own about 0.005%; Finofo: expect 30-50% false positives in a historical scan. Match ladder: exact (vendor+invoice#+amount), relaxed (vendor+amount in a date window), fuzzy (names, transposed digits, 1-cent difference, split lines). False-positive sources: recurring invoices, partial billings, look-alike invoices, legitimately round-number vendors, alert fatigue.
- Pain point / failure mode: Loosest pass is dominated by recurring billings.
- Implication for our harness: Tiered duplicate gate with severity per tier; suppress recurring series (same vendor/amount at regular intervals); state the base rate (<1%) so a flood of "duplicates" is not reported as fraud.

### F23 - Three-way-match exception rates (vendor-grade)
- Year / type: vendor blogs (search summary)
- Source: Precoro https://precoro.com/blog/accounts-payable-internal-controls-guide ; cleoai.tech   Verified: UNVERIFIED (not opened)
- Evidence: Claim: 5-15% of invoices fail first-pass three-way match in mid-size firms; well-run AP gets 90-95% first-pass; each exception costs $10-$50.
- Pain point / failure mode: Normal exception volume mistaken for anomalies.
- Implication for our harness: A 5-10% exception rate is plausibly normal; do not flag it. Low confidence; do not cite as fact.

### F24 - MindBridge complaints: score opacity, data setup friction, payroll false positives
- Year / type: product review (2026)
- Source: Internal Audit Guide, "MindBridge Review", https://internalauditguide.com/2026/09/mindbridge-review/   Verified: yes (opened; secondary review aggregating G2/TrustRadius)
- Evidence: G2 4.4/5 (62 reviews); TrustRadius 9.2/10 (5 reviews). Complaints: steep learning curve; re-uploading and reformatting data for customized ERPs; slow setup incl. account-code mapping; hard to see how risk scores are computed; occasional false positives (routine payroll); limited export. Vendr median contract about $42k/yr (range $21.9k-$49k, rough). No SOX module; "more than 40" vs 28 control points inconsistency.
- Pain point / failure mode: Opaque scores and mapping friction, not missing algorithms.
- Implication for our harness: Differentiate on explainable, machine-checkable per-gate reasons and automatic column/account mapping. Payroll is a benign hot spot for round/recurring flags.

### F25 - MindBridge FAQ: "1,000 false positives" answered by ranking
- Year / type: vendor
- Source: https://www.mindbridge.ai/frequently-asked-questions/   Verified: partial (search summary)
- Evidence: Vendor says every transaction is scored against the full population and ranked rather than just flagged; round-dollar amounts are a factor because exact round numbers are statistically unusual.
- Pain point / failure mode: Flag lists without ranking.
- Implication for our harness: Ranking by combined risk factors is market norm; single-flag lists are the weak baseline.

### F26 - Exceptions need a review budget; a list of exceptions is not a conclusion
- Year / type: synthesis of F3, F7, F13, F16
- Verified: n/a (inference)
- Evidence: Absence of flags is not evidence of no fraud at small n (F3); auditors are criticised for not examining entries meeting their own criteria (F7).
- Implication for our harness: Report "N flagged of M, review capacity, top-k by risk, remainder unexamined" and block statements like "no fraud found".

## Contradictions & caveats
- **Benford size floor disagrees**: ISACA says 1,000+; the ISACA simulation needed 1,700 for 2-digit at 5% false positive; Nigrini/JoA says under 5,000 is unsafe. Use the stricter for 2-digit and note the range.
- **Fixed MAD bands (0.006/0.012/0.015) vs critique** (Cerqueti & Lupi; Barney & Schulzke): bands are first-digit and n-insensitive. The 0.0022 value is a first-two-digit critical value from an ISACA simulation, not a Nigrini band; do not mix.
- **LLM beats JETs (AuditCopilot) vs type-aware critique (2610.06133)**: headline accuracy rests on synthetic/injected anomalies; no independent replication found.
- **"100% JE testing required" in commentary vs ISA 240 "may"**. A Houseblend summary attributing a 2025 PCAOB board-member speech is third-party and unverified.
- Duplicate-payment and three-way-match figures come from vendors selling recovery or AP automation (incentive to overstate).
- Planted-anomaly demos (F13) report 100% recall; the author himself says real recall is lower.
- I could not read the README, so I cannot say which README claims this contradicts; candidates to check: any Benford "pass/fail" by chi-square p-value, any fixed MAD band without n, and any SoD compliance language.

## Gaps vs our project
Needed by auditors but apparently not in a Benford/SoD/dup/round harness:
1. Population completeness and extract provenance (TB reconciliation, control totals, report parameters) - PCAOB top JE/data finding (F7, F9, F10, F12).
2. ERP-specific sanity: sign convention, ledger duplicates, key uniqueness, header/line fan-out (F11).
3. Preparer/approver/source (manual vs system) columns; Benford and round/weekend tests mean little without them (F2, F13).
4. Relative (entity-baseline) off-hours/round rules (F14).
5. Risk-ranked combination and review-budget reporting with per-type coverage (F16, F25).
6. n-dependent Benford critical values and applicability precheck (F1-F4).
7. Explainability of every flag (MindBridge's top complaint) (F24).
Things nobody asked for, per these sources: chi-square p-value flags on large JE populations (F6); role-level SoD claims from a flat table. Materiality ladder: no source gathered, so neither validated nor contradicted.

## Not found / could not verify
- Reddit/auditor forum threads (r/Accounting, r/auditing): arctic-shift returned "Too many requests"; HN had no relevant audit-analytics threads. No practitioner voice with scores collected.
- Materiality benchmarks/ladder (AS 2105, ISA 320, performance-materiality %, clearly-trivial) studies: search budget exhausted, not researched.
- SoD false-positive rates from SAP GRC / role-conflict tools: not researched.
- QuickBooks / NetSuite / Oracle export problems, multi-currency, period cutoff, posting vs entry date, audit-trail edit/delete: not researched.
- AICPA audit data analytics guide; Caseware IDEA / ACL-Galvanize-Diligent / Alteryx / Power BI complaints: not researched.
- Big Four audit-specific GenAI pilot error data (Clara, Zora, EY.ai): none found; incidents found are consulting reports (F19).
- PCAOB PDFs (GenAI spotlight, 2024 inspection spotlight, data-and-reports spotlight), Audit Analytics 19-year review, IAASB ISA 240, arXiv 2202.05237 / 2506.09915: WebFetch could not extract PDF text; claims rely on search-result summaries. The PCAOB "Audit Focus: Journal Entries" page timed out; JE findings verified via CPA Practice Advisor.
- Debreceny & Gray (2010) not opened; the SMU replication page was unreadable. No empirical precision for round-number/weekend criteria found.
- Peakflo/Finofo/Precoro numbers are not primary studies.
