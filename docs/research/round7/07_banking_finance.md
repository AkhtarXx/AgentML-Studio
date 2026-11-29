# Banking, credit risk, fraud/AML regulation and technical literature, 2015-2026
Collected: 2026-11-26 · Agent: L07-banking · Sources opened: 4 read in full or in part (SR 26-2 Fed page, Venable Reg B note, du Pisanie et al. arXiv 2303.01227 full text, Watkins & Chen FAccT'24 full text); ~25 further sources seen ONLY as WebSearch result summaries (marked Verified: partial) · Searches run: 19 WebSearch + 3 fetch + 2 failed/aborted HN/Reddit probes. The WebSearch budget ran out before the proxy-discrimination, AML-primary-source and practitioner-forum searches, so those areas are thin (see "Not found").

## Top takeaways (ranked by impact on our project)
1. **SR 11-7 no longer exists as the operative guidance.** On 2026-04-17 the Fed, OCC and FDIC issued SR 26-2 / OCC Bulletin 2026-13 / FDIC FIL-15-2026, superseding SR 11-7 (and the 2021 BSA/AML model statement SR 21-8). Any README or playbook text saying "SR 11-7 requires..." is stale. Primary page (Fed) confirmed; the detailed content (model definition, validation, generative-AI exclusion) is only from secondary commentary.
2. **CFPB Circular 2022-03 and 2023-03 (adverse-action reasons for complex algorithms) were withdrawn 2025-05-12** (90 FR 20084), but Reg B 12 CFR 1002.9 and the specific-reasons duty remain. The April 2026 Reg B final rule (effective 2026-07-21) reportedly leaves 1002.9 untouched. Cite the regulation, not the circulars.
3. **The CFPB Reg B final rule (2026-04-22, effective 2026-07-21) removes the "effects test"; ECOA disparate-impact liability is disclaimed federally.** Disparate impact survives under the Fair Housing Act (mortgage), state law and possible private suits; intentional proxy use is still disparate treatment. A "four-fifths AIR" gate is therefore a *screening heuristic*, never a legal finding, and should be labeled so.
4. **Four-fifths rule is employment-law (EEOC UGESP 29 CFR 1607.4D), not a lending standard.** FAccT 2024 (Watkins & Chen) says lending regulations do not mention it in disparate-impact findings. Keep AIR as a flag, add significance and sample-size context.
5. **PSI 0.1/0.25 is folklore with a traceable source**: Lewis (1994) book, repeated by Siddiqi. Peer-reviewed critiques show critical values depend on sample size and bin count; no Type I/II error basis. Keep as a conventional triage band with explicit "convention" labeling and add a sample-size-aware chi-square check.
6. **IV bands 0.02/0.1/0.3 are Siddiqi; the "> 0.5 suspicious" cutoff is NOT in the paper that reproduces Siddiqi's list** (du Pisanie et al. list stops at "0.3 or more = strong"). The 0.5 "too good to be true" is widespread in SAS/blog usage but I found no primary derivation. Use as leakage-trigger heuristic, not as a cited standard.
7. **"95% of AML alerts are false positives" has no traceable primary source**; vendors attribute it variously to PwC, GIR 2020, Gartner 2025, Lannoo & Parlour (CEPS 2021). Do not state it as fact; if used, say "commonly cited 90-98%, provenance unclear".
8. **PaySim is a leakage trap**: simulator writes fraud as full-balance drain, so `amount == oldbalanceOrg` / `newbalanceOrig == 0` encode the label. Reported ablation: AUC-PR 0.9997 -> 0.386 after removing balance features (single GitHub audit, UNVERIFIED as a general result). Strong candidate for a built-in leakage detector.
9. **EU AI Act: credit scoring of natural persons stays Annex III high-risk, but obligations moved from 2026-08-02 to 2027-12-02** via the Digital Omnibus (Reg. (EU) 2026/1744, per law-firm summaries; Official Journal text not opened). Update any "applies Aug 2026" claim.
10. **Reject inference does not reliably help** (Ehrhardt et al., J. Applied Stat. 2021; 2026 arXiv "Illusion of Improvement"): a harness should flag "accepted-only population / selection bias" rather than offer a fix.

## Findings

### F1 — SR 11-7 superseded by SR 26-2 (April 17, 2026)
- Year / type: 2026, regulator
- Source: Federal Reserve SR 26-2 page, https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm   Verified: yes (page); partial (content)
- Evidence: Letter dated 2026-04-17 supersedes SR 11-7 (2011) and SR 21-8 (2021 BSA/AML). Risk-based approach "tailored to a banking organization's model risk profile and the size and complexity of its operations." Most relevant to >$30B Fed-regulated firms. Secondary sources (rocketdocs, risktemplate, botminds, vendor blogs; not opened) say OCC Bulletin 2026-13 also rescinds OCC 2011-12, 1997-24 (credit scoring models), 2021-19 and the Comptroller's Handbook MRM booklet; that the guidance narrows the model definition and keeps ML in scope but places generative/agentic AI out of scope pending an RFI. These secondary claims are UNVERIFIED against the attached PDF (SR2602a1.pdf), which I did not open.
- Pain point / failure mode: Documentation and agent output citing SR 11-7 as current; banks/validators re-baselining their inventories.
- Implication: Doc claim to fix. Reference "SR 26-2 (superseding SR 11-7)" and keep the three artifacts (inventory/tiering, independent validation, ongoing monitoring) as principles that persisted. Do not assert details of the new model definition until PDF is read.

### F2 — CFPB Circulars 2022-03 and 2023-03 withdrawn; the legal duty remains
- Year / type: 2022 / 2025, regulator
- Source: CFPB circular page https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms/ (fetch failed: socket hang up); Federal Register withdrawal notice https://www.federalregister.gov/documents/2025/05/12/2025-08286/interpretive-rules-policy-statements-and-advisory-opinions-withdrawal   Verified: partial (search summaries only)
- Evidence: Circular 2022-03 (May 26, 2022; 87 FR 35864) held that ECOA/Reg B adverse-action notices must state specific principal reasons whatever the model; "the model decided" or a failing score is not enough; reasons must relate to factors actually scored. It did not ban black-box models. On 2025-05-12 the CFPB withdrew 67 guidance documents (90 FR 20084) including 2022-03 and 2023-03; the Bureau said they should not be relied on while review continues; Reg B itself was not withdrawn.
- Pain point / failure mode: Teams cite the circular as binding; teams equate "withdrawn" with "no explanation duty". Both wrong.
- Implication: Gate wording: "adverse-action reasons derivable from scored features (Reg B 1002.9)". No "per CFPB 2022-03" citation without the withdrawal caveat. A reason-code-extractability finding (monotonic features, stable attribution) remains a sensible validator check.

### F3 — Reg B final rule removes effects test (effective 2026-07-21)
- Year / type: 2026, regulator
- Source: Venable, https://www.venable.com/insights/publications/2026/05/cfpb-makes-significant-changes-to-regulation-b   Verified: yes (read); plus KPMG, Cooley, GT, Norton Rose headings seen in search only
- Evidence: Published 2026-04-22, effective 2026-07-21; rule states ECOA does not provide for disparate-impact liability and replaces "effects test" language. FHA disparate impact (mortgage) and some state laws still apply. Disparate-treatment liability remains, including facially neutral criteria used as proxies. Author expects litigation (APA procedural objections cited by commenters; private right of action may test the question). Another search summary says the 1002.9 adverse-action provisions were not amended (not confirmed in the Venable text).
- Pain point / failure mode: A US bank harness that treats "AIR < 0.8 = violation" is now both legally wrong and politically outdated; but EU/UK/state regimes and FHA still care about outcome disparities.
- Implication: Rename the fairness gate to "outcome-disparity screen"; add jurisdiction field (US-ECOA, US-FHA, state, EU). Keep intentional-proxy check (feature that predicts a protected attribute) as the more durable gate.

### F4 — Four-fifths rule is not the disparate-impact test
- Year / type: 2024, paper (FAccT '24)
- Source: Watkins & Chen, "The four-fifths rule is not disparate impact," https://facctconference.org/static/papers24/facct24-53.pdf   Verified: yes (full text read, partially)
- Evidence: Argues the 4/5 rule is one small element of disparate-impact law, abstracted by ML-fairness toolkits into a "disparate impact metric" that adds a false deontic weight. States that fair-lending regulations do not mention the 4/5 rule in disparate-impact findings (their ref [13]). Notes regulators ask whether a less discriminatory alternative exists. Origin per UGESP 29 CFR 1607.4(D) (from search summary, not verified in the full text I read).
- Pain point: Toolkits (AIF360 etc.) ship "disparate impact ratio >= 0.8" as pass/fail.
- Implication: Doc claim to soften: "AIR < 0.8 is an employment-law screening convention, not a lending legal threshold". Add (a) significance test or CI on the ratio, (b) minimum group n, (c) a "less-discriminatory-alternative" prompt. Our Fisher DIR already covers (a) partly; make Fisher p the gate and AIR the descriptor.

### F5 — PSI thresholds originate in Lewis (1994); statistically ungrounded
- Year / type: 1994 book / 2023 paper
- Source: du Pisanie, Allison, Budde, Visagie, arXiv 2303.01227, https://arxiv.org/abs/2303.01227   Verified: yes (full text read)
- Evidence: Paper attributes the interpretation to Lewis, An Introduction to Credit Scoring (Athena Press, 1994): PSI < 0.1 no substantial change; 0.1-0.25 small change; >= 0.25 substantial. Cites Yurdakul & Naranjo for a rescaled PSI that is asymptotically chi-square with critical values that depend on sample size and number of groups, and du Pisanie & Visagie for the same dependence. In their empirical example all variables had PSI < 0.1 by the rule of thumb yet the paper's proposed tests are used to challenge that conclusion. Further search-summary claims (not opened): Siddiqi calls them "industry rules of thumb, and not definitive"; Yurdakul & Naranjo find 0.25 reasonable for n=100-200 with 10 bins but too lax/strict at larger n (direction inconsistent across summaries, UNVERIFIED).
- Pain point: PSI flags everything at large n with many bins; or misses real drift at small n. Practitioners tune thresholds ad hoc.
- Implication: Keep 0.1/0.25 as labeled "conventional (Lewis 1994 / Siddiqi)" bands; add output of n, bin count, and a chi-square-scaled p-value; recommend fixed quantile bins (10) and report both. Do not claim a statistical meaning.

### F6 — IV bands: Siddiqi 0.02/0.1/0.3; the 0.5 "suspicious" is community convention
- Year / type: 2006-2017 book / 2023 paper
- Source: arXiv 2303.01227 (full text read, section 2.2: bands "<0.02 unpredictive; 0.02-0.1 weak; 0.1-0.3 medium; 0.3 or more strong", attributed to Siddiqi); SAS Global Forum paper 095-2013 https://support.sas.com/resources/papers/proceedings13/095-2013.pdf and ListenData explainer (search summaries only)   Verified: partial
- Evidence: The Siddiqi list as reproduced has no ">0.5" band. The 0.5 = "suspicious / too good to be true, check for leakage" appears in SAS paper and blogs; a ListenData commenter says high IV is sometimes legitimate. No source found that derives any of the cutoffs.
- Pain point: IV is inflated for many-bin or tiny-bin variables and by small event counts; WoE with zero cells explodes.
- Implication: Our 0.02/0.5 claim: split into (a) 0.02 weak/unpredictive band = Siddiqi, supported; (b) 0.5 = heuristic leakage trigger, folklore with widespread but unsourced use. Output message should say "investigate for leakage", never "reject". Add min-events-per-bin and zero-cell smoothing note.

### F7 — "95% of AML alerts are false positives": provenance unresolved
- Year / type: 2017-2025, vendor/claim
- Source: search summary pointing to DataVisor guest post, FluxForce, Blackdot (cites GIR 2020), PaymentBrief (cites Gartner 2025), arXiv 2112.07508 (cites Lannoo & Parlour 2021 for 95-98%) — https://arxiv.org/abs/2112.07508   Verified: partial; I downloaded the arXiv PDF but pdftotext could not parse it (damaged xref), so the citation was not confirmed in the text
- Evidence: Same figure attributed to PwC (c. 2017-18), GIR, Gartner, CEPS; ranges 85-99%; one source notes the figure "has not moved", suggesting recycling. None links to a primary measurement.
- Pain point: Alert-fatigue narrative rests on an unreferenced number; false-positive definitions differ (alerts not escalated vs alerts not leading to a SAR).
- Implication: Doc claim to soften or drop; if kept, phrase as "widely cited 90-98% (unsourced)". Any AML gate should report precision at review capacity (alerts/analyst/day) on the user's own data.

### F8 — Apple Card / Goldman: regulator found no fair-lending violation, but flagged transparency
- Year / type: 2019-2021, incident / regulator
- Source: TechCrunch https://techcrunch.com/2021/03/23/new-yorks-department-of-financial-services-says-apple-card-program-didnt-violate-fair-lending-laws/ ; Finextra; Bloomberg (headlines seen)   Verified: partial (search summary)
- Evidence: NYDFS report, 2021-03-23: reviewed several thousand pages of records and underwriting data for about 400,000 NY applicants; found no unlawful discrimination, similar outcomes for similar credit characteristics; drivers were credit scores, debt, income, utilization, missed payments. Criticized customer service and perceived opacity; said credit-scoring and fair-lending law need modernizing. Origin: 2019 social-media complaints of lower limits for wives.
- Pain point: "Gender was not an input" is not an explanation; applicants and spouses saw different limits and nobody could say why; absence of explainability itself eroded trust and triggered an investigation.
- Implication: Incident to cite as a *process* lesson: store reason codes and per-decision feature contributions. Our harness drops protected attributes; it should also keep them for *testing* (blind-fairness trap). Add a finding "protected attribute missing, disparity cannot be tested" instead of silently dropping.

### F9 — EU AI Act: credit scoring Annex III 5(b) high-risk, deadline moved to 2027-12-02
- Year / type: 2026, regulator
- Source: Gibson Dunn https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/ ; risktemplate "EU AI Act Gave You 16 More Months for Credit Scoring AI" (search summaries)   Verified: partial; Official Journal text not opened
- Evidence: Digital Omnibus on AI adopted as Reg. (EU) 2026/1744 (OJ 2026-07-24, in force 2026-07-27); Annex III stand-alone high-risk obligations now apply from 2027-12-02 (was 2026-08-02); Annex I from 2028-08-02. Creditworthiness assessment of natural persons remains high-risk; Art. 5 bans (since 2025-02-02) and GPAI duties unchanged.
- Pain point: Teams planning against the August 2026 date; fraud detection is explicitly carved out of the creditworthiness category in Annex III 5(b) (from my background knowledge of the Act text, not re-verified here).
- Implication: Doc claim to fix; separate "credit scoring (high-risk)" from "fraud detection (not listed as high-risk)" in the banking playbook. Obligations to cover with harness artifacts: data governance (Art. 10), logging, accuracy/robustness documentation, human oversight.

### F10 — PRA SS1/23: five principles, tiering, independent validation, ML in scope
- Year / type: 2023-2024, regulator
- Source: Bank of England SS1/23 https://www.bankofengland.co.uk/prudential-regulation/publication/2023/may/model-risk-management-principles-for-banks-ss (summary via search)   Verified: partial
- Evidence: Published 2023-05-17, effective 2024-05-17; applies to firms with internal-model approval (IRB, IMA, IMM), others proportionately. Principles: model identification and risk classification (inventory + tiering by materiality, complexity, uncertainty), governance, development/implementation/use, independent validation, risk mitigants. Extends expressly to AI/ML. One source says amended 2026-04-23: UNVERIFIED.
- Pain point: Tiering and inventory are the first things supervisors ask for; a data-analysis agent has no notion of either.
- Implication: New finding type: "model tier hint" (materiality: exposure/portfolio size; complexity; uncertainty: data sparsity) in the report contract; require documentation of data limitations and assumptions as fields.

### F11 — BCBS 239: no bank fully compliant across principles; ECB tightened in 2024
- Year / type: 2023-2024, regulator
- Source: BCBS progress report Nov 2023 https://www.bis.org/publications/202311-implementation-reports-progress-adopting-principles-effective-risk-data-aggregation-and-risk-reporting.pdf (search summary); PwC note; ECB RDARR Guide May 2024   Verified: partial
- Evidence: Of 31 G-SIBs, only 2 fully compliant with all principles; no principle fully implemented by all (data as of June 2022). ECB 2023 on-sites at 23 institutions found weak data architecture, fragmented IT, governance gaps; May 2024 RDARR guide signals Pillar 2 add-ons and fines.
- Pain point: Lineage/completeness/timeliness, not modeling, is where banks fail.
- Implication: Our lineage and completeness gates map onto BCBS 239 principles 3-6 (accuracy and integrity, completeness, timeliness, adaptability); cite them as such. Low-cost win: a `reconciliation` check (row/amount totals match source).

### F12 — Deep learning vs gradient boosting for credit scoring
- Year / type: 2021 paper (EJOR)
- Source: Gunnarsson, vanden Broucke, Baesens, Óskarsdóttir, Lemahieu, "Deep learning for credit scoring: Do or don't?", https://www.sciencedirect.com/science/article/abs/pii/S037722172100196X   Verified: partial (abstract-level)
- Evidence: Update of Lessmann et al. (2015, 41 classifiers x 8 datasets). XGBoost best of those tested; deep nets not better than shallower models and costlier; conclude deep learning "does not seem appropriate" for credit scoring when accuracy is the goal. A conflicting secondary example reports DL 0.941 AUC vs GBM 0.885 on German credit in an 80:20 single split (not opened, almost certainly noise on n=1000).
- Pain point: Agents "upgrade" to complicated models for no benefit; regulators prefer inherently interpretable/monotone models.
- Implication: Playbook angle: baseline logistic/WoE scorecard + monotone GBM; DL not recommended by default. No new gate.

### F13 — German Credit (Statlog) is too small for model comparison
- Year / type: 1994 data / 2022-2025 papers
- Source: search results incl. arXiv 2209.07912 https://arxiv.org/html/2209.07912v3 , 2412.20298 (fairness-aware ML for credit scoring)   Verified: partial
- Evidence: 1,000 records from 1994, ~30% bad; summaries report volatile results on small samples, wide intervals on a 200-row test split (60 bad), cost matrix of 5:1 as dataset convention, UCI notes coding errors, labels reflect past decisions.
- Pain point: Agent returns "AUC 0.94 beats GBM" on a thousand rows.
- Implication: New gate: minimum events (bad count) before ranking models or reporting AUC without CI; report bootstrap CI on AUC; warn when n_bad < ~100 (threshold is my suggestion, not sourced).

### F14 — Taiwan (Yeh & Lien) and Give Me Some Credit data quirks
- Year / type: 2009 / 2011 data, repo notes
- Source: community analyses (GitHub, blog; e.g. https://jmsallan.netlify.app/blog/cleaning-the-credit-card-defaults-dataset/), emergentmind overview   Verified: partial (search summaries only; no dedicated critique paper found)
- Evidence: Taiwan: PAY_n codes -2 and 0 undocumented, EDUCATION/MARRIAGE undocumented categories (MARRIAGE=0: 54 rows), 2005 data. GMSC: MonthlyIncome 29,731 missing (19.8% of 150,000), NumberOfDependents 3,924 missing, past-due counts spike at 96 and 98 (likely sentinel codes), dependents jump 6 to 20.
- Pain point: Sentinel codes (96/98) treated as real counts; undocumented categories are silently coded as ordinal.
- Implication: New finding: sentinel-value detector (spike at 96/98/99/999, -1/-2 status codes) on count/ordinal columns; categorical-coded-as-number detector. Both cheap and domain-specific. UNVERIFIED that our current checks cover these.

### F15 — Reject inference: no method reliably beats accepted-only models
- Year / type: 2021 paper; 2026 chapter
- Source: Ehrhardt et al., J. Applied Statistics 48(13-15), 2021 (HAL hal-03087279); "The Illusion of Improvement: Reject Inference Strategies in Credit Scoring," arXiv 2606.18479   Verified: partial
- Evidence: Theory argues no reject-inference method gives a universally better estimator than the accepted-only model; empirical literature mixed; 2026 work finds no strategy removes survival bias in a temporal setting and that standard metrics mislead under selection bias.
- Pain point: Models trained on approved loans only, evaluated on approved loans only; through-the-door population differs.
- Implication: New finding "population is accepted-only (selection bias)" triggered when a decision/approved column or no rejected labels exist; message: validate on through-the-door sample, do not "fix" with reject inference by default.

### F16 — PR-AUC vs ROC-AUC under imbalance: contested, not settled
- Year / type: 2015 paper; 2024 papers
- Source: Saito & Rehmsmeier, PLOS ONE 2015, https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0118432 ; Patterns 2024 https://www.cell.com/patterns/fulltext/S2666-3899(24)00109-0 ; arXiv 2401.06091   Verified: partial
- Evidence: S&R: ROC can mislead under imbalance because of interpretation of specificity; PRC reveals early-retrieval differences. 2024 Patterns paper: ROC is invariant to a 10x change in imbalance while PR-AUC changes, and argues ROC accurately assesses imbalanced data. arXiv 2401.06091 revisits the same question.
- Pain point: "Use PR-AUC for fraud" repeated as a rule; PR-AUC is not comparable across datasets with different prevalence.
- Implication: Report both AUROC and AUPRC with prevalence baseline (PR-AUC of random = prevalence) plus precision/recall at the operational review budget (top-k%). Do not claim PR-AUC is "the right metric".

### F17 — IEEE-CIS: client-level identity and time-consistent validation decided the competition
- Year / type: 2019, Kaggle write-ups
- Source: 1st place Part 2, https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/fraudsquad-1st-place-solution-part-2 ; PiotrekGa roundup https://github.com/PiotrekGa/ieee   Verified: partial
- Evidence: Winners built a UID (card1, addr1, day-offset from D1 and TransactionDT) to treat clients not transactions, aggregated per-UID features, then removed the raw UID; one competitor failed to remove it and saw validation +0.01 but leaderboard -0.01. Validation: split by UID (80/20) or by time (monthly or last ~100k rows); 13th place suspected leakage from features built with 5-fold CV on a time-split set; TransactionDT is a seconds offset, not a timestamp.
- Pain point: Random K-fold on transactions leaks the same cardholder across folds; aggregates ignoring time leak the future.
- Implication: Gate candidates: (a) group-aware split when a high-cardinality entity id repeats; (b) time-ordered split when a timestamp exists; (c) forbid entity-id as a feature. Fits our leakage theme. Caveat: competition data, features partly reverse-engineered; do not generalize the exact UID recipe.

### F18 — PaySim fraud labels are encoded in the balance columns
- Year / type: GitHub audits, 2024-2026
- Source: https://github.com/namanphogat0003-commits/fraud-detection-pipeline ; https://github.com/CodeGrandMaster69/paysim-fraud-detection ; arXiv 2312.00586 (Deep Symbolic Classification)   Verified: partial (search summaries; repos not opened)
- Evidence: Fraud simulated as draining the origin account (`amount == oldbalanceOrg`, `newbalanceOrig == 0`); one audit claims ~85% of 99%+ published performance is the dataset encoding its answer and reports AUC-PR 0.9997 -> 0.386 without balance features; contested "balance error" features (one repo says artifact, another says model learns inconsistency). arXiv 2312.00586 notes the amount==oldbalance predictor and imputes balances.
- Pain point: Kaggle-grade 0.99+ metrics on synthetic data presented as fraud-detection capability.
- Implication: New finding: "post-event / identity-equation columns" (new_balance == old_balance - amount, flag when a single-rule split gives near-perfect separation); report the best single-feature or single-rule AUC and warn when > 0.95. Also add "synthetic-data provenance" warning for known generator signatures (PaySim column names).

### F19 — Synthetic tabular generators lose behavioral fraud patterns
- Year / type: 2026, paper
- Source: "Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns..." arXiv 2604.13125, https://arxiv.org/pdf/2604.13125   Verified: partial (title and listing only; contents not read)
- Evidence: Title claims generators fail on temporal, velocity and multi-account signals. No numbers extracted.
- Implication: Do not treat synthetic fraud tables as evidence for model quality; UNVERIFIED details.

### F20 — Concept drift and label delay in fraud/credit
- Year / type: 2021-2026
- Source: arXiv 2609.16102 "Decision-Support Audit Protocol for Supervision Drift in Proxy-Labeled Credit-Risk Prediction" (listing only); arXiv 2512.22305 PDx adaptive credit risk (listing only)   Verified: UNVERIFIED (titles seen, contents not opened)
- Evidence: Not extracted.
- Implication: None committed. Known practice (from general knowledge, not sourced here): fraud labels arrive with chargeback delay, so recent months look artificially clean; a harness should flag label maturity (target defined over a window not yet complete). Worth a gate "performance window / censoring".

### F21 — SS1/23 and SR 26-2 both stress proportionality/tiering, so a one-size gate list is the wrong shape
- Year / type: 2023, 2026, regulator (synthesis)
- Source: F1 and F10 sources   Verified: partial
- Evidence: Both frame validation depth as a function of model risk, not a fixed checklist.
- Implication: Make gates tiered (must / should / informational) with a `materiality` input; do not claim "regulator-required" for any numeric threshold.

## Which gates regulators or validators actually require vs folklore

| Claim in our banking harness | Status | Basis |
|---|---|---|
| Independent validation, model inventory/tiering, ongoing monitoring | Required in principle | SR 11-7 -> SR 26-2 (US), SS1/23 (UK); no numeric thresholds |
| Adverse-action specific reasons derivable from scored features | Required by law | Reg B 1002.9 (Reg B final rule reportedly leaves intact); circulars withdrawn |
| Data lineage, completeness, accuracy, timeliness | Required for G-SIBs | BCBS 239; ECB RDARR guide 2024 |
| EU data governance/logging/oversight for credit scoring | Required from 2027-12-02 | AI Act Annex III 5(b), Digital Omnibus delay |
| PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 shift | Industry convention | Lewis 1994; Siddiqi; no statistical derivation (arXiv 2303.01227) |
| IV 0.02 / 0.1 / 0.3 bands | Industry convention | Siddiqi (reproduced in arXiv 2303.01227) |
| IV > 0.5 suspicious | Folklore (widely repeated, no derivation found) | SAS paper, blogs |
| Four-fifths AIR < 0.8 | Employment-law screening heuristic; not a lending standard; ECOA effects test removed 2026 | UGESP; FAccT'24; Reg B final rule |
| "95% AML false positives" | Unsourced | vendor attributions, F7 |
| WoE (zero-cell smoothing, monotonic bins) | Practitioner practice; supervisors accept scorecards but do not mandate WoE | not verified here |

## Contradictions & caveats
- Several "2026 regulation" findings (SR 26-2 details, EU Omnibus dates, Reg B rule, SS1/23 amendment) come from law-firm and vendor blogs seen via search summaries. Only the Fed SR 26-2 landing page and Venable were opened. Treat dates as probable, details as UNVERIFIED until primary PDFs are read.
- Search summaries disagreed on whether the Reg B rule leaves adverse-action rules untouched: one said yes, Venable did not address it.
- PR-AUC vs ROC-AUC: Saito & Rehmsmeier (2015) vs Patterns (2024) directly contradict on interpretation.
- PaySim "balance error" features: one repo treats as artifact, another as signal.
- Yurdakul & Naranjo sample-size direction on PSI 0.25 reported inconsistently across summaries.
- Some low-quality pages claim four-fifths "remains the CFPB/OCC standard"; careful sources and FAccT'24 contradict this.
- Apple Card: public narrative is "biased algorithm"; regulator's finding was no violation. Both are true as stories; the lesson is opacity, not proven bias.

## Gaps vs our project
- No tiering/materiality input and no model-inventory fields in the report contract (SS1/23 P1; SR 26-2 risk-based).
- No selection-bias (accepted-only) finding; no label-maturity/censoring finding; no sentinel-code detector; no single-rule near-perfect-separation detector (PaySim class); no group-aware vs time-aware split gate.
- Fairness gate presently shaped around AIR; needs jurisdiction, significance and "protected attribute absent -> cannot test" handling.
- Possibly over-built (nobody asked): numeric certainty for PSI/IV thresholds in outputs without the "convention" caveat.

## Not found / could not verify
- The web-search budget ended before I could search: proxy-discrimination empirical literature (Fuster et al. 2022, Bartlett et al. 2022 were intended, not read), CFPB/DOJ fair-lending enforcement cases (Upstart no-action letter, Townstone, Trustmark etc.), IFRS 9/CECL data issues, model-validation practitioner forums (r/quant, r/FinancialCareers, Risk.net/MRM complaints), AML alert-fatigue primary sources (FATF, Europol, Lannoo & Parlour PDF).
- HN Algolia queries returned nothing relevant; Reddit archive returned "Too many requests". No practitioner-thread evidence is included.
- SR 26-2 PDF (model definition, generative-AI exclusion, validation scope) not opened.
- EU Regulation 2026/1744 Official Journal text not opened; SS1/23 April 2026 amendment unconfirmed.
- Whether any regulator actually mandates WoE/IV or PSI thresholds: found no such mandate; absence not exhaustively checked.
