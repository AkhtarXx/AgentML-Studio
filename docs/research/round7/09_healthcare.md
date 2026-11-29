# L09 Healthcare and clinical data (2015-2026): what the evidence says about our gates
Collected: 2026-11-26 · Agent: L09-healthcare · Sources opened (full page fetched and read): 9 · Searches run: 27 (search budget then exhausted; Reddit archive returned empty/rate-limited, so NO Reddit voices; one HN thread read)

Verification legend: yes = I fetched and read the page; partial = only seen via search-result summary (primary exists, not opened); UNVERIFIED = could not confirm.
Repo facts were read from `services/healthcare_harness/harness.py` and `README.md` (grep, not a full audit).

## Top takeaways (ranked by impact on our project)
1. **Epic Sepsis Model is the canonical "leakage-by-clinician-action" case, and we have no gate for it.** AUC 0.63 externally (Wong 2021) vs 0.76-0.83 claimed; worse once predictions after clinician suspicion (cultures, lactate, antibiotics, fluids) are excluded (Kamran, NEJM AI 2024). Our `discharge_post_outcome_leakage` gate is about discharge fields; it does not flag order/treatment-derived features (antibiotic_order, culture_ordered, lactate_ordered) as target proxies. New gate: "clinician-action proxy feature" for sepsis/deterioration targets.
2. **Our README says "complete HIPAA Safe Harbor 18". That oversimplifies.** The gate is column-name + regex based. It does not cover: free-text notes (best LLM de-id F1 0.78-0.92, recall not 1.0), institution-specific identifiers, the 3-digit ZIP / 20,000-population rule (no population table in code per grep), "actual knowledge", or quasi-identifier combinations (Rocher 2019; Sweeney 2013; Jiang et al. 2026). Soften to "screens for common direct identifiers; passing it is NOT de-identification."
3. **Safe Harbor and temporal validation are in direct tension.** Safe Harbor keeps year only, so time-based splits and drift checks are impossible on compliant data; Nestor 2019 needed MIMIC years under a separate agreement. We gate patient-level splits but have no temporal-split or drift gate. Add "temporal validation required when a timestamp exists; if dates were stripped, label results 'no temporal validity evidence'".
4. **Informative missingness is stronger evidence than we credit.** Agniel (BMJ 2018): lab ordered-or-not was associated with survival in 86% of 272 tests; order timing beat the result in 68% of 174 tests. Our gate is severity `info`. Consider `warning` when the target is mortality/sepsis.
5. **Calibration is our strongest gate on paper (gate 9), but drift shows up in calibration before AUC.** A one-shot calibration gate says nothing about temporal calibration; we also do not require external validation.
6. **MIMIC/PhysioNet DUA forbids sending credentialed data to third-party LLM APIs** (policy post 2023-04-18). An agent harness that routes MIMIC rows to a hosted LLM breaches the DUA unless it uses approved routes. Add a schema-aware warning (we already route on `hadm_id`, `icustay_id`, `subject_id`).
7. **DE-SynPUF is synthetic; CMS says not for statistical inference.** README lists "CMS DE-SynPUF claims" among datasets "modeled on real famous sources" and reports 1.000 scores. That proves detection of injected flaws only.
8. **Label-as-proxy risk is uncovered.** Obermeyer 2019 (cost as need proxy) shows bias from label choice. We have fairness machinery but no "target is cost/utilization" detector.
9. **Governance language is moving to local validation + monitoring** (Joint Commission/CHAI, Sept 2025; FDA PCCP final Dec 2024). Cheap win: `/verify` contract fields for model version, local-validation evidence, prevalence at validation, monitoring owner.
10. **Counter-evidence:** ESM v2 prospective multicenter validation (JAMA Netw Open 2026) shows AUROC 0.82-0.92, though PPV 0.13-0.26 and sites fine-tuned. Do not present Epic v1 numbers as current performance.

## Findings

### F1 — Epic Sepsis Model v1 external validation: AUC 0.63, 33% sensitivity, 12% PPV, alerts on 18% of hospitalizations
- Year / type: 2021, paper
- Source: Wong et al., "External Validation of a Widely Implemented Proprietary Sepsis Prediction Model in Hospitalized Patients", JAMA Intern Med. https://jamanetwork.com/journals/jamainternalmedicine/fullarticle/2781307   Verified: yes
- Evidence: 38,455 hospitalizations (27,697 patients), Michigan Medicine, Dec 2018-Oct 2019; sepsis in 2,552 (7%). Hospitalization-level AUC 0.63 (0.62-0.64) vs Epic's 0.76-0.83. At threshold >=6: sensitivity 33%, specificity 83%, PPV 12%, NPV 95%; 18% of hospitalizations alerted; 1,709 of 2,552 cases missed. Time-horizon AUCs 0.72-0.76; counting scores up to 3h after onset lifts AUC to 0.80.
- Pain point / failure mode: vendor AUC not reproducible; scoring-window definition (post-onset scores) drives the gap.
- Implication for our harness: new check "evaluation window": when a timestamped score/outcome pair exists, require excluding scores after onset and report encounter-level AND horizon-level metrics. Doc: cite as the reason `class_imbalance_metric_mandate` asks for PPV/alert burden, not AUROC.

### F2 — Epic's score partly reads the clinician's suspicion (proxy leakage), shown by Kamran et al.
- Year / type: 2024, paper
- Source: Kamran et al., "Evaluation of Sepsis Prediction Models before Onset of Treatment", NEJM AI. https://ai.nejm.org/doi/abs/10.1056/AIoa2300032   Verified: partial (search summary)
- Evidence: 77,582 hospitalizations, 3,766 sepsis (4.9%). ESM AUROC 0.62 overall; worse when scored before treatment indicators (cultures, lactate). Secondary report (CHEST Physician) gives PPV 5% and 80% of high-risk cases missed once clinician-recognized cases are excluded; I did not open the primary text.
- Pain point / failure mode: features causally downstream of the clinician's decision (orders) inflate discrimination; Sepsis-3 onset is itself defined from culture + antibiotic orders, so order features leak by construction.
- Implication for our harness: new gate `clinician_action_proxy_feature`: columns matching `*_order*`, `antibiotic*`, `culture*`, `lactate_ordered`, `vasopressor*`, `iv_fluid*` when the target is sepsis/deterioration/mortality. Offer a "re-score before first order" analysis angle.

### F3 — ESM v2 multicenter prospective validation: better, but PPV still 13-26% and every site fine-tuned
- Year / type: 2026, paper (TRIPOD+AI guided)
- Source: "Multicenter Prospective Validation of an Updated Proprietary Sepsis Prediction Model", JAMA Netw Open. https://pmc.ncbi.nlm.nih.gov/articles/PMC12949446/   Verified: yes
- Evidence: 4 systems, 227,091 encounters, 7,401 sepsis (3.3%). Encounter AUROC 0.82/0.85/0.90/0.92 (Michigan/OHSU/Emory/MetroHealth). At 60% sensitivity PPV 0.13/0.26/0.25/0.20. 12-h horizon AUROC 0.75-0.85, PPV 0.03-0.05, NNE 21-35. Against a clinician-recognition anchor AUROC 0.80-0.90. Limitations: Sepsis-3 abstraction imperfect, live model may influence clinicians, no ED/floor/ICU breakdown, site fine-tuning (base model unknown), first-hour CBC exclusion removed 9.8-30.1% of cases. Performance tracked prevalence (2.2% to 7.1%).
- Pain point / failure mode: AUROC alone hides low PPV and alert burden; site variation 0.82-0.92.
- Implication for our harness: our `_alert_burden_metrics` (PPV, net benefit) is right; make PPV/NNE at fixed sensitivity part of the contract when a score column exists, and always print prevalence beside PPV.

### F4 — Single-site ED validation: v1 AUC 0.77, v2 0.90; false-positive rate 16.6% vs 5.9%
- Year / type: 2025, paper
- Source: "External validation of a widely available, localizable sepsis early detection model in the emergency department setting". https://pmc.ncbi.nlm.nih.gov/articles/PMC12337131/   Verified: partial (search summary)
- Evidence: 35,076 encounters, 648 (1.8%) Sepsis-3; AUC 0.77 (v1) vs 0.90 (v2); 0.70 vs 0.85 when only pre-recognition scores counted.
- Pain point / failure mode: same pre-recognition drop as F2.
- Implication for our harness: reinforces F2; no new gate.

### F5 — Two-county ED validation of ESM v1 (2024): poor PPV
- Year / type: 2024, paper
- Source: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11560849/   Verified: partial (page blocked by captcha; search summaries disagree: PPV 7.6% in one, sensitivity 14.7% in another)
- Evidence: poor diagnostic characteristics at standard thresholds.
- Implication for our harness: do not cite specific numbers from it.

### F6 — Hacker News 2021: practitioners blame generalization, closed models, incentives
- Year / type: 2021, hn (score 14, 18 comments)
- Source: "Why Can't Epic's AI model Detect Sepsis?" https://news.ycombinator.com/item?id=28877620   Verified: yes
- Evidence: commenters cite poor transfer across institutions, inability to inspect closed models for spurious signals, and sepsis being hard without many false alarms; counter-voices say it is one vendor's product (Bayesian Health, Duke named as counter-examples). No commenter claimed physician authority; weak evidence.
- Pain point / failure mode: trust and inspectability.
- Implication for our harness: supports the value of a machine-verifiable report; no code action.

### F7 — Wynants living review: nearly all COVID prediction models at high or unclear risk of bias
- Year / type: 2020-2022, paper (BMJ living systematic review, PROBAST)
- Source: Wynants et al., BMJ 2020;369:m1328. https://pubmed.ncbi.nlm.nih.gov/32265220/   Verified: partial (page blocked; content from search summary)
- Evidence: first version 31 models from 27 studies, all high or unclear risk of bias; reasons: non-representative control selection, exclusion of patients without the event by study end, overfitting risk, unclear reporting. Later updates found only a handful at low risk.
- Pain point / failure mode: control selection, censoring ignored, low events-per-variable.
- Implication for our harness: add an events-per-variable check to `class_imbalance_metric_mandate` (current floor is minority n>=8). Flag "population = hospitalized only" selection risk in docs.

### F8 — Roberts et al.: none of 62 COVID imaging ML models had clinical potential; "Frankenstein datasets"
- Year / type: 2021, paper (Nature Machine Intelligence)
- Source: https://www.nature.com/articles/s42256-021-00307-0   Verified: partial (search summary; page redirected to login)
- Evidence: 2,212 studies identified, 415 after screening, 62 in final review; none of clinical use; pitfalls include datasets stitched from multiple sources (children vs adults confound) and reliance on site artifacts.
- Pain point / failure mode: provenance confounding; source site predicts label.
- Implication for our harness: new check `source_site_confound`: if a `hospital_id/site/source_dataset` column exists and target rate varies strongly across it, warn and recommend leave-site-out validation. Mostly imaging; tabular applicability is by analogy.

### F9 — Zech 2018: CNNs identified hospital system and department and exploited it as a shortcut
- Year / type: 2018, paper (PLOS Medicine)
- Source: https://journals.plos.org/plosmedicine/article?id=10.1371%2Fjournal.pmed.1002683   Verified: partial (search summary)
- Evidence: internal beat external in 3 of 5 natural comparisons; the more predictive of pneumonia a hospital system was, the more the model used it.
- Pain point / failure mode: site shortcut.
- Implication for our harness: same as F8.

### F10 — Nestor et al. (MLHC 2019): MIMIC benchmarks are time-agnostic; models decay across the 2008 CareVue-to-MetaVision change
- Year / type: 2019, paper
- Source: https://proceedings.mlr.press/v106/nestor19a.html (arXiv 1908.00690)   Verified: partial (search summary)
- Evidence: year of care obtained via limited DUA; all tested models decayed on future data, strongest around the 2008 system change; aggregating raw features into expert clinical concepts cut mortality AUROC loss to 0.06 and LOS loss to 0.03.
- Pain point / failure mode: feature-definition shifts; random splits overstate performance.
- Implication for our harness: new finding `ehr_system_change_break`: level shift in missingness/units of a feature over time; recommend concept-level features. Only possible if dates exist (see F12).

### F11 — Counterpoint: later work finds MIMIC-IV, MIMIC-CXR and OPTN AUROC fairly stable over time
- Year / type: 2023, paper
- Source: https://arxiv.org/pdf/2305.13426 ("Evaluating Model Performance in Medical Datasets Over Time")   Verified: partial (PDF unreadable via fetch; claims from search summary)
- Evidence: MIMIC gives 3-year ranges, not dates, which may smooth estimates; sharp drift may be specific to MIMIC-III migration.
- Implication for our harness: do not state "drift always degrades"; require temporal validation to be reported, not to pass a threshold.

### F12 — Safe Harbor keeps year only; lab/test dates count; free text not exempt; "actual knowledge" clause
- Year / type: 2012 regulator guidance (still current)
- Source: HHS OCR de-identification guidance. https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html   Verified: partial (direct fetch 403; content from search summary of the same pages)
- Evidence: 3-digit ZIP allowed only if the combined area has more than 20,000 people (else 000); no distinction between structured and free text; dates reduced to year; "actual knowledge" = clear and direct knowledge that remaining information could identify someone, and awareness of re-identification studies alone is not actual knowledge. A rare diagnosis is not on the 18 list (summary hedged; verify in full text).
- Pain point / failure mode: our gate matches column names and regexes; it does not evaluate "actual knowledge" or rare combinations.
- Implication for our harness: replace "screens all 18 identifier categories" with "heuristic screen; cannot assess free text, the ZIP population rule or actual knowledge". Add a static list of ZIP3 areas with <=20,000 people, or at least warn on any 5-digit ZIP.

### F13 — Rocher et al. 2019: 99.98% of Americans re-identifiable from 15 demographic attributes (model estimate)
- Year / type: 2019, paper (Nature Communications)
- Source: https://www.nature.com/articles/s41467-019-10933-3   Verified: partial (search summary)
- Evidence: copula model on 210 populations, AUC 0.84-0.97 for uniqueness prediction; authors argue heavily sampled data still fails GDPR anonymization; the 99.98% is extrapolated from Massachusetts PUMS data.
- Pain point / failure mode: sampling does not protect.
- Implication for our harness: compute uniqueness/k-anonymity over quasi-identifiers (age band, sex, ZIP3, admission year, race, rare dx) as a finding (angle text mentions k-anonymity but it is not computed, per the earlier gap analysis). Note HIPAA Safe Harbor is a legal standard, not a statistical guarantee.

### F14 — Sweeney 2013: 43% of newspaper-reported hospitalizations matched uniquely to Washington State discharge data
- Year / type: 2013, paper (Harvard Data Privacy Lab white paper 1089-1)
- Source: https://dataprivacylab.org/projects/wa/index.html   Verified: partial (search summary)
- Evidence: 35 of 81 cases matched uniquely and exactly; data sold for $50, 5-digit ZIP, no names; state tightened access afterward.
- Pain point / failure mode: name removal is not de-identification.
- Implication for our harness: supports uniqueness computation on ZIP + age + sex + admit date + dx. Caveat: that dataset was not Safe Harbor.

### F15 — Free-text de-id: best LLM F1 0.918 vs TiDE 0.779; gold standards themselves missed PHI
- Year / type: 2026, paper (arXiv preprint)
- Source: "Institution-Specific LLM Prompting Recovers PHI That De-identification Systems and Their Gold Standards Both Miss". https://arxiv.org/abs/2608.17051   Verified: yes (abstract page)
- Evidence: 100 pediatric oncology notes, 5,322 PHI spans; best LLM F1 0.918 vs 0.779 Stanford TiDE; 414 candidate gaps found by the LLM, 227 confirmed as real PHI missed by the reference standard; corrected recall 0.981, F1 0.907; 14 multi-agent configurations did not beat a single prompt.
- Pain point / failure mode: institution-specific abbreviations, building names, internal codes; incomplete reference annotation inflates reported recall.
- Implication for our harness: our value scan covers SSN/phone/email/IPv4 only. For free-text columns (notes, comments, chief complaint) emit "free-text PHI cannot be certified by regex; use a validated de-id tool and report recall" instead of pass.

### F16 — Commercial zero-shot de-id: F1 96% (John Snow Labs) vs 91% Azure, 83% AWS Comprehend Medical, 79% GPT-4o on 48 documents
- Year / type: 2025, paper (arXiv preprint; one benchmarked vendor appears involved)
- Source: https://arxiv.org/abs/2503.20794   Verified: yes (abstract page); independence UNVERIFIED
- Evidence: 48 expert-annotated documents; only JSL called "regulatory-grade"; no recall in abstract.
- Implication for our harness: small n, vendor-linked; do not cite as a benchmark.

### F17 — Accuracy hides recall in de-id: GPT-4 recall 0.83 on one real corpus; TIDE 2.0 recall 0.88 on one corpus vs 0.77 on i2b2 2014
- Year / type: 2023-2026, preprints plus one secondary summary
- Source: DeID-GPT https://arxiv.org/abs/2303.11032 ; TIDE 2.0 https://arxiv.org/pdf/2610.07224 ; GPT-4 recall 0.8318 only from IntuitionLabs summary of a Sci Rep 2025 study   Verified: partial; the 0.8318 is secondary only
- Evidence: token accuracy above 0.99 is dominated by non-PHI tokens; recall varies by institution corpus.
- Implication for our harness: if we add text de-id, report recall on PHI spans.

### F18 — Jiang, Cho, Oermann et al. 2026: Safe Harbor is blind to latent correlations that LLMs exploit
- Year / type: 2026, position paper (arXiv, cs.CY)
- Source: "Paradox of De-identification: A Critique of HIPAA Safe Harbour in the Age of LLMs". https://arxiv.org/abs/2602.08997   Verified: yes (abstract page)
- Evidence: authors re-identify patients from scrubbed notes; a diagnosis ablation shows a model can infer a patient's neighborhood from the diagnosis alone. Position paper; quantitative claims not independently replicated.
- Pain point / failure mode: PHI-clean data may still be re-linkable by a strong model.
- Implication for our harness: soften doc claims; optional warning when a narrative clinical column remains after name/date scrubbing.

### F19 — PhysioNet DUA: no sending MIMIC/credentialed data to third-party APIs; approved routes exist
- Year / type: 2023 policy (current DUA 1.5.0)
- Source: "Responsible use of MIMIC data with online services like GPT". https://physionet.org/news/post/gpt-responsible-use/   Verified: yes
- Evidence: DUA "explicitly prohibits sharing access to the data with third parties, including sending it through APIs" (post dated 2023-04-18). Suggested routes: Azure OpenAI with human-review opt-out, Amazon Bedrock, Vertex AI Gemini, Anthropic Claude (no training, no routine human review, per the post).
- Pain point / failure mode: agents (including ours via MCP) that paste rows into a hosted model breach data-use terms even when "de-identified".
- Implication for our harness: new warning when the schema looks like MIMIC/eICU (`subject_id`, `hadm_id`, `icustay_id`, `patientunitstayid`): "credentialed data: do not send rows to an external LLM; use an approved route". Also document in `studio/` MCP server docs.

### F20 — Informative presence: lab ordering predicts survival in 86% of tests; order timing beats value in 68%
- Year / type: 2018, paper (BMJ)
- Source: Agniel, Kohane, Weber, BMJ 361:k1479. https://pmc.ncbi.nlm.nih.gov/articles/PMC5925441/   Verified: partial (search summary)
- Evidence: 669,452 patients, 2 Boston hospitals, 2005-2006; ordered-vs-not associated with survival in 233 of 272 tests (86%); timing beat result for 118 of 174 tests (68%).
- Pain point / failure mode: mean/median imputation destroys signal; conversely order-presence features are leaky for real-time sepsis alerting (F2).
- Implication for our harness: gate 5 (`informative_missingness_lab_orders`, info) is well founded. Add a tension note: missing-indicator features are valid for retrospective phenotyping and harmful for real-time alerting where the order is the clinician's reaction. Consider severity `warning`.

### F21 — Kahn 2016 harmonized DQ framework and OHDSI Data Quality Dashboard
- Year / type: 2016 paper; 2021 tool paper
- Source: Kahn et al., eGEMs 4(1):1244 (search summary); Blacketer et al., JAMIA 2021 https://academic.oup.com/jamia/article/28/10/2251/6328963   Verified: partial
- Evidence: Kahn: conformance (value/relational/computational), completeness, plausibility (uniqueness/atemporal/temporal), verification vs validation; no timeliness. DQD runs 3,300+ configurable checks; pass rates I found are single-site (97% overall for one primary-care OMOP database, secondary). No multi-database failure-rate study found.
- Pain point / failure mode: a "97% pass" says little about the checks that matter for a given question.
- Implication for our harness: map gates to Kahn categories in output. We have plausibility (vitals), uniqueness (duplicates), completeness (missingness), conformance (UoM) but no temporal plausibility check (admit<=discharge, events after death) per the gate list.

### F22 — Weiskopf and Weng 2013: five DQ dimensions, task-dependent
- Year / type: 2013, paper (JAMIA)
- Source: https://pubmed.ncbi.nlm.nih.gov/23820016/ (related completeness paper)   Verified: partial (search summary)
- Evidence: completeness, correctness, concordance, plausibility, currency; recommends task-dependent assessment.
- Implication for our harness: docs only; "currency" (staleness) is not a gate of ours.

### F23 — Diabetes-130: multiple encounters per patient, death/hospice discharges, low ceiling
- Year / type: 2024-2026, repos and preprints (no formal critique paper found)
- Source: https://arxiv.org/abs/2609.01909 ("The Ceiling Is in the Channel") plus several GitHub repos   Verified: partial (abstract fetched; repos via search summary)
- Evidence: 101,766 encounters, ~71,518 patients; 2,423 encounters (2.4%) ending in death/hospice removed in several projects (leaves 99,343); patient-grouped AUROC about 0.66-0.67 (repo-level, not peer reviewed). The arXiv paper's UCI cohort (n=99,343) finds well-tuned gradient boosting nearly reaches the recorded-variable ceiling. One source says the current public release does not reproduce historical counts (search summary only).
- Pain point / failure mode: record-wise CV overstates; expired/hospice discharges are post-outcome.
- Implication for our harness: our GroupKFold and discharge gates match. Add a cohort-exclusion hint for expired/hospice discharge codes on readmission targets (I did not re-open the UCI code mapping). Set a plausibility ceiling: AUROC above about 0.85 on readmission should trigger a leakage warning.

### F24 — HRRP evidence is contested; 30-day readmission is a policy-shaped label
- Year / type: 2018-2019, papers
- Source: Wadhera et al., JAMA 2018 https://jamanetwork.com/journals/jama/article-abstract/2719307 ; Khera et al. JAMA Netw Open 2018   Verified: partial (search summary)
- Evidence: Wadhera: higher 30-day post-discharge mortality for HF and pneumonia after HRRP, driven by patients not readmitted. Khera: no increase, and HF mortality was already rising. Observation-stay substitution reported by some, not found by others.
- Pain point / failure mode: death-before-readmission (competing risk), observation status, gaming.
- Implication for our harness: competing-risk language is supported. Add a label audit: `readmitted` should exclude in-hospital deaths and note observation stays.

### F25 — Obermeyer 2019: cost as a proxy for need halved the number of Black patients flagged
- Year / type: 2019, paper (Science)
- Source: https://science.sciencemag.org/content/366/6464/447.full   Verified: partial (search summary)
- Evidence: algorithm used on roughly 200 million people (secondary: Optum); about 1,801 dollars less spent on Black patients at equal chronic-condition count; relabeling cut bias by 84%.
- Pain point / failure mode: label choice creates bias while AUROC looks fine.
- Implication for our harness: new finding `cost_as_need_proxy`: target named `total_cost/allowed_amount/spend/num_visits` used to rank patients for care management triggers a subgroup check on illness burden at equal score.

### F26 — TRIPOD+AI (2024): 27-item reporting checklist, replaces TRIPOD 2015
- Year / type: 2024, reporting guideline
- Source: Collins et al., BMJ 2024;385:e078378. https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/   Verified: partial (search summary)
- Evidence: 27 items plus a 13-item abstract checklist; includes open-science and patient/public involvement items; covers development, validation, updating.
- Pain point / failure mode: reports omit calibration, missing-data handling, sample-size justification.
- Implication for our harness: our gate name "TRIPOD+AI" overstates; TRIPOD+AI is a reporting checklist and we check only calibration. Add machine-checkable report fields: study dates, missing-data handling, sample-size justification, internal vs external validation, subgroup performance, calibration plot. Never call output "TRIPOD+AI compliant".

### F27 — PROBAST+AI (2025): 16 development and 18 evaluation signalling questions
- Year / type: 2025, tool
- Source: Moons et al., BMJ 2025;388:e082505 (https://www.probast.org/probast_ai)   Verified: partial (search summary)
- Evidence: separate quality/applicability for development and risk of bias for evaluation; domain-level judgements, no numeric score.
- Implication for our harness: `/verify` could emit PROBAST-style domain flags (participants, predictors, outcome, analysis) from existing gates (leakage = predictors/outcome, GroupKFold = analysis).

### F28 — Van Calster 2019: calibration slope target 1, intercept 0, flexible curve at external validation
- Year / type: 2019, paper (BMC Medicine)
- Source: https://bmcmedicine.biomedcentral.com/articles/10.1186/s12916-019-1466-7   Verified: partial
- Evidence: weak calibration = intercept and slope; slope below 1 means too-extreme predictions; a cited review found only 57% of models reported calibration (source not confirmed).
- Implication for our harness: gate 9 is consistent. Our thresholds (slope within 0.5 of 1, ECE <= 0.10) are heuristics, not from the paper; label them as defaults. Apparent (in-sample) slope is trivially near 1, so the gate should say it uses out-of-fold predictions.

### F29 — Calibration drifts before discrimination in deployed models
- Year / type: 2017 paper (Davis, JAMIA) plus 2021-2026 papers
- Source: Finlayson NEJM 2021 https://www.nejm.org/doi/full/10.1056/NEJMc2104626 ; PLOS Digital Health https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0001534   Verified: partial (search summaries)
- Evidence: later work reports calibration drift often precedes AUROC loss; a frozen surgical model over-predicted 14.5% vs 11.4% observed (Research Square preprint, not peer reviewed).
- Implication for our harness: temporal-slice calibration finding (Brier/intercept by year or quarter) when a date column exists; blocked when dates were stripped (see Contradictions).

### F30 — Joint Commission + CHAI guidance (2025-09-17): governance, local validation, monitoring, safety reporting
- Year / type: 2025, non-binding guidance
- Source: https://www.jointcommission.org/en-us/knowledge-library/news/2025-09-jc-and-chai-release-initial-guidance-to-support-responsible-ai-adoption   Verified: partial (search summary)
- Evidence: seven elements incl. governance, privacy/transparency, data security, safety-event reporting, risk and bias assessment; validate locally before deployment and monitor after; playbook and certification path planned (current status not confirmed).
- Implication for our harness: contract fields for model version, local validation evidence, monitoring owner. We are pre-deployment analysis support, not monitoring; do not imply coverage.

### F31 — FDA PCCP final guidance (2024-12-04) for AI-enabled device software functions
- Year / type: 2024, regulator
- Source: https://www.federalregister.gov/documents/2024/12/04/2024-28361/marketing-submission-recommendations-for-a-predetermined-change-control-plan-for-artificial   Verified: partial (search summary)
- Evidence: applies to all AI-enabled device software functions; data categories now training, tuning, testing; guardrails on update frequency; labeling should mention the PCCP; draft lifecycle guidance followed 2025-01-07.
- Implication for our harness: out of scope unless users build SaMD; optionally use train/tuning/test wording. Do not claim FDA readiness.

### F32 — HIPAA Security Rule NPRM (Jan 2025) not final; no AI-specific HIPAA rule; OCR enforcement centered on risk analysis
- Year / type: 2025-2026, secondary sources
- Source: https://casrai.org/guides/hipaa-security-rule-changes-2026 ; McDonald Hopkins and National Law Review summaries   Verified: partial (secondary only; HHS/Federal Register not opened)
- Evidence: NPRM published 2025-01-06 (90 FR 898), comments closed 2025-03-07; sources conflict on final-rule timing (July 2027 vs late 2026). OCR published 21 resolution agreements in 2025 (16 in 2024, 13 in 2023, 22 in 2022), many citing missing risk analysis. A mid-2026 OCR AI/PHI guidance was signalled; I found no confirmation it was issued.
- Implication for our harness: do not write "HIPAA requires X for AI"; say de-identification standards are unchanged since 2012.

### F33 — Lehman et al. 2021: clinical BERT on MIMIC-III did not leak names and conditions under simple probing
- Year / type: 2021, paper (NAACL)
- Source: https://aclanthology.org/2021.naacl-main.73/   Verified: partial
- Evidence: patient-condition links recovered above chance but not strongly; authors warn stronger attacks may succeed; Carlini-style extraction works on generative models.
- Pain point / failure mode: assumption that masked LMs are safe does not extend to generative LLMs.
- Implication for our harness: weak counter-evidence to "LLMs leak PHI". For our agent the larger risk is outbound data (F19), not memorization.

### F34 — CMS DE-SynPUF: synthetic, not for inference, correlations altered
- Year / type: 2013-2016 CMS documentation
- Source: https://www.cms.gov/files/document/synpuffaqpdf ; https://www.cms.gov/Research-Statistics-Data-and-Systems/Downloadable-Public-Use-Files/SynPUFs/Downloads/SynPUF_DUG.pdf   Verified: partial (search summary)
- Evidence: variables imputed, suppressed, coarsened; interdependence altered so univariate stats and regression coefficients are biased; built for software development and training.
- Pain point / failure mode: upcoding analysis on SynPUF is meaningless.
- Implication for our harness: when columns match DE-SynPUF (`DESYNPUF_ID`), emit "synthetic: structure-only validation". The README 1.000 row means injected-flaw detection only.

### F35 — Upcoding is real but measured at plan/provider level: MedPAC puts MA coding intensity at 14.7% above FFS (2024)
- Year / type: 2024-2026, regulator
- Source: https://www.medpac.gov/wp-content/uploads/2026/03/Mar26_Ch12_MedPAC_Report_To_Congress_SEC.pdf   Verified: partial (search summary)
- Evidence: 2024 coding intensity 14.7% over FFS; statutory adjustment 5.9%; 83% of enrollees in plans above it; about half of the excess from health-risk assessments and chart reviews. 2025-2026 dollar estimates differ across sources.
- Pain point / failure mode: upcoding shows up as risk-score/HCC capture and peer outliers, not as a line-level Paid<=Allowed<=Billed violation.
- Implication for our harness: gate 6 checks financial ceilings and E/M code shares; call these integrity checks, not upcoding detection, until peer-group outlier testing exists.

### F36 — FDA device evidence mostly retrospective (not verified)
- Year / type: Wu et al., Nature Medicine 2021 (recalled from memory)
- Source: not opened; search budget exhausted   Verified: UNVERIFIED
- Implication for our harness: none; do not cite.

## Contradictions & caveats
- ESM v1 vs v2: v1 AUC 0.63 (2021) is widely quoted; v2 (2026) reports 0.82-0.92 but all sites fine-tuned and PPV is 0.13-0.26. Wong's own AUC rises to 0.80 if post-onset scores count, so 0.63 depends on window choice (Epic disputed the study).
- Nestor 2019 drift on MIMIC-III vs later "relatively stable" results on MIMIC-IV/CXR/OPTN (partial). Drift is dataset-specific.
- OCR says knowing re-ID studies is not "actual knowledge"; Rocher/Sweeney/Jiang argue risk persists. Legal compliance and statistical anonymity are different bars. Rocher is a model estimate; Sweeney's 43% was a targeted match of newsworthy patients on 5-digit-ZIP data, not Safe Harbor data.
- De-id vendor numbers (JSL 96% F1) are small-sample and vendor-linked; the 2026 institution-specific paper uses one hospital's oncology notes.
- Lehman 2021 (BERT does not readily leak) contradicts popular fear for masked models; generative models differ.
- Diabetes-130 ceiling numbers come from repos and preprints, not a peer-reviewed critique.
- HRRP mortality effect is disputed (Wadhera vs Khera).
- Safe Harbor vs temporal validation: our gate fails any non-year date column, which blocks legitimate Limited Data Set / DUA workflows. Consider a labelled "compliance profile" (Safe Harbor / LDS / internal) instead of one blocker.
- HN evidence (F6) is low quality; no Reddit data obtained.

## Gaps vs our project
Supported by the evidence (keep): patient-level GroupKFold; discharge/post-outcome leakage; physiological plausibility; informative missingness; competing-risk/censoring mandate; PR-AUC + calibration mandate; alert burden/net benefit computation; age>89 handling; claims ceiling checks.

Missing, ranked:
1. Clinician-action/order proxy features for sepsis/deterioration targets (F1-F4).
2. Temporal validation and temporal calibration, with an explicit statement that Safe Harbor data cannot support them (F10, F11, F29).
3. Leave-site/source-out and source-site confound check (F8, F9).
4. Computed re-identification risk: uniqueness/k-anonymity incl. ZIP3 population rule, admission year, rare dx (F12-F14, F18).
5. Free-text columns: do not certify; require validated de-id with reported recall (F15-F17).
6. Credentialed-data/DUA warning for MIMIC-like schemas before any LLM call (F19).
7. External validation + PROBAST+AI-style domain flags in `/verify` (F26, F27).
8. Label-as-proxy checks (cost as need; readmission as policy label; death/hospice exclusion) (F23-F25).
9. Temporal plausibility checks (admit<=discharge, events after death) (F21).
10. DE-SynPUF "synthetic, structure-only" notice (F34).

Do-not-claim list: "complete Safe Harbor 18" (README line 149; gate text "screens all 18 categories"); "TRIPOD+AI" as a gate name; any "FDA/Joint Commission aligned" language; Epic v1 numbers as current; 1.000 benchmark scores as evidence on real data (datasets are "modeled on" real sources with injected flaws).
Built but not asked for in anything I read: no practitioner voice requested the three-sub-domain split or Hosmer-Lemeshow removal (absence of evidence only; no practitioner forums were reachable).

## Not found / could not verify
- Reddit (r/healthIT, r/medicine): arctic-shift API returned empty then "Too many requests"; no thread cited. HIMSS threads not searched.
- Texas AG v. Pieces Technologies (generative AI accuracy claims), FDA AI-device evidence stats (Wu 2021), Saeb 2017 subject-wise CV, Rajkomar/Chen fairness, real-world LLM PHI leakage incidents: searches refused (budget exhausted), no findings written.
- HHS de-identification guidance direct fetch returned 403; text relied on search summaries of the same pages. The rare-diagnosis point is hedged there.
- Primary pages for Kamran, Roberts, Wynants, Rocher, Agniel, Nestor were blocked (login/captcha) or PDF unreadable; numbers come from search summaries and are marked partial.
- No peer-reviewed critique of Diabetes-130 found; PCCP, Joint Commission/CHAI and HIPAA NPRM details are from secondary summaries.
