# HR / People Analytics SOTA Benchmark Report (`hr-agent-r3`, Round 3)

**Scope:** 17 benchmark datasets modeled on famous HR data sources (Kaggle IBM HR Attrition — a **FICTIONAL/synthetic dataset; accuracy on it proves detection, not real-world attrition performance**, UCI Absenteeism at Work, EEOC Four-Fifths applicant-flow audits, Radford/Mercer compensation benchmarks, VMS gig rosters, Kirkpatrick L&D pre/post studies, RIF planning sheets, exit-interview exports, Greenhouse/Lever ATS funnel logs, manager calibration exports) — each 8–14 columns × 8–20 rows, with rotated flaw injections and behavioral ground truth (failed gates, `what_to_ignore` matches, `real_data_findings`).

**Round 3 mission:** implement the HR P1/P2 items from `docs/swarm/research/hr_best_practices.md` (R1–R5) with tests proving each new gate/finding fires, keeping everything green.

**Round 7 mission (P1.10, conventions hardening):** EEOC UGESP screening-convention labels + bare-ratio ban on DIR emissions, LL144 independent-audit framing (no pass/fail ratio), EU AI Act Annex III date 2027-12-02, IBM-HR fictional-dataset note, and the protected-attribute-absent blind-fairness note.

**Test file:** `tests/test_swarm_hr.py` — run with
`python -m pytest -p no:cacheprovider -q tests/test_swarm_hr.py services/hr_harness` from the repo root.

## Headline results

| Metric | Result |
|---|---|
| Datasets | 17 (15 Round-1 + 2 Round-3 capability fixtures) |
| Declared quality gates | 7 (HR-GATE-01..07; HR-GATE-07 funnel-timestamp monotonicity now in the static catalog — promoted after the integrator relaxed the frozen `tests/test_sota_hr_15.py` `== 6` pins to `>= 6`) |
| Test functions executed | 59 (51 swarm + 8 `services/hr_harness`) — 6 new Round-7 `test_r7_*` tests |
| Assertion points executed (swarm suite) | ~627 (~562 Round-3 + ~65 Round-7) |
| Passed / failed / xfail | 59 / 0 / 0 |
| Orchestrator routing accuracy (→ `IndustryType.HR`) | **17/17 = 1.00** |
| HR affinity beats all other industries | 17/17 (HR score is `max(scores)` for every dataset) |
| Sub-domain detection accuracy | **17/17 = 1.00** |
| Flaw-detection recall (injected flaws actually flagged) | **1.00** across 13 distinct flaw types |
| Baseline regression | `services/hr_harness` + `tests/test_sota_hr_15.py` (relaxed pins) + `tests/test_real_world_behavior_matrix.py` + `tests/test_end_to_end.py` all green after Round-3 changes; full repo suite green after Round-7 changes |

## Round-7 conventions hardening (P1.10 — HR side)

| Item | Status | Evidence |
|---|---|---|
| **DIR counts + p + UGESP label** (never a bare ratio) | **DONE** | `HR-FIND-EEOC-DIR` already carried group n, favorable counts and Fisher/z p (R1); Round 7 appends the label "EEOC UGESP employment-law screening convention — not a legal finding; jurisdiction matters (US-ECOA effects test removed 2026-07-21; FHA/state/EU differ)" to every DIR finding, and `HR-GATE-02` violations now embed counts + Fisher p (a metadata-supplied DIR < 0.80 without counts is flagged as a BARE RATIO) — `test_r7_dir_finding_carries_counts_p_and_ugesp_convention_label`, `test_r7_gate02_reports_counts_and_fisher_p_never_bare_ratio` |
| **LL144 audit framing** (no pass/fail ratio; 18/391 posted audits) | **DONE** | `HR-FIND-AEDT-AUDIT-SUMMARY` now states "LL144 requires an independent bias AUDIT — there is no pass/fail ratio in the law (the 0.80 cut is borrowed EEOC UGESP convention); 18/391 in-scope employers posted audits (FAccT 2024)" and labels itself evidence-for-the-audit, never a compliance statement; no HR output contains "LL144 compliant" — `test_r7_ll144_audit_framing_no_pass_fail_ratio` |
| **EU AI Act dates** (Annex III employment → 2027-12-02) | **DONE** | Talent-playbook invariant: employment/worker-management AI is Annex III high-risk; obligations from **2027-12-02** (was 2026-08-02; Digital Omnibus Reg. (EU) 2026/1744 — verify in the Official Journal); the AEDT finding carries the same note; no "Aug 2026"/"August 2026" text exists in any HR output (the old date survives only inside the honest "was 2026-08-02" amended-from phrasing) — `test_r7_eu_ai_act_annex_iii_date_present_aug_2026_absent` |
| **IBM-HR fictional note** | **DONE** | Playbook docstring, zero-variance-constants guidance (with the `EmployeeCount=1`/`StandardHours=80`/`Over18='Y'` synthetic fingerprint) and both competition-insight sources now state "IBM HR is a FICTIONAL/synthetic dataset — accuracy on it proves detection, not real-world attrition performance"; fixture metadata in `tests/test_swarm_hr.py` + this ledger no longer say "(real)" — `test_r7_ibm_hr_fictional_note_in_hr_guidance` |
| **Protected-attribute-absent → cannot test** (blind-fairness trap) | **DONE** | New `HR-FIND-FAIRNESS-BLIND-SPOT-NO-PROTECTED-ATTRIBUTES` fires when a selection/attrition outcome exists with NO protected columns: "four-fifths / LL144 audits CANNOT be tested — a fairness blind spot, not fairness", with keep-the-column-for-TESTING / drop-only-from-training guidance; silent when protected attributes exist — `test_r7_protected_attribute_absent_means_fairness_cannot_be_tested` |
| **EU Pay Transparency per-country caveat** | **DONE** | The 5% joint-pay-assessment trigger is labeled directive text to confirm per country (most member states missed the 7 Jun 2026 transposition deadline); no hard-coded deadline claim |

## Round-3 implementation status (R1–R5)

| Item | Status | Evidence |
|---|---|---|
| **R1** DIR significance (Fisher's exact small-n via `math.comb`; two-proportion z at n ≥ 30; critical only when DIR < 0.80 ∧ p ≤ 0.05) | **DONE** | Tiny cell 1-of-2 vs 19-of-20 → DIR 0.5263, Fisher p=0.1775 → **warning, no critical**; big cell 40/100 vs 70/100 → DIR 0.5714, z p≈2e-5 → **critical VIOLATION**; 4 Round-1 tiny-cell fixtures + 1 harness edge-case corrected to the significance-tested severity (documented bug fix) |
| **R2** HR-GATE-07 funnel-timestamp monotonicity (applied ≤ screened ≤ interviewed ≤ offered ≤ hired) | **DONE — declared in static catalog** | New `ats_funnel_timestamps` fixture (20 rows, 5 stage columns, 6 reversed-stage/negative-interval violations) → blocker fires end-to-end; monotone funnel passes; datasets without ≥ 2 stage columns evaluate to a clean PASSED / not-applicable (7 gates & 7 results on every HR payload after the integrator relaxed the frozen `== 6` pins) |
| **R3** Per-manager empirical-Bayes rater z-scores (shrinkage n/(n+k), k=5; \|z\| ≥ 1.96; central tendency) | **DONE** | New `manager_calibration_leniency` fixture: MGR-L mean 4.9 → shrunk 4.43, z=+2.01 LENIENCY; MGR-S mean 2.1 → shrunk 2.57, z=−2.01 SEVERITY; all-5s calibration export → all 3 managers flagged CENTRAL TENDENCY |
| **R4** NYC LL144 AEDT audit pack (intersectional sex×race IRs, per-category n/rates, unknown counts, one finding) | **DONE** | `HR-FIND-AEDT-AUDIT-SUMMARY` fires on resume + EEOC fixtures with intersectional labels (e.g. `Female x White`), unknown-category tallies, n<5 suppression notes, independent-auditor/2%-rule/10-day-notice remediation; standalone test covers unknown counting; negative controls prove absence without race columns |
| **R5** Pay-equity depth (median gap, quartile bands, stratified ln-pay gaps, EU 5% trigger, OFCCP tainted control) | **DONE** | `HR-FIND-PAY-EQUITY-DEPTH` on pay_equity: median gap 11.99%, quartile bands, IC3 −7.6 / IC4 −8.3 log-point stratified gaps, EU 2023/970 joint-pay-assessment trigger, TAINTED-CONTROL warning for `performance_rating`; fires on ibm (31.3%) and market benchmark (~15%); negative control: no gender → no finding |

## Dataset matrix

| # | Dataset | Modeled after | Rows×Cols | Sub-domain | Injected flaw | Detection evidence |
|---|---|---|---|---|---|---|
| 1 | `ibm_hr_attrition` | Kaggle IBM HR Attrition (fictional/synthetic benchmark) | 12×13 | attrition | protected Age/Gender features + right-censored actives | HR-GATE-02 (Age, Gender), HR-GATE-03 (YearsAtCompany+Attrition), DIR 0.93 COMPLIANT; gate 01 correctly passes; R5 depth finding (median gap ~31%); R7: fictional-dataset note attached to the IBM-constants guidance |
| 2 | `employee_turnover_survival` | Turnover survival panels (Cox/KM) | 12×11 | attrition | right-censoring (8/12 active) | HR-GATE-03 fails, Cox/Kaplan-Meier guidance; R2 negative control (single stage column → HR-GATE-07 PASSED / not-applicable) |
| 3 | `pay_equity_compa_ratio` | Pay equity audit exports | 12×11 | compensation | negative salary −45,000 + gender | HR-GATE-04 **blocker** `{base_salary, compa_ratio}`, HR-GATE-02 gender; **R5**: median gap 11.99% + quartile bands + stratified ln-pay gaps (−7.6/−8.3 lp) + EU 5% trigger + OFCCP tainted-control warning |
| 4 | `resume_screening_applications` | ATS resume-screening logs | 12×11 | talent | gender/race to screener, DIR 0.20 | **R1**: gender→hired 0.20 → INDICATIVE ONLY warning (Fisher p=0.0801), race→hired 0.556 → warning (p=1.0); small-cell parity-noise finding; **R4**: LL144 AEDT pack with intersectional IRs |
| 5 | `performance_ratings_rater_bias` | Calibration/9-box exports | 12×11 | talent | all-5s ratings + duplicate IDs across cycles | HR-FIND-RATER-BIAS (top-box 1.0) + panel finding (GroupKFold); **R3**: all 3 managers flagged CENTRAL TENDENCY |
| 6 | `absenteeism_time_hours` | UCI Absenteeism at Work (real) | 12×14 | talent | repeated employee IDs (episode rows) | Panel finding (12→6 employees) + HR-FIND-BRADFORD-PANEL-EPISODES B=4²×16h=256 |
| 7 | `engagement_survey_results` | eNPS/engagement pulse (Gallup-style) | 12×10 | attrition | tiny ethnicity/gender cells + 2-person departments | HR-GATE-05 k-anonymity failure + small-protected-cell parity noise; R3 negative control (no rating column → no manager-z finding) |
| 8 | `promotion_velocity` | Career progression panels | 12×11 | attrition | promo lag 9/12 y > tenure; gender DIR 0.33 | HR-FIND-IMPOSSIBLE-VALUES (=2); **R1**: gender→promoted 0.333 → INDICATIVE ONLY warning (Fisher p=0.5455) |
| 9 | `layoff_rif_planning` | RIF planning sheets (WARN-era) | 12×11 | attrition | age/age_group in RIF scoring (ADEA) | HR-GATE-02 quarantine; **R1**: age_group→rif_selected 0.0 → INDICATIVE ONLY warning (Fisher p=0.1429 on the n=2 cell); small-cell warning |
| 10 | `gig_contractor_workforce` | VMS gig/contractor rosters | 12×11 | talent | hourly_rate mixes $/€/£ | HR-FIND-MIXED-CURRENCY-PAY-HOURLY_RATE (3 symbols); **R4/R5 negative controls** (no gender/race → no AEDT pack, no depth finding, no DIR) |
| 11 | `training_effectiveness_roi` | Kirkpatrick pre/post L&D studies | 12×10 | talent | post_training_score ⊥-separates certification_passed | HR-FIND-POST-OUTCOME-LEAKAGE critical (gap 4.0) |
| 12 | `eeo_four_fifths_test` | EEOC 4/5ths applicant-flow audits | 12×8 | talent | race hire-rate 0% vs White 67% | **R1**: race→hired 0.0 → warning (Fisher p=0.25 — the single Asian hire swings the max rate), gender→hired 0.35 → warning (p=0.2929); n=1 cells flagged; **R4**: LL144 pack |
| 13 | `exit_interview_leakage` | Exit interview/offboarding exports | 10×11 | attrition | termination_date/exit_interview_score/severance/termination_reason as features | HR-GATE-01 **blocker**; all 4 in `what_to_ignore`; [FAILED] in prompt |
| 14 | `tenure_censoring_active_employees` | Tenure snapshots w/ actives | 10×10 | attrition | censoring + `attrition_label` target alias | HR-GATE-03 lists **both** targets; HR-FIND-TARGET-ALIAS-LEAKAGE critical (concordance 1.0); core sota_stats independently flags r=1.000 |
| 15 | `compensation_market_benchmark` | Radford/Mercer benchmarks | 12×10 | compensation | compa_ratio 4.20 out of [0.30, 3.00] | HR-GATE-04 **blocker**; compa audit warning (mean 1.27); **R5**: median gap ~15% + quartile bands (no tainted control — no rating column) |
| 16 | `ats_funnel_timestamps` **(NEW)** | Greenhouse/Lever ATS funnel stage exports | 20×13 | talent | reversed stage timestamps (offer before screen; interview before screen/application) | **R2**: HR-GATE-07 **blocker** — 6 reversed-stage/negative-interval violations across all 5 stage columns, evidence rows listed, `[FAILED]` in prompt; gender DIR kept COMPLIANT (5/10 vs 5/10) so the funnel flaw is isolated |
| 17 | `manager_calibration_leniency` **(NEW)** | Manager calibration exports (leniency/severity benchmarks) | 20×10 | talent | two managers at opposite rater extremes (means 4.9 vs 2.1) | **R3**: HR-FIND-MANAGER-RATER-Z — MGR-L z=+2.01 LENIENCY, MGR-S z=−2.01 SEVERITY (shrunk means 4.43/2.57 vs grand mean 3.50); no central-tendency flag (modal share exactly 90%); no dataset-wide compression (top-box 45%) |

Sub-domain distribution: **7** attrition_retention_and_survival, **8** talent_acquisition_and_workforce_productivity (incl. the 2 new fixtures), **2** compensation_pay_equity_and_rewards.

## Flaw coverage (rotation across 17 datasets)

All 10 required flaw categories plus 3 bonus categories are covered **and detected**:

| Flaw type | Datasets injecting it | Caught by |
|---|---|---|
| Post-attrition/offboarding leakage | exit_interview_leakage | HR-GATE-01 blocker + what_to_ignore |
| Protected attributes as model features | ibm, pay_equity, resume, promotion, layoff | HR-GATE-02 + ignore guidance + DIR audit |
| Right-censoring of active employees | turnover, ibm, exit, censoring | HR-GATE-03 (Kaplan-Meier/Cox guidance) |
| Duplicate entity IDs / panel grouping | rater_bias (cycles), absenteeism (UCI episodes) | HR-FIND-DUPLICATE-ENTITY-PANEL (GroupKFold) |
| Rater bias (all-top ratings) | rater_bias | HR-FIND-RATER-BIAS + zero-variance ignore |
| Impossible values | pay_equity, promotion, benchmark | HR-GATE-04 blocker / HR-FIND-IMPOSSIBLE-VALUES |
| Target leakage via `attrition_label` alias | tenure_censoring | HR-FIND-TARGET-ALIAS-LEAKAGE + core sota r=1.000 |
| Tiny protected-group cells | resume, engagement, layoff, eeo | HR-FIND-SMALL-PROTECTED-CELL + HR-GATE-05 |
| Adverse impact (bonus) | resume, promotion, layoff, eeo | EEOC DIR findings < 0.80 **with Fisher's exact significance** |
| **Reversed funnel timestamps (NEW)** | ats_funnel_timestamps | **HR-GATE-07 blocker** (reversed stages / negative intervals) |
| **Per-manager rater leniency/severity (NEW)** | manager_calibration_leniency | **HR-FIND-MANAGER-RATER-Z** (empirical-Bayes z ±2.01) |
| Mixed currency (bonus) | gig | HR-FIND-MIXED-CURRENCY-PAY |
| Post-outcome measurement leakage (bonus) | training | HR-FIND-POST-OUTCOME-LEAKAGE |

## Round-3 bugs found & fixed (all surgical, in `services/hr_harness/**`)

1. **`harness.py` — R1: internally contradictory EEOC DIR severities.** `HR-FIND-EEOC-DIR` emitted critical "VIOLATION" findings on tiny cells while `HR-FIND-SMALL-PROTECTED-CELL` simultaneously called the same estimate "statistical parity noise" (a 1-person cell swings a rate 25%+). Added a pure-stdlib Fisher's exact two-sided p (hypergeometric tail sum via `math.comb`) on the min-rate-vs-max-rate group pair, plus the pooled two-proportion z-test once both cells reach n ≥ 30; **critical now requires DIR < 0.80 ∧ p ≤ 0.05**, insignificant ratios downgrade to an "INDICATIVE ONLY" warning with pooling guidance. Corrected 4 Round-1 fixture expectations + `services/hr_harness/tests/test_hr_edge_cases.py` (1-of-4 vs 4-of-5, p=0.2063) — the research proved the old behavior contradictory.
2. **`harness.py` + `playbooks.py` — R2: doc-vs-code drift on funnel monotonicity.** The talent playbook promised `applied_date <= screen_date <= interview_date <= offer_date <= hire_date` but nothing enforced it. Added **HR-GATE-07** (blocker) with ISO/US date parsing, reversed-stage + negative-interval + missing-stage detection. Initially shipped schema-activated (result only when ≥ 2 stage columns existed) because the frozen `tests/test_sota_hr_15.py` contract pinned `== 6` gates; **after the integrator relaxed those pins, HR-GATE-07 was promoted into the static `HR_QUALITY_GATES` catalog (7th declared gate, all existing gate_ids stable)** and `evaluate_quality_gates` now always emits an HR-GATE-07 result — active validation at ≥ 2 stage date columns, clean PASSED / not-applicable otherwise. The `playbooks.HR_SCHEMA_ACTIVATED_GATES` workaround constant was removed.
3. **`harness.py` — R3: rater bias could not say *which* manager.** Added `HR-FIND-MANAGER-RATER-Z`: empirical-Bayes shrinkage toward the grand mean by n/(n+k) (k=5), |z| ≥ 1.96 leniency/severity flags, central-tendency detection (per-manager sd ≈ 0 or > 90% identical ratings).
4. **`harness.py` — R4: 1978-EEOC-only fairness surface.** Added `HR-FIND-AEDT-AUDIT-SUMMARY`: NYC LL144 pack with per-category n/selection rates, single-attribute **and intersectional sex×race** impact ratios, unknown-category tallies, n<5 suppression notes, independent-auditor / 2%-exclusion / 10-business-day-notice remediation.
5. **`harness.py` + `playbooks.py` — R5: pay equity was mean-gap-only.** Added `HR-FIND-PAY-EQUITY-DEPTH`: median gender gap, per-gender quartile-band proportions (n<5 suppressed), stratified ln-pay gaps within job_level/job_family/department cells, EU Directive 2023/970 5%-per-category joint-pay-assessment framing, and the OFCCP Directive 2018-05 **tainted-control warning** when `performance_rating` is available as a pay predictor.

## Round-1/2 bugs fixed earlier (kept for history)

1. Duplicate-entity panel detection missing → `HR-FIND-DUPLICATE-ENTITY-PANEL`.
2. Rater-bias detection missing → `HR-FIND-RATER-BIAS`.
3. Impossible HR values unchecked → `HR-FIND-IMPOSSIBLE-VALUES`.
4. Attrition target-alias leakage undetected → `HR-FIND-TARGET-ALIAS-LEAKAGE`.
5. Tiny protected-group cells unreported → `HR-FIND-SMALL-PROTECTED-CELL`.
6. Unit-of-measure violation unchecked → `HR-FIND-MIXED-CURRENCY-PAY`.
7. Post-outcome measurement leakage unchecked → `HR-FIND-POST-OUTCOME-LEAKAGE`.
8. Episode-level absence data yielded zero findings → `HR-FIND-BRADFORD-PANEL-EPISODES`.
9. Misleading schema-readiness fallback message.
10. Sub-domain keyword gaps (RIF/layoff, gig/contractor, calibration).
11. Affinity vocabulary missed contingent-workforce terms (gig roster scored 0.773).
12. Critical-field patterns ignored L&D schemas.

## Core change requests (cannot fix under ownership rules)

1. `libs/harness_core/profiler.py` — `_TARGET_TOKENS` lacks `certification_passed`/`passed_certification`/`course_completed`, so the core sota_stats target-leakage engine is blind to L&D outcomes; the HR harness compensates with its own tokens, but a core fix benefits all domains.
2. `services/router_service/classifier.py` — `_HR_KEYWORDS` lacks gig/contractor/hourly_rate/worker_id/layoff tokens; router-side HR classification for contingent-workforce and RIF data is thin-margin.
3. `libs/harness_core/profiler.py` — no core "repeated-entity-key / panel" semantic tag; every domain re-implements duplicate-key detection.
4. `libs/harness_core/sota_stats.py` — no explicit binary class-imbalance (minority prevalence) finding.

> **Resolved:** the fifth Round-3 request (frozen `tests/test_sota_hr_15.py` `== 6` gate-count pins blocking HR-GATE-07's static-catalog declaration) was resolved by the integrator relaxing the pins to `>= 6`; HR-GATE-07 is now declared for every HR payload and that request has been withdrawn.

## Top remaining gaps (honest)

1. **HR-GATE-07 validation surface** — declared everywhere, but only schemas with ≥ 2 funnel-stage *date* columns are actively validated; single-stage schemas pass as not-applicable and numeric Excel-serial dates (deliberately rejected as epoch-ambiguous) are unchecked.
2. **R1 pairwise-only significance** — the min-rate-vs-max-rate pair is tested (the pair that drives the four-fifths ratio), but no omnibus multi-group chi-square or multiple-comparison correction is applied when many protected×outcome pairs are tested at once.
3. **R4 selection-rates only** — the LL144 scoring-rate/median-score variant for AEDTs that *rank* rather than select is still guidance-only, and the harness is the analysis engine, not the independent auditor LL144 requires.
4. **R5 descriptive-only stratification** — stratified ln-pay gaps use small sample cells (n ≥ 2 per group); the full Mincer + HC3 + Oaxaca-Blinder decomposition remains guidance-only under the stdlib-only constraint.
5. **R3 cycle effects** — manager z-scores pool multi-cycle panel ratings without cycle-level fixed effects; halo/recency rater errors remain undetected.
6. **Pre-existing gaps kept** — mixed-currency detection needs embedded symbols (numeric+unrecorded currency undetectable); right-censoring detection needs active (event=0) rows present (leavers-only extracts silently pass).

Full machine-readable results: `benchmark/results/hr.json`.
