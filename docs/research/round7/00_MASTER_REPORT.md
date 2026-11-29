# Round 7 — Master Report: what the research says about agentml

Collected 2026-11-26/27 · 15 lane files (L01-L15), 410 findings · L01 and L02 (Reddit) are partial, see section 10.
Source files: `02_` to `15_` in this folder. Lane findings are cited as `L07 F3` (lane 07, finding 3).

## 0. How far to trust this

- **Most findings are `partial`**: the agents ran out of web-search budget (and one spend limit hit twice), so many
  items rest on search-result summaries or abstracts. Only a minority of sources were opened in full. Each lane file
  marks `partial` / `UNVERIFIED` per finding. Treat numbers here as leads to verify before they go in a public doc.
- **Reddit evidence is thin.** The archive API timed out or rate-limited in most lanes. Practitioner voice comes mainly
  from Hacker News, blogs and two partial Reddit lanes (L01: 13 findings, L02: 22). Reddit's site, mirrors and WebSearch
  never returned Reddit URLs; only the arctic-shift archive worked, by thread id or narrow date windows.
- **Vendor numbers are vendor numbers** (dbt, Snowflake, Monte Carlo, Fivetran...). Used here only for direction.
- Nothing here was tested against our code except where a lane says "we do / we lack" from reading the code. Verify
  against the repo before acting.

## 1. The ten conclusions (cross-lane, ranked)

1. **Our core bet is supported, our headline is not.** Evidence that deterministic validation helps agents is real:
   removing the data-file analyzer cut DABStep-hard from 45.2% to 27.0% (L05 F14); RADAR "Fail Loudly" got +35.9%
   relative on KramaBench (L05 F13); Hex says the harness, not the prompt, cut wrong edits from 21% to 3% (L12).
   But **no study tests industry-specific stats or 7-industry routing**, and **generic LLM-written skills/playbooks gave
   no significant gain in 7,560 runs** (L05 F15-16). Our playbooks are curated, but nobody has measured them.
   *Biggest strategic gap: run the harness on vs off on a DABstep/KramaBench-style task set and publish the number.*
2. **Nobody (vendors) verifies a new answer against domain invariants at run time** (L12). Vendors retrieve approved
   queries or run offline evals. That is the open slot for `/verify`. Threats: RADAR (academic) and WrenAI (18K stars,
   same Claude Code/MCP channel). We are **not unique in "domain context"**; our edge must be industry gates plus the
   machine-checkable report contract.
3. **Silent plausible-wrong output is the named enemy.** Most agent pipelines have at least one methodological failure
   whatever the harness (L05 F12); ~90% of failures are plan/implementation errors, not data selection (L03 F1);
   66% of developers say AI output is "almost right, but not quite" (L06 F13). Gates should check the **plan and
   assumptions**, not only the final number.
4. **Highest-value missing gate: the same entity in train and test**, plus cross-source duplicates (L04, L15, L07).
   EEG subject-vs-segment split: 99.8% vs 53.0% (chance); IEEE-CIS AUC 0.997 on seen vs 0.921 on unseen entities.
   Leakage is mostly invisible in the report text, so `/verify` must ask for the split procedure as structured fields.
5. **Verification must recompute, not ask another LLM.** Self-review caught 61% of wrong candidates; 78-86% of selectively
   analysed reports passed review (L05 F17-20, L15 F3). Record "analyses attempted" and add a perturbation-stability check.
6. **Audit's real failure is unproven data, not weak analytics**: ~17% of PCAOB-inspected audits had data/report
   deficiencies; "did not test completeness of the JE population" is a named finding (L08 F7). Add trial-balance
   reconciliation and extract provenance as first-class gates. SAP extracts break silently (unsigned amounts, key fan-out).
7. **Many of our thresholds are conventions, not science**: AUROC>0.95 leakage screen (no peer-reviewed basis), PSI
   0.10/0.25 (Lewis 1994 folklore), "IV>0.5 suspicious" (not in Siddiqi's list), min-n 5/30 (too small), k<5 in HR,
   Benford fixed MAD bands. Keep them, **label them "convention"**, add sample-size-aware context.
8. **Regulatory text in the repo is probably stale** (see section 3): SR 11-7 superseded 2026-04-17; CFPB circulars
   withdrawn; Reg B drops the effects test; EU AI Act Annex III moved to 2 Dec 2027.
9. **Security is a design constraint for an MCP studio**: `force` as a model-settable flag is the measured anti-pattern
   (479/960 injected deletes ran, L14 F9). Data is the attack channel (CSV cells, column names). No CSV-formula
   neutralisation, no small-cell suppression, weak pseudonymisation, lineage not tamper-evident (L14).
10. **Positioning: lead with what surveys measure** (quality, ownership, trust, "almost right"), not WoE/IV/Benford. No
    survey, expert or competitor lane asked for the statistics by name (L06, L03, L12). They are the mechanism, not the pitch.

## 2. Where this research confirms my earlier code review

| Review finding | Research support |
|---|---|
| #1/#2 PHI in payload, HIPAA gate over-certifies (fixed) | L09: "complete Safe Harbor 18" oversimplifies; free-text, ZIP3, re-ID not covered |
| #9 BG/NBD formula | L10 F6: `lifetimes` archived 2024-06-28; our fitter has no external reference check |
| #15 benchmark recall is self-reported | L09 F34 (DE-SynPUF synthetic), L05: no benchmark tests our features |
| #18 MCP `force` flag | L14 F9 |
| #10 seven number parsers | L08 F11: SAP/ERP sign and decimal conventions break silently |
| #3 / #7 (fixed) failed save, path/SSRF | L14 F5-6: EscapeRoute and Git MCP CVEs; our `resolve()+is_relative_to` is the right pattern, needs regression tests |

## 3. Claims in README/playbooks to soften, fix or delete

| Claim (where we say it, check README + playbooks) | Problem | Source |
|---|---|---|
| "80% of time is data cleaning" | Untraceable (2016 vendor survey, n~80); independent: 25-45% | L06 F1-4 |
| "$3.1T" bad data; "95% of GenAI pilots fail"; "80% of AI projects fail (RAND)" | Untraceable or misread | L06 F5-7 |
| "SR 11-7 requires..." | Superseded 2026-04-17 by SR 26-2 / OCC 2026-13 | L07 F1 |
| "AIR < 0.8 = violation" | Employment-law screen, not a lending standard; effects test removed (Reg B rule eff. 2026-07-21) | L07 F3-4, L11 |
| "IV > 0.5 per Siddiqi"; PSI 0.1/0.25 as standard | Convention; no derivation | L07 F5-6 |
| "95% of AML alerts are false positives" | No primary source | L07 F7 |
| "complete HIPAA Safe Harbor 18" (README ~l.149) | Heuristic name+regex screen; passing is NOT de-identification | L09 F2 |
| "TRIPOD+AI" gate name | TRIPOD+AI is a reporting checklist; the gate checks calibration | L09 |
| "1.000 recall / routing" benchmarks | Injected flaws on synthetic/"modeled-on" data; DE-SynPUF is synthetic | L09 F34, L05 |
| "LL144 / EEOC / GDPR compliant" | LL144 has no pass/fail ratio; 18/391 employers posted audits | L11 |
| "98% OTIF benchmark" as universal | Only Walmart Collect-Ready; per-retailer profiles needed | L11 |
| "Cpk 1.33 per NIST", "85% OEE world class" | Unverified / not universal | L11 |
| EU AI Act "Aug 2026" high-risk | Annex III now 2 Dec 2027; Annex I 2 Aug 2028 | L14 F16, L11 |
| Benford verdict from chi-square p / fixed MAD; MAD 0.0022 attributed to Nigrini | n floor 1,000-5,000; 0.0022 is an ISACA simulation value | L08 F1-3 |
| sMAPE as MAPE substitute; "MASE<1 vs seasonal naive" | FPP3 does not recommend sMAPE; M5: only 7.5% of teams beat best stat benchmark | L10 F5, F4 |
| "bots filtered before denominators" remedy | Can itself create SRM (MSN carousel case) | L10 F2 |
| SMOTE/resampling suggestions | No AUC gain, calibration damage (3 studies) | L15 F5 |
| "always time-split"; "use PR-AUC" | Overstated / contested | L15 F6, F10 |
| "unique domain context"; "accurate"; "replaces analysts" | Market converged on context layers; experts split | L12, L03 |
| Playbook prose improves accuracy | No evidence; generic skills p>=0.396 | L05 F15-16 |
| SoD compliance from a flat table | Needs user-role data | L08 F8 |
| "no code execution on host" (if claimed) | Not checked; Vanna/PandasAI had RCE CVEs, so verify `studio/` | L12 F4 |

## 4. Ranked roadmap

**P0 — safety and honesty (small, do first)**
1. Remove `force` from MCP arguments (operator-only env/CLI). [L14 F9]
2. Fix the section-3 table in README and playbooks (wording only).
3. CSV/formula-injection neutraliser on egress; prompt-injection hazard finding for free-text columns; document the
   "no external comms" invariant as a tested property (lethal trifecta). [L14 F1-4, L03 F22-23]
4. `quarantine_pii`: HMAC with operator secret, never write the secret to lineage/emitted code. [L14 F21]
5. Lineage: input/output content hashes, actor/model identity, hash chain (EU AI Act Art. 12 style). [L14 F17]
6. Security regression tests: symlink, `..`, Windows short names/ADS, zip members, SSRF redirect, zip bomb, emitted-code
   quoting fuzz. [L14 F5-6]
7. Healthcare: free-text columns "not certified"; MIMIC-like schema warning before any LLM call (PhysioNet DUA). [L09 F19]

**P1 — missing gates (cross-lane convergence = highest value)**
1. Entity/group key spans splits (+ seen-vs-unseen AUC); cross-source duplicate hashing; "label predictable from metadata
   columns alone" probe. [L04 F4-5, L15 G1/G9]
2. Structured split-procedure fields in `/verify`; `analyses_attempted`; perturbation-stability of headline findings;
   multiplicity ledger. [L04, L05 F17-20, L15 G7/G8]
3. Leakage **severity tiers** (label-dependent steps and duplicated rows = high; global scaling/imputation = low);
   AUROC "review" tier 0.85-0.95 with a drop-the-feature ablation as confirmation. [L04 F2, L15 F1]
4. Plan/assumption declaration with a check that results match; fan-out and join-cardinality gate; "outside the playbook"
   coverage finding instead of a guess. [L03 gaps]
5. Population completeness: trial-balance/control-total reconciliation; ERP sign convention, ledger filter,
   header/line reconciliation. [L08 F7-11]
6. Temporal gates: time-split required when a timestamp exists; adversarial train-vs-test AUC; temporal calibration; say
   plainly that Safe-Harbor-stripped dates cannot support them. Clinician-action proxy features (orders, cultures,
   antibiotics) as target proxies for sepsis/deterioration. [L09 F1, F3, L15 G2]
7. Calibration: Brier, slope/intercept, equal-mass ECE; AUC CI with an `n_pos<20` flag; sample-size sufficiency instead
   of fixed min-n. [L15 G4/G5/G12]
8. Benford: n floor, applicability/field-type guard (not IDs, dates, FX), per-group spike list, never "fraud". [L08 F1-2]
9. SRM: drop the row-share shortcut; per-arm bot-rate comparison; A/A and novelty/primacy checks; CUPED covariate must be
   pre-exposure. [L10 F1-2, F7]
10. HR/supply chain: DIR reported with significance + counts (never ratio-only hard-fail); configurable k with a named
    convention; per-retailer OTIF profiles; censored-fleet warning on C-MAPSS RUL. [L11]
11. Selection-bias / label-maturity / sentinel-code / near-perfect-separation (PaySim class) findings for banking. [L07 gaps]
12. Small-cell suppression on grouped outputs. [L14 F22]

**P2 — interop and positioning**
1. Export gates to **ODCS v3.x `quality`** and results as an **OpenLineage `dataQualityAssertions` facet**; keep our
   statistical gates as `custom` entries. Do not invent a new DSL; do not target GX suite JSON or SodaCL. [L13 F1-3, F19]
2. Replace free-text `QualityGate.validation_logic` with `{metric|type, arguments, operator, threshold, unit, dimension}`.
3. `last_validated` and version on gates and playbooks (semantic layers die of staleness). [L13]
4. Add a `owner` field and per-industry metric definitions (dbt: ~50% cite ambiguous ownership). [L06 gaps]
5. Ship acceptance sets / golden questions per industry (what users and vendors both ask for). [L12 gaps]
6. Cost/bytes guard in Studio; coverage and clarification step for ambiguous metrics. [L03]
7. **Harness on/off benchmark** (see conclusion 1). Without it, "improves agent accuracy" stays unproven.
8. Memory/learning features (if ever added) must require gate-pass plus human approval before persisting (Vanna #1103). [L12 F5]

**P3 — fix or drop**
- Remove sMAPE advice; keep MASE/RMSSE/WAPE with zero-scale handling. Stop recommending SMOTE.
- BG/NBD: add holdout and external-reference check, grain check (order vs line item). [L10 F6]
- Stockout zeros = censored demand, not outliers. [L10 F8]
- Foundation-model forecasts: require a pretraining-overlap / temporal-barrier caveat. [L10 F3]
- Do **not** build: a new gate DSL, generic cell-level error detection (Raha/Baran parity), formal DP or synthetic data,
  any "compliance" claim.

## 5. Per-domain gaps (short)

- **Banking** (L07): no tiering/materiality/model-inventory fields; fairness gate shaped around AIR; add jurisdiction,
  significance, "protected attribute absent -> cannot test"; PaySim-style label-in-balance leak; group-vs-time split gate.
- **Accounting** (L08, L02): reconciliation to control total, preparer/approver/source columns, entity-baseline off-hours
  rules, risk-ranked combination with per-type coverage, explainable flags (MindBridge's top complaint). Practitioners call
  Benford "low value, noisy": use it per group, never as a verdict.
- **Healthcare** (L09): order-proxy gate, temporal validation, leave-site-out, computed re-ID risk (k-anonymity incl. ZIP3
  rule), label-as-proxy (cost as need), temporal plausibility (admit<=discharge, events after death), informative
  missingness severity `warning` for mortality/sepsis targets. Analysts' pain is trust and silos, so explain gates simply.
- **E-commerce / time series** (L10): sequential SRM, A/A, CUPED timing, BTYD calibration window, skill score vs ETS with
  per-level breakdown. Cross-source reconciliation (Meta vs Shopify vs payouts) is wanted but needs a multi-table harness.
- **Supply chain / HR** (L11): see P1.10. Also bullwhip must be computed at SKU/location on deseasonalised data; IBM HR is
  fictional so accuracy on it proves nothing.
- **Security/governance** (L14): P0 list. Already good and worth keeping: ingest-root confinement, SSRF public-IP check,
  capped download, versioned datasets, audited force, PHI column redaction, emitted reviewable code.

## 6. Thresholds with weak or no support (label them "convention")

AUROC>0.95 single-feature screen and `_AUROC_MIN_CLASS_ROWS=5`/`_TOTAL_ROWS=30`; PSI 0.10/0.25; IV 0.02/0.1/0.3 (Siddiqi)
and "0.5 suspicious"; duplicates >2%; missing >20%; zeros >60%; Benford MAD bands; SRM p<0.001 and 20/80 row-share;
HR k<5; OTIF 98%; Cpk 1.33; bot 5 events/sec. Sources: L15 gaps, L07, L08, L10, L11. A fuller table with citations is in
`15_stats_methodology_kaggle.md` (Gaps).

## 7. Positioning summary

- **Real strengths** (research-backed): deterministic checks sidestep the "LLM judge" problem and nondeterminism vendors
  admit to (L12 F6, L03 F16-19); pre-analysis profiling has an ablation behind it (L05 F14); local checks cost ~0 per call
  versus metered vendor pricing (L12 F7); guarded actions beat exec-LLM-code wrappers that keep getting CVEs (L12 F4).
- **Real threats**: RADAR-style runtime validation bundled by Hex/Databricks/OpenAI; WrenAI in our distribution channel;
  a plain coding agent plus a warehouse as the substitute; frontier labs productising internal context+eval stacks (L12).
- **Message**: "numbers you can trust and a report you can machine-check" rather than "we have many statistics".

## 8. Not researched / still open

Most Reddit threads (L01 not covered: r/excel, r/statistics, r/MachineLearning 2020-2022, Copilot, Julius, 2015-2017) and
other practitioner forums; Hex/Mode/Snowflake/Databricks surveys; IFRS 9/CECL, proxy
discrimination and fair-lending enforcement cases; Amazon hiring tool, HireVue, HRIS export problems, UoM incidents;
WMS/ERP/TMS mismatches; QuickBooks/NetSuite/multi-currency cutoffs; DSEval, DS-1000, BIRD, TableBench, MAST per-mode
numbers; WoE/IV threshold provenance and grandmaster data-check checklists; ThoughtSpot, Sigma, Mode, Tableau, Gemini in
Sheets, Claude analysis tool; Kohavi book, Booking.com, DoorDash CUPAC. A follow-up round with a larger search budget
should start there.

## 9. File index

`02_reddit_domains` (partial, 22) · `03_hn_experts_blogs` (32) · `04_academic_leakage_dataquality` (21) ·
`05_llm_data_agent_benchmarks` (24) · `06_surveys_industry_reports` (20) · `07_banking_finance` (21) ·
`08_accounting_audit` (26) · `09_healthcare` (36) · `10_ecommerce_timeseries` (38) · `11_supplychain_hr` (27) ·
`12_competitors_llm_analytics` (33) · `13_dataquality_tools_semantic_layer` (28) · `14_security_privacy_governance` (33) ·
`15_stats_methodology_kaggle` (36) · `01_reddit_core` (partial, 13).

## 10. L01 Reddit core addendum

Source: `01_reddit_core.md` (13 findings, about 11 threads read in full via arctic-shift; partial lane). Nothing here
contradicts the report; it adds real voices to points already made.

1. **Unchecked hallucinated numbers reached leadership** (L01 F1, r/analytics, Feb 2026, score 2176, 454 comments): an AI
   metrics agent gave invented numbers and a person caught it by accident; the top reply asks if anyone smoke-tested it.
   Single anecdote, later moderator-removed, one commenter doubts it. Supports `/verify` reconciling agent numbers to source.
2. **Coding agents introduce leakage even when told not to** (F2, Dec 2025): Cursor fits scalers on the full dataframe despite
   explicit temporal instructions. Put the guard in the tool, not the prompt: a fit-before-split guard on the preprocessing
   action (matches P1.2 and L15 G3).
3. **The 2018 r/MachineLearning leakage thread (score 114) is a ready taxonomy** (F7): oversampling before CV, global scaling,
   full-data feature selection, future-looking rolling features, post-outcome columns, group overlap across folds. Use it as the
   test list for the leakage gates.
4. **Practitioners think "what was knowable at prediction time"** (F3, F4): name-based leakage detection is not enough, which
   backs user-declared prediction-time availability per column (L15 G14). A leaky model can still win an internal bake-off and
   nobody acts on it, so soften any "leakage flag = bad model" wording.
5. **Skeptics and enthusiasts agree on what makes agents work** (F13, r/dataengineering, 2026): text-to-SQL works only with a
   curated semantic layer (documented columns and metrics, consistent filters and exclusions). This is the case for our playbooks,
   and it agrees with L03 and L13.

Still open for Reddit: nothing from r/excel, r/statistics, r/MachineLearning 2020-2022, Copilot or Julius; 2015-2017 uncovered.
