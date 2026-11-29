# Master Gap Analysis — Harness vs. Industry Best Practices

_Synthesized from 8 fact-based research reports (web-sourced + code-verified). Sources: each domain report in this folder. Generated 2026-11-25._

## 1. Verdict

**Where the harness is AHEAD of industry** (verified, not opinion):

| Capability | Evidence |
|---|---|
| Post-outcome/leakage quarantine | No data-validation tool (Great Expectations, deequ, TFDV, pandera, Soda, dbt) models target leakage — their taxonomies stop at nulls/ranges/uniqueness. We ship token libraries + live blocker gates + AUROC > 0.95 screen. |
| Domain-impossible values & entity-grouped splits | No competitor ships physiological plausibility bounds, GroupKFold/OOT mandates, or panel-duplicate detection. |
| Injected-flaw benchmark | 145 datasets, 2,637 assertions, CI gate (`--check`) — no industry analog exists; SOTA benchmarks (DiscoveryBench, DABstep) test agents, not harnesses. |
| 2026 literature validation | Ambig-DS, RADAR, "Walk Before You Run" independently recommend exactly our architecture: a deterministic, inspectable pre-analysis artifact to catch silent misframing and plausible-but-wrong numbers. |

**Where the harness is BEHIND** — 5 systemic patterns confirmed across all 7 domains:

1. **Detection strong, computation prose-only.** CUPED, BG/NBD + Gamma-Gamma, Fisher's exact, PSI, Brier calibration, Cpk, Tobit uncensoring, Croston — all recommended in text, **none computed**. The harness is a diagnostic gatekeeper, not an analyzer.
2. **Regulatory surfaces missing.** ECOA/Reg B/CFPB fair lending (banking: zero coverage), NYC LL144 AEDT audits (HR), EU AI Act Annex III / EU Pay Transparency Directive, HIPAA Safe Harbor **18 identifiers → only ~8 implemented** (10 categories absent: fax, beneficiary, account, license, vehicle, device, URL, IP, biometrics, photos; age>89 aggregation promised in remediation text, unimplemented), ISA 240 rare-account/rare-user tests (every commercial JET tool has them), FinCEN multi-day structuring.
3. **Doc-vs-code drift.** Playbooks advertise checks that don't exist: accounting (fuzzy duplicates, three-way match, sequence gaps, DSO/CCC, MUS math), healthcare (provider upcoding Z-scores — the code parrots a pre-labeled `upcoding_flag` column instead), timeseries (MinT coherence described, never checked; wide `d_1..d_k` M5 grids **explicitly bypass** gates 02/06), banking (mislabeled gates in playbook doc; SR 11-7 citation superseded by SR 26-2 April 2026).
4. **Advisory-only architecture.** Every winning agent framework (TaskWeaver, Data Interpreter 94.9% DABench, DatawiseAgent) uses sandboxed execution feedback; we emit a prompt and hope. No machine-verifiable output contract, no `/verify`, no statefulness (deequ/Soda do cross-run drift detection).
5. **Benchmark/threshold drift.** OEE warning at 80% vs. world-class 85%; OTIF 90% vs. Walmart's 98%/95% mandate; early deliveries counted on-time (Walmart counts misses); bullwhip ratio raw-variance instead of the normalized formula in our own playbook; cold-chain test data ships 14.6°C excursions that trigger **zero** findings; SPC Cpk 0.62 out-of-spec row unflagged.

## 2. Consolidated P1 Improvements (per report, ready to implement)

### Architecture (meta-report)
- **A1.** Machine-verifiable agent contract: `agent_checklist` JSON with `satisfied:false` flags + per-sub-domain JSON Schema + `/verify` endpoint (P1/S)
- **A2.** Declarative gate specs + failing-row evidence in `GateCheckResult.evidence` (P1/M — roadmap item upgraded P3→P1 by convergent GX/deequ/pandera/Soda evidence)

### Banking
- **B1.** Monotonic quantile WoE/IV engine (5–10 bins, per-bin WoE table, `monotone_constraints` vector)
- **B2.** PSI/CSI drift finding (chronological 70/30, 0.10/0.25 bands)
- **B3.** Fair-lending gate BNK-GATE-07 (ECOA protected-class proxies, adverse-action reason codes, AIR/SMD testing)
- **B4.** Calibration & EL hygiene (Brier + decile reliability; CCF×undrawn EAD)
- **B5.** Multi-day structuring aggregation + alert-budget metrics (VDR/top-K)

### Accounting
- **C1.** Fuzzy duplicate-payment engine (Levenshtein ≤ 1 + ±3% amount tolerance + date window)
- **C2.** Complete Benford (first-two-digit MAD 0.0022 Nigrini threshold, n≥100 guard, demote chi-square)
- **C3.** ISA 240 rare-account/rare-user tests + composite JE risk score (weighted: SoD 35/weekend 20/backdated 20/round 15/rare-account 25)
- **C4.** Three-way match + voucher sequence-gap detection
- **C5.** Materiality wiring (SAB 99 $ exposure scaling, days-past-due recompute)

### Time-Series
- **T1.** Wide `d_1..d_k` day-grid audit (M5 flagship schema currently auto-passes)
- **T2.** Hierarchical coherence gate (Total == Σ children per timestamp) + cross-series lead-lag leakage
- **T3.** Probabilistic evaluation gate (quantile grid, pinball/WIS/interval-score — M5 ran an Uncertainty track; we cover zero of it)
- **T4.** TS_GATE_03 → CV-plan emitter (walk-forward origins, purge/embargo ≥ H from `forecast_horizon` metadata)

### E-Commerce
- **E1.** Compute CUPED (θ from pre-experiment covariate; variance-reduction %) — inputs already in test fixtures
- **E2.** SRM contract: accept `arm_counts`, exact chi-square for any arm count (**replaces hard-coded placeholder at harness.py:599**)
- **E3.** Pure-Python BG/NBD + Gamma-Gamma fit (P(alive), DERT, naive-vs-probabilistic CLV delta)
- **E4.** Bot filtering 2.0 (events/minute ratio, IAB UA list, bot-asymmetry→SRM diagnosis link)
- **E5.** Guardrails + peeking/mSPRT + attribution-incrementality anti-pattern guidance (IAB evidence hierarchy)

### Healthcare
- **H1.** Complete Safe Harbor 18 (add 10 missing patterns, age>89 aggregation, unanchored SSN, phone/email/IP value scans)
- **H2.** Promote censoring + imbalance to typed gates with semantic column-role detection; calibration-mandate gate (Brier/ECE/slope — **replace Hosmer-Lemeshow recommendation**, literature advises against)
- **H3.** Alert-burden/net-benefit screening (Epic Sepsis Model lesson: AUROC-only misleads)
- **H4.** Provider×specialty upcoding Z-scores (|Z|>3) + same-day unbundling clusters (fix circularity)

### Supply Chain
- **S1.** Cold-chain excursion gate (2–8°C band + excursion-minute accumulation)
- **S2.** OTIF window + benchmarks (early = miss; 98/95% targets; 3%-COGS fine exposure)
- **S3.** SPC capability audit (Cpk from USL/LSL, <1.33 flag, `within_spec_flag` cross-check)
- **S4.** Normalized bullwhip ratio (per echelon/SKU, batching/promo cause flags)
- **S5.** Per-SKU service levels keyed off `abc_class`/`xyz_class` + Croston/SBA steering

### HR
- **R1.** Compute DIR significance (pure-Python Fisher's exact + two-proportion z; critical only when DIR < 0.80 ∧ p ≤ 0.05) — closes the internally-contradictory "VIOLATION + parity noise" pair
- **R2.** HR-GATE-07 funnel-timestamp monotonicity (applied ≤ screened ≤ offered ≤ hired)
- **R3.** Per-manager empirical-Bayes rater z-scores (|z| ≥ 1.96 leniency/severity)
- **R4.** NYC LL144-style AEDT audit pack (intersectional sex×race impact ratios, per-category rates)
- **R5.** Pay-equity depth (stratified ln-pay gap, EU 5%-per-category trigger, tainted-control warning)

## 3. Priority Matrix (implementation effort vs. compliance risk)

**Quick wins (P1, S effort) — do first:** E2 (SRM placeholder fix — it's a latent bug), S1, S2, S4, T3, H1-part, R2, A1, B3.
**High-value medium:** B1, B2, C1–C5, E1, E3, H2, T1, T2, R1, R3, S3, A2.
**Strategic (P2, L):** sandboxed execution-verification service, stateful metrics repository, MCP server, H3/H4, E5, R4, R5, S5, B5, T4, B4.

## 4. Recommended Round 3 Swarm

- 7 domain agents: implement that domain's P1 items above + tests on the existing 15-dataset fixtures + benchmark/results refresh (same ownership rules as Round 1/2).
- 1 architecture agent: A1 (`/verify` + agent_checklist JSON) and A2 (declarative gate engine + evidence rows), both surgical to core files.
- Aggregator re-run + `--check` gate must stay green; target: every P1 item gets ≥1 new flaw-injected fixture proving the new gate/finding fires.

## 5. Reports Index

| File | Domain | Sources |
|---|---|---|
| `banking_best_practices.md` | Banking/Credit/AML | 20+ (BIS, Fed, EBA, CFPB, FinCEN, Kaggle) |
| `accounting_best_practices.md` | Accounting/Audit | 25 (PCAOB, COSO, ISA, ACFE, Nigrini) |
| `timeseries_best_practices.md` | Forecasting | 20+ (Hyndman, M5/M4, Nixtla, López de Prado) |
| `ecommerce_best_practices.md` | E-commerce/Experimentation | 20+ (Kohavi, Fader/Hardie, IAB, Netflix/MSFT) |
| `healthcare_best_practices.md` | Clinical/Claims | 27 (HHS, FDA, CMS, JAMA, TRIPOD+AI) |
| `supply_chain_best_practices.md` | Supply Chain/Mfg | 25 (ASCM, GS1, NASA PCoE, Walmart) |
| `hr_best_practices.md` | People Analytics | 20+ (EEOC, OFCCP, ISO 30414, NYC LL144, EU AI Act) |
| `agent_harness_best_practices.md` | Architecture | 20+ (arXiv, GX/deequ/TFDV/pandera/Soda, TaskWeaver) |
