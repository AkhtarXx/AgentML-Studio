# 99_CONSENSUS_SLATE — Cross-Panel Implementation Verdicts
**Date:** 2026-12-11 · **Panel:** 6 domain experts × ~74 candidate recommendations drawn from 18 research reports (~480 findings)
**Method:** Every expert (a) read the assigned research reports, (b) read the ACTUAL AgentML code line-by-line, (c) issued verdicts (IMPLEMENT NOW / NEXT / DEFER / ALREADY HAVE / REJECT) with evidence citations, effort (S/M/L), risks, and acceptance tests. Nothing in this slate is vibes — every verdict traces to a finding number and a `file:line` fact.

---

## 0. The Verdict Distribution

| Verdict | Count | Meaning |
|---|---|---|
| IMPLEMENT NOW / BET NOW | **36** | Evidence strong, gap real, effort justified |
| IMPLEMENT NEXT / BET NEXT | **16** | Right feature, blocked on a dependency or needs sequencing |
| DEFER | **9** | Real but wrong timing, or subsumed by a better feature |
| REJECT | **2** | Evidence doesn't justify the FP burden or the config surface |
| ALREADY HAVE (some with S-delta) | **11** | Engine exists; only wiring/labeling deltas remain |

**The two structural discoveries the whole panel converged on:**

1. **"Most gaps are wiring, not engines."** Two experts (R2, R5) *independently* verified the same fact: `compare_versions`, `monitor.py`, `gate_diff`/`findings_diff`, adversarial validation (`shift.py:205-249`), the receipt ingredients (`content_hash`, `engine_fingerprint`, `verify_report`), and the ML-Test-Score inputs (cached gate runs in sqlite) are **all built, tested, and default-parameterized — but not auto-invoked**. The platform's biggest wins are envelopes and wire-ups inside code paths that already exist.
2. **Answer receipts are the panel's #1 consensus.** Three experts (R4 #1 pick, R6 #1 bet, R2 #3 pick) independently top-ranked the same feature, against the research corpus's own #1 market signal (SO 2025: 46% distrust, 66% "almost right"). The evidence loop closes: research says verification is the empty cell; the panel says receipts are the cheapest way to fill it.

---

## 1. Wave 0 — S-Effort Repairs (ship immediately; each ≤1–2 days)

These fix active harm or close measured holes in already-shipped behavior:

| # | Item | Expert | Evidence → the hole |
|---|---|---|---|
| 0.1 | **Remove "SMOTE inside CV folds" recommendation** from `sota_stats.py:813` (replace with threshold-tuning + calibration check) | R1 #1 pick | JAMIA 2022 [VERIFIED]: intercept ≤ −4.5; the platform *actively recommends* the harmful intervention its own round-7 synthesis banned — shipped in real benchmark output |
| 0.2 | **Compute PR-AUC** in `trainer.scores()` + auto-report under imbalance | R1 #2 pick | Recommended in 6 code locations, computed in 0; Saito & Rehmsmeier [VERIFIED] |
| 0.3 | **Numeric sentinel screen** (modal-value concentration on monetary columns) | R5 | `core_stat_sentinel_string_columns` is string-only — the 999.99/$1.2T case sails through |
| 0.4 | **Environment/deps pinning** (`importlib.metadata` stamp in run results + replay mismatch warning) | R4 #2 pick | `engine_fingerprint` hashes repo code only — replay under different pandas/lightgbm silently differs; MLEModernizer 26%→12% |
| 0.5 | **Holdout-access metering** (sqlite table keyed by manifest_hash, reason-tagged) | R2 | "Glorified validation set" + Baidu rule; pure evidence, zero config |
| 0.6 | **`verify_report` version parameter** (verify claims against any stored version, not just latest) | R4 #3 delta | "After dedup there were 8,412 rows" is unverifiable today |
| 0.7 | **SSRF IP-pinning + publish the threat model** | R4 #2 delta | resolve-then-connect DNS-rebinding window flagged in the code's own docstring; 7 tested attack classes exist but nobody outside the repo can see them |
| 0.8 | **Review-tier AUROC: report ALL offenders + confirm-or-exclude wiring** | R1 #12 delta + #1 wiring | A 0.92 second leak hides behind a 0.97 first today; review-tier features enter the matrix un-excluded |
| 0.9 | **K&H refined intermittency rule + MAAPE** in TS/supply-chain | R3 | SBC cutoff superseded (K&H: SBA unless v ≤ 2−1.5p); MAAPE nowhere |
| 0.10 | **CV fold-std reporting** (per-horizon std across origins; stability warning) | R3 #1 pick | The M5 winner's own verified decision rule; zero fold-std anywhere (grep-clean) |
| 0.11 | **LLM-forecaster burden-of-proof gate** (promote the FM warning finding to a gate) | R3 #3 pick | Tan 2024: removing the LLM improved 26/26 cases; detection code (`_FM_FORECAST_NAME_TOKENS`) already written |
| 0.12 | **DLinear + naive-Repeat baseline rows** in `studio/forecast.py` | R3 | DLinear beats LTSF Transformers 20–50%; Repeat = existing `last_value` (already have) |
| 0.13 | **Objective↔metric compatibility table** (train-loss ↔ evaluation functional) | R3 #10 delta | Gneiting 2011; encode *compatible* pairs (Tweedie↔RMSSE OK), not identical |
| 0.14 | **"~90 gates" marketing honesty fix** → "34 unique gate ids / 112 catalog definitions" | R2 reality-check | Claim-trace discipline applied to ourselves |
| 0.15 | **Run cards** (bundle dictionary + lineage + gates + drift into one per-version artifact) | R2 + R5 + R6 | S-assembly of data the lake already records; the only doc pattern the evidence says survives |

---

## 2. Wave 1 — The Consensus Platform Bets (M effort each)

### #1 — Answer receipts on every MCP-produced number (STRONGEST CONSENSUS)
- **Experts:** R2 #7 NOW (#3 pick) · R4 #1 NOW (#1 pick) · R6 Bet 2 NOW (#1 bet)
- **Delta:** uniform envelope `{tool, dataset, version, content_hash, engine_fingerprint, gates, ran_at}` on all 18 MCP tools + make `ask` citation structural (today it's prompt-enforced per `agent.py`'s system prompt) + `verify_report` as enforcement backstop
- **Acceptance:** the 4.2%-churn board-deck scenario: narrated number ≠ recomputed number → receipt flags it, replay reproduces it in <2 min
- **Why #1:** kills the top 2 documented frustrations (66% "almost right"; 45% "debugging AI code") at the lowest cost per component (all ingredients built and tested)

### #2 — Auto-run the drift/contract engine on every `save_version`
- **Experts:** R2 #2+#4+#12 NOW (#1 pick) · R5 #1+#3+#10 (their #2 pick) — both independently found the engine complete-but-unwired
- **Delta:** in `_store_version`: run `compare_versions(prev→new)` with default policy (warning severity on the auto path — R5's alert-fatigue caution), persist `gate_diff`/`findings_diff` as a `version_diff` sidecar, add PK-continuity check, blockers only on raw refreshes (action-provenance saves legitimately change schema)
- **Evidence:** F16 "30% of monthly files differ"; silent column drops; Mercedes-style goldens; the $1.2T spike is free once CDF drift runs
- **Acceptance:** v2 with renamed column + dtype change + dup PK → all three on the ingest receipt, zero flags passed; row-append-only → silent

### #3 — Deterministic "why did the number change" (`studio explain vN vM`)
- **Experts:** R5 #5 NOW (their #1 pick) · R2 #13 NEXT (composed of #2) · feeds R6 Bet 9
- **Delta:** pure composition over `shift.compare` + `compare_versions` + lineage diffs — no new detection logic; deterministic byte-identical output; never say "because" (R5's F28 caution)
- **Acceptance:** sentinel-inflated column between v3/v4 → named column, CDF delta, new sentinel finding, gate flips — no LLM, no config

### #4 — Auto-computed ML Test Score
- **Experts:** R2 #1 NOW (#2 pick) · R6 Bet 7 NEXT (honest-labeling condition)
- **Resolution of tension:** ship NOW with R6's condition — label it "Breck-aligned, covering X of 28 tests," publish the frozen mapping, never overclaim
- **Effort:** S — pure read-and-aggregate over cached sqlite gate runs
- **Acceptance:** planted failures drop the score with named gates; deterministic across processes

### #5 — Adversarial validation wired into the trainer/orchestrator
- **Expert:** R1 #9 NOW (#3 pick)
- **Delta:** run the existing `shift.py:205-249` block on train/test partitions; two named interpretations (temporal shift = expected/informational; near-1.0 + identifier top-features = entity shift per IEEE-CIS); resolve the 0.7-vs-0.8 threshold with the 48-clean-controls FPR test
- **Evidence:** Numerai 0.87 [VERIFIED]; TransactionDT leak caught by it [VERIFIED]; MaLTA +3.9% AUC

### #6 — Provenance-keyed resampling gate (the SMOTE A/B)
- **Expert:** R1 #1 (gate half; text fix already in Wave 0)
- **Delta:** resampling action in lineage → require pre/post Brier + calibration-slope comparison; class-weight runs never flagged; replayable trainer makes the A/B arm cheap

### #7 — TE-fingerprint gate + 9th planted-flaw type (out-of-loop target statistics)
- **Experts:** R1 #1 NOW · proposed as 9th flaw type by Report 16/synthesis
- **Delta:** detect in-loop-fit fingerprints (train-set label-mean signatures) — never flag proper OOF TE (Studio's own encoder is correct by construction, planted-noise-tested); add the naive-join/label-maturity flaw to the ablation corpus
- **Acceptance:** global in-loop `merchant_te` fires and is excluded; `Encoder.fit_transform`-produced column stays silent; ablation stays 48/48 with 0% FPR

### #8 — TS workstream: baseline family + probabilistic upgrades
- **Expert:** R3's eight IMPLEMENT NOWs as one workstream
- **Contents:** SES/Holt/Damped/Comb implementations + skill-vs-baseline gate (the 7.5% rule) · multi-origin submission-drift audit · per-quantile/per-level coverage reports with overconfidence flags · WIS with sharpness/over/under decomposition (S, plugs into `wspl`)
- **Why bundled:** all evidence converges on "no model ships without beating the benchmark family on rolling origins" (M4/M5/M6 independent results)

### #9 — Persistent eval sets (the strategic moat)
- **Experts:** R4 #7 NOW (#3 pick) · R6 Bet 1 NOW · SQL-assertion grammar (R4 #8 NEXT) hosts inside it
- **Delta:** persist vetted claims per dataset; re-verify on every `save_version`; "claim invalidated by data change" ≠ "agent error" (R4's alert-fatigue caution); grade SQL assertions against held-out later versions so literal-paste fails
- **The dbt case is the acceptance test:** metric silently flips 3→4 on a schema change → stored claim flips verified→rejected same-day, before finance notices

### #10 — Finance auditor-facing export
- **Expert:** R4 #6 NOW (S; rides receipts)
- **Delta:** one replayable bundle (gate failures + verify results + receipts); position as "evidence artifact for auditors," never "audited"; Brex/Numeric numbers stay vendor-labeled

### #11 — xlsx ingestion
- **Experts:** R5 #6 NOW (#3 pick; zero coverage verified — no `xlsx|openpyxl|read_excel` in studio/) · R6 Bet 4 NEXT (GTM caution)
- **Resolution:** build the loader (M; stdlib zipfile+ElementTree, watch date serials/merged cells/40-sheet sprawl); do NOT fund the mid-market GTM motion yet (R6: Numeric/Ramp incumbents, wrong buyer for a dev platform)
- **Acceptance:** `studio ingest --file ledger.xlsx` → sheets land as versioned datasets, harness auto-runs, `parse_dirty_numeric` fires on currency columns

### #12 — Saved-answer replay artifact ("answer once, replay forever")
- **Expert:** R6 Bet 9 NOW (#2 bet) · R5 #11 composes · R2 #10 supports
- **Delta:** thin layer over shipped machinery (hashed manifests, `--verify-run`, `monitor` re-scoring); the second identical ask is a re-run; "why did it change" becomes a diff; saved answers whose gates newly fail must degrade loudly (R6's trust caution)

---

## 3. Wave 2 — IMPLEMENT NEXT (sequenced, dependency-ordered)

| Item | Experts | Blocked on / notes |
|---|---|---|
| Label maturity (`label_available_time` + per-harness maturation windows) | R1 + R2 (same fraud-chargeback case: AUC-PR 0.158 vs 0.930) | BNK-FIND-15 warning exists; upgrade to trainer enforcement; degrade gracefully without arrival data |
| Calibration stack completion (O/E, flexible curves, 100/100 + 200/200 event floors, temperature scaling) | R1 | Healthcare slope/intercept exists; banking has no slope; floors must ship with curves |
| pmsampsize validation-side CI-width audit | R1 | Reuses bootstrap machinery; Collins: 30% of c-statistics had no CI |
| Provenance row-fate index ("studio why --row X") | R2 | Replayable today, not queryable; PK-less datasets degrade to content-order |
| Explained metric movement with receipt deltas | R2 + R5 | Composes Wave 1 #3 + run-pinned receipts |
| Run-pinned metric receipts (`{metric_id, definition_hash, as_of, data_hash}`) | R5 #2 + R2 interim | The "net sales ×6" answer WITHOUT the declarative registry |
| PetFinder hash-shaped-column provenance gate | R4 | Warning-severity; extends ingest scan; benchmark-mode assertion later |
| dbt-eval SQL assertion grammar | R4 #8 | Hosts inside persistent eval sets (Wave 1 #9) |
| MinT reconciliation (OLS/WLS/shrink) | R3 | L; new model family (S-matrix + W estimator); benchmark-first per the codebase's own honesty pass |
| Two-tier public/private benchmark evaluation | R3 | Cross-domain benchmark infra, not harness code |
| Join-cardinality violated-uniqueness check | R5 | Inferred fan-out stays advisory (current, correct pattern) |
| Duplicate-payment standalone packaging (`studio check --dupes`) | R5 | S; engine + negative controls already tested |
| Regulated-vertical GTM: extend planted-flaw ablation to all 7 harnesses | R6 | Today only 3 of 7 exercised (documented limitation #8) |

---

## 4. The REJECT / DEFER Ledger (documented reasons — do not re-litigate without new evidence)

| Item | Verdict | Reason |
|---|---|---|
| **Synthetic-row/uniqueness-fingerprint screen** | **REJECT** (R1) | Santander case real but Kaggle-specific; fires constantly on low-cardinality clinical data — the >50%-of-clean-datasets FP profile that is worse than no gate; the useful sibling (cross-split conflicting labels) already exists |
| **Per-client threshold config surface** | **REJECT** (R5) | `compare_versions` thresholds are already relative-to-reference (per-client done zero-config); the config version is the GE/dbt alert-fatigue treadmill |
| **Declarative metric registry (YAML/SQL definitions)** | DEFER (R2 + R5 + R6) | Semantic-layer incumbents (dbt/Cube/Unity); config burden killed GE; "zero usage" graveyard (03 F25); replaced by run-pinned receipts |
| **Static AST pipeline-order linter** | DEFER (R1) / REJECT-extension (R2) | No free-form exec surface exists to scan; trainer/encoder fit-on-partition by construction; `/verify` rejects `fit_on_train_only: false`; FP-prone linter contradicts the guarded-executor architecture |
| **Benchmark-runs-as-a-service** | DEFER (R6) | No documented payer anywhere in the corpus — benchmark *authors* have the problem; use as marketing, not revenue |
| **Public-dataset overlap fingerprinting + anti-probing** | DEFER (R4) | Both wait for an interactive leaderboard to exist; Whitehill attack needs a score oracle AgentML doesn't expose |
| **Probabilistic per-path reconciliation** | DEFER (R3) | Doubly blocked: point-MinT missing + no sample-path generation |
| **TabPFN in default pool** | DEFER→NEXT (R1) | Nature 2025 evidence top-tier, but byte-level replay contract + torch dependency; optional-member later behind the `boosting:` flag pattern |
| **Attempt budgets as product** | DEFER (R2) | Subsumed by holdout metering; benchmark-side cap is internal hygiene |
| **Severity leakage tiers as new gates** | DEFER (R1) | One [SNIPPET]-grade preprint with wide CIs; fold into finding copy; scaling ≈ 0 argues AGAINST a scaling-order gate (effort saved) |
| **Generic fuzzy entity dedupe action** | DEFER (R5) | Fuzzy FP destroys legitimate rows; suggestion-only |

---

## 5. The ALREADY-HAVE Ledger (the good-news inventory — verified by the panel)

| Capability | Where | Expert confirmation |
|---|---|---|
| Single-feature AUROC canary, two-tier (0.95 critical / 0.85–0.95 review) | `sota_stats.py:582-774` | R1: ablation-proven 6/6, 0% FPR — don't flatten the tiers |
| Bitemporal `available_time` semantics (Tecton-style) | `relational.py:25-30, 80-89, 119-130` | R1: enforced + replay-verified; only label maturity missing |
| Pipeline-order prevention (fit-on-partition, sealed outer test) | `trainer.py:327-342`, `verification.py:421-464` | R1 + R2: the SelectKBest 0.76-vs-0.50 failure is prevented by construction |
| Hash-verified intermediates + tamper-evident lineage | `datalake.py`, `lineage.py` | R4: only the `version` param on verify_report is missing |
| Prompt-injection/SSRF/formula/PII defense stack | `datalake.py`, `mcp_server.py`, `domain.py` | R4: 7 tested attack classes; publish the threat model, then stop engineering and start telling |
| Run-docs raw material + ODCS/OpenLineage exports | `datalake.py:1398`, `exporters.py` | R2 + R5: assembly-only delta |
| Layered duplicate-payment scan (exact + Levenshtein fuzzy + reversal exclusion) | `accounting_harness` | R5: tested with the $14,538 OCR-variant catch AND negative controls |
| Relative-threshold drift (per-client zero-config) | `data_quality.py` | R5 |
| Quantile-metric alignment gate | TS_GATE_07 | R3: blocks MSE-scored "quantile" submissions already |
| Cross-split duplicate-with-conflicting-labels screen | `shift.py:153-160` | R1/R5: ablation type (c) |
| Replayable bit-level training (`verify_training_run`) | `trainer.py:485` | R2: re-fit + prediction-hash + exact score assert |

---

## 6. Final Top-10 Build Order (consensus × effort × impact)

| Rank | Item | Why this position |
|---|---|---|
| 1 | **Wave 0 S-bundle** (0.1–0.15: SMOTE fix, PR-AUC, numeric sentinels, env pinning, holdout metering, run cards, honesty fixes, TS S-items) | Every item ≤1–2 days; repairs actively-shipped harm (SMOTE), closes measured holes (999.99, env drift), and costs nothing to defend |
| 2 | **Answer receipts envelope** | The only item three experts independently top-ranked; all ingredients built; kills the #1 and #2 documented frustrations |
| 3 | **Auto-drift/contract wiring on `save_version`** | Pure wiring converts 4–5 recommendations at once; two experts made it their #1; the engines are already tested |
| 4 | **"Why did the number change" composition** | R5's #1 pick; pure assembly after #3; the most-quoted practitioner demand in the corpus |
| 5 | **ML Test Score (honest labeling)** | S-effort category-defining number no competitor productizes; R6's labeling condition absorbed |
| 6 | **Adversarial validation wiring** | R1's #3 pick; wiring-not-building; catches the failure class the entity/duplicate/temporal screens structurally miss |
| 7 | **Resampling gate + TE gate** (R1's #1/#2 evidence tier) | Highest evidence grade in the ML-eval set; 9th planted-flaw type extends the 48/48 ablation |
| 8 | **TS baseline family workstream** | R3's eight NOWs bundled; "no model ships without beating the benchmark family" — the single highest-leverage differentiator the competition literature points to |
| 9 | **Persistent eval sets** | The strategic moat (Microsoft named the category; dbt/OpenAI hand-rolled pieces); M effort; SQL assertions host inside it |
| 10 | **Product layers: saved-answer replay + finance auditor export + xlsx loader** | Thin layers over shipped machinery; each unlocks a distinct bet (ad-hoc treadmill, regulated verticals, Excel wedge) |

**GTM track (no code, run in parallel — R6):** methodology page with the claim-trace table (never 80%/87%/85%/95%; "~90 gates" corrected) · anti-hype "measured, replayable, hash-verified" positioning with the Klarna reversal · trust-collapse numbers + 48/48-vs-18.8% pairing · regulated-vertical design partners (Microsoft's own disclaimers are the wedge) · ablation extended to all 7 harnesses before regulated claims.

---

## 7. Source Files
- R1 `R1_ml_evaluation_expert.md` — 14 verdicts (4 NOW / 4 NEXT / 3 DEFER / 2 HAVE / 1 REJECT)
- R2 `R2_mlops_principal.md` — 13 verdicts (6 NOW / 3 NEXT / 2 DEFER / 2 HAVE)
- R3 `R3_forecasting_lead.md` — 12 verdicts (8 NOW / 2 NEXT / 1 DEFER / 1 HAVE)
- R4 `R4_security_engineer.md` — 10 verdicts (4 NOW / 2 NEXT / 2 HAVE / 2 DEFER)
- R5 `R5_data_engineering_senior.md` — 11 verdicts (6 NOW / 3 NEXT / 3 HAVE / 1 REJECT)
- R6 `R6_product_strategist.md` — 12 bets (8 NOW / 2 NEXT / 1 DEFER / 1 ALREADY DOING)
- Parent research: `../00_MASTER_INDEX.md` (18 reports, ~480 findings) and `../99_SYNTHESIS.md`
