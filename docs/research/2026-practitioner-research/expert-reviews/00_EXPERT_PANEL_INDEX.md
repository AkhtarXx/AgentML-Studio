# EXPERT REVIEW PANEL — Master Index

**Date:** 2026-12-11 · **Mission:** 6 domain experts reviewed the 18 research reports (~480 findings) against the ACTUAL AgentML codebase. Every verdict must be fact-based (cite finding evidence + verified code location) and reality-checked (ALREADY HAVE vs GAP).

## Rules given to every expert
1. FACT-BASED ONLY — verdicts must cite specific finding numbers and line-level code capabilities actually verified
2. Reality-check the code first: "ALREADY HAVE (at [location])" + delta, or GAP
3. Honest false-positive burden — a gate firing on 50% of clean datasets is worse than no gate
4. Every verdict: VERDICT / WHY / EFFORT (S/M/L) / RISK / ACCEPTANCE TEST
5. End with top 3 picks ranked by evidence × simplicity × impact

## Panel roster + status

| # | Expert persona | Scope (reports) | Status |
|---|---|---|---|
| R1 | ML Evaluation Expert (15 yrs, Kaggle GM) — 14 candidate gates | 06, 11, 14 → sota_stats, banking/healthcare harnesses, encoding, features, trainer | ✅ DONE (4× IMPLEMENT NOW, 4× IMPLEMENT NEXT, 3× DEFER, 2× ALREADY HAVE, 1× REJECT; found active SMOTE self-contradiction + PR-AUC mandate-without-capability hole) |
| R2 | MLOps Principal (Fortune-500 platforms) — 13 production features | 12, 13, 17, 05 → datalake, lineage, monitor, trainer, workflow, data_quality | ✅ DONE (6× IMPLEMENT NOW, 3× IMPLEMENT NEXT, 2× DEFER, 2× ALREADY HAVE; found "~90 gates" = 34 unique ids reality-check; monitor.py/compare_versions complete-but-unwired) |
| R3 | Forecasting Lead (12 yrs, MinT in prod) — 12 TS upgrades | 15, 16 → timeseries_harness, forecast, shift, m5_replay | ✅ DONE (7× IMPLEMENT NOW, 2× IMPLEMENT NEXT, 1× DEFER, 1× ALREADY HAVE) |
| R4 | Security Engineer (AI/LLM red-team) — 10 security features | 10, 09, 18 → datalake (neutralizer/scan/SSRF), mcp_server, domain, verification | ✅ DONE (4× IMPLEMENT NOW, 2× IMPLEMENT NEXT, 2× ALREADY HAVE, 2× DEFER) |
| R5 | Data Engineering Senior (500+ dbt models) — 11 pipeline features | 03, 02, 07, 05 → executor, prep_session, lineage, data_quality, clean/schema | ✅ DONE (6× IMPLEMENT NOW, 3× IMPLEMENT NEXT, 3× ALREADY HAVE, 1× REJECT; found compare_versions complete-but-never-auto-run; numeric sentinels uncovered — 999.99 case) |
| R6 | Product Strategist (10K+ user platform) — 12 strategic bets | Synthesis + 01, 04, 09, 18 → cli, mcp_server, prep_session, notebook, orchestrator | ✅ DONE (8× BET NOW, 2× BET NEXT, 1× DEFER, 1× ALREADY DOING) |

## R3 Headline verdicts (Forecasting Lead — saved to R3_forecasting_lead.md)
- **Top 3 picks:** (1) CV-spread/fold-std as decision metric — M5 winner's own verified rule; (2) Baseline-trap gates (ES_bu/Comb + 7.5% rule) — 4 competition results converge; (3) LLM-forecaster burden-of-proof gate — Tan 2024's 26/26 ablation result
- **IMPLEMENT NOW (8):** baseline-trap gates (partial), multi-origin + submission-drift, per-quantile calibration reports, WIS decomposition, K&H intermittency rule + MAAPE, DLinear baseline rows, LLM burden-of-proof gate, CV-spread
- **IMPLEMENT NEXT (2):** MinT reconciliation (L, new model family), two-tier public/private eval (benchmark infra)
- **DEFER (1):** probabilistic per-path reconciliation (doubly-blocked)
- **ALREADY HAVE (1):** loss-metric alignment (TS_GATE_07) — S-effort delta on training-side objective↔metric consistency
- **Key reality-check:** harness has 8 gates + real ADF/KPSS + real WSPL, but NO MinT/WIS/coverage/MAAPE/fold-std/DLinear/ES/Comb anywhere in Python; supply-chain harness already implements Croston+SBA correctly

## FINAL OUTPUT: `99_CONSENSUS_SLATE.md`

All 6 reviews complete — **~74 verdicts: 36 IMPLEMENT NOW/BET NOW · 16 NEXT · 9 DEFER · 2 REJECT · 11 ALREADY HAVE (with S-deltas).**

The consolidated cross-panel deliverable is **`99_CONSENSUS_SLATE.md`**: Wave 0 S-repairs (15 items ≤1–2 days each, incl. the active SMOTE self-contradiction fix and PR-AUC computation) → Wave 1 consensus bets (answer receipts = 3-expert #1 consensus; auto-drift wiring on save_version; why-did-it-change; ML Test Score honest; TS baseline family; persistent eval sets) → Wave 2 sequenced items → reject/defer ledger with documented reasons → already-have inventory → Top-10 build order + parallel no-code GTM track.

**Panel's two structural conclusions:**
1. **"Most gaps are wiring, not engines"** — R2 and R5 independently verified that compare_versions, monitor.py, gate_diff/findings_diff, adversarial validation, and every receipt ingredient are built and tested but never auto-invoked.
2. **Answer receipts are the #1 consensus** — R4 (#1 pick), R6 (#1 bet), R2 (#3 pick) independently top-ranked the same feature, matching the research corpus's #1 market signal (SO 2025: 46% distrust, 66% "almost right").

---

## IMPLEMENTATION WAVE 0 — COMPLETED & INDEPENDENTLY REVIEWED ✅

Three parallel implementation agents executed the Wave 0 slate in dedicated git worktrees; an independent reviewer audited all three.

| Batch | Worktree | Commit | Tests (reviewer-verified) |
|---|---|---|---|
| ML-eval (SMOTE fix, PR-AUC, review-tier AUROC, numeric sentinels, env stamping, holdout ledger) | impl-mleval | `07ef3a5` | 1186 passed, 0 failed |
| Timeseries (fold-std, DLinear, TS_GATE_09 LLM gate, K&H+MAAPE, objective↔metric) | impl-ts | `5afc38f` | 1184 passed, 0 failed |
| Lake/Security (SSRF IP pinning, verify_report version param, run cards, deps fingerprint) | impl-lake | `21111b0` | 1189 passed, 0 failed |

**Independent review verdict: MERGE READY WITH NOTES** (`implementation/R7_IMPLEMENTATION_REVIEW.md`)
- Merged-tree simulation: **1223 passed, 12 skipped, 0 failed** — changed-file sets pairwise disjoint; merge in any order
- 8 implementer claims adjudicated: K&H arithmetic (implementer right, spec wrong — confirmed against primary source); gate counts (56 unique ids — the panel's "34" was a regex artifact); `verify_data_integrity` false-positive (CONFIRMED by reproduction, pre-existing, zero coverage); env stamps consistent; no hidden coupling
- Notable reviewer finds: a second latent sentinel no-op bug discovered; "publish threat model" (slate 0.7) still undone; CLI doesn't yet print trainer env warnings

Full reports: `implementation/IMPL_MLEVAL_report.md` · `IMPL_TS_report.md` · `IMPL_LAKE_report.md` · `R7_IMPLEMENTATION_REVIEW.md`

---

## IMPLEMENTATION WAVE 1 — COMPLETED, REVIEWED & MERGED ✅

Six parallel batches implemented the remaining slate items (the ~22 pending NOW-verdicts); merged into main at commits `23b8d51`/`bf4cddc`/`130e2cf`/`ebd67d7`/`6810d85`/`76a8cc0` (disjoint-file merges, zero conflicts) + merge-fix commit `c76f681`.

| Batch | Commit | Signature achievement |
|---|---|---|
| W1-A Lake wiring | `23b8d51` | Auto-drift on every save_version + PK continuity + version_diff sidecar + `studio explain` + persistent eval sets (the dbt case: claims flip verified→rejected same-save) |
| W1-B Receipts | `bf4cddc` | Panel #1 consensus shipped: MCP receipt envelope on every tool, ask-agent UNVERIFIED audit, ML-readiness score (Breck-aligned, 7-of-28 honest), finance audit bundle |
| W1-C TS baselines | `130e2cf` | SES/Holt/Damped/Comb/ES_bu + TS_GATE_10 (7.5% rule) + per-quantile coverage (M5-U −4.6%) + WIS decomposition |
| W1-D Trainer gates | `ebd67d7` | Adversarial validation wiring (empirically calibrated on 54 clean controls) + TE fingerprint gate + resampling provenance gate + 9th planted-flaw type → corpus now 54/54 at 100% recall / 0% FPR (+83.33pp) |
| W1-E xlsx | `6810d85` | stdlib OOXML reader (no openpyxl in product code), zero datalake changes, zip-security discipline (DTD/entity/traversal/caps) |
| W1-F Docs | `76a8cc0` | METHODOLOGY.md (claim-trace + anti-hype) + THREAT_MODEL.md (slate 0.7 completed) + README positioning |

**Independent review: R8_IMPLEMENTATION_REVIEW.md — verdict MERGE READY WITH NOTES.** All six worktrees PASS with exact count matches; merged-tree simulation found exactly the 1 predicted failure (the 57-gate frozen-mapping pin vs TS_GATE_10) with a prescribed one-line fix — applied in `c76f681` along with the honest count bumps (58 gates, 1,380 tests, 19 MCP tools, 9-type/54-flaw ablation). **Post-merge main: 1,380 tests, 0 failures, 12 skipped.** All 8 implementer/reviewer claim adjudications went to the implementers (incl. two spec bugs caught: K&H arithmetic in Wave 0, WIS naming in Wave 1 — both verified against primary sources).

**Remaining documented TODOs (R8 §6 items 10-15, all optional seams):** xlsx multi-sheet fan-out one-liner at `datalake.py:1628`; MCP/CLI surfacing for lineage-threaded resampling gate; CONTRACTS.md sidecar lists; THREAT_MODEL xlsx row.

---

## IMPLEMENTATION WAVE 2 — COMPLETED, REVIEWED & MERGED ✅

Six parallel batches implemented the remaining 16 IMPLEMENT-NEXT verdicts (the full slate's last tier); merged at `1c5023d`/`93bbc90` (conflict resolved by the R9-prescribed union rule)/`86957b7`/`10405e3`/`7998ae9`/`22b6415` + fix commit `38aa23b`. **Post-merge main: 1,492 tests, 0 failures, 12 skipped — R9's union prediction exact.**

| Batch | Commit | Signature achievement |
|---|---|---|
| W2-A Health | `d98ead6` | O/E + flexible calibration curves (Wilson CIs, 100/100 + 200/200 event floors), pmsampsize CI-width audit (Riley 9,835/177 reproduced), PetFinder hash-shaped-identifier screen |
| W2-B Banking | `08523f1` | Trainer label maturity + maturation windows (fraud 14d/credit 90d/readmission 30d), BNK-FIND-15 structured upgrade, banking Cox slope — with the program's biggest honest audit: the 0.158-vs-0.930 magnitude honestly NOT reproduced; the mechanically-guaranteed prevalence understatement (30.6% vs 41.7% on the fixture) asserted instead |
| W2-C Lake | `4664a19` | Row-fate index (`studio why --row X`, byte-rebuildable), join-cardinality violated-uniqueness, duplicate-payment standalone (`studio check --dupes`) |
| W2-D Evals | `b549823` | Run-pinned metric receipts + era-mixing ("two definition eras in one window"), answer deltas, dbt-eval SQL assertions graded on held-out versions (literal-paste fails, correct query passes) |
| W2-E MinT | `d1bf720` | Two-tier public/private evaluation + shake-up detector, MinT reconciliation (FPP3 ordering reproduced; TS_GATE_08 independent) — with the honest 20-config sweep showing MinT-shrink does NOT universally win |
| W2-F Ablation | `1d36d22` | Planted-flaw corpus extended to ALL 7 harnesses: 18 types × 6 seeds, 108/108 recall, 0% FPR, +91.67pp — all via existing gates, nothing loosened |

**Independent review: R9_IMPLEMENTATION_REVIEW.md — verdict MERGE READY WITH NOTES.** All six worktree suites exact-match; the W2-A×W2-F shared-file conflict verified and resolved by the prescribed union rule (regenerated artifacts = W2-F's numbers + the 6th methodology screen, definition strings only); the reviewer found a FOURTH coupling file no implementer could see (health's hash-screen corpus pin 54→108 — fixed in `38aa23b`); union prediction pre-registered and exact (1492/1480/12/0). Banking's stale prose number (44.4% → actual 41.7%) and the datalake `duckdb.ParserException` escape documented as TODOs.

**THE CONSENSUS SLATE IS NOW FULLY EXHAUSTED**: 36 IMPLEMENT NOW (Waves 0-1) + 16 IMPLEMENT NEXT (Wave 2) all shipped, reviewed, and merged. Remaining: the deliberately-parked REJECT/DEFER ledger (11 items, evidence-based) and the small TODO seams listed in R8 §6 / R9 §6.5.
