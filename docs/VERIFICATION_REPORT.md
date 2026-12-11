# END-TO-END VERIFICATION REPORT — Round 7 (integrator-run)

_Verified by the integrator on 2026-11-27, independently of the agents' own claims. Every check below was executed, not assumed._

> **Historical snapshot (2026-11-27).** Counts here (1,027 tests, 12 MCP tools) describe the code at
> that date. Current numbers are in the [root README](../README.md).

## Verdict

**PASS with 2 real gaps found and fixed during verification** (content-hash wiring; 2 stale AML claims) + **1 new capability added** (data-vs-lineage integrity audit).

## Batch 1 — Suite & gates
| Check | Result |
|---|---|
| Full test suite | **1027 passed, 1 skipped, 0 failed** (skip = Windows symlink privilege) |
| Synthetic benchmark gate (`run_benchmark --check`) | **CHECK PASSED** (routing 1.000 ≥ 0.95, recall 1.000 ≥ 0.80) |
| Ablation suite standalone | **10 passed** (96-dataset corpus, ON/OFF matrix, artifact parity) |

## Batch 2 — Imports, ablation artifact, real data
| Check | Result |
|---|---|
| Import sanity: 24 modules (libs, services, studio) | **24/24 import cleanly** |
| Ablation artifact `benchmark/results/ablation.json` | **file-verified**: `harness_on: 48/48 (recall 1.0), FPR 0.0` · `generic_off: 9/48 (0.1875)` · `no_tool: 0/48` — matches the report headline exactly; suite enforces fresh-run parity |
| Real data: German Credit (1000 rows) | banking @1.0, 0.62s — gates + findings intact; **Round-7 findings fire live** (BNK-FIND-09 W-shape warning, BNK-FIND-16 tier hint) |
| Real data: Bank Marketing (45,211 rows) | banking @0.296 — **nested-zip fix verified** (member `bank.zip!bank-full.csv`); BNK-FIND-10 target-ambiguity insight fires (the `default`-feature trap guard) |
| Real data: Diabetes-130 (100,000 rows, cached artifact) | healthcare @1.0, 40.8s — **all R5/R7 fixes live on real data**: HIPAA blocker (race/age), discharge-leakage blocker, patient-GroupKFold, sentinel-`?` finding, multi-class-target finding, race-fairness finding, class-imbalance warning |

**Gaps found #3 and #4 (FIXED, runner infrastructure — not the harness):**
- **Nested UCI zips** (`bank.zip → bank-additional.zip → csv`) crashed the flat reader → `_open_maybe_zip` now recurses one level (verified: `bank.zip!bank-full.csv`).
- **Truncated downloads** (UCI intermittently cuts streams; `IncompleteRead` at 335KB) had no retry → `download()` now retries 3× with backoff and removes partial files (verified by the Bank Marketing success + the diabetes fallback to the cached artifact; the UCI mirror kept truncating across all retries, so the cached `diabetic_data.csv` was used — the correct practice for flaky mirrors).

## Batch 3 — Studio end-to-end (real German Credit, 1000 rows)
| Step | Result |
|---|---|
| Ingest (URL, documented schema) | banking / credit_risk_and_default ✅ |
| Auto dictionary | 21 columns, domain notes attached (WoE/IV, monetary, target) ✅ |
| Suggest (harness→actions) | split_train_test + imbalance note ✅ |
| Block target drop (`class`) | **blocked=True (B2)**, version not saved ✅ |
| Apply `quarantine_pii` (mask) | applied, version 2 saved ✅ |
| Chart (Vega-Lite) | valid spec ✅ |
| Verify (truth + lie) | 1 verified, 3 rejected (incl. `row_count=999999`), 1 unverifiable ✅ |
| Lineage | 2 entries, chain valid ✅ |
| MCP stdio | initialize OK; 12 tools; **all annotated**; **no `force` in any schema**; ping OK; clean exit ✅ |
| CLI | `ls`, `prep list-actions` exit 0 ✅ |

**Gap found #1 (FIXED):** lineage entries had EMPTY `content_hash_in/out` — the hash chain covered metadata but NOT the data. Fixed by wiring `lineage.content_hash(rows, columns)` into the executor's `new_entry` call. Re-verified: hashes populated on all entries.

**Gap found #2 (FIXED):** no function compared recorded content hashes against the stored CSVs — added `DataLake.verify_data_integrity(name)`. Proof: clean lake → `data_valid: True`; after flipping ONE cell in `data_v2.csv` → `data_valid: False` with the exact problem entry.

## Batch 4 — Claim-level proofs (38/38 PASS)
- README: "80%" myth absent; untraceable $3.1-trillion figure only as dropped; "complete Safe Harbor 18" replaced; "1,027 tests" + ablation headline (+81.25pp, 48/48) present; Round-7 section present.
- Banking: every "SR 11-7" occurrence in superseded-by-SR-26-2 context (2 occurrences); CFPB circulars carry the withdrawal note; "four-fifths rule, AIR < 0.80 flags" gone; UGESP label present; **2 stale 85-95%-AML claims found and fixed** (harness BNK-FIND-03 action + playbooks anti-pattern → unsourced 90-98% with "report precision on your own data"); BNK-FIND-13/14 present.
- Timeseries: sMAPE only in historical/changelog mentions; FM-overlap caveat present; LOW-bar wording present.
- Accounting: no Benford-fraud verdict language; TB-reconciliation finding present; n-floors present.
- HR: "LL144 compliant" absent; audit framing present; EU AI Act 2027-12-02 present; IBM fictional note present.
- Healthcare: old TRIPOD+AI gate name replaced; clinician-action proxy gate present; PhysioNet DUA warning present.
- Core: entity-panel finding, AUROC review tier, split_procedure claims present.
- Studio: force absent from MCP schema; `AGENTML_ALLOW_FORCE` gate present; CSV neutraliser; ingest-scan sidecar; HMAC PII; ODCS/OpenLineage exporters present.
- Deliverables: ablation report/JSON, implementation plan, real-data master report, exporters doc all exist.

## Fixes made BY THE VERIFIER (not by the agents)
1. `studio/executor.py` — content hashes wired into lineage entries (data tamper-evidence now real).
2. `studio/datalake.py` — `verify_data_integrity()` audit function added (proven by cell-flip test).
3. `services/banking_harness/harness.py:2584` + `playbooks.py:1111` — remaining 85-95% AML folklore replaced with the unsourced/90-98% honest form.
4. (Earlier, during Round 7) banking W-shape discrete-binning fix, groupby emitted-code quoting fix, AML playbook line, CONTRACTS sync.

## Honest limitations of this verification
- Real-data spot checks cover 3 datasets here; the full 28-dataset R4/R5 validation was measured in its own round and is not re-run in this pass.
- The LLM-in-the-loop ablation is still future work (needs an API); the ablation measured is the deterministic detection layer.
- Claim proofs are text-level greps; they prove the claims were rewritten, not that every sentence in every file was audited.
