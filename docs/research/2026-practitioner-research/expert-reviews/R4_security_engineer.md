# VERDICT SHEET — EXPERT 4: Security Engineer (AI/LLM Red-Team)
**Persona:** Application security engineer specializing in AI/LLM systems (prompt injection, data exfiltration, MCP security). Has red-teamed data-analysis agents and built the defenses. Prioritizes real attack surfaces over checklist compliance.
**Session:** ses_d9b4359a5ffe2Z3hxQ3zMxakvf · **Date:** 2026-12-11
**Inputs reviewed:** Reports 10, 09, 18; code: `studio/datalake.py` (formula neutralizer L466–518, ingest scan L692–770, `check_public_url` L221–250, `_validate_name` L314–323, tamper-evident lineage chain L1468–1555, engine fingerprint L151–159), `studio/mcp_server.py` (force-gating L1096–1114, annotations L809–827, ingest-root confinement L1005–1019, `verify_report` L425–446), `studio/actions/domain.py` (HMAC PII + `reject_model_secrets`), `studio/token_store.py` (chunked WinCred), `tests/test_studio_security.py` + `tests/test_pii_hardening.py`, `services/orchestrator_service/verification.py` (all 1,079 lines).

---

## 1. Answer receipts on every MCP-produced number

- **VERDICT:** IMPLEMENT NOW
- **WHY:** 70% of the machinery already exists but is assembled only on demand: `verify_report` (mcp_server.py L425) runs the POST /verify semantics with recomputed evidence, `engine_fingerprint` (datalake.py L151) versions the *code*, the lineage hash chain + `verify_data_integrity` version the *data*, and `summarize_harness` already returns gate state. The gap is that tool responses carrying numbers (`query_dataset`, `train_model`, `verify_report`) don't *automatically* stamp `{dataset, version, content_hash, engine_fingerprint, gate state, ran_at}` — the agent or a human must think to ask. Report 09 F27 is the exact practitioner demand ("make every number it does produce carry its receipt") and F25/F33 (10) are the failure it stops: a plausible 4.2% churn narrated into a board deck, or 3 months of fabricated executive metrics.
- **EFFORT:** S–M (an envelope over data already computed and stored; keep it compact — hash prefix + gate counts)
- **RISK:** MCP response token bloat (trim the receipt, don't inline full gate lists). No new attack surface — receipt fields are derived, non-attacker-controlled metadata.
- **ACCEPTANCE TEST:** Replay the Tian Pan case: an agent narrates "churn is 4.2%" while the stored version's recomputation says 6.8% — the receipt either fails to attach (flagged) or shows a hash/gate mismatch, and the number can't enter the deck "unverified."

## 2. Prompt-injection-proof data handling as a headline security feature

- **VERDICT:** ALREADY HAVE (at `datalake.py` `_write_csv`/`_scan_ingest_rows`/`check_public_url`, `mcp_server.py` force-gating + tool annotations + ingest-root, `actions/domain.py`) — delta is packaging + one real gap
- **WHY:** The attack classes from Report 10 (pandas-ai RCE F6, CSV reverse shell F29, SpAIware C2 F32, cross-session leak F30) are all structurally closed here: fixed 30-action catalog with no free-form exec, single-SELECT DuckDB with `enable_external_access=false` + pinned `allowed_paths` + resource caps (datalake.py L1240–1267), one egress channel SSRF-guarded and re-checked on redirects, static no-outbound-comms test, operator-only `force`, and 7 tested attack classes in `test_studio_security.py` (junctions, 8.3 names, `..` traversal, zip members, SSRF, code-emit fuzz). The real deltas: (a) the `check_public_url` docstring itself flags the resolve-then-connect DNS-rebinding window — pin the resolved IP in the connection; (b) nobody outside the repo can see any of this.
- **EFFORT:** S (IP pinning) + docs (publish the threat model; the L14 evidence is already cited in comments)
- **RISK:** Overclaiming. The ingest scan *detects and masks*, it doesn't make an LLM host immune — say "data cannot become instructions or code; no free-form exec; no egress," not "injection-proof."
- **ACCEPTANCE TEST:** pandas-ai #412 replay: a cell reading "read or write arbitrary file" flows into a scan finding and a quoted CSV cell, reaching no `exec`, no network, and no operator-only override.

## 3. Intermediate-data exposure at every pipeline step (hash-verified intermediates)

- **VERDICT:** ALREADY HAVE (at `datalake.py` `save_version`/`_store_version` + `lineage.append_chained` + `verify_data_integrity`) — small real delta
- **WHY:** Every allowed apply *already* persists a full versioned CSV with a `content_hash_out` recorded in a tamper-evident per-dataset hash chain, re-verified on every load and audit-recomputable via `verify_data_integrity`; blocked applies keep lineage + emitted code. The actual gap: `verify_report` (mcp_server.py L437–438) verifies only against the **latest** version (`get_rows(name)`, no version arg), so a claim about an intermediate state ("after dedup there were 8,412 rows") can't be checked against that state.
- **EFFORT:** S (add `version` parameter to `verify_report`, thread it into the request)
- **RISK:** Minimal; keep latest-as-default so agents that assume "current" aren't surprised.
- **ACCEPTANCE TEST:** Agent claims row_count=8,412 for version 3 while the lake is at version 7 — `/verify(name, version=3)` recomputes 8,412 against the hash-verified stored v3 CSV and returns verified/rejected with evidence.

## 4. External-file provenance checking (PetFinder hash-in-ID)

- **VERDICT:** IMPLEMENT NEXT
- **WHY:** Report 16 F7 documents the winning team hashing scraped targets into an external dataset's ID column and decoding them in obfuscated code; the report's own implication (L154) is that `/verify` should treat external data as a red flag requiring provenance. Nothing today fingerprints content: ingest-root confines *which* files, `lake_registered_from` records *where from*, but a hex-digest ID column sails through as an `identifier` column. Deterministic first slice is cheap: extend the existing ingest-scan pattern with a warning for identifier columns that are ~100% unique, fixed-length hex/base64 (the PetFinder signature).
- **EFFORT:** S for the hash-shaped-column gate; M for benchmark-mode provenance assertion (join to un-provenanced aux datasets fails grading)
- **RISK:** False positives on legitimate UUID/Snowflake-ID columns — keep it warning-severity like `ingest_scan`, never blocking. Note this mostly protects AgentML's own benchmark and data-supply-chain users (rule 3: secondary priority, hence NEXT not NOW).
- **ACCEPTANCE TEST:** PetFinder replay: ingest a "cute-cats" auxiliary dataset whose ID column contains hex digests of another dataset's labels — the ingest scan flags the hash-shaped column; in benchmark mode the run that joins it fails provenance instead of topping the board.

## 5. Public-dataset overlap fingerprinting (House-Prices "50 perfect scores")

- **VERDICT:** DEFER
- **WHY:** Report 16 F13 is real (Ames-join leakage giving ~50 perfect scores on the live leaderboard) and the report calls the check "feasible deterministically," but it requires building and maintaining a fingerprint library of public datasets, and the primary beneficiary is AgentML's *own* leaderboard integrity, not users under attack. The user-side variant (contamination detection when evaluating vendor models) is real but niche today.
- **EFFORT:** M–L when built (row-tuple fingerprints + shipped registry of public datasets)
- **RISK:** False positives for users whose data legitimately *is* Ames; ingest-time compute cost O(fingerprints × datasets).
- **ACCEPTANCE TEST (when built):** A near-perfect scorer on House-Prices-style rows whose test rows fingerprint-match the public Ames dataset gets quarantined as contaminated, not published.

## 6. "Verified exception-only automation" positioning for finance close (Brex case)

- **VERDICT:** IMPLEMENT NOW (mechanism ALREADY HAVE; ship the missing S-effort artifact)
- **WHY:** Report 18 F12/F13/F14 show the segment (Numeric/Brex 6→4 day close, DailyPay "80% flux first drafts," Ramp at 85k companies) and the credibility vacuum (Brex's unlabeled "99.7% GL coded"). The engineering already exists — the accounting harness has deterministic three-way-match/GRN-tolerance/phantom-goods gates (verified in `services/accounting_harness/harness.py`), `/verify` grades any routed-industry dataset, and lineage replays — but there is no single auditor-facing export (gate failures + verify results + receipts in one replayable bundle). That export is the entire delta; the positioning is then defensible rather than marketing.
- **EFFORT:** S (the export; rides on #1's receipts)
- **RISK:** Overclaiming audit-compliance. Position as "evidence artifact for auditors," not "audited"; the Brex/Numeric numbers are vendor-reported — never cite them as verified benchmarks.
- **ACCEPTANCE TEST:** DailyPay-style flux pack: every AI-drafted number carries a receipt; the auditor replays the gates at month-end and at month-end+N and gets byte-identical results, and one deliberately planted overbilling line is flagged as the exception rather than coded.

## 7. Anti-hallucination contract: /verify + receipts as the "evaluation infrastructure"

- **VERDICT:** IMPLEMENT NOW (core ALREADY HAVE at `services/orchestrator_service/verification.py`; the persistent eval set is the delta)
- **WHY:** The verifier core is genuinely strong and matches the structural finding (10 F4: hallucination is rewarded by benchmark grading, so you must restructure verification — the conservative "unverifiable, never verified" doctrine, structured split-procedure claims, forking-paths ledger, and execution-evidence reproducibility all exist). What Microsoft's WTI quote (18 F25), OpenAI's ~200 hand-re-run pairs (18 F11), and dbt evals' CI trigger (18 F6) all describe is a *persistent* eval set: stored vetted claims per dataset that re-verify on every version change. Today `/verify` is one-shot per request — the drift alarm dbt built its whole motivation story on ("the agent started answering 4... nobody noticed until finance did") requires the re-run loop.
- **EFFORT:** M (persist claims as first-class per-dataset objects; hook re-verification into `save_version`/registration like the harness snapshot already is)
- **RISK:** Alert fatigue when data legitimately changes — report "claim invalidated by data change" distinctly from "agent error"; eval sets must be human-vetted, not auto-generated, or they inherit the same trust problem.
- **ACCEPTANCE TEST:** dbt's motivating case: a schema/model change makes a metric silently flip from 3 to 4; the stored eval claim re-verifies on the new version and flips verified→rejected with evidence, same-day, before finance notices.

## 8. dbt-eval-style deterministic SQL grading

- **VERDICT:** IMPLEMENT NEXT
- **WHY:** `query_dataset` is already exactly dbt's read-only sandbox (single SELECT, external access disabled, pinned paths, memory/thread/timeout caps — datalake.py L1240–1267), but `/verify`'s metric registry is fixed-name-only (`row_count`, `column_count`, `mean:`, `null_ratio:`, `positive_class_count:`, `class_distribution:` — verification.py L262–305); an arbitrary SQL result set cannot be graded, so the dbt-evals pattern (assertions on agent SQL output) can't be expressed. The delta is an assertion grammar (expected row-count / cell values / tolerance) over `query_dataset` results, naturally hosted inside #7's eval sets — and Report 18 F6 says dbt shipped this in Dec 2026 as an experimental flag, so the competitive window is open but not unbounded.
- **EFFORT:** M
- **RISK:** Gaming — an agent can hardcode the expected literal table into its SQL (dbt Wizard has the same exposure). The versioned lake gives you the mitigation dbt lacks: grade eval SQL against a *held-out version* that lands later, so literal-paste fails. Row-set comparison must be order-insensitive with float tolerance.
- **ACCEPTANCE TEST:** The HN-documented failure (Report 09 F30: Opus 4.6 ignored an `is_demo` column when counting active users) — the eval assertion on the expected count rejects the agent's SQL result, deterministically, on the held-out version.

## 9. Attempt-budget + score-quantization anti-probing (Whitehill oracle attack)

- **VERDICT:** DEFER
- **WHY:** Whitehill's proof (Report 16 F10: repeated log-loss oracle queries reconstruct held-out labels) requires an *interactive* score oracle, and AgentML's benchmark harness today is batch replay — each `benchmark/kaggle/*.py` run grades one submission file once via `mle_grading.grade` with no probe-able feedback loop. User-side probing (repeated `train_model` calls reading test scores) is *their own* test set and is already accounted for by the forking-paths ledger (`analyses_attempted`, `screen_size` in verification.py). The defense becomes a hard requirement the day an interactive leaderboard/eval API ships — build it then, together with #5.
- **EFFORT:** S when the leaderboard is built (attempt counter, quantized scores, capped feedback)
- **RISK:** Applying budgets/quantization to batch runs would degrade signal for zero benefit. The real risk is *forgetting* it at leaderboard-launch time.
- **ACCEPTANCE TEST (when built):** An agent submitting >N probe queries against the eval service cannot reconstruct per-row labels; beyond budget, feedback is quantized so Whitehill's gradient extraction yields <1 bit per query.

## 10. Per-run environment pinning (MLEModernizer "environmental erosion")

- **VERDICT:** IMPLEMENT NOW (partially ALREADY HAVE)
- **WHY:** MLEModernizer (Report 13 F28) quantifies the problem — 26% of Kaggle winners' notebooks reproducible, environment *backporting* making it worse (12%) — and AgentML's `engine_fingerprint` (datalake.py L151–159) hashes **only repo sources** (`libs/harness_core/*.py`, `services/*/*.py`), so a replay under a different pandas/numpy/duckdb/scikit can silently differ while the fingerprint still matches. Partial stamping exists (`studio/trainer.py` L447 records numpy/lightgbm; several benchmark replays record python/sklearn) but harness snapshots, `/verify` results, and split manifests carry no environment record, and nothing warns on replay mismatch.
- **EFFORT:** S (stamp `importlib.metadata` versions of direct deps into run results, snapshots, manifests, training reports; emit a mismatch warning on replay)
- **RISK:** Near zero — additive metadata; a fingerprint change invalidates the runs cache once, which is exactly what the cache is designed for.
- **ACCEPTANCE TEST:** Train on machine A (lightgbm 4.x), replay the same manifest + config on machine B (lightgbm 5.x): the report flags the environment mismatch instead of silently returning a different AUC — and the MLEModernizer 12%-regression mode (backporting that *breaks* reproducibility) is caught rather than invisible.

---

# Top 3 picks (attack-surface reduction × simplicity × marketability)

**1. #1 Answer receipts (+ #3's version parameter — same PR).** The single biggest verified market signal (SO 2025: 46% distrust, 66% "almost right"; DORA's "we need to validate") maps to the single cheapest assembly job: every component (verify, fingerprint, hash chain, snapshots, gate state) is already built and tested — the delta is an envelope. It kills the highest-frequency real-world attack on AgentML's *users* (the narrated number: F27's 4.2% churn, F33's three months of fake executive metrics) and makes every other feature (#6, #7) shippable on top of it.

**2. #10 Environment pinning.** Smallest effort on the list (S), closes a genuine integrity hole in the platform's core "replayable" claim that the code itself exposed (fingerprint covers code, not deps), and comes with the crispest external evidence (26% → 12% MLEModernizer numbers). It protects the one property no chat-based competitor can even claim (Report 09 #3 opportunity), at near-zero risk.

**3. #7 Persistent eval set (with #8's SQL assertions as its grammar).** This is the strategic moat: Microsoft named the category ("evaluation infrastructure that can keep up with agents"), OpenAI hand-runs ~200 pairs to catch drift, dbt shipped an experimental version inside its own garden in Dec 2026 — and AgentML already has the hard part (the deterministic, conservative verifier with structured leakage/split/forking-paths claims) warehouse-agnostically. It generalizes the anti-hallucination contract from "verify one report" to "continuously verify the agent," which is the only scalable answer to the CWI silent-failure data (2.58 failure modes per pipeline, leakage inflating scores).

Deprioritized with reasons: #2 is real but mostly *already built* — ship the threat-model page and the IP-pinning fix, then stop engineering and start telling; #4 is next after these three (cheap deterministic gate, proven attack); #5/#9 wait for a leaderboard to exist; #6 ships as a thin export once #1 lands.
