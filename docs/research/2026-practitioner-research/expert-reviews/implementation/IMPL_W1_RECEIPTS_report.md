# Wave 1 Receipts Batch — Implementation Report
**Agent:** Receipts/ML-score implementer · **Session:** ses_d9ad150e1ffdW10bgm5eWUfS2g
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-w1-receipts` · **Commit:** `bf4cddc`, tree clean. No push, no merge.
**Status:** ✅ COMPLETE — all 4 items done (the panel's #1 consensus feature)

---

## Test counts (XML-count method, `--junitxml`)
Before **1223 passed / 12 skipped** → after **1255 passed / 12 skipped, 0 failures** (+32 new tests).

## Item 1 — Answer receipts envelope on every MCP tool response ✅
- **Files:** new `studio/receipts.py` (envelope builder/verifier, bundle export); `studio/mcp_server.py` (choke-point wiring in `_tools_call`, `verify_report(name, claims, version, receipts=...)`, spec/schema updates).
- **Design:** single choke point at `_tools_call` → `attach_receipt(...)`. Envelope `{tool, dataset, version, content_hash(12-hex), engine_fingerprint(12-hex), gate_summary(counts by severity), ran_at}` is the **first key** of the JSON so the 24k-char truncation can never cut it. List tools (`get_lineage`, `suggest_actions`) arrive wrapped `{"receipt", "items"}` — one envelope per response, never per row. `train_model` now returns `version` (the trained version) so its receipt pins the right version.
- **Determinism:** `ran_at` only in the live envelope (`build_receipt(include_ran_at=False)` for stored artifacts); content hash memoized per immutable version.
- **Acceptance:** envelope on every dataset-scoped tool verified on sample data; "churn=4.2%" chain tested end-to-end (receipt → `verify_report` recomputes the number → `receipt_checks` verified); fabricated hash/version/fingerprint/gate-drift receipts all **rejected** with per-field problems.
- **Drift vs spec (documented):** `ping`, `list_datasets`, `list_actions` carry no envelope — one envelope describes ONE dataset; the multi-dataset listing has no single version to pin. Honest exemption, not an omission; tested as such.

## Item 2 — ask agent structural citation ✅
- **Files:** `studio/llm/agent.py`; `tests/test_llm_layer.py` (2 exact-answer assertions updated to the new audit contract).
- **Design:** per-claim attachment inside free text is impractical in this loop architecture, so receipts attach **per tool call** (ToolBox parses the envelope out of every response) and the loop appends a visible `Receipt audit` block listing receipt citations plus every number that no receipt-backed result contains, marked **UNVERIFIED** — the per-response form, documented honestly in the module docstring. System prompt now mandates citing `{tool, version, content hash}` for every number. The audit strips the receipt envelope from the matched payload (hash hex was accidentally matching bare numbers like "12").
- **Acceptance:** ask session producing numbers shows receipts in output; a claim without backing receipt is flagged UNVERIFIED (`AgentResult.receipts` + `unverified_claims` both exposed). Numbers grounded only in receipt-less inventory tools are flagged too — strict doctrine, documented in the test.

## Item 3 — ML Test Score (auto-computed, honestly labeled) ✅
- **Files:** new `studio/ml_test_score.py`; exposure as MCP tool `ml_test_score` (readOnlyHint). No CLI subcommand (asserted against `cli.py` text; `cli.py` untouched).
- **Frozen mapping:** all **57** live gate ids → Data/Model buckets (published verbatim in the docstring, pinned by test against the live harness catalogs — a new gate id fails the test until mapped). No gate maps to Infra/Monitoring: those categories are evidenced by the joins (`verify_training_run` replay = Breck Infra-1 "Training is reproducible"; stored `monitor_model` results = Breck N2/N7), which the docstring states outright.
- **Coverage honesty:** the platform can evidence **7 of 28** Breck tests (D1 schema, D4 meta-level/leakage, D5 privacy, M6 approx — flagged `alignment: "approximate"` since our model gates prove evaluation validity, not slice-sufficiency, I1 reproducibility, N2 input invariants, N7 prediction quality). Label everywhere: `"ML-readiness score (Breach-aligned, covering X of 28 tests)"`; Breck's min-of-categories deliberately NOT computed (would overstate at 7-test coverage); the 21 uncovered tests are named in `notes`.
- **Acceptance:** planted gate failures drop the score **3/3 → 1/3** naming `BNK-GATE-01`/`BNK-GATE-06`; identical score across processes (subprocess test); mature dataset (clean healthcare ingest + `train_model` replay + stored monitor result) scores **7/7, band "top"**; tampered report fails the Infra slot; scoring is read-only (`meter_replay=False` — no holdout-ledger consults, tested).
- **Honest contradiction surfaced:** the temporal-validation *mandate* gate fails on any timestamp column by design, so temporal datasets cap below top band — documented in the module docstring as the Breck-correct reading ("a mandated test not yet performed has not passed").

## Item 4 — Finance auditor bundle export ✅
- **Files:** `studio/receipts.py` `export_audit_bundle` / `build_audit_bundle` / `render_bundle_markdown`; MCP tool `audit_bundle`; sidecars `audit_bundle_v{N}.json/.md` next to the data (run-card convention).
- **Contents:** disclaimer, provenance receipt, data identity (full hash), gate failures as **flagged exceptions**, severity-ranked findings, deterministic `/verify` recomputation of the headline numbers (row_count/column_count verified through the exact POST /verify machinery), lineage chain reference (`verify_data_integrity` + entry records). Every number-carrying section carries a timestamp-free receipt.
- **Acceptance:** byte-identical regeneration (twice, after the lake advances, and after delete+rebuild; sidecars written `newline=""` so bytes are LF on every OS); planted overbilling line (VCH-702, 5,120 vs 4,200 PO) shows as the flagged `three_way_match_bypass` exception with "overbilling=$920.00"; tampered lineage chain breaks the build loudly. Positioning: "Evidence artifact for auditors… NOT an audit opinion… NOT 'audited'" — tested that "audited" appears exactly once, inside the negation.

## Cross-cutting
- **Style/rules:** matches run-card/datalake conventions; sorted keys, no timestamps in stored artifacts; **no new dependencies** (stdlib only).
- **Unfinished / known limits:** `ingest_url`'s envelope is tested offline via an instance-level monkeypatch (no network in tests) — the envelope path is boundary-level and transport-agnostic; `sync_warehouse` is in the receipt registry but untested (config-gated tool, no warehouse in CI); the ask-loop number audit is a string-level heuristic by design (receipts prove provenance, `verify_report` stays authoritative for numbers); the Model Breck slot is explicitly labeled approximate rather than silently claimed.
