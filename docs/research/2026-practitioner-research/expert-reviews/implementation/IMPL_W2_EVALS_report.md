# Wave 2 Evals Batch (Metric Receipts + dbt-eval) — Implementation Report
**Agent:** Evals-intelligence implementer · **Session:** ses_d9a64c007ffeH1qlhwmGP1PdUu
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-w2-evals` · **Commit:** `b549823` (8 files, +2228/−13; no push, no merge), working tree clean.
**Status:** ✅ COMPLETE — all 3 items DONE

---

## Counts (junitxml)
Before = **1380 tests, 0 failures, 12 skipped** (clean baseline re-run on the pristine tree after stashing — matches the briefed "1380 green"); after = **1413 tests, 0 failures, 12 skipped**. Delta **+33 passed**, zero regressions. XML artifacts deleted before commit.

## Item 1 — Run-pinned metric receipts + era-mixing detector — DONE
- **Files:** NEW `studio/metric_receipts.py` (receipts.py stays the envelope); `studio/receipts.py` (+2 entries in `RECEIPT_TOOLS`).
- **API:** `pin_metric(metric_id, definition_text, version, data_hash)` — pure, exactly the spec signature; `certify_answer(...)` pins every metric (value recomputed via the sandbox, declared values re-checked — mismatch **refuses** certification); `detect_era_mixes(...)`; `certify_answer` also flags mixed-era windows at certify time (YoY legs at two versions under two definitions).
- **Acceptance:** ✅ revenue certified on v3 → v4 renames `net_sales`→`net_sales_ex_returns` → YoY re-run fires the deterministic flag **"two definition eras in one window"** naming both hashes and both versions; ✅ same definition → silent (a replayed old definition on renamed v4 pins with a "definition not runnable" note instead of failing); ✅ `answer_certificates.json` timestamp-free, byte-identical across fresh-lake replay.
- **Tests:** 15 in `tests/test_wave2_metric_receipts.py`.

## Item 2 — Explained metric movement with receipt deltas — DONE
- **Files:** `studio/metric_receipts.py` (`answer_delta` composes Wave 1's `explain()`); MCP tools `certify_answer` + `answer_delta` in `studio/mcp_server.py` following `_tool_specs` conventions. `explain.py` needed no changes (composition, not modification).
- **Acceptance:** ✅ "why did churn change" certified on v3 (count 3, rate 0.25), re-run on v4 → new receipts, value deltas (3→7, 0.25→0.35), `explain()` diff (rows 12→20, drift/gates/findings), era-mix silent on same definitions; ✅ byte-identical on repeat (sorted-keys canonical JSON).
- **Tool-count pins updated deliberately:** `MCP_TOOL_NAMES` in `tests/test_studio_mcp_cli.py` (19→21); `README.md` badge "19 Tools"→"21 Tools" and the stale "17 guardrailed MCP tools" enumeration (already stale pre-Wave-2; R8 had flagged it). No other count pins exist (grepped; `test_warehouse.py` uses `any(...)`, not a count).

## Item 3 — dbt-eval SQL assertion grammar — DONE
- **Files:** `studio/eval_sets.py` (`SqlClaimSpec`, `add_sql_claim`, `evaluate_sql_claim`, `grade_agent_sql`, kind-dispatch in `reverify_saved_claims`); `studio/mcp_server.py` (`verify_report` now accepts `{"claim_type": "sql_eval", "sql", "claim_id"/"assertion_id"}` claims, graded on the pinned version, appended to the response claims + summary).
- **Semantics:** claim = `{sql (ground-truth definition), expected: {row_count/values/tolerance}}`; grading re-executes the **truth on the target version** (default = latest = the held-out one) through `DataLake.query` **verbatim** (spy-test proves both sides go through it with `max_rows=ASSERTION_MAX_ROWS`); agent rows vs truth compared order-insensitively (greedy multiset) with float tolerance (explicit `tolerance`, else `_values_match` doctrine).
- **Acceptance:** ✅ is_demo SQL passes v3 (no demo rows), **rejected on held-out v4** with evidence rows; ✅ literal-paste passes v3, fails v4 while the correct query passes both; ✅ order-insensitivity + default/explicit tolerance; ✅ clean SQL passes; ✅ malformed/hostile SQL (parse errors, `DELETE`, `duckdb_settings()`) → unverifiable, never a crash; ✅ data movement keeps a computable assertion verified (grading recomputes truth per version), only a schema break flips it verified→unverifiable in the save receipt.
- **Tests:** 18 in `tests/test_wave2_sql_eval_claims.py` (incl. mixed metric+SQL claims re-verifying together, MCP `verify_report` grading, replay determinism).

## Drift vs spec & honest contradictions
1. **`duckdb.ParserException` escapes `DataLake.query` as a non-ValueError** (`extract_statements` sits outside its `duckdb.Error` handler). datalake is off-limits, so the wrappers (`_run_assertion_sql`, `_execute_metric`) were hardened to convert everything to `ValueError` — **TODO (datalake, not this batch):** hoist `extract_statements` into the existing try in `DataLake.query`.
2. **"Malformed SQL → claim unverifiable" interpretation:** at *add* time a malformed assertion is **refused** (ValueError), mirroring Wave 1's registry refusal ("a claim that can never be recomputed must not be stored"); "unverifiable, never crashes" applies to every downstream path (reverify, grading). Documented in the docstring.
3. **Grading target:** the stored `expected` snapshot is the vet-time table (and the literal-paste bait), **never** the grading target — grading compares against the truth recomputed per version; otherwise the acceptance's "correct query passes on the later version" is unsatisfiable. `expected` self-checks at add time.
4. **Era-mixing groups by `metric_id`** (the business concept). If the metric_id *itself* is renamed, the era link is severed — documented honest scope (the pin records what was computed; guessing identity is the registry-nobody-uses failure). The acceptance's rename is handled as a definition-text change (column rename).
5. **`evaluate_claim`-shape messages:** SQL reverify results carry `kind`/`truth_row_count` instead of `metric`/`recomputed_value` (flip records keep the Wave-1 shape; CLI `eval-claims --list` prints SQL claims with `None` metric cells — degrades, doesn't crash).

## Unfinished / out-of-scope TODOs
- **No CLI surface** for `add_sql_claim`/`certify_answer` (`studio eval-claims --add` only handles metric claims) — cli.py is outside this batch's ownership; library + MCP are the exposed surfaces.
- **CONTRACTS.md** still lists the original 12 tools (stale since Wave 1; left consistent with that precedent, noted here).
- No `datalake` API was needed beyond existing `query`/`get_snapshot_rows`/`_version_exists` — all import-and-call, read-only; no datalake edit required (the save-path reverify flows through the existing `reverify_saved_claims` hook).
