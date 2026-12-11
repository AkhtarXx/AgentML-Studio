# Wave 1 Lake Wiring Batch — Implementation Report
**Agent:** Lake-wiring implementer · **Session:** ses_d9ad150e6ffeZxMfzFWjUD3Mfe
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-w1-lake` · **Commit:** `23b8d51` · 6 files, +1693/−2. No push, no merge.
**Status:** ✅ COMPLETE — all 4 items acceptance-met

---

## Test counts (XML/summary method)

| | passed | skipped | failed | total |
|---|---|---|---|---|
| **Before** (pristine) | 1220 + 3* | 12 | 0 | 1235 |
| **After** | **1250** | 12 | **0** | 1262 |

\* The baseline full-suite run reported 3 failures in `tests/test_studio_security.py` — **the agent's own artifact, not pre-existing breakage**: editing `datalake.py` while the suite ran made `inspect.getsource` (used by those static tests) slice stale line numbers mid-run. Verified clean via `git stash` → the 3 pass on the pristine tree. The **after** run was start-to-finish clean with no concurrent edits. Delta = +27 tests.

## Item 1 — auto-drift on every save_version + PK continuity — ✅ ACCEPTANCE MET
- `studio/datalake.py`: `_store_version` now builds a `save_receipt_v{N}.json` sidecar post-commit (same byproduct/failure-isolation discipline as run cards); `_build_auto_drift` (L1348) runs `compare_versions(prev→new)` with the default policy — zero flags; severity: auto path caps at **warning**, saves carrying materialization provenance (warehouse-sync shape) keep **blocker** (`severity_mode`, L1142-1148, L1212); `append_lineage` (L1992) → `_annotate_receipt_with_action` (L1473) downgrades executor-produced schema findings to **info** + the producing entry.
- `studio/data_quality.py`: new `pk_duplicate_findings` (L54, duplicated identifier-tagged values → warning naming column + counts), wired into `compare_versions` (L193) so `studio drift` reports it too.
- Receipt surface: `DataLake.save_receipt(name, version)` reader (L1262) — `save_version` still returns `int` (executor.py/warehouse.py depend on it).
- Tests: trio (renamed+type+dup-PK) all on receipt from a plain save; append-only → silent; `drop_columns` apply → `info` + lineage_record, never blocked; raw-refresh → blockers kept; v1 ingest receipt PK-only; zero-row save → honest skip note; byte-identical replay across fresh lakes.

## Item 2 — golden version_diff sidecar — ✅ ACCEPTANCE MET
- `_build_version_diff` (L1308) diffs the new harness result vs the previous version's sqlite-cached run (`gate_diff`/`findings_diff`); persists `version_diff_v{N}.json` + summary ("N gates flipped, M added/removed, rows ±X") on the receipt; `DataLake.version_diff()` reader (L1289); descriptive only, never a gate.
- Tests: planted imbalance → exactly 1 flipped gate + 2 added findings, equal to direct recomputation; no-op save → empty diff; v1 → None; byte-identical replay. Stale-fingerprint previous runs produce an honest note instead of a fabricated diff.

## Item 3 — `studio explain --from vN --to vM` — ✅ ACCEPTANCE MET
- New `studio/explain.py`: `explain(lake, name, from, to)` composes row/column deltas, schema deltas, per-column drift distances (default-policy `compare_versions`), flipped gates, added/removed findings; `render_markdown` deterministic, **facts only** (asserted: no "because/due to/caused").
- CLI subcommand `explain` (handler L1150, parser L1772) with `--json`.
- Tests: sentinel-inflated `reading` → named column, `reference_quantile_cdf distance 1.0 (threshold 0.25)`, missingness delta 0.6, new findings `core_stat_missing_value_columns` + `core_stat_sentinel_string_columns`, gate flip `gen_gate_high_missingness True->False`, `rows 30 -> 30 (delta +0)`; no-change pair → empty explanation; byte-identical regeneration; missing-runs → honest notes.

## Item 4 — persistent eval sets — ✅ ACCEPTANCE MET
- New `studio/eval_sets.py`: `add_claim` (human API only, idempotent, fails fast outside the deterministic registry), `list_claims`, `reverify_saved_claims` called from the save path after the harness runs; claims stored in `eval_claims.json` (content-hash ids, sorted, no timestamps). Reuses `verification._expected_metric_value`/`_values_match` — **verification.py untouched**.
- Tests: claim `mean:x = 4` vetted on v2 → save changing it flips **verified→rejected in the save receipt** with evidence ("recomputed as 32.0 on v3 (vetted 4 on v2)") and distinct messaging ("claim invalidated by data change", asserted ≠ "agent error"); untouched claim stays verified; dropped column → verified→unverifiable; mismatching vetting recorded honestly; byte-identical claims+receipts on replay. CLI `eval-claims --add/--list` (L1170/L1795).

## Line-number drift (READ-FIRST anchors)
`datalake.py`: `_store_version` L1082→**L1110-1225**; `save_version` L1504→**L1848**; `append_lineage` hook **L1992**; new Wave-1 block **L1246-1545**. `data_quality.py`: `compare_versions` L48→**L99**. `cli.py`: `_cmd_drift` L576→**L591** (unchanged logic), `_cmd_runcard` L1130→**L1145**. **27 new tests** in `tests/test_wave1_lake_wiring.py`.

## Honest contradictions / caveats
1. **"Receipt" = sidecar + reader**, not a changed return type — `save_version` must keep returning `int` (executor.py L274 and warehouse.py L274 depend on it; both files belong to other agents).
2. R2's review assumed executor saves "carry action provenance" — **they don't** (`save_version(dataset, new_rows)`, no provenance). Resolution without touching executor.py: the info-downgrade runs in `append_lineage` when the producing entry lands, using the same (N−1)-th-allowed-entry mapping as `verify_data_integrity`. If a direct save intervenes between action saves, the downgrade is skipped (pre-existing platform mapping semantics, documented).
3. "Blockers on raw refreshes" is implemented as **blocker severity on findings**, not save refusal — nothing in the items requires refusing saves, and `save_version` has no blocking semantics.
4. `pk_uniqueness` fires on any duplicated identifier value in the candidate (literal item reading) — panel data with repeating entity keys records this warning every version (warning only, never blocker; documented in the docstring; excluded from explain as state-not-delta).
5. Executor-produced receipts cite the lineage entry uuid — byte-different across *fresh replays* by design (same as `lineage.jsonl` and run cards' `source_entry`); byte-identical on re-read.
6. Re-ingest (`replace=True`) drops the dataset dir — claims die with it (documented in eval_sets.py); continuity applies to save_version/warehouse-sync.

## Not done (out of file ownership)
- `mcp_server.py` tool surface for explain/eval-claims/receipts; `studio/CONTRACTS.md` + `studio/docs/*` + `run_card.py` sidecar lists for the three new sidecars — owned by other agents.
