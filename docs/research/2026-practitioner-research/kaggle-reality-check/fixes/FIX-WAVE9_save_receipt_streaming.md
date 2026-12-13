# FIX-WAVE9 — Save-Receipt Streaming (the KC12b Second Wall)
**Commit:** `714e42c` (base 9ef4aa5, worktree agentanalyise-w9) · **Tests:** 1764 → 1774 (+10) · Independent review: R14
**Wall provenance (measured on the Colab 50.99GB VM, full Criteo 45,840,617×40):** write (11.19GB, exact rows) ✓ → scan ✓ → harness ✓ → profile ✓ → **run card ✓ (wave-7 FIX-10 validated at full scale)** → save-receipt PK pass 💀 exit 137. Pinned: `datalake.py:1508 pk_duplicate_findings(get_snapshot_rows(...))` — ~3.9KB/row × 45.84M = ~178GB. **The 10M rung had passed because 39GB FIT in 51GB — not because the path was flat.** The try/except around `_write_save_receipt` cannot catch a SIGKILL; the version commits first, which is why the full dataset survived in the lake.

## The fix (all save-path consumers streamed)

| Primitive | Role |
|---|---|
| `_iter_snapshot_row_chunks` | The streaming `get_snapshot_rows`: RAW-STRING snapshot semantics (deliberately NOT FIX-10's typed rows — `"007"→7` coercion would break Counter keys and hashes; disclosed, one code path per semantics) |
| `get_snapshot_rows` | Reimplemented ON the iterator — streamed and one-shot cannot diverge (the wave-7 `content_hash` discipline) |
| `pk_duplicate_findings_streamed` | One streamed pass PER identifier column (its Counter is the check's own distinct-bounded state; a fold-all-columns pass would re-create the blow-up class) |
| `compare_versions` | Fully streamed: registry-sourced counts, per-column fused accumulators, streamed content hashes |
| `_LazySnapshotRows` | len() registry-sourced, iteration streams — feeds `build_row_fate_index` |
| `evaluate_claim` | Lazy rows; **no-claims case: free** (pinned by a test that makes every reader raise) |

**Call-site classification (every consumer):** save-path (v1 PK, v2+ drift, row-fate index on executor saves, claims) → STREAMED; interactive/training (row_fate `--row N`, CLI/MCP split+train, ml_test_score, monitor, relational, workflow) → stays (disclosed; row_fate's fix is one line via the new primitive, queued).

## Memory acceptance (fresh subprocess, OS peak RSS)

| Scenario | Measured | Budget | Old path |
|---|---|---|---|
| v1 save-receipt PK pass, 1M rows (the pinned crash site; 997 dup ids found) | **47 MB** | 200 MB | ~3.9 GB |
| v2 append drift, 1M × 2 versions | **139 MB** | 200 MB | 2× materialization |
| 45.84M extrapolation | chunk + accumulators | — | ~178 GB → exit 137 |

Sidecars re-written byte-identically; chunk-boundary invariance pinned at 1/2/3/7/999/10k.

## Disclosures
1. Raw-string vs typed-row semantics (above) — byte-identity pinned against verbatim pre-fix oracles (PK, drift, all five claim metrics).
2. At-scale profiles come from the bounded strided analysis sample (≤50k rows: full snapshot → byte-identical; >50k: sample-based like every platform profile). The full-fidelity flip is P3's DuckDB move — out of scope.
3. **Wall-clock trade:** streamed drift re-parses each version once per column — at 45.84M×40 it is hours: alive-but-slow instead of OOM-dead. P3 owns the strategic fix.
4. Bounded-distinct fixtures (997 ids/97 amounts/3 regions) so the tests measure streaming, not the checks' own distinct-bounded state.
5. Both suite failures were the trainer wall-clock flake family (numerai in before / bike-override in after; both isolated-green; W8-A's ground, zero code overlap with this diff).
